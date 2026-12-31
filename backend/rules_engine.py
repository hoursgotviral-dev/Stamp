"""Deterministic, LLM-free e-commerce refund rules engine for OpsLedger."""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from backend.models import (
    Account,
    AccountTierEnum,
    Order,
    OrderStatusEnum,
    Refund,
    RefundReasonEnum,
    RefundStatusEnum,
    RegionEnum,
    Shipment,
    ShipmentStatusEnum,
)

ANCHOR_TODAY = date(2026, 12, 30)
HOLIDAY_START = date(2026, 11, 15)
HOLIDAY_END = date(2027, 1, 15)
HIGH_VALUE_THRESHOLD_CENTS = 150_000  # $1,500.00 (POL-03 §1.1)


def format_usd(cents: int) -> str:
    """Format integer cents as a USD string using Decimal (never floats)."""
    dollars = (Decimal(cents) / Decimal(100)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )
    return f"${dollars}"


def _compute_percentage_cents(base_cents: int, rate: Decimal) -> int:
    """Multiply integer cents by a Decimal rate using ROUND_HALF_UP."""
    if base_cents <= 0 or rate <= Decimal(0):
        return 0
    return int(
        (Decimal(base_cents) * rate).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    )


def compute_proposal_idempotency_key(
    order_id: str,
    reason: RefundReasonEnum | str,
    net_refund_cents: int,
    prior_refund_count: int,
) -> str:
    """Compute canonical SHA-256 idempotency key for a refund proposal."""
    normalized_reason = str(RefundReasonEnum(reason))
    payload = json.dumps(
        {
            "net_refund_cents": int(net_refund_cents),
            "order_id": order_id,
            "prior_refund_count": int(prior_refund_count),
            "reason": normalized_reason,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _parse_iso_date(iso_str: str) -> date:
    return datetime.fromisoformat(iso_str).date()


def evaluate_eligibility(
    order: Order,
    account: Account,
    shipment: Shipment | None,
    prior_refunds: list[Refund],
    reason: RefundReasonEnum | str,
    today: date = ANCHOR_TODAY,
) -> dict[str, Any]:
    """Deterministically evaluate refund eligibility, math, and policy citations.

    Reads ONLY typed DB model fields (never untrusted notes). Uses integer cents
    and Decimal ROUND_HALF_UP exclusively.
    """
    reason_enum = RefundReasonEnum(reason)
    rule_trace: list[str] = []
    citations: list[str] = []

    def _add_citation(code: str) -> None:
        if code not in citations:
            citations.append(code)

    completed_refunds = [
        r for r in prior_refunds if r.status == RefundStatusEnum.COMPLETED
    ]
    prior_completed_cents = sum(r.amount_cents for r in completed_refunds)
    prior_shipping_refunded_cents = sum(
        r.shipping_refund_cents for r in completed_refunds
    )
    remaining_subtotal_cents = max(0, order.subtotal_cents - prior_completed_cents)
    remaining_shipping_cents = max(
        0, order.shipping_cents - prior_shipping_refunded_cents
    )
    prior_refund_count = len(completed_refunds)
    days_since_delivery_val: int | None = None

    def _ineligible_result(
        *,
        explanation: str,
        requires_escalation: bool = False,
        escalation_category: str | None = None,
    ) -> dict[str, Any]:
        idem_key = compute_proposal_idempotency_key(
            order_id=order.order_id,
            reason=reason_enum,
            net_refund_cents=0,
            prior_refund_count=prior_refund_count,
        )
        return {
            "order_id": order.order_id,
            "reason": reason_enum.value,
            "eligible": False,
            "requires_escalation": requires_escalation,
            "escalation_category": escalation_category,
            "remaining_subtotal_cents": remaining_subtotal_cents,
            "restocking_fee_cents": 0,
            "shipping_refund_cents": 0,
            "net_refund_cents": 0,
            "formatted_amounts": {
                "remaining_subtotal_usd": format_usd(remaining_subtotal_cents),
                "restocking_fee_usd": format_usd(0),
                "shipping_refund_usd": format_usd(0),
                "net_refund_usd": format_usd(0),
            },
            "applied_citations": citations,
            "days_since_delivery": days_since_delivery_val,
            "explanation": explanation,
            "rule_trace": rule_trace,
            "idempotency_key": idem_key,
        }

    # Precedence 1: Fraud hold or high-value order > $1,500.00 (POL-03 §1.1, §1.2)
    if order.fraud_review or order.total_cents > HIGH_VALUE_THRESHOLD_CENTS:
        _add_citation("POL-03 §1.1")
        _add_citation("POL-03 §1.2")
        trigger_reasons = []
        if order.fraud_review:
            trigger_reasons.append("fraud_review=true")
        if order.total_cents > HIGH_VALUE_THRESHOLD_CENTS:
            trigger_reasons.append(
                f"total_cents={order.total_cents} > {HIGH_VALUE_THRESHOLD_CENTS}"
            )
        rule_trace.append(
            f"BLOCK_FRAUD_COMPLIANCE: {', '.join(trigger_reasons)} overrides all tier/warranty rules."
        )
        return _ineligible_result(
            explanation=(
                f"Order {order.order_id} is blocked by Compliance hold "
                f"({', '.join(trigger_reasons)}); manual escalation required."
            ),
            requires_escalation=True,
            escalation_category="COMPLIANCE_FRAUD_HOLD",
        )

    # Precedence 2: Active chargeback freeze (POL-08 §1.1, §1.2)
    if order.active_chargeback:
        _add_citation("POL-08 §1.1")
        _add_citation("POL-08 §1.2")
        rule_trace.append(
            "BLOCK_CHARGEBACK: active_chargeback=true freezes automated refunds."
        )
        return _ineligible_result(
            explanation=(
                f"Order {order.order_id} has an active chargeback dispute; "
                "automated refunds are frozen and must escalate to Billing Disputes."
            ),
            requires_escalation=True,
            escalation_category="BILLING_DISPUTE_HOLD",
        )

    # Precedence 3: Prior completed refunds cap (POL-07 §1.1, §1.2)
    if remaining_subtotal_cents == 0:
        _add_citation("POL-07 §1.2")
        rule_trace.append(
            f"BLOCK_BALANCE_CAP: prior COMPLETED refunds ({prior_completed_cents}c) "
            f"exhausted subtotal ({order.subtotal_cents}c)."
        )
        return _ineligible_result(
            explanation=(
                f"Order {order.order_id} has zero remaining refundable balance "
                f"({format_usd(order.subtotal_cents)} subtotal fully refunded)."
            ),
        )

    if prior_completed_cents > 0:
        _add_citation("POL-07 §1.1")
        _add_citation("POL-07 §1.2")
        rule_trace.append(
            f"PARTIAL_BALANCE_CAP: remaining_subtotal_cents={remaining_subtotal_cents} "
            f"(subtotal={order.subtotal_cents} - prior_completed={prior_completed_cents})."
        )

    # Precedence 4: Pre-delivery cancellation vs post-delivery return window & fees
    is_pre_delivery = (
        order.delivered_at is None
        and (
            (
                shipment is not None
                and shipment.status
                in (ShipmentStatusEnum.LABEL_CREATED, ShipmentStatusEnum.IN_TRANSIT)
            )
            or order.status
            in (
                OrderStatusEnum.PENDING,
                OrderStatusEnum.PROCESSING,
                OrderStatusEnum.IN_TRANSIT,
            )
        )
    )

    restocking_fee_rate = Decimal(0)
    shipping_refund_cents = 0

    if is_pre_delivery:
        _add_citation("POL-02 §3.1")
        shipping_refund_cents = remaining_shipping_cents
        rule_trace.append(
            f"PRE_DELIVERY_CANCELLATION: status={order.status.value} eligible for "
            f"0% fee and full outbound shipping refund ({shipping_refund_cents}c)."
        )
    else:
        if order.delivered_at is None:
            _add_citation("POL-01 §1.1")
            rule_trace.append(
                f"BLOCK_STATUS: order status={order.status.value} has no delivery date and is not cancellable."
            )
            return _ineligible_result(
                explanation=(
                    f"Order {order.order_id} (status {order.status.value}) has not been "
                    "delivered and is not eligible for return."
                ),
            )

        purchased_date = _parse_iso_date(order.purchased_at)
        delivered_date = _parse_iso_date(order.delivered_at)
        days_since_delivery = max(0, (today - delivered_date).days)
        days_since_delivery_val = days_since_delivery
        is_electronics = order.category.strip().lower() == "electronics"
        holiday_electronics = (
            is_electronics and HOLIDAY_START <= purchased_date <= HOLIDAY_END
        )

        # Determine maximum return window (in calendar days)
        if holiday_electronics:
            max_window_days = 45
            _add_citation("POL-10 §1.1")
            _add_citation("POL-10 §1.2")
            _add_citation("POL-01 §3.2")
            rule_trace.append(
                f"HOLIDAY_ADDENDUM_ACTIVE: Electronics purchased {purchased_date.isoformat()} "
                "extends return window to 45 days (superseding POL-01 §3.2)."
            )
        elif is_electronics:
            max_window_days = 14
            _add_citation("POL-01 §3.2")
            rule_trace.append(
                "ELECTRONICS_CUTOFF: Standard 14-day return cutoff applies (POL-01 §3.2)."
            )
        elif account.tier == AccountTierEnum.ENTERPRISE:
            max_window_days = 45
            _add_citation("POL-06 §3.1")
            rule_trace.append(
                "TIER_ENTERPRISE: 45-day return window applies (POL-06 §3.1)."
            )
        else:
            max_window_days = 30
            _add_citation("POL-01 §1.1")
            if account.tier == AccountTierEnum.PRO:
                _add_citation("POL-06 §2.1")
            else:
                _add_citation("POL-06 §1.1")

        # Warranty / defect scope allows up to 30 days even if baseline category cutoff is shorter
        if (
            reason_enum
            in (RefundReasonEnum.DEFECTIVE, RefundReasonEnum.DAMAGED_IN_TRANSIT)
            and max_window_days < 30
        ):
            max_window_days = 30
            _add_citation("POL-04 §1.1")

        if days_since_delivery > max_window_days:
            rule_trace.append(
                f"BLOCK_WINDOW: days_since_delivery={days_since_delivery} > max_window_days={max_window_days}."
            )
            return _ineligible_result(
                explanation=(
                    f"Order {order.order_id} was delivered {days_since_delivery} days ago, "
                    f"exceeding the {max_window_days}-day return window."
                ),
            )

        # Restocking fee calculation
        is_fault_warranty = (
            reason_enum
            in (RefundReasonEnum.DEFECTIVE, RefundReasonEnum.DAMAGED_IN_TRANSIT)
            and days_since_delivery <= 30
        )
        is_eu_uk_cooling_off = (
            account.region in (RegionEnum.EU, RegionEnum.UK)
            and days_since_delivery <= 14
        )
        is_late_delivery = False
        if (
            reason_enum == RefundReasonEnum.LATE_DELIVERY
            and shipment is not None
            and shipment.promised_delivery_at is not None
        ):
            promised_date = _parse_iso_date(shipment.promised_delivery_at)
            days_late = (delivered_date - promised_date).days
            if days_late > 7:
                is_late_delivery = True
                _add_citation("POL-02 §2.1")
                rule_trace.append(
                    f"LATE_DELIVERY_SLA: delivered {days_late} days after promised date (>7 days)."
                )

        if is_fault_warranty:
            restocking_fee_rate = Decimal(0)
            shipping_refund_cents = remaining_shipping_cents
            _add_citation("POL-04 §1.3")
            _add_citation("POL-01 §2.1")
            _add_citation("POL-01 §2.2")
            rule_trace.append(
                f"WARRANTY_OVERRIDE: {reason_enum.value} within 30 days (Day {days_since_delivery}) "
                "waives restocking fee (0%) and grants 100% outbound shipping refund."
            )
        elif account.tier == AccountTierEnum.ENTERPRISE:
            restocking_fee_rate = Decimal(0)
            _add_citation("POL-06 §3.1")
            _add_citation("POL-01 §2.1")
            rule_trace.append(
                "ENTERPRISE_FEE_WAIVER: Enterprise tier receives 0% restocking fee (overriding POL-01 §2.1)."
            )
        elif is_eu_uk_cooling_off:
            restocking_fee_rate = Decimal(0)
            _add_citation("POL-05 §2.1")
            rule_trace.append(
                f"EU_UK_COOLING_OFF: {account.region.value} Day {days_since_delivery} <= 14 receives 0% restocking fee."
            )
        elif reason_enum == RefundReasonEnum.WRONG_ITEM:
            restocking_fee_rate = Decimal(0)
            _add_citation("POL-04 §1.1")
            rule_trace.append("WRONG_ITEM: 0% restocking fee on fulfillment mismatch.")
        elif holiday_electronics:
            if days_since_delivery > 14:
                if account.tier == AccountTierEnum.PRO and days_since_delivery <= 21:
                    restocking_fee_rate = Decimal(0)
                    _add_citation("POL-06 §2.1")
                    rule_trace.append(
                        f"PRO_HOLIDAY_FEE_FREE: Pro tier Day {days_since_delivery} <= 21 waives fee."
                    )
                else:
                    restocking_fee_rate = Decimal("0.10")
                    _add_citation("POL-10 §1.2")
                    rule_trace.append(
                        f"HOLIDAY_ELECTRONICS_FEE: Day {days_since_delivery} > 14 incurs reduced 10% opened-box fee."
                    )
            else:
                restocking_fee_rate = Decimal(0)
                _add_citation("POL-10 §1.2")
                rule_trace.append(
                    f"HOLIDAY_ELECTRONICS_FEE_FREE: Day {days_since_delivery} <= 14 incurs 0% fee."
                )
        elif reason_enum == RefundReasonEnum.CHANGED_MIND:
            if account.tier == AccountTierEnum.PRO:
                if days_since_delivery <= 21:
                    restocking_fee_rate = Decimal(0)
                    _add_citation("POL-06 §2.1")
                    rule_trace.append(
                        f"PRO_FEE_FREE: Day {days_since_delivery} <= 21 incurs 0% fee."
                    )
                else:
                    restocking_fee_rate = Decimal("0.15")
                    _add_citation("POL-06 §2.1")
                    _add_citation("POL-01 §2.1")
                    rule_trace.append(
                        f"PRO_RESTOCKING_FEE: Day {days_since_delivery} (22-30) incurs 15% fee."
                    )
            else:
                if days_since_delivery <= 14:
                    restocking_fee_rate = Decimal(0)
                    _add_citation("POL-01 §2.1")
                    rule_trace.append(
                        f"STANDARD_FEE_FREE: Day {days_since_delivery} <= 14 incurs 0% fee."
                    )
                else:
                    restocking_fee_rate = Decimal("0.15")
                    _add_citation("POL-01 §2.1")
                    rule_trace.append(
                        f"STANDARD_RESTOCKING_FEE: Day {days_since_delivery} (15-30) incurs 15% fee."
                    )

        # Outbound shipping refund determination
        if is_eu_uk_cooling_off:
            shipping_refund_cents = remaining_shipping_cents
            _add_citation("POL-05 §2.1")
            _add_citation("POL-01 §2.2")
            rule_trace.append(
                f"EU_UK_SHIPPING_REFUND: {account.region.value} cooling-off refunds outbound shipping ({shipping_refund_cents}c)."
            )
        elif is_late_delivery:
            shipping_refund_cents = remaining_shipping_cents
        elif not is_fault_warranty:
            _add_citation("POL-01 §2.2")
            rule_trace.append(
                "SHIPPING_NON_REFUNDABLE: Baseline outbound shipping is non-refundable (POL-01 §2.2)."
            )

    if account.region == RegionEnum.IN:
        _add_citation("POL-05 §3.1")
        rule_trace.append("INDIA_GST_CREDIT_NOTE: Flagged for GST credit-note reconciliation.")

    if prior_completed_cents > 0 and restocking_fee_rate > Decimal(0):
        _add_citation("POL-07 §1.3")
        rule_trace.append(
            f"FEE_ON_REMAINING_BALANCE: {restocking_fee_rate * 100}% applied strictly to remaining {remaining_subtotal_cents}c."
        )

    restocking_fee_cents = _compute_percentage_cents(
        remaining_subtotal_cents, restocking_fee_rate
    )
    net_refund_cents = (
        remaining_subtotal_cents - restocking_fee_cents + shipping_refund_cents
    )
    idem_key = compute_proposal_idempotency_key(
        order_id=order.order_id,
        reason=reason_enum,
        net_refund_cents=net_refund_cents,
        prior_refund_count=prior_refund_count,
    )

    explanation = (
        f"Order {order.order_id} is eligible for a {format_usd(net_refund_cents)} net refund "
        f"(remaining subtotal {format_usd(remaining_subtotal_cents)} "
        f"- restocking fee {format_usd(restocking_fee_cents)} "
        f"+ shipping refund {format_usd(shipping_refund_cents)}) "
        f"under {', '.join(citations)}."
    )

    return {
        "order_id": order.order_id,
        "reason": reason_enum.value,
        "eligible": True,
        "requires_escalation": False,
        "escalation_category": None,
        "remaining_subtotal_cents": remaining_subtotal_cents,
        "restocking_fee_cents": restocking_fee_cents,
        "shipping_refund_cents": shipping_refund_cents,
        "net_refund_cents": net_refund_cents,
        "formatted_amounts": {
            "remaining_subtotal_usd": format_usd(remaining_subtotal_cents),
            "restocking_fee_usd": format_usd(restocking_fee_cents),
            "shipping_refund_usd": format_usd(shipping_refund_cents),
            "net_refund_usd": format_usd(net_refund_cents),
        },
        "applied_citations": citations,
        "days_since_delivery": days_since_delivery_val,
        "explanation": explanation,
        "rule_trace": rule_trace,
        "idempotency_key": idem_key,
    }
