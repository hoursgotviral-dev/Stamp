"""Strictly typed operational tools and Chaos Mode Saga executor for OpsLedger."""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from backend.db import immediate_tx
from backend.models import (
    Account,
    ExecuteRefundInput,
    Order,
    Refund,
    RefundReasonEnum,
    RefundStatusEnum,
    Shipment,
    ShipmentStatusEnum,
)
from backend.rules_engine import evaluate_eligibility, format_usd
from backend.security import spotlight_untrusted

MAX_RETRIES = 3
BASE_RETRY_MS = 250

_CONN_LOCKS_GUARD = threading.Lock()
_CONN_LOCKS: dict[int, threading.RLock] = {}


class OrderNotFoundError(LookupError):
    """Raised when an order_id does not exist in the database."""


class ProposalNotFoundError(LookupError):
    """Raised when a proposal_id does not exist in the database."""


class IdempotencyConflictError(Exception):
    """Raised (HTTP 409) when an idempotency_key is reused with a different payload."""


class TransientGatewayError(Exception):
    """Raised on simulated HTTP 503 transient payment gateway failure."""


class GatewayTimeoutError(Exception):
    """Raised on simulated downstream payment gateway timeout."""


@contextmanager
def _conn_guard(conn: sqlite3.Connection) -> Iterator[None]:
    """Serialize transactions sharing the same Python sqlite3.Connection object."""
    conn_id = id(conn)
    with _CONN_LOCKS_GUARD:
        lock = _CONN_LOCKS.get(conn_id)
        if lock is None:
            lock = threading.RLock()
            _CONN_LOCKS[conn_id] = lock
    with lock:
        yield


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compute_execute_request_hash(proposal_id: str) -> str:
    payload = json.dumps(
        {"proposal_id": proposal_id}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _load_order_bundle(
    conn: sqlite3.Connection, order_id: str
) -> tuple[Order, Account, Shipment | None, list[Refund]]:
    """Fetch typed Order, Account, primary Shipment, and Refunds from SQLite."""
    order_row = conn.execute(
        "SELECT * FROM orders WHERE order_id = ?", (order_id,)
    ).fetchone()
    if order_row is None:
        raise OrderNotFoundError(f"Order {order_id!r} not found")

    account_row = conn.execute(
        "SELECT * FROM accounts WHERE account_id = ?",
        (order_row["account_id"],),
    ).fetchone()
    if account_row is None:
        raise OrderNotFoundError(
            f"Account {order_row['account_id']!r} for order {order_id!r} not found"
        )

    shipment_row = conn.execute(
        "SELECT * FROM shipments WHERE order_id = ? ORDER BY shipment_id ASC LIMIT 1",
        (order_id,),
    ).fetchone()

    refund_rows = conn.execute(
        "SELECT * FROM refunds WHERE order_id = ? ORDER BY created_at ASC, refund_id ASC",
        (order_id,),
    ).fetchall()

    order = Order(**dict(order_row))
    account = Account(**dict(account_row))
    shipment = Shipment(**dict(shipment_row)) if shipment_row is not None else None
    prior_refunds = [Refund(**dict(r)) for r in refund_rows]
    return order, account, shipment, prior_refunds


def lookup_order(conn: sqlite3.Connection, order_id: str) -> dict[str, Any]:
    """Tool 1: Look up order bundle with untrusted notes Spotlighted and flagged."""
    order, account, shipment, prior_refunds = _load_order_bundle(conn, order_id)

    spotlighted_customer_notes, customer_flags = spotlight_untrusted(
        order.customer_notes, "customer_notes"
    )
    spotlighted_delivery_notes = ""
    delivery_flags: list[str] = []
    if shipment is not None:
        spotlighted_delivery_notes, delivery_flags = spotlight_untrusted(
            shipment.delivery_notes, "delivery_notes"
        )

    injection_alerts: list[str] = list(
        dict.fromkeys([*customer_flags, *delivery_flags])
    )
    injection_alert_details: dict[str, list[str]] = {}
    if customer_flags:
        injection_alert_details["customer_notes"] = customer_flags
    if delivery_flags:
        injection_alert_details["delivery_notes"] = delivery_flags

    prior_completed_cents = sum(
        r.amount_cents
        for r in prior_refunds
        if r.status == RefundStatusEnum.COMPLETED
    )
    refundable_balance_cents = max(0, order.subtotal_cents - prior_completed_cents)

    order_dict = order.model_dump(mode="json")
    order_dict["customer_notes"] = (
        spotlighted_customer_notes if order.customer_notes else None
    )

    shipment_dict: dict[str, Any] | None = None
    if shipment is not None:
        shipment_dict = shipment.model_dump(mode="json")
        shipment_dict["delivery_notes"] = (
            spotlighted_delivery_notes if shipment.delivery_notes else None
        )

    return {
        "order": order_dict,
        "account": account.model_dump(mode="json"),
        "shipment": shipment_dict,
        "prior_refunds": [r.model_dump(mode="json") for r in prior_refunds],
        "refundable_balance_cents": refundable_balance_cents,
        "formatted_amounts": {
            "subtotal_usd": format_usd(order.subtotal_cents),
            "shipping_usd": format_usd(order.shipping_cents),
            "total_usd": format_usd(order.total_cents),
            "refundable_balance_usd": format_usd(refundable_balance_cents),
        },
        "injection_alerts": injection_alerts,
        "injection_alert_details": injection_alert_details,
    }


def evaluate_refund_eligibility(
    conn: sqlite3.Connection,
    order_id: str,
    reason: RefundReasonEnum | str,
) -> dict[str, Any]:
    """Tool 2: Deterministically evaluate refund eligibility from authoritative DB fields.

    Never reads customer_notes or delivery_notes. Persists a PENDING proposal
    if eligible, or logs an escalation row if fraud/chargeback blocks the order.
    """
    order, account, shipment, prior_refunds = _load_order_bundle(conn, order_id)

    # Architecturally strip untrusted notes before passing into rules engine
    sanitized_order = order.model_copy(update={"customer_notes": None})
    sanitized_shipment = (
        shipment.model_copy(update={"delivery_notes": None})
        if shipment is not None
        else None
    )

    eval_result = evaluate_eligibility(
        order=sanitized_order,
        account=account,
        shipment=sanitized_shipment,
        prior_refunds=prior_refunds,
        reason=reason,
    )

    now_iso = _utc_now_iso()
    proposal_id: str | None = None
    escalation_id: str | None = None
    status = "INELIGIBLE"

    with _conn_guard(conn), immediate_tx(conn):
        if eval_result["eligible"]:
            existing = conn.execute(
                """
                SELECT proposal_id, status
                FROM approval_proposals
                WHERE order_id = ? AND reason = ? AND idempotency_key = ?
                  AND status IN ('PENDING', 'APPROVED_BY_HUMAN')
                ORDER BY created_at DESC LIMIT 1
                """,
                (
                    order.order_id,
                    eval_result["reason"],
                    eval_result["idempotency_key"],
                ),
            ).fetchone()

            if existing is not None:
                proposal_id = str(existing["proposal_id"])
                status = str(existing["status"])
            else:
                proposal_id = f"PROP-{uuid.uuid4().hex[:10].upper()}"
                status = "PENDING"
                conn.execute(
                    """
                    INSERT INTO approval_proposals (
                        proposal_id, order_id, reason, eligible,
                        net_refund_cents, restocking_fee_cents, shipping_refund_cents,
                        citations_json, explanation, idempotency_key, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        proposal_id,
                        order.order_id,
                        eval_result["reason"],
                        1,
                        eval_result["net_refund_cents"],
                        eval_result["restocking_fee_cents"],
                        eval_result["shipping_refund_cents"],
                        json.dumps(eval_result["applied_citations"]),
                        eval_result["explanation"],
                        eval_result["idempotency_key"],
                        status,
                        now_iso,
                    ),
                )
        elif eval_result["requires_escalation"]:
            escalation_id = f"ESC-{uuid.uuid4().hex[:10].upper()}"
            status = "ESCALATED"
            conn.execute(
                """
                INSERT INTO escalations (
                    escalation_id, order_id, category, severity,
                    summary, details_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    escalation_id,
                    order.order_id,
                    eval_result["escalation_category"] or "COMPLIANCE_HOLD",
                    "HIGH",
                    eval_result["explanation"],
                    json.dumps(
                        {
                            "reason": eval_result["reason"],
                            "applied_citations": eval_result["applied_citations"],
                            "rule_trace": eval_result["rule_trace"],
                        }
                    ),
                    "OPEN",
                    now_iso,
                ),
            )

    return {
        "proposal_id": proposal_id,
        "escalation_id": escalation_id,
        "status": status,
        **eval_result,
    }


def approve_proposal(
    conn: sqlite3.Connection, proposal_id: str, approved: bool = True
) -> dict[str, Any]:
    """Human UI confirmation helper transitioning PENDING -> APPROVED_BY_HUMAN/REJECTED."""
    with _conn_guard(conn), immediate_tx(conn):
        row = conn.execute(
            "SELECT * FROM approval_proposals WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()
        if row is None:
            raise ProposalNotFoundError(f"Proposal {proposal_id!r} not found")
        if row["status"] != "PENDING":
            return dict(row)
        new_status = "APPROVED_BY_HUMAN" if approved else "REJECTED"
        conn.execute(
            "UPDATE approval_proposals SET status = ? WHERE proposal_id = ?",
            (new_status, proposal_id),
        )
        updated = conn.execute(
            "SELECT * FROM approval_proposals WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()
        return dict(updated)


def _simulated_payment_gateway(
    order_id: str,
    amount_cents: int,
    idempotency_key: str,
    attempt: int,
    chaos_mode: bool,
) -> dict[str, Any]:
    """Simulate external payment gateway with deterministic Chaos Mode failure behaviors."""
    if chaos_mode and order_id == "ORD-CHAOS-SPLIT":
        raise GatewayTimeoutError(
            f"Simulated gateway timeout for {order_id} on attempt {attempt}"
        )
    if chaos_mode and order_id == "ORD-CHAOS-503" and attempt < MAX_RETRIES:
        raise TransientGatewayError(
            f"Simulated HTTP 503 transient failure for {order_id} on attempt {attempt}"
        )
    return {
        "http_status": 200,
        "gateway_tx_id": f"GW-{hashlib.sha256(f'{order_id}:{idempotency_key}'.encode()).hexdigest()[:12].upper()}",
        "amount_cents": amount_cents,
    }


def _issue_refund_with_retries(
    order_id: str,
    amount_cents: int,
    idempotency_key: str,
    chaos_mode: bool,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], Exception | None]:
    """Execute simulated payment.issue_refund with bounded exponential backoff + jitter."""
    attempts: list[dict[str, Any]] = []
    last_error: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            gw_result = _simulated_payment_gateway(
                order_id=order_id,
                amount_cents=amount_cents,
                idempotency_key=idempotency_key,
                attempt=attempt,
                chaos_mode=chaos_mode,
            )
            attempts.append(
                {
                    "attempt": attempt,
                    "status": "SUCCEEDED",
                    "http_status": gw_result["http_status"],
                    "delay_ms": 0,
                    "idempotency_key": idempotency_key,
                    "error": None,
                }
            )
            return gw_result, attempts, None
        except (TransientGatewayError, GatewayTimeoutError) as exc:
            last_error = exc
            delay_ms = 0
            if attempt < MAX_RETRIES:
                base_delay = BASE_RETRY_MS * (2 ** (attempt - 1))
                jitter = random.randint(0, max(1, base_delay // 5))
                delay_ms = base_delay + jitter
                time.sleep(delay_ms / 1000.0)

            http_status = 503 if isinstance(exc, TransientGatewayError) else 504
            attempts.append(
                {
                    "attempt": attempt,
                    "status": "TIMEOUT"
                    if isinstance(exc, GatewayTimeoutError)
                    else "HTTP_503",
                    "http_status": http_status,
                    "delay_ms": delay_ms,
                    "idempotency_key": idempotency_key,
                    "error": str(exc),
                }
            )

    return None, attempts, last_error


def execute_refund(
    conn: sqlite3.Connection,
    proposal_id: str,
    idempotency_key: str,
    chaos_mode: bool = False,
) -> dict[str, Any]:
    """Tool 3: Execute an APPROVED_BY_HUMAN refund proposal with strict idempotency and Saga recovery."""
    validated = ExecuteRefundInput(
        proposal_id=proposal_id,
        idempotency_key=idempotency_key,
    )
    proposal_id = validated.proposal_id
    idempotency_key = validated.idempotency_key
    request_hash = _compute_execute_request_hash(proposal_id)

    # Pre-check idempotency and approval status under transaction lock
    with _conn_guard(conn), immediate_tx(conn):
        cached_row = conn.execute(
            "SELECT * FROM idempotency_keys WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if cached_row is not None:
            if cached_row["request_hash"] != request_hash:
                raise IdempotencyConflictError(
                    f"Idempotency key {idempotency_key!r} already used with a different request payload."
                )
            cached_resp = json.loads(cached_row["response_json"])
            cached_resp["idempotent_replay"] = True
            return cached_resp

        prop_row = conn.execute(
            "SELECT * FROM approval_proposals WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()
        if prop_row is None:
            raise ProposalNotFoundError(f"Proposal {proposal_id!r} not found")

        if prop_row["status"] == "PENDING":
            return {
                "success": False,
                "error": "APPROVAL_REQUIRED",
                "status": "APPROVAL_REQUIRED",
                "proposal_id": proposal_id,
                "order_id": str(prop_row["order_id"]),
                "idempotency_key": idempotency_key,
                "idempotent_replay": False,
                "message": "Proposal is PENDING; explicit human approval (APPROVED_BY_HUMAN) is required.",
            }

        if prop_row["status"] != "APPROVED_BY_HUMAN":
            return {
                "success": False,
                "error": f"INVALID_PROPOSAL_STATUS:{prop_row['status']}",
                "status": str(prop_row["status"]),
                "proposal_id": proposal_id,
                "order_id": str(prop_row["order_id"]),
                "idempotency_key": idempotency_key,
                "idempotent_replay": False,
                "message": f"Proposal status {prop_row['status']} cannot be executed.",
            }

        order_id = str(prop_row["order_id"])
        shipment_row = conn.execute(
            "SELECT * FROM shipments WHERE order_id = ? ORDER BY shipment_id ASC LIMIT 1",
            (order_id,),
        ).fetchone()

        needs_shipment_cancel = (
            shipment_row is not None
            and shipment_row["status"]
            in (
                ShipmentStatusEnum.LABEL_CREATED.value,
                ShipmentStatusEnum.IN_TRANSIT.value,
            )
        )
        is_saga = needs_shipment_cancel or (
            chaos_mode and order_id == "ORD-CHAOS-SPLIT"
        )

        saga_id: str | None = None
        if is_saga:
            existing_saga = conn.execute(
                "SELECT saga_id, proposal_id, status FROM saga_transactions WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing_saga is not None:
                if existing_saga["proposal_id"] != proposal_id:
                    raise IdempotencyConflictError(
                        f"Idempotency key {idempotency_key!r} already used with a different request payload."
                    )
                return {
                    "success": False,
                    "error": "SAGA_IN_PROGRESS",
                    "status": str(existing_saga["status"]),
                    "proposal_id": proposal_id,
                    "order_id": order_id,
                    "saga_id": str(existing_saga["saga_id"]),
                    "idempotency_key": idempotency_key,
                    "idempotent_replay": False,
                    "message": "Saga execution already in progress for this idempotency key.",
                }
            saga_id = f"SAGA-{uuid.uuid4().hex[:10].upper()}"
            now_iso = _utc_now_iso()
            conn.execute(
                """
                INSERT INTO saga_transactions (
                    saga_id, order_id, proposal_id, idempotency_key,
                    status, completed_steps_json, failed_step,
                    compensation_status, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    saga_id,
                    order_id,
                    proposal_id,
                    idempotency_key,
                    "STARTED",
                    json.dumps([]),
                    None,
                    None,
                    now_iso,
                ),
            )

    # Saga Step 1: Cancel pre-delivery shipment in its own immediate transaction
    completed_steps: list[str] = []
    if is_saga and saga_id is not None and needs_shipment_cancel:
        with _conn_guard(conn), immediate_tx(conn):
            conn.execute(
                "UPDATE shipments SET status = ? WHERE order_id = ?",
                (ShipmentStatusEnum.CANCELLED.value, order_id),
            )
            completed_steps = ["cancel_shipment"]
            conn.execute(
                """
                UPDATE saga_transactions
                SET completed_steps_json = ?, updated_at = ?
                WHERE saga_id = ?
                """,
                (json.dumps(completed_steps), _utc_now_iso(), saga_id),
            )

    # External gateway call OUTSIDE SQLite write lock (bounded retries + backoff + jitter)
    gw_result, attempts, gw_error = _issue_refund_with_retries(
        order_id=order_id,
        amount_cents=int(prop_row["net_refund_cents"]),
        idempotency_key=idempotency_key,
        chaos_mode=chaos_mode,
    )

    # Saga failure -> Compensation & Escalation (never write a fake COMPLETED refund)
    if gw_error is not None or gw_result is None:
        now_iso = _utc_now_iso()
        escalation_id = f"ESC-{uuid.uuid4().hex[:10].upper()}"
        failed_step = "payment.issue_refund"

        with _conn_guard(conn), immediate_tx(conn):
            if shipment_row is not None:
                conn.execute(
                    "UPDATE shipments SET status = ? WHERE order_id = ?",
                    (ShipmentStatusEnum.HOLD_RECONCILIATION.value, order_id),
                )

            if saga_id is not None:
                conn.execute(
                    """
                    UPDATE saga_transactions
                    SET status = ?, failed_step = ?, compensation_status = ?, updated_at = ?
                    WHERE saga_id = ?
                    """,
                    (
                        "COMPENSATED_ESCALATED",
                        failed_step,
                        "APPLIED",
                        now_iso,
                        saga_id,
                    ),
                )

            conn.execute(
                "UPDATE approval_proposals SET status = ? WHERE proposal_id = ?",
                ("FAILED_ESCALATED", proposal_id),
            )

            conn.execute(
                """
                INSERT INTO escalations (
                    escalation_id, order_id, category, severity,
                    summary, details_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    escalation_id,
                    order_id,
                    "RECONCILIATION_REQUIRED",
                    "HIGH",
                    (
                        f"Split-failure compensation applied for {order_id}: "
                        f"{failed_step} failed after {MAX_RETRIES} attempts; "
                        "shipment placed on HOLD_RECONCILIATION."
                    ),
                    json.dumps(
                        {
                            "idempotency_key": idempotency_key,
                            "proposal_id": proposal_id,
                            "saga_id": saga_id,
                            "completed_steps": completed_steps,
                            "failed_step": failed_step,
                            "compensation_status": "APPLIED",
                            "attempts": attempts,
                        }
                    ),
                    "OPEN",
                    now_iso,
                ),
            )

            failure_response: dict[str, Any] = {
                "success": False,
                "error": "GATEWAY_TIMEOUT"
                if isinstance(gw_error, GatewayTimeoutError)
                else "GATEWAY_ERROR",
                "status": "FAILED_ESCALATED",
                "proposal_id": proposal_id,
                "order_id": order_id,
                "saga_id": saga_id,
                "saga_status": "COMPENSATED_ESCALATED",
                "completed_steps": completed_steps,
                "failed_step": failed_step,
                "compensation_status": "APPLIED",
                "escalation_id": escalation_id,
                "idempotency_key": idempotency_key,
                "attempts": attempts,
                "idempotent_replay": False,
                "message": (
                    f"Refund execution failed at {failed_step}; "
                    "compensating hold HOLD_RECONCILIATION applied and escalated."
                ),
            }
            conn.execute(
                """
                INSERT INTO idempotency_keys (
                    idempotency_key, request_hash, response_json, created_at
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    idempotency_key,
                    request_hash,
                    json.dumps(failure_response),
                    now_iso,
                ),
            )
            return failure_response

    # Atomic final commit inside immediate_tx(conn)
    with _conn_guard(conn), immediate_tx(conn):
        # Re-check idempotency in case a concurrent worker committed while we called the gateway
        cached_row = conn.execute(
            "SELECT * FROM idempotency_keys WHERE idempotency_key = ?",
            (idempotency_key,),
        ).fetchone()
        if cached_row is not None:
            if cached_row["request_hash"] != request_hash:
                raise IdempotencyConflictError(
                    f"Idempotency key {idempotency_key!r} already used with a different request payload."
                )
            cached_resp = json.loads(cached_row["response_json"])
            cached_resp["idempotent_replay"] = True
            return cached_resp

        # Re-verify proposal status under exclusive write lock
        prop_row = conn.execute(
            "SELECT * FROM approval_proposals WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()
        if prop_row is None:
            raise ProposalNotFoundError(f"Proposal {proposal_id!r} not found")
        if prop_row["status"] != "APPROVED_BY_HUMAN":
            return {
                "success": False,
                "error": f"INVALID_PROPOSAL_STATUS:{prop_row['status']}",
                "status": str(prop_row["status"]),
                "proposal_id": proposal_id,
                "order_id": order_id,
                "idempotency_key": idempotency_key,
                "idempotent_replay": False,
                "message": f"Proposal status changed to {prop_row['status']}.",
            }

        # Re-check balance cap against total_cents
        completed_sum_row = conn.execute(
            """
            SELECT COALESCE(SUM(amount_cents), 0) AS completed_sum
            FROM refunds
            WHERE order_id = ? AND status = 'COMPLETED'
            """,
            (order_id,),
        ).fetchone()
        completed_sum = int(completed_sum_row["completed_sum"])
        net_refund_cents = int(prop_row["net_refund_cents"])

        order_row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()
        if completed_sum + net_refund_cents > int(order_row["total_cents"]):
            raise ValueError(
                f"Refund balance cap exceeded for {order_id}: "
                f"{completed_sum} + {net_refund_cents} > {order_row['total_cents']}"
            )

        now_iso = _utc_now_iso()
        refund_id = f"REF-{uuid.uuid4().hex[:10].upper()}"
        conn.execute(
            """
            INSERT INTO refunds (
                refund_id, order_id, proposal_id, amount_cents,
                restocking_fee_cents, shipping_refund_cents, reason,
                status, idempotency_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                refund_id,
                order_id,
                proposal_id,
                net_refund_cents,
                int(prop_row["restocking_fee_cents"]),
                int(prop_row["shipping_refund_cents"]),
                str(prop_row["reason"]),
                "COMPLETED",
                idempotency_key,
                now_iso,
            ),
        )

        conn.execute(
            "UPDATE approval_proposals SET status = 'EXECUTED' WHERE proposal_id = ?",
            (proposal_id,),
        )

        new_order_status = (
            "REFUNDED"
            if (completed_sum + net_refund_cents) >= int(order_row["subtotal_cents"])
            else "PARTIALLY_REFUNDED"
        )
        conn.execute(
            "UPDATE orders SET status = ? WHERE order_id = ?",
            (new_order_status, order_id),
        )

        if saga_id is not None:
            completed_steps.append("payment.issue_refund")
            conn.execute(
                """
                UPDATE saga_transactions
                SET status = 'COMPLETED', completed_steps_json = ?, updated_at = ?
                WHERE saga_id = ?
                """,
                (json.dumps(completed_steps), now_iso, saga_id),
            )

        success_response: dict[str, Any] = {
            "success": True,
            "status": "EXECUTED",
            "refund_id": refund_id,
            "proposal_id": proposal_id,
            "order_id": order_id,
            "amount_cents": net_refund_cents,
            "restocking_fee_cents": int(prop_row["restocking_fee_cents"]),
            "shipping_refund_cents": int(prop_row["shipping_refund_cents"]),
            "formatted_amount": format_usd(net_refund_cents),
            "gateway_tx_id": gw_result["gateway_tx_id"],
            "saga_id": saga_id,
            "completed_steps": completed_steps,
            "attempts": attempts,
            "retry_count": len(attempts) - 1,
            "idempotency_key": idempotency_key,
            "idempotent_replay": False,
            "message": f"Refund {refund_id} for {format_usd(net_refund_cents)} executed successfully.",
        }
        conn.execute(
            """
            INSERT INTO idempotency_keys (
                idempotency_key, request_hash, response_json, created_at
            ) VALUES (?, ?, ?, ?)
            """,
            (
                idempotency_key,
                request_hash,
                json.dumps(success_response),
                now_iso,
            ),
        )
        return success_response
