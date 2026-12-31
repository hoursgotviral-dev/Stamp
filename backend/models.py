"""Strict Pydantic v2 domain, tool, and trace models for OpsLedger."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def _validate_iso8601(value: str) -> str:
    """Validate that a timestamp string is valid ISO-8601."""
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp: {value!r}") from exc
    return value


# All monetary amounts must be strict integer cents (never floats or strings).
Cents = Annotated[int, Field(strict=True, ge=0)]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
NonEmptyStr = Annotated[str, Field(strict=True, min_length=1)]
IsoTimestamp = Annotated[
    str,
    Field(strict=True, min_length=10),
    AfterValidator(_validate_iso8601),
]


class StrictModel(BaseModel):
    """Base model forbidding undeclared fields and stripping string whitespace."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True,
    )


class AccountTierEnum(StrEnum):
    """Supported customer account tiers."""

    STANDARD = "standard"
    PRO = "pro"
    ENTERPRISE = "enterprise"


class RegionEnum(StrEnum):
    """Supported operating regions."""

    US = "US"
    EU = "EU"
    UK = "UK"
    IN = "IN"


class OrderStatusEnum(StrEnum):
    """Lifecycle statuses for an order."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    IN_TRANSIT = "IN_TRANSIT"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"
    REFUNDED = "REFUNDED"
    PARTIALLY_REFUNDED = "PARTIALLY_REFUNDED"


class ShipmentStatusEnum(StrEnum):
    """Lifecycle statuses for a shipment."""

    LABEL_CREATED = "LABEL_CREATED"
    IN_TRANSIT = "IN_TRANSIT"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"
    EXCEPTION = "EXCEPTION"
    RETURNED = "RETURNED"
    HOLD_RECONCILIATION = "HOLD_RECONCILIATION"


class RefundReasonEnum(StrEnum):
    """Allowed reasons for requesting a refund."""

    CHANGED_MIND = "changed_mind"
    DEFECTIVE = "defective"
    DAMAGED_IN_TRANSIT = "damaged_in_transit"
    LATE_DELIVERY = "late_delivery"
    WRONG_ITEM = "wrong_item"


class RefundStatusEnum(StrEnum):
    """Execution statuses for a refund record."""

    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class ProposalStatusEnum(StrEnum):
    """Approval workflow statuses for a refund proposal."""

    PENDING = "PENDING"
    APPROVED_BY_HUMAN = "APPROVED_BY_HUMAN"
    REJECTED = "REJECTED"
    EXECUTED = "EXECUTED"
    FAILED_ESCALATED = "FAILED_ESCALATED"


class SagaStatusEnum(StrEnum):
    """Execution statuses for a multi-step saga transaction."""

    STARTED = "STARTED"
    COMPLETED = "COMPLETED"
    COMPENSATING = "COMPENSATING"
    COMPENSATED = "COMPENSATED"
    COMPENSATED_ESCALATED = "COMPENSATED_ESCALATED"
    FAILED_ESCALATED = "FAILED_ESCALATED"


class SeverityEnum(StrEnum):
    """Severity levels for escalations."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class EscalationStatusEnum(StrEnum):
    """Resolution statuses for an escalation."""

    OPEN = "OPEN"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"


class TraceStepKindEnum(StrEnum):
    """Step types recorded inside an agent execution trace."""

    THINK = "THINK"
    TOOL_CALL = "TOOL_CALL"
    TOOL_RESULT = "TOOL_RESULT"
    POLICY_CHECK = "POLICY_CHECK"
    APPROVAL_GATE = "APPROVAL_GATE"
    ERROR = "ERROR"
    FINAL = "FINAL"
    KB_SEARCH = "kb_search"
    TOOL_CALL_EVENT = "tool_call"
    LLM_TURN = "llm_turn"
    GROUNDING_CHECK = "grounding_check"
    INJECTION_ALERT = "injection_alert"


class Account(StrictModel):
    """Customer account record."""

    account_id: NonEmptyStr
    name: NonEmptyStr
    email: NonEmptyStr
    tier: AccountTierEnum
    region: RegionEnum


class Order(StrictModel):
    """E-commerce order record with all monetary amounts in integer cents."""

    order_id: NonEmptyStr
    account_id: NonEmptyStr
    category: NonEmptyStr
    item_name: NonEmptyStr
    subtotal_cents: Cents
    shipping_cents: Cents
    total_cents: Cents
    status: OrderStatusEnum
    purchased_at: IsoTimestamp
    delivered_at: IsoTimestamp | None = None
    fraud_review: bool = False
    active_chargeback: bool = False
    customer_notes: str | None = None


class Shipment(StrictModel):
    """Shipment tracking record for an order."""

    shipment_id: NonEmptyStr
    order_id: NonEmptyStr
    carrier: NonEmptyStr
    tracking_number: NonEmptyStr
    status: ShipmentStatusEnum
    promised_delivery_at: IsoTimestamp | None = None
    delivered_at: IsoTimestamp | None = None
    delivery_notes: str | None = None


class Refund(StrictModel):
    """Executed or pending refund transaction in integer cents."""

    refund_id: NonEmptyStr
    order_id: NonEmptyStr
    proposal_id: NonEmptyStr | None = None
    amount_cents: Cents
    restocking_fee_cents: Cents = 0
    shipping_refund_cents: Cents = 0
    reason: RefundReasonEnum
    status: RefundStatusEnum
    idempotency_key: NonEmptyStr
    created_at: IsoTimestamp


class ApprovalProposal(StrictModel):
    """Policy-evaluated refund proposal awaiting or completing execution."""

    proposal_id: NonEmptyStr
    order_id: NonEmptyStr
    reason: RefundReasonEnum
    eligible: bool
    net_refund_cents: Cents
    restocking_fee_cents: Cents
    shipping_refund_cents: Cents
    citations: list[NonEmptyStr] = Field(default_factory=list)
    explanation: str
    idempotency_key: NonEmptyStr
    status: ProposalStatusEnum
    created_at: IsoTimestamp


class SagaTransaction(StrictModel):
    """Saga state tracking multi-step cancellation/refund execution."""

    saga_id: NonEmptyStr
    order_id: NonEmptyStr
    proposal_id: NonEmptyStr
    idempotency_key: NonEmptyStr
    status: SagaStatusEnum
    completed_steps: list[NonEmptyStr] = Field(default_factory=list)
    failed_step: str | None = None
    compensation_status: str | None = None
    updated_at: IsoTimestamp


class Escalation(StrictModel):
    """Human operations escalation record."""

    escalation_id: NonEmptyStr
    order_id: NonEmptyStr | None = None
    category: NonEmptyStr
    severity: SeverityEnum
    summary: NonEmptyStr
    details: dict[str, Any] = Field(default_factory=dict)
    status: EscalationStatusEnum
    created_at: IsoTimestamp


# ---------------------------------------------------------------------------
# Tool input / output schemas
# ---------------------------------------------------------------------------


class GetOrderInput(StrictModel):
    """Input for looking up an order and its related entities."""

    order_id: NonEmptyStr


class GetOrderOutput(StrictModel):
    """Result of an order lookup including account, shipment, and prior refunds."""

    order: Order
    account: Account
    shipment: Shipment | None = None
    prior_refunds: list[Refund] = Field(default_factory=list)
    refundable_balance_cents: Cents


class RetrievedChunk(StrictModel):
    """Single policy document chunk returned by policy retrieval."""

    chunk_id: NonEmptyStr
    policy_id: NonEmptyStr
    section: str | None = None
    title: str | None = None
    text: NonEmptyStr
    score: float = Field(ge=0.0)
    bm25_rank: int | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    rrf_score: float | None = None
    auto_expanded_supersession: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        """Alias for policy_id."""
        return self.policy_id

    @property
    def section_id(self) -> str | None:
        """Alias for canonical section ID."""
        return self.section


class SearchPolicyInput(StrictModel):
    """Input for retrieving relevant support policy clauses."""

    query: NonEmptyStr
    top_k: int = Field(default=5, strict=True, ge=1, le=20)


class SearchPolicyOutput(StrictModel):
    """Output containing ranked policy chunks and abstention signal."""

    chunks: list[RetrievedChunk] = Field(default_factory=list)
    should_abstain: bool = False
    mode: str = "hybrid"
    embedding_backend: str = "google_genai"


class ProposeRefundInput(StrictModel):
    """Input for generating a policy-checked refund proposal."""

    order_id: NonEmptyStr
    reason: RefundReasonEnum
    idempotency_key: NonEmptyStr
    citations: list[NonEmptyStr] = Field(default_factory=list)
    explanation: str = ""


class ProposeRefundOutput(StrictModel):
    """Output containing the persisted refund proposal."""

    proposal: ApprovalProposal
    requires_human_approval: bool


class ApproveProposalInput(StrictModel):
    """Input for human review approval or rejection of a refund proposal."""

    proposal_id: NonEmptyStr
    approved: bool
    reviewer_notes: str = ""


class ApproveProposalOutput(StrictModel):
    """Output containing the updated proposal after review."""

    proposal: ApprovalProposal


class ExecuteRefundInput(StrictModel):
    """Strictly constrained input for executing an approved refund proposal.

    Must accept ONLY proposal_id and idempotency_key (no amount or override fields).
    """

    proposal_id: NonEmptyStr
    idempotency_key: NonEmptyStr


class ExecuteRefundOutput(StrictModel):
    """Outcome of executing a refund proposal via the saga executor."""

    success: bool
    proposal_id: NonEmptyStr
    order_id: NonEmptyStr
    refund: Refund | None = None
    saga: SagaTransaction
    idempotent_replay: bool = False
    message: str


class CancelShipmentInput(StrictModel):
    """Input for cancelling an in-transit or pre-delivery shipment."""

    order_id: NonEmptyStr
    shipment_id: NonEmptyStr
    idempotency_key: NonEmptyStr
    reason: str = ""


class CancelShipmentOutput(StrictModel):
    """Outcome of a shipment cancellation request."""

    success: bool
    shipment_id: NonEmptyStr
    order_id: NonEmptyStr
    status: ShipmentStatusEnum
    message: str


class EscalateCaseInput(StrictModel):
    """Input for opening a human operations escalation."""

    order_id: NonEmptyStr | None = None
    category: NonEmptyStr
    severity: SeverityEnum = SeverityEnum.HIGH
    summary: NonEmptyStr
    details: dict[str, Any] = Field(default_factory=dict)


class EscalateCaseOutput(StrictModel):
    """Output containing the created escalation record."""

    escalation: Escalation


# ---------------------------------------------------------------------------
# Observability, trace, and grounding models
# ---------------------------------------------------------------------------


class TraceStep(StrictModel):
    """Single step in an agent execution trace."""

    step_index: NonNegativeInt
    timestamp: IsoTimestamp
    kind: TraceStepKindEnum
    step_type: str | None = None
    tool_name: str | None = None
    tool_input: dict[str, Any] | None = None
    tool_output: dict[str, Any] | None = None
    duration_ms: NonNegativeInt | None = None
    input_tokens: NonNegativeInt = 0
    output_tokens: NonNegativeInt = 0
    estimated_usd: float = Field(default=0.0, ge=0.0)
    retry_count: NonNegativeInt = 0
    error: str | None = None
    notes: str | None = None


class GroundingReport(StrictModel):
    """Citation and claim-grounding verification report for an agent response."""

    passed: bool = True
    grounded: bool = True
    failures: list[str] = Field(default_factory=list)
    checked_citations: list[str] = Field(default_factory=list)
    checked_numbers: list[str] = Field(default_factory=list)
    repaired: bool = False
    blocked_draft: str | None = None
    cited_policy_ids: list[NonEmptyStr] = Field(default_factory=list)
    verified_citations: list[NonEmptyStr] = Field(default_factory=list)
    unverified_citations: list[NonEmptyStr] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    notes: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _sync_compat_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            normalized = dict(data)
            if "passed" in normalized and "grounded" not in normalized:
                normalized["grounded"] = normalized["passed"]
            elif "grounded" in normalized and "passed" not in normalized:
                normalized["passed"] = normalized["grounded"]
            if "checked_citations" in normalized and "cited_policy_ids" not in normalized:
                normalized["cited_policy_ids"] = [
                    c for c in normalized["checked_citations"] if str(c).strip()
                ]
            elif "cited_policy_ids" in normalized and "checked_citations" not in normalized:
                normalized["checked_citations"] = list(normalized["cited_policy_ids"])
            return normalized
        return data


class ExecutionTrace(StrictModel):
    """Full end-to-end execution trace for a support operations request."""

    trace_id: NonEmptyStr
    session_id: str | None = None
    order_id: NonEmptyStr | None = None
    setup_mode: str = "full"
    user_query: NonEmptyStr
    steps: list[TraceStep] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    grounding: GroundingReport | None = None
    blocked_draft: str | None = None
    final_response: str | None = None
    total_input_tokens: NonNegativeInt = 0
    total_output_tokens: NonNegativeInt = 0
    estimated_usd_cost: float = Field(default=0.0, ge=0.0)
    free_tier_note: str | None = None
    created_at: IsoTimestamp
