"""All Pydantic models — SPEC.md §4. The primary artifact; written first.

Every model forbids unknown fields so malformed input fails loudly at the
boundary instead of passing through silently.
"""

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["answered", "refused", "awaiting_approval"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Evidence ---------------------------------------------------------------


class Citation(StrictModel):
    doc_id: str
    heading: str
    chunk_id: str
    quote: str  # verbatim span of the cited chunk — what makes grounding checkable
    score: float


class ToolCall(StrictModel):
    name: str
    args: dict[str, Any]
    result: Any
    duration_ms: float = Field(ge=0)
    deterministic: bool


class Metering(StrictModel):
    model: str  # final model — the model of the LAST call made this request
    initial_model: str  # the tier the request started on (always the cheap model)
    escalated: bool
    escalation_reason: str | None = None  # machine-readable router.EscalationReason
    model_calls: int = Field(ge=0)  # attempted calls; failed attempts still count
    input_tokens: int = Field(ge=0)  # summed across every successful call
    output_tokens: int = Field(ge=0)
    cost_usd_estimated: float = Field(ge=0)  # per-call, at each call's model price
    latency_ms: float = Field(ge=0)  # whole-request wall clock
    retrieval_top_score: float
    tools_used: list[str] = Field(default_factory=list)  # ordered, de-duplicated
    source_ids: list[str] = Field(default_factory=list)  # cited chunk_ids, ordered


# --- LLM contract — the only schema the model ever sees ---------------------


class TicketDraft(StrictModel):
    title: str
    body: str
    severity: str


class AssistantDraft(StrictModel):
    intent: str  # advisory only; never gates a tool
    answer_markdown: str
    citations: list[str]
    confidence: float = Field(ge=0.0, le=1.0)  # escalation input, never a decision
    needs_ticket: bool
    ticket_draft: TicketDraft | None = None


# --- Domain -----------------------------------------------------------------


class DeviceRecord(StrictModel):
    device_id: str
    model: str
    serial: str
    clinic_id: str
    purchase_date: date
    install_date: date
    warranty_plan: str
    firmware: str


class WarrantyResult(StrictModel):
    device_id: str
    plan: str
    covered: bool
    coverage_end: date | None = None  # None when no coverage window applies
    days_remaining: int | None = None
    reason_code: str
    rule_version: str
    inputs_echo: dict[str, Any]


class TicketProposal(StrictModel):
    proposal_id: str
    device_id: str
    severity: str
    title: str
    body: str
    citations: list[Citation]
    expires_at: datetime
    approval_token: str


class AuditReceipt(StrictModel):
    receipt_id: str
    proposal_id: str
    ticket_id: str
    executed_at: datetime
    actor: str
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    trace_id: str


# --- Wire -------------------------------------------------------------------


class ChatRequest(StrictModel):
    session_id: str = Field(min_length=1, max_length=128)  # logged, not memory (designed)
    # The content limit that matters is settings.max_input_chars, enforced in
    # guards.check_admissible() so it is configurable and emits telemetry.
    # This ceiling is a coarse backstop at the parse boundary.
    message: str = Field(min_length=1, max_length=100_000)


class ChatResponse(StrictModel):
    trace_id: str
    status: Status
    answer_markdown: str
    citations: list[Citation]
    tool_calls: list[ToolCall]
    proposal: TicketProposal | None = None
    metering: Metering
    guardrails: list[str]


class ApprovalRequest(StrictModel):
    # Bounded at the parse boundary: every field here is attacker-supplied,
    # and `approver` is written verbatim into the ticket record and receipt.
    proposal_id: str = Field(min_length=1, max_length=64)
    approval_token: str = Field(min_length=1, max_length=256)
    approver: str = Field(min_length=1, max_length=64)  # role: support_agent
