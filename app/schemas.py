"""All Pydantic models — SPEC.md §4. The primary artifact; written first.

Every model forbids unknown fields so malformed input fails loudly at the
boundary instead of passing through silently.
"""

import hashlib
import json
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.config import (
    INTENT_VALUES,
    MAX_DRAFT_CLAIMS,
    TICKET_SEVERITY_VALUES,
    json_string_utf8_bytes,
    settings,
)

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
    # Summed across every attempt whose usage is KNOWN — successful calls AND
    # responses the application then rejected (raw-byte overflow, max_tokens,
    # refusal), because the provider billed those too. An attempt that died
    # before any response existed (connection loss) contributes zero: that
    # usage is genuinely unknown and is never fabricated.
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd_estimated: float = Field(ge=0)  # per-call, at each call's model price
    latency_ms: float = Field(ge=0)  # whole-request wall clock
    retrieval_top_score: float
    tools_used: list[str] = Field(default_factory=list)  # ordered, de-duplicated
    source_ids: list[str] = Field(default_factory=list)  # cited chunk_ids, ordered


# --- LLM contract — the only schema the model ever sees ---------------------


class LLMBoundaryModel(StrictModel):
    """Provider-output boundary: primitive TYPES must match, not merely coerce.

    Scoped deliberately to the three models parsed from provider JSON. The
    provider-facing schema declares `"type": "boolean"` and `"type": "number"`;
    lax Pydantic would happily accept `1` for the former and `"0.5"` for the
    latter, so the application contract would be strictly wider than the one
    the model was shown. `strict=True` closes that gap: bool means bool,
    strings mean strings, enums stay exact. JSON numbers keep their normal
    int-for-float latitude, which is what `"type": "number"` actually permits.

    Not applied project-wide: the domain and wire models have their own
    coercion needs (dates, datetimes, HTTP form values) and no provider-schema
    counterpart to agree with.
    """

    model_config = ConfigDict(extra="forbid", strict=True)


class TicketDraft(LLMBoundaryModel):
    title: str = Field(max_length=settings.max_ticket_title_chars)
    body: str = Field(max_length=settings.max_ticket_body_chars)
    severity: Literal["low", "medium", "high"]

    @field_validator("title")
    @classmethod
    def _title_fits_serialized_output(cls, value: str) -> str:
        if json_string_utf8_bytes(value) > settings.max_ticket_title_json_bytes:
            raise ValueError("ticket title exceeds its serialized JSON byte limit")
        return value

    @field_validator("body")
    @classmethod
    def _body_fits_serialized_output(cls, value: str) -> str:
        if json_string_utf8_bytes(value) > settings.max_ticket_body_json_bytes:
            raise ValueError("ticket body exceeds its serialized JSON byte limit")
        return value


class GroundedClaim(LLMBoundaryModel):
    """One model-authored claim: STRICTLY EXTRACTIVE. The claim IS its quote.

    There is no free-form text field: what ships in answer_markdown is the
    complete retrieved chunk body itself, verified by EXACT equality with
    `chunk.text` as retrieval stored it (grounding.verify — no sentence
    segmentation, no substring, no reconstruction). The model selects
    evidence; it cannot rewrite OR crop it — no added or dropped negation,
    no reversed relations, no swapped subjects, no substituted verbs, no
    context-cropped phrase that drops a "not" — because anything other than
    the whole chunk body does not equal the whole chunk body. Deterministic
    whole-chunk verification is the honest ceiling here; this contract does
    NOT claim semantic entailment.
    """

    chunk_id: str = Field(
        min_length=1,
        max_length=settings.max_claim_chunk_id_chars,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*#[0-9]+$",
    )
    quote: str = Field(min_length=1, max_length=settings.max_chunk_chars)

    @field_validator("quote")
    @classmethod
    def _quote_fits_serialized_output(cls, value: str) -> str:
        if len(value.encode("utf-8")) > settings.max_chunk_utf8_bytes:
            raise ValueError("claim quote exceeds its UTF-8 evidence byte limit")
        if json_string_utf8_bytes(value) > settings.max_chunk_json_bytes:
            raise ValueError("claim quote exceeds its serialized JSON byte limit")
        return value


class AssistantDraft(LLMBoundaryModel):
    intent: Literal[
        "equipment_question",
        "warranty_question",
        "ticket_request",
        "out_of_scope",
        "other",
    ]  # advisory only; never gates a tool
    claims: list[GroundedClaim] = Field(max_length=MAX_DRAFT_CLAIMS)
    # Telemetry only; never a router input. A JSON number, finite, in [0, 1]:
    # `allow_inf_nan=False` states the finiteness requirement outright rather
    # than leaving it as a side effect of the range comparison, and strict mode
    # keeps `"0.5"` and `True` out.
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    needs_ticket: bool
    ticket_draft: TicketDraft | None = None

    @model_validator(mode="after")
    def _chunk_identities_are_unique(self) -> "AssistantDraft":
        chunk_ids = [claim.chunk_id for claim in self.claims]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("duplicate chunk_id in AssistantDraft claims")
        return self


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


# The single write action, and the server-owned actor label recorded on every
# approval (there is no authentication layer, by scope — this label is the
# honest statement of what the system knows about who approved). Defined here
# so the ApprovalEvent validator and tools/tickets.py share one constant.
TICKET_ACTION = "create_ticket"
APPROVAL_ACTOR = "unauthenticated_demo_approver"


class AuditReceipt(StrictModel):
    receipt_id: str
    proposal_id: str
    ticket_id: str
    executed_at: datetime
    actor: str
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    trace_id: str


class TicketRecord(StrictModel):
    """The executed ticket exactly as persisted inside an ApprovalEvent."""

    ticket_id: str
    action: str
    proposal_id: str
    device_id: str
    severity: str
    title: str
    body: str
    approver: str  # always the server-owned demo label, never client text
    created_at: str  # ISO 8601; kept as the exact string payload_sha256 covers
    trace_id: str


class ApprovalEvent(StrictModel):
    """ONE persisted approval: ticket and receipt as a single validated unit.

    Every event in the store must parse through this model, and the two
    halves must agree and the receipt digest must hash this ticket — so no
    read view can ever surface a ticket whose receipt is invalid (or vice
    versa). A record that fails here makes the authoritative store corrupt;
    neither view is produced until the store is deliberately repaired.
    """

    proposal_id: str
    # Fingerprint of the exact server-minted, HMAC-authenticated approval
    # token. This lets a completed retry authenticate against the durable
    # event after the process-local pending proposal has been released.
    approval_token_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ticket: TicketRecord
    receipt: AuditReceipt

    @model_validator(mode="after")
    def _halves_linked(self) -> "ApprovalEvent":
        if (
            self.ticket.proposal_id != self.proposal_id
            or self.receipt.proposal_id != self.proposal_id
        ):
            raise ValueError("approval event halves disagree on proposal_id")
        if self.receipt.ticket_id != self.ticket.ticket_id:
            raise ValueError("receipt does not reference the event's ticket")
        if self.ticket.action != TICKET_ACTION:
            raise ValueError(
                f"ticket action {self.ticket.action!r} is not the ticket-creation "
                f"action {TICKET_ACTION!r}"
            )
        if not (self.receipt.actor == self.ticket.approver == APPROVAL_ACTOR):
            raise ValueError(
                "receipt actor and ticket approver must both be the server-owned "
                f"label {APPROVAL_ACTOR!r}"
            )
        if self.receipt.trace_id != self.ticket.trace_id:
            raise ValueError("receipt and ticket disagree on trace_id")
        # Same instant, compared as parsed datetimes: created_at is kept as the
        # exact string payload_sha256 covers, so its FORMAT may legitimately
        # differ from the receipt's serialized executed_at.
        try:
            created_at = datetime.fromisoformat(self.ticket.created_at)
        except ValueError as exc:
            raise ValueError(f"ticket created_at is not a parseable timestamp: {exc}")
        # A naive/aware mismatch is itself a linkage violation (and comparing
        # the two would raise TypeError, which must not escape validation).
        if (created_at.tzinfo is None) != (self.receipt.executed_at.tzinfo is None):
            raise ValueError("receipt executed_at and ticket created_at mix naive and aware timestamps")
        if created_at != self.receipt.executed_at:
            raise ValueError("receipt executed_at does not match ticket created_at")
        canonical_ticket = json.dumps(
            self.ticket.model_dump(),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        expected_hash = hashlib.sha256(canonical_ticket.encode("utf-8")).hexdigest()
        if self.receipt.payload_sha256 != expected_hash:
            raise ValueError("receipt payload_sha256 does not match the event's ticket")
        return self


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
    # Bounded at the parse boundary: every field here is attacker-supplied.
    proposal_id: str = Field(min_length=1, max_length=64)
    approval_token: str = Field(min_length=1, max_length=256)
    # Kept for wire compatibility, but there is no authentication layer (out
    # of scope by design), so this is unverifiable text and is IGNORED for
    # audit identity: the persisted actor is always tickets.DEMO_ACTOR.
    approver: str = Field(min_length=1, max_length=64)
