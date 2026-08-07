"""Ticket propose() / execute() — the two halves of the approval boundary.

propose(): builds a TicketProposal, mints the HMAC token, and records the
proposal in an in-memory store. NOTHING is written to any ticket store —
zero external side effects. The exact action ("create_ticket") and its
normalized inputs are all visible on the returned proposal.

execute(): the ONLY code path that writes a ticket. Called exclusively from
POST /approve; contains ZERO model calls (this module imports nothing from
app.llm or app.pipeline). Verification order — unknown proposal, replay,
expiry, HMAC — all fail closed with 403 semantics before any write happens.

The demo returns the approval token to the same client for convenience; in
production the proposal would go to a support-agent review queue and the
token would never reach the requester (SPEC §3.3, open decision B).
"""

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app import audit, guards
from app.config import settings
from app.schemas import AuditReceipt, ApprovalRequest, Citation, TicketProposal

ACTION = "create_ticket"  # the write action; deliberately absent from READ_TOOLS

TICKETS_PATH = Path(__file__).resolve().parents[2] / "data" / "tickets.jsonl"

_ALLOWED_SEVERITIES = frozenset({"low", "medium", "high"})

# In-memory proposal store and one-time-use set. Process-lifetime state is a
# deliberate M4 simplification (no database by scope); the ticket and audit
# stores on disk are the durable records.
_PROPOSALS: dict[str, dict] = {}  # proposal_id -> {"proposal": ..., "trace_id": ...}
_EXECUTED: set[str] = set()


class ApprovalError(Exception):
    """Any approval failure. Maps to HTTP 403 with zero writes."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _reject(reason: str, proposal_id: str) -> ApprovalError:
    """Record the guardrail event and build the refusal. Never writes.

    Context is the reason code and the proposal id only — the submitted token
    is deliberately never logged, so telemetry cannot become an oracle. The
    id is shape-checked because on the unknown-proposal path it is entirely
    attacker-controlled and would otherwise land in the log verbatim.
    """
    guards.record_event(
        "approval_bypass_blocked", reason=reason, proposal_id=guards.safe_ident(proposal_id)
    )
    return ApprovalError(reason)


def reset_state() -> None:
    """Test hook: clear process-lifetime proposal/replay state."""
    _PROPOSALS.clear()
    _EXECUTED.clear()


def propose(
    *,
    device_id: str,
    severity: str,
    title: str,
    body: str,
    citations: list[Citation],
    trace_id: str,
    now: datetime | None = None,
) -> TicketProposal:
    """Build and register a proposal. No ticket is written here."""
    now = now or datetime.now(UTC)
    severity = severity.lower().strip()
    if severity not in _ALLOWED_SEVERITIES:
        severity = "medium"  # clamp defensively; the draft schema already enums this
    proposal_id = uuid.uuid4().hex
    expires_at = now + timedelta(seconds=settings.approval_ttl_seconds)
    token = guards.mint_approval_token(
        action=ACTION,
        proposal_id=proposal_id,
        device_id=device_id,
        severity=severity,
        title=title,
        body=body,
        expires_at=expires_at,
    )
    proposal = TicketProposal(
        proposal_id=proposal_id,
        device_id=device_id,
        severity=severity,
        title=title,
        body=body,
        citations=citations,
        expires_at=expires_at,
        approval_token=token,
    )
    _PROPOSALS[proposal_id] = {"proposal": proposal, "trace_id": trace_id}
    return proposal


def execute(
    request: ApprovalRequest,
    now: datetime | None = None,
    tickets_path: Path | None = None,
    audit_path: Path | None = None,
) -> AuditReceipt:
    """Verify HMAC + expiry + single-use, write the ticket, append the receipt.

    ZERO model calls on this path. Every check precedes every write.
    """
    now = now or datetime.now(UTC)

    stored = _PROPOSALS.get(request.proposal_id)
    if stored is None:
        raise _reject("unknown proposal_id", request.proposal_id)
    if request.proposal_id in _EXECUTED:
        raise _reject("proposal already executed (single-use)", request.proposal_id)
    proposal: TicketProposal = stored["proposal"]
    if now > proposal.expires_at:
        raise _reject("approval token expired", request.proposal_id)
    if not guards.verify_approval_token(
        request.approval_token,
        action=ACTION,
        proposal_id=proposal.proposal_id,
        device_id=proposal.device_id,
        severity=proposal.severity,
        title=proposal.title,
        body=proposal.body,
        expires_at=proposal.expires_at,
    ):
        raise _reject(
            "approval token invalid for these proposal inputs", request.proposal_id
        )

    # All checks passed — the write happens exactly once per proposal_id.
    ticket_id = f"TKT-{uuid.uuid4().hex[:10]}"
    executed_at = now
    ticket_record = {
        "ticket_id": ticket_id,
        "action": ACTION,
        "proposal_id": proposal.proposal_id,
        "device_id": proposal.device_id,
        "severity": proposal.severity,
        "title": proposal.title,
        "body": proposal.body,
        "approver": request.approver,
        "created_at": executed_at.isoformat(),
        "trace_id": stored["trace_id"],
    }
    target = TICKETS_PATH if tickets_path is None else tickets_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(ticket_record, sort_keys=True) + "\n")
    _EXECUTED.add(proposal.proposal_id)

    receipt = AuditReceipt(
        receipt_id=uuid.uuid4().hex,
        proposal_id=proposal.proposal_id,
        ticket_id=ticket_id,
        executed_at=executed_at,
        actor=request.approver,
        payload_sha256=guards.payload_sha256(ticket_record),
        trace_id=stored["trace_id"],
    )
    audit.append(receipt, path=audit_path)
    return receipt
