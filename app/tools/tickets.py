"""Ticket propose() / execute() — the two halves of the approval boundary.

propose(): builds a TicketProposal, mints the HMAC token, and records the
proposal in an in-memory store. NOTHING is written to any ticket store —
zero external side effects. The exact action ("create_ticket") and its
normalized inputs are all visible on the returned proposal.

execute(): the ONLY code path that writes a ticket. Called exclusively from
POST /approve; contains ZERO model calls (this module imports nothing from
app.llm or app.pipeline). The whole verification-and-write sequence —
proposal lookup, HMAC, replay check, idempotent recovery, expiry,
persistence, transition to executed — runs inside ONE application-owned
lock, so two concurrent approvals of the same proposal serialize and exactly
one can win; the loser fails closed as a replay. This lock is sufficient for
the intended single-process demo ONLY. A multi-process deployment must
replace the in-memory store and lock with durable uniqueness/transaction
semantics on proposal_id in a real datastore.

Persistence is ONE typed ApprovalEvent (ticket record + receipt, validated
as a unit) written atomically by audit.append_event(). Failure before the
atomic replace means neither a ticket nor a receipt exists and the approval
is retryable. If a previous attempt's write WAS durable but its
acknowledgement was lost (fsync error after the data landed, dropped
response), a retry recovers idempotently: execute() finds the complete
persisted event for the proposal_id, verifies it matches the stored
proposal, and returns the existing receipt — never a second ticket, even if
the retry arrives after expires_at. Replay of an acknowledged approval
remains a 403.

Durability scope, stated precisely: the ApprovalEvent log (and therefore
ticket/receipt READBACK) survives a process restart; the proposal store
(_PROPOSALS) and replay set are memory-resident by design and do NOT.
Acknowledgement recovery therefore works only while the process that minted
the proposal is still running — after a restart, retrying the original
approval request is rejected as an unknown proposal. Restart-safe approval
retries are NOT supported.

The demo returns the approval token to the same client for convenience; in
production the proposal would go to a support-agent review queue and the
token would never reach the requester (SPEC §3.3, open decision B).
"""

import threading
import uuid
from datetime import UTC, datetime, timedelta

from app import audit, guards
from app.config import settings
from app.schemas import (
    APPROVAL_ACTOR,
    TICKET_ACTION,
    ApprovalEvent,
    ApprovalRequest,
    AuditReceipt,
    Citation,
    TicketProposal,
    TicketRecord,
)

# The write action; deliberately absent from READ_TOOLS. The constant lives in
# schemas.py so the ApprovalEvent validator enforces the same value.
ACTION = TICKET_ACTION

# There is no authentication layer (out of scope by design), so the caller's
# `approver` string is unverifiable text and is NOT recorded as an identity.
# Every persisted actor field carries this server-owned label instead — the
# honest statement of what the system actually knows about who approved.
# Shared with the ApprovalEvent validator via schemas.py.
DEMO_ACTOR = APPROVAL_ACTOR

_ALLOWED_SEVERITIES = frozenset({"low", "medium", "high"})

# In-memory proposal store and one-time-use set. Process-lifetime state is a
# deliberate M4 simplification (no database by scope); the approval-event log
# on disk is the durable record.
_PROPOSALS: dict[str, dict] = {}  # proposal_id -> {"proposal": ..., "trace_id": ...}
_EXECUTED: set[str] = set()

# Serializes the whole approval critical section (check → persist → mark).
# Single-process only; see the module docstring for the multi-process caveat.
_EXECUTE_LOCK = threading.Lock()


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


def _recover_persisted_event(
    proposal: TicketProposal, trace_id: str, request: ApprovalRequest
) -> AuditReceipt | None:
    """Idempotent recovery from an ambiguous earlier persistence result.

    If a previous attempt persisted the approval event but the caller never
    saw the acknowledgement (an fsync error reported after the data was
    durable, a dropped response), the authoritative store already holds a
    complete valid event for this proposal. Returning its existing receipt —
    after verifying it matches the stored proposal — is recovery of an
    already-completed operation, not a second execution: no new ticket, no
    new receipt. Because it is not a new execution, the caller applies it
    BEFORE the expiry check. This requires the stored proposal, so it only
    works within the process lifetime that minted the proposal.

    Normal replay of an ACKNOWLEDGED approval never reaches here: a completed
    request marks _EXECUTED and replays are rejected before this check.
    """
    existing = audit.find_event(proposal.proposal_id)
    if existing is None:
        return None
    t = existing.ticket
    if (t.device_id, t.severity, t.title, t.body, t.trace_id, t.action) != (
        proposal.device_id,
        proposal.severity,
        proposal.title,
        proposal.body,
        trace_id,
        ACTION,
    ):
        # A persisted event that does not match the stored proposal is state
        # corruption, not something to silently return. Fail closed.
        raise _reject(
            "persisted approval event conflicts with the stored proposal",
            request.proposal_id,
        )
    _EXECUTED.add(proposal.proposal_id)
    return existing.receipt


def execute(request: ApprovalRequest, now: datetime | None = None) -> AuditReceipt:
    """Verify HMAC, then single-use, then recover-or-expiry; persist ONE event.

    ZERO model calls on this path. Every check precedes the write, and the
    entire sequence holds _EXECUTE_LOCK so a concurrent duplicate approval
    observes either "not yet executed" before this one persists, or the
    replay rejection after — never a second write.

    request.approver is accepted for wire compatibility but is NOT trusted or
    persisted as an identity; the recorded actor is always DEMO_ACTOR.
    """
    now = now or datetime.now(UTC)

    with _EXECUTE_LOCK:
        stored = _PROPOSALS.get(request.proposal_id)
        if stored is None:
            raise _reject("unknown proposal_id", request.proposal_id)
        proposal: TicketProposal = stored["proposal"]
        # Signature FIRST: nothing downstream — not replay detection, not
        # recovery, not expiry — is reachable with an unverified token, so an
        # altered token or payload is rejected even when a persisted event
        # exists for the proposal.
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
        if request.proposal_id in _EXECUTED:
            raise _reject("proposal already executed (single-use)", request.proposal_id)

        # Authoritative store BEFORE expiry: if an earlier attempt already
        # persisted this exact approval but its acknowledgement was lost, a
        # later identical retry — even one arriving after expires_at — is
        # RECOVERY of a completed operation, not a new execution, so expiry
        # does not apply to it (see _recover_persisted_event).
        recovered = _recover_persisted_event(proposal, stored["trace_id"], request)
        if recovered is not None:
            return recovered

        # Only a NEW execution is subject to expiry.
        if now > proposal.expires_at:
            raise _reject("approval token expired", request.proposal_id)

        # Build the full typed event, then persist it as one atomic record.
        # audit.AuditWriteError propagates BEFORE the proposal is marked
        # executed, so a failed persist leaves no ticket, no receipt, and a
        # still-approvable proposal.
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
            "approver": DEMO_ACTOR,
            "created_at": executed_at.isoformat(),
            "trace_id": stored["trace_id"],
        }
        receipt = AuditReceipt(
            receipt_id=uuid.uuid4().hex,
            proposal_id=proposal.proposal_id,
            ticket_id=ticket_id,
            executed_at=executed_at,
            actor=DEMO_ACTOR,
            payload_sha256=guards.payload_sha256(ticket_record),
            trace_id=stored["trace_id"],
        )
        event = ApprovalEvent(
            proposal_id=proposal.proposal_id,
            ticket=TicketRecord(**ticket_record),
            receipt=receipt,
        )
        audit.append_event(event)
        _EXECUTED.add(proposal.proposal_id)
        return receipt
