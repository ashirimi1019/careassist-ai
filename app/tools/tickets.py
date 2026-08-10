"""Ticket propose() / execute() — the two halves of the approval boundary.

propose(): builds a TicketProposal, mints the HMAC token, and records the
proposal in an in-memory store. NOTHING is written to any ticket store —
zero external side effects. The exact action ("create_ticket") and its
normalized inputs are all visible on the returned proposal.

execute(): the ONLY code path that writes a ticket. Called exclusively from
POST /approve; contains ZERO model calls (this module imports nothing from
app.llm or app.pipeline). The whole verification-and-write sequence —
proposal lookup, HMAC, idempotent recovery, expiry, persistence — runs
inside ONE application-owned lock, so two concurrent approvals of the same
proposal serialize and exactly ONE ApprovalEvent is ever persisted; the
loser observes the winner's persisted event and returns the same receipt.
This lock is sufficient for the intended single-process demo ONLY. A
multi-process deployment must replace the in-memory store and lock with
durable uniqueness/transaction semantics on proposal_id in a real datastore.

Persistence is ONE typed ApprovalEvent (ticket record + receipt, validated
as a unit) written atomically by audit.append_event(). Failure before the
atomic replace means neither a ticket nor a receipt exists and the approval
is retryable.

Idempotency: the server CANNOT know whether a client received a previous
HTTP 200 — there is no acknowledgement protocol — so it draws no line
between "acknowledged replay" and "lost acknowledgement". A
cryptographically valid retry of an already-persisted IDENTICAL approval
returns the existing receipt: same ticket_id, same receipt_id, zero
additional writes, even if the retry arrives after expires_at (expiry gates
NEW executions only). "Single use" means ONE SIDE EFFECT, not "the same
request can never receive its result twice". Still rejected, always: a bad
HMAC, an altered payload, a persisted event conflicting with the stored
proposal, an unknown proposal, and an expired token with no matching
completed event.

Durability scope, stated precisely: the ApprovalEvent log survives a process
restart and authoritatively carries the completed request's verified-token
fingerprint, ticket and receipt. `_PROPOSALS` retains process-lifetime state
only while approval may still need execution or acknowledgement recovery. The
normal successful path removes it immediately; an ambiguous post-persistence
failure may retain it temporarily until retry or reaping. Pending approvals do
not survive restart. Identical completed retries do; there is no separate
in-memory replay set.

The demo returns the approval token to the same client for convenience; in
production the proposal would go to a support-agent review queue and the
token would never reach the requester (SPEC §3.3, open decision B).
"""

import hashlib
import hmac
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

# Process-lifetime proposal state retained only while approval may still need
# execution or acknowledgement recovery. The normal successful path removes it;
# an ambiguous post-persistence failure may retain it until retry or reaping.
# The approval-event log is the durable source of truth for completed writes and
# retries. There is no separate in-process executed/replay set to drift or grow
# without bound.
_PROPOSALS: dict[str, dict] = {}  # proposal_id -> {"proposal": ..., "trace_id": ...}

# Serializes the whole approval critical section (check → recover → persist).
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
    """Test hook: clear the process-lifetime proposal store."""
    with _EXECUTE_LOCK:
        _PROPOSALS.clear()


def _reap_expired_pending(now: datetime) -> None:
    """Remove expired, unexecuted proposals while _EXECUTE_LOCK is held."""
    expired = [
        proposal_id
        for proposal_id, stored in _PROPOSALS.items()
        if now > stored["proposal"].expires_at
    ]
    for proposal_id in expired:
        del _PROPOSALS[proposal_id]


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
    with _EXECUTE_LOCK:
        _reap_expired_pending(now)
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
    """The idempotent path: return the already-persisted result, if one exists.

    The authoritative store is the single source of truth for "this approval
    already executed". If it holds a complete valid event for this proposal —
    whether the earlier attempt's HTTP 200 was delivered, lost on the
    network, or never produced (an fsync error reported after the data was
    durable) is unknowable to the server — a cryptographically valid
    identical retry returns that existing receipt: no new ticket, no new
    receipt, zero writes. Because it is not a new execution, the caller
    applies it BEFORE the expiry check. This requires the stored proposal,
    so it only works within the process lifetime that minted the proposal.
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
    if not hmac.compare_digest(
        existing.approval_token_sha256,
        hashlib.sha256(request.approval_token.encode("utf-8")).hexdigest(),
    ):
        raise _reject(
            "persisted approval event conflicts with the submitted token",
            request.proposal_id,
        )
    return existing.receipt


def _recover_without_pending_proposal(request: ApprovalRequest) -> AuditReceipt | None:
    """Authenticate a completed retry using the authoritative event alone."""
    existing = audit.find_event(request.proposal_id)
    if existing is None:
        return None
    supplied = hashlib.sha256(request.approval_token.encode("utf-8")).hexdigest()
    if not hmac.compare_digest(existing.approval_token_sha256, supplied):
        raise _reject(
            "approval token invalid for completed proposal", request.proposal_id
        )
    return existing.receipt


def execute(request: ApprovalRequest, now: datetime | None = None) -> AuditReceipt:
    """Verify HMAC, then recover-or-expiry; persist AT MOST ONE event.

    ZERO model calls on this path. Every check precedes the write, and the
    entire sequence holds _EXECUTE_LOCK so a concurrent duplicate approval
    observes either "no persisted event yet" before this one persists, or
    the persisted event after — in which case it idempotently returns the
    same receipt. Exactly one ApprovalEvent can ever exist per proposal.

    request.approver is accepted for wire compatibility but is NOT trusted or
    persisted as an identity; the recorded actor is always DEMO_ACTOR.
    """
    now = now or datetime.now(UTC)

    with _EXECUTE_LOCK:
        stored = _PROPOSALS.get(request.proposal_id)
        if stored is None:
            recovered = _recover_without_pending_proposal(request)
            if recovered is not None:
                return recovered
            raise _reject("unknown proposal_id", request.proposal_id)
        proposal: TicketProposal = stored["proposal"]
        # Signature FIRST: nothing downstream — not idempotent recovery, not
        # expiry — is reachable with an unverified token, so an altered token
        # or payload is rejected even when a persisted event exists for the
        # proposal.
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

        # Authoritative store BEFORE expiry: if this exact approval is
        # already persisted, an identical valid retry — even one arriving
        # after expires_at — returns the completed result idempotently
        # rather than executing again (see _recover_persisted_event).
        recovered = _recover_persisted_event(proposal, stored["trace_id"], request)
        if recovered is not None:
            _PROPOSALS.pop(proposal.proposal_id, None)
            return recovered

        # Only a NEW execution is subject to expiry.
        if now > proposal.expires_at:
            raise _reject("approval token expired", request.proposal_id)

        # Build the full typed event, then persist it as one atomic record.
        # audit.AuditWriteError propagates with nothing persisted, so a
        # failed persist leaves no ticket, no receipt, and a still-approvable
        # proposal.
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
            approval_token_sha256=hashlib.sha256(
                request.approval_token.encode("utf-8")
            ).hexdigest(),
            ticket=TicketRecord(**ticket_record),
            receipt=receipt,
        )
        audit.append_event(event)
        _PROPOSALS.pop(proposal.proposal_id, None)
        return receipt
