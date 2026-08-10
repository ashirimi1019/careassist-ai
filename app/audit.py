"""Approval-event store. Python-only writes, one validated record per approval.

One successful approval persists exactly ONE ApprovalEvent carrying both the
executed ticket record and its audit receipt, cross-linked and validated as a
single typed unit (schemas.ApprovalEvent). Both read views derive from the
same validated event list, so the application can never surface a ticket
whose receipt is invalid or a receipt whose ticket is invalid. Any malformed
or internally inconsistent authoritative event makes the whole store corrupt:
no ticket or receipt view is produced until deliberate repair.

Durability contract for the single-process JSON-file demo:

- Writes are atomic at the file level: the complete replacement store is
  serialized to a temporary file, flushed and fsynced, and only then moved
  over the authoritative file with os.replace(). A failure at any point
  leaves the authoritative file exactly as it was.
- Reads FAIL CLOSED on corruption: invalid UTF-8, any non-blank line that is
  malformed, any event that fails model/cross-field validation, or any
  duplicate proposal_id makes the whole store CORRUPT
  (AuditCorruptionError). Malformed authoritative data is never silently
  excluded — a tampered or torn record is evidence, and a view that quietly
  omitted it would misrepresent history. While corruption exists no new
  approval can be written and the authoritative file is left byte-for-byte
  unchanged; API reads/writes surface a structured 503
  (component=approval_store). Quarantine/repair is a manual operation outside
  this module's scope.
- An fsync that reports failure after the data is durable (or an
  acknowledgement lost after a successful write) is recovered idempotently
  by the caller: tools/tickets.py checks find_event() before creating a new
  ticket, so an ambiguous retry returns the existing receipt instead of
  double-executing. This store is the authority for that check.

Deliberate simplification (SPEC §4): receipts are NOT hash-chained. Each
carries its own payload_sha256 — per-record tamper-evidence, no chain walk.
"""

import json
import os
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from app.schemas import ApprovalEvent, AuditReceipt

AUDIT_PATH = Path(__file__).resolve().parents[1] / "data" / "audit.jsonl"


class AuditStoreError(RuntimeError):
    """Base for authoritative approval-store failures.

    Raised instead of letting raw filesystem exceptions escape through the
    API surface. Covers infrastructure failures (unreadable store, failed
    persist) AND corrupt persisted data (AuditCorruptionError) — every
    subclass maps to a structured 503 with component=approval_store."""


class AuditWriteError(AuditStoreError):
    """The approval event could not be confirmed as durably persisted.

    The authoritative file was either left unchanged or already contains the
    complete event; it is never left half-written. Retrying the same approval
    is safe — execute() recovers an already-persisted event idempotently."""


class AuditReadError(AuditStoreError):
    """The authoritative store could not be read at all (filesystem failure).

    When the file itself cannot be read, no view can honestly be derived, so
    the operation fails as infrastructure rather than returning an empty
    store that would misrepresent history."""


class AuditCorruptionError(AuditStoreError):
    """The authoritative store contains a record that does not validate.

    Fail closed: a non-blank line that is not a complete valid ApprovalEvent
    — invalid UTF-8, malformed JSON (including a torn tail), a schema or
    cross-field violation, or a duplicate proposal_id — makes the WHOLE store
    corrupt. It is never skipped, never repaired automatically, and never
    rewritten away: the file stays byte-for-byte as found (the bad record is
    evidence), no view is derived past it, and no new approval may be persisted
    until the corruption is removed by a manual, out-of-band repair."""


def load_events(path: Path | None = None) -> list[ApprovalEvent]:
    """Every event, or AuditCorruptionError if representation/invariants fail.

    The file must be valid UTF-8. Blank/whitespace-only lines carry no record
    and are ignored. Every other line must validate as a complete
    ApprovalEvent, and proposal_id must be unique across the store. The first
    violation makes the whole store corrupt and the whole load fails typed."""
    path = AUDIT_PATH if path is None else path
    try:
        if not path.exists():
            return []
        raw = path.read_text(encoding="utf-8")
    except UnicodeError as exc:
        raise AuditCorruptionError(
            "approval-event store is not valid UTF-8; the store is corrupt "
            "and requires manual repair"
        ) from exc
    except OSError as exc:
        raise AuditReadError(f"could not read the approval-event store: {exc}") from exc
    events: list[ApprovalEvent] = []
    proposal_ids: set[str] = set()
    for lineno, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = ApprovalEvent.model_validate(json.loads(line))
        except (ValueError, RecursionError, ValidationError) as exc:
            # Every malformed-content failure mode of this parsing boundary is
            # typed corruption. json.loads has three, each with an executable
            # reproduction in tests/test_approval.py:
            #   - json.JSONDecodeError (a ValueError) — malformed JSON and torn
            #     tails;
            #   - bare ValueError — a numeric lexeme past CPython's
            #     integer-string conversion limit;
            #   - RecursionError — nesting past the scanner's headroom.
            # pydantic's ValidationError is itself a ValueError; it stays listed
            # for documentation. `except Exception` is deliberately NOT used —
            # it would also bury genuine defects as "corrupt data".
            # The line content is deliberately not echoed — it is untrusted.
            raise AuditCorruptionError(
                f"approval-event store record at line {lineno} is not a valid "
                f"ApprovalEvent ({type(exc).__name__}); the store is corrupt "
                "and requires manual repair"
            ) from exc
        if event.proposal_id in proposal_ids:
            raise AuditCorruptionError(
                f"approval-event store record at line {lineno} has a duplicate "
                "proposal_id; the store is corrupt and requires manual repair"
            )
        proposal_ids.add(event.proposal_id)
        events.append(event)
    return events


def find_event(proposal_id: str) -> ApprovalEvent | None:
    """The persisted event for a proposal, if a complete valid one exists."""
    return next((e for e in load_events() if e.proposal_id == proposal_id), None)


def append_event(event: ApprovalEvent) -> None:
    """Persist one approval event with an atomic whole-file replacement.

    Load + validate the existing store, add the new event, write the complete
    replacement to a temp file, flush + fsync, then os.replace() onto the
    authoritative path. The authoritative file is never touched until the
    replacement is durably on disk. If the existing store is corrupt, the
    load fails typed (AuditCorruptionError) BEFORE anything is serialized, so
    a corrupt file is never rewritten and no write can proceed past it."""
    events = load_events()
    if any(existing.proposal_id == event.proposal_id for existing in events):
        raise AuditCorruptionError(
            "cannot append a duplicate proposal_id; the authoritative store "
            "permits exactly one ApprovalEvent per proposal"
        )
    events.append(event)
    serialized = "".join(
        json.dumps(e.model_dump(mode="json"), sort_keys=True) + "\n" for e in events
    )
    tmp_path = AUDIT_PATH.with_name(AUDIT_PATH.name + ".tmp")
    try:
        AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, AUDIT_PATH)
    except OSError as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise AuditWriteError(f"could not persist the approval event: {exc}") from exc


def list_receipts() -> list[AuditReceipt]:
    return [e.receipt for e in load_events()]


def list_tickets() -> list[dict[str, Any]]:
    """The ticket store is a VIEW over the validated events, not a second file."""
    return [e.ticket.model_dump() for e in load_events()]
