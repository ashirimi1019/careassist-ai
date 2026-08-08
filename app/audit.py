"""Approval-event store. Python-only writes, one validated record per approval.

One successful approval persists exactly ONE ApprovalEvent carrying both the
executed ticket record and its audit receipt, cross-linked and validated as a
single typed unit (schemas.ApprovalEvent). Both read views derive from the
same validated event list, so the application can never surface a ticket
whose receipt is invalid or a receipt whose ticket is invalid — a record
that fails validation is excluded from BOTH views entirely.

Durability contract for the single-process JSON-file demo:

- Writes are atomic at the file level: the complete replacement store is
  serialized to a temporary file, flushed and fsynced, and only then moved
  over the authoritative file with os.replace(). A failure at any point
  leaves the authoritative file exactly as it was.
- Reads tolerate a malformed line by excluding that WHOLE event (it can
  never appear as a partial ticket-without-receipt), so one bad record —
  e.g. a torn tail written by some earlier non-atomic writer — cannot
  corrupt the view of valid earlier events.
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
    """Base for authoritative approval-store infrastructure failures.

    Raised instead of letting raw filesystem exceptions escape through the
    API surface. Malformed persisted DATA is deliberately not an error of
    this kind: a bad line is excluded from the views (see load_events),
    while an unreadable store is infrastructure → structured 503."""


class AuditWriteError(AuditStoreError):
    """The approval event could not be confirmed as durably persisted.

    The authoritative file was either left unchanged or already contains the
    complete event; it is never left half-written. Retrying the same approval
    is safe — execute() recovers an already-persisted event idempotently."""


class AuditReadError(AuditStoreError):
    """The authoritative store could not be read at all (filesystem failure).

    Distinct from a malformed line, which load_events excludes per-record:
    when the file itself cannot be read, no view can honestly be derived, so
    the operation fails as infrastructure rather than returning an empty
    store that would misrepresent history."""


def load_events(path: Path | None = None) -> list[ApprovalEvent]:
    """Every event in the store that validates as a complete ApprovalEvent.

    A line that fails JSON parsing or model validation is excluded wholly —
    ticket AND receipt — so a malformed record can never masquerade as a
    partial successful approval."""
    path = AUDIT_PATH if path is None else path
    try:
        if not path.exists():
            return []
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise AuditReadError(f"could not read the approval-event store: {exc}") from exc
    events: list[ApprovalEvent] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            events.append(ApprovalEvent.model_validate(json.loads(line)))
        except (ValueError, ValidationError):
            # json.JSONDecodeError is a ValueError: covers torn tails too.
            continue
    return events


def find_event(proposal_id: str) -> ApprovalEvent | None:
    """The persisted event for a proposal, if a complete valid one exists."""
    return next((e for e in load_events() if e.proposal_id == proposal_id), None)


def append_event(event: ApprovalEvent) -> None:
    """Persist one approval event with an atomic whole-file replacement.

    Load + validate the existing store, add the new event, write the complete
    replacement to a temp file, flush + fsync, then os.replace() onto the
    authoritative path. The authoritative file is never touched until the
    replacement is durably on disk."""
    events = load_events()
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
