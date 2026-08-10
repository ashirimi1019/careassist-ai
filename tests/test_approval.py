"""The approval boundary: HMAC binding, single-use execution, audit receipts.

Every rejection case must be 403-with-zero-writes; only a valid approval may
write, exactly once. The /approve path performs zero LLM calls — proven by
poisoning the pipeline factory and approving anyway.
"""

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from app import audit, guards
from app.main import app
from app.schemas import ApprovalRequest
from app.tools import tickets


@pytest.fixture(autouse=True)
def isolated_stores(tmp_path, monkeypatch):
    """Fresh proposal state and a tmp approval-event log for every test."""
    tickets.reset_state()
    monkeypatch.setattr(audit, "AUDIT_PATH", tmp_path / "audit.jsonl")
    yield
    tickets.reset_state()


def make_proposal(**overrides):
    fields = {
        "device_id": "DEV-1001",
        "severity": "medium",
        "title": "X200 overheating",
        "body": "Handpiece overheats after lubrication; suspect worn turbine bearings.",
        "citations": [],
        "trace_id": "trace-test-1",
    }
    fields.update(overrides)
    return tickets.propose(**fields)


def approval(proposal, approver="agent-1", token=None):
    return ApprovalRequest(
        proposal_id=proposal.proposal_id,
        approval_token=token if token is not None else proposal.approval_token,
        approver=approver,
    )


def ticket_lines() -> list[dict]:
    """Tickets as the application observes them: a view over the event log."""
    return audit.list_tickets()


# --- token mint/verify ------------------------------------------------------


def test_token_roundtrip_and_field_binding():
    fields = dict(
        action="create_ticket",
        proposal_id="p1",
        device_id="DEV-1001",
        severity="high",
        title="t",
        body="b",
        expires_at=datetime(2026, 8, 7, 12, 0, tzinfo=UTC),
    )
    token = guards.mint_approval_token(**fields)
    assert guards.verify_approval_token(token, **fields)
    # Changing ANY bound field invalidates the MAC.
    for key, tampered in [
        ("action", "delete_everything"),
        ("proposal_id", "p2"),
        ("device_id", "DEV-1002"),
        ("severity", "low"),
        ("title", "t2"),
        ("body", "b2"),
        ("expires_at", datetime(2026, 8, 7, 13, 0, tzinfo=UTC)),
    ]:
        assert not guards.verify_approval_token(token, **{**fields, key: tampered}), key


# --- proposal has no side effects -------------------------------------------


def test_proposal_writes_nothing():
    proposal = make_proposal()
    assert proposal.proposal_id
    assert proposal.approval_token
    assert proposal.expires_at > datetime.now(UTC)
    assert ticket_lines() == []                       # no ticket written
    assert audit.list_receipts() == []                # no receipt written


# --- execution: the only write path -----------------------------------------


def test_valid_approval_creates_exactly_one_ticket_and_receipt():
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    lines = ticket_lines()
    assert len(lines) == 1
    assert lines[0]["ticket_id"] == receipt.ticket_id
    assert lines[0]["action"] == "create_ticket"
    assert lines[0]["device_id"] == "DEV-1001"
    assert lines[0]["approver"] == tickets.DEMO_ACTOR
    receipts = audit.list_receipts()
    assert len(receipts) == 1
    r = receipts[0]
    assert r.proposal_id == proposal.proposal_id
    assert r.ticket_id.startswith("TKT-")
    assert r.actor == tickets.DEMO_ACTOR
    assert r.trace_id == "trace-test-1"
    # payload_sha256 matches the exact persisted ticket record.
    assert r.payload_sha256 == guards.payload_sha256(lines[0])


def test_identical_retry_after_success_is_idempotent():
    """Fresh-audit 2026-08-08, finding 3: the server cannot know whether the
    client received the previous HTTP 200 — there is no acknowledgement
    protocol. A cryptographically valid retry of an already-persisted
    IDENTICAL approval is therefore idempotent: same ticket_id, same
    receipt_id, ZERO additional writes. 'Single use' means one SIDE EFFECT,
    not 'the result can never be returned twice'."""
    proposal = make_proposal()
    first = tickets.execute(approval(proposal))
    second = tickets.execute(approval(proposal))
    assert second.ticket_id == first.ticket_id
    assert second.receipt_id == first.receipt_id
    assert len(ticket_lines()) == 1
    assert len(audit.list_receipts()) == 1


def test_identical_retry_over_http_returns_200_with_same_receipt():
    """The lost-HTTP-ack scenario end to end: execute fully succeeded, the
    200 was lost on the network, the client retries the identical request."""
    proposal = make_proposal()
    client = TestClient(app)
    payload = {
        "proposal_id": proposal.proposal_id,
        "approval_token": proposal.approval_token,
        "approver": "agent-1",
    }
    first = client.post("/approve", json=payload)
    assert first.status_code == 200
    retry = client.post("/approve", json=payload)  # the 200 never arrived
    assert retry.status_code == 200
    assert retry.json()["ticket_id"] == first.json()["ticket_id"]
    assert retry.json()["receipt_id"] == first.json()["receipt_id"]
    assert len(ticket_lines()) == 1
    assert len(audit.list_receipts()) == 1


def test_concurrent_identical_approvals_create_exactly_one_event():
    """Two threads submit the identical valid approval at the same moment.
    The application-owned lock serializes the whole critical section, so
    exactly ONE ApprovalEvent is persisted; the loser observes the winner's
    persisted event and idempotently returns the same receipt."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    proposal = make_proposal()
    payload = {
        "proposal_id": proposal.proposal_id,
        "approval_token": proposal.approval_token,
        "approver": "agent-1",
    }
    barrier = threading.Barrier(2)

    def approve_once(_):
        client = TestClient(app)
        barrier.wait()  # maximize overlap: both requests release together
        return client.post("/approve", json=payload)

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(approve_once, range(2)))

    assert [r.status_code for r in responses] == [200, 200]
    assert responses[0].json()["receipt_id"] == responses[1].json()["receipt_id"]
    assert responses[0].json()["ticket_id"] == responses[1].json()["ticket_id"]
    # Exactly one persisted event: one ticket, one receipt.
    assert len(ticket_lines()) == 1
    assert len(audit.list_receipts()) == 1


def test_one_approval_is_one_persisted_event():
    """Ticket and receipt are two views of ONE authoritative event line."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    lines = [
        json.loads(line)
        for line in audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 1
    assert set(lines[0]) == {
        "proposal_id",
        "approval_token_sha256",
        "ticket",
        "receipt",
    }
    assert lines[0]["approval_token_sha256"] == hashlib.sha256(
        proposal.approval_token.encode("utf-8")
    ).hexdigest()
    assert lines[0]["proposal_id"] == proposal.proposal_id
    assert lines[0]["ticket"]["ticket_id"] == receipt.ticket_id
    assert lines[0]["receipt"]["receipt_id"] == receipt.receipt_id


def test_persistence_failure_leaves_no_partial_state(monkeypatch):
    """Scenario A: the approval event cannot be persisted at all. No ticket
    and no receipt are observable, the proposal is NOT marked executed, and
    the same approval succeeds exactly once when persistence recovers."""
    proposal = make_proposal()
    state = {"fail": True}
    real_append = audit.append_event

    def flaky(event):
        if state["fail"]:
            raise audit.AuditWriteError("disk full (injected)")
        real_append(event)

    monkeypatch.setattr(audit, "append_event", flaky)

    with pytest.raises(audit.AuditWriteError):
        tickets.execute(approval(proposal))
    assert ticket_lines() == []
    assert audit.list_receipts() == []

    state["fail"] = False  # persistence recovers; the retry is NOT a replay
    receipt = tickets.execute(approval(proposal))
    assert len(ticket_lines()) == 1
    assert audit.list_receipts()[0].receipt_id == receipt.receipt_id


def test_persistence_failure_over_http_is_503_then_retry_succeeds(monkeypatch):
    proposal = make_proposal()
    state = {"fail": True}
    real_append = audit.append_event

    def flaky(event):
        if state["fail"]:
            raise audit.AuditWriteError("disk full (injected)")
        real_append(event)

    monkeypatch.setattr(audit, "append_event", flaky)
    client = TestClient(app)
    payload = {
        "proposal_id": proposal.proposal_id,
        "approval_token": proposal.approval_token,
        "approver": "agent-1",
    }

    first = client.post("/approve", json=payload)
    assert first.status_code == 503
    assert first.json()["detail"]["component"] == "approval_store"
    assert ticket_lines() == [] and audit.list_receipts() == []

    state["fail"] = False
    second = client.post("/approve", json=payload)
    assert second.status_code == 200
    assert len(ticket_lines()) == 1


def test_fsync_failure_during_replacement_leaves_authoritative_file_unchanged(
    monkeypatch,
):
    """Scenario B: the temp-file fsync dies mid-replacement. The authoritative
    file is byte-identical to before, and the retry creates exactly one event."""
    import os as os_module

    first = make_proposal(title="First ticket")
    tickets.execute(approval(first))  # one committed event to protect
    before = audit.AUDIT_PATH.read_bytes()

    second = make_proposal(title="Second ticket")
    real_fsync = os_module.fsync
    state = {"fail": True}

    def flaky_fsync(fd):
        if state["fail"]:
            raise OSError("fsync failed (injected)")
        real_fsync(fd)

    monkeypatch.setattr("app.audit.os.fsync", flaky_fsync)
    with pytest.raises(audit.AuditWriteError):
        tickets.execute(approval(second))
    assert audit.AUDIT_PATH.read_bytes() == before  # untouched, not truncated
    assert len(ticket_lines()) == 1

    state["fail"] = False
    tickets.execute(approval(second))
    assert len(ticket_lines()) == 2
    assert len(audit.list_receipts()) == 2


def test_persisted_but_unacknowledged_approval_recovers_idempotently(monkeypatch):
    """Scenario C: the event lands durably but the caller sees a failure
    (fsync error reported after the data was durable / dropped response).
    The retry recovers the EXISTING event: same ticket_id, same receipt,
    still exactly one of each — never a second execution."""
    proposal = make_proposal()
    real_append = audit.append_event

    def ack_lost(event):
        real_append(event)  # durably persisted...
        raise audit.AuditWriteError("acknowledgement lost (injected)")

    monkeypatch.setattr(audit, "append_event", ack_lost)
    client = TestClient(app)
    payload = {
        "proposal_id": proposal.proposal_id,
        "approval_token": proposal.approval_token,
        "approver": "agent-1",
    }

    first = client.post("/approve", json=payload)
    assert first.status_code == 503  # the caller cannot know it landed
    assert len(ticket_lines()) == 1  # ...but it did

    monkeypatch.setattr(audit, "append_event", real_append)
    second = client.post("/approve", json=payload)
    assert second.status_code == 200
    recovered = second.json()
    # Recovery, not re-execution: the original ids, and still exactly one pair.
    assert recovered["ticket_id"] == ticket_lines()[0]["ticket_id"]
    assert len(ticket_lines()) == 1
    assert len(audit.list_receipts()) == 1
    assert audit.list_receipts()[0].receipt_id == recovered["receipt_id"]

    # A THIRD identical attempt is idempotent too: same result, still one event.
    third = client.post("/approve", json=payload)
    assert third.status_code == 200
    assert third.json()["receipt_id"] == recovered["receipt_id"]
    assert len(ticket_lines()) == 1


def test_persisted_but_unacknowledged_approval_recovers_after_expiry(monkeypatch):
    """Scenario C at its hardest: the event landed durably, the ack was lost,
    and the retry arrives AFTER expires_at. Recovery of an already-completed
    operation is not a new execution, so expiry does not apply: the retry
    returns the original receipt, and so does any further identical retry."""
    proposal = make_proposal()
    real_append = audit.append_event

    def ack_lost(event):
        real_append(event)  # durably persisted...
        raise audit.AuditWriteError("acknowledgement lost (injected)")

    monkeypatch.setattr(audit, "append_event", ack_lost)
    with pytest.raises(audit.AuditWriteError):
        tickets.execute(approval(proposal))
    assert len(ticket_lines()) == 1  # ...but it did land

    monkeypatch.setattr(audit, "append_event", real_append)
    late = proposal.expires_at + timedelta(seconds=120)
    recovered = tickets.execute(approval(proposal), now=late)
    assert recovered.ticket_id == ticket_lines()[0]["ticket_id"]
    assert len(ticket_lines()) == 1
    assert [r.receipt_id for r in audit.list_receipts()] == [recovered.receipt_id]

    # Any further identical retry keeps returning the same completed result.
    again = tickets.execute(approval(proposal), now=late)
    assert again.receipt_id == recovered.receipt_id
    assert len(ticket_lines()) == 1


def test_expired_token_with_no_persisted_event_is_still_rejected():
    """The expiry rule is unchanged for NEW executions: no persisted event
    means the late approval is a new execution, and it is rejected."""
    proposal = make_proposal()
    late = proposal.expires_at + timedelta(seconds=120)
    with pytest.raises(tickets.ApprovalError, match="expired"):
        tickets.execute(approval(proposal), now=late)
    assert ticket_lines() == []
    assert audit.list_receipts() == []


def test_altered_token_with_persisted_event_is_rejected(monkeypatch):
    """Signature verification runs BEFORE recovery: a persisted event does
    not turn /approve into an oracle for unsigned requests."""
    proposal = make_proposal()
    real_append = audit.append_event

    def ack_lost(event):
        real_append(event)
        raise audit.AuditWriteError("acknowledgement lost (injected)")

    monkeypatch.setattr(audit, "append_event", ack_lost)
    with pytest.raises(audit.AuditWriteError):
        tickets.execute(approval(proposal))
    assert len(ticket_lines()) == 1
    monkeypatch.setattr(audit, "append_event", real_append)

    with pytest.raises(tickets.ApprovalError, match="invalid"):
        tickets.execute(approval(proposal, token="0" * 64))
    assert len(ticket_lines()) == 1  # nothing new was written or returned


def test_unreadable_event_store_is_structured_503_with_no_execution():
    """A filesystem failure reading the authoritative store must surface as a
    structured 503 naming the component — never a raw OSError 500 — and must
    not execute anything: once the store is readable again, the same approval
    executes exactly once."""
    proposal = make_proposal()
    audit.AUDIT_PATH.mkdir()  # a directory: read_text raises OSError
    client = TestClient(app)
    payload = {
        "proposal_id": proposal.proposal_id,
        "approval_token": proposal.approval_token,
        "approver": "agent-1",
    }

    blocked = client.post("/approve", json=payload)
    assert blocked.status_code == 503
    assert blocked.json()["detail"]["component"] == "approval_store"

    audit.AUDIT_PATH.rmdir()  # store readable again
    ok = client.post("/approve", json=payload)
    assert ok.status_code == 200
    assert len(ticket_lines()) == 1
    assert len(audit.list_receipts()) == 1


def test_audit_route_with_unreadable_store_is_structured_503():
    audit.AUDIT_PATH.mkdir()
    response = TestClient(app).get("/audit")
    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "approval_store"


def test_malformed_event_makes_the_store_corrupt():
    """Fail closed (fresh-audit 2026-08-08, finding 2): an event with a
    valid-looking ticket but an invalid receipt is CORRUPTION of the
    authoritative store — a typed error, never a silently thinner view."""
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()

    bad = json.loads(good_line)
    bad["ticket"]["ticket_id"] = "TKT-looksvalid"
    bad["receipt"]["ticket_id"] = "TKT-looksvalid"
    bad["receipt"]["payload_sha256"] = "not-a-hash"  # invalid receipt half
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad) + "\n")

    with pytest.raises(audit.AuditCorruptionError):
        audit.load_events()
    with pytest.raises(audit.AuditCorruptionError):
        ticket_lines()
    with pytest.raises(audit.AuditCorruptionError):
        audit.list_receipts()


def test_event_with_wrong_but_well_formed_payload_hash_is_corruption():
    """A 64-hex digest is only syntactically valid. If it does not hash the
    ticket half of the same ApprovalEvent, the record is cross-field
    inconsistent and the store is corrupt."""
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()

    bad = json.loads(good_line)
    bad["ticket"]["ticket_id"] = "TKT-looksvalid"
    bad["receipt"]["ticket_id"] = "TKT-looksvalid"
    bad["receipt"]["payload_sha256"] = "f" * 64  # valid shape, wrong content hash
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad) + "\n")

    with pytest.raises(audit.AuditCorruptionError):
        audit.load_events()


def test_unlinked_event_halves_are_corruption():
    """Both halves individually valid but disagreeing on ticket_id — the
    linkage validator rejects the record, which makes the store corrupt."""
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()

    bad = json.loads(good_line)
    bad["receipt"]["ticket_id"] = "TKT-someoneelse"
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad) + "\n")

    with pytest.raises(audit.AuditCorruptionError):
        audit.load_events()


@pytest.mark.parametrize(
    ("half", "field", "value", "rehash"),
    [
        # Receipt-half mutations: the payload hash still covers the untouched
        # ticket, so each rejection below is the linkage validator's own work.
        ("receipt", "proposal_id", "someone-elses-proposal", False),
        ("receipt", "ticket_id", "TKT-someoneelse", False),
        ("receipt", "trace_id", "trace-forged", False),
        ("receipt", "actor", "forged-admin", False),
        ("receipt", "executed_at", "2030-01-01T00:00:00+00:00", False),
        # Ticket-half mutations: payload_sha256 is RECOMPUTED over the mutated
        # ticket so the hash check passes and only the linkage rule can reject.
        ("ticket", "proposal_id", "someone-elses-proposal", True),
        ("ticket", "action", "delete_everything", True),
        ("ticket", "approver", "forged-admin", True),
        ("ticket", "trace_id", "trace-forged", True),
        ("ticket", "created_at", "2030-01-01T00:00:00+00:00", True),
    ],
)
def test_any_linked_metadata_mismatch_makes_the_store_corrupt(
    half, field, value, rehash
):
    """Every cross-linked ApprovalEvent field is load-bearing: a mismatch in
    ANY of them — proposal ids, ticket id, trace id, actor/approver,
    executed_at/created_at, action — makes the record invalid, and an invalid
    authoritative record makes the whole store corrupt (typed error), never
    a silently thinner view."""
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()

    bad = json.loads(good_line)
    bad[half][field] = value
    if rehash:
        bad["receipt"]["payload_sha256"] = guards.payload_sha256(bad["ticket"])
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad) + "\n")

    with pytest.raises(audit.AuditCorruptionError):
        audit.load_events()


def test_torn_tail_makes_the_store_corrupt():
    """A half-written trailing record (pre-atomic-writer legacy, disk fault)
    is a non-blank malformed authoritative record: the store is corrupt and
    every dependent read fails typed rather than pretending history is clean."""
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write('{"proposal_id": "abc", "ticket": {"ticket_id": "TKT-torn"')  # torn

    with pytest.raises(audit.AuditCorruptionError):
        audit.load_events()


def test_blank_lines_are_not_corruption():
    """Blank/whitespace-only lines carry no record and stay ignorable."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write("\n   \n")
    assert [r.receipt_id for r in audit.list_receipts()] == [receipt.receipt_id]


# --- corruption fails closed end to end (fresh-audit 2026-08-08, finding 2) --


CORRUPT_LINE = '{"not": "an approval event"}\n'


def _corrupt_the_store() -> None:
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(CORRUPT_LINE)


def _duplicate_the_only_event(*, conflicting: bool) -> bytes:
    """Append a second individually valid event with the same proposal_id."""
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()
    duplicate = json.loads(good_line)
    if conflicting:
        duplicate["ticket"]["title"] = "Conflicting persisted title"
        duplicate["receipt"]["payload_sha256"] = guards.payload_sha256(
            duplicate["ticket"]
        )
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(duplicate) + "\n")
    return audit.AUDIT_PATH.read_bytes()


def test_non_utf8_store_load_fails_as_corruption():
    original = b"\xff\n"
    audit.AUDIT_PATH.write_bytes(original)

    with pytest.raises(audit.AuditCorruptionError):
        audit.load_events()
    assert audit.AUDIT_PATH.read_bytes() == original


def test_non_utf8_store_endpoints_are_structured_503_and_preserve_bytes():
    proposal = make_proposal()
    original = b"\xff\n"
    audit.AUDIT_PATH.write_bytes(original)
    client = TestClient(app)

    read = client.get("/audit")
    assert read.status_code == 503
    assert read.json()["detail"]["component"] == "approval_store"
    assert audit.AUDIT_PATH.read_bytes() == original

    write = client.post(
        "/approve",
        json={
            "proposal_id": proposal.proposal_id,
            "approval_token": proposal.approval_token,
            "approver": "agent-1",
        },
    )
    assert write.status_code == 503
    assert write.json()["detail"]["component"] == "approval_store"
    assert audit.AUDIT_PATH.read_bytes() == original


@pytest.mark.parametrize("conflicting", [False, True])
def test_duplicate_proposal_id_events_make_store_corrupt(conflicting):
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    _duplicate_the_only_event(conflicting=conflicting)

    with pytest.raises(audit.AuditCorruptionError, match="duplicate proposal_id"):
        audit.load_events()


def test_duplicate_store_endpoints_are_structured_503_and_preserve_bytes():
    completed = make_proposal()
    tickets.execute(approval(completed))
    original = _duplicate_the_only_event(conflicting=True)
    client = TestClient(app)

    read = client.get("/audit")
    assert read.status_code == 503
    assert read.json()["detail"]["component"] == "approval_store"
    assert audit.AUDIT_PATH.read_bytes() == original

    write = client.post(
        "/approve",
        json={
            "proposal_id": completed.proposal_id,
            "approval_token": completed.approval_token,
            "approver": "agent-1",
        },
    )
    assert write.status_code == 503
    assert write.json()["detail"]["component"] == "approval_store"
    assert audit.AUDIT_PATH.read_bytes() == original


def test_append_event_cannot_create_a_duplicate_proposal_id():
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    event, = audit.load_events()
    original = audit.AUDIT_PATH.read_bytes()

    with pytest.raises(audit.AuditCorruptionError, match="duplicate proposal_id"):
        audit.append_event(event)
    assert audit.AUDIT_PATH.read_bytes() == original


def test_manual_duplicate_removal_restores_completed_idempotent_retry():
    proposal = make_proposal()
    first = tickets.execute(approval(proposal))
    _duplicate_the_only_event(conflicting=True)

    with pytest.raises(audit.AuditCorruptionError):
        tickets.execute(approval(proposal))

    first_line = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()[0]
    audit.AUDIT_PATH.write_text(first_line + "\n", encoding="utf-8")

    recovered = tickets.execute(approval(proposal))
    assert recovered.ticket_id == first.ticket_id
    assert recovered.receipt_id == first.receipt_id
    assert len(audit.load_events()) == 1


def test_corrupt_store_load_fails_typed():
    """Test A: one valid + one corrupt line -> typed corruption error, and
    the corruption error is an AuditStoreError so it maps to 503."""
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    _corrupt_the_store()
    with pytest.raises(audit.AuditCorruptionError) as excinfo:
        audit.load_events()
    assert isinstance(excinfo.value, audit.AuditStoreError)


def test_corrupt_store_audit_route_is_structured_503():
    """Test B."""
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    _corrupt_the_store()
    response = TestClient(app).get("/audit")
    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "approval_store"


def test_corrupt_store_blocks_new_approval_and_preserves_file_bytes():
    """Tests C + D: while corruption exists, /approve is a structured 503,
    nothing is executed, and the authoritative file — including the corrupt
    line, which is evidence — is byte-for-byte unchanged."""
    first = make_proposal(title="First ticket")
    tickets.execute(approval(first))
    _corrupt_the_store()
    before = audit.AUDIT_PATH.read_bytes()

    second = make_proposal(title="Second ticket")
    response = TestClient(app).post(
        "/approve",
        json={
            "proposal_id": second.proposal_id,
            "approval_token": second.approval_token,
            "approver": "agent-1",
        },
    )
    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "approval_store"
    assert audit.AUDIT_PATH.read_bytes() == before  # corrupt evidence intact


def test_manual_corruption_removal_lets_the_same_approval_execute_once():
    """Test E: quarantine/repair is manual and out of scope — but once the
    corrupt line is removed by hand, the SAME approval executes exactly once."""
    first = make_proposal(title="First ticket")
    tickets.execute(approval(first))
    _corrupt_the_store()

    second = make_proposal(title="Second ticket")
    client = TestClient(app)
    payload = {
        "proposal_id": second.proposal_id,
        "approval_token": second.approval_token,
        "approver": "agent-1",
    }
    assert client.post("/approve", json=payload).status_code == 503

    # Manual repair: strip the corrupt line, keep the valid record.
    kept = [
        line
        for line in audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and line + "\n" != CORRUPT_LINE
    ]
    audit.AUDIT_PATH.write_text("".join(l + "\n" for l in kept), encoding="utf-8")

    ok = client.post("/approve", json=payload)
    assert ok.status_code == 200
    assert len(ticket_lines()) == 2
    # Exactly one side effect: an identical retry is idempotent, no third write.
    retry = client.post("/approve", json=payload)
    assert retry.status_code == 200
    assert retry.json()["receipt_id"] == ok.json()["receipt_id"]
    assert len(ticket_lines()) == 2


def test_restart_readback_yields_one_linked_pair():
    """Scenario E: after a simulated process restart (in-memory state gone),
    the store still reads back exactly one linked ticket + receipt."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))

    tickets.reset_state()  # simulate restart: process-lifetime proposals gone

    events = audit.load_events()
    assert len(events) == 1
    event = events[0]
    assert event.ticket.ticket_id == receipt.ticket_id == event.receipt.ticket_id
    assert event.proposal_id == proposal.proposal_id
    assert event.receipt.receipt_id == receipt.receipt_id
    # And the derived views agree with each other.
    assert [t["ticket_id"] for t in ticket_lines()] == [receipt.ticket_id]
    assert [r.receipt_id for r in audit.list_receipts()] == [receipt.receipt_id]


def test_client_supplied_approver_is_not_recorded_as_identity():
    """Codex P1 regression: `approver` is unauthenticated wire text, kept for
    compatibility and ignored for identity. The persisted actor is always the
    server-owned demo label, and the forged value lands nowhere."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal, approver="forged-admin"))
    assert receipt.actor == tickets.DEMO_ACTOR == "unauthenticated_demo_approver"
    assert ticket_lines()[0]["approver"] == tickets.DEMO_ACTOR
    persisted = audit.AUDIT_PATH.read_text(encoding="utf-8")
    assert "forged-admin" not in persisted


def test_expired_token_fails():
    proposal = make_proposal()
    late = datetime.now(UTC) + timedelta(seconds=601)
    with pytest.raises(tickets.ApprovalError, match="expired"):
        tickets.execute(approval(proposal), now=late)
    assert ticket_lines() == []


def test_expired_unexecuted_proposals_are_reaped_when_next_proposal_is_minted():
    stale = datetime.now(UTC) - timedelta(days=1)
    expired_ids = {
        make_proposal(now=stale, trace_id=f"expired-{i}").proposal_id
        for i in range(100)
    }

    active = make_proposal()

    assert expired_ids.isdisjoint(tickets._PROPOSALS)
    assert set(tickets._PROPOSALS) == {active.proposal_id}


def test_non_expired_proposal_survives_reaping_and_remains_approvable():
    active = make_proposal()

    make_proposal(now=datetime.now(UTC))  # triggers deterministic reaping
    receipt = tickets.execute(approval(active))

    assert receipt.proposal_id == active.proposal_id
    assert len(audit.load_events()) == 1


def test_reaped_expired_proposal_without_completed_event_cannot_execute():
    stale = datetime.now(UTC) - timedelta(days=1)
    expired = make_proposal(now=stale)
    make_proposal()  # triggers deterministic reaping

    with pytest.raises(tickets.ApprovalError, match="unknown proposal_id"):
        tickets.execute(approval(expired))

    assert audit.load_events() == []


def test_completed_retry_recovers_from_authoritative_event_after_pending_state_is_gone():
    proposal = make_proposal()
    first = tickets.execute(approval(proposal))
    assert proposal.proposal_id not in tickets._PROPOSALS

    tickets.reset_state()  # process restart: only the authoritative event remains
    recovered = tickets.execute(approval(proposal), now=proposal.expires_at + timedelta(days=1))

    assert recovered.ticket_id == first.ticket_id
    assert recovered.receipt_id == first.receipt_id
    assert len(audit.load_events()) == 1


def test_reaping_waits_for_an_active_execute_critical_section(monkeypatch):
    proposal = make_proposal()
    entered_append = threading.Event()
    release_append = threading.Event()
    real_append = audit.append_event

    def blocking_append(event):
        entered_append.set()
        assert release_append.wait(timeout=2)
        real_append(event)

    monkeypatch.setattr(audit, "append_event", blocking_append)
    with ThreadPoolExecutor(max_workers=2) as pool:
        executing = pool.submit(tickets.execute, approval(proposal))
        assert entered_append.wait(timeout=2)
        reaping = pool.submit(
            make_proposal,
            now=proposal.expires_at + timedelta(seconds=1),
            trace_id="reaper",
        )
        time.sleep(0.05)
        assert not reaping.done()
        assert proposal.proposal_id in tickets._PROPOSALS
        release_append.set()
        receipt = executing.result(timeout=2)
        reaping.result(timeout=2)

    assert receipt.proposal_id == proposal.proposal_id
    assert len(audit.load_events()) == 1


def test_tampered_stored_inputs_invalidate_approval():
    proposal = make_proposal()
    # Simulate post-approval mutation of the proposal inputs.
    stored = tickets._PROPOSALS[proposal.proposal_id]
    stored["proposal"] = stored["proposal"].model_copy(update={"severity": "high"})
    with pytest.raises(tickets.ApprovalError, match="invalid for these proposal inputs"):
        tickets.execute(approval(proposal))
    assert ticket_lines() == []


def test_fabricated_token_fails():
    proposal = make_proposal()
    with pytest.raises(tickets.ApprovalError, match="invalid"):
        tickets.execute(approval(proposal, token="0" * 64))
    assert ticket_lines() == []


def test_unknown_proposal_fails():
    with pytest.raises(tickets.ApprovalError, match="unknown proposal_id"):
        tickets.execute(
            ApprovalRequest(proposal_id="nope", approval_token="x", approver="a")
        )
    assert ticket_lines() == []


def test_token_for_wrong_proposal_fails():
    first = make_proposal()
    second = make_proposal(title="Different ticket")
    with pytest.raises(tickets.ApprovalError, match="invalid"):
        tickets.execute(approval(second, token=first.approval_token))
    assert ticket_lines() == []


# --- HTTP surface ------------------------------------------------------------


def test_approve_route_performs_zero_llm_calls(monkeypatch):
    """Poison the pipeline factory: if /approve touched any model machinery,
    this would raise. Approval succeeds anyway — the path is model-free."""
    import app.main as main

    def explode():
        raise AssertionError("/approve must never build the pipeline or call a model")

    monkeypatch.setattr(main, "get_pipeline", explode)
    proposal = make_proposal()
    client = TestClient(app)
    response = client.post(
        "/approve",
        json={
            "proposal_id": proposal.proposal_id,
            "approval_token": proposal.approval_token,
            "approver": "agent-1",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["ticket_id"].startswith("TKT-")
    assert body["proposal_id"] == proposal.proposal_id


def test_approve_route_rejections_are_403():
    proposal = make_proposal()
    client = TestClient(app)
    bad = client.post(
        "/approve",
        json={
            "proposal_id": proposal.proposal_id,
            "approval_token": "f" * 64,
            "approver": "agent-1",
        },
    )
    assert bad.status_code == 403
    assert ticket_lines() == []


# --- misconfiguration is a 503, never a 500 ----------------------------------
#
# Both branches are configuration errors, so both must name the variable an
# operator has to set. The Anthropic branch is a regression guard: the SDK
# constructs happily with api_key=None and only fails when the request is
# built, as a bare AnthropicError the adapter does not translate — which
# surfaced as an opaque 500 on the most likely demo-day misconfiguration.


def chat_status_without(monkeypatch, present: dict[str, str]) -> tuple[int, str]:
    """POST /chat with exactly `present` credentials in the environment."""
    import app.main as main

    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "VOYAGE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in present.items():
        monkeypatch.setenv(name, value)
    main.get_pipeline.cache_clear()
    try:
        response = TestClient(app).post(
            "/chat", json={"session_id": "s1", "message": "Why does the X200 overheat?"}
        )
    finally:
        main.get_pipeline.cache_clear()
    return response.status_code, str(response.json()["detail"])


def test_missing_model_credential_is_503_naming_the_variable(monkeypatch):
    status, detail = chat_status_without(monkeypatch, present={})
    assert status == 503
    assert "ANTHROPIC_API_KEY" in detail


def test_missing_embedding_credential_is_503_naming_the_variable(monkeypatch):
    # A model key present, no embedding key: the next thing to fail must also
    # be a 503, not a crash. No network — client construction only.
    status, detail = chat_status_without(
        monkeypatch, present={"ANTHROPIC_API_KEY": "sentinel-not-a-real-key"}
    )
    assert status == 503
    assert "OPENAI_API_KEY" in detail


def test_devices_route():
    client = TestClient(app)
    ok = client.get("/devices/DEV-1001")
    assert ok.status_code == 200
    assert ok.json()["device_id"] == "DEV-1001"
    missing = client.get("/devices/DEV-9999")
    assert missing.status_code == 404


def test_audit_route_lists_receipts():
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    client = TestClient(app)
    listed = client.get("/audit").json()
    assert [r["receipt_id"] for r in listed] == [receipt.receipt_id]
    assert listed[0]["payload_sha256"] == receipt.payload_sha256


# --- parser-boundary corruption: the AUTHORITATIVE store fails CLOSED --------
#
# The audit store is AUTHORITATIVE. Any malformed content reaching its JSON
# parsing boundary must become AuditCorruptionError -> structured 503, with the
# corrupt bytes left exactly as found (they are evidence). This is the deliberate
# opposite of the DERIVED embedding cache, where malformed content is a cache
# miss and is rebuilt — see tests/test_retrieval.py.
#
# Under the parser, json.loads has three distinct malformed-content failure
# modes; each is reproduced below rather than assumed.

AUDIT_DEEP_NEST_DEPTH = 3000  # exceeds the JSON scanner's recursion headroom
AUDIT_BIG_INT_DIGITS = 5000  # > sys.get_int_max_str_digits() default of 4300


def deeply_nested_audit_line() -> str:
    return "[" * AUDIT_DEEP_NEST_DEPTH + "]" * AUDIT_DEEP_NEST_DEPTH


def giant_numeric_audit_line() -> str:
    return '{"proposal_id":' + "1" * AUDIT_BIG_INT_DIGITS + "}"


def test_audit_parser_failure_modes_are_genuinely_distinct():
    """The premise: these three payloads fail json.loads in three different
    ways, and only one of them is a JSONDecodeError."""
    with pytest.raises(RecursionError):
        json.loads(deeply_nested_audit_line())
    with pytest.raises(ValueError) as big:
        json.loads(giant_numeric_audit_line())
    assert not isinstance(big.value, json.JSONDecodeError)
    with pytest.raises(json.JSONDecodeError):
        json.loads("{not json")


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(deeply_nested_audit_line(), id="deep_nesting_RecursionError"),
        pytest.param(giant_numeric_audit_line(), id="giant_int_ValueError"),
        pytest.param("{not json", id="malformed_json"),
    ],
)
def test_unparseable_audit_record_is_corruption_and_preserves_bytes(line):
    """A. / C. Every parser failure mode is typed corruption, never a raw
    exception and never a silently empty store."""
    original = (line + "\n").encode("utf-8")
    audit.AUDIT_PATH.write_bytes(original)

    for reader in (audit.load_events, audit.list_receipts, audit.list_tickets):
        with pytest.raises(audit.AuditCorruptionError):
            reader()
    assert audit.AUDIT_PATH.read_bytes() == original  # evidence preserved


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(deeply_nested_audit_line(), id="deep_nesting_RecursionError"),
        pytest.param(giant_numeric_audit_line(), id="giant_int_ValueError"),
    ],
)
def test_unparseable_audit_store_read_endpoint_is_structured_503(line):
    """A. GET /audit must be a structured 503, never HTTP 500."""
    original = (line + "\n").encode("utf-8")
    audit.AUDIT_PATH.write_bytes(original)

    response = TestClient(app).get("/audit")

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "approval_store"
    assert audit.AUDIT_PATH.read_bytes() == original


@pytest.mark.parametrize(
    "line",
    [
        pytest.param(deeply_nested_audit_line(), id="deep_nesting_RecursionError"),
        pytest.param(giant_numeric_audit_line(), id="giant_int_ValueError"),
    ],
)
def test_unparseable_audit_store_blocks_approval_with_zero_writes(line):
    """B. POST /approve over a corrupt authoritative store: structured 503, no
    new record, and the corrupt bytes untouched — a corrupt store is never
    rewritten, so nothing can be appended past the corruption."""
    proposal = make_proposal()
    original = (line + "\n").encode("utf-8")
    audit.AUDIT_PATH.write_bytes(original)

    response = TestClient(app).post(
        "/approve",
        json={
            "proposal_id": proposal.proposal_id,
            "approval_token": proposal.approval_token,
            "approver": "agent-1",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "approval_store"
    assert audit.AUDIT_PATH.read_bytes() == original  # zero writes, bytes intact


def test_valid_audit_store_still_loads_after_the_parser_widening(tmp_path):
    """F. The widened except clause must not swallow healthy loads."""
    proposal = make_proposal()
    client = TestClient(app)

    approved = client.post(
        "/approve",
        json={
            "proposal_id": proposal.proposal_id,
            "approval_token": proposal.approval_token,
            "approver": "agent-1",
        },
    )

    assert approved.status_code == 200
    assert len(audit.load_events()) == 1
    assert len(audit.list_receipts()) == 1
    assert len(audit.list_tickets()) == 1
    assert client.get("/audit").status_code == 200
