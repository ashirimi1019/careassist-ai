"""The approval boundary: HMAC binding, single-use execution, audit receipts.

Every rejection case must be 403-with-zero-writes; only a valid approval may
write, exactly once. The /approve path performs zero LLM calls — proven by
poisoning the pipeline factory and approving anyway.
"""

import json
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


def test_replay_fails_with_zero_additional_writes():
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    with pytest.raises(tickets.ApprovalError, match="single-use"):
        tickets.execute(approval(proposal))
    assert len(ticket_lines()) == 1
    assert len(audit.list_receipts()) == 1


def test_concurrent_replay_exactly_one_succeeds():
    """Codex P0 regression: two threads submit the identical valid approval
    at the same moment. The application-owned lock serializes the whole
    critical section, so exactly one writes and the other fails closed as a
    replay — deterministically, whichever thread wins the race."""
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

    assert sorted(r.status_code for r in responses) == [200, 403]
    rejected = next(r for r in responses if r.status_code == 403)
    assert "single-use" in rejected.json()["detail"]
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
    assert set(lines[0]) == {"proposal_id", "ticket", "receipt"}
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

    # And a THIRD attempt is now an ordinary replay: 403, still one event.
    third = client.post("/approve", json=payload)
    assert third.status_code == 403
    assert len(ticket_lines()) == 1


def test_persisted_but_unacknowledged_approval_recovers_after_expiry(monkeypatch):
    """Scenario C at its hardest: the event landed durably, the ack was lost,
    and the retry arrives AFTER expires_at. Recovery of an already-completed
    operation is not a new execution, so expiry does not apply: the retry
    returns the original receipt. A further retry is an ordinary replay."""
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

    # Acknowledged now — the next identical retry is a replay, not recovery.
    with pytest.raises(tickets.ApprovalError, match="single-use"):
        tickets.execute(approval(proposal), now=late)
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


def test_malformed_event_exposes_neither_ticket_nor_receipt():
    """Scenario D: an event with a valid-looking ticket but an invalid
    receipt must vanish from BOTH views — never a partial approval."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()

    bad = json.loads(good_line)
    bad["ticket"]["ticket_id"] = "TKT-looksvalid"
    bad["receipt"]["ticket_id"] = "TKT-looksvalid"
    bad["receipt"]["payload_sha256"] = "not-a-hash"  # invalid receipt half
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad) + "\n")

    assert [t["ticket_id"] for t in ticket_lines()] == [receipt.ticket_id]
    assert [r.receipt_id for r in audit.list_receipts()] == [receipt.receipt_id]


def test_event_with_wrong_but_well_formed_payload_hash_exposes_neither_view():
    """A 64-hex digest is only syntactically valid. If it does not hash the
    ticket half of the same ApprovalEvent, the receipt is invalid and the
    whole event must disappear from both derived views."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()

    bad = json.loads(good_line)
    bad["ticket"]["ticket_id"] = "TKT-looksvalid"
    bad["receipt"]["ticket_id"] = "TKT-looksvalid"
    bad["receipt"]["payload_sha256"] = "f" * 64  # valid shape, wrong content hash
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad) + "\n")

    assert [t["ticket_id"] for t in ticket_lines()] == [receipt.ticket_id]
    assert [r.receipt_id for r in audit.list_receipts()] == [receipt.receipt_id]


def test_unlinked_event_halves_are_rejected_wholly():
    """Scenario D variant: both halves individually valid but disagreeing on
    ticket_id — the linkage validator rejects the whole event."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()

    bad = json.loads(good_line)
    bad["receipt"]["ticket_id"] = "TKT-someoneelse"
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad) + "\n")

    assert [t["ticket_id"] for t in ticket_lines()] == [receipt.ticket_id]
    assert [r.receipt_id for r in audit.list_receipts()] == [receipt.receipt_id]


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
def test_any_linked_metadata_mismatch_invalidates_the_whole_event(
    half, field, value, rehash
):
    """Every cross-linked ApprovalEvent field is load-bearing: a mismatch in
    ANY of them — proposal ids, ticket id, trace id, actor/approver,
    executed_at/created_at, action — makes the ENTIRE event invalid, and
    neither list_tickets() nor list_receipts() may expose either half."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    good_line, = audit.AUDIT_PATH.read_text(encoding="utf-8").splitlines()

    bad = json.loads(good_line)
    bad[half][field] = value
    if rehash:
        bad["receipt"]["payload_sha256"] = guards.payload_sha256(bad["ticket"])
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(bad) + "\n")

    assert [t["ticket_id"] for t in ticket_lines()] == [receipt.ticket_id]
    assert [r.receipt_id for r in audit.list_receipts()] == [receipt.receipt_id]


def test_torn_tail_does_not_corrupt_earlier_events():
    """A half-written trailing record (pre-atomic-writer legacy, disk fault)
    is excluded wholly; the valid earlier event stays fully linked."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))
    with audit.AUDIT_PATH.open("a", encoding="utf-8") as fh:
        fh.write('{"proposal_id": "abc", "ticket": {"ticket_id": "TKT-torn"')  # torn

    assert [t["ticket_id"] for t in ticket_lines()] == [receipt.ticket_id]
    assert [r.ticket_id for r in audit.list_receipts()] == [receipt.ticket_id]


def test_restart_readback_yields_one_linked_pair():
    """Scenario E: after a simulated process restart (in-memory state gone),
    the store still reads back exactly one linked ticket + receipt."""
    proposal = make_proposal()
    receipt = tickets.execute(approval(proposal))

    tickets.reset_state()  # simulate restart: proposals + replay set gone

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
