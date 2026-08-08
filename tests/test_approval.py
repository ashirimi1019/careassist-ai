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
    """Fresh proposal state and tmp ticket/audit files for every test."""
    tickets.reset_state()
    monkeypatch.setattr(tickets, "TICKETS_PATH", tmp_path / "tickets.jsonl")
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
    path = tickets.TICKETS_PATH
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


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
    assert lines[0]["approver"] == "agent-1"
    receipts = audit.list_receipts()
    assert len(receipts) == 1
    r = receipts[0]
    assert r.proposal_id == proposal.proposal_id
    assert r.ticket_id.startswith("TKT-")
    assert r.actor == "agent-1"
    assert r.trace_id == "trace-test-1"
    # payload_sha256 matches the exact written ticket record.
    assert r.payload_sha256 == guards.payload_sha256(lines[0])


def test_replay_fails_with_zero_additional_writes():
    proposal = make_proposal()
    tickets.execute(approval(proposal))
    with pytest.raises(tickets.ApprovalError, match="single-use"):
        tickets.execute(approval(proposal))
    assert len(ticket_lines()) == 1
    assert len(audit.list_receipts()) == 1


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
