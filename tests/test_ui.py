"""M8: the static demo UI and the GET / route.

Two kinds of assertion here, deliberately:

1. HTTP-level — the page is served, /docs and /openapi.json still resolve,
   and rendering a proposal writes nothing while a separate POST /approve
   does. That is the two-call boundary as the UI actually drives it.
2. Source-level — the page's approval request is reachable only from a click
   delegate, no secret or configuration value is baked into the markup, and
   the whole page contains exactly two POST call sites. There is no browser
   in this suite, so these are structural guards on the shipped file rather
   than behavioral ones; they are cheap and they fail loudly if someone later
   wires approval into rendering.
"""

import re

import pytest
from fastapi.testclient import TestClient

from app import audit, llm
from app.config import settings
from app.main import INDEX_HTML, app
from app.schemas import (
    ApprovalRequest,
    AuditReceipt,
    ChatResponse,
    Citation,
    Metering,
    TicketProposal,
)
from app.tools import tickets


@pytest.fixture(autouse=True)
def isolated_stores(tmp_path, monkeypatch):
    tickets.reset_state()
    monkeypatch.setattr(audit, "AUDIT_PATH", tmp_path / "audit.jsonl")
    yield
    tickets.reset_state()


@pytest.fixture(scope="module")
def page() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


def script(page: str) -> str:
    """The inline <script> body — where every source-level guard applies."""
    start = page.index("<script>") + len("<script>")
    return page[start : page.index("</script>", start)]


def function_body(source: str, name: str) -> str:
    """Source of one top-level function, up to the next top-level function."""
    start = source.index(f"function {name}(")
    end = source.find("\nfunction ", start + 1)
    return source[start:] if end == -1 else source[start:end]


# --- the route ---------------------------------------------------------------


def test_index_serves_the_ui():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>CareAssist AI</title>" in response.text
    # BYTES, not text: FileResponse streams the file verbatim, so the route's
    # contract is body bytes == file bytes. Comparing decoded text would apply
    # Python's universal-newline translation to the file side only, making the
    # assertion pass on an LF checkout and fail on a CRLF one (git
    # core.autocrlf=true on Windows) even though the route is correct.
    assert response.content == INDEX_HTML.read_bytes()


def test_index_makes_no_model_calls(monkeypatch):
    """Poison the pipeline factory: serving the page must not touch it."""
    import app.main as main

    def explode():
        raise AssertionError("GET / must never build the pipeline")

    monkeypatch.setattr(main, "get_pipeline", explode)
    assert TestClient(app).get("/").status_code == 200


def test_docs_and_openapi_still_available():
    client = TestClient(app)
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    # Mounting StaticFiles at "/" would have shadowed these; FileResponse does not.
    for path in ("/", "/chat", "/approve", "/audit", "/healthz", "/devices/{device_id}"):
        assert path in paths


# --- controls the demo depends on -------------------------------------------


def test_page_contains_the_required_controls(page):
    for marker in ('id="composer"', 'id="message"', 'id="send"', 'id="transcript"'):
        assert marker in page, marker
    body = script(page)
    # Approve/Reject are built when a proposal arrives, so they live in the script.
    assert 'approveButton.dataset.action = "approve"' in body
    assert 'rejectButton.dataset.action = "reject"' in body
    assert 'el("button", "primary", "Approve' in body
    assert 'el("button", "danger", "Reject")' in body


def test_every_response_state_has_a_visual_treatment(page):
    for state in ("answered", "refused", "awaiting_approval", "approved", "dismissed", "error"):
        assert f'.turn[data-state="{state}"]' in page, state
    body = script(page)
    # answered / refused / awaiting_approval come straight off ChatResponse.status
    assert 'CHAT_STATES = ["answered", "refused", "awaiting_approval"]' in body
    assert "setState(turn, data.status)" in body
    # the two client-side outcomes are set explicitly
    assert 'setState(turn, "approved"' in body
    assert 'setState(turn, "dismissed"' in body
    assert 'setState(turn, "error")' in body


def test_trace_renders_every_metering_field(page):
    body = script(page)
    for field in Metering.model_fields:
        assert f"m.{field}" in body, f"engineering trace omits metering.{field}"
    assert "data.guardrails" in body
    assert "data.trace_id" in body


# --- approval is explicit ----------------------------------------------------


def test_approval_endpoint_is_called_from_exactly_one_place(page):
    body = script(page)
    assert body.count('"/approve"') == 1
    assert '"/approve"' in function_body(body, "approveProposal")


def test_rendering_a_proposal_cannot_approve_it(page):
    body = script(page)
    render = function_body(body, "renderProposal")
    assert '"/approve"' not in render
    assert "approveProposal" not in render
    assert "postJson" not in render


def test_approve_runs_only_from_an_explicit_click(page):
    body = script(page)
    calls = [m.start() for m in re.finditer(r"approveProposal\(", body)]
    assert len(calls) == 2, "approveProposal must be defined once and called once"
    definition, invocation = calls
    assert body.startswith("function approveProposal(", definition - len("function "))
    delegate = body.index('document.addEventListener("click"')
    assert invocation > delegate, "the only call must sit inside the click delegate"
    assert 'if (action === "approve")' in body


def test_reject_issues_no_request(page):
    body = script(page)
    reject = function_body(body, "rejectProposal")
    for forbidden in ("fetch(", "postJson", "/approve", "XMLHttpRequest", "sendBeacon"):
        assert forbidden not in reject, forbidden
    assert "TOKENS.delete" in reject


def test_nothing_issues_a_request_on_page_load(page):
    """Both request paths are reachable only from a user gesture.

    /approve from the click delegate (asserted above), /chat from the form's
    submit handler. Neither function is invoked at the top level, so loading
    the page performs no request of any kind.
    """
    body = script(page)
    calls = [m.start() for m in re.finditer(r"sendMessage\(", body)]
    assert len(calls) == 2, "sendMessage must be defined once and called once"
    submit = body.index('composer.addEventListener("submit"')
    assert calls[1] > submit, "the only call must sit inside the submit handler"


def test_approval_token_never_leaves_js_memory(page):
    """The token may sit in a Map for the demo. It may not be persisted."""
    body = script(page)
    assert "TOKENS = new Map()" in body
    for sink in (
        "localStorage",
        "sessionStorage",
        "document.cookie",
        "URLSearchParams",
        "location.search",
        "location.hash",
        "history.pushState",
        "window.name",
        "console.log",
        "console.error",
        "console.warn",
        "setAttribute",
    ):
        assert sink not in page, f"token could leak via {sink}"


def test_single_html_sink_is_escaped_first(page):
    """Exactly one innerHTML assignment, and it cannot carry model HTML."""
    body = script(page)
    assert body.count("innerHTML") == 1
    assert "answer.innerHTML = renderAnswerHtml(data.answer_markdown);" in body
    for sink in ("outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function("):
        assert sink not in page, sink
    # escape runs first; the bold pass can only ever wrap already-escaped text,
    # and its capture class excludes nothing that could reopen a tag.
    render = function_body(body, "renderAnswerHtml")
    assert "escapeHtml(" in render, "the answer renderer must escape its input"
    assert render.index("escapeHtml(") < render.index(".replace("), "escape must run first"
    assert '"<strong>$1</strong>"' in render


def test_ui_reads_only_fields_that_exist_on_the_schemas(page):
    """Anti-drift: every field the page reads must exist on the model.

    Renaming a schema field without touching the UI fails here rather than
    silently rendering "undefined" in the demo.
    """
    body = script(page)

    def check(source: str, var: str, known: set[str], least: int) -> None:
        got = {m.group(1) for m in re.finditer(rf"\b{var}\.([a-z_][a-z0-9_]*)\b", source)}
        # Non-empty guard: a subset assertion over an empty set proves nothing,
        # so a renamed function or a drifting regex must fail here, not pass.
        assert len(got) >= least, f"only found {var}.* accesses: {got}"
        assert not got - known, f"{var} reads fields that do not exist: {got - known}"

    check(function_body(body, "renderTrace"), "m", set(Metering.model_fields), 11)
    check(function_body(body, "renderProposal"), "proposal", set(TicketProposal.model_fields), 6)
    check(function_body(body, "renderReceipt"), "receipt", set(AuditReceipt.model_fields), 7)
    check(function_body(body, "renderCitations"), "c", set(Citation.model_fields), 4)
    # `data` is a ChatResponse on the /chat path and an AuditReceipt on /approve.
    check(body, "data", set(ChatResponse.model_fields) | set(AuditReceipt.model_fields), 7)


def test_approve_request_body_matches_the_approval_schema(page):
    """The POST /approve payload carries exactly ApprovalRequest's fields.

    ApprovalRequest forbids extra fields, so a stray key is a 422 in the demo.
    """
    approve = function_body(script(page), "approveProposal")
    payload = approve[approve.index('postJson("/approve"') : approve.index("})")]
    sent = {m.group(1) for m in re.finditer(r"^\s*([a-z_]+):", payload, re.MULTILINE)}
    assert sent == set(ApprovalRequest.model_fields)


def test_page_has_exactly_two_post_call_sites(page):
    body = script(page)
    assert body.count("fetch(") == 1  # the single postJson helper
    assert body.count("postJson(") == 3  # definition + /chat + /approve
    assert body.count("XMLHttpRequest") == 0
    assert body.count("sendBeacon") == 0


# --- nothing sensitive is rendered -------------------------------------------


def test_no_secret_or_config_value_is_rendered(page):
    # The signing key itself, and the prompt the model is steered with.
    assert settings.hmac_secret not in page
    assert llm.SYSTEM_PROMPT not in page
    assert "You are CareAssist, a technical-support assistant" not in page

    # No key-shaped literal anywhere: a leaked HMAC secret or minted approval
    # token is a 64-char hex run, and provider keys carry these prefixes.
    # (The word "HMAC" does appear, in the operator-facing note explaining what
    # the server verifies. Naming the mechanism is not disclosing the key.)
    assert re.search(r"[0-9a-fA-F]{32,}", page) is None
    for token in ("sk-", "sk_", "pa-", "api_key", "apiKey", "process.env"):
        assert token not in page, token
    for env_name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "VOYAGE_API_KEY", "CAREASSIST_"):
        assert env_name not in page, env_name

    # The approval token is held in JS memory, never written into the markup.
    assert "data-approval-token" not in page
    assert "dataset.approvalToken" not in page
    assert "approval_token" in script(page)  # ...but it IS sent in the request body


def test_thresholds_and_prices_are_not_baked_into_the_page(page):
    for value in (settings.refuse_floor, settings.escalate_floor):
        assert str(value) not in page
    assert settings.cheap_model not in page
    assert settings.strong_model not in page


# --- the flow the UI drives, end to end --------------------------------------


class StubPipeline:
    """Stands in for the real pipeline: no model, no embedding provider."""

    def __init__(self) -> None:
        self.proposal = None

    def run(self, request):
        self.proposal = tickets.propose(
            device_id="DEV-1001",
            severity="medium",
            title="X200 overheating",
            body="Persistent overheating after lubrication.",
            citations=[],
            trace_id="trace-ui-1",
        )
        return ChatResponse(
            trace_id="trace-ui-1",
            status="awaiting_approval",
            answer_markdown="Proposed a ticket.",
            citations=[],
            tool_calls=[],
            proposal=self.proposal,
            metering=Metering(
                model=settings.cheap_model,
                initial_model=settings.cheap_model,
                escalated=False,
                model_calls=1,
                input_tokens=10,
                output_tokens=5,
                cost_usd_estimated=0.0001,
                latency_ms=12.0,
                retrieval_top_score=0.8,
            ),
            guardrails=[],
        )


def test_chat_then_approve_is_two_requests_and_only_the_second_writes(monkeypatch):
    import app.main as main

    stub = StubPipeline()
    monkeypatch.setattr(main, "get_pipeline", lambda: stub)
    client = TestClient(app)

    chat = client.post("/chat", json={"session_id": "ui-test", "message": "Open a ticket for DEV-1001"})
    assert chat.status_code == 200
    proposal = chat.json()["proposal"]
    assert chat.json()["status"] == "awaiting_approval"
    # Everything the UI needs to draw the card, and nothing written yet.
    assert audit.list_tickets() == []
    assert client.get("/audit").json() == []

    approved = client.post(
        "/approve",
        json={
            "proposal_id": proposal["proposal_id"],
            "approval_token": proposal["approval_token"],
            "approver": "support_agent",
        },
    )
    assert approved.status_code == 200
    receipt = approved.json()
    assert receipt["ticket_id"].startswith("TKT-")
    # The wire approver is not identity; the server records its own label.
    assert receipt["actor"] == tickets.DEMO_ACTOR
    assert len(audit.list_tickets()) == 1
    assert [r["receipt_id"] for r in client.get("/audit").json()] == [receipt["receipt_id"]]


def test_rejected_proposal_leaves_no_trace(monkeypatch):
    """Reject is client-side only — the server state after it is untouched."""
    import app.main as main

    monkeypatch.setattr(main, "get_pipeline", lambda: StubPipeline())
    client = TestClient(app)
    client.post("/chat", json={"session_id": "ui-test", "message": "Open a ticket for DEV-1001"})
    assert audit.list_tickets() == []
    assert client.get("/audit").json() == []
