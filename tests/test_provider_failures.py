"""HTTP-level provider-failure semantics (Codex P1 regression suite).

The contract under test: infrastructure failures surface as structured 503s
with a named component, and HTTP 200 status=refused is reserved for
content/evidence refusals. No live keys, no network — every failure is
injected through fakes or httpx.MockTransport.
"""

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import settings
from app.embeddings import EmbeddingProviderError, OpenAIEmbedder
from anthropic.types import Message

import app.llm as llm_module
from app.llm import (
    ASSISTANT_DRAFT_SCHEMA,
    AnthropicLLM,
    LLMResult,
    ProviderError,
)
from app.main import app
from app.pipeline import Pipeline
from app.retrieval import EvidenceConfigurationError, Retriever, ScoredChunk

CHAT = {"session_id": "s1", "message": "Why does the X200 overheat?"}

PROVIDER_ERROR = object()  # sentinel: this call dies provider-side


def test_anthropic_sdk_dependency_has_a_narrow_verified_range():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert '"anthropic>=0.120.2,<0.121"' in pyproject


def anthropic_message(
    *,
    stop_reason: str,
    content: list[dict],
    input_tokens: int = 10,
    output_tokens: int = 5,
) -> Message:
    """Build the exact response model shipped by anthropic 0.120.2.

    `usage` is a REQUIRED field on Message, so every stop_reason — including
    max_tokens and refusal — carries real billed usage. That is what makes the
    metering invariant achievable for those failures.
    """
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": settings.cheap_model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }
    )


class AnthropicMessagesFixture:
    def __init__(self, response: Message) -> None:
        self.response = response
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return self.response


class AnthropicClientFixture:
    def __init__(self, response: Message) -> None:
        self.messages = AnthropicMessagesFixture(response)


def adapter_for(response: Message) -> tuple[AnthropicLLM, AnthropicClientFixture]:
    client = AnthropicClientFixture(response)
    return AnthropicLLM(client=client), client


def test_anthropic_end_turn_text_parses_normally():
    adapter, _ = adapter_for(
        anthropic_message(stop_reason="end_turn", content=[{"type": "text", "text": "{}"}])
    )

    result = adapter.complete(system="s", user="u", schema=ASSISTANT_DRAFT_SCHEMA)

    assert result.text == "{}"


def test_anthropic_max_tokens_is_typed_output_capacity_failure():
    adapter, _ = adapter_for(
        anthropic_message(
            stop_reason="max_tokens", content=[{"type": "text", "text": '{"intent":'}]
        )
    )

    error_type = getattr(llm_module, "ProviderOutputCapacityError", None)
    assert error_type is not None
    with pytest.raises(error_type, match="max_tokens"):
        adapter.complete(system="s", user="u", schema=ASSISTANT_DRAFT_SCHEMA)


def test_anthropic_provider_refusal_is_distinctly_typed():
    adapter, _ = adapter_for(anthropic_message(stop_reason="refusal", content=[]))

    error_type = getattr(llm_module, "ProviderRefusalError", None)
    assert error_type is not None
    with pytest.raises(error_type, match="refusal"):
        adapter.complete(system="s", user="u", schema=ASSISTANT_DRAFT_SCHEMA)


@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "text", "text": ""}],
        [{"type": "thinking", "thinking": "internal", "signature": "sig"}],
    ],
)
def test_anthropic_empty_or_unexpected_content_is_typed_provider_failure(content):
    adapter, _ = adapter_for(anthropic_message(stop_reason="end_turn", content=content))

    error_type = getattr(llm_module, "ProviderResponseError", None)
    assert error_type is not None
    with pytest.raises(error_type):
        adapter.complete(system="s", user="u", schema=ASSISTANT_DRAFT_SCHEMA)


def test_max_token_truncation_uses_provider_fallback_not_schema_repair(monkeypatch):
    truncated = anthropic_message(
        stop_reason="max_tokens", content=[{"type": "text", "text": '{"intent":'}]
    )
    cheap, cheap_client = adapter_for(truncated)
    strong, strong_client = adapter_for(truncated)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )

    response = TestClient(app).post("/chat", json=CHAT)

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "model_provider"
    assert cheap_client.messages.calls == 1
    assert strong_client.messages.calls == 1

def test_raw_response_overflow_is_provider_fallback_then_503(monkeypatch):
    """The pre-parse raw byte bound is a PROVIDER failure, not a schema
    violation: it consumes the provider fallback (cheap then strong) and ends
    as a structured 503, never as a schema-repair round or a 200 refusal."""
    from app.config import DRAFT_RAW_RESPONSE_MAX_BYTES

    # Valid JSON that would parse into a valid draft — only its SIZE is wrong.
    oversized = "{" + " " * DRAFT_RAW_RESPONSE_MAX_BYTES + draft_json()[1:]
    cheap = QueueLLM([oversized], settings.cheap_model)
    strong = QueueLLM([oversized], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )

    response = TestClient(app).post("/chat", json=CHAT)

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "model_provider"
    # One attempt per tier: the provider fallback, not the repair ladder.
    assert cheap.calls == 1 and strong.calls == 1


def test_provider_schema_valid_but_application_invalid_output_is_never_trusted(
    monkeypatch,
):
    """The provider schema no longer carries maxLength/pattern/maxItems as
    keywords, so output can satisfy it and still break the application
    contract. Pydantic — the enforcement boundary — must reject it into the
    bounded repair ladder rather than let it ship."""
    over_long_quote = "z" * (settings.max_chunk_chars + 100)
    cheap = QueueLLM(
        [draft_json(quote=over_long_quote), draft_json()], settings.cheap_model
    )
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=QueueLLM([], settings.strong_model),
        ),
    )

    response = TestClient(app).post("/chat", json=CHAT)

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "answered"
    assert body["metering"]["model_calls"] == 2  # rejected, then repaired
    assert over_long_quote not in body["answer_markdown"]


CHUNK_TEXT = (
    "## Overheating during use\n"
    "An X200 that runs hot is almost always under-lubricated. Lubricate with "
    "one spray of approved turbine oil before every autoclave cycle."
)


def make_chunk(score: float) -> ScoredChunk:
    return ScoredChunk(
        doc_id="handpiece-x200",
        heading="Overheating during use",
        chunk_id="handpiece-x200#1",
        text=CHUNK_TEXT,
        source_sha256="0" * 64,
        score=score,
    )


class StaticRetriever:
    def __init__(self, chunks: list[ScoredChunk]) -> None:
        self.chunks = chunks

    def retrieve(self, query: str) -> list[ScoredChunk]:
        return self.chunks


class EmbeddingDownRetriever:
    """What the real Retriever does when the query embed call dies."""

    def retrieve(self, query: str) -> list[ScoredChunk]:
        raise EmbeddingProviderError("embedding request failed: ConnectError: refused")


class FailingLLM:
    def __init__(self, model: str) -> None:
        self.model = model
        self.calls = 0

    def complete(self, *, system: str, user: str, schema: dict) -> LLMResult:
        self.calls += 1
        raise ProviderError(f"{self.model}: simulated outage")


class MustNotBeCalledLLM:
    def complete(self, *, system: str, user: str, schema: dict) -> LLMResult:
        raise AssertionError("no model call is allowed on this path")


class QueueLLM:
    """Pops one scripted output per call; the PROVIDER_ERROR sentinel raises."""

    def __init__(self, outputs: list, model: str) -> None:
        self.outputs = list(outputs)
        self.model = model
        self.calls = 0

    def complete(self, *, system: str, user: str, schema: dict) -> LLMResult:
        self.calls += 1
        item = self.outputs.pop(0)
        if item is PROVIDER_ERROR:
            raise ProviderError(f"{self.model}: simulated outage")
        return LLMResult(
            text=item, model=self.model, input_tokens=100, output_tokens=50, latency_ms=1.0
        )


def draft_json(chunk_id: str = "handpiece-x200#1", quote: str | None = None) -> str:
    # Default quote is the COMPLETE chunk body, as the contract requires.
    quote = quote if quote is not None else CHUNK_TEXT
    return json.dumps(
        {
            "intent": "equipment_question",
            "claims": [{"chunk_id": chunk_id, "quote": quote}],
            "confidence": 0.9,
            "needs_ticket": False,
            "ticket_draft": None,
        }
    )


def empty_claims_json() -> str:
    return json.dumps(
        {
            "intent": "out_of_scope",
            "claims": [],
            "confidence": 0.2,
            "needs_ticket": False,
            "ticket_draft": None,
        }
    )


def install(monkeypatch, pipeline_or_factory) -> None:
    factory = (
        pipeline_or_factory
        if callable(pipeline_or_factory)
        else (lambda: pipeline_or_factory)
    )
    monkeypatch.setattr(main, "get_pipeline", factory)


def test_embedding_connection_failure_is_503(monkeypatch):
    install(
        monkeypatch,
        Pipeline(retriever=EmbeddingDownRetriever(), llm_client=MustNotBeCalledLLM()),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["component"] == "embeddings"
    assert "ConnectError" in detail["error"]


def test_malformed_embedding_payload_is_503_and_never_cached(tmp_path, monkeypatch):
    """A wrong-count payload at corpus-embed time: structured 503, and the
    embedding cache file is never created, so nothing malformed is persisted."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, json={"data": [{"index": 0, "embedding": [1.0, 2.0]}]}
        )
    )
    embedder = OpenAIEmbedder(api_key="sk-test", transport=transport)
    cache = tmp_path / "embeddings.json"

    def build() -> Pipeline:
        return Pipeline(
            retriever=Retriever(embedder, cache_path=cache),
            llm_client=MustNotBeCalledLLM(),
        )

    install(monkeypatch, build)
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "embeddings"
    assert not cache.exists()  # no cache corruption


def test_oversized_corpus_evidence_unit_fails_during_retriever_build(tmp_path, monkeypatch):
    error_type = getattr(__import__("app.retrieval", fromlist=["x"]), "EvidenceConfigurationError", None)
    assert error_type is not None
    monkeypatch.setattr(settings, "max_chunk_chars", 1)

    class MustNotEmbed:
        name = "must-not-embed"

        def embed(self, texts):
            raise AssertionError("corpus configuration must fail before embedding")

    with pytest.raises(error_type, match="whole-chunk output contract"):
        Retriever(MustNotEmbed(), cache_path=tmp_path / "cache.json")


def test_multibyte_corpus_unit_cannot_bypass_exact_representation_budget(tmp_path):
    kb = tmp_path / "kb"
    kb.mkdir()
    # Character count fits 384, but the exact UTF-8 representation does not.
    (kb / "unicode.md").write_text("# T\n\n## H\n" + "🙂" * 200, encoding="utf-8")

    class MustNotEmbed:
        name = "must-not-embed"

        def embed(self, texts):
            raise AssertionError("representation budget must fail before embedding")

    with pytest.raises(EvidenceConfigurationError, match="UTF-8"):
        Retriever(MustNotEmbed(), kb_dir=kb, cache_path=tmp_path / "cache.json")


def test_evidence_configuration_error_is_503_not_content_refusal(monkeypatch):
    error_type = getattr(__import__("app.retrieval", fromlist=["x"]), "EvidenceConfigurationError", None)
    assert error_type is not None

    def fail_build():
        raise error_type("whole-chunk output contract mismatch")

    install(monkeypatch, fail_build)
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "configuration"


def test_both_model_tiers_failing_is_503(monkeypatch):
    cheap = FailingLLM(settings.cheap_model)
    strong = FailingLLM(settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["component"] == "model_provider"
    assert "both model tiers" in detail["error"]
    # The call budget held: one attempt per tier, no retry loop.
    assert cheap.calls == 1 and strong.calls == 1


def test_unsupported_knowledge_is_still_200_refused(monkeypatch):
    """Content refusal keeps its shape: nothing clears the floor, so the turn
    is a 200 with status=refused and zero model calls — never a 503."""
    low = [make_chunk(score=settings.refuse_floor - 0.05)]
    install(
        monkeypatch,
        Pipeline(retriever=StaticRetriever(low), llm_client=MustNotBeCalledLLM()),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "refused"
    assert body["metering"]["model_calls"] == 0


# --- provider failure during the corrective ladder ----------------------------
#
# The state-machine rule: 200 status=refused is valid ONLY when the bounded
# pipeline completed its evidence/grounding decision without an unresolved
# provider failure. Infrastructure cutting the corrective path short is a 503.


def test_ungrounded_draft_then_repair_and_strong_outage_is_503(monkeypatch):
    """Codex probe: cheap draft succeeds but is ungrounded, the cheap repair
    dies provider-side, the strong escalation dies provider-side. The
    corrective path never completed — 503, not a refusal. Budget: 3 attempts."""
    cheap = QueueLLM([draft_json(chunk_id="fabricated#7"), PROVIDER_ERROR], settings.cheap_model)
    strong = QueueLLM([PROVIDER_ERROR], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["component"] == "model_provider"
    assert "corrective ladder" in detail["error"]
    assert cheap.calls + strong.calls == 3  # budget preserved, no retry loop


def test_full_ladder_ungrounded_is_still_200_refused(monkeypatch):
    """Every rung ran and returned output; the output just never grounded.
    That is a completed evidence decision — 200 refused, three calls."""
    bad = draft_json(chunk_id="fabricated#7")
    cheap = QueueLLM([bad, bad], settings.cheap_model)
    strong = QueueLLM([bad], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "refused"
    assert body["metering"]["model_calls"] == 3


def test_weak_retrieval_valid_cheap_draft_strong_outage_is_503(monkeypatch):
    """Codex P2 regression over HTTP: retrieval in the weak band REQUIRES the
    strong-tier check; the cheap tier's perfectly valid grounded draft is not
    final authority over a required escalation that infrastructure prevented.
    503, never status=answered."""
    band = (settings.refuse_floor + settings.escalate_floor) / 2
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM([PROVIDER_ERROR], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=band)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["component"] == "model_provider"
    assert cheap.calls == 1 and strong.calls == 1  # no retry loop


def test_required_escalation_with_exhausted_budget_is_structured_503(monkeypatch):
    """Fresh-audit 2026-08-08, finding 4: policy requires the strong check
    (weak band) but a budget of 1 cannot fund it. The provisional cheap
    answer must not ship — structured 503 naming model_policy, and the
    strong tier is never even attempted."""
    monkeypatch.setattr(settings, "max_model_calls_per_request", 1)
    band = (settings.refuse_floor + settings.escalate_floor) / 2
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM([], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=band)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["component"] == "model_policy"
    assert cheap.calls == 1 and strong.calls == 0


def test_above_escalation_floor_valid_cheap_draft_is_200_answered(monkeypatch):
    """Control for the weak-band regression: with a healthy retrieval score no
    strong attempt is required, so the strong tier is untouched and the cheap
    draft ships as a 200."""
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM([], settings.strong_model)  # popping would IndexError
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=settings.escalate_floor + 0.2)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert strong.calls == 0


def test_cheap_outage_with_verified_strong_answer_is_200_answered(monkeypatch):
    """A later successful model result completes the turn: the cheap outage
    is resolved by the strong tier's verified answer."""
    cheap = QueueLLM([PROVIDER_ERROR], settings.cheap_model)
    strong = QueueLLM([draft_json()], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["metering"]["escalation_reason"] == "provider_failure"


def test_cheap_outage_with_completed_strong_refusal_is_200_refused(monkeypatch):
    """The strong tier ran to completion and honestly said 'not covered'
    (empty claims). The earlier cheap outage is resolved — evidence refusal."""
    cheap = QueueLLM([PROVIDER_ERROR], settings.cheap_model)
    strong = QueueLLM([empty_claims_json()], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "refused"
    assert body["metering"]["model_calls"] == 2


# --- vector dimension mismatch ------------------------------------------------


class MismatchedDimProvider:
    """Embeds the corpus at 2 dims but every query at 1 dim — the exact
    Codex attack that zip() used to truncate silently inside cosine."""

    name = "mismatch-probe"

    def embed(self, texts: list[str]) -> list[list[float]]:
        if len(texts) > 1:  # corpus batch
            return [[1.0, 0.0] for _ in texts]
        return [[1.0]]  # query


def test_query_dimension_mismatch_is_503_not_a_silent_score(tmp_path, monkeypatch):
    retriever = Retriever(MismatchedDimProvider(), cache_path=tmp_path / "cache.json")
    install(monkeypatch, Pipeline(retriever=retriever, llm_client=MustNotBeCalledLLM()))
    response = TestClient(app).post("/chat", json=CHAT)
    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["component"] == "embeddings"
    assert "dimension" in detail["error"]


# --- billed-attempt metering --------------------------------------------------
#
# The invariant: EVERY provider attempt whose token usage is KNOWN must
# contribute to input_tokens, output_tokens and estimated cost — exactly once —
# even when the result is then rejected (raw-byte overflow, max_tokens,
# model_context_window_exceeded, refusal). An attempt that failed before any
# response existed (connection/API error) counts against the call budget but
# contributes zero tokens, because the usage is genuinely unknown.
#
# Rejecting a response does not un-bill it. Never fabricate what is unknown.

CHEAP_IN, CHEAP_OUT = 100, 50
STRONG_IN, STRONG_OUT = 200, 75


def expected_cost(*calls: tuple[str, int, int]) -> float:
    """Priced per call at that call's own model, exactly as _Meter does."""
    from app.config import PRICES_USD_PER_MTOK

    total = 0.0
    for model, itok, otok in calls:
        price = PRICES_USD_PER_MTOK[model]
        total += itok * price.input_usd_per_mtok + otok * price.output_usd_per_mtok
    return total / 1_000_000


BOTH_TIERS_COST = expected_cost(
    (settings.cheap_model, CHEAP_IN, CHEAP_OUT),
    (settings.strong_model, STRONG_IN, STRONG_OUT),
)


class MeteredQueueLLM:
    """Scripted outputs with EXPLICIT per-call usage, so totals are exact.

    Each entry is (text | PROVIDER_ERROR, input_tokens, output_tokens). The
    sentinel raises a bare ProviderError carrying no usage — the unknown-usage
    case.
    """

    def __init__(self, outputs: list[tuple], model: str) -> None:
        self.outputs = list(outputs)
        self.model = model
        self.calls = 0

    def complete(self, *, system: str, user: str, schema: dict) -> LLMResult:
        self.calls += 1
        item, itok, otok = self.outputs.pop(0)
        if item is PROVIDER_ERROR:
            raise ProviderError(f"{self.model}: simulated outage")
        return LLMResult(
            text=item,
            model=self.model,
            input_tokens=itok,
            output_tokens=otok,
            latency_ms=1.0,
        )


class AnthropicQueueClient:
    """Mocked SDK client returning one queued Message per create() call."""

    class _Messages:
        def __init__(self, responses: list) -> None:
            self.responses = list(responses)
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            return self.responses.pop(0)

    def __init__(self, responses: list) -> None:
        self.messages = self._Messages(responses)


def cheap_adapter(*responses) -> AnthropicLLM:
    return AnthropicLLM(
        model=settings.cheap_model, client=AnthropicQueueClient(list(responses))
    )


def strong_adapter(*responses) -> AnthropicLLM:
    return AnthropicLLM(
        model=settings.strong_model, client=AnthropicQueueClient(list(responses))
    )


def good_message(input_tokens: int, output_tokens: int):
    return anthropic_message(
        stop_reason="end_turn",
        content=[{"type": "text", "text": draft_json()}],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def oversized_raw() -> str:
    """Valid draft JSON whose only defect is its SIZE."""
    from app.config import DRAFT_RAW_RESPONSE_MAX_BYTES

    return "{" + " " * DRAFT_RAW_RESPONSE_MAX_BYTES + draft_json()[1:]


def fresh_turn():
    import time as _time

    from app.pipeline import _Turn

    return _Turn(trace_id="t" * 8, started=_time.perf_counter())


def meter_totals(turn) -> tuple[int, int, int]:
    return (len(turn.meter.calls), turn.meter.input_tokens, turn.meter.output_tokens)


def draft_once(client, turn):
    """One Pipeline._draft attempt against a turn the test owns."""
    pipeline = Pipeline(retriever=StaticRetriever([]), llm_client=client)
    return pipeline._draft(client, "prompt", turn)


def assert_both_attempts_metered(body: dict) -> None:
    metering = body["metering"]
    assert metering["model_calls"] == 2
    assert metering["input_tokens"] == CHEAP_IN + STRONG_IN
    assert metering["output_tokens"] == CHEAP_OUT + STRONG_OUT
    assert metering["cost_usd_estimated"] == pytest.approx(BOTH_TIERS_COST)


def chat_with(monkeypatch, cheap, strong, score: float = 0.80):
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=score)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    return TestClient(app).post("/chat", json=CHAT)


# 1. raw-response overflow -----------------------------------------------------


def test_raw_overflow_attempt_is_metered_then_strong_success(monkeypatch):
    """The rejected cheap response was still billed: its usage must appear."""
    cheap = MeteredQueueLLM(
        [(oversized_raw(), CHEAP_IN, CHEAP_OUT)], settings.cheap_model
    )
    strong = MeteredQueueLLM(
        [(draft_json(), STRONG_IN, STRONG_OUT)], settings.strong_model
    )

    response = chat_with(monkeypatch, cheap, strong)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert_both_attempts_metered(body)
    assert cheap.calls == 1 and strong.calls == 1


# 2. token-capacity stop reasons -----------------------------------------------


@pytest.mark.parametrize(
    "stop_reason", ["max_tokens", "model_context_window_exceeded"]
)
def test_capacity_failure_usage_is_metered_then_strong_success(
    monkeypatch, stop_reason
):
    truncated = anthropic_message(
        stop_reason=stop_reason,
        content=[{"type": "text", "text": '{"intent":'}],
        input_tokens=CHEAP_IN,
        output_tokens=CHEAP_OUT,
    )

    response = chat_with(
        monkeypatch,
        cheap_adapter(truncated),
        strong_adapter(good_message(STRONG_IN, STRONG_OUT)),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert_both_attempts_metered(body)


# 3. provider refusal ----------------------------------------------------------


def test_refusal_usage_is_metered_then_strong_success(monkeypatch):
    refused = anthropic_message(
        stop_reason="refusal",
        content=[],
        input_tokens=CHEAP_IN,
        output_tokens=CHEAP_OUT,
    )

    response = chat_with(
        monkeypatch,
        cheap_adapter(refused),
        strong_adapter(good_message(STRONG_IN, STRONG_OUT)),
    )

    assert response.status_code == 200
    assert_both_attempts_metered(response.json())


# 6. recorded exactly once, at the single _draft choke point --------------------


@pytest.mark.parametrize(
    "stop_reason, content",
    [
        ("max_tokens", [{"type": "text", "text": '{"intent":'}]),
        ("model_context_window_exceeded", [{"type": "text", "text": "{"}]),
        ("refusal", []),
        ("end_turn", []),  # unexpected shape — usage was still billed
        ("end_turn", [{"type": "text", "text": ""}]),  # empty text
    ],
)
def test_known_usage_is_metered_exactly_once_on_each_rejection(stop_reason, content):
    adapter = cheap_adapter(
        anthropic_message(
            stop_reason=stop_reason,
            content=content,
            input_tokens=CHEAP_IN,
            output_tokens=CHEAP_OUT,
        )
    )
    turn = fresh_turn()

    with pytest.raises(ProviderError):
        draft_once(adapter, turn)

    assert meter_totals(turn) == (1, CHEAP_IN, CHEAP_OUT)  # once, not twice
    assert turn.budget.used == 1
    assert turn.meter.cost_usd_estimated() == pytest.approx(
        expected_cost((settings.cheap_model, CHEAP_IN, CHEAP_OUT))
    )


def test_raw_overflow_is_metered_exactly_once():
    from app.llm import ProviderResponseTooLargeError

    client = MeteredQueueLLM(
        [(oversized_raw(), CHEAP_IN, CHEAP_OUT)], settings.cheap_model
    )
    turn = fresh_turn()

    with pytest.raises(ProviderResponseTooLargeError):
        draft_once(client, turn)

    assert meter_totals(turn) == (1, CHEAP_IN, CHEAP_OUT)
    assert turn.budget.used == 1


def test_successful_draft_is_metered_exactly_once():
    client = MeteredQueueLLM([(draft_json(), CHEAP_IN, CHEAP_OUT)], settings.cheap_model)
    turn = fresh_turn()

    draft, _, errors = draft_once(client, turn)

    assert draft is not None and errors == []
    assert meter_totals(turn) == (1, CHEAP_IN, CHEAP_OUT)


# 4. both tiers billed then rejected -------------------------------------------
#
# A 503 body carries no metering field, so the known-usage-on-total-failure
# case is asserted on the turn's meter — the object /chat renders from.


def test_both_tiers_failing_with_known_usage_keeps_both_records(monkeypatch):
    truncated_cheap = anthropic_message(
        stop_reason="max_tokens",
        content=[{"type": "text", "text": "{"}],
        input_tokens=CHEAP_IN,
        output_tokens=CHEAP_OUT,
    )
    truncated_strong = anthropic_message(
        stop_reason="max_tokens",
        content=[{"type": "text", "text": "{"}],
        input_tokens=STRONG_IN,
        output_tokens=STRONG_OUT,
    )
    captured: dict = {}
    original_draft = Pipeline._draft

    def spy(self, client, prompt, turn):
        captured["turn"] = turn
        return original_draft(self, client, prompt, turn)

    monkeypatch.setattr(Pipeline, "_draft", spy)

    response = chat_with(
        monkeypatch,
        cheap_adapter(truncated_cheap),
        strong_adapter(truncated_strong),
    )

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "model_provider"

    turn = captured["turn"]
    assert meter_totals(turn) == (2, CHEAP_IN + STRONG_IN, CHEAP_OUT + STRONG_OUT)
    assert turn.budget.used == 2
    assert turn.meter.cost_usd_estimated() == pytest.approx(BOTH_TIERS_COST)


# 5. unknown usage stays zero --------------------------------------------------


def test_connection_failure_counts_the_attempt_and_fabricates_no_tokens():
    """Genuinely unknown usage stays zero — an attempt is not a token count."""
    client = FailingLLM(settings.cheap_model)
    turn = fresh_turn()

    with pytest.raises(ProviderError):
        draft_once(client, turn)

    assert turn.budget.used == 1  # the attempt still counts against the ceiling
    assert meter_totals(turn) == (0, 0, 0)  # nothing fabricated
    assert turn.meter.cost_usd_estimated() == 0.0


def test_sdk_api_error_before_any_response_yields_no_usage():
    """An APIConnectionError never produced a Message, so the translated
    ProviderError must carry no usage metadata to meter."""
    import anthropic as anthropic_sdk

    class Boom:
        class _Messages:
            def create(self, **kwargs):
                raise anthropic_sdk.APIConnectionError(
                    request=httpx.Request(
                        "POST", "https://api.anthropic.com/v1/messages"
                    )
                )

        def __init__(self) -> None:
            self.messages = self._Messages()

    adapter = AnthropicLLM(model=settings.cheap_model, client=Boom())
    turn = fresh_turn()

    with pytest.raises(ProviderError) as exc_info:
        draft_once(adapter, turn)

    assert getattr(exc_info.value, "usage", None) is None
    assert turn.budget.used == 1
    assert meter_totals(turn) == (0, 0, 0)


# 7. ordinary success metering unchanged ---------------------------------------


def test_successful_generation_metering_is_unchanged(monkeypatch):
    cheap = MeteredQueueLLM([(draft_json(), CHEAP_IN, CHEAP_OUT)], settings.cheap_model)

    response = chat_with(monkeypatch, cheap, MeteredQueueLLM([], settings.strong_model))

    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "answered"
    metering = body["metering"]
    assert metering["model_calls"] == 1
    assert metering["input_tokens"] == CHEAP_IN
    assert metering["output_tokens"] == CHEAP_OUT
    assert metering["cost_usd_estimated"] == pytest.approx(
        expected_cost((settings.cheap_model, CHEAP_IN, CHEAP_OUT))
    )


def test_provider_usage_carries_no_response_content():
    """Usage metadata exists for metering only: no text, no credentials."""
    from app.llm import ProviderUsage

    usage = ProviderUsage(
        model=settings.cheap_model,
        input_tokens=CHEAP_IN,
        output_tokens=CHEAP_OUT,
        latency_ms=1.0,
    )

    assert set(vars(usage)) == {
        "model",
        "input_tokens",
        "output_tokens",
        "latency_ms",
    }


# --- required strong escalation must never fall back to the cheap draft -------
#
# Weak-band retrieval deterministically REQUIRES the strong tier. That makes the
# cheap draft PROVISIONAL: it may ship only if the required strong path produced
# an acceptable result. A strong step that returns unusable OUTPUT gets ONE
# bounded repair on the strong tier; if that also fails, the turn terminates
# typed (503) rather than presenting an answer policy never validated.
#
# Distinct from evidence insufficiency: there the system reasoned successfully
# and the KB was inadequate (200 refused). Here required generation could not
# produce an acceptable result at all.

WEAK_BAND = (settings.refuse_floor + settings.escalate_floor) / 2

ALT_CHUNK_TEXT = (
    "## Autoclave cycle selection\n"
    "Run handpieces on sterilizer cycle B. Cycle A is for hand instruments "
    "only and will not reach the required lumen temperature."
)


def make_alt_chunk(score: float) -> ScoredChunk:
    """A SECOND admissible chunk, so cheap and strong can cite different
    evidence and the shipped answer identifies which tier produced it."""
    return ScoredChunk(
        doc_id="handpiece-x200",
        heading="Autoclave cycle selection",
        chunk_id="handpiece-x200#2",
        text=ALT_CHUNK_TEXT,
        source_sha256="0" * 64,
        score=score,
    )


def strong_draft_json() -> str:
    """A valid grounded draft citing the ALT chunk — strong-tier fingerprint."""
    return draft_json(chunk_id="handpiece-x200#2", quote=ALT_CHUNK_TEXT)


def schema_invalid_json() -> str:
    """Parses as JSON, fails the APPLICATION contract (duplicate chunk_id)."""
    return json.dumps(
        {
            "intent": "equipment_question",
            "claims": [
                {"chunk_id": "handpiece-x200#1", "quote": CHUNK_TEXT},
                {"chunk_id": "handpiece-x200#1", "quote": CHUNK_TEXT},
            ],
            "confidence": 0.9,
            "needs_ticket": False,
            "ticket_draft": None,
        }
    )


def weak_band_chat(monkeypatch, cheap, strong):
    """A weak-band turn: top score between refuse_floor and escalate_floor, so
    router.decide() REQUIRES the strong tier."""
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever(
                [make_chunk(score=WEAK_BAND), make_alt_chunk(score=0.45)]
            ),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    return TestClient(app).post("/chat", json=CHAT)


def assert_cheap_provisional_did_not_ship(body: dict) -> None:
    """The cheap draft cited chunk #1; the required strong result cites #2."""
    assert CHUNK_TEXT not in body.get("answer_markdown", "")
    assert "handpiece-x200#1" not in body["metering"]["source_ids"]


# A. required escalation succeeds on the first strong call ---------------------


def test_weak_band_valid_strong_redraft_ships_the_strong_result(monkeypatch):
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM([strong_draft_json()], settings.strong_model)

    response = weak_band_chat(monkeypatch, cheap, strong)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["metering"]["model_calls"] == 2
    assert body["metering"]["escalation_reason"] == "weak_retrieval"
    # F. a successful required escalation reports the strong tier.
    assert body["metering"]["model"] == settings.strong_model
    assert body["metering"]["source_ids"] == ["handpiece-x200#2"]
    assert ALT_CHUNK_TEXT in body["answer_markdown"]
    assert_cheap_provisional_did_not_ship(body)
    assert cheap.calls == 1 and strong.calls == 1


# B. malformed strong JSON -> ONE strong repair -> ships repaired strong -------


def test_weak_band_malformed_strong_then_strong_repair_ships_repaired(monkeypatch):
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM(
        ["not json at all {{{", strong_draft_json()], settings.strong_model
    )

    response = weak_band_chat(monkeypatch, cheap, strong)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["metering"]["model_calls"] == 3  # cheap + strong + strong repair
    assert body["metering"]["model"] == settings.strong_model
    assert body["metering"]["source_ids"] == ["handpiece-x200#2"]
    assert_cheap_provisional_did_not_ship(body)
    assert cheap.calls == 1 and strong.calls == 2  # the repair is STRONG-tier


# C. malformed strong + malformed repair -> 503, cheap must not ship ----------


def test_weak_band_malformed_strong_and_malformed_repair_is_503(monkeypatch):
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM(["not json {{{", "still not json }}}"], settings.strong_model)

    response = weak_band_chat(monkeypatch, cheap, strong)

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["component"] == "model_policy"
    # The provisional cheap answer is nowhere in the response.
    assert CHUNK_TEXT not in response.text
    assert cheap.calls == 1 and strong.calls == 2


# D. schema-invalid strong -> strong repair -> ships repaired ------------------


def test_weak_band_schema_invalid_strong_then_valid_repair_ships_repaired(monkeypatch):
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM(
        [schema_invalid_json(), strong_draft_json()], settings.strong_model
    )

    response = weak_band_chat(monkeypatch, cheap, strong)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["metering"]["model_calls"] == 3
    assert body["metering"]["source_ids"] == ["handpiece-x200#2"]
    assert_cheap_provisional_did_not_ship(body)


# E. schema-invalid strong + invalid repair -> 503 -----------------------------


def test_weak_band_schema_invalid_strong_and_invalid_repair_is_503(monkeypatch):
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM(
        [schema_invalid_json(), schema_invalid_json()], settings.strong_model
    )

    response = weak_band_chat(monkeypatch, cheap, strong)

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "model_policy"
    assert CHUNK_TEXT not in response.text


# G. the absolute call ceiling holds on every one of these paths ---------------


@pytest.mark.parametrize(
    "strong_outputs",
    [
        [strong_draft_json()],
        ["not json {{{", strong_draft_json()],
        ["not json {{{", "still not json }}}"],
        [schema_invalid_json(), schema_invalid_json()],
    ],
)
def test_weak_band_never_exceeds_the_absolute_call_ceiling(monkeypatch, strong_outputs):
    from app.config import ABSOLUTE_MAX_MODEL_CALLS

    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM(list(strong_outputs), settings.strong_model)

    response = weak_band_chat(monkeypatch, cheap, strong)

    assert cheap.calls + strong.calls <= ABSOLUTE_MAX_MODEL_CALLS
    if response.status_code == 200:
        assert response.json()["metering"]["model_calls"] <= ABSOLUTE_MAX_MODEL_CALLS


def test_weak_band_strong_outage_still_reports_model_provider(monkeypatch):
    """Regression guard on the split: a provider OUTAGE during the required
    escalation stays component=model_provider and spends no repair slot, while
    unusable OUTPUT is the model_policy case above."""
    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM([PROVIDER_ERROR], settings.strong_model)

    response = weak_band_chat(monkeypatch, cheap, strong)

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "model_provider"
    assert strong.calls == 1  # no repair attempt on an outage


# H. mutation: restoring the old lenient fallback must turn these tests red ----


def test_mutation_shipping_the_provisional_cheap_draft_is_caught(monkeypatch):
    """Deliberately restore the defective behavior ("an unusable strong redraft
    keeps the validated cheap draft") and prove the regression above detects
    it — so this invariant cannot silently rot."""

    def lenient(self, turn, draft, raw, redraft, re_raw):
        return (redraft, re_raw) if redraft is not None else (draft, raw)

    monkeypatch.setattr(Pipeline, "_commit_required_escalation", lenient)

    cheap = QueueLLM([draft_json()], settings.cheap_model)
    strong = QueueLLM(["not json {{{", "still not json }}}"], settings.strong_model)

    response = weak_band_chat(monkeypatch, cheap, strong)

    # The mutant ships the provisional cheap answer — exactly what test C forbids.
    assert response.status_code == 200
    assert response.json()["metering"]["source_ids"] == ["handpiece-x200#1"]
    assert CHUNK_TEXT in response.json()["answer_markdown"]


# --- under-limit parser failures enter the bounded repair path ----------------
#
# Below DRAFT_RAW_RESPONSE_MAX_BYTES the raw guard does not fire, so json.loads
# runs — and it can fail with more than JSONDecodeError. Both of these are
# returned MODEL CONTENT that could not become an AssistantDraft, so they belong
# in the bounded validation/repair ladder: never an unhandled 500, never a 200
# evidence refusal, never reclassified as a provider outage.

GIANT_INT_DIGITS = 5000  # > sys.get_int_max_str_digits() default of 4300
DEEP_NEST_DEPTH = 3000  # exceeds the JSON scanner's recursion headroom


def giant_numeric_lexeme_json() -> str:
    """Under the raw bound, but json.loads raises ValueError (not a
    JSONDecodeError) from CPython's integer-string conversion limit."""
    return (
        '{"intent":"equipment_question","claims":[],"confidence":'
        + "1" * GIANT_INT_DIGITS
        + ',"needs_ticket":false,"ticket_draft":null}'
    )


def deeply_nested_json() -> str:
    """Under the raw bound, but json.loads raises RecursionError."""
    return (
        '{"intent":"equipment_question","claims":'
        + "[" * DEEP_NEST_DEPTH
        + "]" * DEEP_NEST_DEPTH
        + ',"confidence":0.5,"needs_ticket":false,"ticket_draft":null}'
    )


def test_reproductions_are_under_the_raw_safety_bound():
    """The premise of this whole section: the raw guard does NOT fire, so these
    payloads genuinely reach the parser."""
    from app.config import DRAFT_RAW_RESPONSE_MAX_BYTES

    for payload in (giant_numeric_lexeme_json(), deeply_nested_json()):
        assert len(payload.encode("utf-8")) <= DRAFT_RAW_RESPONSE_MAX_BYTES

    with pytest.raises(ValueError) as int_exc:
        json.loads(giant_numeric_lexeme_json())
    assert not isinstance(int_exc.value, json.JSONDecodeError)

    with pytest.raises(RecursionError):
        json.loads(deeply_nested_json())


@pytest.mark.parametrize(
    "bad_payload",
    [
        pytest.param("not json at all {{{", id="malformed_json"),
        pytest.param(giant_numeric_lexeme_json(), id="giant_int_ValueError"),
        pytest.param(deeply_nested_json(), id="deep_nesting_RecursionError"),
    ],
)
def test_unparseable_draft_is_repaired_not_a_500(monkeypatch, bad_payload):
    cheap = QueueLLM([bad_payload, draft_json()], settings.cheap_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=QueueLLM([], settings.strong_model),
        ),
    )

    response = TestClient(app).post("/chat", json=CHAT)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["metering"]["model_calls"] == 2  # rejected, then repaired
    assert cheap.calls == 2


@pytest.mark.parametrize(
    "bad_payload",
    [
        pytest.param(giant_numeric_lexeme_json(), id="giant_int_ValueError"),
        pytest.param(deeply_nested_json(), id="deep_nesting_RecursionError"),
    ],
)
def test_unparseable_draft_exhausting_the_ladder_is_typed_not_a_500(
    monkeypatch, bad_payload
):
    """D. Every rung returns unusable content: the existing terminal behavior
    (200 refused after a completed ladder) — emphatically not a 500."""
    cheap = QueueLLM([bad_payload, bad_payload], settings.cheap_model)
    strong = QueueLLM([bad_payload], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )

    response = TestClient(app).post("/chat", json=CHAT)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "refused"
    assert body["metering"]["model_calls"] == 3


@pytest.mark.parametrize(
    "bad_payload",
    [
        pytest.param(giant_numeric_lexeme_json(), id="giant_int_ValueError"),
        pytest.param(deeply_nested_json(), id="deep_nesting_RecursionError"),
    ],
)
def test_unparseable_draft_usage_is_metered_exactly_once(bad_payload):
    """H. The malformed response was still billed."""
    client = MeteredQueueLLM([(bad_payload, CHEAP_IN, CHEAP_OUT)], settings.cheap_model)
    turn = fresh_turn()

    draft, raw, errors = draft_once(client, turn)

    assert draft is None  # rejected into the repair ladder
    assert errors and raw == bad_payload
    assert meter_totals(turn) == (1, CHEAP_IN, CHEAP_OUT)


def test_over_limit_payload_keeps_provider_fallback_semantics(monkeypatch):
    """G. Widening the parser boundary must not pull oversized output into the
    repair ladder: it stays a PROVIDER failure (one attempt per tier, 503).

    The stricter "rejected before json.loads ran" ordering is asserted at unit
    level in test_draft_contract.test_raw_response_over_the_safety_limit_fails_
    before_parsing — monkeypatching json.loads under a live TestClient would
    also break the HTTP layer's own JSON handling.
    """
    oversized = oversized_raw()
    cheap = QueueLLM([oversized], settings.cheap_model)
    strong = QueueLLM([oversized], settings.strong_model)
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever([make_chunk(score=0.80)]),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )

    response = TestClient(app).post("/chat", json=CHAT)

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "model_provider"
    assert cheap.calls == 1 and strong.calls == 1


# --- a failed required escalation prepares no side effects --------------------
#
# The terminal 503 decision must happen BEFORE any downstream side-effect
# preparation from the provisional cheap draft. Nothing reaches the client
# either way, but a proposal minted from a draft that policy never validated
# would sit in the process-local store holding a live HMAC token nobody can
# see — state that should never have been created.

TICKET_MESSAGE = "Open a ticket for DEV-1042, the X200 keeps overheating."


def ticket_draft_json(chunk_id: str = "handpiece-x200#1", quote: str | None = None) -> str:
    """A valid, grounded draft that also REQUESTS a ticket."""
    return json.dumps(
        {
            "intent": "ticket_request",
            "claims": [{"chunk_id": chunk_id, "quote": CHUNK_TEXT if quote is None else quote}],
            "confidence": 0.9,
            "needs_ticket": True,
            "ticket_draft": {
                "title": "X200 overheating",
                "body": "Persistent overheating after lubrication.",
                "severity": "medium",
            },
        }
    )


def strong_ticket_draft_json() -> str:
    return ticket_draft_json(chunk_id="handpiece-x200#2", quote=ALT_CHUNK_TEXT)


def weak_band_ticket_chat(monkeypatch, cheap, strong):
    install(
        monkeypatch,
        Pipeline(
            retriever=StaticRetriever(
                [make_chunk(score=WEAK_BAND), make_alt_chunk(score=0.45)]
            ),
            llm_client=cheap,
            strong_llm_client=strong,
        ),
    )
    return TestClient(app).post(
        "/chat", json={"session_id": "s1", "message": TICKET_MESSAGE}
    )


@pytest.fixture
def clean_proposal_store():
    from app.tools import tickets

    tickets.reset_state()
    yield tickets
    tickets.reset_state()


def test_required_strong_outage_with_cheap_ticket_draft_mints_no_proposal(
    monkeypatch, clean_proposal_store, tmp_path
):
    """A. Provider outage on the required escalation: 503 model_provider, and
    the provisional cheap ticket draft leaves no proposal and no token behind."""
    import app.audit as audit_module

    monkeypatch.setattr(audit_module, "AUDIT_PATH", tmp_path / "audit.jsonl")
    before = len(clean_proposal_store._PROPOSALS)
    cheap = QueueLLM([ticket_draft_json()], settings.cheap_model)
    strong = QueueLLM([PROVIDER_ERROR], settings.strong_model)

    response = weak_band_ticket_chat(monkeypatch, cheap, strong)

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "model_provider"
    assert len(clean_proposal_store._PROPOSALS) == before  # no orphan
    assert "approval_token" not in response.text
    assert audit_module.list_tickets() == []  # zero durable writes


def test_required_strong_unusable_output_with_cheap_ticket_draft_mints_no_proposal(
    monkeypatch, clean_proposal_store, tmp_path
):
    """B. Same for the model_policy terminal path."""
    import app.audit as audit_module

    monkeypatch.setattr(audit_module, "AUDIT_PATH", tmp_path / "audit.jsonl")
    before = len(clean_proposal_store._PROPOSALS)
    cheap = QueueLLM([ticket_draft_json()], settings.cheap_model)
    strong = QueueLLM(["not json {{{", "still not json }}}"], settings.strong_model)

    response = weak_band_ticket_chat(monkeypatch, cheap, strong)

    assert response.status_code == 503
    assert response.json()["detail"]["component"] == "model_policy"
    assert len(clean_proposal_store._PROPOSALS) == before
    assert audit_module.list_tickets() == []


def test_validated_strong_ticket_draft_still_mints_a_proposal(
    monkeypatch, clean_proposal_store, tmp_path
):
    """C. The successful required-strong path is unchanged: a validated strong
    ticket draft still reaches awaiting_approval with exactly one proposal."""
    import app.audit as audit_module

    monkeypatch.setattr(audit_module, "AUDIT_PATH", tmp_path / "audit.jsonl")
    before = len(clean_proposal_store._PROPOSALS)
    cheap = QueueLLM([ticket_draft_json()], settings.cheap_model)
    strong = QueueLLM([strong_ticket_draft_json()], settings.strong_model)

    response = weak_band_ticket_chat(monkeypatch, cheap, strong)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "awaiting_approval"
    assert body["proposal"] is not None
    assert body["proposal"]["approval_token"]
    assert len(clean_proposal_store._PROPOSALS) == before + 1
    # Shipped from the STRONG result, not the cheap provisional one.
    assert body["metering"]["source_ids"] == ["handpiece-x200#2"]
    assert audit_module.list_tickets() == []  # proposal only; still nothing written
