"""HTTP-level provider-failure semantics (Codex P1 regression suite).

The contract under test: infrastructure failures surface as structured 503s
with a named component, and HTTP 200 status=refused is reserved for
content/evidence refusals. No live keys, no network — every failure is
injected through fakes or httpx.MockTransport.
"""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import settings
from app.embeddings import EmbeddingProviderError, OpenAIEmbedder
from app.llm import LLMResult, ProviderError
from app.main import app
from app.pipeline import Pipeline
from app.retrieval import Retriever, ScoredChunk

CHAT = {"session_id": "s1", "message": "Why does the X200 overheat?"}

PROVIDER_ERROR = object()  # sentinel: this call dies provider-side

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
