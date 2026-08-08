"""OpenAI embedding adapter: request shape, response parsing, provider selection.

Network is mocked via httpx.MockTransport — the real API is exercised once,
manually, in the M2 smoke run. HashEmbedder stays tests-only and is covered
in test_retrieval.py.
"""

import json

import httpx
import pytest

from app.embeddings import EmbeddingProviderError, OpenAIEmbedder, select_provider


def make_transport(captured: list[httpx.Request], vectors: dict[int, list[float]]):
    """MockTransport that records requests and answers like the OpenAI API,
    deliberately returning `data` out of index order to prove reordering."""

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        n = len(json.loads(request.content)["input"])
        data = [
            {"index": i, "embedding": vectors.get(i, [float(i), 1.0])}
            for i in reversed(range(n))
        ]
        return httpx.Response(200, json={"data": data, "model": "text-embedding-3-small"})

    return httpx.MockTransport(handler)


def test_embed_sends_model_auth_and_batched_input():
    captured: list[httpx.Request] = []
    embedder = OpenAIEmbedder(api_key="sk-test", transport=make_transport(captured, {}))

    embedder.embed(["alpha", "beta"])

    assert len(captured) == 1  # one batched request, not one per text
    req = captured[0]
    assert req.url == "https://api.openai.com/v1/embeddings"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content)
    assert body["model"] == "text-embedding-3-small"
    assert body["input"] == ["alpha", "beta"]


def test_embed_returns_vectors_in_input_order():
    vectors = {0: [1.0, 0.0], 1: [0.0, 1.0], 2: [0.5, 0.5]}
    embedder = OpenAIEmbedder(
        api_key="sk-test", transport=make_transport([], vectors)
    )
    # transport answers with data reversed; adapter must sort by index
    assert embedder.embed(["a", "b", "c"]) == [vectors[0], vectors[1], vectors[2]]


def _embedder(handler) -> OpenAIEmbedder:
    return OpenAIEmbedder(api_key="sk-test", transport=httpx.MockTransport(handler))


def test_non_2xx_response_is_a_typed_provider_error():
    embedder = _embedder(
        lambda request: httpx.Response(401, json={"error": {"message": "bad key"}})
    )
    with pytest.raises(EmbeddingProviderError, match="HTTP 401"):
        embedder.embed(["alpha"])


def test_connection_failure_is_a_typed_provider_error():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(EmbeddingProviderError, match="ConnectError"):
        _embedder(refuse).embed(["alpha"])


def test_timeout_is_a_typed_provider_error():
    def slow(request):
        raise httpx.ReadTimeout("timed out")

    with pytest.raises(EmbeddingProviderError, match="ReadTimeout"):
        _embedder(slow).embed(["alpha"])


# --- response validation: nothing malformed may escape the adapter -----------


def _payload_embedder(data) -> OpenAIEmbedder:
    return _embedder(lambda request: httpx.Response(200, json={"data": data}))


def test_wrong_embedding_count_is_rejected():
    embedder = _payload_embedder([{"index": 0, "embedding": [1.0, 0.0]}])
    with pytest.raises(EmbeddingProviderError, match="expected 2 embeddings"):
        embedder.embed(["a", "b"])


def test_duplicate_or_out_of_range_indices_are_rejected():
    dupes = [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [2.0]}]
    with pytest.raises(EmbeddingProviderError, match="indices"):
        _payload_embedder(dupes).embed(["a", "b"])
    out_of_range = [{"index": 0, "embedding": [1.0]}, {"index": 5, "embedding": [2.0]}]
    with pytest.raises(EmbeddingProviderError, match="indices"):
        _payload_embedder(out_of_range).embed(["a", "b"])


def test_inconsistent_dimensions_are_rejected():
    ragged = [{"index": 0, "embedding": [1.0, 2.0]}, {"index": 1, "embedding": [1.0]}]
    with pytest.raises(EmbeddingProviderError, match="dimensions"):
        _payload_embedder(ragged).embed(["a", "b"])


def test_non_finite_values_are_rejected():
    # NaN survives httpx's lenient JSON parse; the adapter must still refuse it.
    def handler(request):
        return httpx.Response(
            200,
            content=b'{"data": [{"index": 0, "embedding": [1.0, NaN]}]}',
            headers={"content-type": "application/json"},
        )

    with pytest.raises(EmbeddingProviderError, match="non-finite"):
        _embedder(handler).embed(["a"])


def test_non_numeric_values_are_rejected():
    bad = [{"index": 0, "embedding": [1.0, "x"]}]
    with pytest.raises(EmbeddingProviderError, match="non-finite or non-numeric"):
        _payload_embedder(bad).embed(["a"])


def test_missing_data_key_is_rejected():
    embedder = _embedder(lambda request: httpx.Response(200, json={"nope": []}))
    with pytest.raises(EmbeddingProviderError, match="'data'"):
        embedder.embed(["a"])


def test_provider_name_pins_model():
    embedder = OpenAIEmbedder(api_key="sk-test")
    assert embedder.name == "openai/text-embedding-3-small"


def test_select_provider_returns_openai_embedder():
    provider = select_provider(env={"OPENAI_API_KEY": "sk-test"})
    assert isinstance(provider, OpenAIEmbedder)
    assert provider.name == "openai/text-embedding-3-small"
