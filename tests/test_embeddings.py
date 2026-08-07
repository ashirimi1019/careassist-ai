"""OpenAI embedding adapter: request shape, response parsing, provider selection.

Network is mocked via httpx.MockTransport — the real API is exercised once,
manually, in the M2 smoke run. HashEmbedder stays tests-only and is covered
in test_retrieval.py.
"""

import json

import httpx
import pytest

from app.embeddings import OpenAIEmbedder, select_provider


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


def test_embed_raises_on_http_error():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(401, json={"error": {"message": "bad key"}})
    )
    embedder = OpenAIEmbedder(api_key="sk-bad", transport=transport)
    with pytest.raises(httpx.HTTPStatusError):
        embedder.embed(["alpha"])


def test_provider_name_pins_model():
    embedder = OpenAIEmbedder(api_key="sk-test")
    assert embedder.name == "openai/text-embedding-3-small"


def test_select_provider_returns_openai_embedder():
    provider = select_provider(env={"OPENAI_API_KEY": "sk-test"})
    assert isinstance(provider, OpenAIEmbedder)
    assert provider.name == "openai/text-embedding-3-small"
