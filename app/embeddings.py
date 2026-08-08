"""Embedding providers, isolated from retrieval logic.

`app.retrieval` depends only on the `EmbeddingProvider` protocol; everything
provider-specific lives here. Per SPEC §6 the runtime provider is Voyage
`voyage-3-lite` (primary) or OpenAI `text-embedding-3-small` (fallback),
selected by whichever API key exists — via ~30 lines of direct httpx, no SDK.

OpenAI is implemented; the Voyage client is not (no VOYAGE_API_KEY has ever
been available to exercise it), so that branch of `select_provider()` still
fails loudly instead of shipping untested code. `HashEmbedder` exists for
tests only and is never selected at runtime.
"""

import hashlib
import math
import os
import re
from collections.abc import Mapping
from typing import Any, Protocol

import httpx


class EmbeddingProviderUnavailable(RuntimeError):
    """No usable embedding credential in the environment. Configuration."""


class EmbeddingProviderError(RuntimeError):
    """Embedding infrastructure failure at request time: network error,
    non-2xx API response, or a malformed/inconsistent response payload.

    Deliberately distinct from EmbeddingProviderUnavailable (a missing key is
    an operator problem; this is a runtime one) and NEVER folded into a
    content refusal: /chat maps it to a structured HTTP 503. Raised BEFORE
    any vector is returned, so nothing malformed can reach the disk cache."""


class EmbeddingProvider(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    """Deterministic seeded feature-hashing embedder. TESTS ONLY (SPEC §6).

    Hashes word tokens into a signed fixed-dim vector, so cosine similarity
    approximates lexical overlap — no network, identical output for identical
    input. Never returned by select_provider().
    """

    # Stopwords carry no signal for lexical overlap and, on short chunks,
    # drown out content words — a real semantic embedder needs no such filter.
    _STOPWORDS = frozenset(
        "a an and are as at be but by do does for from has have how if in is it "
        "its long many more most no not of on or over s should t that the their "
        "them then there these they this to under until up what when where which "
        "while who why will with won would you your".split()
    )

    def __init__(self, dim: int = 256, seed: int = 13) -> None:
        self.dim = dim
        self.seed = seed
        self.name = f"hash-test-only-d{dim}-s{seed}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token in self._STOPWORDS:
                continue
            digest = hashlib.sha256(f"{self.seed}:{token}".encode()).digest()
            h = int.from_bytes(digest[:8], "big")
            sign = 1.0 if h & 1 == 0 else -1.0
            vec[(h >> 1) % self.dim] += sign
        return vec


class OpenAIEmbedder:
    """OpenAI `text-embedding-3-small` over direct httpx, one batched request.

    The whole corpus (~30 chunks) fits in a single call — the API accepts up
    to 2048 inputs per request, so no batching loop is needed at this scale.
    `transport` is injectable so tests never touch the network.
    """

    _URL = "https://api.openai.com/v1/embeddings"
    _MODEL = "text-embedding-3-small"

    def __init__(
        self, api_key: str, transport: httpx.BaseTransport | None = None
    ) -> None:
        self._api_key = api_key
        self._transport = transport
        self.name = f"openai/{self._MODEL}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            with httpx.Client(transport=self._transport, timeout=30.0) as client:
                response = client.post(
                    self._URL,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    json={"model": self._MODEL, "input": texts},
                )
        except httpx.HTTPError as exc:  # timeouts, connection loss, protocol errors
            raise EmbeddingProviderError(
                f"embedding request failed: {type(exc).__name__}: {exc}"
            ) from exc
        if response.status_code != 200:
            raise EmbeddingProviderError(
                f"embedding API returned HTTP {response.status_code}"
            )
        return _validated_vectors(response, expected=len(texts))


def _validated_vectors(response: httpx.Response, expected: int) -> list[list[float]]:
    """Parse and validate an embeddings response; raise rather than return
    anything malformed. Every check here exists so a bad payload can never be
    ranked against or written into the disk cache."""
    try:
        data = response.json()["data"]
    except (ValueError, KeyError, TypeError) as exc:
        raise EmbeddingProviderError(f"embedding response is not valid JSON with a 'data' list: {exc}") from exc
    if not isinstance(data, list) or len(data) != expected:
        got = len(data) if isinstance(data, list) else type(data).__name__
        raise EmbeddingProviderError(f"expected {expected} embeddings, got {got}")

    by_index: dict[int, list[Any]] = {}
    for item in data:
        if not isinstance(item, dict):
            raise EmbeddingProviderError("embedding entry is not an object")
        index, vector = item.get("index"), item.get("embedding")
        if not isinstance(index, int) or isinstance(index, bool):
            raise EmbeddingProviderError(f"embedding entry has non-integer index {index!r}")
        if index in by_index or not 0 <= index < expected:
            raise EmbeddingProviderError(f"embedding indices are not exactly 0..{expected - 1}")
        if not isinstance(vector, list) or not vector:
            raise EmbeddingProviderError(f"embedding at index {index} is not a non-empty list")
        by_index[index] = vector

    dims = {len(v) for v in by_index.values()}
    if len(dims) != 1:
        raise EmbeddingProviderError(f"inconsistent embedding dimensions: {sorted(dims)}")
    for index, vector in by_index.items():
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise EmbeddingProviderError(
                    f"embedding at index {index} contains a non-finite or non-numeric value"
                )
    return [by_index[i] for i in range(expected)]


def select_provider(env: Mapping[str, str] | None = None) -> EmbeddingProvider:
    """Pick the runtime embedding provider from available credentials.

    OPENAI_API_KEY yields the real OpenAI embedder. VOYAGE_API_KEY still
    points at the unimplemented voyage-3-lite client; no key names exactly
    what to set. HashEmbedder is never a fallback.
    """
    env = os.environ if env is None else env
    if env.get("VOYAGE_API_KEY"):
        raise NotImplementedError(
            "VOYAGE_API_KEY found, but the voyage-3-lite httpx client is not "
            "implemented yet: no embedding credential existed at M2 build time. "
            "Implement it here (M2 blocker) before first runtime use."
        )
    if env.get("OPENAI_API_KEY"):
        return OpenAIEmbedder(api_key=env["OPENAI_API_KEY"])
    raise EmbeddingProviderUnavailable(
        "No embedding credential found. Set VOYAGE_API_KEY (primary, "
        "voyage-3-lite) or OPENAI_API_KEY (fallback, text-embedding-3-small)."
    )
