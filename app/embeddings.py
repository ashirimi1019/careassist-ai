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
import os
import re
from collections.abc import Mapping
from typing import Protocol

import httpx


class EmbeddingProviderUnavailable(RuntimeError):
    """No usable embedding credential in the environment."""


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
        with httpx.Client(transport=self._transport, timeout=30.0) as client:
            response = client.post(
                self._URL,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._MODEL, "input": texts},
            )
        response.raise_for_status()
        data = response.json()["data"]
        return [item["embedding"] for item in sorted(data, key=lambda d: d["index"])]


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
