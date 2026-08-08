"""Corpus chunking, disk-cached embeddings, pure-Python cosine search.

Provider-specific code lives in app.embeddings; this module depends only on
the EmbeddingProvider protocol. Score thresholds (refuse/escalate floors)
live in app.config and are applied by later pipeline stages, not here —
retrieval reports scores, it does not gate on them.
"""

import hashlib
import json
import math
from pathlib import Path

from pydantic import BaseModel

from app.config import settings
from app.embeddings import EmbeddingProvider, EmbeddingProviderError

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
KB_DIR = _DATA_DIR / "kb"
CACHE_PATH = _DATA_DIR / "embeddings.json"

# Absolute ceiling on results per query, independent of config (M6).
MAX_TOP_K = 20


class Chunk(BaseModel):
    doc_id: str
    heading: str
    chunk_id: str
    text: str
    source_sha256: str  # sha256 of the source document's bytes


class ScoredChunk(Chunk):
    score: float


def load_corpus(kb_dir: Path = KB_DIR) -> list[Chunk]:
    """Deterministic chunking: sorted *.md files, split on `## ` headings.

    Text before the first `## ` (the `# ` title line) is not a chunk.
    chunk_id = "<doc_id>#<section index>" — stable for identical corpus bytes.
    """
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        raw = path.read_bytes()
        doc_sha = hashlib.sha256(raw).hexdigest()
        doc_id = path.stem
        heading: str | None = None
        buf: list[str] = []
        index = 0

        def flush() -> None:
            nonlocal index
            if heading is None:
                return
            text = "\n".join([f"## {heading}", *buf]).strip()
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    heading=heading,
                    chunk_id=f"{doc_id}#{index}",
                    text=text,
                    source_sha256=doc_sha,
                )
            )
            index += 1

        for line in raw.decode("utf-8").replace("\r\n", "\n").split("\n"):
            if line.startswith("## "):
                flush()
                heading = line[3:].strip()
                buf = []
            elif heading is not None:
                buf.append(line)
        flush()
    return chunks


def corpus_sha256(chunks: list[Chunk]) -> str:
    """Single key over the whole corpus: any content change changes it."""
    per_doc = sorted({(c.doc_id, c.source_sha256) for c in chunks})
    joined = "\n".join(f"{doc_id}:{sha}" for doc_id, sha in per_doc)
    return hashlib.sha256(joined.encode()).hexdigest()


def cosine(a: list[float], b: list[float]) -> float:
    # Defense in depth: zip() would silently truncate mismatched vectors and
    # produce an apparently valid score. Fail loudly instead — the Retriever
    # checks dimensions before ever calling this, so reaching here with a
    # mismatch means a validation layer was bypassed.
    if len(a) != len(b):
        raise EmbeddingProviderError(
            f"cosine over mismatched vector dimensions: {len(a)} vs {len(b)}"
        )
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _vectors_valid(vectors: dict[str, list[float]]) -> bool:
    """Corpus vector sanity: non-empty, finite numerics, ONE dimensionality."""
    if not vectors:
        return False
    dims: set[int] = set()
    for vector in vectors.values():
        if not isinstance(vector, list) or not vector:
            return False
        dims.add(len(vector))
        for value in vector:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                return False
    return len(dims) == 1


class Retriever:
    """Embeds the corpus once (disk-cached), then answers cosine top-k queries."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        kb_dir: Path = KB_DIR,
        cache_path: Path = CACHE_PATH,
    ) -> None:
        self.provider = provider
        self.chunks = load_corpus(kb_dir)
        self.corpus_sha256 = corpus_sha256(self.chunks)
        self.cache_path = cache_path
        self.vectors = self._load_or_build()
        # The one expected embedding dimension. Guaranteed consistent by the
        # _vectors_valid checks in _load_or_build; every query vector must
        # match it exactly before any cosine runs.
        self.dim = len(next(iter(self.vectors.values())))

    def _load_or_build(self) -> dict[str, list[float]]:
        chunk_ids = [c.chunk_id for c in self.chunks]
        cached: dict | None = None
        if self.cache_path.exists():
            try:
                decoded = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(decoded, dict):
                    cached = decoded
            except (json.JSONDecodeError, UnicodeError):
                # A torn or non-UTF-8 cache is a miss. Rebuild it from the
                # provider, validate the replacement, and only then cache it.
                pass
        if cached is not None:
            cached_vectors = cached.get("vectors")
            if (
                cached.get("corpus_sha256") == self.corpus_sha256
                and cached.get("provider") == self.provider.name
                and isinstance(cached_vectors, dict)
                and set(cached_vectors) == set(chunk_ids)
                # A key-complete cache with malformed vectors (non-finite,
                # empty, ragged dimensionality) is a MISS, not an error: it
                # is rebuilt from the provider rather than trusted.
                and _vectors_valid(cached_vectors)
            ):
                return cached_vectors  # cache hit: no embedding calls

        embedded = self.provider.embed([c.text for c in self.chunks])
        if len(embedded) != len(chunk_ids):
            # dict(zip(...)) would silently drop the difference.
            raise EmbeddingProviderError(
                f"provider returned {len(embedded)} corpus vectors for "
                f"{len(chunk_ids)} chunks"
            )
        vectors = dict(zip(chunk_ids, embedded))
        if not _vectors_valid(vectors):
            # Never cache malformed vectors, whatever produced them.
            raise EmbeddingProviderError(
                "provider returned malformed corpus vectors (empty, ragged, "
                "or non-finite); refusing to cache them"
            )
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(
                {
                    "corpus_sha256": self.corpus_sha256,
                    "provider": self.provider.name,
                    "vectors": vectors,
                }
            ),
            encoding="utf-8",
        )
        return vectors

    def retrieve(self, query: str, top_k: int | None = None) -> list[ScoredChunk]:
        # Hard ceiling (M6): no caller — including one driven by untrusted
        # input — can widen the result set without bound.
        k = settings.retrieval_top_k if top_k is None else top_k
        k = max(1, min(k, MAX_TOP_K))
        query_vec = self.provider.embed([query])[0]
        if len(query_vec) != self.dim:
            # Without this check, zip() inside cosine would silently truncate
            # and rank on garbage. Dimension mismatch is infrastructure: 503.
            raise EmbeddingProviderError(
                f"query embedding dimension {len(query_vec)} does not match "
                f"corpus dimension {self.dim}"
            )
        scored = sorted(
            (
                ScoredChunk(
                    **chunk.model_dump(),
                    score=cosine(query_vec, self.vectors[chunk.chunk_id]),
                )
                for chunk in self.chunks
            ),
            key=lambda s: s.score,
            reverse=True,
        )
        return scored[:k]
