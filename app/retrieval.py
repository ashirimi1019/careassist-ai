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
from app.embeddings import EmbeddingProvider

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
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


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

    def _load_or_build(self) -> dict[str, list[float]]:
        chunk_ids = [c.chunk_id for c in self.chunks]
        if self.cache_path.exists():
            cached = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("corpus_sha256") == self.corpus_sha256
                and cached.get("provider") == self.provider.name
                and set(cached.get("vectors", {})) == set(chunk_ids)
            ):
                return cached["vectors"]  # cache hit: no embedding calls

        vectors = dict(
            zip(chunk_ids, self.provider.embed([c.text for c in self.chunks]))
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
