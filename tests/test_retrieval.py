"""M2: chunking, embedding cache, cosine retrieval. HashEmbedder only — no network."""

import re

import pytest

from app.embeddings import (
    EmbeddingProviderError,
    EmbeddingProviderUnavailable,
    HashEmbedder,
    select_provider,
)
from app.retrieval import KB_DIR, Retriever, corpus_sha256, cosine, load_corpus


class CountingEmbedder(HashEmbedder):
    """HashEmbedder that counts embed() calls, to observe cache behavior."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        return super().embed(texts)


def make_corpus(root, extra: str = ""):
    kb = root / "kb"
    kb.mkdir()
    (kb / "doc-a.md").write_text(
        "# Doc A\n\n## Alpha section\n\nAlpha body text.\n\n## Beta section\n\nBeta body text."
        + extra,
        encoding="utf-8",
    )
    (kb / "doc-b.md").write_text(
        "# Doc B\n\n## Gamma section\n\nGamma body text.", encoding="utf-8"
    )
    return kb


# --- chunking ---------------------------------------------------------------


def test_chunking_is_deterministic_and_complete(tmp_path):
    kb = make_corpus(tmp_path)
    first, second = load_corpus(kb), load_corpus(kb)
    assert [c.model_dump() for c in first] == [c.model_dump() for c in second]
    assert [c.chunk_id for c in first] == ["doc-a#0", "doc-a#1", "doc-b#0"]
    assert [c.heading for c in first] == ["Alpha section", "Beta section", "Gamma section"]
    assert corpus_sha256(first) == corpus_sha256(second)


def test_real_corpus_chunks_carry_all_fields():
    chunks = load_corpus()
    assert len(chunks) >= 20  # 10 docs x 3-4 sections
    for c in chunks:
        assert c.doc_id and c.heading and c.text
        assert c.chunk_id == f"{c.doc_id}#{c.chunk_id.split('#')[1]}"
        assert re.fullmatch(r"[0-9a-f]{64}", c.source_sha256)


def test_chunk_text_is_traceable_to_source_document():
    for c in load_corpus():
        source = (KB_DIR / f"{c.doc_id}.md").read_text(encoding="utf-8").replace(
            "\r\n", "\n"
        )
        assert c.text in source
        assert f"## {c.heading}" in source


# --- cache ------------------------------------------------------------------


def test_second_ingestion_reuses_cache(tmp_path):
    kb = make_corpus(tmp_path)
    cache = tmp_path / "embeddings.json"

    first = CountingEmbedder()
    Retriever(first, kb_dir=kb, cache_path=cache)
    assert first.calls == 1 and cache.exists()

    second = CountingEmbedder()
    r = Retriever(second, kb_dir=kb, cache_path=cache)
    assert second.calls == 0  # corpus embedding skipped entirely
    r.retrieve("alpha")
    assert second.calls == 1  # only the query was embedded


def test_corpus_change_invalidates_cache(tmp_path):
    kb = make_corpus(tmp_path)
    cache = tmp_path / "embeddings.json"
    old_sha = Retriever(CountingEmbedder(), kb_dir=kb, cache_path=cache).corpus_sha256

    (kb / "doc-a.md").write_text(
        "# Doc A\n\n## Alpha section\n\nEdited alpha body.", encoding="utf-8"
    )
    reembed = CountingEmbedder()
    r = Retriever(reembed, kb_dir=kb, cache_path=cache)
    assert reembed.calls == 1  # cache miss -> corpus re-embedded
    assert r.corpus_sha256 != old_sha


# --- cosine -----------------------------------------------------------------


def test_cosine_pure_python():
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine([1.0, 2.0], [-1.0, -2.0]) == pytest.approx(-1.0)
    assert cosine([0.0, 0.0], [1.0, 1.0]) == 0.0  # zero-vector guard


def test_cosine_refuses_mismatched_dimensions():
    """Defense in depth: zip() would silently truncate and produce a
    plausible score. It must raise instead."""
    with pytest.raises(EmbeddingProviderError, match="dimension"):
        cosine([1.0, 0.0], [1.0])


class TwoDimCorpusOneDimQueryEmbedder:
    """The exact Codex attack: 2-dim corpus vectors, 1-dim query vector."""

    name = "mismatch-2d-1d"

    def embed(self, texts):
        if len(texts) > 1:  # corpus batch
            return [[1.0, 0.0] for _ in texts]
        return [[1.0]]  # query


def test_query_dimension_mismatch_raises_typed_error(tmp_path):
    kb = make_corpus(tmp_path)
    r = Retriever(
        TwoDimCorpusOneDimQueryEmbedder(), kb_dir=kb, cache_path=tmp_path / "c.json"
    )
    assert r.dim == 2
    with pytest.raises(EmbeddingProviderError, match="dimension 1 does not match"):
        r.retrieve("alpha")


class WrongCountEmbedder(HashEmbedder):
    def embed(self, texts):
        return super().embed(texts)[:-1]  # one vector short


def test_wrong_corpus_vector_count_raises_not_truncates(tmp_path):
    kb = make_corpus(tmp_path)
    with pytest.raises(EmbeddingProviderError, match="corpus vectors"):
        Retriever(WrongCountEmbedder(), kb_dir=kb, cache_path=tmp_path / "c.json")
    assert not (tmp_path / "c.json").exists()  # nothing malformed cached


def test_malformed_cached_vectors_are_rebuilt_not_trusted(tmp_path):
    """A key-complete cache carrying a non-finite vector is a MISS: the
    corpus is re-embedded and the cache rewritten with valid vectors."""
    import json as json_module

    kb = make_corpus(tmp_path)
    cache = tmp_path / "embeddings.json"
    first = CountingEmbedder()
    Retriever(first, kb_dir=kb, cache_path=cache)

    poisoned = json_module.loads(cache.read_text(encoding="utf-8"))
    first_key = next(iter(poisoned["vectors"]))
    poisoned["vectors"][first_key] = [float("nan")] * len(
        poisoned["vectors"][first_key]
    )
    cache.write_text(json_module.dumps(poisoned), encoding="utf-8")

    rebuilder = CountingEmbedder()
    r = Retriever(rebuilder, kb_dir=kb, cache_path=cache)
    assert rebuilder.calls == 1  # rebuilt, not trusted
    assert all(all(x == x for x in v) for v in r.vectors.values())  # no NaN survives


def test_malformed_cache_document_is_rebuilt_not_raised_or_trusted(tmp_path):
    """A torn/corrupt cache file is infrastructure state, not an untyped JSON
    crash. Treat it as a cache miss and replace it only with validated vectors."""
    kb = make_corpus(tmp_path)
    cache = tmp_path / "embeddings.json"
    cache.write_text('{"vectors": [', encoding="utf-8")

    rebuilder = CountingEmbedder()
    r = Retriever(rebuilder, kb_dir=kb, cache_path=cache)

    assert rebuilder.calls == 1
    assert r.dim == rebuilder.dim
    persisted = __import__("json").loads(cache.read_text(encoding="utf-8"))
    assert set(persisted["vectors"]) == {c.chunk_id for c in r.chunks}


# --- retrieval --------------------------------------------------------------


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache") / "embeddings.json"
    return Retriever(HashEmbedder(), cache_path=cache)


def test_known_query_hits_expected_doc(retriever):
    results = retriever.retrieve("handpiece won't spin up")
    assert len(results) >= 3
    assert results[0].doc_id == "handpiece-x200"
    assert results[0].heading == "Handpiece will not spin up"
    assert all(r1.score >= r2.score for r1, r2 in zip(results, results[1:]))


def test_warranty_query_hits_warranty_doc(retriever):
    results = retriever.retrieve("how long is the standard warranty coverage")
    assert results[0].doc_id == "warranty-plans"


def test_unrelated_query_scores_low(retriever):
    related = retriever.retrieve("autoclave error code E04 temperature")[0].score
    unrelated = retriever.retrieve("quarterly payroll ledger reconciliation")[0].score
    assert unrelated < 0.3
    assert unrelated < related / 2


def test_results_carry_source_metadata(retriever):
    for r in retriever.retrieve("scanner calibration error", top_k=3):
        assert r.chunk_id.startswith(f"{r.doc_id}#")
        assert re.fullmatch(r"[0-9a-f]{64}", r.source_sha256)
        assert -1.0 <= r.score <= 1.0


def test_top_k_is_configurable(retriever):
    assert len(retriever.retrieve("sterilizer cycle", top_k=2)) == 2
    assert len(retriever.retrieve("sterilizer cycle")) == 5  # settings default


# --- provider selection -----------------------------------------------------


def test_no_credentials_fails_clearly_never_hash():
    with pytest.raises(EmbeddingProviderUnavailable, match="VOYAGE_API_KEY"):
        select_provider(env={})


def test_present_key_points_at_pending_client():
    with pytest.raises(NotImplementedError, match="M2 blocker"):
        select_provider(env={"VOYAGE_API_KEY": "x"})
