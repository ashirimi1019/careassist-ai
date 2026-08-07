"""Grounding verification: citation existence, quote spans, numerals. No model."""

from app.grounding import parse_citation, verify
from app.retrieval import ScoredChunk
from app.schemas import AssistantDraft


def chunk(chunk_id: str, text: str, score: float = 0.8) -> ScoredChunk:
    doc_id = chunk_id.split("#")[0]
    return ScoredChunk(
        doc_id=doc_id,
        heading="Test heading",
        chunk_id=chunk_id,
        text=text,
        source_sha256="0" * 64,
        score=score,
    )


def draft(answer: str, citations: list[str]) -> AssistantDraft:
    return AssistantDraft(
        intent="equipment_question",
        answer_markdown=answer,
        citations=citations,
        confidence=0.9,
        needs_ticket=False,
        ticket_draft=None,
    )


CHUNKS = [
    chunk("handpiece-x200#1", "Lubricate with one spray of turbine oil before every cycle. Pressure must read between 2.6 and 2.9 bar."),
    chunk("warranty-plans#0", "The Standard plan covers parts for 12 months from purchase."),
]


def test_valid_citation_passes_and_builds_citation():
    d = draft(
        "Lubricate before every cycle.",
        ["handpiece-x200#1::Lubricate with one spray of turbine oil before every cycle."],
    )
    result = verify(d, CHUNKS)
    assert result.ok, result.errors
    assert len(result.citations) == 1
    c = result.citations[0]
    assert c.chunk_id == "handpiece-x200#1"
    assert c.quote in CHUNKS[0].text  # verbatim substring of the cited chunk
    assert c.doc_id == "handpiece-x200"
    assert c.score == 0.8


def test_unknown_chunk_id_fails_closed():
    d = draft("Answer.", ["fabricated-doc#9::Lubricate with one spray"])
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("not in the retrieved set" in e for e in result.errors)
    assert result.citations == []


def test_tampered_quote_fails():
    d = draft("Answer.", ["handpiece-x200#1::Lubricate with two sprays of turbine oil"])
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("not a verbatim substring" in e for e in result.errors)


def test_malformed_citation_string_fails():
    d = draft("Answer.", ["handpiece-x200#1 Lubricate before every cycle"])
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("malformed citation" in e for e in result.errors)


def test_empty_citations_fail():
    d = draft("Answer.", [])
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("no citations" in e for e in result.errors)


def test_quote_whitespace_insensitive():
    d = draft(
        "Pressure info.",
        ["handpiece-x200#1::Pressure must read\nbetween  2.6 and 2.9 bar."],
    )
    result = verify(d, CHUNKS)
    assert result.ok, result.errors


def test_numeral_absent_from_chunks_fails():
    d = draft(
        "Coverage lasts 24 months.",
        ["warranty-plans#0::The Standard plan covers parts for 12 months from purchase."],
    )
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("numeral '24'" in e for e in result.errors)


def test_numerals_present_in_chunks_pass():
    d = draft(
        "Coverage lasts 12 months; pressure is 2.6 to 2.9 bar.",
        ["warranty-plans#0::The Standard plan covers parts for 12 months from purchase."],
    )
    result = verify(d, CHUNKS)
    assert result.ok, result.errors


def test_parse_citation():
    assert parse_citation("a#1::quote text") == ("a#1", "quote text")
    assert parse_citation("a#1:: quote :: with sep ") == ("a#1", "quote :: with sep")
    assert parse_citation("no separator here") is None
    assert parse_citation("::empty id") is None
    assert parse_citation("a#1::") is None
