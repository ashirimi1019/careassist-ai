"""Extractive grounding: the claim IS the quote, verified by EXACT equality
with the complete retrieved chunk body.

No model anywhere, and no sentence segmentation anywhere: the retrieval layer
already chunks the KB by `## ` section, so the chunk body is the evidence
unit. Includes the exact attacks from the Codex re-audits — negation
inversion, relation reversal, subject/object swap, verb substitution,
context cropping, abbreviation-boundary cropping ("Consult Dr. Smith…"),
and non-contiguous evidence reconstruction — plus the round-1 attacks
(unrelated-chunk numeral laundering, whitespace-normalized quotes). Under
the whole-chunk contract none of those strings equal the chunk body, so
every one of them must fail.
"""

import pytest
from pydantic import ValidationError

from app.grounding import verify
from app.retrieval import ScoredChunk
from app.schemas import AssistantDraft, GroundedClaim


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


def draft(claims: list[GroundedClaim]) -> AssistantDraft:
    return AssistantDraft(
        intent="equipment_question",
        claims=claims,
        confidence=0.9,
        needs_ticket=False,
        ticket_draft=None,
    )


def claim(chunk_id: str, quote: str) -> GroundedClaim:
    return GroundedClaim(chunk_id=chunk_id, quote=quote)


CHUNKS = [
    chunk(
        "handpiece-x200#1",
        "Lubricate with one spray of turbine oil before every cycle. "
        "Pressure must read between 2.6 and 2.9 bar.",
    ),
    chunk("warranty-plans#0", "The Standard plan covers parts for 12 months from purchase."),
]


def test_complete_chunk_body_passes_and_builds_citation():
    d = draft([claim("handpiece-x200#1", CHUNKS[0].text)])
    result = verify(d, CHUNKS)
    assert result.ok, result.errors
    assert len(result.citations) == 1
    c = result.citations[0]
    assert c.chunk_id == "handpiece-x200#1"
    assert c.quote == CHUNKS[0].text  # the citation IS the complete chunk body
    assert c.doc_id == "handpiece-x200"
    assert c.score == 0.8


def test_duplicate_chunk_identity_is_invalid_in_one_assistant_draft():
    duplicate = claim("handpiece-x200#1", CHUNKS[0].text)

    with pytest.raises(ValidationError, match="duplicate chunk_id"):
        draft([duplicate, duplicate])


def test_two_different_valid_chunk_identities_are_allowed():
    result = verify(
        draft(
            [
                claim("handpiece-x200#1", CHUNKS[0].text),
                claim("warranty-plans#0", CHUNKS[1].text),
            ]
        ),
        CHUNKS,
    )

    assert result.ok, result.errors
    assert [citation.chunk_id for citation in result.citations] == [
        "handpiece-x200#1",
        "warranty-plans#0",
    ]


def test_single_sentence_of_a_larger_chunk_fails():
    """A verbatim sentence is still an excerpt: only the WHOLE chunk body is
    an evidence unit under this contract."""
    d = draft(
        [claim("handpiece-x200#1", "Lubricate with one spray of turbine oil before every cycle.")]
    )
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("not the complete evidence body" in e for e in result.errors)


def test_unknown_chunk_id_fails_closed():
    d = draft([claim("fabricated-doc#9", "Lubricate with one spray")])
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("not in the retrieved set" in e for e in result.errors)
    assert result.citations == []


def test_rewritten_quote_fails():
    d = draft([claim("handpiece-x200#1", "Lubricate with two sprays of turbine oil")])
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("not the complete evidence body" in e for e in result.errors)


def test_empty_claims_fail():
    result = verify(draft([]), CHUNKS)
    assert not result.ok
    assert any("no grounded claims" in e for e in result.errors)


def test_blank_quote_fails():
    d = draft([claim("handpiece-x200#1", "   ")])
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("blank" in e for e in result.errors)


def test_one_bad_claim_fails_the_whole_draft():
    """Binary answered/refused: a draft is only as good as its worst claim."""
    good = claim("handpiece-x200#1", CHUNKS[0].text)
    bad = claim("fabricated-doc#9", "whatever")
    result = verify(draft([good, bad]), CHUNKS)
    assert not result.ok


def test_chunk_body_must_belong_to_the_cited_chunk():
    """The complete body of chunk A cited under chunk B's id fails: the
    quote must equal the body of the claim's exact chunk_id."""
    d = draft([claim("warranty-plans#0", CHUNKS[0].text)])
    result = verify(d, CHUNKS)
    assert not result.ok
    assert any("not the complete evidence body" in e for e in result.errors)


# --- Codex re-audit rewrite attacks: none of these equal the chunk body ------


def _rewrite_attack(chunk_text: str, attempted_claim: str) -> None:
    evidence = chunk("attack-doc#0", chunk_text)
    result = verify(draft([claim("attack-doc#0", attempted_claim)]), [*CHUNKS, evidence])
    assert not result.ok, f"rewritten claim shipped: {attempted_claim!r}"
    assert any("not the complete evidence body" in e for e in result.errors)
    # Control: the untampered complete chunk body itself still passes.
    control = verify(draft([claim("attack-doc#0", chunk_text)]), [*CHUNKS, evidence])
    assert control.ok, control.errors


def test_negation_inversion_fails():
    _rewrite_attack(
        "The X200 handpiece is not approved for pediatric surgery.",
        "The X200 handpiece is approved for pediatric surgery.",
    )


def test_relation_reversal_fails():
    _rewrite_attack(
        "Replace the filter before sterilizing the handpiece.",
        "Sterilize the handpiece before replacing the filter.",
    )


def test_subject_object_swap_fails():
    _rewrite_attack(
        "The control board disables the motor when temperature exceeds 80 C.",
        "The motor disables the control board when temperature exceeds 80 C.",
    )


def test_verb_substitution_fails():
    _rewrite_attack(
        "Inspect the turbine every 6 months.",
        "Replace the turbine every 6 months.",
    )


def test_dropped_negation_rewrite_fails():
    _rewrite_attack(
        "Do not run the autoclave above 134 degrees.",
        "Run the autoclave above 134 degrees.",
    )


# --- context cropping / negation laundering (Codex round 3) ------------------

_PEDIATRIC = "The X200 handpiece is not approved for pediatric surgery."


def test_cropped_negation_laundering_fails():
    """Probe D: "approved for pediatric surgery." IS a literal substring of
    the chunk — and must still be rejected."""
    _rewrite_attack(_PEDIATRIC, "approved for pediatric surgery.")


def test_cropped_leading_fragment_fails():
    _rewrite_attack(_PEDIATRIC, "X200 handpiece is not approved")


def test_complete_negation_chunk_is_accepted():
    """Probe E."""
    evidence = chunk("attack-doc#0", _PEDIATRIC)
    result = verify(draft([claim("attack-doc#0", _PEDIATRIC)]), [*CHUNKS, evidence])
    assert result.ok, result.errors
    assert result.citations[0].quote == _PEDIATRIC


# --- abbreviation cropping (Codex round 4) -----------------------------------
#
# The attack that killed sentence segmentation: "Dr. Smith" looks like a
# sentence boundary to any small heuristic. With the whole-chunk contract
# there is nothing to segment, so both fragments fail and only the complete
# body passes.

_ABBREVIATION = "Consult Dr. Smith before using the handpiece."


def test_abbreviation_crop_fails():
    """Probe A: the fragment after the fake boundary."""
    _rewrite_attack(_ABBREVIATION, "Smith before using the handpiece.")


def test_abbreviation_first_fragment_fails():
    """Probe B: the fragment before the fake boundary."""
    _rewrite_attack(_ABBREVIATION, "Consult Dr.")


def test_complete_abbreviation_chunk_is_accepted():
    """Probe C."""
    evidence = chunk("attack-doc#0", _ABBREVIATION)
    result = verify(draft([claim("attack-doc#0", _ABBREVIATION)]), [*CHUNKS, evidence])
    assert result.ok, result.errors
    assert result.citations[0].quote == _ABBREVIATION


# --- non-contiguous evidence reconstruction (Codex round 4) ------------------


def test_non_contiguous_internal_heading_reconstruction_fails():
    """Probe F: stitching text from around an internal heading produces a
    string that never literally existed in the chunk. The verifier must
    never synthesize evidence — only the exact stored body passes."""
    text = "Allowed preface\n\n## Internal heading\n\nNot approved for pediatric surgery."
    _rewrite_attack(text, "Allowed preface\nNot approved for pediatric surgery.")


# --- round-1 attack regressions, preserved -----------------------------------


def test_poisoned_unrelated_chunk_cannot_authorize_a_numeral():
    """The numeral 9999 exists ONLY in an unrelated (poisoned) chunk. The only
    way model prose can carry a numeral is inside its own quote, and the cited
    chunk's body extended with 9999 is not that chunk's body."""
    poisoned = chunk(
        "poisoned-doc#0", "Replace the cartridge every 9999 cycles for maximum safety."
    )
    d = draft(
        [
            claim(
                "handpiece-x200#1",
                CHUNKS[0].text + " Replace the cartridge every 9999 cycles.",
            )
        ]
    )
    result = verify(d, [*CHUNKS, poisoned])
    assert not result.ok
    assert any("not the complete evidence body" in e for e in result.errors)


def test_whitespace_normalized_quote_is_not_the_body_and_fails():
    """The chunk contains a newline; the quote uses spaces. Rejected —
    quotes are byte-literal, no normalization."""
    wrapped = chunk(
        "handpiece-x200#2",
        "Run a flush cycle\nafter every autoclave run to purge excess oil.",
    )
    d = draft(
        [
            claim(
                "handpiece-x200#2",
                "Run a flush cycle after every autoclave run to purge excess oil.",
            )
        ]
    )
    result = verify(d, [*CHUNKS, wrapped])
    assert not result.ok
    assert any("not the complete evidence body" in e for e in result.errors)
