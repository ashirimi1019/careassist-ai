"""Grounding verification — the hard gate between a model draft and an answer.

STRICTLY EXTRACTIVE, pure functions, no model in the path. The draft's answer
is a list of GroundedClaim entries, and a claim IS its quote — there is no
free-form text field at all.

The contract: **a model-authored factual claim may reproduce exactly one
complete retrieved chunk body.** The retrieval layer already segments the KB
deterministically — every `## ` section is one chunk — so the retrieved
chunk's stored text IS the evidence unit. There is no sentence segmentation,
no heuristic parsing, and no reconstruction of evidence text: the verifier
compares against `chunk.text` exactly as retrieval stored it.

Per claim:

1. chunk_id must name a chunk in the retrieved set (unknown IDs fail closed).
2. quote must EQUAL that exact chunk's text, character-for-character
   (whitespace included). Exact equality — no normalization, no substring,
   no sentence splitting, no cropping of any kind. A cropped phrase
   ("approved for pediatric surgery." cut out of "The X200 handpiece is not
   approved for pediatric surgery."), an abbreviation-split fragment
   ("Smith before using the handpiece."), or any rewritten variant (added or
   dropped negation, reversed relations, swapped subject/object, substituted
   verbs, altered numbers, normalized whitespace) is not the chunk body and
   cannot ship. Neither can text stitched together across parts of a chunk:
   the verifier never synthesizes evidence text that does not literally
   exist in the retrieved representation.
3. quote must not be blank.
4. Defense in depth: the quote must also be literally present in
   `chunk.text`. Equality makes this logically redundant today; it is kept
   as an explicit second gate so that any future change to the evidence
   representation fails closed rather than silently widening the contract.

Because the shipped model-authored text is exactly the verified chunk
bodies, a numeral can appear in it only if the cited chunk literally
contains it — an unrelated (or poisoned) chunk elsewhere in the retrieved
set authorizes nothing. Deterministic Python templates (the warranty
sentence) are appended after this gate and carry their numerals from typed
tool results.

What this contract does and does not claim: model-authored factual output
may only reproduce complete retrieved chunk bodies. It is NOT semantic
entailment — a model could still select a true-but-irrelevant chunk. Exact
whole-chunk equality is the honest deterministic ceiling; the citation card
in the UI shows the source document and heading alongside the quoted body.

One failing claim fails the whole draft into the bounded
repair/escalate/refuse ladder: the product ships binary answered/refused,
never a partially-grounded answer.
"""

from dataclasses import dataclass, field

from app.retrieval import ScoredChunk
from app.schemas import AssistantDraft, Citation


@dataclass
class GroundingResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)


def verify(draft: AssistantDraft, retrieved: list[ScoredChunk]) -> GroundingResult:
    by_id = {c.chunk_id: c for c in retrieved}
    errors: list[str] = []
    citations: list[Citation] = []

    if not draft.claims:
        errors.append("draft carries no grounded claims; an answer needs at least one")

    for i, claim in enumerate(draft.claims):
        label = f"claim {i + 1}"
        chunk = by_id.get(claim.chunk_id)
        if chunk is None:
            errors.append(
                f"{label} cites chunk_id {claim.chunk_id!r} which is not in the retrieved set"
            )
            continue
        if not claim.quote.strip():
            errors.append(f"{label}: quote is blank")
            continue
        if claim.quote != chunk.text:
            errors.append(
                f"{label}: quote is not the complete evidence body of chunk "
                f"{claim.chunk_id!r} (copy that document's ENTIRE text "
                "character-for-character, whitespace included — do not crop, "
                "trim, rewrite, reorder, or paraphrase it)"
            )
            continue
        if claim.quote not in chunk.text:
            # Unreachable while the contract is exact equality; retained as an
            # explicit fail-closed gate for any future representation change.
            errors.append(
                f"{label}: quote is not literally present in chunk {claim.chunk_id!r}"
            )
            continue
        citations.append(
            Citation(
                doc_id=chunk.doc_id,
                heading=chunk.heading,
                chunk_id=chunk.chunk_id,
                quote=claim.quote,
                score=chunk.score,
            )
        )

    return GroundingResult(ok=not errors, errors=errors, citations=citations)
