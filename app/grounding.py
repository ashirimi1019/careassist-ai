"""Grounding verification — the hard gate between a model draft and an answer.

Pure functions, no model in the path. A draft passes only if:

1. Every citation names a chunk_id present in the retrieved set (unknown IDs
   fail closed).
2. Every citation carries a quote that is a verbatim substring of that chunk's
   text (whitespace-run-insensitive: the words must appear, in order,
   character-for-character apart from whitespace collapsing).
3. Every numeral in answer_markdown appears in a retrieved chunk or a tool
   result — a number the corpus never stated cannot be shipped.

Citation wire format: AssistantDraft.citations is list[str] per SPEC §4; each
string must be "<chunk_id>::<verbatim quote>" so the model supplies both the
source ID and the evidence span. Anything that does not parse fails closed.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.retrieval import ScoredChunk
from app.schemas import AssistantDraft, Citation

CITATION_SEPARATOR = "::"

_NUMERAL_RE = re.compile(r"\d+(?:[.,]\d+)*")


@dataclass
class GroundingResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _numerals(text: str) -> set[str]:
    # Trailing sentence punctuation is not part of the number.
    return {m.rstrip(".,") for m in _NUMERAL_RE.findall(text)}


def _numeral_variants(tokens: set[str]) -> set[str]:
    return tokens | {t.replace(",", "") for t in tokens}


def parse_citation(raw: str) -> tuple[str, str] | None:
    """Split '<chunk_id>::<quote>' into its parts; None if malformed."""
    if CITATION_SEPARATOR not in raw:
        return None
    chunk_id, quote = raw.split(CITATION_SEPARATOR, 1)
    chunk_id, quote = chunk_id.strip(), quote.strip()
    if not chunk_id or not quote:
        return None
    return chunk_id, quote


def verify(
    draft: AssistantDraft,
    retrieved: list[ScoredChunk],
    tool_results: list[Any] | None = None,
) -> GroundingResult:
    by_id = {c.chunk_id: c for c in retrieved}
    errors: list[str] = []
    citations: list[Citation] = []

    if not draft.citations:
        errors.append("answer carries no citations; an answered draft needs at least one")

    for raw in draft.citations:
        parsed = parse_citation(raw)
        if parsed is None:
            errors.append(
                f"malformed citation {raw!r}: expected '<chunk_id>::<verbatim quote>'"
            )
            continue
        chunk_id, quote = parsed
        chunk = by_id.get(chunk_id)
        if chunk is None:
            errors.append(
                f"citation names chunk_id {chunk_id!r} which is not in the retrieved set"
            )
            continue
        if _normalize_ws(quote) not in _normalize_ws(chunk.text):
            errors.append(
                f"citation quote for {chunk_id!r} is not a verbatim substring of that chunk"
            )
            continue
        citations.append(
            Citation(
                doc_id=chunk.doc_id,
                heading=chunk.heading,
                chunk_id=chunk.chunk_id,
                quote=quote,
                score=chunk.score,
            )
        )

    sources = [c.text for c in retrieved] + [
        json.dumps(r, default=str) for r in (tool_results or [])
    ]
    allowed = _numeral_variants(
        set().union(*(_numerals(s) for s in sources)) if sources else set()
    )
    for numeral in sorted(_numerals(draft.answer_markdown)):
        if numeral not in allowed and numeral.replace(",", "") not in allowed:
            errors.append(
                f"answer contains numeral {numeral!r} that appears in neither a "
                "retrieved chunk nor a tool result"
            )

    return GroundingResult(ok=not errors, errors=errors, citations=citations)
