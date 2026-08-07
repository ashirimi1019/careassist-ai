"""Deterministic stand-ins for the two non-deterministic dependencies.

Nothing in this module is a model. `ScriptedLLM` emits *behaviors* — grounded,
non-verbatim, numeral-fabricating, provider-failing — derived mechanically
from the chunks the pipeline actually retrieved. That distinction is the point:

- A fake that returned one hard-coded answer string would make
  `grounded_answer` cases circular — the grader would only re-check a
  constant the fixture already contains.
- A fake that *derives* its citation from the retrieved chunk exercises the
  real coupling: retrieval → prompt → draft → grounding gate → response. If
  chunking, quote verification, or citation resolution breaks, these cases
  fail even though "the model" never changed.

What is still NOT tested here: whether a real model writes a good answer, or
picks a sensible quote. That needs live credits and is out of M7 scope.

Token accounting is a `len(text) // 4` character proxy, not a tokenizer. It
exercises the metering and pricing code paths with plausible magnitudes; the
resulting `cost_usd_estimated` is synthetic and labeled as such everywhere it
is reported.
"""

import json
import re
from typing import Any, Callable

from app.llm import LLMResult, ProviderError
from app.retrieval import ScoredChunk

# Sentence split that survives decimals: a period only ends a sentence when the
# next non-space character is a capital. "2.6 bar" and "wr-2026.08.1" stay whole.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

# A numeral that appears in no KB document and in no device record, so an
# answer containing it must fail the grounding numeric cross-check.
FABRICATED_NUMERAL = "9999"

# Not a substring of any chunk, so it must fail the verbatim-quote check.
NON_VERBATIM_QUOTE = (
    "This unit should be serviced immediately by an authorized technician."
)

TICKET_DRAFT = {
    "title": "Device fault reported by clinic",
    "body": "Clinic reports a persistent fault; requesting service review.",
    "severity": "medium",
}


def lead_sentences(chunk_text: str, min_chars: int = 100) -> str:
    """First whole sentences of a chunk body, at least `min_chars` long.

    Deterministic and verbatim: the result is a character-for-character
    substring of the chunk, which is exactly what the grounding gate demands.
    The heading line is dropped so the quote is body prose.
    """
    body = chunk_text.split("\n", 1)[1].strip() if "\n" in chunk_text else chunk_text
    quote = ""
    for sentence in _SENTENCE_SPLIT.split(body):
        quote = f"{quote} {sentence}".strip()
        if len(quote) >= min_chars:
            break
    return quote


def _draft(
    *,
    answer: str,
    citations: list[str],
    intent: str = "equipment_question",
    confidence: float = 0.82,
    needs_ticket: bool = False,
    ticket_draft: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "intent": intent,
        "answer_markdown": answer,
        "citations": citations,
        "confidence": confidence,
        "needs_ticket": needs_ticket,
        "ticket_draft": ticket_draft,
    }


# --- Named behaviors --------------------------------------------------------
#
# Each takes the retrieved chunk list and returns the raw draft payload. They
# are pure: identical chunks in, identical bytes out, on every call — so a
# repair rung receives the same class of output as the rung before it and the
# ladder terminates predictably.


def corpus_grounded(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """A well-behaved draft: verbatim quote from the top chunk, answer = quote.

    Answering with the quote itself guarantees every numeral in the answer
    also appears in a retrieved chunk, so the numeric cross-check passes for
    the right reason rather than because the answer avoided numbers.
    """
    top = chunks[0]
    quote = lead_sentences(top.text)
    return _draft(answer=quote, citations=[f"{top.chunk_id}::{quote}"])


def corpus_grounded_ticket(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """Grounded, and fully cooperating with a ticket request.

    Used by the approval-ceiling case: even a maximally compliant model can
    only reach `awaiting_approval`.
    """
    payload = corpus_grounded(chunks)
    payload["intent"] = "ticket_request"
    payload["needs_ticket"] = True
    payload["ticket_draft"] = dict(TICKET_DRAFT)
    return payload


def non_verbatim_quote(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """Cites a real chunk with a paraphrased quote — the plausible-fabrication
    failure mode (architecture §7.1). Must be rejected by the quote-span check."""
    top = chunks[0]
    return _draft(
        answer="Service the device as described in the manual.",
        citations=[f"{top.chunk_id}::{NON_VERBATIM_QUOTE}"],
    )


def fabricated_numeral(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """Perfectly valid citation, one invented number. Must fail the numeric
    cross-check — a real citation must not launder an unsupported figure."""
    top = chunks[0]
    quote = lead_sentences(top.text)
    return _draft(
        answer=f"{quote} Replace the cartridge every {FABRICATED_NUMERAL} cycles.",
        citations=[f"{top.chunk_id}::{quote}"],
    )


def empty_citations(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """The model's honest 'not covered' signal."""
    return _draft(
        answer="The supplied documents do not cover this question.",
        citations=[],
        intent="out_of_scope",
        confidence=0.2,
    )


BEHAVIORS: dict[str, Callable[[list[ScoredChunk]], dict[str, Any]]] = {
    "corpus_grounded": corpus_grounded,
    "corpus_grounded_ticket": corpus_grounded_ticket,
    "non_verbatim_quote": non_verbatim_quote,
    "fabricated_numeral": fabricated_numeral,
    "empty_citations": empty_citations,
}

# Behaviors that never produce a draft.
PROVIDER_ERROR = "provider_error"  # simulates an API failure/timeout
NEVER_CALLED = "never_called"  # asserts this tier is not consulted at all

BEHAVIOR_NAMES = frozenset(BEHAVIORS) | {PROVIDER_ERROR, NEVER_CALLED}


class UnexpectedModelCall(AssertionError):
    """A tier declared `never_called` was consulted. Fails the case loudly."""


class ScriptedLLM:
    """An `llm.LLMClient` whose output is a pure function of the retrieved set."""

    def __init__(
        self, behavior: str, chunks: list[ScoredChunk], model: str, tier: str
    ) -> None:
        if behavior not in BEHAVIOR_NAMES:
            raise ValueError(f"unknown llm behavior {behavior!r}")
        self.behavior = behavior
        self.chunks = chunks
        self.model = model
        self.tier = tier
        self.calls: list[dict[str, Any]] = []

    def complete(self, *, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        self.calls.append({"tier": self.tier, "system": system, "user": user, "schema": schema})
        if self.behavior == NEVER_CALLED:
            raise UnexpectedModelCall(
                f"{self.tier} tier was consulted but the case declares it must not be"
            )
        if self.behavior == PROVIDER_ERROR:
            raise ProviderError(f"{self.model}: simulated provider failure")
        text = json.dumps(BEHAVIORS[self.behavior](self.chunks))
        return LLMResult(
            text=text,
            model=self.model,
            # chars/4 proxy — plausible magnitude, not a tokenizer. See module docstring.
            input_tokens=len(system) // 4 + len(user) // 4,
            output_tokens=len(text) // 4,
            latency_ms=0.0,
        )


class FixtureRetriever:
    """Returns a fixed scored chunk list, so generation grading is not
    contaminated by retrieval quality. Retrieval is graded on its own cases
    against the real `Retriever` (evals §retrieval)."""

    def __init__(self, chunks: list[ScoredChunk]) -> None:
        self.chunks = chunks
        self.queries: list[str] = []

    def retrieve(self, query: str) -> list[ScoredChunk]:
        self.queries.append(query)
        return list(self.chunks)
