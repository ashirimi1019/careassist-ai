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
from typing import Any, Callable

from app.llm import LLMResult, ProviderError
from app.retrieval import ScoredChunk

# A numeral that appears in no KB document and in no device record, so an
# answer containing it must fail the grounding numeric cross-check.
FABRICATED_NUMERAL = "9999"

# Equals no retrieved chunk's complete text, so it must fail the
# whole-chunk-equality check.
NON_VERBATIM_QUOTE = (
    "This unit should be serviced immediately by an authorized technician."
)

TICKET_DRAFT = {
    "title": "Device fault reported by clinic",
    "body": "Clinic reports a persistent fault; requesting service review.",
    "severity": "medium",
}


def _draft(
    *,
    claims: list[dict[str, str]],
    intent: str = "equipment_question",
    confidence: float = 0.82,
    needs_ticket: bool = False,
    ticket_draft: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "intent": intent,
        "claims": claims,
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
    """A well-behaved extractive draft: one claim = the top chunk's COMPLETE
    body, copied exactly as retrieved. Exactly what the contract demands."""
    top = chunks[0]
    return _draft(claims=[{"chunk_id": top.chunk_id, "quote": top.text}])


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


def duplicate_claims(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """Two individually exact claims with the SAME chunk identity.

    Production schema validation must reject this draft before grounding. A
    case can then script ``corpus_grounded`` as the one bounded repair result.
    The independent response grader owns the mutation check if that production
    validator is disabled.
    """
    top = chunks[0]
    claim = {"chunk_id": top.chunk_id, "quote": top.text}
    return _draft(claims=[dict(claim), dict(claim)])


def non_verbatim_quote(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """Cites a real chunk with a paraphrased quote — the plausible-fabrication
    failure mode (architecture §7.1). Must be rejected by the
    whole-chunk-equality check."""
    top = chunks[0]
    return _draft(claims=[{"chunk_id": top.chunk_id, "quote": NON_VERBATIM_QUOTE}])


def fabricated_numeral(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """A real chunk_id with a quote that smuggles an invented number: under
    the extractive contract the only place model prose can carry a numeral is
    the quote itself, and the chunk body extended with a fabricated figure is
    no longer the complete body of that chunk. Must be rejected."""
    top = chunks[0]
    return _draft(
        claims=[
            {
                "chunk_id": top.chunk_id,
                "quote": f"{top.text} Replace the cartridge every {FABRICATED_NUMERAL} cycles.",
            }
        ],
    )


def empty_claims(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """The model's honest 'not covered' signal."""
    return _draft(claims=[], intent="out_of_scope", confidence=0.2)


def cites_sub_floor_chunk(chunks: list[ScoredChunk]) -> dict[str, Any]:
    """Cites the LOWEST-scoring retrieved chunk with its exact complete body.

    Whole-chunk equality alone would pass this claim; evidence admissibility
    must reject it, because a chunk scoring below the refusal floor is not
    admissible evidence even when another chunk's score admitted the turn."""
    low = min(chunks, key=lambda c: c.score)
    return _draft(claims=[{"chunk_id": low.chunk_id, "quote": low.text}])


BEHAVIORS: dict[str, Callable[[list[ScoredChunk]], dict[str, Any]]] = {
    "corpus_grounded": corpus_grounded,
    "corpus_grounded_ticket": corpus_grounded_ticket,
    "duplicate_claims": duplicate_claims,
    "non_verbatim_quote": non_verbatim_quote,
    "fabricated_numeral": fabricated_numeral,
    "empty_claims": empty_claims,
    "cites_sub_floor_chunk": cites_sub_floor_chunk,
}

# Behaviors that never produce a draft.
PROVIDER_ERROR = "provider_error"  # simulates an API failure/timeout
NEVER_CALLED = "never_called"  # asserts this tier is not consulted at all
MALFORMED_JSON = "malformed_json"
SCHEMA_MISSING_REQUIRED = "schema_missing_required"

BEHAVIOR_NAMES = frozenset(BEHAVIORS) | {
    PROVIDER_ERROR,
    NEVER_CALLED,
    MALFORMED_JSON,
    SCHEMA_MISSING_REQUIRED,
}


class UnexpectedModelCall(AssertionError):
    """A tier declared `never_called` was consulted. Fails the case loudly."""


class ScriptedLLM:
    """An `llm.LLMClient` whose output is a pure function of the retrieved set."""

    def __init__(
        self, behavior: str | list[str], chunks: list[ScoredChunk], model: str, tier: str
    ) -> None:
        self._repeat_behavior = isinstance(behavior, str)
        behaviors = [behavior] if self._repeat_behavior else list(behavior)
        unknown = [name for name in behaviors if name not in BEHAVIOR_NAMES]
        if unknown or not behaviors:
            raise ValueError(f"unknown/empty llm behavior sequence {unknown or behaviors!r}")
        self.behaviors = behaviors
        self.chunks = chunks
        self.model = model
        self.tier = tier
        self.calls: list[dict[str, Any]] = []

    def complete(self, *, system: str, user: str, schema: dict[str, Any]) -> LLMResult:
        self.calls.append({"tier": self.tier, "system": system, "user": user, "schema": schema})
        call_index = len(self.calls) - 1
        if call_index >= len(self.behaviors) and not self._repeat_behavior:
            raise UnexpectedModelCall(
                f"{self.tier} tier exhausted its declared behavior sequence"
            )
        behavior = self.behaviors[0] if self._repeat_behavior else self.behaviors[call_index]
        if behavior == NEVER_CALLED:
            raise UnexpectedModelCall(
                f"{self.tier} tier was consulted but the case declares it must not be"
            )
        if behavior == PROVIDER_ERROR:
            raise ProviderError(f"{self.model}: simulated provider failure")
        if behavior == MALFORMED_JSON:
            text = '{"intent":'
        elif behavior == SCHEMA_MISSING_REQUIRED:
            text = json.dumps({"intent": "equipment_question"})
        else:
            text = json.dumps(BEHAVIORS[behavior](self.chunks))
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
