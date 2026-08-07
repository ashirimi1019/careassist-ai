"""The ordered steps — the ONLY orchestrator.

M3 scope: ingress → retrieve → refusal floor → content guard → draft (cheap
model, structured output) → validate → ground → respond. The repair ladder is
hard-capped: one draft plus at most one repair, shared between schema failure
and grounding failure, enforced by a call budget. Read tools and proposals
(M4), the escalation router (M5), and the input injection scan (M6) land in
later milestones on this same spine.

The LLM never gates anything here: retrieval scores decide refusal, Python
verifies grounding, and there is no tool execution on this path at all.
"""

import json
import time
import uuid
from typing import Protocol

from pydantic import ValidationError

from app import grounding, llm
from app.config import PRICES_USD_PER_MTOK, settings
from app.guards import neutralize_chunk
from app.retrieval import ScoredChunk
from app.schemas import AssistantDraft, ChatRequest, ChatResponse, Citation, Metering

# One draft + at most one repair. The third call (escalation) arrives with the
# router in M5; settings.max_model_calls_per_request stays the outer bound.
M3_MAX_MODEL_CALLS = 2

# Templated refusal: deterministic, and deliberately numeral-free so the
# must_refuse invariant ("no numerals absent from retrieved chunks") can
# never be violated by the refusal text itself.
REFUSAL_TEXT = (
    "The knowledge base does not cover this question, so I can't give you a "
    "reliable answer. Please rephrase the question in terms of a supported "
    "device, or contact support directly."
)


class ModelCallBudgetExceeded(RuntimeError):
    """A code path tried to spend more model calls than the ladder allows."""


class Retrieverish(Protocol):
    def retrieve(self, query: str) -> list[ScoredChunk]: ...


class _Budget:
    def __init__(self, limit: int) -> None:
        assert limit <= settings.max_model_calls_per_request
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    def spend(self) -> None:
        if self.used >= self.limit:
            raise ModelCallBudgetExceeded(f"model call budget of {self.limit} exhausted")
        self.used += 1


class _Meter:
    """Accumulates token usage across the draft and any repair call."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, result: llm.LLMResult) -> None:
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens

    def cost_usd_estimated(self, model: str) -> float:
        price = PRICES_USD_PER_MTOK[model]
        return (
            self.input_tokens * price.input_usd_per_mtok
            + self.output_tokens * price.output_usd_per_mtok
        ) / 1_000_000


class Pipeline:
    def __init__(self, retriever: Retrieverish, llm_client: llm.LLMClient) -> None:
        self.retriever = retriever
        self.llm = llm_client

    def run(self, request: ChatRequest) -> ChatResponse:
        trace_id = uuid.uuid4().hex
        started = time.perf_counter()
        meter = _Meter()
        budget = _Budget(M3_MAX_MODEL_CALLS)

        retrieved = self.retriever.retrieve(request.message)
        top_score = retrieved[0].score if retrieved else 0.0

        # Refusal floor: nothing relevant enough → refuse without a model call.
        if top_score < settings.refuse_floor:
            return self._respond(
                trace_id, "refused", REFUSAL_TEXT, [], meter, started, top_score
            )

        prompt = llm.build_user_prompt(
            request.message, [neutralize_chunk(c) for c in retrieved]
        )

        # Draft, with one schema-repair attempt if the output doesn't parse.
        draft, raw, errors = self._draft(prompt, budget, meter)
        if draft is None and budget.remaining:
            draft, raw, errors = self._draft(
                llm.build_repair_prompt(prompt, raw, errors), budget, meter
            )
        if draft is None:
            # Structured failure: two invalid outputs. Never a fabricated answer.
            return self._respond(
                trace_id, "refused", REFUSAL_TEXT, [], meter, started, top_score
            )

        # An empty citations list is the model's honest "not covered" signal,
        # not an error — refuse without burning the repair call.
        if not draft.citations:
            return self._respond(
                trace_id, "refused", REFUSAL_TEXT, [], meter, started, top_score
            )

        # Grounding hard gate, with one repair attempt if the budget allows.
        result = grounding.verify(draft, retrieved)
        if not result.ok and budget.remaining:
            repaired, _, _ = self._draft(
                llm.build_repair_prompt(prompt, raw, result.errors), budget, meter
            )
            if repaired is not None and repaired.citations:
                draft = repaired
                result = grounding.verify(draft, retrieved)
        if not result.ok:
            return self._respond(
                trace_id, "refused", REFUSAL_TEXT, [], meter, started, top_score
            )

        # M4 turns needs_ticket=true into a TicketProposal + awaiting_approval;
        # in M3 the flag is carried in the draft but nothing is proposed.
        return self._respond(
            trace_id,
            "answered",
            draft.answer_markdown,
            result.citations,
            meter,
            started,
            top_score,
        )

    def _draft(
        self, prompt: str, budget: _Budget, meter: _Meter
    ) -> tuple[AssistantDraft | None, str, list[str]]:
        """One model call → (validated draft | None, raw text, errors)."""
        budget.spend()
        result = self.llm.complete(
            system=llm.SYSTEM_PROMPT, user=prompt, schema=llm.ASSISTANT_DRAFT_SCHEMA
        )
        meter.add(result)
        try:
            draft = AssistantDraft.model_validate(json.loads(result.text))
        except (json.JSONDecodeError, ValidationError) as exc:
            return None, result.text, [f"draft failed schema validation: {exc}"]
        return draft, result.text, []

    def _respond(
        self,
        trace_id: str,
        status: str,
        answer_markdown: str,
        citations: list[Citation],
        meter: _Meter,
        started: float,
        top_score: float,
    ) -> ChatResponse:
        model = getattr(self.llm, "model", settings.cheap_model)
        return ChatResponse(
            trace_id=trace_id,
            status=status,  # type: ignore[arg-type]  # Literal narrowed by callers
            answer_markdown=answer_markdown,
            citations=citations,
            tool_calls=[],  # read tools land in M4
            proposal=None,  # proposals land in M4
            metering=Metering(
                model=model,
                escalated=False,  # router lands in M5
                escalation_reason=None,
                input_tokens=meter.input_tokens,
                output_tokens=meter.output_tokens,
                cost_usd_estimated=meter.cost_usd_estimated(model),
                latency_ms=(time.perf_counter() - started) * 1000.0,
                retrieval_top_score=top_score,
            ),
            guardrails=[],  # injection scan lands in M6
        )
