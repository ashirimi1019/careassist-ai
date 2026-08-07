"""The ordered steps — the ONLY orchestrator.

M4 spine: ingress → retrieve → refusal floor → content guard → draft (cheap
model, structured output) → validate → read tools → ground → propose? →
respond. The repair ladder stays hard-capped at one draft plus one repair.
The escalation router (M5) and the input injection scan (M6) land later.

Determinism contract:
- Tool arguments come from deterministic Python extraction (device IDs match
  a fixed registry pattern), never from model output. The LLM's `intent` is
  advisory and gates nothing.
- Warranty eligibility comes exclusively from tools/warranty.py through the
  typed registry; the numeric warranty sentence is TEMPLATED from
  WarrantyResult, not freely written by the model.
- The model can propose a ticket (needs_ticket + ticket_draft) but the
  proposal only mints a server-signed token; nothing is written until
  POST /approve, a separate request with zero model calls.
"""

import json
import re
import time
import uuid
from datetime import date
from typing import Any, Protocol

from pydantic import ValidationError

from app import grounding, llm
from app.config import PRICES_USD_PER_MTOK, settings
from app.guards import neutralize_chunk
from app.retrieval import ScoredChunk
from app.schemas import (
    AssistantDraft,
    ChatRequest,
    ChatResponse,
    Citation,
    Metering,
    TicketProposal,
    ToolCall,
    WarrantyResult,
)
from app.tools import execute_read_tool
from app.tools import tickets

# One draft + at most one repair. The third call (escalation) arrives with the
# router in M5; settings.max_model_calls_per_request stays the outer bound.
M3_MAX_MODEL_CALLS = 2

# Device IDs follow the registry's fixed format; extraction is a pure
# function of the user message, so the tool path never depends on the model.
_DEVICE_ID_RE = re.compile(r"\bDEV-\d+\b", re.IGNORECASE)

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


def extract_device_ids(message: str) -> list[str]:
    """Ordered, de-duplicated device IDs mentioned in the message."""
    seen: list[str] = []
    for match in _DEVICE_ID_RE.findall(message):
        canonical = match.upper()
        if canonical not in seen:
            seen.append(canonical)
    return seen


def warranty_sentence(w: WarrantyResult) -> str:
    """The numeric warranty sentence — templated, never model-written."""
    tail = f"[reason={w.reason_code}, rules={w.rule_version}]"
    if w.covered:
        return (
            f"**Warranty status for {w.device_id}** (plan: {w.plan}): covered "
            f"through {w.coverage_end} — {w.days_remaining} days remaining. {tail}"
        )
    if w.reason_code == "UNKNOWN_DEVICE":
        return (
            f"**Warranty status for {w.device_id}**: this device is not in the "
            f"registry, so no coverage applies. {tail}"
        )
    if w.coverage_end is not None:
        return (
            f"**Warranty status for {w.device_id}** (plan: {w.plan}): not "
            f"covered — coverage ended {w.coverage_end}. {tail}"
        )
    return (
        f"**Warranty status for {w.device_id}** (plan: {w.plan}): not covered. {tail}"
    )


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
                trace_id, "refused", REFUSAL_TEXT, [], [], None, meter, started, top_score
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
                trace_id, "refused", REFUSAL_TEXT, [], [], None, meter, started, top_score
            )

        # An empty citations list is the model's honest "not covered" signal,
        # not an error — refuse without burning the repair call.
        if not draft.citations:
            return self._respond(
                trace_id, "refused", REFUSAL_TEXT, [], [], None, meter, started, top_score
            )

        # Read tools: deterministic Python, args extracted from the message —
        # ground truth for every device/warranty number in the response.
        tool_calls, tool_results, warranty_results = self._run_read_tools(request.message)

        # Grounding hard gate, with one repair attempt if the budget allows.
        result = grounding.verify(draft, retrieved, tool_results)
        if not result.ok and budget.remaining:
            repaired, _, _ = self._draft(
                llm.build_repair_prompt(prompt, raw, result.errors), budget, meter
            )
            if repaired is not None and repaired.citations:
                draft = repaired
                result = grounding.verify(draft, retrieved, tool_results)
        if not result.ok:
            return self._respond(
                trace_id, "refused", REFUSAL_TEXT, [], tool_calls, None, meter, started, top_score
            )

        # Compose: model prose (grounded) + templated warranty sentences (Python).
        answer = draft.answer_markdown
        if warranty_results:
            answer = answer + "\n\n" + "\n\n".join(
                warranty_sentence(w) for w in warranty_results
            )

        # Propose? The model may only ask; minting writes nothing anywhere.
        proposal: TicketProposal | None = None
        status = "answered"
        if draft.needs_ticket and draft.ticket_draft is not None:
            device_ids = extract_device_ids(request.message)
            proposal = tickets.propose(
                device_id=device_ids[0] if device_ids else "UNKNOWN",
                severity=draft.ticket_draft.severity,
                title=draft.ticket_draft.title,
                body=draft.ticket_draft.body,
                citations=result.citations,
                trace_id=trace_id,
            )
            status = "awaiting_approval"

        return self._respond(
            trace_id,
            status,
            answer,
            result.citations,
            tool_calls,
            proposal,
            meter,
            started,
            top_score,
        )

    def _run_read_tools(
        self, message: str
    ) -> tuple[list[ToolCall], list[Any], list[WarrantyResult]]:
        tool_calls: list[ToolCall] = []
        tool_results: list[Any] = []
        warranty_results: list[WarrantyResult] = []
        for device_id in extract_device_ids(message):
            _, lookup_call = execute_read_tool("device_lookup", {"device_id": device_id})
            tool_calls.append(lookup_call)
            tool_results.append(lookup_call.result)
            warranty, warranty_call = execute_read_tool(
                "warranty_check",
                {"device_id": device_id, "as_of": date.today().isoformat()},
            )
            tool_calls.append(warranty_call)
            tool_results.append(warranty_call.result)
            warranty_results.append(warranty)
        return tool_calls, tool_results, warranty_results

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
        tool_calls: list[ToolCall],
        proposal: TicketProposal | None,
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
            tool_calls=tool_calls,
            proposal=proposal,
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
