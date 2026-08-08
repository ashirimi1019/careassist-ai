"""The ordered steps — the ONLY orchestrator.

Spine: ingress → input guard → retrieve → refusal floor → content guard →
draft (cheap model, structured output) → validate → route → read tools →
ground → propose? → respond.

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

Routing contract (M5):
- Escalation to the strong tier happens only through router.decide(), a pure
  function over application-measured signals. The model cannot request it.
- The ladder is hard-capped: one draft, at most one repair, at most one
  escalation — never more than settings.max_model_calls_per_request calls,
  enforced by _Budget. There is no loop: after any escalation the router is
  consulted with already_escalated=True and always ships.
- A strong-tier failure terminates the request with a structured refusal.

Abuse contract (M6):
- Guardrail scanning is telemetry, not authorization. A flagged turn runs the
  ordinary path; the codes land in ChatResponse.guardrails and change no
  branch below. What actually stops an attack is structural: tool arguments
  come from `extract_device_ids(request.message)` — never from a chunk, never
  from model output — so no document can steer a tool call; and no branch here
  can write anything, because the write path is a separate request.
- Every bound is enforced before spend: the length limit and the hard-block
  class raise at ingress, chunk bodies are clamped, and _Budget caps calls.
  run() contains no loop STATEMENT — every ladder rung is written out, so the
  call count is a property of the source, not only of the counter. Its only
  iteration is comprehensions over the already-bounded retrieved set.
- Scanning bounds attacker-supplied prompt content, not total prompt size:
  the system prompt, envelope markup, and repair-call context are fixed
  overhead on top. See config.py for the exact statement.
"""

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

from pydantic import ValidationError

from app import grounding, guards, llm, router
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

# One draft + one repair: the whole ladder when no strong tier is wired, and
# the number of cheap-tier calls before the single escalation call otherwise.
MAX_CALLS_BEFORE_ESCALATION = 2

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
    """Counts ATTEMPTED calls — a provider failure still consumed an attempt."""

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
    """Per-call usage record; cost is priced per call at that call's model."""

    def __init__(self) -> None:
        self.calls: list[llm.LLMResult] = []

    def add(self, result: llm.LLMResult) -> None:
        self.calls.append(result)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    def cost_usd_estimated(self) -> float:
        total = 0.0
        for c in self.calls:
            price = PRICES_USD_PER_MTOK[c.model]
            total += (
                c.input_tokens * price.input_usd_per_mtok
                + c.output_tokens * price.output_usd_per_mtok
            )
        return total / 1_000_000


@dataclass
class _Turn:
    """Mutable per-request state threaded through the pipeline steps."""

    trace_id: str
    started: float
    meter: _Meter = field(default_factory=_Meter)
    budget: _Budget = field(
        default_factory=lambda: _Budget(settings.max_model_calls_per_request)
    )
    top_score: float = 0.0
    escalated: bool = False
    escalation_reason: str | None = None
    guardrails: list[str] = field(default_factory=list)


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


def _ordered_unique(items: list[str]) -> list[str]:
    seen: list[str] = []
    for item in items:
        if item not in seen:
            seen.append(item)
    return seen


class Pipeline:
    def __init__(
        self,
        retriever: Retrieverish,
        llm_client: llm.LLMClient,
        strong_llm_client: llm.LLMClient | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm_client
        # Escalation target. When absent (some tests), the router's escalate
        # decisions degrade to ship/refuse — never an error, never a loop.
        self.strong_llm = strong_llm_client

    def run(self, request: ChatRequest) -> ChatResponse:
        turn = _Turn(trace_id=uuid.uuid4().hex, started=time.perf_counter())

        # Input guard FIRST (architecture §2 step 2): the length bound and the
        # hard-block class both raise here, before retrieval and before any
        # model call, so abusive input costs one regex pass and nothing else.
        turn.guardrails += guards.scan_user_input(request.message)

        retrieved = self.retriever.retrieve(request.message)
        turn.top_score = retrieved[0].score if retrieved else 0.0

        # Refusal floor: nothing relevant enough → refuse without a model call.
        if turn.top_score < settings.refuse_floor:
            return self._respond(turn, "refused", REFUSAL_TEXT, [], [], None)

        # Content guard: flag poisoned chunks for telemetry, then send them
        # anyway — as delimited data. Flagging changes no control flow below.
        turn.guardrails += guards.scan_chunk_text(retrieved)
        if any(len(c.text) > settings.max_chunk_chars for c in retrieved):
            turn.guardrails.append(
                guards.record_event("retrieval_truncated", limit=settings.max_chunk_chars)
            )

        prompt = llm.build_user_prompt(
            request.message, [neutralize_chunk(c) for c in retrieved]
        )

        # --- Draft on the cheap tier, with a single bounded provider fallback.
        client = self.llm
        try:
            draft, raw, errors = self._draft(client, prompt, turn)
        except llm.ProviderError:
            if not self._escalate(turn, provider_failed=True):
                return self._respond(turn, "refused", REFUSAL_TEXT, [], [], None)
            client = self.strong_llm
            try:
                draft, raw, errors = self._draft(client, prompt, turn)
            except llm.ProviderError:
                # Strong tier failed too: terminate safely, no retry loop.
                return self._respond(turn, "refused", REFUSAL_TEXT, [], [], None)

        # --- Validation repair ladder: one repair carrying the exact errors.
        if draft is None and turn.budget.remaining:
            try:
                draft, raw, errors = self._draft(
                    client, llm.build_repair_prompt(prompt, raw, errors), turn
                )
            except llm.ProviderError:
                draft = None
        if draft is None:
            # Still invalid after repair → at most one schema_violation escalation.
            if self._escalate(turn, validation_failed=True):
                client = self.strong_llm
                try:
                    draft, raw, errors = self._draft(
                        client, llm.build_repair_prompt(prompt, raw, errors), turn
                    )
                except llm.ProviderError:
                    draft = None
            if draft is None:
                # Structured failure — never a fabricated answer.
                return self._respond(turn, "refused", REFUSAL_TEXT, [], [], None)

        # --- Route (architecture §4): deterministic check on application-
        # observable signals — retrieval band, missing citations. The draft's
        # self-reported confidence is deliberately NOT passed: it is telemetry,
        # never a routing input.
        if not turn.escalated and self._escalate(
            turn,
            missing_required_info=not draft.citations,
        ):
            client = self.strong_llm
            try:
                redraft, re_raw, _ = self._draft(client, prompt, turn)
            except llm.ProviderError:
                redraft = None
            if redraft is not None:
                draft, raw = redraft, re_raw
            # An unusable strong redraft keeps the validated cheap draft:
            # escalation is metered, degradation stays graceful.

        # An empty citations list is the model's honest "not covered" signal —
        # after routing has had its one chance, refuse rather than invent.
        if not draft.citations:
            return self._respond(turn, "refused", REFUSAL_TEXT, [], [], None)

        # Read tools: deterministic Python, args extracted from the message —
        # ground truth for every device/warranty number in the response.
        tool_calls, tool_results, warranty_results = self._run_read_tools(request.message)

        # --- Grounding hard gate: one repair, then one escalation, then failure.
        result = grounding.verify(draft, retrieved, tool_results)
        if not result.ok and turn.budget.remaining:
            try:
                repaired, re_raw, _ = self._draft(
                    client, llm.build_repair_prompt(prompt, raw, result.errors), turn
                )
            except llm.ProviderError:
                repaired = None
            if repaired is not None and repaired.citations:
                draft, raw = repaired, re_raw
                result = grounding.verify(draft, retrieved, tool_results)
        if not result.ok and self._escalate(turn, grounding_failed=True):
            client = self.strong_llm
            try:
                redraft, _, _ = self._draft(
                    client, llm.build_repair_prompt(prompt, raw, result.errors), turn
                )
            except llm.ProviderError:
                redraft = None
            if redraft is not None and redraft.citations:
                draft = redraft
                result = grounding.verify(draft, retrieved, tool_results)
        if not result.ok:
            return self._respond(turn, "refused", REFUSAL_TEXT, [], tool_calls, None)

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
                trace_id=turn.trace_id,
            )
            status = "awaiting_approval"

        return self._respond(turn, status, answer, result.citations, tool_calls, proposal)

    def _escalate(self, turn: _Turn, **signals: Any) -> bool:
        """Consult the pure router; commit the escalation if it fires.

        Returns True only when the router said escalate AND a strong client
        exists AND the budget has room. `already_escalated` makes a second
        escalation structurally impossible.
        """
        decision = router.decide(
            retrieval_top_score=turn.top_score,
            already_escalated=turn.escalated,
            **signals,
        )
        if decision.action != "escalate":
            return False
        if self.strong_llm is None or not turn.budget.remaining:
            return False
        turn.escalated = True
        turn.escalation_reason = decision.reason
        return True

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
        self, client: llm.LLMClient, prompt: str, turn: _Turn
    ) -> tuple[AssistantDraft | None, str, list[str]]:
        """One model call → (validated draft | None, raw text, errors).

        Spends the budget BEFORE the call so failed provider attempts still
        count; records usage only for calls that returned.
        """
        turn.budget.spend()
        result = client.complete(
            system=llm.SYSTEM_PROMPT, user=prompt, schema=llm.ASSISTANT_DRAFT_SCHEMA
        )
        turn.meter.add(result)
        try:
            draft = AssistantDraft.model_validate(json.loads(result.text))
        except (json.JSONDecodeError, ValidationError) as exc:
            return None, result.text, [f"draft failed schema validation: {exc}"]
        return draft, result.text, []

    def _respond(
        self,
        turn: _Turn,
        status: str,
        answer_markdown: str,
        citations: list[Citation],
        tool_calls: list[ToolCall],
        proposal: TicketProposal | None,
    ) -> ChatResponse:
        initial_model = getattr(self.llm, "model", settings.cheap_model)
        # Final model = the model of the last call made this request (routing
        # and spend view), or the initial tier when no call was made.
        final_model = turn.meter.calls[-1].model if turn.meter.calls else initial_model
        return ChatResponse(
            trace_id=turn.trace_id,
            status=status,  # type: ignore[arg-type]  # Literal narrowed by callers
            answer_markdown=answer_markdown,
            citations=citations,
            tool_calls=tool_calls,
            proposal=proposal,
            metering=Metering(
                model=final_model,
                initial_model=initial_model,
                escalated=turn.escalated,
                escalation_reason=turn.escalation_reason,
                model_calls=turn.budget.used,
                input_tokens=turn.meter.input_tokens,
                output_tokens=turn.meter.output_tokens,
                cost_usd_estimated=turn.meter.cost_usd_estimated(),
                latency_ms=(time.perf_counter() - turn.started) * 1000.0,
                retrieval_top_score=turn.top_score,
                tools_used=_ordered_unique([c.name for c in tool_calls]),
                source_ids=_ordered_unique([c.chunk_id for c in citations]),
            ),
            guardrails=_ordered_unique(turn.guardrails),
        )
