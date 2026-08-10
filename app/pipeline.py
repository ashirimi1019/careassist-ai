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
  escalation — never more than ABSOLUTE_MAX_MODEL_CALLS (3) attempted calls.
  The configurable per-request budget may not exceed that constant (validated
  at boot) and _Budget re-enforces the bound with an explicit exception.
  There is no loop: after any escalation the router is consulted with
  already_escalated=True and always ships. If policy REQUIRES an escalation
  the remaining budget cannot fund, the turn terminates with
  PolicyPathUnavailable (503) instead of shipping the provisional result.
- Failure semantics are typed: exhausting every reachable tier before a
  draft exists, or a provider failure interrupting the corrective ladder
  without a later successful model result, raises
  llm.ModelProviderUnavailable (HTTP 503 — infrastructure). HTTP 200
  status=refused is reserved for a completed evidence decision: below-floor
  retrieval, an honest empty-claims result, or a full bounded ladder whose
  returned outputs never verify.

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

from app import grounding, guards, llm, router
from app.config import (
    ABSOLUTE_MAX_MODEL_CALLS,
    DRAFT_RAW_RESPONSE_MAX_BYTES,
    PRICES_USD_PER_MTOK,
    settings,
)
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

# Templated clarification when a ticket was requested without exactly one
# device ID (finding 5): the write target is authoritative state, and neither
# the model nor message position may choose it. Deterministic and — like the
# refusal text — deliberately numeral-free.
TICKET_TARGET_CLARIFICATION = (
    "No ticket was prepared: a support ticket must name exactly one device. "
    "Please repeat the ticket request with the single device ID (format "
    '"DEV-" followed by digits) the ticket is for.'
)


class ModelCallBudgetExceeded(RuntimeError):
    """A code path tried to spend more model calls than the ladder allows."""


class PolicyPathUnavailable(RuntimeError):
    """A policy-REQUIRED model step could not produce a validated result.

    Two ways to get here, one meaning: the required check never yielded an
    answer, so the provisional cheap draft may not ship. /chat maps this to a
    structured 503 (component=model_policy).

    1. The remaining call budget cannot fund the required step. Unreachable at
       the default budget of ABSOLUTE_MAX_MODEL_CALLS, where the full ladder
       always fits; it exists so a constrained budget fails closed.
    2. The required strong step ran, and so did its one bounded strong-tier
       repair, but both returned unusable output (malformed JSON, schema
       violation). See _commit_required_escalation.

    Neither is an evidence refusal. status=refused means the system reasoned to
    a completed decision and the knowledge base was inadequate; this means
    required generation could not produce an acceptable result at all."""


class Retrieverish(Protocol):
    def retrieve(self, query: str) -> list[ScoredChunk]: ...


class _Budget:
    """Counts ATTEMPTED calls — a provider failure still consumed an attempt."""

    def __init__(self, limit: int) -> None:
        # Explicit exception, never an assert: `python -O` must not be able
        # to remove the cost/abuse bound.
        if not 1 <= limit <= ABSOLUTE_MAX_MODEL_CALLS:
            raise ValueError(
                f"model-call budget {limit} is outside [1, "
                f"{ABSOLUTE_MAX_MODEL_CALLS}]; the absolute maximum is a hard "
                "architectural invariant"
            )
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
    """Per-call usage record; cost is priced per call at that call's model.

    Holds usage for BILLED attempts, successful or not: a rejected response
    (raw-byte overflow, max_tokens, refusal) still cost tokens, so it still
    contributes to input_tokens/output_tokens/cost. ProviderUsage and
    LLMResult share the fields this class reads, so both price identically.
    """

    def __init__(self) -> None:
        self.calls: list[llm.LLMResult | llm.ProviderUsage] = []

    def add(self, result: llm.LLMResult | llm.ProviderUsage) -> None:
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
    # Provider-failure state machine: a terminal outcome is only honest if
    # the bounded corrective ladder completed without an unresolved
    # infrastructure failure. Set when a ladder rung dies with a
    # ProviderError; cleared the moment any later model call returns
    # successfully (that call completes the corrective path, whatever its
    # content). Checked once, in _respond — the centralized terminal
    # finalizer — so no answered/refused/awaiting_approval response can ship
    # past a required-but-failed provider attempt → 503 instead.
    provider_failure_pending: bool = False
    last_provider_error: str | None = None

    def note_provider_failure(self, exc: Exception) -> None:
        self.provider_failure_pending = True
        self.last_provider_error = str(exc)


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


def admissible_evidence(retrieved: list[ScoredChunk]) -> list[ScoredChunk]:
    """The citable subset of a retrieved set: chunks at or above refuse_floor.

    The refusal floor is an ADMISSIBILITY bar, not just a turn gate. A chunk
    scoring below it is not evidence — it must not be scanned as evidence,
    shown to the model, verified against, or cited, even when a different
    chunk's high score admits the turn. Routing still keys on the raw top
    retrieval score."""
    return [c for c in retrieved if c.score >= settings.refuse_floor]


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
        # Routing still keys on the raw top retrieval score.
        turn.top_score = retrieved[0].score if retrieved else 0.0

        # Only the admissible set is scanned, shown to the model, verified
        # against, or citable — a sub-floor chunk riding along in top-k can
        # never become a Citation (see admissible_evidence).
        citable = admissible_evidence(retrieved)

        # No admissible evidence → refuse without a model call.
        if not citable:
            return self._respond(turn, "refused", REFUSAL_TEXT, [], [], None)

        # Content guard: flag poisoned chunks for telemetry, then send them
        # anyway — as delimited data. Flagging changes no control flow below.
        turn.guardrails += guards.scan_chunk_text(citable)
        if any(len(c.text) > settings.max_chunk_chars for c in citable):
            turn.guardrails.append(
                guards.record_event("retrieval_truncated", limit=settings.max_chunk_chars)
            )

        prompt = llm.build_user_prompt(
            request.message, [neutralize_chunk(c) for c in citable]
        )

        # --- Draft on the cheap tier, with a single bounded provider fallback.
        # Exhausting the fallback here is INFRASTRUCTURE failure, not a
        # content refusal: no draft ever existed, so the typed 503 error is
        # the honest outcome. status=refused stays reserved for evidence and
        # grounding refusals.
        client = self.llm
        try:
            draft, raw, errors = self._draft(client, prompt, turn)
        except llm.ProviderError as cheap_exc:
            if not self._escalate(turn, provider_failed=True):
                raise llm.ModelProviderUnavailable(
                    f"cheap tier failed and no strong-tier fallback is available: {cheap_exc}"
                ) from cheap_exc
            client = self.strong_llm
            try:
                draft, raw, errors = self._draft(client, prompt, turn)
            except llm.ProviderError as strong_exc:
                # Strong tier failed too: bounded fallback exhausted, no retry loop.
                raise llm.ModelProviderUnavailable(
                    f"both model tiers failed: cheap ({cheap_exc}); strong ({strong_exc})"
                ) from strong_exc

        # --- Validation repair ladder: one repair carrying the exact errors.
        if draft is None and turn.budget.remaining:
            try:
                draft, raw, errors = self._draft(
                    client, llm.build_repair_prompt(prompt, raw, errors), turn
                )
            except llm.ProviderError as exc:
                turn.note_provider_failure(exc)
                draft = None
        if draft is None:
            # Still invalid after repair → at most one schema_violation escalation.
            if self._escalate(turn, validation_failed=True):
                client = self.strong_llm
                try:
                    draft, raw, errors = self._draft(
                        client, llm.build_repair_prompt(prompt, raw, errors), turn
                    )
                except llm.ProviderError as exc:
                    turn.note_provider_failure(exc)
                    draft = None
            if draft is None:
                # Structured failure — never a fabricated answer. 503 instead
                # if infrastructure, not model output, is what stopped us.
                return self._refuse_after_model(turn, [])

        # --- Route (architecture §4): deterministic check on application-
        # observable signals — retrieval band, missing claims. The draft's
        # self-reported confidence is deliberately NOT passed: it is telemetry,
        # never a routing input.
        if not turn.escalated and self._escalate(
            turn,
            missing_required_info=not draft.claims,
        ):
            client = self.strong_llm
            redraft, re_raw, re_errors = None, raw, []
            try:
                redraft, re_raw, re_errors = self._draft(client, prompt, turn)
            except llm.ProviderError as exc:
                turn.note_provider_failure(exc)
            # The required strong step returned unusable OUTPUT (malformed JSON,
            # schema violation) rather than failing provider-side: spend the one
            # remaining slot on a repair AT THE STRONG TIER. A provider outage is
            # deliberately excluded — that is infrastructure, and _respond's
            # terminal check owns it, so an outage never consumes a repair slot.
            if (
                redraft is None
                and not turn.provider_failure_pending
                and turn.budget.remaining
            ):
                try:
                    redraft, re_raw, re_errors = self._draft(
                        client, llm.build_repair_prompt(prompt, re_raw, re_errors), turn
                    )
                except llm.ProviderError as exc:
                    turn.note_provider_failure(exc)
            draft, raw = self._commit_required_escalation(
                turn, draft, raw, redraft, re_raw
            )

        # An empty claims list is the model's honest "not covered" signal —
        # after routing has had its one chance, refuse rather than invent.
        if not draft.claims:
            return self._refuse_after_model(turn, [])

        # Read tools: deterministic Python, args extracted from the message —
        # ground truth for every device/warranty number in the response.
        tool_calls, warranty_results = self._run_read_tools(request.message)

        # --- Grounding hard gate: one repair, then one escalation, then failure.
        # Each claim is verified against its OWN quote; tool results authorize
        # nothing here — their numerals ship only via the Python template below.
        result = grounding.verify(draft, citable)
        if not result.ok and turn.budget.remaining:
            try:
                repaired, re_raw, _ = self._draft(
                    client, llm.build_repair_prompt(prompt, raw, result.errors), turn
                )
            except llm.ProviderError as exc:
                turn.note_provider_failure(exc)
                repaired = None
            if repaired is not None and repaired.claims:
                draft, raw = repaired, re_raw
                result = grounding.verify(draft, citable)
        if not result.ok and self._escalate(turn, grounding_failed=True):
            client = self.strong_llm
            try:
                redraft, _, _ = self._draft(
                    client, llm.build_repair_prompt(prompt, raw, result.errors), turn
                )
            except llm.ProviderError as exc:
                turn.note_provider_failure(exc)
                redraft = None
            if redraft is not None and redraft.claims:
                draft = redraft
                result = grounding.verify(draft, citable)
        if not result.ok:
            return self._refuse_after_model(turn, tool_calls)

        # Compose: ONLY the verified complete chunk bodies (extractive — the
        # model selected them, Python verified each by exact equality with
        # the retrieved chunk's stored text, nobody paraphrased or cropped
        # them) + templated warranty sentences (Python). There is no
        # free-form model answer field, so rewritten prose has nothing to
        # ride in.
        answer = "\n\n".join(claim.quote for claim in draft.claims)
        if warranty_results:
            answer = answer + "\n\n" + "\n\n".join(
                warranty_sentence(w) for w in warranty_results
            )

        # Propose? The model may only ask; minting writes nothing anywhere.
        # A proposal binds to EXACTLY ONE device ID from the user message.
        # Zero IDs or more than one unique ID is a deterministic
        # clarification: the extractor cannot know which device the ticket
        # prose is about, and neither the model nor message position may
        # choose the authoritative write target — so no proposal is stored,
        # no token is minted, and nothing can be approved.
        # Terminal provider decision BEFORE any side-effect preparation. When a
        # policy-required escalation died provider-side, _commit_required_
        # escalation returns the provisional cheap draft and leaves the 503 to
        # _respond — correct for the response, but the proposal below would
        # already have registered process-local state holding a live approval
        # token that no client can ever see. Nothing that a required check never
        # validated may mint a proposal.
        self._assert_no_unresolved_provider_failure(turn)

        proposal: TicketProposal | None = None
        status = "answered"
        if draft.needs_ticket and draft.ticket_draft is not None:
            device_ids = extract_device_ids(request.message)
            if len(device_ids) == 1:
                proposal = tickets.propose(
                    device_id=device_ids[0],
                    severity=draft.ticket_draft.severity,
                    title=draft.ticket_draft.title,
                    body=draft.ticket_draft.body,
                    citations=result.citations,
                    trace_id=turn.trace_id,
                )
                status = "awaiting_approval"
            else:
                turn.guardrails.append(
                    guards.record_event(
                        "ticket_target_unresolved", device_id_count=len(device_ids)
                    )
                )
                answer = answer + "\n\n" + TICKET_TARGET_CLARIFICATION

        return self._respond(turn, status, answer, result.citations, tool_calls, proposal)

    def _escalate(self, turn: _Turn, **signals: Any) -> bool:
        """Consult the pure router; commit the escalation if it fires.

        Returns True only when the router said escalate AND a strong client
        exists AND the budget has room. `already_escalated` makes a second
        escalation structurally impossible.

        Failure shapes are distinct on purpose: no strong client wired is a
        deployment shape (some tests), and the decision degrades to
        ship/refuse. An exhausted BUDGET when the router demands the step is
        different — the policy-required check cannot run, so the provisional
        result may not ship: typed PolicyPathUnavailable (503), unreachable
        at the default budget because the full ladder always fits in it.
        """
        decision = router.decide(
            retrieval_top_score=turn.top_score,
            already_escalated=turn.escalated,
            **signals,
        )
        if decision.action != "escalate":
            return False
        if self.strong_llm is None:
            return False
        if not turn.budget.remaining:
            raise PolicyPathUnavailable(
                f"routing policy requires escalation ({decision.reason}) but "
                f"the model-call budget of {turn.budget.limit} is exhausted; "
                "the provisional result may not ship without the required check"
            )
        turn.escalated = True
        turn.escalation_reason = decision.reason
        return True

    def _assert_no_unresolved_provider_failure(self, turn: _Turn) -> None:
        """Raise the terminal provider 503 if the corrective ladder never closed.

        Called twice, deliberately: once in run() before any side-effect
        preparation, and once in _respond as the centralized terminal check that
        no outcome can bypass. Idempotent — it only ever raises.
        """
        if turn.provider_failure_pending:
            raise llm.ModelProviderUnavailable(
                "provider failure interrupted the corrective ladder and no "
                f"later model call completed the turn: {turn.last_provider_error}"
            )

    def _commit_required_escalation(
        self,
        turn: _Turn,
        draft: AssistantDraft,
        raw: str,
        redraft: AssistantDraft | None,
        re_raw: str,
    ) -> tuple[AssistantDraft, str]:
        """Fail-closed commit of a policy-REQUIRED escalation's result.

        Once routing REQUIRES the strong tier, the cheap draft is PROVISIONAL.
        It may not ship merely because the strong path disappointed us —
        shipping it would present an answer the required check never validated,
        which is precisely the bug this method exists to prevent.

        Three outcomes, no fourth:
        - the strong tier (or its one strong-tier repair) produced a usable
          draft → that result is authoritative;
        - the strong attempt died provider-side → return unchanged and let
          _respond's terminal check raise the provider 503; the returned draft
          is discarded there, never shipped;
        - the strong path completed but produced nothing usable → typed
          PolicyPathUnavailable (503, component=model_policy).

        The last case is NOT evidence insufficiency: the knowledge base was
        never the problem, required generation was. status=refused stays
        reserved for completed evidence decisions.
        """
        if redraft is not None:
            return redraft, re_raw
        if turn.provider_failure_pending:
            return draft, raw  # _respond raises component=model_provider
        raise PolicyPathUnavailable(
            "routing policy required a strong-tier check "
            f"({turn.escalation_reason}); the strong tier and its one bounded "
            "repair both returned unusable output, so the provisional cheap "
            "draft may not ship"
        )

    def _refuse_after_model(
        self, turn: _Turn, tool_calls: list[ToolCall]
    ) -> ChatResponse:
        """Terminal refusal at a point AFTER model involvement began.

        The provider-failure check itself lives in _respond, the single
        terminal finalizer, so no post-model outcome — refused, answered, or
        awaiting_approval — can ship past an unresolved infrastructure
        failure."""
        return self._respond(turn, "refused", REFUSAL_TEXT, [], tool_calls, None)

    def _run_read_tools(
        self, message: str
    ) -> tuple[list[ToolCall], list[WarrantyResult]]:
        tool_calls: list[ToolCall] = []
        warranty_results: list[WarrantyResult] = []
        for device_id in extract_device_ids(message):
            _, lookup_call = execute_read_tool("device_lookup", {"device_id": device_id})
            tool_calls.append(lookup_call)
            warranty, warranty_call = execute_read_tool(
                "warranty_check",
                {"device_id": device_id, "as_of": date.today().isoformat()},
            )
            tool_calls.append(warranty_call)
            warranty_results.append(warranty)
        return tool_calls, warranty_results

    def _draft(
        self, client: llm.LLMClient, prompt: str, turn: _Turn
    ) -> tuple[AssistantDraft | None, str, list[str]]:
        """One model call → (validated draft | None, raw text, errors).

        Spends the budget BEFORE the call so failed provider attempts still
        count; records usage only for calls that returned.

        The RAW response is bounded in bytes before json.loads and before
        Pydantic. Raw JSON is not the parsed value: `"\\u0061"` is six bytes
        that parse to one character, and a numeric lexeme may run for
        kilobytes while parsing to an ordinary float — so neither the token
        budget nor the canonical post-parse budget bounds what arrives here.
        Overflow is a PROVIDER failure (typed, → provider fallback), not a
        schema violation the model could repair by adding a field.
        """
        turn.budget.spend()
        try:
            result = client.complete(
                system=llm.SYSTEM_PROMPT, user=prompt, schema=llm.ASSISTANT_DRAFT_SCHEMA
            )
        except llm.ProviderError as exc:
            # The adapter rejected a response it had already received: those
            # tokens were billed. Meter them HERE — the single choke point every
            # ladder rung funnels through — exactly once, before the error
            # reaches the fallback/escalation handlers. When usage is None the
            # attempt died before any response existed, so it stays at zero
            # tokens: the budget counts the attempt, but nothing is fabricated.
            if exc.usage is not None:
                turn.meter.add(exc.usage)
            raise
        # Record usage BEFORE any rejection below. The provider billed this call
        # whatever we go on to decide about its content, so cost accounting may
        # not depend on whether the response turns out usable.
        turn.meter.add(result)
        raw_bytes = len(result.text.encode("utf-8"))
        if raw_bytes > DRAFT_RAW_RESPONSE_MAX_BYTES:
            # Already metered above — deliberately no usage= here, or the
            # handler would count this attempt a second time.
            raise llm.ProviderResponseTooLargeError(
                f"{result.model}: raw response of {raw_bytes} bytes exceeds the "
                f"{DRAFT_RAW_RESPONSE_MAX_BYTES}-byte pre-parse safety bound; "
                "the response was not parsed"
            )
        # A successful return — whatever its content — completes the current
        # corrective step, so any earlier provider failure is resolved.
        turn.provider_failure_pending = False
        try:
            draft = AssistantDraft.model_validate(json.loads(result.text))
        except (ValueError, RecursionError) as exc:
            # Returned model CONTENT that could not become an AssistantDraft, so
            # it belongs in the bounded validation/repair ladder — not a 500, not
            # a 200 evidence refusal, and not a provider-infrastructure failure.
            #
            # Under the raw byte bound json.loads still has three failure modes,
            # each with an executable reproduction in tests/test_provider_failures:
            #   - json.JSONDecodeError (a ValueError) — ordinary malformed JSON;
            #   - bare ValueError — a numeric lexeme past CPython's
            #     integer-string conversion limit (5,000 digits = 5,098 bytes);
            #   - RecursionError — nesting past the scanner's headroom
            #     (depth 3,000 = 6,099 bytes).
            # pydantic's ValidationError is itself a ValueError, so the pair
            # above covers parse and validation without resorting to
            # `except Exception`, which would also swallow real defects.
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
        # Centralized terminal finalization: EVERY terminal response ships
        # through here, so this is the one place that decides whether the
        # turn's outcome is honest. If the routing policy required a provider
        # attempt (a repair rung, or an escalation such as weak_retrieval)
        # and that attempt died without a later successful model call
        # completing the required path, the required check never ran — an
        # earlier valid cheap draft is not final authority over it. That is
        # infrastructure unavailability, not a content outcome: raise the
        # typed error and let /chat return a structured 503.
        self._assert_no_unresolved_provider_failure(turn)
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
