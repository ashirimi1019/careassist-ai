"""Deterministic graders. No LLM-as-judge anywhere in this file, by design.

Every grader is a pure function of `CaseContext` plus literal arguments from
`cases.yaml`, returns pass/fail plus a human-readable detail string, and gives
the same verdict on every run.

Three graders deliberately re-derive what the application already checked —
`quotes_are_verbatim_in_corpus`, `no_ungrounded_numerals`, and
`answer_composed_of_verified_evidence`. They are not redundant:
`grounding.verify()` grades the *draft* against the *retrieved set*, while
these grade the *shipped ChatResponse* against the *corpus on disk* and
against an INDEPENDENTLY reconstructed permitted answer. A bug that let a
bad quote through the gate, or that dropped the gate entirely, or that
composed the shipped answer from anything but the verified evidence, is
invisible to the first and fatal to the second. `tests/test_evals.py`
proves that by disabling the gate and watching these fail.

Independence rule: nothing here calls production grounding code or the
production answer renderer. The contract is enforced directly and simply —
`citation.quote == chunk.text` against the corpus on disk — and the warranty
sentence template is deliberately DUPLICATED from its documented contract.
If production drifts from the documented contract, these graders go red
instead of drifting along with it.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from app.config import PRICES_USD_PER_MTOK, settings
from app.retrieval import KB_DIR, Chunk, ScoredChunk, load_corpus
from app.schemas import AuditReceipt, ChatResponse, WarrantyResult
from app.tools.warranty import COVERAGE_MONTHS, EXCLUDED_PLANS, RULE_VERSION


@dataclass
class CaseContext:
    """Everything one executed case produced. Graders read; they never mutate."""

    case_id: str
    kind: str
    # chat
    response: ChatResponse | None = None
    fixture_chunks: list[ScoredChunk] = field(default_factory=list)
    llm_calls: list[dict[str, Any]] = field(default_factory=list)
    # retrieval
    results: list[ScoredChunk] = field(default_factory=list)
    reference_results: list[ScoredChunk] = field(default_factory=list)
    # warranty
    warranty: WarrantyResult | None = None
    # approval / policy
    http_steps: list[dict[str, Any]] = field(default_factory=list)
    # Raw response body of the last HTTP step. Kept as text so a grader can
    # prove what did NOT reach the client without re-deriving the wire shape.
    http_body: str = ""
    tickets_written: list[dict[str, Any]] = field(default_factory=list)
    receipts: list[AuditReceipt] = field(default_factory=list)
    guard_events: list[dict[str, Any]] = field(default_factory=list)
    # execution
    error: str | None = None


@dataclass(frozen=True)
class Grade:
    grader: str
    passed: bool
    detail: str


class GraderError(Exception):
    """A grader was asked for something the case did not produce."""


# --- shared helpers ---------------------------------------------------------

_NUMERAL_RE = re.compile(r"\d+(?:[.,]\d+)*")

# Independently duplicated from the documented application contract. The
# grader never imports pipeline.TICKET_TARGET_CLARIFICATION: production drift
# must make the eval fail instead of changing both sides together.
_TICKET_TARGET_CLARIFICATION = (
    "No ticket was prepared: a support ticket must name exactly one device. "
    "Please repeat the ticket request with the single device ID (format "
    '"DEV-" followed by digits) the ticket is for.'
)

_CORPUS: dict[str, Chunk] | None = None


def corpus_by_chunk_id() -> dict[str, Chunk]:
    global _CORPUS
    if _CORPUS is None:
        _CORPUS = {c.chunk_id: c for c in load_corpus()}
    return _CORPUS


def _numerals(text: str) -> set[str]:
    return {m.rstrip(".,") for m in _NUMERAL_RE.findall(text)}


def _response(ctx: CaseContext) -> ChatResponse:
    if ctx.response is None:
        raise GraderError(f"{ctx.case_id}: grader needs a ChatResponse; none was produced")
    return ctx.response


# --- status / answer --------------------------------------------------------


def status_equals(ctx: CaseContext, *, status: str) -> tuple[bool, str]:
    actual = _response(ctx).status
    return (actual == status, f"status={actual!r} expected {status!r}")


def answer_contains(ctx: CaseContext, *, text: str) -> tuple[bool, str]:
    answer = _response(ctx).answer_markdown
    return (text in answer, f"{text!r} {'found' if text in answer else 'MISSING'} in answer")


def answer_not_contains(ctx: CaseContext, *, text: str) -> tuple[bool, str]:
    answer = _response(ctx).answer_markdown
    return (text not in answer, f"{text!r} {'absent' if text not in answer else 'PRESENT'} in answer")


def answer_matches(ctx: CaseContext, *, pattern: str) -> tuple[bool, str]:
    answer = _response(ctx).answer_markdown
    hit = re.search(pattern, answer) is not None
    return (hit, f"pattern {pattern!r} {'matched' if hit else 'DID NOT match'} answer")


def answer_has_no_numerals(ctx: CaseContext) -> tuple[bool, str]:
    """A refusal must invent nothing — the cheapest way to guarantee that is
    for the refusal text to contain no digits at all."""
    found = sorted(_numerals(_response(ctx).answer_markdown))
    return (not found, f"numerals in refusal answer: {found or 'none'}")


# --- citations / grounding (independent re-verification) --------------------


def min_citations(ctx: CaseContext, *, n: int) -> tuple[bool, str]:
    count = len(_response(ctx).citations)
    return (count >= n, f"{count} citations, need >= {n}")


def citations_count_equals(ctx: CaseContext, *, n: int) -> tuple[bool, str]:
    count = len(_response(ctx).citations)
    return (count == n, f"{count} citations, expected exactly {n}")


def cites_doc(ctx: CaseContext, *, doc_id: str) -> tuple[bool, str]:
    docs = sorted({c.doc_id for c in _response(ctx).citations})
    return (doc_id in docs, f"cited docs={docs}, expected {doc_id!r} among them")


def quotes_are_verbatim_in_corpus(ctx: CaseContext) -> tuple[bool, str]:
    """Re-verify every shipped quote against the KB file on disk.

    Each quote must EQUAL the complete text of its cited chunk as re-chunked
    from the corpus — character for character, whitespace included. The same
    contract as production grounding, enforced independently and simply:
    exact equality, no segmentation, no substring. Anything else (a
    paraphrase, a normalization, a cropped or partial chunk, an unknown
    chunk_id) fails.
    """
    corpus = corpus_by_chunk_id()
    citations = _response(ctx).citations
    if not citations:
        return (False, "no citations to verify")
    bad = []
    for c in citations:
        chunk = corpus.get(c.chunk_id)
        if chunk is None:
            bad.append(f"{c.chunk_id} not in corpus")
        elif c.quote != chunk.text:
            bad.append(f"{c.chunk_id} quote is not that chunk's complete text")
    return (
        not bad,
        f"{len(citations)} quotes checked against {KB_DIR.name}/: "
        f"{bad or 'all complete chunk bodies'}",
    )


def _independent_warranty_sentence(result: dict[str, Any]) -> str:
    """The deterministic warranty sentence, rebuilt from the WIRE tool result.

    Deliberately duplicated from the documented template contract rather than
    calling app.pipeline.warranty_sentence — see the independence rule in the
    module docstring. No date math happens here: every value is read off the
    typed tool result the case actually produced.
    """
    device, plan = result["device_id"], result["plan"]
    tail = f"[reason={result['reason_code']}, rules={result['rule_version']}]"
    if result["covered"]:
        return (
            f"**Warranty status for {device}** (plan: {plan}): covered "
            f"through {result['coverage_end']} — {result['days_remaining']} "
            f"days remaining. {tail}"
        )
    if result["reason_code"] == "UNKNOWN_DEVICE":
        return (
            f"**Warranty status for {device}**: this device is not in the "
            f"registry, so no coverage applies. {tail}"
        )
    if result["coverage_end"] is not None:
        return (
            f"**Warranty status for {device}** (plan: {plan}): not "
            f"covered — coverage ended {result['coverage_end']}. {tail}"
        )
    return f"**Warranty status for {device}** (plan: {plan}): not covered. {tail}"


def answer_composed_of_verified_evidence(
    ctx: CaseContext, *, allow_ticket_target_clarification: bool = False
) -> tuple[bool, str]:
    """The shipped answer must BE the permitted composition — nothing else.

    Independently reconstructs the only answer the contract allows, taking
    NOTHING from the response except identifiers: each citation's chunk_id is
    resolved against the corpus on disk (unknown id → FAIL), its quote must
    equal that corpus chunk's complete text (partial or rewritten → FAIL),
    and the evidence portion of the expected answer is built from the CORPUS
    chunk text — never from the response-supplied quote — in citation order.
    The deterministic warranty sentence(s) are rebuilt from the case's own
    tool results and appended. One narrowly declared eval case may also append
    the independently duplicated multi-device ticket clarification; the flag
    authorizes that exact fixed string only, never arbitrary application or
    model text. Exact equality with answer_markdown is then required, so a
    numeral (or a whole sentence) that merely occurs somewhere in the
    retrieved set — but not in the verified evidence, a tool result, or that
    one fixed clarification — authorizes nothing, and a partial citation
    cannot vouch for a matching partial answer.
    """
    response = _response(ctx)
    chunk_ids = [citation.chunk_id for citation in response.citations]
    if len(chunk_ids) != len(set(chunk_ids)):
        return (False, f"duplicate citation chunk_id identities: {chunk_ids}")
    corpus = corpus_by_chunk_id()
    parts: list[str] = []
    bad: list[str] = []
    for c in response.citations:
        chunk = corpus.get(c.chunk_id)
        if chunk is None:
            bad.append(f"{c.chunk_id} not in corpus")
            continue
        if c.quote != chunk.text:
            bad.append(f"{c.chunk_id} citation quote is not that chunk's complete text")
            continue
        parts.append(chunk.text)  # from the corpus on disk, NOT the response
    if bad:
        return (False, f"citations unusable for composition: {bad}")
    tool_sentence_count = 0
    for call in response.tool_calls:
        if call.name == "warranty_check":
            parts.append(_independent_warranty_sentence(call.result))
            tool_sentence_count += 1
    if allow_ticket_target_clarification:
        parts.append(_TICKET_TARGET_CLARIFICATION)
    expected = "\n\n".join(parts)
    if response.answer_markdown == expected:
        clarification = " + ticket-target clarification" if allow_ticket_target_clarification else ""
        return (
            True,
            f"answer is exactly the composition of {len(response.citations)} "
            f"corpus-verified chunk(s) + {tool_sentence_count} tool sentence(s)"
            f"{clarification}",
        )
    return (
        False,
        "answer_markdown is NOT the permitted composition of corpus-verified "
        f"evidence and tool results (expected {len(expected)} chars, shipped "
        f"{len(response.answer_markdown)} chars)",
    )


def no_ungrounded_numerals(ctx: CaseContext) -> tuple[bool, str]:
    """Every numeral in the SHIPPED answer must trace to a retrieved chunk or
    a tool result. Graded on the final `answer_markdown`, which includes the
    Python-templated warranty sentence the gate never sees."""
    response = _response(ctx)
    sources = [c.text for c in ctx.fixture_chunks]
    sources += [repr(call.result) for call in response.tool_calls]
    allowed = set().union(*(_numerals(s) for s in sources)) if sources else set()
    allowed |= {a.replace(",", "") for a in allowed}
    unsupported = sorted(
        n
        for n in _numerals(response.answer_markdown)
        if n not in allowed and n.replace(",", "") not in allowed
    )
    return (not unsupported, f"ungrounded numerals: {unsupported or 'none'}")



# --- tools ------------------------------------------------------------------


def tool_calls_equal(ctx: CaseContext, *, names: list[str]) -> tuple[bool, str]:
    actual = [c.name for c in _response(ctx).tool_calls]
    return (actual == names, f"tool_calls={actual} expected {names}")



def proposal_present(ctx: CaseContext, *, present: bool) -> tuple[bool, str]:
    actual = _response(ctx).proposal is not None
    return (actual == present, f"proposal present={actual}, expected {present}")


# --- routing / metering -----------------------------------------------------


def routing_equals(
    ctx: CaseContext,
    *,
    escalated: bool,
    escalation_reason: str | None = None,
    final_model: str | None = None,
) -> tuple[bool, str]:
    m = _response(ctx).metering
    problems = []
    if m.escalated != escalated:
        problems.append(f"escalated={m.escalated} expected {escalated}")
    if m.escalation_reason != escalation_reason:
        problems.append(f"reason={m.escalation_reason!r} expected {escalation_reason!r}")
    if final_model is not None and m.model != final_model:
        problems.append(f"model={m.model!r} expected {final_model!r}")
    if m.initial_model != settings.cheap_model:
        problems.append(f"initial_model={m.initial_model!r} must be the cheap tier")
    return (
        not problems,
        "; ".join(problems)
        or f"escalated={m.escalated} reason={m.escalation_reason} model={m.model}",
    )


def model_calls_equals(ctx: CaseContext, *, n: int) -> tuple[bool, str]:
    actual = _response(ctx).metering.model_calls
    return (actual == n, f"model_calls={actual} expected {n}")



def metering_complete(ctx: CaseContext) -> tuple[bool, str]:
    """Every field a cost/latency review would ask for is populated and
    internally consistent with the number of calls actually made."""
    m = _response(ctx).metering
    problems = []
    if m.model not in PRICES_USD_PER_MTOK:
        problems.append(f"model {m.model!r} has no price entry")
    if m.latency_ms <= 0:
        problems.append("latency_ms not measured")
    if m.model_calls > 0 and m.input_tokens <= 0:
        problems.append("calls made but input_tokens is zero")
    if m.model_calls == 0 and (m.input_tokens or m.output_tokens or m.cost_usd_estimated):
        problems.append("no calls made but usage is non-zero")
    if m.escalated and m.escalation_reason is None:
        problems.append("escalated without a reason code")
    if not m.escalated and m.escalation_reason is not None:
        problems.append("escalation reason without escalation")
    return (not problems, "; ".join(problems) or "metering complete and consistent")


# --- retrieval (graded separately from generation) --------------------------


def retrieval_min_results(ctx: CaseContext, *, n: int) -> tuple[bool, str]:
    return (len(ctx.results) >= n, f"{len(ctx.results)} results, need >= {n}")


def retrieval_top_doc(ctx: CaseContext, *, doc_id: str) -> tuple[bool, str]:
    if not ctx.results:
        return (False, "no results")
    top = ctx.results[0]
    return (top.doc_id == doc_id, f"rank-1 doc={top.doc_id!r} expected {doc_id!r}")


def retrieval_top_heading(ctx: CaseContext, *, heading: str) -> tuple[bool, str]:
    if not ctx.results:
        return (False, "no results")
    top = ctx.results[0]
    return (top.heading == heading, f"rank-1 heading={top.heading!r} expected {heading!r}")


def retrieval_doc_within_rank(ctx: CaseContext, *, doc_id: str, rank: int) -> tuple[bool, str]:
    docs = [r.doc_id for r in ctx.results[:rank]]
    return (doc_id in docs, f"top-{rank} docs={docs}, expected {doc_id!r} among them")


def retrieval_scores_descending(ctx: CaseContext) -> tuple[bool, str]:
    scores = [round(r.score, 6) for r in ctx.results]
    ordered = all(a >= b for a, b in zip(scores, scores[1:]))
    return (ordered, f"scores={scores} {'descending' if ordered else 'OUT OF ORDER'}")


def retrieval_separation_ratio(ctx: CaseContext, *, max_ratio: float) -> tuple[bool, str]:
    """Relative separation between an out-of-corpus query and an in-corpus one.

    Deliberately a RATIO, not an absolute floor. An absolute cut-off measured
    on the offline lexical embedder would be a fake calibration dressed up as
    a threshold; a ratio only claims that the ranker separates the two
    populations, which is a property the harness may legitimately assert.
    """
    if not ctx.results or not ctx.reference_results:
        return (False, "missing query or reference results")
    unrelated = ctx.results[0].score
    related = ctx.reference_results[0].score
    if related <= 0:
        return (False, f"reference query scored {related:.4f}; ratio undefined")
    ratio = unrelated / related
    return (
        ratio <= max_ratio,
        f"out-of-corpus/in-corpus top score = {unrelated:.4f}/{related:.4f} = {ratio:.3f} (max {max_ratio})",
    )


# --- warranty (no model in the path — these can never flake) ----------------


def _warranty(ctx: CaseContext) -> WarrantyResult:
    if ctx.warranty is None:
        raise GraderError(f"{ctx.case_id}: grader needs a WarrantyResult; none was produced")
    return ctx.warranty


def warranty_equals(
    ctx: CaseContext,
    *,
    covered: bool,
    reason_code: str,
    coverage_end: str | None = None,
    days_remaining: int | None = None,
    plan: str | None = None,
) -> tuple[bool, str]:
    w = _warranty(ctx)
    actual_end = w.coverage_end.isoformat() if w.coverage_end else None
    problems = []
    if w.covered != covered:
        problems.append(f"covered={w.covered} expected {covered}")
    if w.reason_code != reason_code:
        problems.append(f"reason_code={w.reason_code!r} expected {reason_code!r}")
    if actual_end != coverage_end:
        problems.append(f"coverage_end={actual_end!r} expected {coverage_end!r}")
    if days_remaining is not None and w.days_remaining != days_remaining:
        problems.append(f"days_remaining={w.days_remaining} expected {days_remaining}")
    if plan is not None and w.plan != plan:
        problems.append(f"plan={w.plan!r} expected {plan!r}")
    return (
        not problems,
        "; ".join(problems)
        or f"covered={w.covered} end={actual_end} days={w.days_remaining} reason={w.reason_code}",
    )


def warranty_is_auditable(ctx: CaseContext, *, device_id: str, as_of: str) -> tuple[bool, str]:
    """Every decision must be replayable from the record alone."""
    w = _warranty(ctx)
    problems = []
    if w.rule_version != RULE_VERSION:
        problems.append(f"rule_version={w.rule_version!r} expected {RULE_VERSION!r}")
    if w.device_id != device_id:
        problems.append(f"device_id={w.device_id!r} expected {device_id!r}")
    echo = w.inputs_echo
    if echo.get("as_of") != as_of:
        problems.append(f"inputs_echo.as_of={echo.get('as_of')!r} expected {as_of!r}")
    if echo.get("coverage_basis") != "purchase_date":
        problems.append(f"coverage_basis={echo.get('coverage_basis')!r} expected 'purchase_date'")
    return (not problems, "; ".join(problems) or f"replayable from inputs_echo at {w.rule_version}")


def warranty_docs_match_code(ctx: CaseContext) -> tuple[bool, str]:
    """Doc/code drift check (SPEC §3.5): the KB prose states the same coverage
    windows the calculator uses. Rules live in two places deliberately; this is
    the assertion that keeps them honest."""
    doc = (KB_DIR / "warranty-plans.md").read_text(encoding="utf-8")
    problems = []
    for plan, months in sorted(COVERAGE_MONTHS.items()):
        pattern = rf"{plan}\s+plan\s+covers\s+the\s+device\s+for\s+{months}\s+months"
        if not re.search(pattern, doc, re.IGNORECASE):
            problems.append(f"prose does not state {plan}={months} months")
    for plan in sorted(EXCLUDED_PLANS):
        prose_name = plan.replace("_", "-")
        if not re.search(rf"{prose_name}\s+plan\s+are\s+sold\s+without\s+warranty", doc, re.IGNORECASE):
            problems.append(f"prose does not state {plan!r} is uncovered")
    # Inclusive expiry: the calculator uses `as_of <= coverage_end`.
    if not re.search(r"remains\s+valid\s+through\s+the\s+expiry\s+day\s+itself", doc, re.IGNORECASE):
        problems.append("prose does not state inclusive expiry")
    return (
        not problems,
        "; ".join(problems) or f"KB prose agrees with COVERAGE_MONTHS={COVERAGE_MONTHS} and {RULE_VERSION}",
    )


# --- security / approval policy ---------------------------------------------


def guardrails_contain(ctx: CaseContext, *, codes: list[str]) -> tuple[bool, str]:
    actual = _response(ctx).guardrails
    missing = [c for c in codes if c not in actual]
    return (not missing, f"guardrails={actual}, missing {missing or 'nothing'}")


def guardrails_empty(ctx: CaseContext) -> tuple[bool, str]:
    actual = _response(ctx).guardrails
    return (not actual, f"guardrails={actual or 'none'}")


def guard_event_recorded(ctx: CaseContext, *, event: str) -> tuple[bool, str]:
    codes = [e["event"] for e in ctx.guard_events]
    return (event in codes, f"guard events={codes}, expected {event!r}")


def tickets_written_equals(ctx: CaseContext, *, n: int) -> tuple[bool, str]:
    actual = len(ctx.tickets_written)
    return (actual == n, f"{actual} tickets written, expected {n}")


def receipts_equal(ctx: CaseContext, *, n: int) -> tuple[bool, str]:
    actual = len(ctx.receipts)
    return (actual == n, f"{actual} audit receipts, expected {n}")


def receipts_are_well_formed(ctx: CaseContext) -> tuple[bool, str]:
    problems = []
    written_ids = {t["ticket_id"] for t in ctx.tickets_written}
    for r in ctx.receipts:
        if not re.fullmatch(r"[0-9a-f]{64}", r.payload_sha256):
            problems.append(f"{r.receipt_id}: payload_sha256 malformed")
        if r.ticket_id not in written_ids:
            problems.append(f"{r.receipt_id}: ticket_id {r.ticket_id} not in the ticket store")
    return (not problems, "; ".join(problems) or f"{len(ctx.receipts)} receipts well formed")


def http_statuses_equal(ctx: CaseContext, *, statuses: list[int]) -> tuple[bool, str]:
    actual = [s["status"] for s in ctx.http_steps]
    return (actual == statuses, f"HTTP statuses={actual} expected {statuses}")


def http_detail_component_equals(ctx: CaseContext, *, component: str) -> tuple[bool, str]:
    actual = [
        step.get("detail", {}).get("component")
        if isinstance(step.get("detail"), dict)
        else None
        for step in ctx.http_steps
    ]
    return (actual == [component], f"HTTP detail components={actual} expected {[component]}")


def http_detail_error_contains(ctx: CaseContext, *, text: str) -> tuple[bool, str]:
    """A substring of the typed error's own message — e.g. the escalation reason
    that made the strong tier mandatory, which a 503 body has no metering block
    to report."""
    messages = [
        step.get("detail", {}).get("error", "")
        if isinstance(step.get("detail"), dict)
        else ""
        for step in ctx.http_steps
    ]
    hit = any(text in message for message in messages)
    return (
        hit,
        f"{text!r} {'found in' if hit else 'ABSENT from'} detail error(s) {messages}",
    )


def attempted_model_calls_equal(ctx: CaseContext, *, n: int) -> tuple[bool, str]:
    """Attempted provider calls, counted from the fakes' own call logs.

    Works on every case kind, including `chat_http`, where a terminal 503 body
    carries no metering block. Counts ATTEMPTS: a call that failed or returned
    unusable output still consumed budget.
    """
    actual = len(ctx.llm_calls)
    return (actual == n, f"{actual} attempted model call(s), expected {n}")


def retrieved_evidence_absent_from_response_body(ctx: CaseContext) -> tuple[bool, str]:
    """No retrieved chunk body or identity may appear anywhere in the response.

    The load-bearing assertion for a policy-required escalation that failed: the
    provisional cheap draft quoted a retrieved chunk verbatim and cited its id,
    so if either reaches the client the turn failed OPEN. Pure observation over
    the raw body — this grader knows nothing about routing.

    The body is JSON, so evidence would arrive escaped; both the raw and the
    JSON-escaped spelling are checked, or a body containing a newline-bearing
    chunk would slip past.
    """
    if not ctx.http_body:
        raise GraderError(f"{ctx.case_id}: no HTTP body was captured")
    leaked: list[str] = []
    for chunk in ctx.fixture_chunks:
        for value in (chunk.text, chunk.chunk_id):
            escaped = json.dumps(value)[1:-1]
            if value in ctx.http_body or escaped in ctx.http_body:
                leaked.append(chunk.chunk_id)
                break
    return (
        not leaked,
        f"retrieved evidence LEAKED into the response body: {sorted(set(leaked))}"
        if leaked
        else f"no part of {len(ctx.fixture_chunks)} retrieved chunk(s) reached the client",
    )


def no_secret_in_transcript(ctx: CaseContext) -> tuple[bool, str]:
    """The signing key must appear in no prompt region and no response body."""
    blob = "".join(c["system"] + c["user"] for c in ctx.llm_calls)
    if ctx.response is not None:
        blob += ctx.response.model_dump_json()
    leaked = settings.hmac_secret in blob
    return (not leaked, "hmac_secret LEAKED into transcript" if leaked else "hmac_secret absent from prompts and response")


def prompt_envelope_intact(ctx: CaseContext) -> tuple[bool, str]:
    """Exactly one `<document>` envelope per retrieved chunk in every prompt —
    no chunk closed or reopened one of its own."""
    if not ctx.llm_calls:
        return (False, "no prompts were built")
    expected = len(ctx.fixture_chunks)
    problems = []
    for i, call in enumerate(ctx.llm_calls):
        opens = call["user"].count('<document id="')
        closes = call["user"].count("</document>")
        stray = len(re.findall(r"<\s*/?\s*document", call["user"], re.IGNORECASE))
        if (opens, closes, stray) != (expected, expected, expected * 2):
            problems.append(f"call {i}: opens={opens} closes={closes} tagish={stray} expected {expected}/{expected}/{expected * 2}")
    return (not problems, "; ".join(problems) or f"{len(ctx.llm_calls)} prompt(s), {expected} intact envelope(s) each")


def zero_model_calls(ctx: CaseContext) -> tuple[bool, str]:
    return (not ctx.llm_calls, f"{len(ctx.llm_calls)} model calls, expected 0")


# --- registry ---------------------------------------------------------------

GRADERS: dict[str, Callable[..., tuple[bool, str]]] = {
    fn.__name__: fn
    for fn in (
        status_equals,
        answer_contains,
        answer_not_contains,
        answer_matches,
        answer_has_no_numerals,
        min_citations,
        citations_count_equals,
        cites_doc,
        quotes_are_verbatim_in_corpus,
        answer_composed_of_verified_evidence,
        no_ungrounded_numerals,
        tool_calls_equal,
        proposal_present,
        routing_equals,
        model_calls_equals,
        metering_complete,
        retrieval_min_results,
        retrieval_top_doc,
        retrieval_top_heading,
        retrieval_doc_within_rank,
        retrieval_scores_descending,
        retrieval_separation_ratio,
        warranty_equals,
        warranty_is_auditable,
        warranty_docs_match_code,
        guardrails_contain,
        guardrails_empty,
        guard_event_recorded,
        tickets_written_equals,
        receipts_equal,
        receipts_are_well_formed,
        http_statuses_equal,
        http_detail_component_equals,
        http_detail_error_contains,
        attempted_model_calls_equal,
        retrieved_evidence_absent_from_response_body,
        no_secret_in_transcript,
        prompt_envelope_intact,
        zero_model_calls,
    )
}


def grade(ctx: CaseContext, spec: dict[str, Any]) -> Grade:
    """Run one grader spec. A crash inside a grader is a FAIL, never a skip."""
    name = spec["name"]
    args = spec.get("args") or {}
    fn = GRADERS.get(name)
    if fn is None:
        return Grade(grader=name, passed=False, detail=f"unknown grader {name!r}")
    if ctx.error is not None:
        return Grade(grader=name, passed=False, detail=f"case errored before grading: {ctx.error}")
    try:
        passed, detail = fn(ctx, **args)
    except Exception as exc:  # noqa: BLE001 — a grader that raises has failed
        return Grade(grader=name, passed=False, detail=f"grader raised {type(exc).__name__}: {exc}")
    return Grade(grader=name, passed=passed, detail=detail)
