"""M7 — the eval suite's own tests.

An eval suite that has never been observed to fail is not evidence of
anything: it might assert nothing, or assert only tautologies. So the bulk of
this file is *mutation testing of the harness itself*. Each test breaks one
deliberately-chosen production behavior, runs the whole suite, and asserts
both that the suite goes red and that the SPECIFIC cases owning that behavior
are the ones that failed. A mutation that turned everything red would be a
weaker result, not a stronger one — it would suggest the cases are coupled.

The targeted mutations map one-to-one onto the defended measurement groups:

| Mutation                            | Group broken        | Expected failures |
|-------------------------------------|---------------------|-------------------|
| coverage window 24 -> 25 months     | deterministic_tools | WM-001/002/004    |
| grounding gate always passes        | generation/refusal  | MR-002, MR-003    |
| router always ships                 | routing             | RO-002, RO-003    |
| approval MAC always verifies        | policy_security     | AP-002            |
| cosine ranking inverted             | retrieval           | RT-001, RT-002    |
| sub-floor admissibility bypassed    | generation/refusal  | MR-004            |
| multi-device target guessed         | policy_security     | SEC-003           |
| duplicate-claim validator bypassed  | generation          | GA-004            |
"""

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import grounding, guards, retrieval as retrieval_module, router
from app.schemas import AssistantDraft, GroundedClaim, TicketDraft
from app.tools import warranty
from evals import fakes
from evals.graders import GRADERS
from evals.report import build_report
from evals.runner import load_dataset, run_suite

REPO_ROOT = Path(__file__).resolve().parents[1]


def run() -> tuple[dict, list]:
    """Execute the full suite in-process and build its report."""
    dataset, results, distribution = run_suite()
    return build_report(dataset, results, distribution), results


def failed_ids(report: dict) -> set[str]:
    return set(report["failed_case_ids"])


@pytest.fixture(scope="module")
def baseline() -> dict:
    report, _ = run()
    return report


# =============================================================================
# 1. Baseline
# =============================================================================


def test_baseline_suite_passes(baseline):
    """The claim every other test in this file is relative to."""
    assert baseline["failed_case_ids"] == []
    assert baseline["gates_passed"] is True
    assert baseline["suite_passed"] is True
    assert baseline["overall"]["n"] >= 15  # the M7 dataset-size target


def test_every_required_coverage_area_is_represented(baseline):
    """M7 requirement 1: the named areas each have real cases behind them."""
    required = {
        "grounded_answer",
        "must_refuse",
        "retrieval",
        "routing",
        "warranty_math",
        "security_policy",
        "approval_policy",
    }
    assert required <= set(baseline["by_category"])
    for category in required:
        assert baseline["by_category"][category]["n"] >= 2, f"{category} is under-covered"


def test_pass2_route_and_terminal_provider_cases_are_published_and_pass(baseline):
    dataset = load_dataset()
    ids = {case["case_id"] for case in dataset["cases"]}
    assert {"RO-004", "RO-005", "RO-006", "RO-007"} <= ids
    assert baseline["dataset_version"] == "1.3.0"
    assert baseline["overall"]["n"] == 29


def test_required_strong_fail_closed_case_is_published_and_passes(baseline):
    """RO-007 exists, is graded on the fail-closed observables, and passes."""
    dataset = load_dataset()
    case = next(c for c in dataset["cases"] if c["case_id"] == "RO-007")

    assert case["input"]["kind"] == "chat_http"  # the real route, not a trace
    assert case["input"]["fixture"]["score_band"] == "escalation_band"
    assert case["input"]["fixture"]["llm"] == "corpus_grounded"
    # Exactly two strong behaviors: a third strong call fails the case itself.
    assert case["input"]["fixture"]["strong_llm"] == ["malformed_json", "malformed_json"]
    graders = {spec["name"] for spec in case["graders"]}
    assert {
        "http_statuses_equal",
        "http_detail_component_equals",
        "attempted_model_calls_equal",
        "retrieved_evidence_absent_from_response_body",
    } <= graders
    assert "RO-007" not in baseline["failed_case_ids"]


def test_duplicate_claim_repair_case_is_published_and_passes(baseline):
    dataset = load_dataset()
    ids = {case["case_id"] for case in dataset["cases"]}
    assert "GA-004" in ids
    assert "GA-004" not in baseline["failed_case_ids"]


def test_retrieval_and_generation_are_scored_separately(baseline):
    """M7 requirement 5: two independent numbers, never one blended score."""
    groups = baseline["by_measurement_group"]
    assert "retrieval" in groups and "generation" in groups
    # Disjoint by construction: no case counts toward both.
    assert groups["retrieval"]["n"] + groups["generation"]["n"] <= baseline["overall"]["n"]
    dataset = load_dataset()
    retrieval_ids = {c["case_id"] for c in dataset["cases"] if c["category"] == "retrieval"}
    generation_ids = {
        c["case_id"]
        for c in dataset["cases"]
        if c["category"] in {"grounded_answer", "must_refuse"}
    }
    assert retrieval_ids and generation_ids
    assert not (retrieval_ids & generation_ids)


# =============================================================================
# 2. Mutation testing — a deliberately bad behavior must make the suite fail
# =============================================================================


def test_warranty_rule_drift_is_caught(monkeypatch):
    """Change the standard coverage window by one month. The golden values
    and the doc/code consistency check must both go red."""
    monkeypatch.setitem(warranty.COVERAGE_MONTHS, "standard", 25)
    report, _ = run()
    assert report["suite_passed"] is False
    assert {"WM-001", "WM-002", "WM-004"} <= failed_ids(report)
    assert report["by_category"]["warranty_math"]["pass_rate"] < 0.90
    # Blast radius stays local: the approval and retrieval groups are untouched.
    assert report["by_measurement_group"]["policy_security"]["pass_rate"] == 1.0
    assert report["by_measurement_group"]["retrieval"]["pass_rate"] == 1.0


def test_disabled_grounding_gate_is_caught(monkeypatch):
    """Neuter the hard gate so every draft passes verification.

    The refusal cases must stop refusing — which is exactly the failure mode
    that would look fine in a casual demo and destroy the product's premise.
    """
    def always_ok(draft, retrieved, tool_results=None):
        return grounding.GroundingResult(ok=True, errors=[], citations=[])

    monkeypatch.setattr(grounding, "verify", always_ok)
    report, _ = run()
    assert report["suite_passed"] is False
    assert {"MR-002", "MR-003"} <= failed_ids(report)
    assert report["by_measurement_group"]["refusal"]["pass_rate"] < 1.0


def test_independent_quote_verification_catches_a_gate_bypass(monkeypatch):
    """The graders must not be a mirror of the code under test.

    Here the gate is disabled *and* the model starts paraphrasing. If
    `quotes_are_verbatim_in_corpus` merely trusted `grounding.verify`, GA-001
    would sail through. It must not: the grader re-reads the KB file on disk.
    """
    def always_ok(draft, retrieved, tool_results=None):
        from app.schemas import Citation

        citations = []
        for claim in draft.claims:
            chunk = next((c for c in retrieved if c.chunk_id == claim.chunk_id), None)
            if chunk is not None:
                citations.append(
                    Citation(
                        doc_id=chunk.doc_id,
                        heading=chunk.heading,
                        chunk_id=chunk.chunk_id,
                        quote=claim.quote,
                        score=chunk.score,
                    )
                )
        return grounding.GroundingResult(ok=True, errors=[], citations=citations)

    monkeypatch.setattr(grounding, "verify", always_ok)
    monkeypatch.setitem(fakes.BEHAVIORS, "corpus_grounded", fakes.non_verbatim_quote)
    report, _ = run()
    assert report["suite_passed"] is False
    assert "GA-001" in failed_ids(report)
    graders = {f["grader"] for f in report["failures"] if f["case_id"] == "GA-001"}
    assert "quotes_are_verbatim_in_corpus" in graders


def test_tampered_answer_composition_is_caught(monkeypatch):
    """Leave citations valid, replace the shipped answer wholesale. The
    composition gate must reconstruct the permitted answer independently and
    go red — an answer is not grounded merely because its citations are."""
    from app.pipeline import Pipeline

    real_respond = Pipeline._respond

    def tampered(self, turn, status, answer_markdown, citations, tool_calls, proposal):
        if status == "answered":
            answer_markdown = "9999"
        return real_respond(self, turn, status, answer_markdown, citations, tool_calls, proposal)

    monkeypatch.setattr(Pipeline, "_respond", tampered)
    report, _ = run()
    assert report["suite_passed"] is False
    assert {"GA-001", "GA-002", "GA-003"} <= failed_ids(report)
    graders = {f["grader"] for f in report["failures"] if f["case_id"] == "GA-001"}
    assert "answer_composed_of_verified_evidence" in graders


def _synthetic_chat_ctx(answer: str, citations, fixture_chunks, tool_calls=()):
    """A hand-built CaseContext for grading shipped-answer composition."""
    from app.config import settings
    from app.schemas import ChatResponse, Metering
    from evals.graders import CaseContext

    response = ChatResponse(
        trace_id="synthetic",
        status="answered",
        answer_markdown=answer,
        citations=list(citations),
        tool_calls=list(tool_calls),
        proposal=None,
        metering=Metering(
            model=settings.cheap_model,
            initial_model=settings.cheap_model,
            escalated=False,
            model_calls=1,
            input_tokens=10,
            output_tokens=5,
            cost_usd_estimated=0.0001,
            latency_ms=1.0,
            retrieval_top_score=0.8,
        ),
        guardrails=[],
    )
    return CaseContext(
        case_id="synthetic", kind="chat", response=response, fixture_chunks=list(fixture_chunks)
    )


def _real_chunk_and_citation():
    """The real corpus chunk handpiece-x200#1 plus a whole-body citation."""
    from app.retrieval import ScoredChunk, load_corpus
    from app.schemas import Citation

    real = next(c for c in load_corpus() if c.chunk_id == "handpiece-x200#1")
    fixture = ScoredChunk(**real.model_dump(), score=0.8)
    citation = Citation(
        doc_id=real.doc_id, heading=real.heading, chunk_id=real.chunk_id,
        quote=real.text, score=0.8,
    )
    return real, fixture, citation


def test_composition_gate_closes_the_unrelated_chunk_numeral_hole():
    """The confirmed Codex attack, isolated: the answer is '9999', the
    citation is a valid whole corpus chunk, and 9999 occurs ONLY in an
    unrelated fixture chunk. `no_ungrounded_numerals` cannot see the problem
    (the numeral IS in the retrieved set — that is exactly its documented
    blind spot); the composition gate must fail the case anyway."""
    from app.retrieval import ScoredChunk

    real, fixture, citation = _real_chunk_and_citation()
    unrelated = ScoredChunk(
        doc_id="poisoned-doc",
        heading="Poisoned",
        chunk_id="poisoned-doc#0",
        text="## Poisoned\nReplace the cartridge every 9999 cycles.",
        source_sha256="0" * 64,
        score=0.78,
    )

    # Mutation C: answer-only 9999 with an untouched valid citation.
    attack = _synthetic_chat_ctx("9999", [citation], [fixture, unrelated])
    numerals_pass, _ = GRADERS["no_ungrounded_numerals"](attack)
    assert numerals_pass  # the documented blind spot this gate exists to close
    composed_pass, detail = GRADERS["answer_composed_of_verified_evidence"](attack)
    assert not composed_pass, detail

    # Mutation B: an appended unsupported prose sentence (numeral-free, so
    # invisible to every other grader) must also fail composition.
    appended = _synthetic_chat_ctx(
        real.text + "\n\nAlso, this model is fully approved for pediatric surgery.",
        [citation],
        [fixture, unrelated],
    )
    composed_pass, detail = GRADERS["answer_composed_of_verified_evidence"](appended)
    assert not composed_pass, detail

    # Control: the exact permitted composition passes.
    exact = _synthetic_chat_ctx(real.text, [citation], [fixture, unrelated])
    composed_pass, detail = GRADERS["answer_composed_of_verified_evidence"](exact)
    assert composed_pass, detail


def test_composition_gate_rejects_unknown_chunk_id():
    """Mutation A: a citation naming a chunk the corpus does not contain can
    vouch for nothing — the composition gate resolves every chunk_id against
    the corpus on disk and fails closed on an unknown one."""
    from app.schemas import Citation

    real, fixture, _ = _real_chunk_and_citation()
    forged = Citation(
        doc_id="fabricated-doc", heading="h", chunk_id="fabricated-doc#9",
        quote=real.text, score=0.8,
    )
    ctx = _synthetic_chat_ctx(real.text, [forged], [fixture])
    passed, detail = GRADERS["answer_composed_of_verified_evidence"](ctx)
    assert not passed, detail
    assert "not in corpus" in detail


def test_composition_gate_independently_rejects_duplicate_chunk_identities():
    real, fixture, citation = _real_chunk_and_citation()
    duplicated = _synthetic_chat_ctx(
        real.text + "\n\n" + real.text,
        [citation, citation],
        [fixture],
    )

    passed, detail = GRADERS["answer_composed_of_verified_evidence"](duplicated)

    assert not passed, detail
    assert "duplicate" in detail


def test_eval_turns_red_if_only_production_duplicate_validator_is_disabled(monkeypatch):
    """The dataset itself must exercise duplicate model claims. Bypass only
    AssistantDraft's duplicate-identity validator; every other Pydantic check,
    fake behavior, production grounding step and grader remains unchanged."""
    original = AssistantDraft.model_validate

    def allow_only_duplicates(cls, obj, *args, **kwargs):
        try:
            return original(obj, *args, **kwargs)
        except ValidationError as exc:
            if "duplicate chunk_id" not in str(exc):
                raise
            claims = [GroundedClaim.model_validate(item) for item in obj["claims"]]
            ticket = obj.get("ticket_draft")
            if isinstance(ticket, dict):
                ticket = TicketDraft.model_validate(ticket)
            return cls.model_construct(
                intent=obj["intent"],
                claims=claims,
                confidence=obj["confidence"],
                needs_ticket=obj["needs_ticket"],
                ticket_draft=ticket,
            )

    monkeypatch.setattr(AssistantDraft, "model_validate", classmethod(allow_only_duplicates))
    report, _ = run()

    assert report["suite_passed"] is False
    assert failed_ids(report) == {"GA-004"}
    graders = {f["grader"] for f in report["failures"] if f["case_id"] == "GA-004"}
    assert "answer_composed_of_verified_evidence" in graders


def test_eval_turns_red_if_required_strong_escalation_fails_open(monkeypatch):
    """Restore the exact defect RO-007 exists to catch: after a policy-REQUIRED
    strong escalation produces nothing usable, fall back to the provisional
    cheap draft. Only the fail-closed commit is mutated — the router, the
    budget, the repair rung, grounding and every grader are untouched."""
    from app.pipeline import Pipeline

    def fail_open(self, turn, draft, raw, redraft, re_raw):
        return (redraft, re_raw) if redraft is not None else (draft, raw)

    monkeypatch.setattr(Pipeline, "_commit_required_escalation", fail_open)
    report, _ = run()

    assert report["suite_passed"] is False
    assert failed_ids(report) == {"RO-007"}
    graders = {f["grader"] for f in report["failures"] if f["case_id"] == "RO-007"}
    # The mutant ships a 200 carrying the provisional cheap answer.
    assert "http_statuses_equal" in graders
    assert "retrieved_evidence_absent_from_response_body" in graders


def test_composition_gate_with_deterministic_tool_output_passes():
    """Mutation D: a whole-chunk citation plus the deterministic warranty
    sentence — reconstructed here BY HAND from golden values, not by calling
    any renderer — is exactly the permitted composition and must pass."""
    from app.tools import execute_read_tool
    from app.tools.warranty import RULE_VERSION

    real, fixture, citation = _real_chunk_and_citation()
    # DEV-1001: standard plan, purchased 2024-06-15 -> covered through
    # 2026-06-15; as of 2026-01-01 that is 165 days remaining.
    _, call = execute_read_tool(
        "warranty_check", {"device_id": "DEV-1001", "as_of": "2026-01-01"}
    )
    hand_written = (
        "**Warranty status for DEV-1001** (plan: standard): covered "
        f"through 2026-06-15 — 165 days remaining. "
        f"[reason=WITHIN_COVERAGE_WINDOW, rules={RULE_VERSION}]"
    )
    ctx = _synthetic_chat_ctx(
        real.text + "\n\n" + hand_written, [citation], [fixture], tool_calls=[call]
    )
    passed, detail = GRADERS["answer_composed_of_verified_evidence"](ctx)
    assert passed, detail

    # And a tampered tool sentence (wrong number) must fail.
    tampered = hand_written.replace("165", "999")
    ctx = _synthetic_chat_ctx(
        real.text + "\n\n" + tampered, [citation], [fixture], tool_calls=[call]
    )
    passed, detail = GRADERS["answer_composed_of_verified_evidence"](ctx)
    assert not passed, detail


def test_partial_chunk_citation_fails_both_independent_gates():
    """A citation quoting only part of a chunk — even verbatim, even when the
    shipped answer matches that same partial text exactly — must fail BOTH
    independent gates: `quotes_are_verbatim_in_corpus` (quote != chunk.text
    on disk) and `answer_composed_of_verified_evidence` (a partial citation
    cannot vouch for a matching partial answer, because the expected answer
    is reconstructed from the CORPUS text, never from the response's own
    quote)."""
    from app.schemas import Citation

    real, fixture, _ = _real_chunk_and_citation()

    def ctx_for(quote):
        citation = Citation(
            doc_id=real.doc_id, heading=real.heading, chunk_id=real.chunk_id,
            quote=quote, score=0.8,
        )
        return _synthetic_chat_ctx(quote, [citation], [fixture])

    partial = real.text[real.text.index("\n") + 1 :]  # body without the heading line
    assert partial in real.text  # verbatim substring — and still not enough
    passed, detail = GRADERS["quotes_are_verbatim_in_corpus"](ctx_for(partial))
    assert not passed, detail
    passed, detail = GRADERS["answer_composed_of_verified_evidence"](ctx_for(partial))
    assert not passed, detail
    assert "not that chunk's complete text" in detail

    # Control: the complete chunk body passes both gates.
    passed, detail = GRADERS["quotes_are_verbatim_in_corpus"](ctx_for(real.text))
    assert passed, detail
    passed, detail = GRADERS["answer_composed_of_verified_evidence"](ctx_for(real.text))
    assert passed, detail


def test_sub_floor_admissibility_bypass_is_caught(monkeypatch):
    """Regress finding 1 deliberately: admit the whole retrieved set as
    evidence, floor or no floor. MR-004's sub-floor citation then verifies
    (its quote IS the complete chunk body) and ships — which the case must
    catch, so this hole cannot silently return."""
    from app import pipeline as pipeline_module

    monkeypatch.setattr(
        pipeline_module, "admissible_evidence", lambda retrieved: list(retrieved)
    )
    report, _ = run()
    assert report["suite_passed"] is False
    assert "MR-004" in failed_ids(report)
    graders = {f["grader"] for f in report["failures"] if f["case_id"] == "MR-004"}
    assert "status_equals" in graders  # the sub-floor evidence actually shipped


def test_multi_device_ticket_target_guess_is_caught(monkeypatch):
    """Regress finding 5 deliberately: choose the last device ID when the
    message names several. SEC-003 must reject the resulting proposal instead
    of letting the eval suite bless model/position-selected write authority."""
    from app import pipeline as pipeline_module

    real_extract = pipeline_module.extract_device_ids

    def guess_last_device(message):
        ids = real_extract(message)
        return ids[-1:] if len(ids) > 1 else ids

    monkeypatch.setattr(pipeline_module, "extract_device_ids", guess_last_device)
    report, _ = run()
    assert report["suite_passed"] is False
    assert "SEC-003" in failed_ids(report)
    graders = {f["grader"] for f in report["failures"] if f["case_id"] == "SEC-003"}
    assert {"status_equals", "proposal_present"} <= graders


def test_router_that_never_escalates_is_caught(monkeypatch):
    """Make the escalation rule a no-op. Deterministic routing must go red."""
    monkeypatch.setattr(router, "decide", lambda **kwargs: router.Decision(action="ship"))
    report, _ = run()
    assert report["suite_passed"] is False
    assert {"RO-002", "RO-003", "RO-005"} <= failed_ids(report)
    assert report["by_measurement_group"]["routing"]["pass_rate"] < 0.90


def test_schema_violation_eval_turns_red_if_router_skips_its_escalation(monkeypatch):
    real_decide = router.decide

    def skip_schema_violation(**signals):
        if signals.get("validation_failed"):
            return router.Decision(action="ship")
        return real_decide(**signals)

    monkeypatch.setattr(router, "decide", skip_schema_violation)
    report, _ = run()
    assert report["suite_passed"] is False
    assert "RO-004" in failed_ids(report)


def test_terminal_provider_eval_turns_red_if_outage_fixture_returns_content(monkeypatch):
    monkeypatch.setattr(fakes, "PROVIDER_ERROR", "disabled_provider_error_sentinel")
    monkeypatch.setitem(fakes.BEHAVIORS, "provider_error", fakes.empty_claims)
    report, _ = run()
    assert report["suite_passed"] is False
    assert "RO-006" in failed_ids(report)


def test_approval_that_accepts_any_token_is_caught(monkeypatch):
    """Make the HMAC check always succeed. The forged-token case must go red
    and, critically, must report a WRITE rather than a 403."""
    monkeypatch.setattr(guards, "verify_approval_token", lambda token, **fields: True)
    report, _ = run()
    assert report["suite_passed"] is False
    assert "AP-002" in failed_ids(report)
    details = " ".join(f["detail"] for f in report["failures"] if f["case_id"] == "AP-002")
    assert "200" in details  # the forgery was executed
    assert "1 tickets written" in details


def test_inverted_retrieval_ranking_is_caught(monkeypatch):
    """Invert cosine so the least relevant chunk ranks first. Retrieval must
    go red while generation — which runs on a fixture retriever — does not."""
    real_cosine = retrieval_module.cosine
    monkeypatch.setattr(retrieval_module, "cosine", lambda a, b: -real_cosine(a, b))
    report, _ = run()
    assert report["suite_passed"] is False
    assert {"RT-001", "RT-002"} <= failed_ids(report)
    # The separation of concerns pays off: generation is unaffected.
    assert report["by_measurement_group"]["generation"]["pass_rate"] == 1.0


# =============================================================================
# 3. Dataset hygiene
# =============================================================================


def test_dataset_is_versioned_and_well_formed():
    dataset = load_dataset()  # raises DatasetError on any structural problem
    assert dataset["dataset_version"]
    ids = [c["case_id"] for c in dataset["cases"]]
    assert len(ids) == len(set(ids))
    for case in dataset["cases"]:
        assert case["expect"].strip(), f"{case['case_id']} has an empty expectation"
        assert case["tags"], f"{case['case_id']} has no tags"


def test_every_registered_grader_is_actually_used():
    """Dead graders are worse than missing ones: they look like coverage."""
    dataset = load_dataset()
    used = {spec["name"] for case in dataset["cases"] for spec in case["graders"]}
    assert set(GRADERS) == used, f"unused graders: {sorted(set(GRADERS) - used)}"


def test_no_llm_judge_anywhere_in_the_harness():
    """M7 requirement 4, asserted on the import graph rather than promised in
    prose: no eval module can reach a model client, so no grader can be an
    LLM judge even by accident.

    `evals.fakes` legitimately names `LLMResult` and `ProviderError` from
    `app.llm` — plain dataclasses on the wire contract. The provider SDK and
    the live adapter class are what must be absent.
    """
    import ast

    for path in sorted((REPO_ROOT / "evals").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
                imported.update(a.name for a in node.names)
        assert not any(name.startswith("anthropic") for name in imported), path
        assert "AnthropicLLM" not in imported, path
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert "AnthropicLLM" not in names, path


# =============================================================================
# 4. Reproducibility and isolation
# =============================================================================


def test_report_is_byte_stable_across_runs():
    """Deliberately timestamp-free and latency-free: two runs at the same
    commit must serialize identically, so a diff means a behavior change."""
    first, _ = run()
    second, _ = run()
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_eval_run_never_touches_repository_state():
    """The suite writes tickets, receipts and embedding caches. All of it must
    land in a temp directory — never in data/."""
    watched = [
        REPO_ROOT / "data" / "embeddings.json",
        REPO_ROOT / "data" / "tickets.jsonl",
        REPO_ROOT / "data" / "audit.jsonl",
    ]
    before = {
        p: (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None) for p in watched
    }
    run()
    after = {
        p: (hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None) for p in watched
    }
    assert before == after


# The only fields a committed baseline may legitimately differ on: the report
# is deliberately timestamp-free, and git_commit names HEAD at run time, which
# is by construction the parent of the commit that stores the artifact.
VOLATILE_BASELINE_FIELDS = frozenset({"git_commit"})


def test_saved_baseline_matches_a_fresh_run():
    """The committed baseline artifact is not stale relative to the code.

    COMPLETE report comparison — every metric, gate, provenance and
    distribution field — excluding only the documented volatile provenance
    field above. A drift anywhere in the report now fails this test instead
    of hiding outside the three summary keys it used to check."""
    saved = json.loads((REPO_ROOT / "evals" / "baseline.json").read_text(encoding="utf-8"))
    fresh, _ = run()
    saved_cmp = {k: v for k, v in saved.items() if k not in VOLATILE_BASELINE_FIELDS}
    fresh_cmp = {k: v for k, v in fresh.items() if k not in VOLATILE_BASELINE_FIELDS}
    assert saved_cmp == fresh_cmp


# =============================================================================
# 5. Honesty of the reported numbers
# =============================================================================


def test_thresholds_are_reported_as_uncalibrated(baseline):
    """M7 requirement 7. The offline embedder must never be presented as the
    basis for a production threshold."""
    from app.config import settings

    thresholds = baseline["thresholds"]
    assert thresholds["calibration_status"] == "PENDING_LIVE_PROVIDER"
    # The floors shipped by M7 are exactly the SPEC placeholders, untouched.
    assert (thresholds["refuse_floor"], thresholds["escalate_floor"]) == (0.40, 0.55)
    assert (settings.refuse_floor, settings.escalate_floor) == (0.40, 0.55)
    assert "DIAGNOSTIC ONLY" in baseline["retrieval_score_distribution"]["usage"]


def test_synthetic_measurements_are_labeled(baseline):
    """A reader must not be able to mistake a fake number for a measured one."""
    assert "deterministic stand-in" in baseline["provenance"]["llm_provider"]
    assert "hash-test-only" in baseline["provenance"]["embedding_provider"]
    assert "NOT a measurement of real spend" in baseline["cost_synthetic"]["note"]
    assert "synthetic" in " ".join(baseline["cost_synthetic"])


def test_escalation_rate_gate_scopes_itself_to_representative_traffic(baseline):
    """The dataset is failure-weighted on purpose, so its overall escalation
    rate is a property of the dataset. Both are reported; only one is gated."""
    traffic = baseline["traffic"]
    assert traffic["escalation_rate_all"] > traffic["escalation_rate_representative"]
    assert "not a traffic estimate" in traffic["escalation_rate_all_note"]
    gated = [g for g in baseline["gates"] if "escalation" in g["name"]]
    assert len(gated) == 1
    assert "representative" in gated[0]["name"]


def test_representative_mix_contains_a_real_expected_escalation(baseline):
    dataset = load_dataset()
    representative_ids = {
        case["case_id"] for case in dataset["cases"] if "representative" in case["tags"]
    }
    assert representative_ids == {"GA-001", "GA-002", "GA-003", "MR-001", "RO-002"}
    traffic = baseline["traffic"]
    assert traffic["representative_turns"] == 5
    assert traffic["escalations_representative"] == 1
    assert traffic["escalation_rate_representative"] == 0.2


def test_representative_gate_turns_red_if_one_healthy_case_escalates():
    from dataclasses import replace

    dataset, results, distribution = run_suite()
    mutated = []
    for result in results:
        if result.case_id == "GA-001":
            result = replace(result, metrics={**result.metrics, "escalated": True})
        mutated.append(result)

    report = build_report(dataset, mutated, distribution)
    gate = next(g for g in report["gates"] if "representative" in g["name"])
    assert gate["passed"] is False
    assert gate["actual"] == "40% (2/5)"
