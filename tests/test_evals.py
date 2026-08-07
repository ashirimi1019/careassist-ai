"""M7 — the eval suite's own tests.

An eval suite that has never been observed to fail is not evidence of
anything: it might assert nothing, or assert only tautologies. So the bulk of
this file is *mutation testing of the harness itself*. Each test breaks one
deliberately-chosen production behavior, runs the whole suite, and asserts
both that the suite goes red and that the SPECIFIC cases owning that behavior
are the ones that failed. A mutation that turned everything red would be a
weaker result, not a stronger one — it would suggest the cases are coupled.

The five mutations map one-to-one onto the five measurement groups:

| Mutation                            | Group broken        | Expected failures |
|-------------------------------------|---------------------|-------------------|
| coverage window 24 -> 25 months     | deterministic_tools | WM-001/002/004    |
| grounding gate always passes        | generation/refusal  | MR-002, MR-003    |
| router always ships                 | routing             | RO-002, RO-003    |
| approval MAC always verifies        | policy_security     | AP-002            |
| cosine ranking inverted             | retrieval           | RT-001, RT-002    |
"""

import hashlib
import json
from pathlib import Path

import pytest

from app import grounding, guards, retrieval as retrieval_module, router
from app.tools import warranty
from evals import fakes
from evals.graders import GRADERS
from evals.report import build_report
from evals.runner import CASES_PATH, load_dataset, run_suite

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
        for raw in draft.citations:
            chunk_id, quote = raw.split("::", 1)
            chunk = next((c for c in retrieved if c.chunk_id == chunk_id), None)
            if chunk is not None:
                citations.append(
                    Citation(
                        doc_id=chunk.doc_id,
                        heading=chunk.heading,
                        chunk_id=chunk.chunk_id,
                        quote=quote,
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


def test_router_that_never_escalates_is_caught(monkeypatch):
    """Make the escalation rule a no-op. Deterministic routing must go red."""
    monkeypatch.setattr(router, "decide", lambda **kwargs: router.Decision(action="ship"))
    report, _ = run()
    assert report["suite_passed"] is False
    assert {"RO-002", "RO-003"} <= failed_ids(report)
    assert report["by_measurement_group"]["routing"]["pass_rate"] < 0.90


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


def test_saved_baseline_matches_a_fresh_run():
    """The committed baseline artifact is not stale relative to the code."""
    saved = json.loads((REPO_ROOT / "evals" / "baseline.json").read_text(encoding="utf-8"))
    fresh, _ = run()
    assert saved["overall"] == fresh["overall"]
    assert saved["by_category"] == fresh["by_category"]
    assert saved["failed_case_ids"] == fresh["failed_case_ids"]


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
