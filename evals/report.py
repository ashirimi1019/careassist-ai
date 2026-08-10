"""Baseline report: aggregation, gates, and rendering.

Two design rules here, both aimed at not shipping a misleading number:

1. **Nothing measured on a fake is reported without its label.** Cost carries
   `_synthetic`, retrieval scores carry the embedder name and a `PENDING`
   calibration status, and the model provider is named on every artifact.

2. **The escalation-rate gate is evaluated on the representative subset only.**
   This suite is deliberately failure-weighted — roughly half the chat cases
   exist to force an escalation — so its overall escalation rate is a property
   of the dataset, not of production traffic. Both figures are reported; only
   the representative one is gated, and its `n` is printed so nobody
   over-reads a small sample.
"""

import json
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import settings
from evals.runner import CaseResult

# Cases tagged `representative` are a documented five-archetype workload mix:
# two healthy equipment questions, one deterministic tool request, one
# unsupported/refusal request, and one weak-band request where escalation is
# genuinely expected. Numerator = escalated representative chat turns;
# denominator = all representative chat turns. At the 1/5 expected baseline,
# the 20% ceiling permits the intended weak request and turns red if even one
# additional healthy/easy turn escalates.
REPRESENTATIVE_TAG = "representative"

# SPEC §8 acceptance gates, plus the categories M7 added.
CATEGORY_GATES: dict[str, float] = {
    "retrieval": 0.80,
    "grounded_answer": 0.80,
    "must_refuse": 0.80,
    "routing": 0.90,
    "warranty_math": 0.90,
    "security_policy": 0.90,
    "approval_policy": 0.90,
}

MAX_REPRESENTATIVE_ESCALATION_RATE = 0.20

# Reported measurement groups. Retrieval is deliberately its own group and is
# never folded into a generation score (M7 requirement 5).
GROUPS: dict[str, tuple[str, ...]] = {
    "retrieval": ("retrieval",),
    "generation": ("grounded_answer", "must_refuse"),
    "refusal": ("must_refuse",),
    "routing": ("routing",),
    "deterministic_tools": ("warranty_math",),
    "policy_security": ("security_policy", "approval_policy"),
}


@dataclass(frozen=True)
class Gate:
    name: str
    target: str
    actual: str
    passed: bool


def _rate(passed: int, total: int) -> float:
    return round(passed / total, 4) if total else 0.0


def _tally(results: list[CaseResult]) -> dict[str, Any]:
    passed = sum(1 for r in results if r.passed)
    return {"n": len(results), "passed": passed, "pass_rate": _rate(passed, len(results))}


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_report(
    dataset: dict[str, Any],
    results: list[CaseResult],
    distribution: dict[str, Any],
) -> dict[str, Any]:
    by_category: dict[str, list[CaseResult]] = {}
    for r in results:
        by_category.setdefault(r.category, []).append(r)

    chat = [r for r in results if r.kind == "chat"]
    representative = [r for r in chat if REPRESENTATIVE_TAG in r.tags]
    escalated_all = [r for r in chat if r.metrics.get("escalated")]
    escalated_rep = [r for r in representative if r.metrics.get("escalated")]
    cheap_rep = [
        r for r in representative if r.metrics.get("model") == settings.cheap_model
    ]

    categories = {cat: _tally(rs) for cat, rs in sorted(by_category.items())}
    groups = {
        name: _tally([r for r in results if r.category in cats])
        for name, cats in GROUPS.items()
    }

    gates: list[Gate] = []
    for category, target in sorted(CATEGORY_GATES.items()):
        stats = categories.get(category)
        if stats is None:
            continue
        gates.append(
            Gate(
                name=f"{category} pass rate",
                target=f">= {target:.0%}",
                actual=f"{stats['pass_rate']:.0%} ({stats['passed']}/{stats['n']})",
                passed=stats["pass_rate"] >= target,
            )
        )
    rep_rate = _rate(len(escalated_rep), len(representative))
    gates.append(
        Gate(
            name="escalation rate (representative traffic)",
            target=f"<= {MAX_REPRESENTATIVE_ESCALATION_RATE:.0%}",
            actual=f"{rep_rate:.0%} ({len(escalated_rep)}/{len(representative)})",
            passed=rep_rate <= MAX_REPRESENTATIVE_ESCALATION_RATE,
        )
    )

    failed = [r for r in results if not r.passed]

    return {
        "dataset_version": dataset["dataset_version"],
        "milestone": dataset.get("milestone", "M7"),
        "git_commit": _git_commit(),
        # HEAD at run time, which is by construction the commit BEFORE the one
        # that stores this file. A committed artifact cannot name its own
        # commit; the field is a provenance pointer, not a freshness check.
        # Freshness is `tests/test_evals.py::test_saved_baseline_matches_a_fresh_run`.
        "git_commit_note": "HEAD when the run executed; the commit storing this artifact is its child",
        # Deliberately timestamp-free so two runs at the same commit produce a
        # byte-identical file — reproducibility is testable, not asserted.
        "provenance": {
            "llm_provider": "evals.fakes.ScriptedLLM (deterministic stand-in, no live model)",
            "embedding_provider": distribution.get("provider", "unknown"),
            "token_accounting": "chars/4 proxy, not a tokenizer",
            "cost_basis": "synthetic token counts through the real price table",
        },
        "thresholds": {
            "refuse_floor": settings.refuse_floor,
            "escalate_floor": settings.escalate_floor,
            "calibration_status": "PENDING_LIVE_PROVIDER",
            "calibration_note": (
                "Floors are the SPEC 3.4 placeholders, unchanged. They were NOT "
                "tuned against the offline embedder's scores; those are lexical "
                "overlap, not semantic similarity. Calibration against "
                "voyage-3-lite / text-embedding-3-small is a pre-interview step."
            ),
        },
        "overall": _tally(results),
        "by_category": categories,
        "by_measurement_group": groups,
        "failed_case_ids": [r.case_id for r in failed],
        "failures": [
            {"case_id": r.case_id, "category": r.category, "grader": g.grader, "detail": g.detail}
            for r in failed
            for g in r.failures
        ],
        "traffic": {
            "chat_turns": len(chat),
            "escalations_all": len(escalated_all),
            "escalation_rate_all": _rate(len(escalated_all), len(chat)),
            "escalation_rate_all_note": (
                "Dataset property, not a traffic estimate: adversarial cases exist "
                "precisely to force escalation. Not gated."
            ),
            "representative_turns": len(representative),
            "escalations_representative": len(escalated_rep),
            "escalation_rate_representative": rep_rate,
            "cheap_tier_share_representative": _rate(len(cheap_rep), len(representative)),
        },
        "cost_synthetic": _cost_block(chat),
        "retrieval_score_distribution": {
            **{k: v for k, v in distribution.items() if k != "provider"},
            "provider": distribution.get("provider", "unknown"),
            "usage": "DIAGNOSTIC ONLY - no threshold in app/config.py is derived from these numbers",
        },
        "gates": [
            {"name": g.name, "target": g.target, "actual": g.actual, "passed": g.passed}
            for g in gates
        ],
        "gates_passed": all(g.passed for g in gates),
        "suite_passed": not failed and all(g.passed for g in gates),
    }


def _cost_block(chat: list[CaseResult]) -> dict[str, Any]:
    costs = [r.metrics.get("cost_usd_estimated_synthetic", 0.0) for r in chat]
    tokens = [
        r.metrics.get("input_tokens", 0) + r.metrics.get("output_tokens", 0) for r in chat
    ]
    return {
        "note": (
            "Exercises the metering and pricing path with synthetic token counts. "
            "NOT a measurement of real spend."
        ),
        "mean_cost_usd_estimated_synthetic": round(statistics.mean(costs), 8) if costs else 0.0,
        "max_cost_usd_estimated_synthetic": round(max(costs), 8) if costs else 0.0,
        "mean_tokens_synthetic": round(statistics.mean(tokens), 1) if tokens else 0.0,
    }


# --- rendering --------------------------------------------------------------


def _bar(rate: float) -> str:
    filled = round(rate * 10)
    return "#" * filled + "." * (10 - filled)


def render_console(report: dict[str, Any], results: list[CaseResult]) -> str:
    lines: list[str] = []
    add = lines.append

    add("=" * 78)
    add(f"CareAssist AI - M7 eval baseline (dataset {report['dataset_version']})")
    add("=" * 78)
    prov = report["provenance"]
    add(f"  model provider   : {prov['llm_provider']}")
    add(f"  embedding provider: {prov['embedding_provider']}")
    add(
        f"  thresholds       : refuse_floor={report['thresholds']['refuse_floor']} "
        f"escalate_floor={report['thresholds']['escalate_floor']} "
        f"[{report['thresholds']['calibration_status']}]"
    )
    add("")

    add("PER-CASE")
    add("-" * 78)
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        add(f"  [{mark}] {r.case_id:<8} {r.category:<18} {len(r.grades)} graders  {r.duration_ms:6.1f} ms")
        for g in r.failures:
            add(f"         -> {g.grader}: {g.detail}")
    add("")

    add("PASS RATE BY CATEGORY")
    add("-" * 78)
    for category, stats in report["by_category"].items():
        add(
            f"  {category:<20} {_bar(stats['pass_rate'])} "
            f"{stats['pass_rate']:>6.0%}  ({stats['passed']}/{stats['n']})"
        )
    add("")

    add("MEASUREMENT GROUPS (retrieval scored separately from generation)")
    add("-" * 78)
    for name, stats in report["by_measurement_group"].items():
        add(
            f"  {name:<20} {_bar(stats['pass_rate'])} "
            f"{stats['pass_rate']:>6.0%}  ({stats['passed']}/{stats['n']})"
        )
    add("")

    t = report["traffic"]
    add("ROUTING / COST (synthetic tokens - not a spend measurement)")
    add("-" * 78)
    add(f"  chat turns                      : {t['chat_turns']}")
    add(f"  escalation rate, whole dataset  : {t['escalation_rate_all']:.0%}  (not gated - see note)")
    add(
        f"  escalation rate, representative : {t['escalation_rate_representative']:.0%}  "
        f"(n={t['representative_turns']})"
    )
    add(f"  cheap-tier share, representative: {t['cheap_tier_share_representative']:.0%}")
    add(f"  mean cost/turn (synthetic)      : ${report['cost_synthetic']['mean_cost_usd_estimated_synthetic']:.8f}")
    add(f"  p50 harness case latency        : {_p50(results):.1f} ms  (suite execution, NOT model latency)")
    add("")

    dist = report["retrieval_score_distribution"]
    add(f"RETRIEVAL SCORE DISTRIBUTION - provider: {dist['provider']}")
    add("-" * 78)
    for label in ("in_corpus", "out_of_corpus"):
        if label in dist:
            d = dist[label]
            add(f"  {label:<14} n={d['n']:<3} min={d['min']:<8} median={d['median']:<8} max={d['max']}")
    add(f"  {dist['usage']}")
    add(f"  {report['thresholds']['calibration_note']}")
    add("")

    add("GATES")
    add("-" * 78)
    for g in report["gates"]:
        add(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['name']:<44} {g['actual']:<18} target {g['target']}")
    add("")

    o = report["overall"]
    add("-" * 78)
    add(f"  OVERALL {o['passed']}/{o['n']} cases ({o['pass_rate']:.0%})")
    if report["failed_case_ids"]:
        add(f"  FAILED CASES: {', '.join(report['failed_case_ids'])}")
    else:
        add("  FAILED CASES: none")
    add(f"  SUITE: {'PASS' if report['suite_passed'] else 'FAIL'}")
    add("=" * 78)
    return "\n".join(lines)


def _p50(results: list[CaseResult]) -> float:
    return statistics.median([r.duration_ms for r in results]) if results else 0.0


def render_markdown(report: dict[str, Any], results: list[CaseResult], generated_at: str) -> str:
    o = report["overall"]
    lines: list[str] = []
    add = lines.append

    add("# CareAssist AI — M7 eval baseline")
    add("")
    add(f"Generated {generated_at} · dataset `{report['dataset_version']}` · commit `{report['git_commit'][:12]}`")
    add("")
    add(
        "_The commit above is HEAD when the run executed, so a committed copy of this "
        "file always names its own parent. Whether it is stale is checked by "
        "`tests/test_evals.py::test_saved_baseline_matches_a_fresh_run`, which re-runs "
        "the suite and compares results — not by reading this hash._"
    )
    add("")
    add("## What this measures — and what it does not")
    add("")
    add(
        "This suite evaluates the **deterministic control plane**: retrieval ranking, "
        "the grounding gate, the refusal boundary, the routing rule, the warranty "
        "calculator, and the approval/security policy. Every grader is objective; "
        "there is no LLM-as-judge."
    )
    add("")
    add("It does **not** measure model answer quality. Both non-deterministic dependencies are replaced:")
    add("")
    add("| Dependency | Substitute | Consequence |")
    add("|---|---|---|")
    add(
        f"| Model | `{report['provenance']['llm_provider']}` | Answer-quality claims are out of scope; "
        "what is tested is how the pipeline handles good and bad model output |"
    )
    add(
        f"| Embeddings | `{report['provenance']['embedding_provider']}` | Retrieval scores are lexical overlap, "
        "not semantic similarity |"
    )
    add("")
    add("## Threshold calibration — PENDING")
    add("")
    add(
        f"`refuse_floor = {report['thresholds']['refuse_floor']}`, "
        f"`escalate_floor = {report['thresholds']['escalate_floor']}` — "
        "**unchanged by M7**."
    )
    add("")
    add(report["thresholds"]["calibration_note"])
    add("")
    add(
        "The calibration *procedure* (implementation plan §6) runs on every eval "
        "invocation and prints the score distribution below. The tuning *step* is "
        "deliberately not executed, because tuning a production threshold against "
        "an offline lexical embedder and calling it calibration would be a "
        "fabricated result."
    )
    add("")
    add("## Results")
    add("")
    add(f"**Overall: {o['passed']}/{o['n']} cases ({o['pass_rate']:.0%})** · "
        f"suite {'PASS' if report['suite_passed'] else 'FAIL'}")
    add("")
    add(f"Failed cases: {', '.join(report['failed_case_ids']) if report['failed_case_ids'] else '_none_'}")
    add("")
    add("### By category")
    add("")
    add("| Category | Pass rate | Cases |")
    add("|---|---:|---:|")
    for category, stats in report["by_category"].items():
        add(f"| `{category}` | {stats['pass_rate']:.0%} | {stats['passed']}/{stats['n']} |")
    add("")
    add("### By measurement group")
    add("")
    add("Retrieval is scored on its own cases against the real corpus. Generation cases run "
        "against a fixture retriever, so \"correct document retrieved\" and \"good final "
        "response\" never collapse into one number.")
    add("")
    add("| Group | Pass rate | Cases |")
    add("|---|---:|---:|")
    for name, stats in report["by_measurement_group"].items():
        add(f"| {name} | {stats['pass_rate']:.0%} | {stats['passed']}/{stats['n']} |")
    add("")
    t = report["traffic"]
    add("### Routing and cost")
    add("")
    add("| Metric | Value |")
    add("|---|---:|")
    add(f"| Chat turns | {t['chat_turns']} |")
    add(f"| Escalation rate, whole dataset (not gated) | {t['escalation_rate_all']:.0%} |")
    add(f"| Escalation rate, representative traffic (n={t['representative_turns']}) | {t['escalation_rate_representative']:.0%} |")
    add(f"| Cheap-tier share, representative | {t['cheap_tier_share_representative']:.0%} |")
    add(f"| Mean cost/turn (synthetic tokens) | ${report['cost_synthetic']['mean_cost_usd_estimated_synthetic']:.8f} |")
    add("")
    add(f"_{t['escalation_rate_all_note']}_")
    add("")
    add(f"_{report['cost_synthetic']['note']}_")
    add("")
    dist = report["retrieval_score_distribution"]
    add(f"### Retrieval score distribution — `{dist['provider']}`")
    add("")
    add("| Population | n | min | median | max |")
    add("|---|---:|---:|---:|---:|")
    for label in ("in_corpus", "out_of_corpus"):
        if label in dist:
            d = dist[label]
            add(f"| {label} | {d['n']} | {d['min']} | {d['median']} | {d['max']} |")
    add("")
    add(f"**{dist['usage']}.**")
    add("")
    add("### Gates")
    add("")
    add("| Gate | Target | Actual | Result |")
    add("|---|---|---|---|")
    for g in report["gates"]:
        add(f"| {g['name']} | {g['target']} | {g['actual']} | {'PASS' if g['passed'] else 'FAIL'} |")
    add("")
    add("### Per-case")
    add("")
    add("| Case | Category | Graders | Result |")
    add("|---|---|---:|---|")
    for r in results:
        add(f"| `{r.case_id}` | {r.category} | {len(r.grades)} | {'PASS' if r.passed else 'FAIL'} |")
    add("")
    if report["failures"]:
        add("### Failing graders")
        add("")
        for f in report["failures"]:
            add(f"- `{f['case_id']}` / `{f['grader']}` — {f['detail']}")
        add("")
    add("## Known limitations")
    add("")
    add("1. **No live-provider verification.** No case has ever run against `claude-haiku-4-5`, "
        "`claude-sonnet-5`, `voyage-3-lite`, or `text-embedding-3-small`. Live model quality, "
        "real token usage, real per-turn latency, and semantic retrieval calibration are all "
        "unmeasured; latency figures in this report are harness execution times.")
    add("2. **No answer-quality signal.** Objective graders were chosen over an LLM judge; the "
        "cost is that nothing here scores helpfulness or tone.")
    add("3. **Retrieval scores are lexical.** Ranking assertions hold on the offline embedder; "
        "absolute score values do not transfer to a semantic model.")
    add("4. **Escalation rate uses a small documented workload mix** "
        f"(n={t['representative_turns']}): two healthy questions, one deterministic tool "
        "request, one unsupported refusal, and one expected weak-band escalation. It is a "
        "regression gate, not a production traffic estimate.")
    add("5. **Cost figures are synthetic.** Token counts are a chars/4 proxy priced through the "
        "real table; the pricing path is exercised, the spend is not measured.")
    add("6. **Not every defended behavior is an eval case.** The ingress hard-block "
        "(credential-exfiltration → 403 before any model call), envelope-escape defanging "
        "across casings, and chunk clamping are covered by `tests/test_guards.py` and "
        "`tests/test_pipeline.py` rather than duplicated here. The eval suite is not a "
        "substitute for the unit suite.")
    return "\n".join(lines)


def save(report: dict[str, Any], json_path: Path, markdown: str, markdown_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(markdown + "\n", encoding="utf-8")
