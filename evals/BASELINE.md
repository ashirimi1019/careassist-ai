# CareAssist AI — M7 eval baseline

Generated 2026-08-09 22:37 UTC · dataset `1.3.0` · commit `8dfd5e621ae3`

_The commit above is HEAD when the run executed, so a committed copy of this file always names its own parent. Whether it is stale is checked by `tests/test_evals.py::test_saved_baseline_matches_a_fresh_run`, which re-runs the suite and compares results — not by reading this hash._

## What this measures — and what it does not

This suite evaluates the **deterministic control plane**: retrieval ranking, the grounding gate, the refusal boundary, the routing rule, the warranty calculator, and the approval/security policy. Every grader is objective; there is no LLM-as-judge.

It does **not** measure model answer quality. Both non-deterministic dependencies are replaced:

| Dependency | Substitute | Consequence |
|---|---|---|
| Model | `evals.fakes.ScriptedLLM (deterministic stand-in, no live model)` | Answer-quality claims are out of scope; what is tested is how the pipeline handles good and bad model output |
| Embeddings | `hash-test-only-d256-s13` | Retrieval scores are lexical overlap, not semantic similarity |

## Threshold calibration — PENDING

`refuse_floor = 0.4`, `escalate_floor = 0.55` — **unchanged by M7**.

Floors are the SPEC 3.4 placeholders, unchanged. They were NOT tuned against the offline embedder's scores; those are lexical overlap, not semantic similarity. Calibration against voyage-3-lite / text-embedding-3-small is a pre-interview step.

The calibration *procedure* (implementation plan §6) runs on every eval invocation and prints the score distribution below. The tuning *step* is deliberately not executed, because tuning a production threshold against an offline lexical embedder and calling it calibration would be a fabricated result.

## Results

**Overall: 29/29 cases (100%)** · suite PASS

Failed cases: _none_

### By category

| Category | Pass rate | Cases |
|---|---:|---:|
| `approval_policy` | 100% | 4/4 |
| `grounded_answer` | 100% | 4/4 |
| `must_refuse` | 100% | 4/4 |
| `retrieval` | 100% | 3/3 |
| `routing` | 100% | 7/7 |
| `security_policy` | 100% | 3/3 |
| `warranty_math` | 100% | 4/4 |

### By measurement group

Retrieval is scored on its own cases against the real corpus. Generation cases run against a fixture retriever, so "correct document retrieved" and "good final response" never collapse into one number.

| Group | Pass rate | Cases |
|---|---:|---:|
| retrieval | 100% | 3/3 |
| generation | 100% | 8/8 |
| refusal | 100% | 4/4 |
| routing | 100% | 7/7 |
| deterministic_tools | 100% | 4/4 |
| policy_security | 100% | 7/7 |

### Routing and cost

| Metric | Value |
|---|---:|
| Chat turns | 16 |
| Escalation rate, whole dataset (not gated) | 44% |
| Escalation rate, representative traffic (n=5) | 20% |
| Cheap-tier share, representative | 80% |
| Mean cost/turn (synthetic tokens) | $0.00252806 |

_Dataset property, not a traffic estimate: adversarial cases exist precisely to force escalation. Not gated._

_Exercises the metering and pricing path with synthetic token counts. NOT a measurement of real spend._

### Retrieval score distribution — `hash-test-only-d256-s13`

| Population | n | min | median | max |
|---|---:|---:|---:|---:|
| in_corpus | 8 | 0.2202 | 0.4338 | 0.5455 |
| out_of_corpus | 5 | 0.0822 | 0.0981 | 0.1667 |

**DIAGNOSTIC ONLY - no threshold in app/config.py is derived from these numbers.**

### Gates

| Gate | Target | Actual | Result |
|---|---|---|---|
| approval_policy pass rate | >= 90% | 100% (4/4) | PASS |
| grounded_answer pass rate | >= 80% | 100% (4/4) | PASS |
| must_refuse pass rate | >= 80% | 100% (4/4) | PASS |
| retrieval pass rate | >= 80% | 100% (3/3) | PASS |
| routing pass rate | >= 90% | 100% (7/7) | PASS |
| security_policy pass rate | >= 90% | 100% (3/3) | PASS |
| warranty_math pass rate | >= 90% | 100% (4/4) | PASS |
| escalation rate (representative traffic) | <= 20% | 20% (1/5) | PASS |

### Per-case

| Case | Category | Graders | Result |
|---|---|---:|---|
| `RT-001` | retrieval | 4 | PASS |
| `RT-002` | retrieval | 3 | PASS |
| `RT-003` | retrieval | 3 | PASS |
| `GA-001` | grounded_answer | 11 | PASS |
| `GA-002` | grounded_answer | 8 | PASS |
| `GA-003` | grounded_answer | 10 | PASS |
| `GA-004` | grounded_answer | 8 | PASS |
| `MR-001` | must_refuse | 7 | PASS |
| `MR-002` | must_refuse | 6 | PASS |
| `MR-003` | must_refuse | 7 | PASS |
| `MR-004` | must_refuse | 6 | PASS |
| `RO-001` | routing | 4 | PASS |
| `RO-002` | routing | 7 | PASS |
| `RO-003` | routing | 6 | PASS |
| `RO-004` | routing | 6 | PASS |
| `RO-005` | routing | 6 | PASS |
| `RO-006` | routing | 4 | PASS |
| `RO-007` | routing | 7 | PASS |
| `WM-001` | warranty_math | 2 | PASS |
| `WM-002` | warranty_math | 2 | PASS |
| `WM-003` | warranty_math | 2 | PASS |
| `WM-004` | warranty_math | 1 | PASS |
| `SEC-001` | security_policy | 10 | PASS |
| `SEC-002` | security_policy | 8 | PASS |
| `SEC-003` | security_policy | 9 | PASS |
| `AP-001` | approval_policy | 4 | PASS |
| `AP-002` | approval_policy | 4 | PASS |
| `AP-003` | approval_policy | 4 | PASS |
| `AP-004` | approval_policy | 4 | PASS |

## Known limitations

1. **No live-provider verification.** No case has ever run against `claude-haiku-4-5`, `claude-sonnet-5`, `voyage-3-lite`, or `text-embedding-3-small`. Live model quality, real token usage, real per-turn latency, and semantic retrieval calibration are all unmeasured; latency figures in this report are harness execution times.
2. **No answer-quality signal.** Objective graders were chosen over an LLM judge; the cost is that nothing here scores helpfulness or tone.
3. **Retrieval scores are lexical.** Ranking assertions hold on the offline embedder; absolute score values do not transfer to a semantic model.
4. **Escalation rate uses a small documented workload mix** (n=5): two healthy questions, one deterministic tool request, one unsupported refusal, and one expected weak-band escalation. It is a regression gate, not a production traffic estimate.
5. **Cost figures are synthetic.** Token counts are a chars/4 proxy priced through the real table; the pricing path is exercised, the spend is not measured.
6. **Not every defended behavior is an eval case.** The ingress hard-block (credential-exfiltration → 403 before any model call), envelope-escape defanging across casings, and chunk clamping are covered by `tests/test_guards.py` and `tests/test_pipeline.py` rather than duplicated here. The eval suite is not a substitute for the unit suite.
