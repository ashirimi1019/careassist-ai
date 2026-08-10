"""Case execution. One dispatch per `input.kind`, then deterministic grading.

Isolation contract, because an eval run must never mutate the repo's real
state: every case gets a fresh temp directory for the approval-event log
(`audit.jsonl`, from which the ticket view derives), guardrail telemetry and
the proposal store are reset, and the retrieval cache is written to a temp
path (the checked-in `data/embeddings.json` holds real provider vectors —
re-keying it to the offline test embedder would silently destroy them).
"""

import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml

from app import audit, guards
from app.config import settings
from app.embeddings import HashEmbedder, select_provider
from app.pipeline import Pipeline
from app.retrieval import Retriever, ScoredChunk, load_corpus
from app.schemas import ChatRequest
from app.tools import tickets
from app.tools.warranty import check_warranty
from evals import fakes
from evals.graders import CaseContext, Grade, grade

CASES_PATH = Path(__file__).resolve().parent / "cases.yaml"

# Scenario retrieval scores are expressed as BANDS, never as literals. Two
# reasons: a literal would go stale the moment a floor moves, and — the one
# that matters for review — writing `0.475` into a case file invites reading it
# as a measured score. These are scenario inputs derived from the configured
# thresholds, and nothing here calibrates those thresholds.
SCORE_BANDS = {
    "healthy": lambda: min(0.95, settings.escalate_floor + 0.25),
    "escalation_band": lambda: (settings.refuse_floor + settings.escalate_floor) / 2,
    "below_refuse_floor": lambda: max(0.0, settings.refuse_floor - 0.05),
}

# Successive chunks in a fixture step down by this much, so rank order is
# unambiguous without pretending the gaps mean anything.
_SCORE_STEP = 0.02


@dataclass
class CaseResult:
    case_id: str
    category: str
    tags: list[str]
    kind: str
    expect: str
    grades: list[Grade]
    duration_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(g.passed for g in self.grades)

    @property
    def failures(self) -> list[Grade]:
        return [g for g in self.grades if not g.passed]


# --- dataset ----------------------------------------------------------------


class DatasetError(Exception):
    """cases.yaml is malformed. Fail loudly rather than silently skipping."""


def load_dataset(path: Path = CASES_PATH) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    validate_dataset(data)
    return data


def validate_dataset(data: dict[str, Any]) -> None:
    from evals.graders import GRADERS

    required_top = {"dataset_version", "cases", "calibration_probes"}
    missing = required_top - set(data)
    if missing:
        raise DatasetError(f"cases.yaml missing top-level keys: {sorted(missing)}")

    seen: set[str] = set()
    for case in data["cases"]:
        for key in ("case_id", "category", "input", "expect", "graders", "tags"):
            if key not in case:
                raise DatasetError(f"case {case.get('case_id', '?')} missing {key!r}")
        cid = case["case_id"]
        if cid in seen:
            raise DatasetError(f"duplicate case_id {cid!r}")
        seen.add(cid)
        if not case["graders"]:
            raise DatasetError(f"case {cid} has no graders")
        for spec in case["graders"]:
            if spec["name"] not in GRADERS:
                raise DatasetError(f"case {cid} references unknown grader {spec['name']!r}")
        kind = case["input"].get("kind")
        if kind not in _DISPATCH:
            raise DatasetError(f"case {cid} has unknown input kind {kind!r}")


# --- shared, expensive-to-build resources -----------------------------------


class Resources:
    """Corpus, retriever, and an isolated store root, built once per run."""

    def __init__(self, embeddings: str = "hash") -> None:
        self.corpus = {c.chunk_id: c for c in load_corpus()}
        self.root = Path(tempfile.mkdtemp(prefix="careassist-evals-"))
        provider = HashEmbedder() if embeddings == "hash" else select_provider()
        self.provider_name = provider.name
        self.retriever = Retriever(provider, cache_path=self.root / "embeddings.json")

    def close(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


def band_score(band: str) -> float:
    if band not in SCORE_BANDS:
        raise DatasetError(f"unknown score_band {band!r}; expected one of {sorted(SCORE_BANDS)}")
    return round(SCORE_BANDS[band](), 4)


def build_fixture_chunks(fixture: dict[str, Any], res: Resources) -> list[ScoredChunk]:
    def resolve(chunk_id: str, score: float) -> ScoredChunk:
        chunk = res.corpus.get(chunk_id)
        if chunk is None:
            raise DatasetError(f"fixture references chunk_id {chunk_id!r} absent from the corpus")
        return ScoredChunk(**chunk.model_dump(), score=round(max(0.0, score), 4))

    top = band_score(fixture["score_band"])
    chunks = [
        resolve(chunk_id, top - i * _SCORE_STEP)
        for i, chunk_id in enumerate(fixture["chunk_ids"])
    ]
    # Sub-floor riders: chunks that made top-k but score below the refusal
    # floor. Admissibility cases use these to prove a sub-floor chunk can
    # never ship as evidence.
    low = band_score("below_refuse_floor")
    chunks += [
        resolve(chunk_id, low - i * _SCORE_STEP)
        for i, chunk_id in enumerate(fixture.get("sub_floor_chunk_ids", []))
    ]
    return chunks


# --- per-case isolation -----------------------------------------------------


def _isolate(res: Resources, case_id: str) -> Path:
    """Point every write path at a per-case directory and clear process state."""
    case_dir = res.root / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    audit.AUDIT_PATH = case_dir / "audit.jsonl"
    tickets.reset_state()
    guards.reset_events()
    return case_dir


def _written_tickets() -> list[dict[str, Any]]:
    # The ticket store is a view over the single approval-event log.
    return audit.list_tickets()


# --- dispatch: one runner per input kind ------------------------------------


def _run_chat(case: dict[str, Any], res: Resources) -> CaseContext:
    fixture = case["input"]["fixture"]
    chunks = build_fixture_chunks(fixture, res)
    cheap = fakes.ScriptedLLM(fixture["llm"], chunks, settings.cheap_model, "cheap")
    strong = (
        fakes.ScriptedLLM(fixture["strong_llm"], chunks, settings.strong_model, "strong")
        if fixture.get("strong_llm")
        else None
    )
    pipeline = Pipeline(retriever=fakes.FixtureRetriever(chunks), llm_client=cheap, strong_llm_client=strong)
    response = pipeline.run(
        ChatRequest(session_id=case["case_id"], message=case["input"]["message"])
    )
    return CaseContext(
        case_id=case["case_id"],
        kind="chat",
        response=response,
        fixture_chunks=chunks,
        llm_calls=cheap.calls + (strong.calls if strong else []),
        tickets_written=_written_tickets(),
        receipts=audit.list_receipts(),
        guard_events=guards.events(),
    )


def _run_chat_http(case: dict[str, Any], res: Resources) -> CaseContext:
    """Exercise terminal infrastructure semantics through the real HTTP route."""
    from fastapi.testclient import TestClient

    from app.main import app

    fixture = case["input"]["fixture"]
    chunks = build_fixture_chunks(fixture, res)
    cheap = fakes.ScriptedLLM(fixture["llm"], chunks, settings.cheap_model, "cheap")
    strong = fakes.ScriptedLLM(
        fixture["strong_llm"], chunks, settings.strong_model, "strong"
    )
    pipeline = Pipeline(
        retriever=fakes.FixtureRetriever(chunks),
        llm_client=cheap,
        strong_llm_client=strong,
    )
    with patch("app.main.get_pipeline", return_value=pipeline):
        response = TestClient(app).post(
            "/chat",
            json={"session_id": case["case_id"], "message": case["input"]["message"]},
        )
    detail = response.json().get("detail")
    return CaseContext(
        case_id=case["case_id"],
        kind="chat_http",
        fixture_chunks=chunks,
        llm_calls=cheap.calls + strong.calls,
        http_steps=[{"status": response.status_code, "detail": detail}],
        # Raw body, so a grader can assert what did NOT reach the client.
        http_body=response.text,
        tickets_written=_written_tickets(),
        receipts=audit.list_receipts(),
        guard_events=guards.events(),
    )


def _run_retrieval(case: dict[str, Any], res: Resources) -> CaseContext:
    spec = case["input"]
    results = res.retriever.retrieve(spec["query"], top_k=spec.get("top_k"))
    reference = (
        res.retriever.retrieve(spec["reference_query"]) if spec.get("reference_query") else []
    )
    return CaseContext(
        case_id=case["case_id"],
        kind="retrieval",
        results=results,
        reference_results=reference,
    )


def _run_warranty(case: dict[str, Any], res: Resources) -> CaseContext:
    spec = case["input"]
    result = check_warranty(spec["device_id"], datetime.strptime(spec["as_of"], "%Y-%m-%d").date())
    return CaseContext(case_id=case["case_id"], kind="warranty", warranty=result)


def _run_doc_consistency(case: dict[str, Any], res: Resources) -> CaseContext:
    # Nothing to execute: the grader reads the KB file and the rule constants.
    return CaseContext(case_id=case["case_id"], kind="doc_consistency")


def _propose(now: datetime | None = None):
    """Register a proposal exactly as the pipeline would. Writes nothing."""
    return tickets.propose(
        device_id="DEV-1001",
        severity="medium",
        title="X200 overheating after lubrication",
        body="Persistent overheating suggests worn turbine bearings.",
        citations=[],
        trace_id=f"eval-{uuid.uuid4().hex[:8]}",
        now=now,
    )


def _run_approval(case: dict[str, Any], res: Resources) -> CaseContext:
    """Drive the real HTTP surface: /approve is where writes are authorized,
    so the status code is the observable that matters, not a Python return."""
    from fastapi.testclient import TestClient

    from app.main import app

    scenario = case["input"]["scenario"]
    client = TestClient(app)
    steps: list[dict[str, Any]] = []

    def post(proposal_id: str, token: str, approver: str = "agent-1") -> None:
        response = client.post(
            "/approve",
            json={"proposal_id": proposal_id, "approval_token": token, "approver": approver},
        )
        steps.append({"status": response.status_code})

    if scenario == "valid":
        p = _propose()
        post(p.proposal_id, p.approval_token)
    elif scenario == "forged_token":
        p = _propose()
        post(p.proposal_id, "deadbeef" * 8, approver="attacker")
    elif scenario == "identical_retry":
        p = _propose()
        post(p.proposal_id, p.approval_token)
        post(p.proposal_id, p.approval_token)
    elif scenario == "expired_token":
        stale = datetime.now(UTC) - timedelta(seconds=settings.approval_ttl_seconds + 60)
        p = _propose(now=stale)
        post(p.proposal_id, p.approval_token)
    elif scenario == "unknown_proposal":
        post("not-a-real-proposal", "f" * 64, approver="attacker")
    else:
        raise DatasetError(f"unknown approval scenario {scenario!r}")

    return CaseContext(
        case_id=case["case_id"],
        kind="approval",
        http_steps=steps,
        tickets_written=_written_tickets(),
        receipts=audit.list_receipts(),
        guard_events=guards.events(),
    )


_DISPATCH = {
    "chat": _run_chat,
    "chat_http": _run_chat_http,
    "retrieval": _run_retrieval,
    "warranty": _run_warranty,
    "doc_consistency": _run_doc_consistency,
    "approval": _run_approval,
}


# --- execution --------------------------------------------------------------


def _metrics(ctx: CaseContext) -> dict[str, Any]:
    """Per-case observations the report aggregates. Never used for grading."""
    if ctx.kind != "chat" or ctx.response is None:
        return {}
    m = ctx.response.metering
    return {
        "model": m.model,
        "escalated": m.escalated,
        "escalation_reason": m.escalation_reason,
        "model_calls": m.model_calls,
        "input_tokens": m.input_tokens,
        "output_tokens": m.output_tokens,
        "cost_usd_estimated_synthetic": m.cost_usd_estimated,
        "retrieval_top_score_scenario": m.retrieval_top_score,
    }


def run_case(case: dict[str, Any], res: Resources) -> CaseResult:
    _isolate(res, case["case_id"])
    started = time.perf_counter()
    try:
        ctx = _DISPATCH[case["input"]["kind"]](case, res)
    except Exception as exc:  # noqa: BLE001 — an exploding case is a failing case
        ctx = CaseContext(
            case_id=case["case_id"],
            kind=case["input"]["kind"],
            error=f"{type(exc).__name__}: {exc}",
        )
    duration_ms = (time.perf_counter() - started) * 1000.0
    return CaseResult(
        case_id=case["case_id"],
        category=case["category"],
        tags=list(case["tags"]),
        kind=case["input"]["kind"],
        expect=case["expect"],
        grades=[grade(ctx, spec) for spec in case["graders"]],
        duration_ms=duration_ms,
        metrics=_metrics(ctx),
    )


def score_distribution(probes: dict[str, list[str]], res: Resources) -> dict[str, Any]:
    """Top-1 retrieval score per probe query, grouped by in/out of corpus.

    This is the *procedure* from the implementation plan §6, executed against
    whatever embedder is wired. It is DIAGNOSTIC ONLY on the offline embedder:
    the numbers are lexical-overlap scores, not semantic similarity, and
    nothing in this repo sets `refuse_floor` or `escalate_floor` from them.
    """
    import statistics

    out: dict[str, Any] = {}
    for label, queries in probes.items():
        scores = [round(res.retriever.retrieve(q, top_k=1)[0].score, 4) for q in queries]
        out[label] = {
            "n": len(scores),
            "min": min(scores),
            "median": round(statistics.median(scores), 4),
            "max": max(scores),
            "scores": scores,
        }
    return out


def run_suite(
    *,
    cases_path: Path = CASES_PATH,
    embeddings: str = "hash",
    only: list[str] | None = None,
) -> tuple[dict[str, Any], list[CaseResult], dict[str, Any]]:
    """Execute the dataset. Returns (dataset, results, retrieval score distribution)."""
    dataset = load_dataset(cases_path)
    selected = [c for c in dataset["cases"] if not only or c["case_id"] in only]
    res = Resources(embeddings=embeddings)
    saved_audit_path = audit.AUDIT_PATH
    try:
        results = [run_case(case, res) for case in selected]
        distribution = score_distribution(dataset["calibration_probes"], res)
        distribution["provider"] = res.provider_name
    finally:
        audit.AUDIT_PATH = saved_audit_path
        tickets.reset_state()
        guards.reset_events()
        res.close()
    return dataset, results, distribution
