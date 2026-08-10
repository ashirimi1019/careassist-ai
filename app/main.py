"""FastAPI app. M4 surface: /healthz /chat /approve /devices/{id} /audit.

The two-call approval boundary lives here in route form: /chat can only ever
return a proposal (nothing written); /approve verifies HMAC + expiry +
single-use and is the ONLY route that writes a ticket. The /approve handler
imports nothing from app.llm or app.pipeline — zero model calls on that path
is structural, not a convention.
"""

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app import audit
from app.config import settings  # importing also makes invalid config fail at boot
from app.embeddings import (
    EmbeddingProviderError,
    EmbeddingProviderUnavailable,
    select_provider,
)
from app.guards import InputRejected, InputTooLarge, check_admissible
from app.llm import AnthropicLLM, CredentialsMissing, ModelProviderUnavailable
from app.pipeline import Pipeline, PolicyPathUnavailable
from app.retrieval import EvidenceConfigurationError, Retriever
from app.schemas import (
    ApprovalRequest,
    AuditReceipt,
    ChatRequest,
    ChatResponse,
    DeviceRecord,
)
from app.tools.devices import get_device
from app.tools.tickets import ApprovalError, execute

app = FastAPI(title="CareAssist AI")

INDEX_HTML = Path(__file__).resolve().parents[1] / "static" / "index.html"


@app.get("/", response_class=FileResponse)
def index() -> FileResponse:
    """The demo UI: one static file, no build step, no framework.

    Served with FileResponse rather than a StaticFiles mount at "/" so the
    mount cannot shadow /docs, /openapi.json, or any API route. The page holds
    no configuration: it discovers everything it displays from /chat responses.
    """
    return FileResponse(INDEX_HTML, media_type="text/html")


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    """Built lazily on first /chat so /healthz stays up without credentials.

    Model clients first, deliberately: they are a pure credential check, while
    building the retriever loads and may re-embed the corpus. A misconfigured
    boot should fail on the cheap check, not after the expensive one.
    """
    cheap = AnthropicLLM(model=settings.cheap_model)
    # claude-sonnet-5 runs adaptive thinking by default when `thinking` is
    # omitted — disable it so escalation latency stays predictable.
    strong = AnthropicLLM(model=settings.strong_model, disable_thinking=True)
    return Pipeline(
        retriever=Retriever(select_provider()),
        llm_client=cheap,
        strong_llm_client=strong,
    )


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    # Admission first: an oversized or hard-blocked message is refused before
    # the retriever or model client is even constructed, so it costs nothing
    # and its outcome does not depend on provider availability.
    # 413 for the size bound, 403 for a hard-blocked pattern (SPEC §5).
    try:
        check_admissible(request.message)
    except InputRejected as exc:
        raise HTTPException(
            status_code=413 if isinstance(exc, InputTooLarge) else 403,
            detail={"error": exc.reason, "guardrails": exc.guardrails},
        ) from exc
    # Missing or unimplemented providers are configuration, not request errors:
    # 503 naming the variable, never a 500 traceback in front of a demo.
    try:
        pipeline = get_pipeline()
    except (
        EmbeddingProviderUnavailable,
        CredentialsMissing,
        NotImplementedError,
    ) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except EmbeddingProviderError as exc:  # corpus (re-)embed failed at build
        raise HTTPException(
            status_code=503, detail={"error": str(exc), "component": "embeddings"}
        ) from exc
    except EvidenceConfigurationError as exc:
        raise HTTPException(
            status_code=503, detail={"error": str(exc), "component": "configuration"}
        ) from exc
    # Infrastructure failures during the request are structured 503s.
    # HTTP 200 status=refused is reserved for content/evidence refusals only.
    try:
        return pipeline.run(request)
    except EmbeddingProviderError as exc:
        raise HTTPException(
            status_code=503, detail={"error": str(exc), "component": "embeddings"}
        ) from exc
    except ModelProviderUnavailable as exc:
        raise HTTPException(
            status_code=503, detail={"error": str(exc), "component": "model_provider"}
        ) from exc
    except PolicyPathUnavailable as exc:
        # A policy-REQUIRED escalation the call budget cannot fund. Not an
        # evidence refusal — the required check never ran, so no result ships.
        raise HTTPException(
            status_code=503, detail={"error": str(exc), "component": "model_policy"}
        ) from exc


@app.post("/approve")
def approve(request: ApprovalRequest) -> AuditReceipt:
    """Execute an approved proposal. Zero LLM calls.

    Verification failures are 403 with zero writes. Any approval-store
    infrastructure failure — the authoritative event log unreadable, or a
    persistence attempt unconfirmed — is a structured 503 naming the
    component, never a raw filesystem traceback; nothing is marked executed
    in memory. Retrying the same token is safe; it either creates the one
    event after a pre-replace failure or recovers the existing event after
    an ambiguous post-persistence failure.
    """
    try:
        return execute(request)
    except ApprovalError as exc:
        raise HTTPException(status_code=403, detail=exc.reason) from exc
    except audit.AuditStoreError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": str(exc), "component": "approval_store"},
        ) from exc


@app.get("/devices/{device_id}")
def device(device_id: str) -> DeviceRecord:
    record = get_device(device_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown device {device_id!r}")
    return record


@app.get("/audit")
def audit_log() -> list[AuditReceipt]:
    try:
        return audit.list_receipts()
    except audit.AuditStoreError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": str(exc), "component": "approval_store"},
        ) from exc
