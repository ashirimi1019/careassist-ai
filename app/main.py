"""FastAPI app. M3: /healthz + /chat. /approve, /devices, /audit, / land in M4+."""

from functools import lru_cache

from fastapi import FastAPI, HTTPException

from app.config import settings  # noqa: F401 — imported so invalid config fails at boot
from app.embeddings import EmbeddingProviderUnavailable, select_provider
from app.llm import AnthropicLLM
from app.pipeline import Pipeline
from app.retrieval import Retriever
from app.schemas import ChatRequest, ChatResponse

app = FastAPI(title="CareAssist AI")


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    """Built lazily on first /chat so /healthz stays up without credentials."""
    return Pipeline(retriever=Retriever(select_provider()), llm_client=AnthropicLLM())


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    try:
        pipeline = get_pipeline()
    except (EmbeddingProviderUnavailable, NotImplementedError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return pipeline.run(request)
