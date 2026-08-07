"""FastAPI app. M0: liveness only — /chat, /approve, /devices, /audit, / land in later milestones."""

from fastapi import FastAPI

from app.config import settings  # noqa: F401 — imported so invalid config fails at boot

app = FastAPI(title="CareAssist AI")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}
