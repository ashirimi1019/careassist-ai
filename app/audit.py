"""Append-only audit receipt log. Python-only writes.

No LLM text is authored into a receipt field: the drafted title/body live in
the ticket payload, and the receipt carries that payload's SHA-256 — so a
receipt proves exactly what was written without quoting model prose.

Deliberate simplification (SPEC §4): receipts are NOT hash-chained. Each
carries its own payload_sha256 — per-record tamper-evidence, no chain walk.
"""

import json
from pathlib import Path

from app.schemas import AuditReceipt

AUDIT_PATH = Path(__file__).resolve().parents[1] / "data" / "audit.jsonl"


def append(receipt: AuditReceipt, path: Path | None = None) -> None:
    target = AUDIT_PATH if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(receipt.model_dump_json() + "\n")


def list_receipts(path: Path | None = None) -> list[AuditReceipt]:
    target = AUDIT_PATH if path is None else path
    if not target.exists():
        return []
    return [
        AuditReceipt.model_validate(json.loads(line))
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
