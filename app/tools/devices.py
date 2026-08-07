"""Read-only device registry lookup. No model in the path, no writes."""

import json
from functools import lru_cache
from pathlib import Path

from app.schemas import DeviceRecord

DEVICES_PATH = Path(__file__).resolve().parents[2] / "data" / "devices.json"


@lru_cache(maxsize=1)
def _registry() -> dict[str, DeviceRecord]:
    raw = json.loads(DEVICES_PATH.read_text(encoding="utf-8"))
    records = [DeviceRecord.model_validate(item) for item in raw]
    return {r.device_id: r for r in records}


def get_device(device_id: str) -> DeviceRecord | None:
    """Deterministic lookup; unknown IDs return None, never raise."""
    return _registry().get(device_id)
