"""READ_TOOLS registry (model-visible) | write path (not).

The registry split IS the trust boundary (architecture §3.4). Read tools —
`device_lookup`, `warranty_check` — are typed, deterministic, and
auto-executed by the pipeline in Python. The write action (`create_ticket`,
in app.tools.tickets) is deliberately ABSENT from this registry: the model
can only set `needs_ticket=true` in its draft; it cannot name, call, or
reach the execution path, and the approval token it would need is HMAC-signed
with a key that never appears in any prompt.

Unknown tool names and arguments that fail Pydantic validation both fail
closed with typed errors — no partial execution, no coercion.
"""

import time
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, ValidationError

from app import guards
from app.schemas import DeviceRecord, ToolCall, WarrantyResult
from app.tools.devices import get_device
from app.tools.warranty import check_warranty


class ToolError(Exception):
    """Base for all tool-boundary failures. Always fail closed."""


class UnknownToolError(ToolError):
    pass


class InvalidToolArgsError(ToolError):
    pass


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DeviceLookupArgs(_Args):
    device_id: str


class WarrantyCheckArgs(_Args):
    device_id: str
    as_of: date  # explicit so identical inputs always give identical results


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[Any], Any]
    deterministic: bool


def _device_lookup(args: DeviceLookupArgs) -> DeviceRecord | None:
    return get_device(args.device_id)


def _warranty_check(args: WarrantyCheckArgs) -> WarrantyResult:
    return check_warranty(args.device_id, args.as_of)


READ_TOOLS: dict[str, ToolSpec] = {
    "device_lookup": ToolSpec(
        name="device_lookup",
        description="Read-only device registry lookup by device_id.",
        args_model=DeviceLookupArgs,
        fn=_device_lookup,
        deterministic=True,
    ),
    "warranty_check": ToolSpec(
        name="warranty_check",
        description=(
            "Deterministic warranty coverage decision from versioned rules. "
            "The ONLY source of warranty eligibility in the system."
        ),
        args_model=WarrantyCheckArgs,
        fn=_warranty_check,
        deterministic=True,
    ),
}


def execute_read_tool(name: str, args: dict[str, Any]) -> tuple[Any, ToolCall]:
    """Run a registered read tool through the typed boundary.

    Returns (typed result, wire-level ToolCall record). Raises
    UnknownToolError / InvalidToolArgsError — callers must not catch these
    into a success path.
    """
    spec = READ_TOOLS.get(name)
    if spec is None:
        guards.record_event("unknown_tool_blocked", tool=guards.safe_ident(name))
        raise UnknownToolError(f"unknown tool {name!r}: not in the read-tool registry")
    try:
        typed_args = spec.args_model.model_validate(args)
    except ValidationError as exc:
        # Fail closed: no coercion, no partial execution, no untyped fallthrough.
        guards.record_event(
            "malformed_tool_args", tool=spec.name, error_count=exc.error_count()
        )
        raise InvalidToolArgsError(f"invalid arguments for tool {name!r}: {exc}") from exc

    started = time.perf_counter()
    result = spec.fn(typed_args)
    duration_ms = (time.perf_counter() - started) * 1000.0

    wire_result: Any
    if isinstance(result, BaseModel):
        wire_result = result.model_dump(mode="json")
    else:
        wire_result = result
    call = ToolCall(
        name=spec.name,
        args=typed_args.model_dump(mode="json"),
        result=wire_result,
        duration_ms=duration_ms,
        deterministic=spec.deterministic,
    )
    return result, call
