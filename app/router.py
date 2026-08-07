"""Escalation decision — a pure function (architecture §4, SPEC §3.4).

The M5 rule: the model does NOT decide whether it deserves a stronger model.
Every branch below keys on an application-observable signal — retrieval score
band, schema-validation failure, grounding failure, missing required info,
provider failure. The model's self-reported `confidence` is deliberately NOT
an input: it stays on AssistantDraft for telemetry and display only, and no
value of it can trigger (or suppress) an escalation.

`decide()` does no I/O and reads no globals beyond config defaults, so all
branches are unit-testable with explicit arguments. The caller (pipeline)
enforces the bound: it consults the router with `already_escalated=True` after
any escalation, which short-circuits to ship — one escalation per request,
structurally no loop.
"""

from dataclasses import dataclass
from typing import Literal

from app.config import settings

EscalationReason = Literal[
    "weak_retrieval",  # retrieval top score inside [refuse_floor, escalate_floor)
    "schema_violation",  # structured output failed validation after the repair call
    "grounding_failure",  # citations/quotes/numerals failed verification after repair
    "missing_required_info",  # valid draft but no citations, and escalation allowed
    "provider_failure",  # cheap-tier API error/timeout, and fallback allowed
]


@dataclass(frozen=True)
class Decision:
    action: Literal["ship", "escalate"]
    reason: EscalationReason | None = None


def _escalate(reason: EscalationReason) -> Decision:
    return Decision(action="escalate", reason=reason)


_SHIP = Decision(action="ship", reason=None)


def decide(
    *,
    retrieval_top_score: float,
    validation_failed: bool = False,
    grounding_failed: bool = False,
    missing_required_info: bool = False,
    provider_failed: bool = False,
    already_escalated: bool = False,
    escalate_floor: float | None = None,
    allow_missing_info_escalation: bool | None = None,
    allow_provider_fallback: bool | None = None,
) -> Decision:
    """One escalation decision. Deterministic: same inputs, same Decision.

    Branch order is deliberate — hard, application-observed failures first,
    then the retrieval band, then the config-gated soft signals. There is no
    confidence parameter: model self-report cannot route.
    """
    if escalate_floor is None:
        escalate_floor = settings.escalate_floor
    if allow_missing_info_escalation is None:
        allow_missing_info_escalation = settings.escalate_on_missing_info
    if allow_provider_fallback is None:
        allow_provider_fallback = settings.provider_fallback_allowed

    # The bound: a request escalates at most once. Every later consult ships.
    if already_escalated:
        return _SHIP

    if provider_failed and allow_provider_fallback:
        return _escalate("provider_failure")
    if validation_failed:
        return _escalate("schema_violation")
    if grounding_failed:
        return _escalate("grounding_failure")
    if retrieval_top_score < escalate_floor:
        return _escalate("weak_retrieval")
    if missing_required_info and allow_missing_info_escalation:
        return _escalate("missing_required_info")
    return _SHIP
