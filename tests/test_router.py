"""router.decide() — a pure function, exhaustively tested branch by branch.

The core M5 rule: the model does NOT decide whether it deserves a stronger
model. Escalation is driven ONLY by application-observable signals (retrieval
band, validation failure, grounding failure, missing info, provider failure).
Self-reported confidence is not an input at all — it lives on AssistantDraft
for telemetry/display and cannot route.
"""

import pytest

from app.config import settings
from app.router import Decision, decide

# Explicit thresholds so these tests are independent of settings calibration.
ESCALATE_FLOOR = 0.55
STRONG_SCORE = 0.80
BAND_SCORE = 0.45  # inside the escalation band: >= refuse_floor, < escalate_floor


def ship() -> Decision:
    return Decision(action="ship", reason=None)


# --- ship: the default for a healthy request --------------------------------


def test_healthy_request_ships():
    d = decide(
        retrieval_top_score=STRONG_SCORE,
        escalate_floor=ESCALATE_FLOOR,
    )
    assert d == ship()


def test_score_exactly_at_floor_ships():
    d = decide(retrieval_top_score=ESCALATE_FLOOR, escalate_floor=ESCALATE_FLOOR)
    assert d.action == "ship"


# --- measurable signals, one per branch --------------------------------------


def test_escalation_band_escalates_weak_retrieval():
    d = decide(retrieval_top_score=BAND_SCORE, escalate_floor=ESCALATE_FLOOR)
    assert d.action == "escalate"
    assert d.reason == "weak_retrieval"


def test_validation_failure_escalates_schema_violation():
    d = decide(
        retrieval_top_score=STRONG_SCORE,
        validation_failed=True,
        escalate_floor=ESCALATE_FLOOR,
    )
    assert d.action == "escalate"
    assert d.reason == "schema_violation"


def test_grounding_failure_escalates():
    d = decide(
        retrieval_top_score=STRONG_SCORE,
        grounding_failed=True,
        escalate_floor=ESCALATE_FLOOR,
    )
    assert d.action == "escalate"
    assert d.reason == "grounding_failure"


def test_missing_info_escalates_when_allowed():
    d = decide(
        retrieval_top_score=STRONG_SCORE,
        missing_required_info=True,
        allow_missing_info_escalation=True,
        escalate_floor=ESCALATE_FLOOR,
    )
    assert d.action == "escalate"
    assert d.reason == "missing_required_info"


def test_missing_info_ships_when_disallowed():
    d = decide(
        retrieval_top_score=STRONG_SCORE,
        missing_required_info=True,
        allow_missing_info_escalation=False,
        escalate_floor=ESCALATE_FLOOR,
    )
    assert d.action == "ship"


def test_provider_failure_escalates_when_fallback_allowed():
    d = decide(
        retrieval_top_score=STRONG_SCORE,
        provider_failed=True,
        allow_provider_fallback=True,
        escalate_floor=ESCALATE_FLOOR,
    )
    assert d.action == "escalate"
    assert d.reason == "provider_failure"


def test_provider_failure_ships_when_fallback_disallowed():
    d = decide(
        retrieval_top_score=STRONG_SCORE,
        provider_failed=True,
        allow_provider_fallback=False,
        escalate_floor=ESCALATE_FLOOR,
    )
    assert d.action == "ship"


# --- confidence cannot route: it is not even an input -------------------------


def test_confidence_is_not_a_router_input():
    # The parameter does not exist, so no confidence value can ever escalate.
    with pytest.raises(TypeError):
        decide(retrieval_top_score=STRONG_SCORE, draft_confidence=0.0)


def test_failure_signal_outranks_retrieval_band():
    d = decide(
        retrieval_top_score=BAND_SCORE,
        validation_failed=True,
        escalate_floor=ESCALATE_FLOOR,
    )
    assert d.reason == "schema_violation"


# --- the bound: never a second escalation, so never a loop --------------------


def test_already_escalated_never_escalates_again():
    d = decide(
        retrieval_top_score=0.0,  # every signal firing at once
        validation_failed=True,
        grounding_failed=True,
        missing_required_info=True,
        provider_failed=True,
        already_escalated=True,
        escalate_floor=ESCALATE_FLOOR,
        allow_missing_info_escalation=True,
        allow_provider_fallback=True,
    )
    assert d == ship()


# --- defaults come from centralized config -----------------------------------


def test_thresholds_default_from_settings():
    just_below = settings.escalate_floor - 0.01
    d = decide(retrieval_top_score=just_below)
    assert d.reason == "weak_retrieval"
    d = decide(retrieval_top_score=settings.escalate_floor)
    assert d.action == "ship"
