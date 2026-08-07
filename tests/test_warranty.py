"""M1: deterministic device lookup and warranty calculation. Zero LLM calls."""

from datetime import date

import pytest

from app.schemas import DeviceRecord
from app.tools import warranty
from app.tools.devices import _registry, get_device
from app.tools.warranty import RULE_VERSION, check_warranty

# DEV-1012: purchase 2024-08-07, plan=standard (24 months) -> coverage_end 2026-08-07
EXPIRY = date(2026, 8, 7)


# --- device lookup ----------------------------------------------------------


def test_registry_loads_twelve_typed_records():
    reg = _registry()
    assert len(reg) == 12
    assert all(isinstance(r, DeviceRecord) for r in reg.values())


def test_known_device_lookup_is_deterministic():
    a = get_device("DEV-1042")
    b = get_device("DEV-1042")
    assert a is not None and a == b
    assert a.model == "X200 High-Speed Handpiece"
    assert a.warranty_plan == "standard"


def test_unknown_device_returns_none_without_raising():
    assert get_device("DEV-9999") is None


# --- boundary dates ---------------------------------------------------------


def test_day_before_expiry_is_covered():
    r = check_warranty("DEV-1012", as_of=EXPIRY.replace(day=6))
    assert r.covered is True
    assert r.reason_code == "WITHIN_COVERAGE_WINDOW"
    assert r.coverage_end == EXPIRY
    assert r.days_remaining == 1


def test_expiry_day_is_still_covered():
    r = check_warranty("DEV-1012", as_of=EXPIRY)
    assert r.covered is True
    assert r.coverage_end == EXPIRY
    assert r.days_remaining == 0


def test_day_after_expiry_is_not_covered():
    r = check_warranty("DEV-1012", as_of=EXPIRY.replace(day=8))
    assert r.covered is False
    assert r.reason_code == "COVERAGE_EXPIRED"
    assert r.coverage_end == EXPIRY
    assert r.days_remaining == 0


def test_leap_day_purchase_clamps_to_month_end():
    # DEV-1007: purchase 2024-02-29, extended (36 months) -> 2027-02-28
    r = check_warranty("DEV-1007", as_of=date(2026, 8, 7))
    assert r.covered is True
    assert r.coverage_end == date(2027, 2, 28)


def test_extended_plan_uses_36_month_window():
    # DEV-1004: purchase 2023-09-30, extended -> 2026-09-30
    r = check_warranty("DEV-1004", as_of=date(2026, 9, 30))
    assert r.covered is True
    assert r.coverage_end == date(2026, 9, 30)
    assert check_warranty("DEV-1004", as_of=date(2026, 10, 1)).covered is False


# --- fail-safe paths --------------------------------------------------------


def test_unknown_device_fails_safe():
    r = check_warranty("DEV-9999", as_of=date(2026, 8, 7))
    assert r.covered is False
    assert r.reason_code == "UNKNOWN_DEVICE"
    assert r.coverage_end is None and r.days_remaining is None


def test_excluded_plan_is_not_covered():
    # DEV-1008 carries plan "as_is"
    r = check_warranty("DEV-1008", as_of=date(2026, 8, 7))
    assert r.covered is False
    assert r.reason_code == "PLAN_NOT_COVERED"
    assert r.coverage_end is None


def test_unrecognized_plan_fails_safe(monkeypatch):
    rogue = DeviceRecord(
        device_id="DEV-XXXX", model="Mystery Unit", serial="SN-0", clinic_id="CL-0",
        purchase_date=date(2025, 1, 1), install_date=date(2025, 1, 1),
        warranty_plan="gold", firmware="0.0.1",
    )
    monkeypatch.setattr(warranty, "get_device", lambda _id: rogue)
    r = check_warranty("DEV-XXXX", as_of=date(2026, 8, 7))
    assert r.covered is False
    assert r.reason_code == "UNKNOWN_PLAN"


# --- determinism, versioning, auditability ----------------------------------

SCENARIOS = ["DEV-1012", "DEV-1008", "DEV-1042", "DEV-9999", "DEV-1007"]


def test_identical_inputs_give_identical_results():
    for device_id in SCENARIOS:
        first = check_warranty(device_id, as_of=date(2026, 8, 7))
        second = check_warranty(device_id, as_of=date(2026, 8, 7))
        assert first.model_dump() == second.model_dump()


@pytest.mark.parametrize("device_id", SCENARIOS)
def test_rule_version_on_every_result(device_id):
    r = check_warranty(device_id, as_of=date(2026, 8, 7))
    assert r.rule_version == RULE_VERSION


def test_inputs_echo_preserves_decision_inputs():
    r = check_warranty("DEV-1012", as_of=date(2026, 8, 7))
    assert r.inputs_echo == {
        "device_id": "DEV-1012",
        "as_of": "2026-08-07",
        "plan": "standard",
        "purchase_date": "2024-08-07",
        "coverage_basis": "purchase_date",
    }
