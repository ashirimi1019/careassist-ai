"""Deterministic warranty calculation. Pure Python, zero model involvement.

Rules are versioned config; the KB docs (M2) describe the same windows in
prose, and an eval asserts the two agree (doc/code drift check).

Coverage semantics:
- The window runs from `purchase_date` (not install_date) for
  `COVERAGE_MONTHS[plan]` calendar months.
- `coverage_end` is INCLUSIVE: a device is covered through the expiry day
  itself and lapses the day after.
- Month arithmetic clamps to the last day of the target month
  (e.g. 2024-02-29 + 24 months = 2026-02-28).
"""

import calendar
from datetime import date

from app.schemas import DeviceRecord, WarrantyResult
from app.tools.devices import get_device

RULE_VERSION = "wr-2026.08.1"

# plan -> coverage window in calendar months from purchase_date
COVERAGE_MONTHS: dict[str, int] = {
    "standard": 24,
    "extended": 36,
}

# plans that exist in the registry but carry no coverage
EXCLUDED_PLANS: frozenset[str] = frozenset({"as_is"})


def _add_months(d: date, months: int) -> date:
    year, month0 = divmod(d.month - 1 + months, 12)
    year += d.year
    month = month0 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def check_warranty(device_id: str, as_of: date) -> WarrantyResult:
    """Coverage decision for a device on a given date.

    `as_of` is an explicit input (the caller passes today) so identical
    inputs always produce identical results. Unknown devices and unknown
    plans fail safe: covered=False with a specific reason_code, no raise.
    """
    device: DeviceRecord | None = get_device(device_id)

    def result(
        plan: str,
        covered: bool,
        reason_code: str,
        coverage_end: date | None = None,
        days_remaining: int | None = None,
    ) -> WarrantyResult:
        return WarrantyResult(
            device_id=device_id,
            plan=plan,
            covered=covered,
            coverage_end=coverage_end,
            days_remaining=days_remaining,
            reason_code=reason_code,
            rule_version=RULE_VERSION,
            inputs_echo={
                "device_id": device_id,
                "as_of": as_of.isoformat(),
                "plan": plan,
                "purchase_date": device.purchase_date.isoformat() if device else None,
                "coverage_basis": "purchase_date",
            },
        )

    if device is None:
        return result(plan="unknown", covered=False, reason_code="UNKNOWN_DEVICE")

    plan = device.warranty_plan
    if plan in EXCLUDED_PLANS:
        return result(plan=plan, covered=False, reason_code="PLAN_NOT_COVERED")
    if plan not in COVERAGE_MONTHS:
        return result(plan=plan, covered=False, reason_code="UNKNOWN_PLAN")

    coverage_end = _add_months(device.purchase_date, COVERAGE_MONTHS[plan])
    if as_of <= coverage_end:
        return result(
            plan=plan,
            covered=True,
            reason_code="WITHIN_COVERAGE_WINDOW",
            coverage_end=coverage_end,
            days_remaining=(coverage_end - as_of).days,
        )
    return result(
        plan=plan,
        covered=False,
        reason_code="COVERAGE_EXPIRED",
        coverage_end=coverage_end,
        days_remaining=0,
    )
