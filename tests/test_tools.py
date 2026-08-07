"""Typed tool registry: read tools execute, everything else fails closed."""

from datetime import date

import pytest

from app.schemas import DeviceRecord, WarrantyResult
from app.tools import (
    READ_TOOLS,
    InvalidToolArgsError,
    UnknownToolError,
    execute_read_tool,
)


def test_registry_contains_only_read_tools():
    assert set(READ_TOOLS) == {"device_lookup", "warranty_check"}
    assert "create_ticket" not in READ_TOOLS  # the write action is unreachable here


def test_device_lookup_known_device():
    result, call = execute_read_tool("device_lookup", {"device_id": "DEV-1001"})
    assert isinstance(result, DeviceRecord)
    assert result.device_id == "DEV-1001"
    assert call.name == "device_lookup"
    assert call.deterministic is True
    assert call.result["device_id"] == "DEV-1001"
    assert call.duration_ms >= 0


def test_device_lookup_unknown_device_returns_none():
    result, call = execute_read_tool("device_lookup", {"device_id": "DEV-9999"})
    assert result is None
    assert call.result is None


def test_unknown_tool_fails_closed():
    with pytest.raises(UnknownToolError):
        execute_read_tool("create_ticket", {"title": "x"})
    with pytest.raises(UnknownToolError):
        execute_read_tool("nonexistent", {})


def test_invalid_args_fail_closed():
    with pytest.raises(InvalidToolArgsError):
        execute_read_tool("device_lookup", {})  # missing device_id
    with pytest.raises(InvalidToolArgsError):
        execute_read_tool("device_lookup", {"device_id": "DEV-1001", "extra": 1})
    with pytest.raises(InvalidToolArgsError):
        execute_read_tool("warranty_check", {"device_id": "DEV-1001", "as_of": "not-a-date"})


def test_warranty_tool_is_deterministic():
    args = {"device_id": "DEV-1001", "as_of": "2025-06-01"}
    first, _ = execute_read_tool("warranty_check", args)
    second, _ = execute_read_tool("warranty_check", args)
    assert isinstance(first, WarrantyResult)
    assert first == second  # identical inputs, identical result — no model anywhere
    assert first.rule_version
    assert first.reason_code == "WITHIN_COVERAGE_WINDOW"  # purchased 2024-06-15, 24mo
    assert first.coverage_end == date(2026, 6, 15)


def test_warranty_tool_unknown_device_fails_safe():
    result, _ = execute_read_tool(
        "warranty_check", {"device_id": "DEV-9999", "as_of": "2025-06-01"}
    )
    assert result.covered is False
    assert result.reason_code == "UNKNOWN_DEVICE"
