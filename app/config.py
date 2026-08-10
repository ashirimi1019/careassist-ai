"""Typed configuration: model tiers, price table, thresholds, HMAC secret.

Instantiated once at import time so invalid configuration fails at boot
with a pydantic ValidationError, not mid-request.
"""

import json
import secrets
from typing import Any

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelPrice(BaseModel):
    """USD per million tokens."""

    input_usd_per_mtok: float = Field(gt=0)
    output_usd_per_mtok: float = Field(gt=0)


# THE model-call bound: the deployed architecture may never ATTEMPT more than
# this many model calls in one request — one draft, at most one repair, at
# most one escalation. Single authority: the Settings field below may not
# exceed it (validated at boot) and pipeline._Budget re-enforces it at runtime
# with an explicit exception, so no configuration drift and no `python -O`
# can widen the cost/abuse bound.
ABSOLUTE_MAX_MODEL_CALLS = 3

# --- Capacity: THREE limits, three units, no conversion between them ---------
#
# These constants are deliberately INDEPENDENT. A byte count never proves a
# token count, and the raw bytes a provider puts on the wire are not the size
# of the parsed value: `"a"` is six raw bytes that parse to one character,
# and a numeric lexeme may be arbitrarily long while parsing to an ordinary
# float. Each limit is stated in the unit where it is actually observable, and
# none is derived from another.

# (A) PROVIDER GENERATION BUDGET — TOKENS. The provider's own max_tokens for a
# draft call. Nothing in this file predicts whether generation completes inside
# it: if it does not, the provider says so (stop_reason max_tokens /
# model_context_window_exceeded) and llm.ProviderOutputCapacityError carries
# that into the typed provider fallback.
DRAFT_MAX_TOKENS = 1536

MAX_DRAFT_CLAIMS = 2

# (B) CANONICAL APPLICATION DRAFT SIZE — BYTES of the compact JSON encoding of
# an ALREADY-PARSED, validated AssistantDraft. It bounds application state,
# repair payloads, logs and diagnostics — it is emphatically NOT a tokenizer
# guarantee and is NOT derived from DRAFT_MAX_TOKENS. Chosen independently: the
# field-maximal valid draft canonicalizes to 1,372 bytes at the shipped
# configuration, so 2,048 leaves honest headroom while still failing closed at
# boot (Settings._canonical_draft_fits_json_byte_budget).
DRAFT_CANONICAL_JSON_BYTE_BUDGET = 2048

# (C) RAW PROVIDER RESPONSE SAFETY BOUND — BYTES of the response text exactly
# as it arrives, checked BEFORE json.loads and before Pydantic (pipeline._draft)
# so pathological escaping or a gigantic numeric lexeme cannot reach the parser.
# Neither (A) nor (B) bounds this. Chosen independently: the largest LEGAL
# escaping of a character-maximal valid draft is 7,305 bytes at the shipped
# configuration (worst_case_raw_provider_response_bytes), so 8,192 comfortably
# admits the application's expected structured-output representations —
# including that modeled maximally-escaped worst case — while bounding
# pathological provider output. It does NOT admit every legal JSON
# serialization of a valid draft, and no such claim is made: JSON permits
# arbitrary insignificant whitespace and arbitrarily long numeric spellings, so
# no finite byte bound could. Over-limit output is a typed provider failure,
# not a parse error. Also NOT a token conversion.
DRAFT_RAW_RESPONSE_MAX_BYTES = 8192

INTENT_VALUES = (
    "equipment_question",
    "warranty_question",
    "ticket_request",
    "out_of_scope",
    "other",
)
TICKET_SEVERITY_VALUES = ("low", "medium", "high")
MAX_INTENT_CHARS = max(map(len, INTENT_VALUES))
MAX_TICKET_SEVERITY_CHARS = max(map(len, TICKET_SEVERITY_VALUES))


def json_string_utf8_bytes(value: str) -> int:
    """Bytes in the exact compact JSON string representation we admit."""
    return len(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def _maximally_escaped_string(
    *, max_chars: int, max_json_bytes: int, max_utf8_bytes: int | None = None
) -> str:
    """Construct a string that reaches the configured JSON representation cap.

    JSON encodes a C0 control as six ASCII bytes (``\\u0000``), a backslash as
    two, and a plain ASCII character as one. Combining those lets the fixture
    exercise the largest representation admitted by the character, UTF-8 and
    serialized-string ceilings without assuming a tokenizer.
    """
    source_units = min(max_chars, max_utf8_bytes or max_chars)
    content_budget = min(max_json_bytes - 2, source_units * 6)  # surrounding quotes
    controls, remainder = divmod(content_budget, 6)
    value = "\x00" * controls + "\\" * (remainder // 2) + "x" * (remainder % 2)
    return value


def _character_maximal_string(
    *, max_chars: int, max_json_bytes: int, max_utf8_bytes: int | None = None
) -> str:
    """The longest plain-ASCII value the configured ceilings admit.

    Raw JSON escaping costs up to six bytes per CHARACTER, so the raw worst
    case is driven by character count — a different, longer payload than the
    canonical (JSON-byte-maximal) worst case, whose escape-heavy characters
    already spend their budget before the raw encoder gets to them.
    """
    limit = min(max_chars, max_json_bytes - 2)  # surrounding quotes
    if max_utf8_bytes is not None:
        limit = min(limit, max_utf8_bytes)
    return "a" * limit


def _maximally_escaped_json(value: Any) -> str:
    """The largest LEGAL JSON text encoding a value — every character escaped.

    JSON permits any BMP character as a six-byte ``\\uXXXX`` escape and any
    astral character as a twelve-byte surrogate pair, for keys as well as
    values. This is a REPRESENTATION bound only: it says nothing about tokens
    and nothing about the parsed value's canonical size.
    """
    if isinstance(value, str):
        units: list[str] = []
        for char in value:
            code = ord(char)
            if code > 0xFFFF:
                code -= 0x10000
                units.append(f"\\u{0xD800 + (code >> 10):04x}")
                units.append(f"\\u{0xDC00 + (code & 0x3FF):04x}")
            else:
                units.append(f"\\u{code:04x}")
        return '"' + "".join(units) + '"'
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ",".join(_maximally_escaped_json(item) for item in value) + "]"
    if isinstance(value, dict):
        return (
            "{"
            + ",".join(
                f"{_maximally_escaped_json(key)}:{_maximally_escaped_json(item)}"
                for key, item in value.items()
            )
            + "}"
        )
    raise TypeError(f"no JSON encoding for {type(value).__name__}")


# verify at build time — intro pricing for claude-sonnet-5 ($2/$10) applies
# through 2026-08-31, then reverts to $3/$15
PRICES_USD_PER_MTOK: dict[str, ModelPrice] = {
    "claude-haiku-4-5": ModelPrice(input_usd_per_mtok=1.00, output_usd_per_mtok=5.00),
    "claude-sonnet-5": ModelPrice(input_usd_per_mtok=2.00, output_usd_per_mtok=10.00),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CAREASSIST_", env_file=".env", extra="ignore"
    )

    cheap_model: str = "claude-haiku-4-5"  # bare alias, no date suffix
    strong_model: str = "claude-sonnet-5"  # bare alias, no date suffix

    # Placeholders — calibrate against the eval-set score distribution (M7),
    # not from memory.
    refuse_floor: float = Field(default=0.40, ge=0.0, le=1.0)
    escalate_floor: float = Field(default=0.55, ge=0.0, le=1.0)
    # NOTE: there is deliberately no confidence threshold — the model's
    # self-reported confidence is telemetry only and never routes.

    max_model_calls_per_request: int = Field(
        default=ABSOLUTE_MAX_MODEL_CALLS, ge=1, le=ABSOLUTE_MAX_MODEL_CALLS
    )

    # M5 routing switches. Escalation fires only on these application-measured
    # signals; both gates are config, never model output.
    escalate_on_missing_info: bool = True  # empty-citation draft may try strong once
    provider_fallback_allowed: bool = True  # cheap-tier API failure may try strong once

    retrieval_top_k: int = Field(default=5, ge=1, le=20)

    # M6 abuse bounds. Every one is enforced in Python before a model call, so
    # no input — however malformed or hostile — can drive unbounded spend.
    # These bound the UNTRUSTED-CONTENT contribution to a prompt at
    # max_input_chars + retrieval_top_k * max_chunk_chars. Total prompt size is
    # that plus fixed overhead the attacker does not control: the system
    # prompt, per-chunk envelope markup, and template boilerplate — and on a
    # repair call, the prior draft (bounded in bytes by
    # DRAFT_RAW_RESPONSE_MAX_BYTES, the pre-parse wire limit) and the
    # validation errors. Bounded, but strictly larger than the figure above.
    max_input_chars: int = Field(default=4000, ge=1)
    max_chunk_chars: int = Field(default=384, ge=1)
    max_chunk_utf8_bytes: int = Field(default=384, ge=1)
    # Includes the surrounding JSON quotes and all escaping. This is the
    # evidence contribution used by the complete serialized-draft invariant.
    max_chunk_json_bytes: int = Field(default=400, ge=3)
    max_claim_chunk_id_chars: int = Field(default=64, ge=3)
    max_ticket_title_chars: int = Field(default=64, ge=1)
    max_ticket_title_json_bytes: int = Field(default=80, ge=2)
    max_ticket_body_chars: int = Field(default=128, ge=1)
    max_ticket_body_json_bytes: int = Field(default=160, ge=2)

    # How long a minted approval token stays valid (seconds).
    approval_ttl_seconds: int = Field(default=600, ge=1)

    # Signs approval tokens server-side; the model never sees this value.
    # Defaults to a per-process random secret so a dev boot never runs with a
    # known key; set CAREASSIST_HMAC_SECRET to keep tokens valid across restarts.
    hmac_secret: str = Field(
        default_factory=lambda: secrets.token_hex(32), min_length=16
    )

    @model_validator(mode="after")
    def _floors_ordered(self) -> "Settings":
        if self.escalate_floor < self.refuse_floor:
            raise ValueError(
                f"escalate_floor ({self.escalate_floor}) must be >= "
                f"refuse_floor ({self.refuse_floor})"
            )
        return self

    @model_validator(mode="after")
    def _models_priced(self) -> "Settings":
        for m in (self.cheap_model, self.strong_model):
            if m not in PRICES_USD_PER_MTOK:
                raise ValueError(f"no price entry for model {m!r} in PRICES_USD_PER_MTOK")
        return self

    @model_validator(mode="after")
    def _canonical_draft_fits_json_byte_budget(self) -> "Settings":
        """POST-PARSE application-state bound. Says nothing about tokens."""
        canonical_bytes = canonical_worst_case_assistant_draft_bytes(self)
        if canonical_bytes > DRAFT_CANONICAL_JSON_BYTE_BUDGET:
            raise ValueError(
                "canonical AssistantDraft byte budget is contradictory: the "
                f"field-maximal valid draft canonicalizes to {canonical_bytes} "
                "UTF-8 bytes, above the configured application budget of "
                f"{DRAFT_CANONICAL_JSON_BYTE_BUDGET} bytes"
            )
        return self

    @model_validator(mode="after")
    def _raw_provider_response_fits_safety_bound(self) -> "Settings":
        """PRE-PARSE wire bound. Also says nothing about tokens.

        The configured raw-response bound is sized to admit the application's
        modeled and expected structured-output representations while bounding
        pathological provider output. This validator checks that sizing against
        the modeled worst case; it is NOT a claim that every syntactically legal
        JSON serialization of a valid draft fits, because none could — JSON
        permits arbitrary insignificant whitespace and arbitrarily long numeric
        spellings."""
        raw_bytes = worst_case_raw_provider_response_bytes(self)
        if raw_bytes > DRAFT_RAW_RESPONSE_MAX_BYTES:
            raise ValueError(
                "raw provider-response safety bound is contradictory: the "
                f"largest legal escaping of a valid draft is {raw_bytes} UTF-8 "
                f"bytes, above the configured limit of "
                f"{DRAFT_RAW_RESPONSE_MAX_BYTES} bytes"
            )
        return self


def worst_case_assistant_draft_payload(configured: Settings) -> dict[str, Any]:
    """A valid field-maximal draft under the compact JSON encoding contract."""
    quote = _maximally_escaped_string(
        max_chars=configured.max_chunk_chars,
        max_utf8_bytes=configured.max_chunk_utf8_bytes,
        max_json_bytes=configured.max_chunk_json_bytes,
    )
    title = _maximally_escaped_string(
        max_chars=configured.max_ticket_title_chars,
        max_json_bytes=configured.max_ticket_title_json_bytes,
    )
    body = _maximally_escaped_string(
        max_chars=configured.max_ticket_body_chars,
        max_json_bytes=configured.max_ticket_body_json_bytes,
    )
    id_prefix = "x" * (configured.max_claim_chunk_id_chars - 2)
    first_id = id_prefix + "#0"
    second_id = id_prefix + "#1"
    return {
        "intent": max(INTENT_VALUES, key=len),
        "claims": [
            {"chunk_id": first_id, "quote": quote},
            {"chunk_id": second_id, "quote": quote},
        ],
        # Longest normal finite Python JSON float representation in [0, 1]
        # used by this configured canonical-serialization fixture (23 bytes).
        "confidence": 1.2345678901234567e-100,
        "needs_ticket": False,  # one byte longer than true
        "ticket_draft": {
            "title": title,
            "body": body,
            "severity": max(TICKET_SEVERITY_VALUES, key=len),
        },
    }


def character_maximal_assistant_draft_payload(configured: Settings) -> dict[str, Any]:
    """A valid draft carrying the most CHARACTERS the configuration admits.

    Distinct from the canonical worst case above: raw JSON escaping is priced
    per character, so this — not the JSON-byte-maximal payload — is what the
    raw provider-response bound must accommodate.
    """
    quote = _character_maximal_string(
        max_chars=configured.max_chunk_chars,
        max_utf8_bytes=configured.max_chunk_utf8_bytes,
        max_json_bytes=configured.max_chunk_json_bytes,
    )
    id_prefix = "x" * (configured.max_claim_chunk_id_chars - 2)
    return {
        "intent": max(INTENT_VALUES, key=len),
        "claims": [
            {"chunk_id": id_prefix + "#0", "quote": quote},
            {"chunk_id": id_prefix + "#1", "quote": quote},
        ],
        "confidence": 1.2345678901234567e-100,
        "needs_ticket": False,
        "ticket_draft": {
            "title": _character_maximal_string(
                max_chars=configured.max_ticket_title_chars,
                max_json_bytes=configured.max_ticket_title_json_bytes,
            ),
            "body": _character_maximal_string(
                max_chars=configured.max_ticket_body_chars,
                max_json_bytes=configured.max_ticket_body_json_bytes,
            ),
            "severity": max(TICKET_SEVERITY_VALUES, key=len),
        },
    }


def canonical_worst_case_assistant_draft_bytes(configured: Settings) -> int:
    """Compact JSON bytes of the field-maximal PARSED draft. Post-parse only."""
    payload = worst_case_assistant_draft_payload(configured)
    return len(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def worst_case_raw_provider_response_bytes(configured: Settings) -> int:
    """Raw wire bytes of the most-escaped legal encoding of a valid draft.

    Upper bound on what a conforming provider could legitimately put on the
    wire, ignoring insignificant whitespace (covered by the slack in
    DRAFT_RAW_RESPONSE_MAX_BYTES). Not a token count, and not comparable to
    the canonical byte budget: they measure different objects.
    """
    payload = character_maximal_assistant_draft_payload(configured)
    return len(_maximally_escaped_json(payload).encode("utf-8"))


settings = Settings()
