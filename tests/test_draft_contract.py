"""The model-output boundary: provider-facing schema, capacity units, types.

Three distinct concerns, deliberately kept apart because conflating them is
what the fresh audit caught:

1. The PROVIDER-FACING schema is a generation aid. It may only carry the
   constraint vocabulary the pinned Anthropic SDK accepts. The rich internal
   schema stays as documentation of application intent, and Pydantic — never
   the provider — is the enforcement boundary.
2. Capacity has THREE units that do not convert into one another: provider
   output TOKENS, canonical post-parse application BYTES, and raw pre-parse
   provider response BYTES. No test here may assert a byte count against a
   token count.
3. The structured boundary is type-strict: the provider schema and the
   Pydantic model must describe the same primitive types, so no reverse
   coercion (`"0.5"` -> 0.5, `1` -> True) can widen the contract.

No network, no live keys — every provider interaction is a fake or a mocked
SDK client.
"""

import json
import time
from pathlib import Path

import pytest

# --- shared fixtures ---------------------------------------------------------

CHUNK_TEXT = "a" * 384  # character-maximal, so raw escaping is worst case


def draft_payload(quote: str = CHUNK_TEXT, chunk_id: str = "doc-a#0") -> dict:
    return {
        "intent": "equipment_question",
        "claims": [{"chunk_id": chunk_id, "quote": quote}],
        "confidence": 0.9,
        "needs_ticket": False,
        "ticket_draft": None,
    }


class ScriptedLLM:
    """Returns one exact raw text, so tests control the wire representation."""

    def __init__(self, raw: str, model: str = "claude-haiku-4-5") -> None:
        self.raw = raw
        self.model = model
        self.calls = 0

    def complete(self, *, system: str, user: str, schema: dict):
        from app.llm import LLMResult

        self.calls += 1
        return LLMResult(
            text=self.raw,
            model=self.model,
            input_tokens=10,
            output_tokens=5,
            latency_ms=1.0,
        )


def fresh_turn():
    from app.pipeline import _Turn

    return _Turn(trace_id="t" * 8, started=time.perf_counter())


def run_draft(raw: str):
    """One `Pipeline._draft` call over a scripted raw provider response."""
    from app.pipeline import Pipeline

    class NoRetrieve:
        def retrieve(self, query: str):
            return []

    client = ScriptedLLM(raw)
    pipeline = Pipeline(retriever=NoRetrieve(), llm_client=client)
    return pipeline._draft(client, "prompt", fresh_turn())


# --- 1. provider-facing schema -----------------------------------------------

UNSUPPORTED_KEYWORDS = frozenset(
    {
        "minLength",
        "maxLength",
        "pattern",
        "maxItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minProperties",
        "maxProperties",
        "uniqueItems",
        "const",
    }
)


def walk(schema):
    """Every subschema dict in a JSON Schema document."""
    if isinstance(schema, dict):
        yield schema
        for key, value in schema.items():
            if key in {"properties", "$defs"} and isinstance(value, dict):
                for sub in value.values():
                    yield from walk(sub)
            elif key in {"items", "not"}:
                yield from walk(value)
            elif key in {"anyOf", "oneOf", "allOf"} and isinstance(value, list):
                for sub in value:
                    yield from walk(sub)


def test_internal_schema_keeps_the_application_desired_constraints():
    """A. The rich internal schema is unchanged — it documents intent."""
    from app.config import MAX_DRAFT_CLAIMS, settings
    from app.llm import ASSISTANT_DRAFT_SCHEMA

    properties = ASSISTANT_DRAFT_SCHEMA["properties"]
    claim = properties["claims"]["items"]["properties"]
    ticket = properties["ticket_draft"]["anyOf"][0]["properties"]

    assert properties["claims"]["maxItems"] == MAX_DRAFT_CLAIMS
    assert claim["chunk_id"]["maxLength"] == settings.max_claim_chunk_id_chars
    assert claim["chunk_id"]["pattern"] == r"^[A-Za-z0-9][A-Za-z0-9._-]*#[0-9]+$"
    assert claim["quote"]["maxLength"] == settings.max_chunk_chars
    assert claim["quote"]["minLength"] == 1
    assert ticket["title"]["maxLength"] == settings.max_ticket_title_chars
    assert ticket["body"]["maxLength"] == settings.max_ticket_body_chars


def test_provider_schema_carries_only_sdk_supported_keywords():
    """B. Nothing the pinned SDK would strip survives in keyword position."""
    import anthropic

    from app.llm import PROVIDER_ASSISTANT_DRAFT_SCHEMA

    for subschema in walk(PROVIDER_ASSISTANT_DRAFT_SCHEMA):
        offending = UNSUPPORTED_KEYWORDS & set(subschema)
        assert not offending, f"unsupported keyword(s) {sorted(offending)} survived"

    # The SDK's own transformation is the authority: applying it again is a
    # no-op, which is exactly what "already provider-safe" means.
    assert (
        anthropic.transform_schema(PROVIDER_ASSISTANT_DRAFT_SCHEMA)
        == PROVIDER_ASSISTANT_DRAFT_SCHEMA
    )


def test_provider_quote_schema_no_longer_sends_max_length():
    """C."""
    from app.llm import PROVIDER_ASSISTANT_DRAFT_SCHEMA

    quote = PROVIDER_ASSISTANT_DRAFT_SCHEMA["properties"]["claims"]["items"][
        "properties"
    ]["quote"]
    assert "maxLength" not in quote
    assert "minLength" not in quote
    assert quote["type"] == "string"


def test_provider_chunk_id_schema_no_longer_sends_pattern():
    """D."""
    from app.llm import PROVIDER_ASSISTANT_DRAFT_SCHEMA

    chunk_id = PROVIDER_ASSISTANT_DRAFT_SCHEMA["properties"]["claims"]["items"][
        "properties"
    ]["chunk_id"]
    assert "pattern" not in chunk_id
    assert "maxLength" not in chunk_id


def test_provider_claims_collection_no_longer_sends_max_items():
    """E."""
    from app.llm import PROVIDER_ASSISTANT_DRAFT_SCHEMA

    claims = PROVIDER_ASSISTANT_DRAFT_SCHEMA["properties"]["claims"]
    assert "maxItems" not in claims
    assert claims["type"] == "array"


def test_provider_schema_preserves_the_restrictions_in_descriptions():
    """F. The SDK moves stripped constraints into the description; the model
    still sees them, just not as enforceable keywords."""
    from app.config import MAX_DRAFT_CLAIMS, settings
    from app.llm import PROVIDER_ASSISTANT_DRAFT_SCHEMA

    properties = PROVIDER_ASSISTANT_DRAFT_SCHEMA["properties"]
    claim = properties["claims"]["items"]["properties"]

    assert f"maxItems: {MAX_DRAFT_CLAIMS}" in properties["claims"]["description"]
    assert f"maxLength: {settings.max_chunk_chars}" in claim["quote"]["description"]
    assert "pattern: ^[A-Za-z0-9]" in claim["chunk_id"]["description"]
    # The hand-written guidance survives alongside the appended restrictions.
    assert "ENTIRE text" in claim["quote"]["description"]


def test_deriving_the_provider_schema_leaves_the_internal_schema_untouched():
    import copy

    import anthropic

    from app.llm import ASSISTANT_DRAFT_SCHEMA

    before = copy.deepcopy(ASSISTANT_DRAFT_SCHEMA)
    anthropic.transform_schema(ASSISTANT_DRAFT_SCHEMA)
    assert ASSISTANT_DRAFT_SCHEMA == before


def test_messages_create_receives_exactly_the_provider_safe_schema():
    """G. The wire is what matters: assert the exact argument sent."""
    from app.llm import (
        ASSISTANT_DRAFT_SCHEMA,
        PROVIDER_ASSISTANT_DRAFT_SCHEMA,
        AnthropicLLM,
    )
    from tests.test_provider_failures import anthropic_message

    captured: dict = {}

    class Messages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return anthropic_message(
                stop_reason="end_turn", content=[{"type": "text", "text": "{}"}]
            )

    class Client:
        def __init__(self) -> None:
            self.messages = Messages()

    AnthropicLLM(client=Client()).complete(
        system="s", user="u", schema=ASSISTANT_DRAFT_SCHEMA
    )

    sent = captured["output_config"]["format"]["schema"]
    assert sent == PROVIDER_ASSISTANT_DRAFT_SCHEMA
    assert sent != ASSISTANT_DRAFT_SCHEMA
    for subschema in walk(sent):
        assert not UNSUPPORTED_KEYWORDS & set(subschema)


# --- H. application validation remains the enforcement boundary --------------


def test_pydantic_still_rejects_an_oversized_quote():
    from pydantic import ValidationError

    from app.config import settings
    from app.schemas import GroundedClaim

    with pytest.raises(ValidationError):
        GroundedClaim(chunk_id="doc#0", quote="a" * (settings.max_chunk_chars + 1))


def test_pydantic_still_rejects_a_malformed_chunk_id():
    from pydantic import ValidationError

    from app.schemas import GroundedClaim

    with pytest.raises(ValidationError):
        GroundedClaim(chunk_id="no-ordinal-suffix", quote="evidence")


def test_pydantic_still_rejects_more_than_two_claims():
    from pydantic import ValidationError

    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["claims"] = [
        {"chunk_id": f"doc#{i}", "quote": "evidence"} for i in range(3)
    ]
    with pytest.raises(ValidationError, match="at most 2 items"):
        AssistantDraft.model_validate(payload)


def test_pydantic_still_rejects_duplicate_chunk_ids():
    from pydantic import ValidationError

    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["claims"] = [
        {"chunk_id": "doc#0", "quote": "evidence"},
        {"chunk_id": "doc#0", "quote": "evidence"},
    ]
    with pytest.raises(ValidationError, match="duplicate chunk_id"):
        AssistantDraft.model_validate(payload)


def test_pydantic_still_rejects_an_oversized_ticket_title_and_body():
    from pydantic import ValidationError

    from app.config import settings
    from app.schemas import TicketDraft

    with pytest.raises(ValidationError):
        TicketDraft(
            title="t" * (settings.max_ticket_title_chars + 1),
            body="b",
            severity="low",
        )
    with pytest.raises(ValidationError):
        TicketDraft(
            title="t",
            body="b" * (settings.max_ticket_body_chars + 1),
            severity="low",
        )


# --- 2. three capacity units --------------------------------------------------


def test_capacity_limits_are_three_independent_units():
    """Each limit is stated in its own unit and derived from none of the
    others. Deriving bytes from tokens (or vice versa) is the exact false
    equivalence this suite exists to prevent."""
    from app import config

    assert config.DRAFT_MAX_TOKENS == 1536  # provider generation budget, TOKENS
    assert config.DRAFT_CANONICAL_JSON_BYTE_BUDGET == 2048  # post-parse BYTES
    assert config.DRAFT_RAW_RESPONSE_MAX_BYTES == 8192  # pre-parse raw BYTES

    # No arithmetic relationship: none of the three is a multiple or ratio of
    # another that the code computes. Asserting independence explicitly so a
    # future "tidy-up" cannot quietly reintroduce a cross-unit formula.
    source = Path(config.__file__).read_text(encoding="utf-8")
    for line in source.splitlines():
        if line.startswith("DRAFT_CANONICAL_JSON_BYTE_BUDGET") or line.startswith(
            "DRAFT_RAW_RESPONSE_MAX_BYTES"
        ):
            assert "DRAFT_MAX_TOKENS" not in line, line


def test_canonical_ordinary_draft_fits_the_canonical_application_budget():
    """A."""
    from app.config import DRAFT_CANONICAL_JSON_BYTE_BUDGET
    from app.schemas import AssistantDraft

    draft = AssistantDraft.model_validate(draft_payload())
    canonical = json.dumps(
        draft.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    assert len(canonical) <= DRAFT_CANONICAL_JSON_BYTE_BUDGET


def test_escape_heavy_application_value_is_measured_canonically():
    """B. Control characters cost six canonical bytes each; the budget check
    counts the canonical representation, not the character count."""
    from app.config import (
        DRAFT_CANONICAL_JSON_BYTE_BUDGET,
        Settings,
        canonical_worst_case_assistant_draft_bytes,
        json_string_utf8_bytes,
        worst_case_assistant_draft_payload,
    )
    from app.schemas import AssistantDraft

    payload = worst_case_assistant_draft_payload(Settings())
    draft = AssistantDraft.model_validate(payload)
    quote = draft.claims[0].quote

    assert "\x00" in quote  # escape-heavy by construction
    assert json_string_utf8_bytes(quote) > len(quote)
    assert (
        canonical_worst_case_assistant_draft_bytes(Settings())
        <= DRAFT_CANONICAL_JSON_BYTE_BUDGET
    )


def test_noncanonical_raw_escapes_do_not_invalidate_the_canonical_budget():
    """C. `\\u0061` x 384 is 2,304 raw bytes that parse to 384 'a' characters.

    The canonical budget is a POST-PARSE claim, so a much larger raw encoding
    of the same value cannot violate it.
    """
    from app.config import DRAFT_CANONICAL_JSON_BYTE_BUDGET
    from app.schemas import AssistantDraft

    escaped_quote = "".join(f"\\u{ord(ch):04x}" for ch in CHUNK_TEXT)
    raw = (
        '{"intent":"equipment_question","claims":[{"chunk_id":"doc-a#0",'
        f'"quote":"{escaped_quote}"}}],"confidence":0.9,'
        '"needs_ticket":false,"ticket_draft":null}'
    )
    raw_bytes = len(raw.encode("utf-8"))

    parsed = json.loads(raw)
    draft = AssistantDraft.model_validate(parsed)
    canonical = json.dumps(
        draft.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")

    assert draft.claims[0].quote == CHUNK_TEXT  # 384 plain characters
    assert raw_bytes > len(canonical)  # the wire form is far larger
    assert len(canonical) <= DRAFT_CANONICAL_JSON_BYTE_BUDGET  # post-parse claim holds


def test_maximal_escaping_bound_fits_the_raw_response_limit():
    """The raw limit is justified, not guessed: the largest legal escaping of
    a character-maximal valid draft must fit inside it."""
    from app.config import (
        DRAFT_RAW_RESPONSE_MAX_BYTES,
        Settings,
        worst_case_raw_provider_response_bytes,
    )

    bound = worst_case_raw_provider_response_bytes(Settings())
    assert bound <= DRAFT_RAW_RESPONSE_MAX_BYTES
    # And it is the binding consideration — the limit is not arbitrary slack.
    assert bound > DRAFT_RAW_RESPONSE_MAX_BYTES // 2


def test_raw_response_over_the_safety_limit_fails_before_parsing(monkeypatch):
    """D. A pathological response is rejected even though it is valid JSON
    that would parse into a valid draft — proving the bound runs first."""
    import app.pipeline as pipeline_module
    from app.config import DRAFT_RAW_RESPONSE_MAX_BYTES
    from app.llm import ProviderResponseError

    body = json.dumps(draft_payload())
    padded = "{" + " " * DRAFT_RAW_RESPONSE_MAX_BYTES + body[1:]
    assert len(padded.encode("utf-8")) > DRAFT_RAW_RESPONSE_MAX_BYTES
    assert json.loads(padded) == draft_payload()  # genuinely parseable and valid

    def must_not_parse(*args, **kwargs):
        raise AssertionError("json.loads ran before the raw-size bound")

    monkeypatch.setattr(pipeline_module.json, "loads", must_not_parse)

    with pytest.raises(ProviderResponseError, match="raw response"):
        run_draft(padded)


def test_huge_numeric_lexeme_over_the_raw_limit_is_typed(monkeypatch):
    """E. A gigantic numeric lexeme parses to an ordinary float; the raw bound
    is what stops it."""
    import app.pipeline as pipeline_module
    from app.llm import ProviderResponseError

    payload = draft_payload()
    payload["confidence"] = 0.5
    body = json.dumps(payload)
    fat_number = "0." + "5" + "0" * 9000
    raw = body.replace('"confidence": 0.5', f'"confidence": {fat_number}')
    assert json.loads(raw)["confidence"] == 0.5

    def must_not_parse(*args, **kwargs):
        raise AssertionError("json.loads ran before the raw-size bound")

    monkeypatch.setattr(pipeline_module.json, "loads", must_not_parse)

    with pytest.raises(ProviderResponseError, match="raw response"):
        run_draft(raw)


def test_normal_raw_structured_response_remains_accepted():
    """F."""
    draft, raw, errors = run_draft(json.dumps(draft_payload()))

    assert draft is not None
    assert errors == []
    assert draft.claims[0].quote == CHUNK_TEXT


def test_provider_max_tokens_remains_the_generation_capacity_signal():
    """G. Token exhaustion is the provider's own signal, reported as a typed
    capacity failure — never inferred from any byte count."""
    from app.llm import AnthropicLLM, ProviderOutputCapacityError
    from tests.test_provider_failures import anthropic_message

    class Messages:
        def create(self, **kwargs):
            return anthropic_message(
                stop_reason="max_tokens", content=[{"type": "text", "text": '{"in'}]
            )

    class Client:
        def __init__(self) -> None:
            self.messages = Messages()

    from app.llm import ASSISTANT_DRAFT_SCHEMA

    with pytest.raises(ProviderOutputCapacityError, match="max_tokens"):
        AnthropicLLM(client=Client()).complete(
            system="s", user="u", schema=ASSISTANT_DRAFT_SCHEMA
        )


# --- 3. strict primitive types at the structured boundary ---------------------


@pytest.mark.parametrize("value", [0.5, 0.0, 1.0, 1, 0])
def test_confidence_accepts_actual_json_numbers(value):
    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["confidence"] = value
    assert AssistantDraft.model_validate(payload).confidence == float(value)


@pytest.mark.parametrize("value", ["0.5", "1", True, False, None, float("nan")])
def test_confidence_rejects_non_numbers_and_booleans(value):
    from pydantic import ValidationError

    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["confidence"] = value
    with pytest.raises(ValidationError):
        AssistantDraft.model_validate(payload)


@pytest.mark.parametrize("value", [float("inf"), float("-inf")])
def test_confidence_requires_a_finite_number(value):
    from pydantic import ValidationError

    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["confidence"] = value
    with pytest.raises(ValidationError):
        AssistantDraft.model_validate(payload)


@pytest.mark.parametrize("value", [True, False])
def test_needs_ticket_accepts_actual_booleans(value):
    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["needs_ticket"] = value
    payload["ticket_draft"] = (
        {"title": "t", "body": "b", "severity": "low"} if value else None
    )
    assert AssistantDraft.model_validate(payload).needs_ticket is value


@pytest.mark.parametrize("value", [1, 0, "true", "false", "1", 1.0, None])
def test_needs_ticket_rejects_boolean_like_values(value):
    from pydantic import ValidationError

    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["needs_ticket"] = value
    with pytest.raises(ValidationError):
        AssistantDraft.model_validate(payload)


@pytest.mark.parametrize("field", ["chunk_id", "quote"])
def test_claim_strings_must_be_actual_strings(field):
    from pydantic import ValidationError

    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["claims"][0][field] = 12345
    with pytest.raises(ValidationError):
        AssistantDraft.model_validate(payload)


def test_intent_enum_stays_exact():
    from pydantic import ValidationError

    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["intent"] = "Equipment_Question"
    with pytest.raises(ValidationError):
        AssistantDraft.model_validate(payload)


def test_ticket_draft_still_accepts_a_nested_mapping():
    """Strictness must not break the ordinary nested-object path."""
    from app.schemas import AssistantDraft

    payload = draft_payload()
    payload["needs_ticket"] = True
    payload["ticket_draft"] = {"title": "t", "body": "b", "severity": "high"}

    draft = AssistantDraft.model_validate(payload)
    assert draft.ticket_draft is not None
    assert draft.ticket_draft.severity == "high"


def test_runtime_wire_schema_is_the_precomputed_provider_constant():
    """One source of truth: the normal AssistantDraft path sends the module
    constant ITSELF, not a per-call re-derivation of it."""
    from app.llm import (
        ASSISTANT_DRAFT_SCHEMA,
        PROVIDER_ASSISTANT_DRAFT_SCHEMA,
        AnthropicLLM,
    )
    from tests.test_provider_failures import anthropic_message

    captured: dict = {}

    class Messages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return anthropic_message(
                stop_reason="end_turn", content=[{"type": "text", "text": "{}"}]
            )

    class Client:
        def __init__(self) -> None:
            self.messages = Messages()

    AnthropicLLM(client=Client()).complete(
        system="s", user="u", schema=ASSISTANT_DRAFT_SCHEMA
    )

    sent = captured["output_config"]["format"]["schema"]
    # Identity, not merely equality: no per-call transform_schema() work.
    assert sent is PROVIDER_ASSISTANT_DRAFT_SCHEMA
    assert sent == PROVIDER_ASSISTANT_DRAFT_SCHEMA


def test_arbitrary_supplied_schema_is_still_sanitized():
    """The boundary still holds for a schema that is not the pinned constant:
    reuse/tests may pass their own, and it must not reach the wire raw."""
    from app.llm import AnthropicLLM
    from tests.test_provider_failures import anthropic_message

    captured: dict = {}

    class Messages:
        def create(self, **kwargs):
            captured.update(kwargs)
            return anthropic_message(
                stop_reason="end_turn", content=[{"type": "text", "text": "{}"}]
            )

    class Client:
        def __init__(self) -> None:
            self.messages = Messages()

    custom = {
        "type": "object",
        "properties": {"note": {"type": "string", "maxLength": 5}},
        "required": ["note"],
        "additionalProperties": False,
    }
    AnthropicLLM(client=Client()).complete(system="s", user="u", schema=custom)

    sent = captured["output_config"]["format"]["schema"]
    assert "maxLength" not in sent["properties"]["note"]
    assert custom["properties"]["note"]["maxLength"] == 5  # caller's copy intact


def test_internal_schema_documents_the_confidence_range():
    """The internal schema is the application contract on paper: confidence is
    a number in [0, 1], which Pydantic already enforces."""
    from app.llm import ASSISTANT_DRAFT_SCHEMA

    confidence = ASSISTANT_DRAFT_SCHEMA["properties"]["confidence"]
    assert confidence["type"] == "number"
    assert confidence["minimum"] == 0
    assert confidence["maximum"] == 1


def test_provider_schema_does_not_send_confidence_range_keywords():
    """minimum/maximum are not accepted structured-output keywords, so the
    transformation must move them out of keyword position."""
    from app.llm import PROVIDER_ASSISTANT_DRAFT_SCHEMA

    confidence = PROVIDER_ASSISTANT_DRAFT_SCHEMA["properties"]["confidence"]
    assert "minimum" not in confidence
    assert "maximum" not in confidence
    assert confidence["type"] == "number"


def test_pydantic_remains_the_confidence_enforcement_boundary():
    from pydantic import ValidationError

    from app.schemas import AssistantDraft

    for out_of_range in (1.5, -0.1):
        payload = draft_payload()
        payload["confidence"] = out_of_range
        with pytest.raises(ValidationError):
            AssistantDraft.model_validate(payload)
