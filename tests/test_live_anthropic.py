"""Explicitly opt-in, one-call Anthropic adapter smoke test.

This file is excluded from normal pytest by pyproject's `not live` default.
Selecting it explicitly incurs provider cost and still skips without a key.
"""

import json
import os

import anthropic
import pytest

from app.config import settings
from app.llm import ASSISTANT_DRAFT_SCHEMA, AnthropicLLM, SYSTEM_PROMPT
from app.schemas import AssistantDraft


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
def test_live_anthropic_adapter_returns_parseable_assistant_draft():
    client = anthropic.Anthropic(timeout=20.0, max_retries=0)
    adapter = AnthropicLLM(model=settings.cheap_model, client=client)

    result = adapter.complete(
        system=SYSTEM_PROMPT,
        user=(
            "Return a structured draft with intent=out_of_scope, no claims, "
            "confidence zero, needs_ticket=false, and ticket_draft=null."
        ),
        schema=ASSISTANT_DRAFT_SCHEMA,
    )

    AssistantDraft.model_validate(json.loads(result.text))
