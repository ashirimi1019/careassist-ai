"""Typed configuration: model tiers, price table, thresholds, HMAC secret.

Instantiated once at import time so invalid configuration fails at boot
with a pydantic ValidationError, not mid-request.
"""

import secrets

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ModelPrice(BaseModel):
    """USD per million tokens."""

    input_usd_per_mtok: float = Field(gt=0)
    output_usd_per_mtok: float = Field(gt=0)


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

    max_model_calls_per_request: int = Field(default=3, ge=1)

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
    # repair call, the prior draft (capped by llm.DRAFT_MAX_TOKENS) and the
    # validation errors. Bounded, but strictly larger than the figure above.
    max_input_chars: int = Field(default=4000, ge=1)
    max_chunk_chars: int = Field(default=4000, ge=1)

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


settings = Settings()
