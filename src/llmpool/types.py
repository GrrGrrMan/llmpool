from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field

JsonMode = Literal["json_schema", "json_object", "prompt"]
ResetPolicy = Literal["utc_midnight", "pacific_midnight", "rolling_24h"]
PrivacyLevel = Literal["zdr", "no_train", "trains"]
Sensitivity = Literal["public", "personal", "restricted"]

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PoolError(Exception):
    """Base exception for all llmpool errors."""


class ConfigError(PoolError):
    """Raised when pool.toml or environment configuration is invalid."""


class UnknownTierError(PoolError):
    """Raised when a caller requests a tier not defined in pool.toml."""


class SpendCapExceededError(PoolError):
    """Raised when paid fallback is blocked by paid_enabled or paid_daily_usd_cap."""


class PrivacyBlockedError(PoolError):
    """Raised when a request violates sensitivity/secret guardrails."""


class AllCandidatesExhaustedError(PoolError):
    """Raised when every candidate in a tier was skipped or failed."""

    def __init__(self, tier: str, attempts: list[tuple[str, str]]):
        self.tier = tier
        self.attempts = attempts
        details = "; ".join(f"{alias}: {reason}" for alias, reason in attempts) or "no candidates configured"
        super().__init__(f"All candidates exhausted for tier '{tier}': {details}")


# ---------------------------------------------------------------------------
# Configuration Models (strict: unknown TOML keys fail loudly)
# ---------------------------------------------------------------------------


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PoolSettings(_StrictModel):
    db_path: str = "data/llmpool.db"
    cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=604800, ge=0)
    default_timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries_per_candidate: int = Field(default=1, ge=0, le=5)
    max_candidates_per_call: int = Field(default=4, ge=1, le=20)
    log_prompts: bool = False
    paid_enabled: bool = False
    paid_daily_usd_cap: float = Field(default=0.0, ge=0.0)
    cooldown_429_seconds: int = Field(default=60, ge=1)
    cooldown_5xx_seconds: int = Field(default=45, ge=1)
    cooldown_auth_seconds: int = Field(default=3600, ge=1)


class ProviderConfig(_StrictModel):
    name: str = ""
    enabled: bool = True
    paid: bool = False
    base_url: str
    api_key_env: str
    json_mode: JsonMode = "json_object"
    privacy: PrivacyLevel = "no_train"
    timeout_seconds: float | None = Field(default=None, gt=0)
    default_headers: dict[str, str] = Field(default_factory=dict)

    # Populated at load time from environment (never written back to TOML/logs)
    api_key: str | None = Field(default=None, exclude=True, repr=False)
    missing_env_vars: list[str] = Field(default_factory=list, exclude=True)

    @property
    def is_ready(self) -> bool:
        return bool(self.enabled and self.api_key and not self.missing_env_vars)


class QuotaGroupConfig(_StrictModel):
    name: str = ""
    rpm: int | None = Field(default=None, ge=1)
    rpd: int | None = Field(default=None, ge=1)
    tpm: int | None = Field(default=None, ge=1)
    tpd: int | None = Field(default=None, ge=1)
    daily_neurons: float | None = Field(default=None, gt=0)
    reset: ResetPolicy = "utc_midnight"


class ModelConfig(_StrictModel):
    alias: str = ""
    provider: str
    model_id: str
    enabled: bool = True
    paid: bool = False
    quota_group: str | None = None

    rpm: int | None = Field(default=None, ge=1)
    rpd: int | None = Field(default=None, ge=1)
    tpm: int | None = Field(default=None, ge=1)
    tpd: int | None = Field(default=None, ge=1)
    reset: ResetPolicy = "utc_midnight"

    context_tokens: int = Field(default=32768, ge=256)
    max_output_tokens: int = Field(default=4096, ge=64)

    neurons_per_1m_in: float = Field(default=0.0, ge=0.0)
    neurons_per_1m_out: float = Field(default=0.0, ge=0.0)
    input_usd_per_1m: float = Field(default=0.0, ge=0.0)
    output_usd_per_1m: float = Field(default=0.0, ge=0.0)

    strip_think: bool = True
    vision: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)

    def estimate_neurons(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1_000_000.0) * self.neurons_per_1m_in + (
            output_tokens / 1_000_000.0
        ) * self.neurons_per_1m_out

    def estimate_cost_usd(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1_000_000.0) * self.input_usd_per_1m + (
            output_tokens / 1_000_000.0
        ) * self.output_usd_per_1m


class TierConfig(_StrictModel):
    name: str = ""
    candidates: list[str] = Field(default_factory=list)
    paid_fallback: list[str] = Field(default_factory=list)


class PoolConfig(_StrictModel):
    pool: PoolSettings = Field(default_factory=PoolSettings)
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    quota_groups: dict[str, QuotaGroupConfig] = Field(default_factory=dict)
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    tiers: dict[str, TierConfig] = Field(default_factory=dict)

    resolved_db_path: str = Field(default="", exclude=True)
    config_path: str = Field(default="", exclude=True)

    def get_tier(self, tier_name: str) -> TierConfig:
        tier = self.tiers.get(tier_name)
        if tier is None:
            available = ", ".join(sorted(self.tiers)) or "none"
            raise UnknownTierError(f"Unknown tier '{tier_name}'. Available tiers: {available}")
        return tier

    def get_model(self, alias: str) -> ModelConfig:
        return self.models[alias]

    def get_provider(self, model: ModelConfig) -> ProviderConfig:
        return self.providers[model.provider]

    def get_quota_group(self, model: ModelConfig) -> QuotaGroupConfig | None:
        if not model.quota_group:
            return None
        return self.quota_groups.get(model.quota_group)

    def is_model_paid(self, model: ModelConfig) -> bool:
        return model.paid or self.providers[model.provider].paid


# ---------------------------------------------------------------------------
# Runtime Types
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class QuotaDecision:
    allowed: bool
    reason: str = ""


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    neurons: float = 0.0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(slots=True)
class PoolResponse(Generic[T]):
    data: T
    raw_text: str
    tier: str
    model_alias: str
    provider: str
    model_id: str
    cache_hit: bool
    usage: Usage
    latency_ms: int
    attempts: list[tuple[str, str]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)