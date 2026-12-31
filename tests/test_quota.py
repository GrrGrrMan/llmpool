from datetime import datetime, timezone

from llmpool.db import PoolDB
from llmpool.quota import QuotaTracker, parse_retry_after, provider_scope_key, window_start_ts
from llmpool.types import (
    ModelConfig,
    PoolConfig,
    PoolSettings,
    ProviderConfig,
    QuotaGroupConfig,
    TierConfig,
)


def _make_config(*, paid_enabled: bool = False, paid_daily_usd_cap: float = 0.0) -> PoolConfig:
    providers = {
        "groq": ProviderConfig(
            name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            api_key="test-key",
        ),
        "cf": ProviderConfig(
            name="cf",
            base_url="https://api.cloudflare.com/client/v4/accounts/acc/ai/v1",
            api_key_env="CF_TOKEN",
            api_key="test-key",
        ),
        "paid_or": ProviderConfig(
            name="paid_or",
            paid=True,
            base_url="https://openrouter.ai/api/v1",
            api_key_env="OR_PAID",
            api_key="test-key",
        ),
    }
    groups = {
        "cf_pool": QuotaGroupConfig(name="cf_pool", daily_neurons=100.0, reset="utc_midnight"),
    }
    models = {
        "groq/small": ModelConfig(
            alias="groq/small",
            provider="groq",
            model_id="qwen",
            rpm=2,
            rpd=3,
            tpm=8000,
            tpd=20000,
            reset="utc_midnight",
        ),
        "cf/a": ModelConfig(
            alias="cf/a",
            provider="cf",
            model_id="@cf/a",
            quota_group="cf_pool",
            neurons_per_1m_in=1_000_000.0,
            neurons_per_1m_out=1_000_000.0,
        ),
        "cf/b": ModelConfig(
            alias="cf/b",
            provider="cf",
            model_id="@cf/b",
            quota_group="cf_pool",
            neurons_per_1m_in=1_000_000.0,
            neurons_per_1m_out=1_000_000.0,
        ),
        "paid_or/ds": ModelConfig(
            alias="paid_or/ds",
            provider="paid_or",
            model_id="deepseek",
            paid=True,
            input_usd_per_1m=1.0,
            output_usd_per_1m=1.0,
        ),
    }
    return PoolConfig(
        pool=PoolSettings(paid_enabled=paid_enabled, paid_daily_usd_cap=paid_daily_usd_cap),
        providers=providers,
        quota_groups=groups,
        models=models,
        tiers={"fast": TierConfig(name="fast", candidates=["groq/small"])},
    )


def test_preflight_tpm_skips_oversized_prompt() -> None:
    cfg = _make_config()
    with PoolDB(":memory:") as db:
        q = QuotaTracker(db, cfg)
        decision = q.check(cfg.get_model("groq/small"), estimated_input_tokens=9500, now_ts=1_700_000_000.0)
        assert decision.allowed is False
        assert "TPM pre-flight" in decision.reason


def test_rpm_and_rpd_reset_on_utc_midnight() -> None:
    cfg = _make_config()
    t_late = datetime(2026, 12, 30, 23, 55, 0, tzinfo=timezone.utc).timestamp()
    t_next_day = datetime(2026, 12, 31, 0, 5, 0, tzinfo=timezone.utc).timestamp()

    with PoolDB(":memory:") as db:
        q = QuotaTracker(db, cfg)
        m = cfg.get_model("groq/small")

        q.record_usage(m, input_tokens=100, output_tokens=20, now_ts=t_late)
        q.record_usage(m, input_tokens=100, output_tokens=20, now_ts=t_late + 5)
        # RPM=2 reached within same minute
        assert q.check(m, 100, now_ts=t_late + 10).allowed is False

        # One minute later (still same day): 3rd request allowed
        assert q.check(m, 100, now_ts=t_late + 70).allowed is True
        q.record_usage(m, input_tokens=100, output_tokens=20, now_ts=t_late + 70)
        # RPD=3 reached
        assert q.check(m, 100, now_ts=t_late + 140).allowed is False

        # After UTC midnight: resets cleanly
        assert q.check(m, 100, now_ts=t_next_day).allowed is True


def test_shared_quota_group_neurons() -> None:
    cfg = _make_config()
    now = 1_767_139_200.0  # 2026-12-31 00:00:00 UTC
    with PoolDB(":memory:") as db:
        q = QuotaTracker(db, cfg)
        q.record_usage(cfg.get_model("cf/a"), input_tokens=50, output_tokens=30, now_ts=now + 10)
        # 80 neurons used out of 100; estimating 20 in + 10 out = 30 > 20 remaining
        decision = q.check(
            cfg.get_model("cf/b"),
            estimated_input_tokens=20,
            estimated_output_tokens=10,
            now_ts=now + 20,
        )
        assert decision.allowed is False
        assert "neurons pre-flight" in decision.reason


def test_paid_guardrails_and_provider_cooldown() -> None:
    now = 1_767_139_200.0
    cfg_blocked = _make_config(paid_enabled=False, paid_daily_usd_cap=0.0)
    with PoolDB(":memory:") as db:
        q = QuotaTracker(db, cfg_blocked)
        assert q.check(cfg_blocked.get_model("paid_or/ds"), 100, now_ts=now).allowed is False

    cfg_open = _make_config(paid_enabled=True, paid_daily_usd_cap=0.05)
    with PoolDB(":memory:") as db:
        q = QuotaTracker(db, cfg_open)
        m = cfg_open.get_model("paid_or/ds")
        q.record_usage(m, input_tokens=40_000, output_tokens=10_000, now_ts=now)  # $0.05 spent
        assert q.check(m, 100, estimated_output_tokens=100, now_ts=now + 5).allowed is False

        # Provider-wide cooldown blocks all models on that provider
        q.set_cooldown(provider_scope_key("groq"), 60, "auth 401", now_ts=now)
        assert q.check(cfg_open.get_model("groq/small"), 100, now_ts=now + 10).allowed is False
        q.clear_cooldown(provider_scope_key("groq"))
        assert q.check(cfg_open.get_model("groq/small"), 100, now_ts=now + 10).allowed is True


def test_parse_retry_after_and_pacific_window() -> None:
    assert parse_retry_after("42") == 42.0
    assert parse_retry_after(None) is None
    assert parse_retry_after("invalid") is None

    # 2026-12-31 07:30 UTC is 2026-12-30 23:30 PST (UTC-8)
    ts = datetime(2026, 12, 31, 7, 30, 0, tzinfo=timezone.utc).timestamp()
    start_utc = window_start_ts("utc_midnight", ts)
    start_pst = window_start_ts("pacific_midnight", ts)
    assert datetime.fromtimestamp(start_utc, tz=timezone.utc).hour == 0
    assert datetime.fromtimestamp(start_utc, tz=timezone.utc).day == 31
    assert datetime.fromtimestamp(start_pst, tz=timezone.utc) == datetime(
        2026, 12, 30, 8, 0, 0, tzinfo=timezone.utc
    )