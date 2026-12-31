from __future__ import annotations

import email.utils
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from llmpool.db import PoolDB
from llmpool.types import (
    ModelConfig,
    PoolConfig,
    QuotaDecision,
    ResetPolicy,
    Usage,
)

PAID_SCOPE_KEY = "paid:global"

try:
    _PACIFIC_TZ: timezone | ZoneInfo | None = ZoneInfo("America/Los_Angeles")
except ZoneInfoNotFoundError:
    _PACIFIC_TZ = None


def _nth_sunday(year: int, month: int, n: int) -> int:
    """Return day-of-month for the nth Sunday (1-indexed) of the given month."""
    first = datetime(year, month, 1)
    offset = (6 - first.weekday()) % 7
    return 1 + offset + (n - 1) * 7


def _us_pacific_offset(utc_dt: datetime) -> timedelta:
    """Pure-stdlib US Pacific DST offset fallback (used only if Windows lacks tzdata)."""
    year = utc_dt.year
    # DST starts 2nd Sunday of March at 02:00 PST (10:00 UTC)
    dst_start_utc = datetime(year, 3, _nth_sunday(year, 3, 2), 10, 0, tzinfo=timezone.utc)
    # DST ends 1st Sunday of November at 02:00 PDT (09:00 UTC)
    dst_end_utc = datetime(year, 11, _nth_sunday(year, 11, 1), 9, 0, tzinfo=timezone.utc)
    if dst_start_utc <= utc_dt < dst_end_utc:
        return timedelta(hours=-7)
    return timedelta(hours=-8)


def window_start_ts(policy: ResetPolicy, now_ts: float) -> float:
    """Compute the epoch timestamp marking the start of the active daily quota window."""
    if policy == "rolling_24h":
        return now_ts - 86400.0

    utc_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
    if policy == "utc_midnight":
        start = datetime(utc_dt.year, utc_dt.month, utc_dt.day, tzinfo=timezone.utc)
        return start.timestamp()

    # pacific_midnight
    if _PACIFIC_TZ is not None:
        local_dt = utc_dt.astimezone(_PACIFIC_TZ)
        local_start = datetime(local_dt.year, local_dt.month, local_dt.day, tzinfo=_PACIFIC_TZ)
        return local_start.astimezone(timezone.utc).timestamp()

    # Fallback when system tzdata is absent (e.g., minimal Windows Python install)
    offset = _us_pacific_offset(utc_dt)
    local_dt = utc_dt.astimezone(timezone(offset))
    local_midnight_utc_guess = datetime(local_dt.year, local_dt.month, local_dt.day, tzinfo=timezone(offset)).astimezone(
        timezone.utc
    )
    # Re-evaluate offset right at local midnight to stay accurate on DST transition days
    refined_offset = _us_pacific_offset(local_midnight_utc_guess)
    return datetime(local_dt.year, local_dt.month, local_dt.day, tzinfo=timezone(refined_offset)).timestamp()


def model_scope_key(model_alias: str) -> str:
    return f"model:{model_alias}"


def provider_scope_key(provider_name: str) -> str:
    return f"provider:{provider_name}"


def group_scope_key(group_name: str) -> str:
    return f"group:{group_name}"


def parse_retry_after(header_value: str | None, *, now_ts: float | None = None) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) into positive delay seconds."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None

    try:
        seconds = float(raw)
        return max(1.0, seconds) if seconds > 0 else 1.0
    except ValueError:
        pass

    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = time.time() if now_ts is None else now_ts
        delta = dt.timestamp() - now
        return max(1.0, delta)
    except (TypeError, ValueError):
        return None


class QuotaTracker:
    """Pre-flight RPM/TPM/RPD/neuron/spend admission guard and cooldown tracker."""

    def __init__(self, db: PoolDB, config: PoolConfig):
        self._db = db
        self._cfg = config

    def _window_totals(self, scope_key: str, since_ts: float) -> tuple[int, int, float, float]:
        row = self._db.query_one(
            """
            SELECT
                COALESCE(SUM(requests), 0) AS reqs,
                COALESCE(SUM(input_tokens + output_tokens), 0) AS tokens,
                COALESCE(SUM(neurons), 0.0) AS neurons,
                COALESCE(SUM(cost_usd), 0.0) AS cost_usd
            FROM usage_events
            WHERE scope_key = ? AND ts >= ?;
            """,
            (scope_key, since_ts),
        )
        if row is None:
            return (0, 0, 0.0, 0.0)
        return (int(row["reqs"]), int(row["tokens"]), float(row["neurons"]), float(row["cost_usd"]))

    def _active_cooldown(self, scope_key: str, now_ts: float) -> tuple[float, str] | None:
        row = self._db.query_one(
            "SELECT until_ts, reason FROM cooldowns WHERE scope_key = ? AND until_ts > ?;",
            (scope_key, now_ts),
        )
        if row is None:
            return None
        return (float(row["until_ts"]) - now_ts, str(row["reason"]))

    def check(
        self,
        model: ModelConfig,
        estimated_input_tokens: int,
        *,
        estimated_output_tokens: int = 256,
        require_vision: bool = False,
        allowed_privacy: frozenset[str] | None = None,
        now_ts: float | None = None,
    ) -> QuotaDecision:
        """Return whether a request can be dispatched to this model right now."""
        now = time.time() if now_ts is None else now_ts
        provider = self._cfg.get_provider(model)

        if not provider.enabled:
            return QuotaDecision(False, f"provider '{provider.name}' disabled")
        if not provider.is_ready:
            missing = ", ".join(provider.missing_env_vars) or "api key"
            return QuotaDecision(False, f"provider '{provider.name}' missing env: {missing}")
        if not model.enabled:
            return QuotaDecision(False, "model disabled")
        if allowed_privacy is not None and provider.privacy not in allowed_privacy:
            return QuotaDecision(False, f"provider privacy '{provider.privacy}' blocked for sensitivity")
        if require_vision and not model.vision:
            return QuotaDecision(False, "model lacks vision support")
        if estimated_input_tokens > model.context_tokens:
            return QuotaDecision(
                False,
                f"prompt ~{estimated_input_tokens} tok exceeds context {model.context_tokens}",
            )

        # Paid guardrails
        if self._cfg.is_model_paid(model):
            if not self._cfg.pool.paid_enabled:
                return QuotaDecision(False, "paid models disabled (pool.paid_enabled=false)")
            cap = self._cfg.pool.paid_daily_usd_cap
            if cap <= 0.0:
                return QuotaDecision(False, "paid daily USD cap is $0.00")
            day_start = window_start_ts("utc_midnight", now)
            _, _, _, spent = self._window_totals(PAID_SCOPE_KEY, day_start)
            est_cost = model.estimate_cost_usd(estimated_input_tokens, estimated_output_tokens)
            if spent + est_cost > cap:
                return QuotaDecision(
                    False,
                    f"paid daily cap exceeded (spent=${spent:.4f}, est=${est_cost:.4f}, cap=${cap:.2f})",
                )

        # Active cooldown checks (provider, model, shared quota group)
        cooldown_scopes = [provider_scope_key(provider.name), model_scope_key(model.alias)]
        group = self._cfg.get_quota_group(model)
        if group is not None:
            cooldown_scopes.append(group_scope_key(group.name))

        for scope in cooldown_scopes:
            active = self._active_cooldown(scope, now)
            if active is not None:
                rem, reason = active
                return QuotaDecision(False, f"cooldown on {scope} ({rem:.0f}s left: {reason})")

        minute_ago = now - 60.0

        # Per-model limits
        m_scope = model_scope_key(model.alias)
        if model.rpm is not None or model.tpm is not None:
            m_reqs_1m, m_tok_1m, _, _ = self._window_totals(m_scope, minute_ago)
            if model.rpm is not None and m_reqs_1m >= model.rpm:
                return QuotaDecision(False, f"model RPM reached ({m_reqs_1m}/{model.rpm})")
            if model.tpm is not None and (m_tok_1m + estimated_input_tokens > model.tpm):
                return QuotaDecision(
                    False,
                    f"model TPM pre-flight skip ({m_tok_1m}+{estimated_input_tokens}>{model.tpm})",
                )

        if model.rpd is not None or model.tpd is not None:
            m_start = window_start_ts(model.reset, now)
            m_reqs_d, m_tok_d, _, _ = self._window_totals(m_scope, m_start)
            if model.rpd is not None and m_reqs_d >= model.rpd:
                return QuotaDecision(False, f"model RPD reached ({m_reqs_d}/{model.rpd})")
            if model.tpd is not None and (m_tok_d + estimated_input_tokens > model.tpd):
                return QuotaDecision(
                    False,
                    f"model TPD pre-flight skip ({m_tok_d}+{estimated_input_tokens}>{model.tpd})",
                )

        # Shared quota group limits
        if group is not None:
            g_scope = group_scope_key(group.name)
            if group.rpm is not None or group.tpm is not None:
                g_reqs_1m, g_tok_1m, _, _ = self._window_totals(g_scope, minute_ago)
                if group.rpm is not None and g_reqs_1m >= group.rpm:
                    return QuotaDecision(False, f"group '{group.name}' RPM reached ({g_reqs_1m}/{group.rpm})")
                if group.tpm is not None and (g_tok_1m + estimated_input_tokens > group.tpm):
                    return QuotaDecision(
                        False,
                        f"group '{group.name}' TPM pre-flight skip ({g_tok_1m}+{estimated_input_tokens}>{group.tpm})",
                    )

            if group.rpd is not None or group.tpd is not None or group.daily_neurons is not None:
                g_start = window_start_ts(group.reset, now)
                g_reqs_d, g_tok_d, g_neurons_d, _ = self._window_totals(g_scope, g_start)
                if group.rpd is not None and g_reqs_d >= group.rpd:
                    return QuotaDecision(False, f"group '{group.name}' RPD reached ({g_reqs_d}/{group.rpd})")
                if group.tpd is not None and (g_tok_d + estimated_input_tokens > group.tpd):
                    return QuotaDecision(
                        False,
                        f"group '{group.name}' TPD pre-flight skip ({g_tok_d}+{estimated_input_tokens}>{group.tpd})",
                    )
                if group.daily_neurons is not None:
                    est_neurons = model.estimate_neurons(estimated_input_tokens, estimated_output_tokens)
                    if g_neurons_d + est_neurons > group.daily_neurons:
                        return QuotaDecision(
                            False,
                            f"group '{group.name}' neurons pre-flight skip "
                            f"({g_neurons_d:.0f}+{est_neurons:.0f}>{group.daily_neurons:.0f})",
                        )

        return QuotaDecision(True)

    def record_usage(
        self,
        model: ModelConfig,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        status: str = "ok",
        requests: int = 1,
        now_ts: float | None = None,
    ) -> Usage:
        """Persist usage against model, optional shared group, and paid ledger."""
        now = time.time() if now_ts is None else now_ts
        neurons = model.estimate_neurons(input_tokens, output_tokens)
        cost_usd = model.estimate_cost_usd(input_tokens, output_tokens) if self._cfg.is_model_paid(model) else 0.0

        rows: list[tuple[Any, ...]] = [
            (
                now,
                "model",
                model_scope_key(model.alias),
                model.provider,
                model.alias,
                int(requests),
                int(input_tokens),
                int(output_tokens),
                neurons,
                cost_usd,
                status,
            )
        ]

        group = self._cfg.get_quota_group(model)
        if group is not None:
            rows.append(
                (
                    now,
                    "group",
                    group_scope_key(group.name),
                    model.provider,
                    model.alias,
                    int(requests),
                    int(input_tokens),
                    int(output_tokens),
                    neurons,
                    cost_usd,
                    status,
                )
            )

        if self._cfg.is_model_paid(model) and cost_usd > 0.0:
            rows.append(
                (
                    now,
                    "paid",
                    PAID_SCOPE_KEY,
                    model.provider,
                    model.alias,
                    0,
                    int(input_tokens),
                    int(output_tokens),
                    0.0,
                    cost_usd,
                    status,
                )
            )

        with self._db.tx() as conn:
            conn.executemany(
                """
                INSERT INTO usage_events (
                    ts, scope_type, scope_key, provider, model_alias,
                    requests, input_tokens, output_tokens, neurons, cost_usd, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )

        return Usage(
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            neurons=neurons,
            cost_usd=cost_usd,
        )

    def set_cooldown(
        self,
        scope_key: str,
        seconds: float,
        reason: str,
        *,
        backoff: bool = False,
        max_seconds: float = 1800.0,
        now_ts: float | None = None,
    ) -> float:
        """Bench a scope key for at least `seconds`, optionally doubling on repeat failures."""
        now = time.time() if now_ts is None else now_ts
        base_duration = max(1.0, float(seconds))

        with self._db.tx() as conn:
            existing = conn.execute(
                "SELECT until_ts, failures FROM cooldowns WHERE scope_key = ?;",
                (scope_key,),
            ).fetchone()
            if existing is None:
                failures = 1
            else:
                failures = int(existing["failures"]) + 1

            duration = base_duration
            if backoff and failures > 1:
                duration = min(float(max_seconds), base_duration * (2 ** min(failures - 1, 5)))
            target_until = now + duration
            until_ts = target_until if existing is None else max(float(existing["until_ts"]), target_until)

            conn.execute(
                """
                INSERT INTO cooldowns (scope_key, until_ts, reason, failures, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scope_key) DO UPDATE SET
                    until_ts = excluded.until_ts,
                    reason = excluded.reason,
                    failures = excluded.failures,
                    updated_at = excluded.updated_at;
                """,
                (scope_key, until_ts, reason[:200], failures, now),
            )
        return until_ts

    def clear_cooldown(self, scope_key: str) -> None:
        self._db.execute("DELETE FROM cooldowns WHERE scope_key = ?;", (scope_key,))

    def snapshot_status(self, *, now_ts: float | None = None) -> dict[str, Any]:
        """Return current quota utilization and cooldowns for CLI/monitoring output."""
        now = time.time() if now_ts is None else now_ts
        groups_info: list[dict[str, Any]] = []
        for gname, group in sorted(self._cfg.quota_groups.items()):
            g_scope = group_scope_key(gname)
            g_start = window_start_ts(group.reset, now)
            reqs_d, tok_d, neurons_d, _ = self._window_totals(g_scope, g_start)
            reqs_1m, _, _, _ = self._window_totals(g_scope, now - 60.0)
            cool = self._active_cooldown(g_scope, now)
            groups_info.append(
                {
                    "name": gname,
                    "reset": group.reset,
                    "rpm_used": reqs_1m,
                    "rpm_limit": group.rpm,
                    "rpd_used": reqs_d,
                    "rpd_limit": group.rpd,
                    "tpd_used": tok_d,
                    "tpd_limit": group.tpd,
                    "neurons_used": round(neurons_d, 1),
                    "neurons_limit": group.daily_neurons,
                    "cooldown_seconds": round(cool[0], 1) if cool else 0.0,
                    "cooldown_reason": cool[1] if cool else "",
                }
            )

        models_info: list[dict[str, Any]] = []
        for alias, model in sorted(self._cfg.models.items()):
            provider = self._cfg.get_provider(model)
            m_scope = model_scope_key(alias)
            m_start = window_start_ts(model.reset, now)
            reqs_d, tok_d, _, _ = self._window_totals(m_scope, m_start)
            reqs_1m, tok_1m, _, _ = self._window_totals(m_scope, now - 60.0)
            cool = self._active_cooldown(m_scope, now) or self._active_cooldown(
                provider_scope_key(provider.name), now
            )
            models_info.append(
                {
                    "alias": alias,
                    "provider": provider.name,
                    "ready": provider.is_ready and model.enabled,
                    "paid": self._cfg.is_model_paid(model),
                    "privacy": provider.privacy,
                    "quota_group": model.quota_group,
                    "rpm_used": reqs_1m,
                    "rpm_limit": model.rpm,
                    "tpm_used": tok_1m,
                    "tpm_limit": model.tpm,
                    "rpd_used": reqs_d,
                    "rpd_limit": model.rpd,
                    "tpd_used": tok_d,
                    "tpd_limit": model.tpd,
                    "cooldown_seconds": round(cool[0], 1) if cool else 0.0,
                    "cooldown_reason": cool[1] if cool else "",
                }
            )

        day_start = window_start_ts("utc_midnight", now)
        _, _, _, paid_spent = self._window_totals(PAID_SCOPE_KEY, day_start)
        return {
            "groups": groups_info,
            "models": models_info,
            "paid_enabled": self._cfg.pool.paid_enabled,
            "paid_spent_today_usd": round(paid_spent, 6),
            "paid_daily_usd_cap": self._cfg.pool.paid_daily_usd_cap,
        }