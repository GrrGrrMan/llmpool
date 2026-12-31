from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, TypeVar

import openai
from pydantic import BaseModel, ValidationError

from llmpool.cache import ResponseCache, compute_cache_key
from llmpool.db import PoolDB
from llmpool.quota import (
    QuotaTracker,
    model_scope_key,
    parse_retry_after,
    provider_scope_key,
)
from llmpool.redact import (
    ALLOWED_PRIVACY_BY_SENSITIVITY,
    RedactionSession,
    collect_env_secrets,
)
from llmpool.sanitize import (
    build_prompt_preview,
    estimate_messages_tokens,
    estimate_tokens,
    extract_json_text,
    has_vision_content,
    strip_think_tags,
)
from collections.abc import Mapping

from llmpool.types import (
    AllCandidatesExhaustedError,
    JsonMode,
    ModelConfig,
    PoolConfig,
    PoolResponse,
    PrivacyBlockedError,
    ProviderConfig,
    Sensitivity,
    Usage,
)

T = TypeVar("T", bound=BaseModel)


def _default_client_factory(provider: ProviderConfig, timeout_seconds: float) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=provider.base_url,
        api_key=provider.api_key or "",
        timeout=provider.timeout_seconds or timeout_seconds,
        max_retries=0,  # llmpool handles retries/failover directly to protect free RPD limits
        default_headers=provider.default_headers or None,
    )


def _extract_retry_after(err: Exception, now_ts: float) -> float | None:
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    val = headers.get("retry-after") or headers.get("Retry-After")
    return parse_retry_after(val, now_ts=now_ts)


def _extract_usage_tokens(completion: Any, fallback_in: int, output_text: str) -> tuple[int, int]:
    usage = getattr(completion, "usage", None)
    if usage is not None:
        prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        if prompt_tok > 0 or comp_tok > 0:
            return prompt_tok, comp_tok
    return fallback_in, estimate_tokens(output_text)


def _extract_message_text(completion: Any) -> str:
    choices = getattr(completion, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    if message is None:
        return ""
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content or "")


def _inject_json_instruction(
    messages: list[dict[str, Any]],
    schema_name: str,
    schema_json: str,
) -> list[dict[str, Any]]:
    instruction = (
        f"Respond with ONLY a single valid JSON object matching schema '{schema_name}'. "
        "Do not include markdown code fences, commentary, or extra keys.\n"
        f"JSON Schema: {schema_json}"
    )
    copied = [dict(m) for m in messages]
    if copied and copied[0].get("role") == "system" and isinstance(copied[0].get("content"), str):
        copied[0]["content"] = f"{copied[0]['content'].rstrip()}\n\n{instruction}"
    else:
        copied.insert(0, {"role": "system", "content": instruction})
    return copied


def _build_response_format(
    json_mode: JsonMode,
    schema_name: str,
    schema_dict: dict[str, Any],
) -> dict[str, Any] | None:
    if json_mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema_dict,
                "strict": False,
            },
        }
    if json_mode == "json_object":
        return {"type": "json_object"}
    return None


def _is_response_format_error(err: Exception) -> bool:
    msg = str(err).lower()
    return "response_format" in msg or "json_schema" in msg or "json_object" in msg


class PoolRouter:
    """Core failover router combining cache, pre-flight quota checks, retries, and logging."""

    def __init__(
        self,
        config: PoolConfig,
        db: PoolDB,
        *,
        client_factory: Callable[[ProviderConfig, float], Any] | None = None,
        clock: Callable[[], float] = time.time,
    ):
        self.config = config
        self.db = db
        self.cache = ResponseCache(db)
        self.quota = QuotaTracker(db, config)
        self._client_factory = client_factory or _default_client_factory
        self._clock = clock
        self._clients: dict[str, Any] = {}
        self._env_secrets = collect_env_secrets(config.providers)

    def _get_client(self, provider: ProviderConfig) -> Any:
        client = self._clients.get(provider.name)
        if client is None:
            client = self._client_factory(provider, self.config.pool.default_timeout_seconds)
            self._clients[provider.name] = client
        return client

    def _log_call(
        self,
        *,
        tier: str,
        model_alias: str,
        provider: str,
        model_id: str,
        status: str,
        cache_hit: bool,
        latency_ms: int,
        usage: Usage,
        error_summary: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        now_ts: float,
    ) -> None:
        preview = None
        if self.config.pool.log_prompts and messages is not None:
            preview = build_prompt_preview(messages)
        self.db.execute(
            """
            INSERT INTO call_logs (
                ts, tier, model_alias, provider, model_id, status,
                cache_hit, latency_ms, input_tokens, output_tokens,
                neurons, cost_usd, error_summary, prompt_preview
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                now_ts,
                tier,
                model_alias,
                provider,
                model_id,
                status,
                1 if cache_hit else 0,
                int(latency_ms),
                int(usage.input_tokens),
                int(usage.output_tokens),
                float(usage.neurons),
                float(usage.cost_usd),
                error_summary[:300] if error_summary else None,
                preview,
            ),
        )

    def _classify_and_cooldown(
        self,
        err: Exception,
        model: ModelConfig,
        provider: ProviderConfig,
        now_ts: float,
    ) -> str:
        """Record cooldown for transient/auth failures and return normalized status string."""
        if isinstance(err, openai.RateLimitError):
            delay = _extract_retry_after(err, now_ts) or float(self.config.pool.cooldown_429_seconds)
            self.quota.set_cooldown(model_scope_key(model.alias), delay, "429 rate limit", now_ts=now_ts)
            return "429"
        if isinstance(err, (openai.AuthenticationError, openai.PermissionDeniedError)):
            self.quota.set_cooldown(
                provider_scope_key(provider.name),
                float(self.config.pool.cooldown_auth_seconds),
                f"auth {getattr(err, 'status_code', '')}".strip(),
                now_ts=now_ts,
            )
            return "auth"
        if isinstance(err, (openai.APITimeoutError, openai.APIConnectionError)):
            self.quota.set_cooldown(
                model_scope_key(model.alias),
                float(self.config.pool.cooldown_5xx_seconds),
                "timeout/connection",
                backoff=True,
                now_ts=now_ts,
            )
            return "timeout"
        if isinstance(err, openai.APIStatusError):
            status_code = getattr(err, "status_code", 0) or 0
            if status_code in (404, 410):
                self.quota.set_cooldown(
                    model_scope_key(model.alias),
                    86400.0,
                    f"http {status_code} unavailable/retired",
                    now_ts=now_ts,
                )
                return f"http_{status_code}"
            if status_code >= 500:
                delay = _extract_retry_after(err, now_ts) or float(self.config.pool.cooldown_5xx_seconds)
                self.quota.set_cooldown(
                    model_scope_key(model.alias),
                    delay,
                    f"http {status_code}",
                    backoff=True,
                    now_ts=now_ts,
                )
                return "5xx"
        return "error"

    def _candidate_list(self, tier_name: str, *, allow_paid_fallback: bool) -> list[str]:
        tier = self.config.get_tier(tier_name)
        ordered = list(tier.candidates)
        if allow_paid_fallback and self.config.pool.paid_enabled and tier.paid_fallback:
            ordered.extend(tier.paid_fallback)
        return ordered

    def _invoke_completion(
        self,
        *,
        client: Any,
        model: ModelConfig,
        provider: ProviderConfig,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": model.model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if model.extra_body:
            kwargs["extra_body"] = model.extra_body
        try:
            return client.chat.completions.create(**kwargs)
        except openai.BadRequestError as err:
            # Some OpenAI-compat providers reject json_schema/json_object despite docs.
            if response_format is not None and _is_response_format_error(err):
                kwargs.pop("response_format", None)
                return client.chat.completions.create(**kwargs)
            raise

    def complete_json(
        self,
        tier: str,
        messages: list[dict[str, Any]],
        response_model: type[T],
        *,
        schema_version: str = "1",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        cache: bool | None = None,
        cache_ttl: int | None = None,
        allow_paid_fallback: bool = True,
        extra_cache_key: dict[str, Any] | None = None,
        sensitivity: Sensitivity = "personal",
        custom_terms: Mapping[str, str] | None = None,
        scrub_pii: bool | None = None,
        block_on_secret: bool = False,
    ) -> PoolResponse[T]:
        use_cache = self.config.pool.cache_enabled if cache is None else cache
        ttl = self.config.pool.cache_ttl_seconds if cache_ttl is None else cache_ttl
        schema_dict = response_model.model_json_schema()
        schema_name = response_model.__name__
        schema_json = json.dumps(schema_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        needs_vision = has_vision_content(messages)
        if sensitivity == "restricted" and needs_vision:
            raise PrivacyBlockedError("Restricted sensitivity forbids sending images (cannot scrub text in pixels)")

        allowed_privacy = ALLOWED_PRIVACY_BY_SENSITIVITY[sensitivity]
        effective_scrub_pii = (sensitivity != "public") if scrub_pii is None else scrub_pii
        redactor = RedactionSession()
        safe_messages = redactor.scrub_messages(
            messages,
            env_secrets=self._env_secrets,
            custom_terms=custom_terms,
            scrub_pii=effective_scrub_pii,
            block_on_secret=block_on_secret,
        )
        now = self._clock()

        cache_key = compute_cache_key(
            tier=tier,
            messages=safe_messages,
            schema_version=schema_version,
            schema_name=schema_name,
            schema_json=schema_json,
            extra=extra_cache_key,
        )

        if use_cache:
            hit = self.cache.get(cache_key, now_ts=now)
            if hit is not None:
                try:
                    parsed = redactor.rehydrate_model(response_model.model_validate_json(hit.response_text))
                    usage = Usage(input_tokens=hit.input_tokens, output_tokens=hit.output_tokens)
                    self._log_call(
                        tier=tier,
                        model_alias=hit.model_alias,
                        provider="cache",
                        model_id="cache",
                        status="ok",
                        cache_hit=True,
                        latency_ms=0,
                        usage=usage,
                        messages=safe_messages,
                        now_ts=now,
                    )
                    return PoolResponse(
                        data=parsed,
                        raw_text=hit.raw_text,
                        tier=tier,
                        model_alias=hit.model_alias,
                        provider="cache",
                        model_id="cache",
                        cache_hit=True,
                        usage=usage,
                        latency_ms=0,
                        meta={"secrets_redacted": redactor.secrets_redacted, "pii_redacted": redactor.pii_redacted},
                    )
                except ValidationError:
                    # Cached entry no longer matches updated Python schema; treat as miss.
                    pass

        prepared_messages = _inject_json_instruction(safe_messages, schema_name, schema_json)
        est_input = estimate_messages_tokens(prepared_messages)
        attempts: list[tuple[str, str]] = []
        candidates_tried = 0
        max_candidates = self.config.pool.max_candidates_per_call

        for alias in self._candidate_list(tier, allow_paid_fallback=allow_paid_fallback):
            if candidates_tried >= max_candidates:
                break

            model = self.config.get_model(alias)
            provider = self.config.get_provider(model)
            now = self._clock()

            decision = self.quota.check(
                model,
                est_input,
                estimated_output_tokens=min(max_tokens or 512, model.max_output_tokens, 512),
                require_vision=needs_vision,
                allowed_privacy=allowed_privacy,
                now_ts=now,
            )
            if not decision.allowed:
                attempts.append((alias, f"skip: {decision.reason}"))
                continue

            candidates_tried += 1
            client = self._get_client(provider)
            effective_max_tokens = min(max_tokens, model.max_output_tokens) if max_tokens else model.max_output_tokens
            response_format = _build_response_format(provider.json_mode, schema_name, schema_dict)
            working_messages = list(prepared_messages)
            total_usage = Usage()
            t0 = time.monotonic()

            for attempt_idx in range(self.config.pool.max_retries_per_candidate + 1):
                call_now = self._clock()
                try:
                    completion = self._invoke_completion(
                        client=client,
                        model=model,
                        provider=provider,
                        messages=working_messages,
                        temperature=temperature,
                        max_tokens=effective_max_tokens,
                        response_format=response_format,
                    )
                except Exception as err:
                    status = self._classify_and_cooldown(err, model, provider, call_now)
                    err_msg = f"{type(err).__name__}: {err}"
                    u = self.quota.record_usage(model, status=status, now_ts=call_now)
                    total_usage.cost_usd += u.cost_usd
                    attempts.append((alias, f"{status}: {str(err)[:120]}"))
                    self._log_call(
                        tier=tier,
                        model_alias=alias,
                        provider=provider.name,
                        model_id=model.model_id,
                        status=status,
                        cache_hit=False,
                        latency_ms=int((time.monotonic() - t0) * 1000),
                        usage=u,
                        error_summary=err_msg,
                        messages=messages,
                        now_ts=call_now,
                    )
                    break

                raw_text = _extract_message_text(completion)
                in_tok, out_tok = _extract_usage_tokens(completion, est_input, raw_text)
                cleaned_json = extract_json_text(raw_text, strip_think=model.strip_think)

                try:
                    parsed = response_model.model_validate_json(cleaned_json)
                except ValidationError as verr:
                    u = self.quota.record_usage(
                        model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        status="invalid_json",
                        now_ts=call_now,
                    )
                    total_usage.input_tokens += u.input_tokens
                    total_usage.output_tokens += u.output_tokens
                    total_usage.neurons += u.neurons
                    total_usage.cost_usd += u.cost_usd

                    short_err = str(verr).splitlines()[0][:140]
                    if attempt_idx < self.config.pool.max_retries_per_candidate:
                        working_messages.append({"role": "assistant", "content": raw_text or "{}"})
                        working_messages.append(
                            {
                                "role": "user",
                                "content": (
                                    f"Your previous output failed JSON schema validation: {short_err}\n"
                                    "Return ONLY the corrected valid JSON object matching the schema."
                                ),
                            }
                        )
                        continue

                    attempts.append((alias, f"invalid_json: {short_err}"))
                    self._log_call(
                        tier=tier,
                        model_alias=alias,
                        provider=provider.name,
                        model_id=model.model_id,
                        status="invalid_json",
                        cache_hit=False,
                        latency_ms=int((time.monotonic() - t0) * 1000),
                        usage=total_usage,
                        error_summary=short_err,
                        messages=messages,
                        now_ts=call_now,
                    )
                    break

                # Success!
                u = self.quota.record_usage(
                    model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    status="ok",
                    now_ts=call_now,
                )
                total_usage.input_tokens += u.input_tokens
                total_usage.output_tokens += u.output_tokens
                total_usage.neurons += u.neurons
                total_usage.cost_usd += u.cost_usd

                self.quota.clear_cooldown(model_scope_key(model.alias))
                self.quota.clear_cooldown(provider_scope_key(provider.name))

                canonical_json = parsed.model_dump_json()
                if use_cache:
                    self.cache.put(
                        cache_key,
                        tier=tier,
                        model_alias=alias,
                        schema_version=schema_version,
                        response_text=canonical_json,
                        raw_text=raw_text,
                        input_tokens=total_usage.input_tokens,
                        output_tokens=total_usage.output_tokens,
                        ttl_seconds=ttl,
                        now_ts=call_now,
                    )

                latency_ms = int((time.monotonic() - t0) * 1000)
                self._log_call(
                    tier=tier,
                    model_alias=alias,
                    provider=provider.name,
                    model_id=model.model_id,
                    status="ok",
                    cache_hit=False,
                    latency_ms=latency_ms,
                    usage=total_usage,
                    messages=messages,
                    now_ts=call_now,
                )
                return PoolResponse(
                    data=redactor.rehydrate_model(parsed),
                    raw_text=raw_text,
                    tier=tier,
                    model_alias=alias,
                    provider=provider.name,
                    model_id=model.model_id,
                    cache_hit=False,
                    usage=total_usage,
                    latency_ms=latency_ms,
                    attempts=attempts,
                    meta={
                        "sensitivity": sensitivity,
                        "secrets_redacted": redactor.secrets_redacted,
                        "pii_redacted": redactor.pii_redacted,
                    },
                )

        raise AllCandidatesExhaustedError(tier, attempts)

    def complete_text(
        self,
        tier: str,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        cache: bool | None = None,
        cache_ttl: int | None = None,
        allow_paid_fallback: bool = True,
        extra_cache_key: dict[str, Any] | None = None,
        sensitivity: Sensitivity = "personal",
        custom_terms: Mapping[str, str] | None = None,
        scrub_pii: bool | None = None,
        block_on_secret: bool = False,
    ) -> PoolResponse[str]:
        use_cache = self.config.pool.cache_enabled if cache is None else cache
        ttl = self.config.pool.cache_ttl_seconds if cache_ttl is None else cache_ttl
        needs_vision = has_vision_content(messages)
        if sensitivity == "restricted" and needs_vision:
            raise PrivacyBlockedError("Restricted sensitivity forbids sending images (cannot scrub text in pixels)")

        allowed_privacy = ALLOWED_PRIVACY_BY_SENSITIVITY[sensitivity]
        effective_scrub_pii = (sensitivity != "public") if scrub_pii is None else scrub_pii
        redactor = RedactionSession()
        safe_messages = redactor.scrub_messages(
            messages,
            env_secrets=self._env_secrets,
            custom_terms=custom_terms,
            scrub_pii=effective_scrub_pii,
            block_on_secret=block_on_secret,
        )
        now = self._clock()

        cache_key = compute_cache_key(
            tier=tier,
            messages=safe_messages,
            schema_version="text:1",
            extra=extra_cache_key,
        )

        if use_cache:
            hit = self.cache.get(cache_key, now_ts=now)
            if hit is not None:
                usage = Usage(input_tokens=hit.input_tokens, output_tokens=hit.output_tokens)
                self._log_call(
                    tier=tier,
                    model_alias=hit.model_alias,
                    provider="cache",
                    model_id="cache",
                    status="ok",
                    cache_hit=True,
                    latency_ms=0,
                    usage=usage,
                    messages=safe_messages,
                    now_ts=now,
                )
                return PoolResponse(
                    data=redactor.rehydrate_text(hit.response_text),
                    raw_text=hit.raw_text,
                    tier=tier,
                    model_alias=hit.model_alias,
                    provider="cache",
                    model_id="cache",
                    cache_hit=True,
                    usage=usage,
                    latency_ms=0,
                    meta={"secrets_redacted": redactor.secrets_redacted, "pii_redacted": redactor.pii_redacted},
                )

        est_input = estimate_messages_tokens(safe_messages)
        attempts: list[tuple[str, str]] = []
        candidates_tried = 0
        max_candidates = self.config.pool.max_candidates_per_call

        for alias in self._candidate_list(tier, allow_paid_fallback=allow_paid_fallback):
            if candidates_tried >= max_candidates:
                break

            model = self.config.get_model(alias)
            provider = self.config.get_provider(model)
            now = self._clock()

            decision = self.quota.check(
                model,
                est_input,
                estimated_output_tokens=min(max_tokens or 512, model.max_output_tokens, 512),
                require_vision=needs_vision,
                allowed_privacy=allowed_privacy,
                now_ts=now,
            )
            if not decision.allowed:
                attempts.append((alias, f"skip: {decision.reason}"))
                continue

            candidates_tried += 1
            client = self._get_client(provider)
            effective_max_tokens = min(max_tokens, model.max_output_tokens) if max_tokens else model.max_output_tokens
            t0 = time.monotonic()

            try:
                completion = self._invoke_completion(
                    client=client,
                    model=model,
                    provider=provider,
                    messages=safe_messages,
                    temperature=temperature,
                    max_tokens=effective_max_tokens,
                    response_format=None,
                )
            except Exception as err:
                call_now = self._clock()
                status = self._classify_and_cooldown(err, model, provider, call_now)
                u = self.quota.record_usage(model, status=status, now_ts=call_now)
                attempts.append((alias, f"{status}: {str(err)[:120]}"))
                self._log_call(
                    tier=tier,
                    model_alias=alias,
                    provider=provider.name,
                    model_id=model.model_id,
                    status=status,
                    cache_hit=False,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                    usage=u,
                    error_summary=f"{type(err).__name__}: {err}",
                    messages=messages,
                    now_ts=call_now,
                )
                continue

            call_now = self._clock()
            raw_text = _extract_message_text(completion)
            cleaned = strip_think_tags(raw_text) if model.strip_think else raw_text.strip()
            in_tok, out_tok = _extract_usage_tokens(completion, est_input, raw_text)
            u = self.quota.record_usage(
                model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                status="ok",
                now_ts=call_now,
            )
            self.quota.clear_cooldown(model_scope_key(model.alias))
            self.quota.clear_cooldown(provider_scope_key(provider.name))

            if use_cache:
                self.cache.put(
                    cache_key,
                    tier=tier,
                    model_alias=alias,
                    schema_version="text:1",
                    response_text=cleaned,
                    raw_text=raw_text,
                    input_tokens=u.input_tokens,
                    output_tokens=u.output_tokens,
                    ttl_seconds=ttl,
                    now_ts=call_now,
                )

            latency_ms = int((time.monotonic() - t0) * 1000)
            self._log_call(
                tier=tier,
                model_alias=alias,
                provider=provider.name,
                model_id=model.model_id,
                status="ok",
                cache_hit=False,
                latency_ms=latency_ms,
                usage=u,
                messages=messages,
                now_ts=call_now,
            )
            return PoolResponse(
                data=redactor.rehydrate_text(cleaned),
                raw_text=raw_text,
                tier=tier,
                model_alias=alias,
                provider=provider.name,
                model_id=model.model_id,
                cache_hit=False,
                usage=u,
                latency_ms=latency_ms,
                attempts=attempts,
                meta={
                    "sensitivity": sensitivity,
                    "secrets_redacted": redactor.secrets_redacted,
                    "pii_redacted": redactor.pii_redacted,
                },
            )

        raise AllCandidatesExhaustedError(tier, attempts)

    def close(self) -> None:
        for client in self._clients.values():
            close_fn = getattr(client, "close", None)
            if callable(close_fn):
                close_fn()
        self._clients.clear()