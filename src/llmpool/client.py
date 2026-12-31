from __future__ import annotations

import base64
import mimetypes
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from llmpool.config import load_config
from llmpool.db import PoolDB
from llmpool.router import PoolRouter
from llmpool.types import PoolConfig, PoolResponse, Sensitivity

T = TypeVar("T", bound=BaseModel)


def _encode_image_to_url(image: str | bytes | Path, *, mime_type: str | None = None) -> str:
    if isinstance(image, str):
        if image.startswith(("http://", "https://", "data:")):
            return image
        image = Path(image)

    if isinstance(image, Path):
        guessed = mime_type or mimetypes.guess_type(image.name)[0] or "image/jpeg"
        raw = image.read_bytes()
        encoded = base64.b64encode(raw).decode("ascii")
        return f"data:{guessed};base64,{encoded}"

    guessed = mime_type or "image/jpeg"
    encoded = base64.b64encode(image).decode("ascii")
    return f"data:{guessed};base64,{encoded}"


class PoolClient:
    """High-level facade for calling configured llmpool capability tiers."""

    def __init__(self, config: PoolConfig, db: PoolDB | None = None, *, owns_db: bool | None = None):
        self.config = config
        if db is None:
            self.db = PoolDB(config.resolved_db_path)
            self._owns_db = True
        else:
            self.db = db
            self._owns_db = False if owns_db is None else owns_db
        self.router = PoolRouter(config, self.db)

    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        *,
        env_path: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> PoolClient:
        cfg = load_config(config_path=config_path, env_path=env_path)
        if db_path is not None:
            cfg.resolved_db_path = str(Path(db_path).resolve())
        return cls(cfg)

    def complete_json(
        self,
        tier: str,
        messages: list[dict[str, Any]] | str,
        response_model: type[T],
        *,
        system: str | None = None,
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
        msg_list = self._coerce_messages(messages, system=system)
        return self.router.complete_json(
            tier=tier,
            messages=msg_list,
            response_model=response_model,
            schema_version=schema_version,
            temperature=temperature,
            max_tokens=max_tokens,
            cache=cache,
            cache_ttl=cache_ttl,
            allow_paid_fallback=allow_paid_fallback,
            extra_cache_key=extra_cache_key,
            sensitivity=sensitivity,
            custom_terms=custom_terms,
            scrub_pii=scrub_pii,
            block_on_secret=block_on_secret,
        )

    def complete_text(
        self,
        tier: str,
        messages: list[dict[str, Any]] | str,
        *,
        system: str | None = None,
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
        msg_list = self._coerce_messages(messages, system=system)
        return self.router.complete_text(
            tier=tier,
            messages=msg_list,
            temperature=temperature,
            max_tokens=max_tokens,
            cache=cache,
            cache_ttl=cache_ttl,
            allow_paid_fallback=allow_paid_fallback,
            extra_cache_key=extra_cache_key,
            sensitivity=sensitivity,
            custom_terms=custom_terms,
            scrub_pii=scrub_pii,
            block_on_secret=block_on_secret,
        )

    def complete_vision_json(
        self,
        tier: str,
        prompt: str,
        image: str | bytes | Path,
        response_model: type[T],
        *,
        mime_type: str | None = None,
        system: str | None = None,
        schema_version: str = "1",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        cache: bool | None = None,
        cache_ttl: int | None = None,
        allow_paid_fallback: bool = True,
        sensitivity: Sensitivity = "personal",
        custom_terms: Mapping[str, str] | None = None,
        scrub_pii: bool | None = None,
        block_on_secret: bool = False,
    ) -> PoolResponse[T]:
        image_url = _encode_image_to_url(image, mime_type=mime_type)
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        )
        return self.router.complete_json(
            tier=tier,
            messages=messages,
            response_model=response_model,
            schema_version=schema_version,
            temperature=temperature,
            max_tokens=max_tokens,
            cache=cache,
            cache_ttl=cache_ttl,
            allow_paid_fallback=allow_paid_fallback,
            sensitivity=sensitivity,
            custom_terms=custom_terms,
            scrub_pii=scrub_pii,
            block_on_secret=block_on_secret,
        )

    def status(self) -> dict[str, Any]:
        quota_snap = self.router.quota.snapshot_status()
        quota_snap["cache"] = self.router.cache.stats()
        quota_snap["providers"] = [
            {
                "name": name,
                "enabled": p.enabled,
                "ready": p.is_ready,
                "paid": p.paid,
                "privacy": p.privacy,
                "missing_env": list(p.missing_env_vars),
            }
            for name, p in sorted(self.config.providers.items())
        ]
        quota_snap["db_path"] = self.config.resolved_db_path
        quota_snap["config_path"] = self.config.config_path
        return quota_snap

    def tail_logs(self, *, limit: int = 20, errors_only: bool = False) -> list[dict[str, Any]]:
        if errors_only:
            rows = self.db.query_all(
                "SELECT * FROM call_logs WHERE status != 'ok' ORDER BY ts DESC LIMIT ?;",
                (int(limit),),
            )
        else:
            rows = self.db.query_all(
                "SELECT * FROM call_logs ORDER BY ts DESC LIMIT ?;",
                (int(limit),),
            )
        return [dict(row) for row in rows]

    def prune(self, *, usage_days: int = 35, log_days: int = 30) -> dict[str, int]:
        return self.db.prune_old_records(usage_days=usage_days, log_days=log_days)

    @staticmethod
    def _coerce_messages(messages: list[dict[str, Any]] | str, *, system: str | None = None) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        if system:
            result.append({"role": "system", "content": system})
        if isinstance(messages, str):
            result.append({"role": "user", "content": messages})
        else:
            result.extend(messages)
        return result

    def close(self) -> None:
        self.router.close()
        if self._owns_db:
            self.db.close()

    def __enter__(self) -> PoolClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()