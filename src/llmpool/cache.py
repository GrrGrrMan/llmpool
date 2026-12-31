from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any

from llmpool.db import PoolDB


@dataclass(slots=True)
class CacheEntry:
    cache_key: str
    tier: str
    model_alias: str
    schema_version: str
    response_text: str
    raw_text: str
    input_tokens: int
    output_tokens: int
    created_at: float
    expires_at: float | None
    hit_count: int


def compute_cache_key(
    *,
    tier: str,
    messages: list[dict[str, Any]],
    schema_version: str = "1",
    schema_name: str = "",
    schema_json: str = "",
    extra: dict[str, Any] | None = None,
) -> str:
    """Deterministic SHA-256 hash over the normalized request payload."""
    payload: dict[str, Any] = {
        "tier": tier,
        "schema_version": schema_version,
        "schema_name": schema_name,
        "schema_json": schema_json,
        "messages": messages,
    }
    if extra:
        payload["extra"] = extra
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """Persistent exact-match SQLite response cache backed by PoolDB."""

    def __init__(self, db: PoolDB):
        self._db = db

    def get(self, cache_key: str, *, now_ts: float | None = None) -> CacheEntry | None:
        now = time.time() if now_ts is None else now_ts
        with self._db.tx() as conn:
            row = conn.execute(
                """
                SELECT cache_key, tier, model_alias, schema_version,
                       response_text, raw_text, input_tokens, output_tokens,
                       created_at, expires_at, hit_count
                FROM response_cache
                WHERE cache_key = ?
                  AND (expires_at IS NULL OR expires_at > ?);
                """,
                (cache_key, now),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE response_cache SET hit_count = hit_count + 1 WHERE cache_key = ?;",
                (cache_key,),
            )

        return CacheEntry(
            cache_key=row["cache_key"],
            tier=row["tier"],
            model_alias=row["model_alias"],
            schema_version=row["schema_version"],
            response_text=row["response_text"],
            raw_text=row["raw_text"],
            input_tokens=int(row["input_tokens"]),
            output_tokens=int(row["output_tokens"]),
            created_at=float(row["created_at"]),
            expires_at=None if row["expires_at"] is None else float(row["expires_at"]),
            hit_count=int(row["hit_count"]) + 1,
        )

    def put(
        self,
        cache_key: str,
        *,
        tier: str,
        model_alias: str,
        schema_version: str = "1",
        response_text: str,
        raw_text: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        ttl_seconds: int | None = None,
        now_ts: float | None = None,
    ) -> bool:
        """Store a cache entry. ttl_seconds=None never expires; <=0 skips writing."""
        if ttl_seconds is not None and ttl_seconds <= 0:
            return False

        now = time.time() if now_ts is None else now_ts
        expires_at = None if ttl_seconds is None else (now + float(ttl_seconds))

        self._db.execute(
            """
            INSERT INTO response_cache (
                cache_key, tier, model_alias, schema_version,
                response_text, raw_text, input_tokens, output_tokens,
                created_at, expires_at, hit_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
            ON CONFLICT(cache_key) DO UPDATE SET
                tier = excluded.tier,
                model_alias = excluded.model_alias,
                schema_version = excluded.schema_version,
                response_text = excluded.response_text,
                raw_text = excluded.raw_text,
                input_tokens = excluded.input_tokens,
                output_tokens = excluded.output_tokens,
                created_at = excluded.created_at,
                expires_at = excluded.expires_at,
                hit_count = 0;
            """,
            (
                cache_key,
                tier,
                model_alias,
                schema_version,
                response_text,
                raw_text or response_text,
                int(input_tokens),
                int(output_tokens),
                now,
                expires_at,
            ),
        )
        return True

    def prune_expired(self, *, now_ts: float | None = None) -> int:
        now = time.time() if now_ts is None else now_ts
        cur = self._db.execute(
            "DELETE FROM response_cache WHERE expires_at IS NOT NULL AND expires_at <= ?;",
            (now,),
        )
        return cur.rowcount

    def clear(self) -> int:
        cur = self._db.execute("DELETE FROM response_cache;")
        return cur.rowcount

    def stats(self, *, now_ts: float | None = None) -> dict[str, int]:
        now = time.time() if now_ts is None else now_ts
        row = self._db.query_one(
            """
            SELECT
                COUNT(*) AS entries,
                COALESCE(SUM(hit_count), 0) AS total_hits,
                COALESCE(SUM(CASE WHEN expires_at IS NOT NULL AND expires_at <= ? THEN 1 ELSE 0 END), 0) AS expired
            FROM response_cache;
            """,
            (now,),
        )
        if row is None:
            return {"entries": 0, "total_hits": 0, "expired": 0}
        return {
            "entries": int(row["entries"]),
            "total_hits": int(row["total_hits"]),
            "expired": int(row["expired"]),
        }