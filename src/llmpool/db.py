from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS response_cache (
    cache_key      TEXT PRIMARY KEY,
    tier           TEXT NOT NULL,
    model_alias    TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    response_text  TEXT NOT NULL,
    raw_text       TEXT NOT NULL,
    input_tokens   INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0,
    created_at     REAL NOT NULL,
    expires_at     REAL,
    hit_count      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_response_cache_expires
    ON response_cache (expires_at);

CREATE TABLE IF NOT EXISTS usage_events (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL NOT NULL,
    scope_type    TEXT NOT NULL,
    scope_key     TEXT NOT NULL,
    provider      TEXT NOT NULL,
    model_alias   TEXT NOT NULL,
    requests      INTEGER NOT NULL DEFAULT 1,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    neurons       REAL NOT NULL DEFAULT 0.0,
    cost_usd      REAL NOT NULL DEFAULT 0.0,
    status        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_events_scope_ts
    ON usage_events (scope_key, ts);
CREATE INDEX IF NOT EXISTS idx_usage_events_ts
    ON usage_events (ts);

CREATE TABLE IF NOT EXISTS cooldowns (
    scope_key  TEXT PRIMARY KEY,
    until_ts   REAL NOT NULL,
    reason     TEXT NOT NULL,
    failures   INTEGER NOT NULL DEFAULT 1,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS call_logs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    ts             REAL NOT NULL,
    tier           TEXT NOT NULL,
    model_alias    TEXT NOT NULL,
    provider       TEXT NOT NULL,
    model_id       TEXT NOT NULL,
    status         TEXT NOT NULL,
    cache_hit      INTEGER NOT NULL DEFAULT 0,
    latency_ms     INTEGER NOT NULL DEFAULT 0,
    input_tokens   INTEGER NOT NULL DEFAULT 0,
    output_tokens  INTEGER NOT NULL DEFAULT 0,
    neurons        REAL NOT NULL DEFAULT 0.0,
    cost_usd       REAL NOT NULL DEFAULT 0.0,
    error_summary  TEXT,
    prompt_preview TEXT
);
CREATE INDEX IF NOT EXISTS idx_call_logs_ts
    ON call_logs (ts);
"""


class PoolDB:
    """Thread-safe, WAL-mode SQLite wrapper shared by cache, quota, and logging."""

    def __init__(self, db_path: str | Path, *, busy_timeout_ms: int = 5000):
        self.db_path = Path(db_path)
        self.is_memory = str(db_path) == ":memory:"
        if not self.is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=busy_timeout_ms / 1000.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row

        with self._lock:
            self._conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)};")
            if not self.is_memory:
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_meta (key, value) VALUES ('schema_version', ?);",
            (str(SCHEMA_VERSION),),
        )
        self._conn.commit()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Run a locked atomic SQLite transaction."""
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return cur.fetchone()

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return cur.fetchall()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def prune_old_records(
        self,
        *,
        usage_days: int = 35,
        log_days: int = 30,
        now_ts: float | None = None,
    ) -> dict[str, int]:
        """Drop expired cache rows, old cooldowns, and aged logs/events to keep DB tiny."""
        now = time.time() if now_ts is None else now_ts
        usage_cutoff = now - (usage_days * 86400)
        log_cutoff = now - (log_days * 86400)

        with self.tx() as conn:
            cur_cache = conn.execute(
                "DELETE FROM response_cache WHERE expires_at IS NOT NULL AND expires_at <= ?;",
                (now,),
            )
            cur_cool = conn.execute(
                "DELETE FROM cooldowns WHERE until_ts <= ?;",
                (now,),
            )
            cur_usage = conn.execute(
                "DELETE FROM usage_events WHERE ts < ?;",
                (usage_cutoff,),
            )
            cur_logs = conn.execute(
                "DELETE FROM call_logs WHERE ts < ?;",
                (log_cutoff,),
            )

        return {
            "cache_expired": cur_cache.rowcount,
            "cooldowns_expired": cur_cool.rowcount,
            "usage_events_pruned": cur_usage.rowcount,
            "call_logs_pruned": cur_logs.rowcount,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> PoolDB:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()