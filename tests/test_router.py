from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from pydantic import BaseModel

from llmpool.db import PoolDB
from llmpool.router import PoolRouter
from llmpool.types import (
    AllCandidatesExhaustedError,
    ModelConfig,
    PoolConfig,
    PoolSettings,
    ProviderConfig,
    TierConfig,
)


class RamSpec(BaseModel):
    capacity_gb: int
    rank: str


def _fake_completion(text: str, prompt_tokens: int = 120, completion_tokens: int = 30) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class FakeCompletions:
    def __init__(self, outcomes: list[Any]):
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, outcomes: list[Any]):
        self.completions = FakeCompletions(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)


def _http_response(status_code: int, headers: dict[str, str] | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://example.com/v1/chat/completions")
    return httpx.Response(status_code=status_code, headers=headers or {}, request=req)


def _build_cfg(*, paid_enabled: bool = False, paid_cap: float = 0.0, retries: int = 1) -> PoolConfig:
    providers = {
        "p1": ProviderConfig(
            name="p1",
            base_url="https://p1.example/v1",
            api_key_env="P1_KEY",
            api_key="k1",
            json_mode="json_object",
        ),
        "p2": ProviderConfig(
            name="p2",
            base_url="https://p2.example/v1",
            api_key_env="P2_KEY",
            api_key="k2",
            json_mode="json_schema",
        ),
        "paid": ProviderConfig(
            name="paid",
            paid=True,
            base_url="https://paid.example/v1",
            api_key_env="PAID_KEY",
            api_key="kp",
            json_mode="json_schema",
        ),
    }
    models = {
        "p1/small": ModelConfig(
            alias="p1/small",
            provider="p1",
            model_id="small",
            tpm=8000,
            context_tokens=16000,
            strip_think=True,
        ),
        "p1/backup": ModelConfig(
            alias="p1/backup",
            provider="p1",
            model_id="backup",
            context_tokens=32000,
        ),
        "p2/smart": ModelConfig(
            alias="p2/smart",
            provider="p2",
            model_id="smart",
            context_tokens=64000,
            vision=True,
        ),
        "paid/pro": ModelConfig(
            alias="paid/pro",
            provider="paid",
            model_id="pro",
            paid=True,
            input_usd_per_1m=0.15,
            output_usd_per_1m=0.60,
        ),
    }
    tiers = {
        "fast-json": TierConfig(
            name="fast-json",
            candidates=["p1/small", "p2/smart"],
            paid_fallback=["paid/pro"],
        ),
        "auth-test": TierConfig(
            name="auth-test",
            candidates=["p1/small", "p1/backup", "p2/smart"],
        ),
    }
    return PoolConfig(
        pool=PoolSettings(
            max_retries_per_candidate=retries,
            paid_enabled=paid_enabled,
            paid_daily_usd_cap=paid_cap,
            cooldown_429_seconds=60,
            cooldown_auth_seconds=3600,
        ),
        providers=providers,
        models=models,
        tiers=tiers,
    )


def test_complete_json_strips_think_and_caches() -> None:
    cfg = _build_cfg()
    fake_p1 = FakeClient([_fake_completion('<think>checking</think>\n```json\n{"capacity_gb": 16, "rank": "2Rx8"}\n```')])
    clients = {"p1": fake_p1}
    now = 1_767_139_200.0

    with PoolDB(":memory:") as db:
        router = PoolRouter(cfg, db, client_factory=lambda p, _: clients[p.name], clock=lambda: now)
        r1 = router.complete_json("fast-json", [{"role": "user", "content": "16gb 2rx8"}], RamSpec)
        assert r1.cache_hit is False
        assert r1.data == RamSpec(capacity_gb=16, rank="2Rx8")
        assert r1.model_alias == "p1/small"
        assert len(fake_p1.completions.calls) == 1

        # Second identical call serves from SQLite cache (0 API calls)
        r2 = router.complete_json("fast-json", [{"role": "user", "content": "16gb 2rx8"}], RamSpec)
        assert r2.cache_hit is True
        assert r2.data == RamSpec(capacity_gb=16, rank="2Rx8")
        assert len(fake_p1.completions.calls) == 1


def test_failover_on_429_sets_cooldown() -> None:
    cfg = _build_cfg()
    err_429 = openai.RateLimitError(
        "rate limited",
        response=_http_response(429, {"retry-after": "120"}),
        body=None,
    )
    fake_p1 = FakeClient([err_429])
    fake_p2 = FakeClient([_fake_completion('{"capacity_gb": 32, "rank": "2Rx8"}')])
    clients = {"p1": fake_p1, "p2": fake_p2}
    now = 1_767_139_200.0

    with PoolDB(":memory:") as db:
        router = PoolRouter(cfg, db, client_factory=lambda p, _: clients[p.name], clock=lambda: now)
        resp = router.complete_json("fast-json", [{"role": "user", "content": "32gb"}], RamSpec)
        assert resp.model_alias == "p2/smart"
        assert resp.data.capacity_gb == 32
        assert any("429" in reason for _, reason in resp.attempts)

        # Next uncached call skips p1 immediately due to cooldown
        assert router.quota.check(cfg.get_model("p1/small"), 100, now_ts=now + 30).allowed is False


def test_repair_retry_fixes_bad_json_once() -> None:
    cfg = _build_cfg(retries=1)
    fake_p1 = FakeClient(
        [
            _fake_completion('{"capacity_gb": "oops"}'),
            _fake_completion('{"capacity_gb": 16, "rank": "1Rx8"}'),
        ]
    )
    clients = {"p1": fake_p1}

    with PoolDB(":memory:") as db:
        router = PoolRouter(cfg, db, client_factory=lambda p, _: clients[p.name])
        resp = router.complete_json("fast-json", [{"role": "user", "content": "test"}], RamSpec)
        assert resp.data == RamSpec(capacity_gb=16, rank="1Rx8")
        assert len(fake_p1.completions.calls) == 2


def test_401_benches_entire_provider_and_skips_sibling_model() -> None:
    cfg = _build_cfg()
    err_401 = openai.AuthenticationError("bad key", response=_http_response(401), body=None)
    fake_p1 = FakeClient([err_401])
    fake_p2 = FakeClient([_fake_completion('{"capacity_gb": 8, "rank": "1Rx16"}')])
    clients = {"p1": fake_p1, "p2": fake_p2}

    with PoolDB(":memory:") as db:
        router = PoolRouter(cfg, db, client_factory=lambda p, _: clients[p.name])
        resp = router.complete_json("auth-test", [{"role": "user", "content": "x"}], RamSpec)
        assert resp.model_alias == "p2/smart"
        # p1/backup should NOT have been called after p1/small triggered provider auth cooldown
        assert len(fake_p1.completions.calls) == 1
        assert any("cooldown on provider:p1" in r for _, r in resp.attempts)


def test_vision_skips_non_vision_model() -> None:
    cfg = _build_cfg()
    fake_p1 = FakeClient([])
    fake_p2 = FakeClient([_fake_completion('{"capacity_gb": 16, "rank": "2Rx8"}')])
    clients = {"p1": fake_p1, "p2": fake_p2}

    with PoolDB(":memory:") as db:
        router = PoolRouter(cfg, db, client_factory=lambda p, _: clients[p.name])
        vision_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Read sticker"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/ram.jpg"}},
                ],
            }
        ]
        resp = router.complete_json("fast-json", vision_msgs, RamSpec)
        assert resp.model_alias == "p2/smart"
        assert len(fake_p1.completions.calls) == 0


def test_paid_fallback_blocked_when_disabled_and_used_when_enabled() -> None:
    err_500 = openai.InternalServerError("down", response=_http_response(500), body=None)

    cfg_off = _build_cfg(paid_enabled=False, paid_cap=0.0)
    with PoolDB(":memory:") as db:
        clients = {
            "p1": FakeClient([err_500]),
            "p2": FakeClient([err_500]),
            "paid": FakeClient([_fake_completion('{"capacity_gb": 16, "rank": "2Rx8"}')]),
        }
        router = PoolRouter(cfg_off, db, client_factory=lambda p, _: clients[p.name])
        with pytest.raises(AllCandidatesExhaustedError):
            router.complete_json("fast-json", [{"role": "user", "content": "x"}], RamSpec)
        assert len(clients["paid"].completions.calls) == 0

    cfg_on = _build_cfg(paid_enabled=True, paid_cap=1.0)
    with PoolDB(":memory:") as db:
        clients = {
            "p1": FakeClient([err_500]),
            "p2": FakeClient([err_500]),
            "paid": FakeClient([_fake_completion('{"capacity_gb": 16, "rank": "2Rx8"}')]),
        }
        router = PoolRouter(cfg_on, db, client_factory=lambda p, _: clients[p.name])
        resp = router.complete_json("fast-json", [{"role": "user", "content": "x"}], RamSpec)
        assert resp.model_alias == "paid/pro"
        assert resp.usage.cost_usd > 0.0