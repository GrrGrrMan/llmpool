from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from llmpool.db import PoolDB
from llmpool.redact import RedactionSession, collect_env_secrets
from llmpool.router import PoolRouter
from llmpool.types import (
    AllCandidatesExhaustedError,
    ModelConfig,
    PoolConfig,
    PoolSettings,
    PrivacyBlockedError,
    ProviderConfig,
    TierConfig,
)


class Receipt(BaseModel):
    item: str
    ship_to: str


def test_scrub_hard_secrets_and_env_values() -> None:
    session = RedactionSession()
    text = (
        "key=supersecretvalue12345 "
        "openai=sk-abcdefghijklmnopqrstuvwxyz "
        "groq=gsk_1234567890abcdefghijklmnop "
        "url=https://example.com/a?api_key=abc999&ok=1 "
        "auth='Bearer eyJhbGciOiJIUzI1NiJ9.abcdefg'"
    )
    cleaned = session.scrub_text(text, env_secrets=("supersecretvalue12345",))
    assert "supersecretvalue12345" not in cleaned
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in cleaned
    assert "gsk_1234567890abcdefghijklmnop" not in cleaned
    assert "abc999" not in cleaned
    assert "eyJhbGciOiJIUzI1NiJ9" not in cleaned
    assert "ok=1" in cleaned
    assert session.secrets_redacted == 5
    # Hard secrets are never restored
    assert session.rehydrate_text(cleaned) == cleaned


def test_block_on_secret_raises() -> None:
    session = RedactionSession()
    with pytest.raises(PrivacyBlockedError):
        session.scrub_text("token is sk-1234567890abcdefgh", block_on_secret=True)


def test_custom_terms_and_pii_round_trip() -> None:
    session = RedactionSession()
    raw = "Ship Kingston 16GB to 42 Example Rd, Auckland. Email bob@example.nz, hub 192.168.1.35 (kernel 4.14.186)."
    scrubbed = session.scrub_text(
        raw,
        custom_terms={"42 Example Rd, Auckland": "ADDR"},
        scrub_pii=True,
    )
    assert "42 Example Rd, Auckland" not in scrubbed
    assert "bob@example.nz" not in scrubbed
    assert "192.168.1.35" not in scrubbed
    assert "4.14.186" in scrubbed  # version string NOT treated as IPv4
    assert "{{ADDR_1}}" in scrubbed
    assert "{{EMAIL_1}}" in scrubbed
    assert "{{IP_1}}" in scrubbed
    assert session.rehydrate_text(scrubbed) == raw


def test_privacy_routing_gate_and_fail_closed() -> None:
    providers = {
        "gemini": ProviderConfig(
            name="gemini",
            base_url="https://g.example/v1",
            api_key_env="G_KEY",
            api_key="gemini_secret_key_1234",
            privacy="trains",
        ),
        "nvidia": ProviderConfig(
            name="nvidia",
            base_url="https://n.example/v1",
            api_key_env="N_KEY",
            api_key="nvapi-testtesttesttesttest1234",
            privacy="no_train",
        ),
        "cf": ProviderConfig(
            name="cf",
            base_url="https://c.example/v1",
            api_key_env="C_KEY",
            api_key="cf_secret_key_123456",
            privacy="zdr",
        ),
    }
    models = {
        "gemini/m": ModelConfig(alias="gemini/m", provider="gemini", model_id="gm"),
        "nvidia/m": ModelConfig(alias="nvidia/m", provider="nvidia", model_id="nm"),
        "cf/m": ModelConfig(alias="cf/m", provider="cf", model_id="cm", vision=True),
    }
    cfg = PoolConfig(
        pool=PoolSettings(),
        providers=providers,
        models=models,
        tiers={
            "t": TierConfig(name="t", candidates=["gemini/m", "nvidia/m", "cf/m"]),
            "only_trains": TierConfig(name="only_trains", candidates=["gemini/m"]),
        },
    )

    assert "gemini_secret_key_1234" in collect_env_secrets(providers)

    captured: dict[str, list[dict[str, Any]]] = {}

    def make_client(provider: ProviderConfig, _: float) -> Any:
        def create(**kwargs: Any) -> Any:
            captured[provider.name] = kwargs["messages"]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"item": "DDR4 16GB", "ship_to": "{{ADDR_1}}"}')
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20),
            )

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    with PoolDB(":memory:") as db:
        router = PoolRouter(cfg, db, client_factory=make_client)

        # personal skips gemini (trains), uses nvidia (no_train), rehydrates address locally
        resp = router.complete_json(
            "t",
            [{"role": "user", "content": "DDR4 16GB to 42 Example Rd"}],
            Receipt,
            sensitivity="personal",
            custom_terms={"42 Example Rd": "ADDR"},
        )
        assert resp.model_alias == "nvidia/m"
        assert "42 Example Rd" not in str(captured["nvidia"])
        assert resp.data.ship_to == "42 Example Rd"

        # restricted skips both gemini (trains) AND nvidia (no_train), uses cf (zdr)
        resp_r = router.complete_json(
            "t",
            [{"role": "user", "content": "DDR4 16GB to 42 Example Rd"}],
            Receipt,
            sensitivity="restricted",
            custom_terms={"42 Example Rd": "ADDR"},
            cache=False,
        )
        assert resp_r.model_alias == "cf/m"
        assert resp_r.data.ship_to == "42 Example Rd"

        # Fail closed: personal never leaks to a trains-only tier
        with pytest.raises(AllCandidatesExhaustedError):
            router.complete_json(
                "only_trains",
                [{"role": "user", "content": "secret home inventory"}],
                Receipt,
                sensitivity="personal",
            )

        # Restricted blocks images outright
        with pytest.raises(PrivacyBlockedError):
            router.complete_json(
                "t",
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "receipt photo"},
                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                        ],
                    }
                ],
                Receipt,
                sensitivity="restricted",
            )