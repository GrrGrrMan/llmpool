from llmpool.cache import ResponseCache, compute_cache_key
from llmpool.db import PoolDB


def test_cache_key_is_deterministic_across_dict_order() -> None:
    k1 = compute_cache_key(
        tier="fast-json",
        messages=[{"content": "hi", "role": "user"}],
        schema_name="Item",
        schema_json='{"type":"object"}',
    )
    k2 = compute_cache_key(
        tier="fast-json",
        messages=[{"role": "user", "content": "hi"}],
        schema_name="Item",
        schema_json='{"type":"object"}',
    )
    k3 = compute_cache_key(
        tier="smart-json",
        messages=[{"role": "user", "content": "hi"}],
        schema_name="Item",
        schema_json='{"type":"object"}',
    )
    assert k1 == k2
    assert k1 != k3


def test_cache_hit_expiry_and_prune() -> None:
    with PoolDB(":memory:") as db:
        cache = ResponseCache(db)
        key = compute_cache_key(tier="fast-json", messages=[{"role": "user", "content": "ddr4"}])

        assert cache.get(key, now_ts=100.0) is None
        assert cache.put(
            key,
            tier="fast-json",
            model_alias="groq/qwen3.8-27b",
            response_text='{"ok": true}',
            input_tokens=50,
            output_tokens=10,
            ttl_seconds=60,
            now_ts=100.0,
        )

        hit = cache.get(key, now_ts=120.0)
        assert hit is not None
        assert hit.response_text == '{"ok": true}'
        assert hit.hit_count == 1

        # Expired at t=160
        assert cache.get(key, now_ts=160.0) is None
        assert cache.stats(now_ts=160.0)["expired"] == 1
        assert cache.prune_expired(now_ts=160.0) == 1
        assert cache.stats(now_ts=160.0)["entries"] == 0


def test_cache_zero_ttl_skips_write() -> None:
    with PoolDB(":memory:") as db:
        cache = ResponseCache(db)
        wrote = cache.put(
            "k-skip",
            tier="fast-json",
            model_alias="m",
            response_text="{}",
            ttl_seconds=0,
        )
        assert wrote is False
        assert cache.get("k-skip") is None