from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx

from llmpool.config import load_config

INTEREST_KEYWORDS = (
    "gemma",
    "gemini-3",
    "gemini-4",
    "helium",
    "hydrogen",
    "glm",
    "qwen",
    "gpt-oss",
    "deepseek",
    "nemotron",
    "llama",
    "mistral",
    "kimi",
)


def fetch_models_for_provider(name: str, base_url: str, api_key: str, timeout: float = 20.0) -> list[str]:
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url, headers=headers)
        resp.raise_for_status()
        payload = resp.json()

    # Handle OpenAI-style {"data": [{"id": ...}]} and Cloudflare variations cleanly
    items: Any = payload.get("data") if isinstance(payload, dict) else payload
    if isinstance(items, dict):
        items = items.get("result") or items.get("models") or []
    if not isinstance(items, list):
        return []

    ids: list[str] = []
    for item in items:
        if isinstance(item, dict):
            mid = item.get("id") or item.get("name")
            if isinstance(mid, str):
                # Google OpenAI-compat endpoint prefixes IDs with "models/"
                ids.append(mid.removeprefix("models/"))
        elif isinstance(item, str):
            ids.append(item.removeprefix("models/"))
    return sorted(set(ids))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_config()
    results: dict[str, Any] = {}

    for name, provider in sorted(cfg.providers.items()):
        if not provider.is_ready:
            print(f"[SKIP] {name}: disabled or missing env")
            continue

        print(f"\n[FETCH] {name} -> {provider.base_url.rstrip('/')}/models")
        try:
            all_ids = fetch_models_for_provider(name, provider.base_url, provider.api_key or "")
        except Exception as err:
            print(f"  [ERROR] {type(err).__name__}: {err}")
            results[name] = {"error": str(err), "models": []}
            continue

        matched = [m for m in all_ids if any(kw in m.lower() for kw in INTEREST_KEYWORDS)]
        results[name] = {"total": len(all_ids), "matched": matched, "all": all_ids}
        print(f"  total={len(all_ids)} | interesting={len(matched)}")
        for mid in matched[:40]:
            print(f"    - {mid}")
        if len(matched) > 40:
            print(f"    ... (+{len(matched) - 40} more saved to data/discovered_models.json)")

    out_path = Path("data/discovered_models.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[OK] Saved full catalog to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())