# llmpool

Lightweight, headless, free-tier-aware LLM API pool for personal automation hubs (Python 3.11+, SQLite WAL, zero Postgres/Redis/Docker required).

Designed as a standalone reusable package inside `ai-hub/`:
* `llmpool/` — this repo (in-process library, CLI, optional thin FastAPI wrapper).
* `hub/` — future modular monolith (deal hunting, watchdog, assets, KB, bot) importing `llmpool`.
* `arch-builder/` — isolated GitHub Actions repo for offloaded Arch package builds.

## Key Features
* **Capability-tier routing:** callers request `fast-json`, `smart-json`, `vision-json`, or `fast-text` instead of hardcoded model IDs.
* **Persistent SQLite exact-match cache:** SHA-256 over normalized request + schema version (`0ms`, `0` tokens on hits).
* **Free-tier-aware quota & cooldown ledger:** pre-flight `RPM`/`TPM`/`RPD`/`TPD` checks, shared `quota_group` neuron/RPD accounting, `utc_midnight` / `pacific_midnight` (with pure-stdlib Windows DST fallback) / `rolling_24h` resets.
* **Output hygiene & fail-safe guards:** `<think>` stripping, markdown fence extraction, balanced JSON recovery, bounded Pydantic repair retry, `max_retries=0` on the underlying OpenAI client, `paid_enabled = false` and `$0.00` daily spend cap by default.
* **Per-model `extra_body`:** disables default thinking on reasoning models (e.g. Cloudflare Gemma 4 26B / GLM-4.7-Flash) for fast, low-neuron JSON extraction.

## Quick Setup (Windows PowerShell)

```powershell
Copy-Item .env.example .env
Copy-Item config\pool.example.toml config\pool.toml

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest -v
llmpool status
```

Add API keys strictly to `.env` (gitignored and excluded by `.github/agent/collect_context.py`). All non-secret routing rules and limits live in `config/pool.toml`.

## CLI Usage

```powershell
llmpool status
llmpool status --json
llmpool test --tier fast-json --json-demo
llmpool test --tier fast-json --json-demo --no-cache
llmpool tail -n 20
llmpool tail --errors-only
llmpool prune
```

## Library Usage (Recommended: `0 MB` Idle Overhead)

```python
from pydantic import BaseModel
from llmpool import PoolClient

class Item(BaseModel):
    capacity_gb: int
    generation: str
    price: float | None = None

with PoolClient.from_config() as pool:
    resp = pool.complete_json("fast-json", "16GB DDR4 UDIMM $40", Item)
    print(resp.data, resp.model_alias, resp.cache_hit)
```

## Optional HTTP Mode (Linux / Oppo Hub)

Install with server extras:

```bash
pip install -e ".[server]"
```

Set `LLMPOOL_SERVER_TOKEN` in `.env`, edit paths/bind address in `deploy/llmpool.service` (prefer `127.0.0.1` or your Tailscale IP), then install the unit. Keep `.env` permissions tight (`chmod 600 .env`) and sanitize CRLF if deploying from Windows (`sed -i 's/\r$//'`).

## Quick Failure Triage
* **`http_410` / `http_404`:** provider retired or renamed a model ID. `llmpool` automatically benches that model for 24h; replace the `model_id` in `config/pool.toml`.
* **`429`:** rate limit hit. `llmpool` respects `Retry-After` (or `cooldown_429_seconds`) and fails over immediately to the next candidate.
* **`auth` (`401` / `403`):** benches the entire provider for `cooldown_auth_seconds` (1h) so sibling models are skipped immediately.
* **Slow latency / high output tokens on JSON:** check if the model defaults to hidden thinking mode and set `extra_body = { chat_template_kwargs = { enable_thinking = false } }` in `config/pool.toml`.
* **TPM pre-flight skips:** expected when a prompt exceeds a model's per-minute cap (e.g. Groq `8K TPM`); `llmpool` skips straight to a larger-context candidate without wasting an API call.