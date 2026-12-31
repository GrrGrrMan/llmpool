from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from llmpool.client import PoolClient
from llmpool.types import PoolError


class _RamListingDemo(BaseModel):
    capacity_gb: int = Field(description="Total RAM capacity in GB")
    generation: str = Field(description="e.g. DDR4 or DDR5")
    rank: str | None = Field(default=None, description="e.g. 2Rx8 or 1Rx16 if stated")
    form_factor: str | None = Field(default=None, description="UDIMM or SO-DIMM if stated")
    price: float | None = Field(default=None, description="Numeric listing price")
    currency: str = Field(default="NZD")


def _fmt_limit(used: int | float, limit: int | float | None) -> str:
    if limit is None:
        return f"{used:g}/-"
    return f"{used:g}/{limit:g}"


def _cmd_status(pool: PoolClient, args: argparse.Namespace) -> int:
    snap = pool.status()
    if args.json:
        print(json.dumps(snap, indent=2))
        return 0

    print(f"Config : {snap['config_path']}")
    print(f"DB     : {snap['db_path']}")
    cache = snap["cache"]
    print(f"Cache  : {cache['entries']} entries | {cache['total_hits']} hits | {cache['expired']} expired")
    print(
        f"Paid   : enabled={snap['paid_enabled']} | "
        f"today=${snap['paid_spent_today_usd']:.4f} / ${snap['paid_daily_usd_cap']:.2f}"
    )

    print("\nProviders:")
    for p in snap["providers"]:
        state = "READY" if p["ready"] else ("DISABLED" if not p["enabled"] else "MISSING_ENV")
        extra = f" (missing: {', '.join(p['missing_env'])})" if not p["ready"] and p["enabled"] else ""
        paid_tag = " [PAID]" if p["paid"] else ""
        priv = f" [{p.get('privacy', 'no_train')}]"
        print(f"  {p['name']:<16} {state:<12}{priv:<11}{paid_tag}{extra}")

    if snap["groups"]:
        print("\nQuota Groups:")
        for g in snap["groups"]:
            cool = f" COOLDOWN {g['cooldown_seconds']:.0f}s" if g["cooldown_seconds"] > 0 else ""
            parts = [f"rpd={_fmt_limit(g['rpd_used'], g['rpd_limit'])}"]
            if g["rpm_limit"] is not None:
                parts.append(f"rpm={_fmt_limit(g['rpm_used'], g['rpm_limit'])}")
            if g["neurons_limit"] is not None:
                parts.append(f"neurons={_fmt_limit(g['neurons_used'], g['neurons_limit'])}")
            print(f"  {g['name']:<20} {'  '.join(parts)}  ({g['reset']}){cool}")

    print("\nModels:")
    for m in snap["models"]:
        status = "ready" if m["ready"] else "off  "
        cool = f" COOL {m['cooldown_seconds']:.0f}s ({m['cooldown_reason']})" if m["cooldown_seconds"] > 0 else ""
        grp = f" grp={m['quota_group']}" if m["quota_group"] else ""
        print(
            f"  {m['alias']:<34} {status}  "
            f"rpm={_fmt_limit(m['rpm_used'], m['rpm_limit']):<7} "
            f"rpd={_fmt_limit(m['rpd_used'], m['rpd_limit']):<9}{grp}{cool}"
        )
    return 0


def _cmd_tail(pool: PoolClient, args: argparse.Namespace) -> int:
    rows = pool.tail_logs(limit=args.limit, errors_only=args.errors_only)
    if not rows:
        print("No log entries yet.")
        return 0

    for row in rows:
        ts_str = datetime.fromtimestamp(float(row["ts"]), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        hit = "HIT" if row["cache_hit"] else "API"
        err = f" | err={row['error_summary']}" if row["error_summary"] else ""
        print(
            f"{ts_str}Z | {row['status']:<12} | {hit} | {row['tier']:<11} | "
            f"{row['model_alias']:<32} | {row['latency_ms']:>5}ms | "
            f"tok={row['input_tokens']}+{row['output_tokens']}{err}"
        )
    return 0


def _cmd_prune(pool: PoolClient, args: argparse.Namespace) -> int:
    result = pool.prune(usage_days=args.usage_days, log_days=args.log_days)
    print(json.dumps(result, indent=2))
    return 0


def _cmd_test(pool: PoolClient, args: argparse.Namespace) -> int:
    if args.json_demo:
        sample = args.prompt or "Kingston ValueRAM 16GB (1x16) 2Rx8 DDR4-2666 UDIMM desktop stick, $40 pickup Auckland"
        resp = pool.complete_json(
            args.tier,
            f"Extract structured specs from this listing:\n{sample}",
            _RamListingDemo,
            cache=not args.no_cache,
            sensitivity=args.sensitivity,
        )
        _print_response(resp)
        return 0

    prompt = args.prompt or "Reply with exactly: llmpool online"
    resp = pool.complete_text(args.tier, prompt, cache=not args.no_cache, sensitivity=args.sensitivity)
    _print_response(resp)
    return 0


def _print_response(resp: Any) -> None:
    print(
        f"[OK] tier={resp.tier} model={resp.model_alias} cache_hit={resp.cache_hit} "
        f"latency={resp.latency_ms}ms tokens={resp.usage.input_tokens}+{resp.usage.output_tokens}"
    )
    if resp.attempts:
        print(f"     prior attempts: {resp.attempts}")
    if isinstance(resp.data, BaseModel):
        print(resp.data.model_dump_json(indent=2))
    else:
        print(resp.data)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmpool", description="Headless free-tier LLM API pool CLI.")
    parser.add_argument("--config", default=None, help="Path to pool.toml")
    parser.add_argument("--db", default=None, help="Override SQLite DB path")

    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show provider readiness, quotas, cooldowns, and cache stats.")
    p_status.add_argument("--json", action="store_true", help="Output raw JSON.")

    p_tail = sub.add_parser("tail", help="Show recent call log entries.")
    p_tail.add_argument("-n", "--limit", type=int, default=20, help="Number of entries to show.")
    p_tail.add_argument("--errors-only", action="store_true", help="Show failed calls only.")

    p_prune = sub.add_parser("prune", help="Prune expired cache rows, cooldowns, and aged logs.")
    p_prune.add_argument("--usage-days", type=int, default=35)
    p_prune.add_argument("--log-days", type=int, default=30)

    p_test = sub.add_parser("test", help="Run a live smoke test against a configured tier.")
    p_test.add_argument("--tier", default="fast-json", help="Tier alias to test.")
    p_test.add_argument("--prompt", default=None, help="Custom prompt text.")
    p_test.add_argument("--json-demo", action="store_true", help="Test structured JSON extraction.")
    p_test.add_argument("--no-cache", action="store_true", help="Bypass cache for this test.")
    p_test.add_argument(
        "--sensitivity",
        choices=("public", "personal", "restricted"),
        default="public",
        help="Privacy sensitivity gate for this test.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = build_parser().parse_args(argv)
    try:
        with PoolClient.from_config(config_path=args.config, db_path=args.db) as pool:
            if args.command == "status":
                return _cmd_status(pool, args)
            if args.command == "tail":
                return _cmd_tail(pool, args)
            if args.command == "prune":
                return _cmd_prune(pool, args)
            if args.command == "test":
                return _cmd_test(pool, args)
    except PoolError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())