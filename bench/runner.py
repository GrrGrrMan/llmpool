from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import openai
from pydantic import ValidationError

# Allow running directly as `python bench/runner.py` from repo root
_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from suites import BenchCase, get_cases  # noqa: E402

from llmpool.config import load_config  # noqa: E402
from llmpool.router import _build_response_format, _extract_message_text, _extract_usage_tokens, _inject_json_instruction  # noqa: E402
from llmpool.sanitize import estimate_messages_tokens, extract_json_text  # noqa: E402
from llmpool.types import ModelConfig, PoolConfig, ProviderConfig  # noqa: E402

BENCH_DB_PATH = Path("data/bench.db")
REPORT_PATH = Path("data/bench_report.md")


def _init_bench_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS bench_runs (
            id            INTEGER PRIMARY KEY AUTOINCREMENT,
            ts            REAL NOT NULL,
            mode          TEXT NOT NULL,
            model_alias   TEXT NOT NULL,
            provider      TEXT NOT NULL,
            suite         TEXT NOT NULL,
            case_id       TEXT NOT NULL,
            run_idx       INTEGER NOT NULL,
            status        TEXT NOT NULL,
            valid_json    INTEGER NOT NULL,
            accuracy      REAL NOT NULL,
            latency_ms    INTEGER NOT NULL,
            input_tokens  INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            neurons       REAL NOT NULL,
            error_msg     TEXT
        );
        """
    )
    conn.commit()
    return conn


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _max_budget_calls(cfg: PoolConfig, model: ModelConfig, fraction: float) -> int:
    """Compute a safe per-model call ceiling so benchmarking never drains tight daily quotas."""
    limits: list[int] = []
    if model.rpd is not None:
        limits.append(max(1, int(model.rpd * fraction)))
    grp = cfg.get_quota_group(model)
    if grp is not None and grp.rpd is not None:
        limits.append(max(1, int(grp.rpd * fraction)))
    if not limits:
        return 25
    return min(limits)


def _call_once(
    client: openai.OpenAI,
    provider: ProviderConfig,
    model: ModelConfig,
    case: BenchCase,
    *,
    json_mode_override: str | None = None,
    extra_body_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    schema_dict = case.schema.model_json_schema()
    schema_name = case.schema.__name__
    schema_json = json.dumps(schema_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    messages = _inject_json_instruction(case.messages, schema_name, schema_json)
    est_in = estimate_messages_tokens(messages)

    # Respect pre-flight TPM/context limit explicitly so bench records clean skips
    if est_in > model.context_tokens:
        return _result("skip_ctx", False, 0.0, 0, est_in, 0, 0.0, f"est_in={est_in}>{model.context_tokens}")
    if model.tpm is not None and est_in > model.tpm:
        return _result("skip_tpm", False, 0.0, 0, est_in, 0, 0.0, f"est_in={est_in}>{model.tpm}")

    effective_mode = json_mode_override or provider.json_mode
    response_format = _build_response_format(effective_mode, schema_name, schema_dict)  # type: ignore[arg-type]
    kwargs: dict[str, Any] = {
        "model": model.model_id,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": (
            min(512, model.max_output_tokens)
            if case.suite == "micro"
            else min(2048, model.max_output_tokens)
            if case.suite == "batch"
            else min(1024, model.max_output_tokens)
        ),
    }
    if response_format is not None:
        kwargs["response_format"] = response_format

    extra = extra_body_override if extra_body_override is not None else model.extra_body
    if extra:
        kwargs["extra_body"] = extra

    t0 = time.monotonic()
    try:
        completion = client.chat.completions.create(**kwargs)
    except openai.RateLimitError as err:
        return _result("429", False, 0.0, _ms(t0), 0, 0, 0.0, str(err)[:160])
    except openai.APITimeoutError as err:
        return _result("timeout", False, 0.0, _ms(t0), 0, 0, 0.0, str(err)[:160])
    except openai.APIStatusError as err:
        code = getattr(err, "status_code", 0) or 0
        detail = str(getattr(err, "body", "") or err)
        return _result(f"http_{code}", False, 0.0, _ms(t0), 0, 0, 0.0, detail[:220])
    except Exception as err:
        return _result("error", False, 0.0, _ms(t0), 0, 0, 0.0, f"{type(err).__name__}: {err}"[:160])

    latency = _ms(t0)
    raw = _extract_message_text(completion)
    in_tok, out_tok = _extract_usage_tokens(completion, est_in, raw)
    neurons = model.estimate_neurons(in_tok, out_tok)
    cleaned = extract_json_text(raw, strip_think=model.strip_think)

    try:
        parsed = case.schema.model_validate_json(cleaned)
    except ValidationError as err:
        return _result("invalid_json", False, 0.0, latency, in_tok, out_tok, neurons, str(err).splitlines()[0][:160])

    try:
        acc = float(case.grader(parsed))
    except Exception as err:
        acc = 0.0
        return _result("grade_err", True, acc, latency, in_tok, out_tok, neurons, str(err)[:160])

    return _result("ok", True, acc, latency, in_tok, out_tok, neurons, "")


def _ms(t0: float) -> int:
    return int((time.monotonic() - t0) * 1000)


def _result(
    status: str,
    valid_json: bool,
    accuracy: float,
    latency_ms: int,
    in_tok: int,
    out_tok: int,
    neurons: float,
    error_msg: str,
) -> dict[str, Any]:
    return {
        "status": status,
        "valid_json": valid_json,
        "accuracy": accuracy,
        "latency_ms": latency_ms,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "neurons": neurons,
        "error_msg": error_msg,
    }


def _select_models(cfg: PoolConfig, filter_csv: str | None) -> list[ModelConfig]:
    wanted = {s.strip() for s in filter_csv.split(",") if s.strip()} if filter_csv else None
    out: list[ModelConfig] = []
    for alias, model in sorted(cfg.models.items()):
        provider = cfg.get_provider(model)
        if not provider.is_ready or not model.enabled or cfg.is_model_paid(model):
            continue
        if wanted and alias not in wanted and provider.name not in wanted:
            continue
        out.append(model)
    return out


def _estimate_daily_calls(
    cfg: PoolConfig,
    model: ModelConfig,
    avg_in: float,
    avg_out: float,
    avg_neurons: float,
    ok_rate: float,
) -> float:
    caps: list[float] = []
    if model.rpd is not None:
        caps.append(float(model.rpd))
    if model.tpd is not None and (avg_in + avg_out) > 0:
        caps.append(model.tpd / (avg_in + avg_out))
    grp = cfg.get_quota_group(model)
    if grp is not None:
        if grp.rpd is not None:
            caps.append(float(grp.rpd))
        if grp.tpd is not None and (avg_in + avg_out) > 0:
            caps.append(grp.tpd / (avg_in + avg_out))
        if grp.daily_neurons is not None and avg_neurons > 0:
            caps.append(grp.daily_neurons / avg_neurons)
    if not caps:
        # No published daily cap (e.g., RPM-throttled NVIDIA NIM) — use conservative placeholder for scoring
        return 1000.0 * max(ok_rate, 0.0)
    return min(caps) * max(ok_rate, 0.0)


def _write_report(cfg: PoolConfig, records: list[dict[str, Any]], mode: str) -> str:
    by_model_suite: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_model_suite[(r["model_alias"], r["suite"])].append(r)

    lines = [
        f"# llmpool Benchmark Report (`mode={mode}`)",
        "",
        "| Model | Suite | Runs | Ok% | JSON% | Acc% | p50 ms | p95 ms | Avg Out Tok | Avg Neurons | Est. Good/Day | Errors |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]

    tier_scores: dict[str, list[tuple[float, str, str]]] = defaultdict(list)

    for (alias, suite), rows in sorted(by_model_suite.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        non_skip = [r for r in rows if not r["status"].startswith("skip_")]
        if not non_skip:
            lines.append(
                f"| `{alias}` | {suite} | {len(rows)} | SKIP | - | - | - | - | - | - | - | {rows[0]['status']} |"
            )
            continue

        ok_rows = [r for r in non_skip if r["status"] == "ok"]
        ok_rate = len(ok_rows) / len(non_skip)
        json_rate = sum(1 for r in non_skip if r["valid_json"]) / len(non_skip)
        acc = statistics.mean(r["accuracy"] for r in ok_rows) if ok_rows else 0.0
        lats = [float(r["latency_ms"]) for r in ok_rows]
        p50 = _percentile(lats, 50)
        p95 = _percentile(lats, 95)
        avg_in = statistics.mean(r["input_tokens"] for r in ok_rows) if ok_rows else 0.0
        avg_out = statistics.mean(r["output_tokens"] for r in ok_rows) if ok_rows else 0.0
        avg_neu = statistics.mean(r["neurons"] for r in ok_rows) if ok_rows else 0.0
        est_day = _estimate_daily_calls(cfg, cfg.get_model(alias), avg_in, avg_out, avg_neu, ok_rate)

        err_counts: dict[str, int] = defaultdict(int)
        for r in non_skip:
            if r["status"] != "ok":
                err_counts[r["status"]] += 1
        err_str = ", ".join(f"{k}×{v}" for k, v in sorted(err_counts.items())) or "-"

        lines.append(
            f"| `{alias}` | {suite} | {len(non_skip)} | {ok_rate*100:.0f}% | {json_rate*100:.0f}% | "
            f"{acc*100:.0f}% | {p50:.0f} | {p95:.0f} | {avg_out:.0f} | {avg_neu:.1f} | "
            f"{est_day:,.0f} | {err_str} |"
        )

        # Tier recommendation heuristic
        if suite == "micro" and ok_rate >= 0.6 and acc >= 0.8:
            # Prefer high reliability + fast p95 + big daily headroom
            score = (ok_rate * 40) + (acc * 30) + min(20.0, est_day / 100.0) - min(20.0, p95 / 1000.0)
            tier_scores["fast-json"].append((score, alias, f"acc={acc*100:.0f}% p95={p95:.0f}ms cap~{est_day:.0f}/d"))
        elif suite == "batch" and ok_rate >= 0.6 and acc >= 0.8:
            score = (acc * 50) + (ok_rate * 30) + min(15.0, est_day / 100.0) - min(15.0, p95 / 1500.0)
            tier_scores["batch-json"].append((score, alias, f"acc={acc*100:.0f}% p95={p95:.0f}ms"))
        elif suite == "traps" and ok_rate >= 0.5:
            score = (acc * 65) + (ok_rate * 25) - min(10.0, p95 / 2000.0)
            tier_scores["smart-json"].append((score, alias, f"trap_acc={acc*100:.0f}% p95={p95:.0f}ms"))
        elif suite == "large" and ok_rate >= 0.5:
            score = (acc * 60) + (ok_rate * 30) - min(10.0, p95 / 3000.0)
            tier_scores["long-json"].append((score, alias, f"acc={acc*100:.0f}% p95={p95:.0f}ms"))
        elif suite == "vision" and ok_rate >= 0.5:
            score = (acc * 65) + (ok_rate * 25) - min(10.0, p95 / 2000.0)
            tier_scores["vision-json"].append((score, alias, f"acc={acc*100:.0f}% p95={p95:.0f}ms"))

    if tier_scores:
        lines.extend(["", "## Suggested `candidates = [...]` Priority Order", ""])
        for tier_name in ("fast-json", "batch-json", "smart-json", "long-json", "vision-json"):
            ranked = sorted(tier_scores.get(tier_name, []), reverse=True)
            if not ranked:
                continue
            lines.append(f"### `{tier_name}`")
            for idx, (score, alias, note) in enumerate(ranked, start=1):
                lines.append(f"{idx}. `{alias}` — {note} (score={score:.1f})")
            lines.append("")

    md = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(md, encoding="utf-8")
    return md


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Benchmark & optimize llmpool free-tier vendors.")
    parser.add_argument("--mode", choices=("probe", "bench"), default="probe")
    parser.add_argument("--suite", default="micro,traps", help="Comma-separated: micro,batch,traps,large,vision,all")
    parser.add_argument("--models", default=None, help="Filter by model alias or provider name (comma-separated).")
    parser.add_argument("--runs", type=int, default=2, help="Repetitions per case in bench mode.")
    parser.add_argument("--budget-fraction", type=float, default=0.25, help="Max fraction of daily RPD per model.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds sleep between calls to same vendor.")
    args = parser.parse_args()

    cfg = load_config()
    models = _select_models(cfg, args.models)
    if not models:
        print("[ERROR] No ready free models matched filter.", file=sys.stderr)
        return 1

    if args.mode == "probe":
        suites = {"micro"}
        runs = 1
    else:
        raw_suites = {s.strip().lower() for s in args.suite.split(",") if s.strip()}
        suites = {"micro", "batch", "traps", "large", "vision"} if "all" in raw_suites else raw_suites
        runs = max(1, args.runs)

    cases = get_cases(suites)
    if args.mode == "probe":
        cases = cases[:1]  # Strictly 1 tiny call per model

    clients: dict[str, openai.OpenAI] = {}
    for model in models:
        provider = cfg.get_provider(model)
        if provider.name not in clients:
            clients[provider.name] = openai.OpenAI(
                base_url=provider.base_url,
                api_key=provider.api_key or "",
                timeout=provider.timeout_seconds or cfg.pool.default_timeout_seconds,
                max_retries=0,
                default_headers=provider.default_headers or None,
            )

    conn = _init_bench_db(BENCH_DB_PATH)
    records: list[dict[str, Any]] = []
    calls_made: dict[str, int] = defaultdict(int)
    last_provider_call: dict[str, float] = {}

    print(
        f"[START] mode={args.mode} models={len(models)} cases={len(cases)} "
        f"runs={runs} budget_fraction={args.budget_fraction}"
    )

    try:
        # Interleave runs -> cases -> models so one vendor is never burst-spammed
        for run_idx in range(1, runs + 1):
            for case in cases:
                for model in models:
                    if case.requires_vision and not model.vision:
                        continue
                    budget_cap = _max_budget_calls(cfg, model, args.budget_fraction)
                    if calls_made[model.alias] >= budget_cap:
                        print(f"  [BUDGET] skip {model.alias} ({calls_made[model.alias]}/{budget_cap})")
                        continue

                    provider = cfg.get_provider(model)
                    elapsed = time.monotonic() - last_provider_call.get(provider.name, 0.0)
                    if args.delay > 0 and elapsed < args.delay and provider.name in last_provider_call:
                        time.sleep(args.delay - elapsed)

                    res = _call_once(clients[provider.name], provider, model, case)
                    last_provider_call[provider.name] = time.monotonic()
                    if not res["status"].startswith("skip_"):
                        calls_made[model.alias] += 1

                    row = {
                        "ts": time.time(),
                        "mode": args.mode,
                        "model_alias": model.alias,
                        "provider": provider.name,
                        "suite": case.suite,
                        "case_id": case.case_id,
                        "run_idx": run_idx,
                        **res,
                    }
                    records.append(row)
                    conn.execute(
                        """
                        INSERT INTO bench_runs (
                            ts, mode, model_alias, provider, suite, case_id, run_idx,
                            status, valid_json, accuracy, latency_ms,
                            input_tokens, output_tokens, neurons, error_msg
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            row["ts"], row["mode"], row["model_alias"], row["provider"],
                            row["suite"], row["case_id"], row["run_idx"], row["status"],
                            1 if row["valid_json"] else 0, row["accuracy"], row["latency_ms"],
                            row["input_tokens"], row["output_tokens"], row["neurons"], row["error_msg"],
                        ),
                    )
                    conn.commit()
                    print(
                        f"  [{row['status']:<12}] {model.alias:<30} {case.case_id:<20} "
                        f"acc={row['accuracy']*100:>3.0f}% {row['latency_ms']:>5}ms "
                        f"out={row['output_tokens']:>4} {row['error_msg']}"
                    )
    finally:
        for client in clients.values():
            client.close()
        conn.close()

    md = _write_report(cfg, records, args.mode)
    print("\n" + md)
    print(f"[OK] Saved report to {REPORT_PATH.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())