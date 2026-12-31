from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from llmpool.types import ConfigError, PoolConfig

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

DEFAULT_CONFIG_PATH = "config/pool.toml"


def _expand_env_vars(value: str) -> tuple[str, list[str]]:
    """Expand ${VAR} tokens from os.environ; return expanded value and missing names."""
    missing: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        env_val = os.environ.get(name, "").strip()
        if not env_val:
            missing.append(name)
            return ""
        return env_val

    return _ENV_VAR_PATTERN.sub(_replace, value), missing


def _infer_project_base(config_path: Path) -> Path:
    """Resolve relative paths from repo root when config lives inside config/."""
    resolved = config_path.resolve()
    if resolved.parent.name == "config":
        return resolved.parent.parent
    return resolved.parent


def _resolve_db_path(raw_db_path: str, base_dir: Path) -> Path:
    candidate = Path(raw_db_path)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def _validate_references(cfg: PoolConfig) -> None:
    errors: list[str] = []

    for alias, model in cfg.models.items():
        if model.provider not in cfg.providers:
            errors.append(f"model '{alias}' references unknown provider '{model.provider}'")
        if model.quota_group and model.quota_group not in cfg.quota_groups:
            errors.append(f"model '{alias}' references unknown quota_group '{model.quota_group}'")

    for tier_name, tier in cfg.tiers.items():
        for alias in tier.candidates:
            if alias not in cfg.models:
                errors.append(f"tier '{tier_name}' candidate '{alias}' not found in [models]")
        for alias in tier.paid_fallback:
            if alias not in cfg.models:
                errors.append(f"tier '{tier_name}' paid_fallback '{alias}' not found in [models]")

    if errors:
        raise ConfigError("Invalid pool configuration:\n  - " + "\n  - ".join(errors))


def load_config(
    config_path: str | Path | None = None,
    *,
    env_path: str | Path | None = None,
    load_env: bool = True,
) -> PoolConfig:
    """Load pool.toml and resolve environment variables without leaking secrets."""
    if load_env:
        if env_path is not None:
            load_dotenv(dotenv_path=env_path, override=False)
        else:
            load_dotenv(override=False)

    raw_cfg_path = config_path or os.environ.get("LLMPOOL_CONFIG_PATH") or DEFAULT_CONFIG_PATH
    resolved_cfg_path = Path(raw_cfg_path).resolve()
    if not resolved_cfg_path.is_file():
        raise ConfigError(
            f"Config file not found: {resolved_cfg_path}. "
            "Copy config/pool.example.toml to config/pool.toml first."
        )

    try:
        with resolved_cfg_path.open("rb") as f:
            raw_data = tomllib.load(f)
    except tomllib.TOMLDecodeError as err:
        raise ConfigError(f"Failed to parse TOML '{resolved_cfg_path}': {err}") from err

    try:
        cfg = PoolConfig.model_validate(raw_data)
    except ValidationError as err:
        raise ConfigError(f"Schema error in '{resolved_cfg_path}':\n{err}") from err

    # Populate names, expand ${VAR} placeholders, and attach API keys
    for name, provider in cfg.providers.items():
        provider.name = name
        expanded_url, missing_url_vars = _expand_env_vars(provider.base_url)
        provider.base_url = expanded_url
        provider.missing_env_vars = list(missing_url_vars)

        api_key = os.environ.get(provider.api_key_env, "").strip()
        if api_key:
            provider.api_key = api_key
        else:
            provider.api_key = None
            provider.missing_env_vars.append(provider.api_key_env)

    for name, group in cfg.quota_groups.items():
        group.name = name

    for alias, model in cfg.models.items():
        model.alias = alias

    for name, tier in cfg.tiers.items():
        tier.name = name

    _validate_references(cfg)

    base_dir = _infer_project_base(resolved_cfg_path)
    db_override = os.environ.get("LLMPOOL_DB_PATH", "").strip()
    raw_db_path = db_override if db_override else cfg.pool.db_path
    cfg.resolved_db_path = str(_resolve_db_path(raw_db_path, base_dir))
    cfg.config_path = str(resolved_cfg_path)

    return cfg