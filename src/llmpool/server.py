from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, status
from pydantic import BaseModel, Field, create_model

from llmpool.client import PoolClient
from llmpool.types import AllCandidatesExhaustedError, PoolError, UnknownTierError


class TextRequest(BaseModel):
    tier: str = "fast-text"
    messages: list[dict[str, Any]] | str
    system: str | None = None
    temperature: float = 0.2
    max_tokens: int | None = None
    cache: bool | None = None
    cache_ttl: int | None = None
    allow_paid_fallback: bool = True


class JsonRequest(BaseModel):
    tier: str = "fast-json"
    messages: list[dict[str, Any]] | str
    system: str | None = None
    schema_name: str = "Response"
    json_schema: dict[str, Any] = Field(alias="schema")
    schema_version: str = "1"
    temperature: float = 0.0
    max_tokens: int | None = None
    cache: bool | None = None
    cache_ttl: int | None = None
    allow_paid_fallback: bool = True

    model_config = {"populate_by_name": True}


def _json_schema_to_model(name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """Build a lightweight dynamic Pydantic model for top-level JSON schema validation."""
    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    type_map: dict[str, Any] = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list[Any],
        "object": dict[str, Any],
    }

    fields: dict[str, Any] = {}
    for prop_name, prop_def in properties.items():
        raw_type = prop_def.get("type")
        if isinstance(raw_type, list):
            non_null = [t for t in raw_type if t != "null"]
            py_type = type_map.get(non_null[0], Any) if non_null else Any
            nullable = "null" in raw_type
        else:
            py_type = type_map.get(raw_type, Any)
            nullable = False

        if prop_name in required and not nullable:
            fields[prop_name] = (py_type, ...)
        else:
            fields[prop_name] = (py_type | None, prop_def.get("default", None))

    if not fields:
        return create_model(name)
    return create_model(name, **fields)


def _require_bearer_token(authorization: str | None = Header(default=None)) -> None:
    expected = os.environ.get("LLMPOOL_SERVER_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Bearer token",
        )
    provided = authorization.removeprefix("Bearer ").strip()
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid Bearer token",
        )


def create_app(config_path: str | None = None, db_path: str | None = None) -> FastAPI:
    state: dict[str, PoolClient] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        pool = PoolClient.from_config(config_path=config_path, db_path=db_path)
        state["pool"] = pool
        try:
            yield
        finally:
            pool.close()

    app = FastAPI(title="llmpool", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/status", dependencies=[Depends(_require_bearer_token)])
    def get_status() -> dict[str, Any]:
        return state["pool"].status()

    @app.post("/v1/text", dependencies=[Depends(_require_bearer_token)])
    def complete_text(req: TextRequest) -> dict[str, Any]:
        try:
            resp = state["pool"].complete_text(
                tier=req.tier,
                messages=req.messages,
                system=req.system,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                cache=req.cache,
                cache_ttl=req.cache_ttl,
                allow_paid_fallback=req.allow_paid_fallback,
            )
        except UnknownTierError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except AllCandidatesExhaustedError as err:
            raise HTTPException(status_code=503, detail=str(err)) from err
        except PoolError as err:
            raise HTTPException(status_code=500, detail=str(err)) from err

        return {
            "data": resp.data,
            "tier": resp.tier,
            "model_alias": resp.model_alias,
            "provider": resp.provider,
            "cache_hit": resp.cache_hit,
            "latency_ms": resp.latency_ms,
            "usage": {
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "neurons": resp.usage.neurons,
                "cost_usd": resp.usage.cost_usd,
            },
            "attempts": resp.attempts,
        }

    @app.post("/v1/json", dependencies=[Depends(_require_bearer_token)])
    def complete_json(req: JsonRequest) -> dict[str, Any]:
        model_cls = _json_schema_to_model(req.schema_name, req.json_schema)
        try:
            resp = state["pool"].complete_json(
                tier=req.tier,
                messages=req.messages,
                response_model=model_cls,
                system=req.system,
                schema_version=req.schema_version,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                cache=req.cache,
                cache_ttl=req.cache_ttl,
                allow_paid_fallback=req.allow_paid_fallback,
            )
        except UnknownTierError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except AllCandidatesExhaustedError as err:
            raise HTTPException(status_code=503, detail=str(err)) from err
        except PoolError as err:
            raise HTTPException(status_code=500, detail=str(err)) from err

        return {
            "data": resp.data.model_dump(),
            "tier": resp.tier,
            "model_alias": resp.model_alias,
            "provider": resp.provider,
            "cache_hit": resp.cache_hit,
            "latency_ms": resp.latency_ms,
            "usage": {
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "neurons": resp.usage.neurons,
                "cost_usd": resp.usage.cost_usd,
            },
            "attempts": resp.attempts,
        }

    @app.post("/v1/prune", dependencies=[Depends(_require_bearer_token)])
    def prune(usage_days: int = 35, log_days: int = 30) -> dict[str, int]:
        return state["pool"].prune(usage_days=usage_days, log_days=log_days)

    return app


app = create_app()