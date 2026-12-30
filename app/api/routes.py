"""Core semantic cache proxy routes: /v1/query, /v1/chat/completions, cache admin, /health."""

from __future__ import annotations

import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.api.security import check_rate_limit, require_admin_token
from app.cache.orchestrator import CachedQueryResult, SemanticCacheOrchestrator

router = APIRouter()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Incoming user prompt")
    namespace: str = Field(
        default="default",
        description="Isolation key, e.g. tenant_id:model_version:prompt_version",
    )
    system_prompt: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0, le=8192)
    bypass_cache: bool = False
    ttl_sec: Optional[int] = Field(default=None, gt=0)
    threshold_override: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "default"
    messages: list[ChatMessage] = Field(..., min_length=1)
    namespace: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, gt=0, le=8192)
    bypass_cache: bool = False


def _get_orchestrator(request: Request) -> SemanticCacheOrchestrator:
    return request.app.state.orchestrator


def _apply_cache_headers(response: Response, result: CachedQueryResult) -> None:
    if result.bypassed:
        response.headers["X-Cache"] = "BYPASS"
    elif result.cache_hit:
        response.headers["X-Cache"] = "HIT"
    else:
        response.headers["X-Cache"] = "MISS"
    response.headers["X-Cache-Namespace"] = result.namespace
    response.headers["X-Cache-Latency-Ms"] = f"{result.latency_ms:.2f}"
    if result.similarity is not None:
        response.headers["X-Cache-Similarity"] = f"{result.similarity:.4f}"


@router.get("/health", tags=["system"])
async def health(request: Request) -> dict[str, Any]:
    orch = _get_orchestrator(request)
    store_ok = orch.store.ping()
    return {
        "status": "ok" if store_ok else "degraded",
        "store_backend": orch.store.backend_name,
        "store_healthy": store_ok,
        "embedder": orch.embedder.model_name,
        "llm_provider": orch.llm.provider_name,
        "llm_model": orch.llm.model_name,
        "similarity_threshold": orch.config.similarity_threshold,
        "active_vectors_by_namespace": orch.lookup.namespace_stats(),
        "stored_entries": orch.store.count(),
    }


@router.post("/v1/query", tags=["proxy"])
async def semantic_query(
    payload: QueryRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    check_rate_limit(request)
    orch = _get_orchestrator(request)
    result = await orch.query(
        payload.query,
        namespace=payload.namespace,
        system_prompt=payload.system_prompt,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        bypass_cache=payload.bypass_cache,
        ttl_sec=payload.ttl_sec,
        threshold_override=payload.threshold_override,
        metadata=payload.metadata,
    )
    _apply_cache_headers(response, result)
    return result.to_api_dict()


@router.post("/v1/chat/completions", tags=["proxy"])
async def chat_completions(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    """OpenAI-compatible proxy endpoint that transparently caches user prompts."""
    system_parts = [m.content for m in payload.messages if m.role == "system"]
    user_parts = [m.content for m in payload.messages if m.role == "user"]
    if not user_parts:
        raise HTTPException(
            status_code=400, detail="At least one user message is required."
        )
    # Scope namespace by model version automatically when caller doesn't supply one.
    prompt = user_parts[-1]
    system_prompt = "\n".join(system_parts) if system_parts else None
    namespace = payload.namespace or f"chat:{payload.model}"

    check_rate_limit(request)
    orch = _get_orchestrator(request)
    result = await orch.query(
        prompt,
        namespace=namespace,
        system_prompt=system_prompt,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        bypass_cache=payload.bypass_cache,
    )
    _apply_cache_headers(response, result)

    return {
        "id": f"chatcmpl-scl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": result.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.response},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0 if result.cache_hit else result.prompt_tokens,
            "completion_tokens": 0 if result.cache_hit else result.completion_tokens,
            "total_tokens": 0 if result.cache_hit else result.total_tokens,
        },
        "cache": {
            "hit": result.cache_hit,
            "bypassed": result.bypassed,
            "namespace": result.namespace,
            "similarity": round(result.similarity, 4) if result.similarity is not None else None,
            "matched_query": result.matched_query,
            "reason": result.reason,
            "latency_ms": round(result.latency_ms, 2),
            "tokens_saved": result.tokens_saved,
            "cost_saved_usd": round(result.cost_saved_usd, 6),
        },
    }


@router.delete("/v1/cache/{namespace:path}", tags=["admin"])
async def invalidate_namespace(namespace: str, request: Request) -> dict[str, Any]:
    """Instant invalidation of all vectors & entries in a namespace."""
    require_admin_token(request)
    orch = _get_orchestrator(request)
    return orch.invalidate_namespace(namespace)
