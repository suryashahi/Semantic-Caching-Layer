"""FastAPI application factory for the Semantic Caching Layer proxy."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.api.analytics import router as analytics_router
from app.api.routes import router as core_router
from app.cache.embeddings import build_embedder
from app.cache.faiss_lookup import SemanticCacheConfig, SemanticFaissLookup
from app.cache.orchestrator import SemanticCacheOrchestrator
from app.cache.stores import build_store
from app.config import Settings, get_settings
from app.llm.client import build_llm_client
from app.metrics.tracker import MetricsTracker

logger = logging.getLogger(__name__)


def build_orchestrator(settings: Settings) -> SemanticCacheOrchestrator:
    """Assemble default orchestrator from environment settings."""
    cache_cfg = SemanticCacheConfig(
        embedding_dim=settings.embedding_dim,
        similarity_threshold=settings.similarity_threshold,
        namespace_thresholds=settings.namespace_thresholds,
        default_ttl_sec=settings.default_ttl_sec,
        namespace_ttls=settings.namespace_ttls,
        max_entries_per_namespace=settings.max_entries_per_namespace,
        top_k=settings.top_k,
        max_cacheable_temperature=settings.max_cacheable_temperature,
        enable_volatile_bypass=settings.enable_volatile_bypass,
        enable_entity_guard=settings.enable_entity_guard,
        enable_negation_guard=settings.enable_negation_guard,
        enable_antonym_guard=settings.enable_antonym_guard,
    )
    embedder = build_embedder(settings)
    store = build_store(settings)
    lookup = SemanticFaissLookup(cache_cfg)
    llm = build_llm_client(settings)
    metrics = MetricsTracker()
    return SemanticCacheOrchestrator(
        config=cache_cfg,
        embedder=embedder,
        lookup=lookup,
        store=store,
        llm=llm,
        metrics=metrics,
    )


def create_app(
    settings: Optional[Settings] = None,
    *,
    orchestrator: Optional[SemanticCacheOrchestrator] = None,
) -> FastAPI:
    """Create a reusable FastAPI instance with managed lifespan hooks."""
    cfg = settings or get_settings()
    owns_orchestrator = orchestrator is None

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        orch = orchestrator if orchestrator is not None else build_orchestrator(cfg)
        fastapi_app.state.settings = cfg
        fastapi_app.state.orchestrator = orch
        rebuilt = orch.rebuild_index_from_store()
        logger.info(
            "Semantic Caching Layer started (store=%s, embedder=%s, llm=%s, rebuilt=%d)",
            orch.store.backend_name,
            orch.embedder.model_name,
            orch.llm.provider_name,
            rebuilt,
        )
        try:
            yield
        finally:
            if owns_orchestrator:
                orch.store.close()

    fastapi_app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Low-latency semantic caching middleware with FAISS cosine search, "
            "guarded thresholds, and zero-Docker SQLite/Upstash/Redis adapters."
        ),
        lifespan=lifespan,
    )
    fastapi_app.include_router(core_router)
    fastapi_app.include_router(analytics_router)

    @fastapi_app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/dashboard")

    return fastapi_app


app = create_app()
