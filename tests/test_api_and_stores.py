"""Integration tests for stores, orchestrator, cold-start FAISS rebuild, and FastAPI routes."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.security import reset_rate_limiter
from app.cache.embeddings import HashEmbedder
from app.cache.faiss_lookup import SemanticCacheConfig, SemanticFaissLookup
from app.cache.orchestrator import SemanticCacheOrchestrator
from app.cache.stores import CacheEntry, MemoryStore, SQLiteStore, build_store
from app.config import Settings
from app.llm.client import MockLLMClient
from app.main import create_app
from app.metrics.tracker import MetricsTracker


def _make_orchestrator(tmp_path: Path, *, use_sqlite: bool = True) -> SemanticCacheOrchestrator:
    cfg = SemanticCacheConfig(
        embedding_dim=128,
        similarity_threshold=0.80,
        default_ttl_sec=3600,
    )
    store = SQLiteStore(tmp_path / "cache.db") if use_sqlite else MemoryStore()
    return SemanticCacheOrchestrator(
        config=cfg,
        embedder=HashEmbedder(dim=128),
        lookup=SemanticFaissLookup(cfg),  # Real FAISS IndexIDMap2(IndexFlatIP)!
        store=store,
        llm=MockLLMClient(simulated_latency_ms=10.0),
        metrics=MetricsTracker(),
    )


def test_sqlite_store_roundtrip_and_expiry(tmp_path: Path) -> None:
    now = 1000.0
    store = SQLiteStore(tmp_path / "test.db", clock=lambda: now)
    entry = CacheEntry(
        key="k1",
        namespace="support_v1",
        query="reset password",
        response="Use Forgot Password",
        embedding=[0.5, 0.5, 0.5, 0.5],
        model="mock",
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        llm_latency_ms=150.0,
        cost_usd=0.0001,
        created_at=now,
        expires_at=now + 60,
        last_accessed_at=now,
        metadata={"tenant": "acme"},
    )
    store.set(entry)
    loaded = store.get("k1")
    assert loaded is not None
    assert loaded.response == "Use Forgot Password"
    assert loaded.metadata == {"tenant": "acme"}
    assert len(loaded.embedding) == 4
    assert store.count("support_v1") == 1

    now = 2000.0  # Past TTL
    assert store.get("k1") is None
    assert store.count("support_v1") == 0
    store.close()


def test_upstash_without_credentials_falls_back_to_sqlite(tmp_path: Path) -> None:
    settings = Settings(
        cache_backend="upstash",
        sqlite_path=str(tmp_path / "fallback.db"),
        upstash_redis_rest_url="",
        upstash_redis_rest_token="",
        fallback_to_sqlite=True,
    )
    store = build_store(settings)
    assert store.backend_name == "sqlite"
    assert store.ping() is True
    store.close()


def test_cold_start_faiss_rebuild_from_sqlite(tmp_path: Path) -> None:
    orch1 = _make_orchestrator(tmp_path, use_sqlite=True)
    r1 = asyncio.run(
        orch1.query("Steps to reset my password", namespace="support_v2")
    )
    assert r1.cache_hit is False
    orch1.store.close()

    # Fresh orchestrator with empty FAISS index rebuilds from persisted SQLite entries.
    orch2 = _make_orchestrator(tmp_path, use_sqlite=True)
    rebuilt = orch2.rebuild_index_from_store()
    assert rebuilt == 1

    r2 = asyncio.run(
        orch2.query("Steps to reset my password", namespace="support_v2")
    )
    assert r2.cache_hit is True
    assert r2.tokens_saved > 0
    assert r2.matched_query == "Steps to reset my password"
    orch2.store.close()


def test_fastapi_proxy_analytics_guard_and_invalidation(tmp_path: Path) -> None:
    reset_rate_limiter()
    orch = _make_orchestrator(tmp_path, use_sqlite=True)
    app = create_app(Settings(rate_limit_per_min=0), orchestrator=orch)

    with TestClient(app) as client:
        # Health
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["store_backend"] == "sqlite"

        # 1. Initial query -> MISS
        r1 = client.post(
            "/v1/query",
            json={
                "query": "What is the refund window for Pro plans in 2025?",
                "namespace": "billing:v1",
            },
        )
        assert r1.status_code == 200
        assert r1.headers["X-Cache"] == "MISS"
        assert r1.json()["cache_hit"] is False

        # 2. Exact repeat -> HIT
        r2 = client.post(
            "/v1/query",
            json={
                "query": "What is the refund window for Pro plans in 2025?",
                "namespace": "billing:v1",
            },
        )
        assert r2.status_code == 200
        assert r2.headers["X-Cache"] == "HIT"
        assert r2.json()["cache_hit"] is True
        assert r2.json()["tokens_saved"] > 0

        # 3. Same phrasing, different year -> entity guard blocks false HIT!
        r3 = client.post(
            "/v1/query",
            json={
                "query": "What is the refund window for Pro plans in 2026?",
                "namespace": "billing:v1",
            },
        )
        assert r3.status_code == 200
        assert r3.headers["X-Cache"] == "MISS"
        assert r3.json()["guard_rejected_count"] >= 1
        assert r3.json()["reason"].startswith("guard:entity_mismatch")

        # 4. Volatile keyword -> BYPASS
        r4 = client.post(
            "/v1/query",
            json={
                "query": "What is the latest refund window?",
                "namespace": "billing:v1",
            },
        )
        assert r4.headers["X-Cache"] == "BYPASS"
        assert r4.json()["bypassed"] is True

        # 5. OpenAI-compatible endpoint MISS -> HIT
        c1 = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "How do I enable 2FA?"}],
            },
        )
        assert c1.status_code == 200
        assert c1.headers["X-Cache"] == "MISS"
        c2 = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "How do I enable 2FA?"}],
            },
        )
        assert c2.headers["X-Cache"] == "HIT"
        assert c2.json()["usage"]["total_tokens"] == 0
        assert c2.json()["cache"]["tokens_saved"] > 0

        # 6. Analytics & HTML dashboard
        a = client.get("/v1/analytics")
        assert a.status_code == 200
        data = a.json()
        assert data["total_requests"] == 6
        assert data["cache_hits"] == 2
        assert data["cache_bypasses"] == 1
        assert data["guard_rejections"] >= 1
        assert data["total_tokens_saved"] > 0

        dash = client.get("/dashboard")
        assert dash.status_code == 200
        assert "Semantic Caching Layer" in dash.text

        # 7. Namespace invalidation
        inv = client.delete("/v1/cache/billing:v1")
        assert inv.status_code == 200
        assert inv.json()["removed_vectors"] >= 1

        r5 = client.post(
            "/v1/query",
            json={
                "query": "What is the refund window for Pro plans in 2025?",
                "namespace": "billing:v1",
            },
        )
        assert r5.headers["X-Cache"] == "MISS"

    orch.store.close()


def test_root_redirect_rate_limit_and_admin_token(tmp_path: Path) -> None:
    reset_rate_limiter()
    orch = _make_orchestrator(tmp_path, use_sqlite=True)
    settings = Settings(rate_limit_per_min=2, admin_token="super-secret-token")
    app = create_app(settings, orchestrator=orch)

    with TestClient(app) as client:
        # 1. Root redirects directly to /dashboard
        root = client.get("/", follow_redirects=False)
        assert root.status_code == 307
        assert root.headers["location"] == "/dashboard"

        # 2. Rate limiting across /v1/query and /v1/chat/completions
        assert client.post("/v1/query", json={"query": "hello one"}).status_code == 200
        assert (
            client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello two"}]},
            ).status_code
            == 200
        )
        blocked = client.post("/v1/query", json={"query": "hello three"})
        assert blocked.status_code == 429
        assert blocked.headers.get("retry-after") == "60"

        # Different forwarded IP gets its own bucket
        other_ip = client.post(
            "/v1/query",
            json={"query": "hello other ip"},
            headers={"X-Forwarded-For": "203.0.113.9"},
        )
        assert other_ip.status_code == 200

        # 3. Admin endpoints require X-Admin-Token when ADMIN_TOKEN is set
        assert client.post("/v1/analytics/reset").status_code == 403
        assert (
            client.post(
                "/v1/analytics/reset", headers={"X-Admin-Token": "wrong"}
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/v1/analytics/reset", headers={"X-Admin-Token": "super-secret-token"}
            ).status_code
            == 200
        )

        assert client.delete("/v1/cache/default").status_code == 403
        assert (
            client.delete(
                "/v1/cache/default", headers={"X-Admin-Token": "wrong"}
            ).status_code
            == 403
        )
        assert (
            client.delete(
                "/v1/cache/default", headers={"X-Admin-Token": "super-secret-token"}
            ).status_code
            == 200
        )

    reset_rate_limiter()
    orch.store.close()
