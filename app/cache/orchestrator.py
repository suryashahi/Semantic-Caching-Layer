"""End-to-end orchestrator connecting Embedder, FAISS lookup, Store, LLM, and Metrics."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from app.cache.embeddings import Embedder
from app.cache.faiss_lookup import (
    SemanticCacheConfig,
    SemanticFaissLookup,
    contains_volatile_keywords,
)
from app.cache.stores.base import CacheEntry, CacheStore
from app.llm.client import LLMClient
from app.metrics.tracker import MetricsTracker

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CachedQueryResult:
    """Normalized result returned by the semantic cache middleware."""

    cache_hit: bool
    namespace: str
    response: str
    model: str
    latency_ms: float
    similarity: Optional[float] = None
    matched_query: Optional[str] = None
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    bypassed: bool = False
    reason: str = "miss"
    guard_rejected_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "cache_hit": self.cache_hit,
            "namespace": self.namespace,
            "similarity": round(self.similarity, 4) if self.similarity is not None else None,
            "matched_query": self.matched_query,
            "latency_ms": round(self.latency_ms, 2),
            "tokens_saved": self.tokens_saved,
            "cost_saved_usd": round(self.cost_saved_usd, 6),
            "model": self.model,
            "bypassed": self.bypassed,
            "reason": self.reason,
            "guard_rejected_count": self.guard_rejected_count,
            "response": self.response,
        }


class SemanticCacheOrchestrator:
    """Coordinates prompt embedding, FAISS lookup, guarded routing, and write-through."""

    def __init__(
        self,
        *,
        config: SemanticCacheConfig,
        embedder: Embedder,
        lookup: SemanticFaissLookup,
        store: CacheStore,
        llm: LLMClient,
        metrics: MetricsTracker,
    ) -> None:
        self.config = config
        self.embedder = embedder
        self.lookup = lookup
        self.store = store
        self.llm = llm
        self.metrics = metrics

    def rebuild_index_from_store(self) -> int:
        """Warm FAISS on startup directly from persisted embeddings (no re-embedding)."""
        entries = self.store.list_active()
        rebuilt = 0
        now = time.time()
        for entry in entries:
            remaining_ttl = int(entry.expires_at - now)
            if remaining_ttl <= 0:
                continue
            if len(entry.embedding) != self.config.embedding_dim:
                logger.warning(
                    "Skipping stored key %s due to dim mismatch (%d != %d)",
                    entry.key,
                    len(entry.embedding),
                    self.config.embedding_dim,
                )
                continue
            evicted = self.lookup.upsert(
                entry.key,
                entry.query,
                entry.embedding,
                namespace=entry.namespace,
                ttl_sec=remaining_ttl,
            )
            if evicted:
                self.store.delete_many(evicted)
            rebuilt += 1
        logger.info("Rebuilt FAISS index from %s: %d active entries", self.store.backend_name, rebuilt)
        return rebuilt

    async def query(
        self,
        prompt: str,
        *,
        namespace: str = "default",
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        bypass_cache: bool = False,
        ttl_sec: Optional[int] = None,
        threshold_override: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> CachedQueryResult:
        t0 = time.perf_counter()

        # Pre-check bypass gates BEFORE spending CPU on embedding.
        bypass_reason: Optional[str] = None
        if bypass_cache:
            bypass_reason = "bypass:flag"
        elif temperature > self.config.max_cacheable_temperature:
            bypass_reason = "bypass:temperature"
        elif self.config.enable_volatile_bypass and contains_volatile_keywords(prompt):
            bypass_reason = "bypass:volatile_keyword"

        if bypass_reason is not None:
            llm_resp = await self.llm.generate(
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            self.metrics.record_bypass(
                namespace=namespace,
                query=prompt,
                latency_ms=total_ms,
                reason=bypass_reason,
            )
            return CachedQueryResult(
                cache_hit=False,
                namespace=namespace,
                response=llm_resp.text,
                model=llm_resp.model,
                latency_ms=total_ms,
                prompt_tokens=llm_resp.prompt_tokens,
                completion_tokens=llm_resp.completion_tokens,
                total_tokens=llm_resp.total_tokens,
                bypassed=True,
                reason=bypass_reason,
            )

        # Gate 2: Embed incoming prompt
        t_emb = time.perf_counter()
        embedding = self.embedder.embed(prompt)
        embed_ms = (time.perf_counter() - t_emb) * 1000.0

        # Gate 3 & 4: FAISS cosine search + threshold + false-hit guards
        lookup_res = self.lookup.search(
            prompt,
            embedding,
            namespace=namespace,
            threshold_override=threshold_override,
        )
        if lookup_res.evicted_keys:
            self.store.delete_many(lookup_res.evicted_keys)

        if lookup_res.cache_hit and lookup_res.external_key is not None:
            entry = self.store.get(lookup_res.external_key)
            if entry is not None:
                now = time.time()
                self.store.touch(entry.key, now)
                total_ms = (time.perf_counter() - t0) * 1000.0
                self.metrics.record_hit(
                    namespace=namespace,
                    query=prompt,
                    latency_ms=total_ms,
                    embed_latency_ms=embed_ms,
                    baseline_llm_latency_ms=entry.llm_latency_ms,
                    similarity=lookup_res.similarity or 0.0,
                    tokens_saved=entry.total_tokens,
                    cost_saved_usd=entry.cost_usd,
                    guard_rejected_count=lookup_res.guard_rejected_count,
                )
                return CachedQueryResult(
                    cache_hit=True,
                    namespace=namespace,
                    response=entry.response,
                    model=entry.model,
                    latency_ms=total_ms,
                    similarity=lookup_res.similarity,
                    matched_query=entry.query,
                    tokens_saved=entry.total_tokens,
                    cost_saved_usd=entry.cost_usd,
                    reason="hit",
                    guard_rejected_count=lookup_res.guard_rejected_count,
                    metadata=entry.metadata,
                )
            # Store record vanished or expired concurrently: clean stale FAISS ID & fall through.
            self.lookup.remove_by_external_keys(namespace, {lookup_res.external_key})

        # Miss path: call upstream LLM
        llm_resp = await self.llm.generate(
            prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        # Write-through: persist payload to store FIRST, then index vector in FAISS.
        now = time.time()
        effective_ttl = ttl_sec if ttl_sec is not None else self.config.ttl_for(namespace)
        key = uuid.uuid4().hex
        entry = CacheEntry(
            key=key,
            namespace=namespace,
            query=prompt,
            response=llm_resp.text,
            embedding=embedding.tolist(),
            model=llm_resp.model,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            total_tokens=llm_resp.total_tokens,
            llm_latency_ms=llm_resp.latency_ms,
            cost_usd=llm_resp.cost_usd,
            created_at=now,
            expires_at=now + effective_ttl,
            last_accessed_at=now,
            metadata=dict(metadata or {}),
        )
        self.store.set(entry)
        evicted_keys = self.lookup.upsert(
            key,
            prompt,
            embedding,
            namespace=namespace,
            ttl_sec=effective_ttl,
        )
        if evicted_keys:
            self.store.delete_many(evicted_keys)

        total_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record_miss(
            namespace=namespace,
            query=prompt,
            latency_ms=total_ms,
            embed_latency_ms=embed_ms,
            reason=lookup_res.reason,
            guard_rejected_count=lookup_res.guard_rejected_count,
        )
        return CachedQueryResult(
            cache_hit=False,
            namespace=namespace,
            response=llm_resp.text,
            model=llm_resp.model,
            latency_ms=total_ms,
            similarity=lookup_res.similarity,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            total_tokens=llm_resp.total_tokens,
            reason=lookup_res.reason,
            guard_rejected_count=lookup_res.guard_rejected_count,
            metadata=entry.metadata,
        )

    def invalidate_namespace(self, namespace: str) -> dict[str, Any]:
        """Drop all cached vectors and stored entries for a namespace instantly."""
        removed_vec_keys = self.lookup.invalidate_namespace(namespace)
        removed_store_count = self.store.delete_namespace(namespace)
        return {
            "namespace": namespace,
            "removed_vectors": len(removed_vec_keys),
            "removed_store_entries": removed_store_count,
        }
