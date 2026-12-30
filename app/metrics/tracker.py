"""Thread-safe analytics tracker for hit rate, latency percentiles, and savings."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def _percentile(samples: deque[float], q: float) -> float:
    if not samples:
        return 0.0
    return float(np.percentile(np.asarray(samples, dtype=np.float64), q))


@dataclass(slots=True)
class _NamespaceCounters:
    requests: int = 0
    hits: int = 0
    misses: int = 0
    bypasses: int = 0
    guard_rejections: int = 0
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0


class MetricsTracker:
    """In-memory rolling metrics for the semantic caching analytics endpoint."""

    def __init__(self, *, window_size: int = 2_000) -> None:
        self._lock = threading.RLock()
        self._started_at = time.time()
        self._total_requests = 0
        self._hits = 0
        self._misses = 0
        self._bypasses = 0
        self._guard_rejections = 0
        self._total_tokens_saved = 0
        self._total_cost_saved_usd = 0.0
        self._total_latency_saved_ms = 0.0
        self._hit_latencies_ms: deque[float] = deque(maxlen=window_size)
        self._miss_latencies_ms: deque[float] = deque(maxlen=window_size)
        self._embed_latencies_ms: deque[float] = deque(maxlen=window_size)
        self._by_namespace: dict[str, _NamespaceCounters] = {}
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=25)

    def _ns(self, namespace: str) -> _NamespaceCounters:
        counters = self._by_namespace.get(namespace)
        if counters is None:
            counters = _NamespaceCounters()
            self._by_namespace[namespace] = counters
        return counters

    def record_hit(
        self,
        *,
        namespace: str,
        query: str,
        latency_ms: float,
        embed_latency_ms: float,
        baseline_llm_latency_ms: float,
        similarity: float,
        tokens_saved: int,
        cost_saved_usd: float,
        guard_rejected_count: int = 0,
    ) -> None:
        saved_ms = max(0.0, baseline_llm_latency_ms - latency_ms)
        with self._lock:
            self._total_requests += 1
            self._hits += 1
            self._guard_rejections += guard_rejected_count
            self._total_tokens_saved += tokens_saved
            self._total_cost_saved_usd += cost_saved_usd
            self._total_latency_saved_ms += saved_ms
            self._hit_latencies_ms.append(latency_ms)
            self._embed_latencies_ms.append(embed_latency_ms)

            ns = self._ns(namespace)
            ns.requests += 1
            ns.hits += 1
            ns.guard_rejections += guard_rejected_count
            ns.tokens_saved += tokens_saved
            ns.cost_saved_usd += cost_saved_usd

            self._recent_events.appendleft(
                {
                    "ts": round(time.time(), 2),
                    "outcome": "HIT",
                    "namespace": namespace,
                    "query": query[:80],
                    "similarity": round(similarity, 4),
                    "latency_ms": round(latency_ms, 2),
                    "tokens_saved": tokens_saved,
                    "cost_saved_usd": round(cost_saved_usd, 6),
                }
            )

    def record_miss(
        self,
        *,
        namespace: str,
        query: str,
        latency_ms: float,
        embed_latency_ms: float,
        reason: str,
        guard_rejected_count: int = 0,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._misses += 1
            self._guard_rejections += guard_rejected_count
            self._miss_latencies_ms.append(latency_ms)
            self._embed_latencies_ms.append(embed_latency_ms)

            ns = self._ns(namespace)
            ns.requests += 1
            ns.misses += 1
            ns.guard_rejections += guard_rejected_count

            self._recent_events.appendleft(
                {
                    "ts": round(time.time(), 2),
                    "outcome": "MISS",
                    "reason": reason,
                    "namespace": namespace,
                    "query": query[:80],
                    "similarity": None,
                    "latency_ms": round(latency_ms, 2),
                    "tokens_saved": 0,
                    "cost_saved_usd": 0.0,
                }
            )

    def record_bypass(
        self,
        *,
        namespace: str,
        query: str,
        latency_ms: float,
        reason: str,
    ) -> None:
        with self._lock:
            self._total_requests += 1
            self._bypasses += 1
            self._miss_latencies_ms.append(latency_ms)

            ns = self._ns(namespace)
            ns.requests += 1
            ns.bypasses += 1

            self._recent_events.appendleft(
                {
                    "ts": round(time.time(), 2),
                    "outcome": "BYPASS",
                    "reason": reason,
                    "namespace": namespace,
                    "query": query[:80],
                    "similarity": None,
                    "latency_ms": round(latency_ms, 2),
                    "tokens_saved": 0,
                    "cost_saved_usd": 0.0,
                }
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            eligible = self._hits + self._misses
            hit_rate = (self._hits / eligible) if eligible > 0 else 0.0
            avg_latency_saved = (
                self._total_latency_saved_ms / self._hits if self._hits > 0 else 0.0
            )
            return {
                "uptime_sec": round(time.time() - self._started_at, 1),
                "total_requests": self._total_requests,
                "cache_hits": self._hits,
                "cache_misses": self._misses,
                "cache_bypasses": self._bypasses,
                "guard_rejections": self._guard_rejections,
                "hit_rate": round(hit_rate, 4),
                "hit_rate_pct": round(hit_rate * 100.0, 2),
                "avg_latency_saved_ms": round(avg_latency_saved, 2),
                "hit_latency_p50_ms": round(_percentile(self._hit_latencies_ms, 50), 2),
                "hit_latency_p95_ms": round(_percentile(self._hit_latencies_ms, 95), 2),
                "miss_latency_p50_ms": round(_percentile(self._miss_latencies_ms, 50), 2),
                "miss_latency_p95_ms": round(_percentile(self._miss_latencies_ms, 95), 2),
                "embed_latency_p95_ms": round(_percentile(self._embed_latencies_ms, 95), 2),
                "total_tokens_saved": self._total_tokens_saved,
                "estimated_dollars_saved": round(self._total_cost_saved_usd, 6),
                "namespaces": {
                    name: {
                        "requests": c.requests,
                        "hits": c.hits,
                        "misses": c.misses,
                        "bypasses": c.bypasses,
                        "guard_rejections": c.guard_rejections,
                        "hit_rate": round(
                            c.hits / (c.hits + c.misses), 4
                        )
                        if (c.hits + c.misses) > 0
                        else 0.0,
                        "tokens_saved": c.tokens_saved,
                        "estimated_dollars_saved": round(c.cost_saved_usd, 6),
                    }
                    for name, c in self._by_namespace.items()
                },
                "recent_events": list(self._recent_events),
            }

    def reset(self) -> None:
        with self._lock:
            self._started_at = time.time()
            self._total_requests = 0
            self._hits = 0
            self._misses = 0
            self._bypasses = 0
            self._guard_rejections = 0
            self._total_tokens_saved = 0
            self._total_cost_saved_usd = 0.0
            self._total_latency_saved_ms = 0.0
            self._hit_latencies_ms.clear()
            self._miss_latencies_ms.clear()
            self._embed_latencies_ms.clear()
            self._by_namespace.clear()
            self._recent_events.clear()
