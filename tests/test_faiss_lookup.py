"""Unit tests for the core FAISS + similarity threshold lookup module."""

from __future__ import annotations

import numpy as np
import pytest

from app.cache import (
    SemanticCacheConfig,
    SemanticFaissLookup,
    check_antonym_mismatch,
    check_entity_mismatch,
    check_negation_mismatch,
    contains_volatile_keywords,
    normalize_vector,
)


class _ExactInnerProductIndex:
    """In-memory double implementing the faiss.IndexIDMap2(IndexFlatIP) contract."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors: dict[int, np.ndarray] = {}

    @property
    def ntotal(self) -> int:
        return len(self._vectors)

    def add_with_ids(self, x: np.ndarray, ids: np.ndarray) -> None:
        for row, vec_id in zip(x, ids):
            self._vectors[int(vec_id)] = np.asarray(row, dtype=np.float32).copy()

    def remove_ids(self, ids: np.ndarray) -> int:
        removed = 0
        for vec_id in ids:
            if self._vectors.pop(int(vec_id), None) is not None:
                removed += 1
        return removed

    def search(self, x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q = x[0]
        scored = [
            (float(np.dot(q, v)), vid) for vid, v in self._vectors.items()
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        scores = np.full((1, k), -np.inf, dtype=np.float32)
        ids = np.full((1, k), -1, dtype=np.int64)
        for i, (s, vid) in enumerate(scored[:k]):
            scores[0, i] = s
            ids[0, i] = vid
        return scores, ids


class _FakeClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _make_vec(dim: int, angle: float) -> np.ndarray:
    """Construct a unit vector on the (0, 1) plane for exact cosine control."""
    vec = np.zeros(dim, dtype=np.float32)
    vec[0] = np.cos(angle)
    vec[1] = np.sin(angle)
    return vec


def test_normalize_vector_validates_shape_and_zero_norm() -> None:
    unit = normalize_vector([3.0, 4.0, 0.0, 0.0], expected_dim=4)
    assert unit.shape == (1, 4)
    assert unit.dtype == np.float32
    assert np.isclose(np.linalg.norm(unit), 1.0)

    with pytest.raises(ValueError, match="Expected embedding dim"):
        normalize_vector([1.0, 2.0], expected_dim=4)
    with pytest.raises(ValueError, match="zero-length"):
        normalize_vector([0.0, 0.0, 0.0, 0.0], expected_dim=4)
    with pytest.raises(ValueError, match="NaN"):
        normalize_vector([1.0, float("nan"), 0.0, 0.0], expected_dim=4)


def test_cosine_threshold_hit_and_miss() -> None:
    cfg = SemanticCacheConfig(embedding_dim=8, similarity_threshold=0.90)
    lookup = SemanticFaissLookup(cfg, index_factory=_ExactInnerProductIndex)

    cached_vec = _make_vec(8, 0.0)
    lookup.upsert("k1", "Steps to reset a forgotten password?", cached_vec, namespace="support_v2")

    # cos(0.35) ~= 0.939 >= 0.90 -> HIT
    near_vec = _make_vec(8, 0.35)
    hit = lookup.search("How can I change my forgotten password?", near_vec, namespace="support_v2")
    assert hit.cache_hit is True
    assert hit.external_key == "k1"
    assert hit.matched_query == "Steps to reset a forgotten password?"
    assert hit.similarity is not None and hit.similarity >= 0.90
    assert hit.reason == "hit"

    # cos(0.60) ~= 0.825 < 0.90 -> MISS
    far_vec = _make_vec(8, 0.60)
    miss = lookup.search("How do I export invoices?", far_vec, namespace="support_v2")
    assert miss.cache_hit is False
    assert miss.reason == "miss"


def test_namespace_isolation_and_invalidation() -> None:
    cfg = SemanticCacheConfig(embedding_dim=8, similarity_threshold=0.90)
    lookup = SemanticFaissLookup(cfg, index_factory=_ExactInnerProductIndex)
    v = _make_vec(8, 0.0)

    lookup.upsert("t1_k1", "Reset password", v, namespace="tenant_a:v1")
    assert lookup.search("Reset password", v, namespace="tenant_b:v1").cache_hit is False
    assert lookup.search("Reset password", v, namespace="tenant_a:v1").cache_hit is True

    invalidated = lookup.invalidate_namespace("tenant_a:v1")
    assert invalidated == ["t1_k1"]
    assert lookup.search("Reset password", v, namespace="tenant_a:v1").cache_hit is False


def test_entity_guard_blocks_year_mismatch_and_hits_rank_2() -> None:
    cfg = SemanticCacheConfig(embedding_dim=8, similarity_threshold=0.90, top_k=3)
    lookup = SemanticFaissLookup(cfg, index_factory=_ExactInnerProductIndex)

    # Rank #1 (angle 0.05 -> cos ~= 0.999) is 2025 -> must be rejected for 2026 query.
    lookup.upsert(
        "k_2025",
        "What is the refund window for Pro plans in 2025?",
        _make_vec(8, 0.05),
        namespace="billing",
    )
    query_vec = _make_vec(8, 0.0)
    miss = lookup.search(
        "What is the refund window for Pro plans in 2026?",
        query_vec,
        namespace="billing",
    )
    assert miss.cache_hit is False
    assert miss.guard_rejected_count == 1
    assert miss.reason.startswith("guard:entity_mismatch")

    # Now store rank #2 (angle 0.20 -> cos ~= 0.980) for 2026 -> lookup skips #1 and hits #2.
    lookup.upsert(
        "k_2026",
        "What is the refund window for Pro plans in 2026?",
        _make_vec(8, 0.20),
        namespace="billing",
    )
    hit = lookup.search(
        "What is the refund window for Pro plans in 2026?",
        query_vec,
        namespace="billing",
    )
    assert hit.cache_hit is True
    assert hit.external_key == "k_2026"
    assert hit.guard_rejected_count == 1


def test_volatile_keyword_and_bypass_controls() -> None:
    assert contains_volatile_keywords("What is the latest pricing?") is True
    assert contains_volatile_keywords("What is the refund window?") is False

    cfg = SemanticCacheConfig(embedding_dim=8, similarity_threshold=0.90)
    lookup = SemanticFaissLookup(cfg, index_factory=_ExactInnerProductIndex)
    v = _make_vec(8, 0.0)
    lookup.upsert("k1", "What is the pricing?", v, namespace="sales")

    r_flag = lookup.search("What is the pricing?", v, namespace="sales", bypass_cache=True)
    assert r_flag.bypassed is True and r_flag.reason == "bypass:flag"

    r_temp = lookup.search("What is the pricing?", v, namespace="sales", temperature=0.8)
    assert r_temp.bypassed is True and r_temp.reason == "bypass:temperature"

    r_vol = lookup.search("What is the latest pricing?", v, namespace="sales")
    assert r_vol.bypassed is True and r_vol.reason == "bypass:volatile_keyword"


def test_negation_and_antonym_guards() -> None:
    assert check_negation_mismatch("How do I enable 2FA?", "How do I not enable 2FA?") is not None
    assert check_negation_mismatch("How do I enable 2FA?", "Steps to enable 2FA?") is None
    assert check_antonym_mismatch("How do I upgrade my plan?", "How do I downgrade my plan?") is not None
    assert check_entity_mismatch("Cost of $49 plan?", "Cost of $99 plan?") is not None
    assert check_entity_mismatch("Limit is 1,000 requests", "Limit is 1000 requests") is None


def test_ttl_expiration_and_lru_eviction() -> None:
    clock = _FakeClock()
    cfg = SemanticCacheConfig(
        embedding_dim=8,
        similarity_threshold=0.90,
        default_ttl_sec=60,
        max_entries_per_namespace=2,
    )
    lookup = SemanticFaissLookup(cfg, index_factory=_ExactInnerProductIndex, clock=clock)

    lookup.upsert("k1", "Prompt one", _make_vec(8, 0.0), namespace="ns")
    clock.advance(10)
    lookup.upsert("k2", "Prompt two", _make_vec(8, 1.0), namespace="ns")

    # Touch k1 so k2 becomes the least-recently-used entry.
    assert lookup.search("Prompt one", _make_vec(8, 0.0), namespace="ns").external_key == "k1"

    # Inserting k3 must evict k2 (LRU), keeping k1 and k3.
    evicted = lookup.upsert("k3", "Prompt three", _make_vec(8, 2.0), namespace="ns")
    assert evicted == ["k2"]
    assert lookup.namespace_stats() == {"ns": 2}

    # Advance past TTL for k1 and k3 -> lazy purge on search returns miss + evicted key.
    clock.advance(61)
    res = lookup.search("Prompt one", _make_vec(8, 0.0), namespace="ns")
    assert res.cache_hit is False
    assert "k1" in res.evicted_keys
