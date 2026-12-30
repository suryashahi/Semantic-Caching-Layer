"""Core FAISS vector search, similarity threshold routing, and false-hit guards.

Implements PRD 04 (Semantic Caching Layer) lookup mechanics:
- L2-normalized float32 embeddings with per-namespace `faiss.IndexIDMap2(IndexFlatIP)`
  so inner product equals exact cosine similarity with zero cross-tenant leakage.
- Configurable cosine similarity threshold (`threshold`, default 0.90) with
  optional per-namespace overrides.
- Pre-lookup bypass for explicit flags, non-deterministic temperature, and
  word-boundary volatile/time-sensitive keywords (e.g., "today", "latest").
- Post-match guards to prevent high-cosine false positives:
    * Numeric / date / version / currency entity mismatch (e.g., "2025" vs "2026")
    * Negation polarity mismatch (e.g., "enable" vs "do not enable")
    * Antonym / action-polarity mismatch (e.g., "upgrade" vs "downgrade")
    * Optional caller-supplied domain guard (plan tiers, SKUs, regions, etc.)
- Per-namespace TTL expiration, O(1) OrderedDict LRU eviction, and instant
  namespace invalidation on model or prompt version bumps.
- Thread-safe access via RLock (prevents concurrent FAISS read/write crashes).

Note: `faiss_lookup.py` manages the in-memory vector index and lightweight
routing metadata. Full LLM response payloads and durable state live behind a
`CacheStore` adapter (SQLite / Upstash Redis / Redis / in-memory), keyed by
`external_key`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol

import numpy as np

logger = logging.getLogger(__name__)

# Type alias for a guard function: (incoming_query, cached_query) -> reject_reason | None
GuardFn = Callable[[str, str], Optional[str]]


# ---------------------------------------------------------------------------
# Configuration & Data Models
# ---------------------------------------------------------------------------

DEFAULT_VOLATILE_PATTERNS: tuple[str, ...] = (
    r"\btoday\b",
    r"\btonight\b",
    r"\byesterday\b",
    r"\btomorrow\b",
    r"\bright\s+now\b",
    r"\bnow\b",
    r"\blatest\b",
    r"\bcurrent(?:ly)?\b",
    r"\blive\b",
    r"\breal[\s-]?time\b",
    r"\bbreaking\b",
    r"\bstock\s+price\b",
    r"\bweather\b",
    r"\bthis\s+(?:morning|afternoon|evening|week|month)\b",
)

_VOLATILE_RE = re.compile("|".join(DEFAULT_VOLATILE_PATTERNS), re.IGNORECASE)

# Extract normalized numeric/date/version/currency tokens for entity guard.
_NUMBER_TOKEN_RE = re.compile(
    r"(?:[$€£¥]\s?\d+(?:,\d{3})*(?:\.\d+)?)"  # currency values ($49, €1,200.50)
    r"|(?:\bv\d+(?:\.\d+)*\b)"  # versions (v2, v3.11.0)
    r"|(?:\b\d{4}-\d{2}-\d{2}\b)"  # ISO dates (2026-04-01)
    r"|(?:\b\d+(?:,\d{3})*(?:\.\d+)?\s?%)"  # percentages (15%)
    r"|(?:\b\d+(?:,\d{3})*(?:\.\d+)?\b)",  # plain integers, years, decimals
    re.IGNORECASE,
)

# Negation tokens (normalized lower-case; contractions handled explicitly).
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|without|cannot|can't|cant|"
    r"won't|wont|don't|dont|doesn't|doesnt|didn't|didnt|isn't|isnt|"
    r"aren't|arent|wasn't|wasnt|weren't|werent|shouldn't|shouldnt|"
    r"wouldn't|wouldnt|couldn't|couldnt|haven't|havent|hasn't|hasnt|"
    r"hadn't|hadnt|mustn't|mustnt)\b",
    re.IGNORECASE,
)

# Pairs of opposing domain/action terms that embed close together in cosine space
# yet invert the required answer.
_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("enable", "disable"),
    ("include", "exclude"),
    ("allow", "deny"),
    ("allow", "block"),
    ("grant", "revoke"),
    ("create", "delete"),
    ("add", "remove"),
    ("install", "uninstall"),
    ("start", "stop"),
    ("activate", "deactivate"),
    ("lock", "unlock"),
    ("upgrade", "downgrade"),
    ("increase", "decrease"),
    ("minimum", "maximum"),
    ("min", "max"),
    ("before", "after"),
    ("above", "below"),
    ("inbound", "outbound"),
    ("encrypt", "decrypt"),
    ("subscribe", "unsubscribe"),
    ("cancel", "renew"),
    ("monthly", "annual"),
    ("monthly", "yearly"),
    ("free", "paid"),
)


@dataclass(slots=True)
class SemanticCacheConfig:
    """Configuration for the FAISS semantic cache lookup module."""

    embedding_dim: int = 384  # BAAI/bge-small-en-v1.5 default
    similarity_threshold: float = 0.90  # Global cosine cutoff (PRD sweeps 0.78–0.95)
    namespace_thresholds: dict[str, float] = field(default_factory=dict)
    default_ttl_sec: int = 86_400  # 24 hours
    namespace_ttls: dict[str, int] = field(default_factory=dict)
    max_entries_per_namespace: int = 5_000  # LRU cap per namespace
    top_k: int = 5  # Inspect top-k so TTL/guard misses can check rank #2+
    max_cacheable_temperature: float = 0.3  # Bypass non-deterministic requests
    enable_volatile_bypass: bool = True
    enable_entity_guard: bool = True
    enable_negation_guard: bool = True
    enable_antonym_guard: bool = True

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if not (-1.0 <= self.similarity_threshold <= 1.0):
            raise ValueError("similarity_threshold must be within [-1.0, 1.0]")
        for ns, val in self.namespace_thresholds.items():
            if not (-1.0 <= val <= 1.0):
                raise ValueError(
                    f"namespace threshold for {ns!r} must be within [-1.0, 1.0]"
                )
        if self.default_ttl_sec <= 0:
            raise ValueError("default_ttl_sec must be positive")
        for ns, ttl in self.namespace_ttls.items():
            if ttl <= 0:
                raise ValueError(f"namespace TTL for {ns!r} must be positive")
        if self.max_entries_per_namespace <= 0:
            raise ValueError("max_entries_per_namespace must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")

    def threshold_for(self, namespace: str) -> float:
        return self.namespace_thresholds.get(namespace, self.similarity_threshold)

    def ttl_for(self, namespace: str) -> int:
        return self.namespace_ttls.get(namespace, self.default_ttl_sec)


@dataclass(slots=True)
class VectorMeta:
    """Lightweight metadata stored alongside each FAISS vector ID."""

    vector_id: int
    external_key: str  # Key linking to Redis / Upstash / SQLite response record
    namespace: str
    query: str
    created_at: float
    expires_at: float
    last_accessed_at: float

    def is_expired(self, now: float) -> bool:
        return now >= self.expires_at

    def to_dict(self) -> dict:
        return {
            "vector_id": self.vector_id,
            "external_key": self.external_key,
            "namespace": self.namespace,
            "query": self.query,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "last_accessed_at": self.last_accessed_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> VectorMeta:
        return cls(
            vector_id=int(data["vector_id"]),
            external_key=str(data["external_key"]),
            namespace=str(data["namespace"]),
            query=str(data["query"]),
            created_at=float(data["created_at"]),
            expires_at=float(data["expires_at"]),
            last_accessed_at=float(data["last_accessed_at"]),
        )


@dataclass(slots=True)
class LookupResult:
    """Outcome of a semantic cache lookup."""

    cache_hit: bool
    namespace: str
    similarity: Optional[float] = None
    external_key: Optional[str] = None
    matched_query: Optional[str] = None
    vector_id: Optional[int] = None
    lookup_latency_ms: float = 0.0
    bypassed: bool = False
    reason: str = "miss"  # "hit" | "miss" | "empty_namespace" | "bypass:*" | "guard:*"
    guard_rejected_count: int = 0
    evicted_keys: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Vector & Guard Helpers
# ---------------------------------------------------------------------------

def normalize_vector(vector: np.ndarray | list[float], expected_dim: int) -> np.ndarray:
    """Convert to a C-contiguous float32 unit vector shaped (1, expected_dim)."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.shape[0] != expected_dim:
        raise ValueError(
            f"Expected embedding dim {expected_dim}, got {arr.shape[0]}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding contains NaN or infinite values")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Cannot normalize zero-length embedding vector")
    return np.ascontiguousarray((arr / norm).reshape(1, expected_dim), dtype=np.float32)


def _normalize_query_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def contains_volatile_keywords(query: str) -> bool:
    """Return True if the query contains time-sensitive keywords."""
    return bool(_VOLATILE_RE.search(query))


def _extract_entity_tokens(text: str) -> set[str]:
    """Extract normalized numbers, years, dates, versions, and currency values."""
    tokens: set[str] = set()
    for raw in _NUMBER_TOKEN_RE.findall(text):
        cleaned = re.sub(r"[\s,]", "", raw.lower())
        tokens.add(cleaned)
    return tokens


def check_entity_mismatch(query: str, cached_query: str) -> Optional[str]:
    """Reject match if numeric/date/version/currency entity sets differ."""
    q_entities = _extract_entity_tokens(query)
    c_entities = _extract_entity_tokens(cached_query)
    if q_entities != c_entities:
        return f"entity_mismatch:{sorted(q_entities)}!={sorted(c_entities)}"
    return None


def check_negation_mismatch(query: str, cached_query: str) -> Optional[str]:
    """Reject match if negation token polarity differs."""
    q_has_neg = len(_NEGATION_RE.findall(query)) % 2 == 1
    c_has_neg = len(_NEGATION_RE.findall(cached_query)) % 2 == 1
    if q_has_neg != c_has_neg:
        return f"negation_mismatch:query={q_has_neg},cached={c_has_neg}"
    return None


def _tokenize_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def check_antonym_mismatch(query: str, cached_query: str) -> Optional[str]:
    """Reject match if one query uses an action/term and the other its antonym."""
    q_words = _tokenize_words(query)
    c_words = _tokenize_words(cached_query)
    for term_a, term_b in _ANTONYM_PAIRS:
        if (term_a in q_words and term_b in c_words) or (
            term_b in q_words and term_a in c_words
        ):
            return f"antonym_mismatch:{term_a}<->{term_b}"
    return None


def default_guard(
    query: str,
    cached_query: str,
    config: SemanticCacheConfig,
) -> Optional[str]:
    """Run all enabled built-in false-positive guards."""
    if config.enable_entity_guard:
        if reason := check_entity_mismatch(query, cached_query):
            return reason
    if config.enable_negation_guard:
        if reason := check_negation_mismatch(query, cached_query):
            return reason
    if config.enable_antonym_guard:
        if reason := check_antonym_mismatch(query, cached_query):
            return reason
    return None


# ---------------------------------------------------------------------------
# FAISS Index Backend Protocol (enables unit testing without native binaries)
# ---------------------------------------------------------------------------

class _FaissIndexLike(Protocol):
    @property
    def ntotal(self) -> int: ...
    def add_with_ids(self, x: np.ndarray, ids: np.ndarray) -> None: ...
    def remove_ids(self, x: np.ndarray) -> int: ...
    def search(self, x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]: ...


def _default_index_factory(dim: int) -> _FaissIndexLike:
    try:
        import faiss  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "faiss-cpu is required for SemanticFaissLookup. "
            "Install it with: pip install faiss-cpu"
        ) from exc
    return faiss.IndexIDMap2(faiss.IndexFlatIP(dim))


def _namespace_filename(namespace: str) -> str:
    """Create a Windows/POSIX-safe filename stem for any namespace string."""
    digest = hashlib.sha256(namespace.encode("utf-8")).hexdigest()[:16]
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", namespace)[:32].strip("_") or "ns"
    return f"{safe}_{digest}"


# ---------------------------------------------------------------------------
# Namespace Partition Container
# ---------------------------------------------------------------------------

class _NamespacePartition:
    """Isolated FAISS index + LRU/TTL metadata table for a single namespace."""

    def __init__(self, index: _FaissIndexLike) -> None:
        self.index = index
        # Ordered oldest-accessed -> newest-accessed for O(1) LRU eviction.
        self.entries: OrderedDict[int, VectorMeta] = OrderedDict()
        # Normalized query string -> vector_id for exact-query deduplication.
        self.query_to_id: dict[str, int] = {}


# ---------------------------------------------------------------------------
# Core Lookup Module
# ---------------------------------------------------------------------------

class SemanticFaissLookup:
    """Per-namespace FAISS cosine similarity index with guarded threshold routing.

    Typical usage:
        lookup = SemanticFaissLookup(SemanticCacheConfig(embedding_dim=384, similarity_threshold=0.90))
        res = lookup.search(query, q_vec, namespace="tenant_a:gpt4o:v1")
        if res.cache_hit:
            payload = store.get(res.external_key)
        else:
            response = call_llm(query)
            external_key = store.set(query, response, ttl_sec=86400)
            evicted = lookup.upsert(external_key, query, q_vec, namespace="tenant_a:gpt4o:v1")
            store.delete_many(evicted)
    """

    def __init__(
        self,
        config: Optional[SemanticCacheConfig] = None,
        *,
        index_factory: Optional[Callable[[int], _FaissIndexLike]] = None,
        custom_guard: Optional[GuardFn] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config or SemanticCacheConfig()
        self._index_factory = index_factory or _default_index_factory
        self._custom_guard = custom_guard
        self._clock = clock
        self._lock = threading.RLock()
        self._next_id = 1
        self._partitions: dict[str, _NamespacePartition] = {}

    def _get_or_create_partition(self, namespace: str) -> _NamespacePartition:
        part = self._partitions.get(namespace)
        if part is None:
            part = _NamespacePartition(self._index_factory(self.config.embedding_dim))
            self._partitions[namespace] = part
        return part

    def _remove_ids(self, part: _NamespacePartition, ids: list[int]) -> list[str]:
        if not ids:
            return []
        removed_keys: list[str] = []
        id_arr = np.asarray(ids, dtype=np.int64)
        part.index.remove_ids(id_arr)
        for vec_id in ids:
            meta = part.entries.pop(vec_id, None)
            if meta is not None:
                norm_q = _normalize_query_key(meta.query)
                if part.query_to_id.get(norm_q) == vec_id:
                    part.query_to_id.pop(norm_q, None)
                removed_keys.append(meta.external_key)
        return removed_keys

    def _purge_expired(self, part: _NamespacePartition, now: float) -> list[str]:
        expired = [vid for vid, m in part.entries.items() if m.is_expired(now)]
        return self._remove_ids(part, expired)

    def search(
        self,
        query: str,
        embedding: np.ndarray | list[float],
        namespace: str = "default",
        *,
        bypass_cache: bool = False,
        temperature: Optional[float] = None,
        threshold_override: Optional[float] = None,
    ) -> LookupResult:
        """Run bypass checks, cosine ANN lookup, TTL filter, and false-hit guards."""
        t0 = time.perf_counter()

        # Gate 1: Explicit bypass, non-deterministic sampling, or volatile wording
        if bypass_cache:
            return LookupResult(
                cache_hit=False,
                namespace=namespace,
                bypassed=True,
                reason="bypass:flag",
                lookup_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if temperature is not None and temperature > self.config.max_cacheable_temperature:
            return LookupResult(
                cache_hit=False,
                namespace=namespace,
                bypassed=True,
                reason="bypass:temperature",
                lookup_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
        if self.config.enable_volatile_bypass and contains_volatile_keywords(query):
            return LookupResult(
                cache_hit=False,
                namespace=namespace,
                bypassed=True,
                reason="bypass:volatile_keyword",
                lookup_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Gate 2: L2-normalize query vector so IP == cosine similarity
        q_vec = normalize_vector(embedding, self.config.embedding_dim)
        threshold = (
            threshold_override
            if threshold_override is not None
            else self.config.threshold_for(namespace)
        )

        with self._lock:
            part = self._partitions.get(namespace)
            if part is None or part.index.ntotal == 0:
                return LookupResult(
                    cache_hit=False,
                    namespace=namespace,
                    reason="empty_namespace",
                    lookup_latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

            now = self._clock()
            k = min(self.config.top_k, part.index.ntotal)
            scores, ids = part.index.search(q_vec, k)

            expired_ids: list[int] = []
            guard_rejected = 0
            last_guard_reason: Optional[str] = None
            top_rejected_sim: Optional[float] = None

            for raw_score, raw_id in zip(scores[0], ids[0]):
                vec_id = int(raw_id)
                if vec_id == -1:
                    continue

                score = float(np.clip(raw_score, -1.0, 1.0))
                # IndexFlatIP returns candidates sorted descending by score.
                if score < threshold:
                    break

                meta = part.entries.get(vec_id)
                if meta is None:
                    continue
                if meta.is_expired(now):
                    expired_ids.append(vec_id)
                    continue

                # Gate 4: Built-in + optional custom false-positive guards
                guard_reason = default_guard(query, meta.query, self.config)
                if guard_reason is None and self._custom_guard is not None:
                    guard_reason = self._custom_guard(query, meta.query)

                if guard_reason is not None:
                    guard_rejected += 1
                    if last_guard_reason is None:
                        last_guard_reason = guard_reason
                        top_rejected_sim = score
                    continue

                # Cache HIT: refresh LRU recency and lazily drop seen expired IDs
                meta.last_accessed_at = now
                part.entries.move_to_end(vec_id)
                evicted_keys = self._remove_ids(part, expired_ids)

                return LookupResult(
                    cache_hit=True,
                    namespace=namespace,
                    similarity=round(score, 6),
                    external_key=meta.external_key,
                    matched_query=meta.query,
                    vector_id=vec_id,
                    lookup_latency_ms=(time.perf_counter() - t0) * 1000.0,
                    reason="hit",
                    guard_rejected_count=guard_rejected,
                    evicted_keys=evicted_keys,
                )

            evicted_keys = self._remove_ids(part, expired_ids)
            if guard_rejected > 0 and last_guard_reason is not None:
                reason = f"guard:{last_guard_reason}"
                sim = round(top_rejected_sim, 6) if top_rejected_sim is not None else None
            else:
                reason = "miss"
                top_score = float(np.clip(scores[0][0], -1.0, 1.0)) if ids[0][0] != -1 else None
                sim = round(top_score, 6) if top_score is not None else None

            return LookupResult(
                cache_hit=False,
                namespace=namespace,
                similarity=sim,
                lookup_latency_ms=(time.perf_counter() - t0) * 1000.0,
                reason=reason,
                guard_rejected_count=guard_rejected,
                evicted_keys=evicted_keys,
            )

    def upsert(
        self,
        external_key: str,
        query: str,
        embedding: np.ndarray | list[float],
        namespace: str = "default",
        *,
        ttl_sec: Optional[int] = None,
    ) -> list[str]:
        """Insert or refresh a vector in the namespace index.

        Returns a list of `external_key`s removed due to expiry, deduplication,
        or LRU eviction so the caller can purge matching payloads from Redis/SQLite.
        """
        vec = normalize_vector(embedding, self.config.embedding_dim)
        ttl = ttl_sec if ttl_sec is not None else self.config.ttl_for(namespace)
        if ttl <= 0:
            raise ValueError("ttl_sec must be positive")

        with self._lock:
            now = self._clock()
            part = self._get_or_create_partition(namespace)
            removed_keys = self._purge_expired(part, now)

            # Deduplicate exact normalized prompt inside the same namespace.
            norm_q = _normalize_query_key(query)
            existing_id = part.query_to_id.get(norm_q)
            if existing_id is not None:
                removed_keys.extend(self._remove_ids(part, [existing_id]))

            # Enforce per-namespace LRU cap before adding the new vector.
            overflow = len(part.entries) - self.config.max_entries_per_namespace + 1
            if overflow > 0:
                lru_ids = list(part.entries.keys())[:overflow]
                removed_keys.extend(self._remove_ids(part, lru_ids))

            vec_id = self._next_id
            self._next_id += 1
            part.index.add_with_ids(vec, np.asarray([vec_id], dtype=np.int64))

            part.entries[vec_id] = VectorMeta(
                vector_id=vec_id,
                external_key=external_key,
                namespace=namespace,
                query=query,
                created_at=now,
                expires_at=now + ttl,
                last_accessed_at=now,
            )
            part.query_to_id[norm_q] = vec_id
            return removed_keys

    def remove_by_external_keys(self, namespace: str, external_keys: set[str]) -> int:
        """Remove specific external keys from a namespace index."""
        if not external_keys:
            return 0
        with self._lock:
            part = self._partitions.get(namespace)
            if part is None:
                return 0
            target_ids = [
                vid for vid, meta in part.entries.items() if meta.external_key in external_keys
            ]
            self._remove_ids(part, target_ids)
            return len(target_ids)

    def invalidate_namespace(self, namespace: str) -> list[str]:
        """Drop an entire namespace instantly (e.g., on model or prompt bump)."""
        with self._lock:
            part = self._partitions.pop(namespace, None)
            if part is None:
                return []
            return [meta.external_key for meta in part.entries.values()]

    def namespace_stats(self) -> dict[str, int]:
        """Return active vector counts per namespace."""
        with self._lock:
            return {ns: part.index.ntotal for ns, part in self._partitions.items()}

    def save_namespace(self, namespace: str, directory: str | Path) -> Path:
        """Persist a namespace's FAISS index and metadata sidecar to disk."""
        import faiss  # type: ignore[import-untyped]

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = _namespace_filename(namespace)
        index_path = out_dir / f"{stem}.faiss"
        meta_path = out_dir / f"{stem}.meta.json"

        with self._lock:
            part = self._partitions.get(namespace)
            if part is None:
                raise KeyError(f"Unknown namespace: {namespace!r}")
            faiss.write_index(part.index, str(index_path))
            payload = {
                "namespace": namespace,
                "embedding_dim": self.config.embedding_dim,
                "next_id": self._next_id,
                "entries": [m.to_dict() for m in part.entries.values()],
            }
            meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return index_path

    def load_namespace(self, namespace: str, directory: str | Path) -> int:
        """Restore a persisted namespace FAISS index and metadata sidecar."""
        import faiss  # type: ignore[import-untyped]

        in_dir = Path(directory)
        stem = _namespace_filename(namespace)
        index_path = in_dir / f"{stem}.faiss"
        meta_path = in_dir / f"{stem}.meta.json"
        if not index_path.exists() or not meta_path.exists():
            return 0

        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(raw["embedding_dim"]) != self.config.embedding_dim:
            raise ValueError(
                f"Persisted dim {raw['embedding_dim']} != config dim {self.config.embedding_dim}"
            )

        index = faiss.read_index(str(index_path))
        part = _NamespacePartition(index)
        max_seen_id = 0
        for item in raw["entries"]:
            meta = VectorMeta.from_dict(item)
            part.entries[meta.vector_id] = meta
            part.query_to_id[_normalize_query_key(meta.query)] = meta.vector_id
            max_seen_id = max(max_seen_id, meta.vector_id)

        with self._lock:
            self._partitions[namespace] = part
            self._next_id = max(self._next_id, int(raw.get("next_id", 0)), max_seen_id + 1)
            # Drop entries that expired while the process was down.
            self._purge_expired(part, self._clock())
            return part.index.ntotal
