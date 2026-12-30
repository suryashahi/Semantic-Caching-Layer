"""Core semantic caching modules."""

from app.cache.faiss_lookup import (
    DEFAULT_VOLATILE_PATTERNS,
    LookupResult,
    SemanticCacheConfig,
    SemanticFaissLookup,
    VectorMeta,
    check_antonym_mismatch,
    check_entity_mismatch,
    check_negation_mismatch,
    contains_volatile_keywords,
    default_guard,
    normalize_vector,
)

__all__ = [
    "DEFAULT_VOLATILE_PATTERNS",
    "LookupResult",
    "SemanticCacheConfig",
    "SemanticFaissLookup",
    "VectorMeta",
    "check_antonym_mismatch",
    "check_entity_mismatch",
    "check_negation_mismatch",
    "contains_volatile_keywords",
    "default_guard",
    "normalize_vector",
]
