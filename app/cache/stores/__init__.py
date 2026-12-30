"""CacheStore adapters and factory with automatic zero-Docker SQLite fallback."""

from __future__ import annotations

import logging

from app.cache.stores.base import CacheEntry, CacheStore
from app.cache.stores.memory_store import MemoryStore
from app.cache.stores.sqlite_store import SQLiteStore
from app.config import Settings

logger = logging.getLogger(__name__)


def build_store(settings: Settings) -> CacheStore:
    """Instantiate the configured CacheStore, falling back to SQLite if enabled."""
    backend = settings.cache_backend

    if backend == "memory":
        return MemoryStore()

    if backend == "sqlite":
        return SQLiteStore(settings.sqlite_path)

    if backend == "upstash":
        from app.cache.stores.upstash_store import UpstashRestStore

        try:
            store = UpstashRestStore(
                settings.upstash_redis_rest_url,
                settings.upstash_redis_rest_token,
            )
            if store.ping():
                return store
            raise RuntimeError("Upstash PING failed")
        except Exception as exc:
            if not settings.fallback_to_sqlite:
                raise
            logger.warning(
                "Upstash Redis unavailable (%s); falling back to SQLite at %s",
                exc,
                settings.sqlite_path,
            )
            return SQLiteStore(settings.sqlite_path)

    if backend == "redis":
        from app.cache.stores.redis_store import RedisStore

        try:
            store = RedisStore(settings.redis_url)
            if store.ping():
                return store
            raise RuntimeError("Redis PING failed")
        except Exception as exc:
            if not settings.fallback_to_sqlite:
                raise
            logger.warning(
                "Redis unavailable (%s); falling back to SQLite at %s",
                exc,
                settings.sqlite_path,
            )
            return SQLiteStore(settings.sqlite_path)

    raise ValueError(f"Unsupported cache backend: {backend!r}")


__all__ = [
    "CacheEntry",
    "CacheStore",
    "MemoryStore",
    "SQLiteStore",
    "build_store",
]
