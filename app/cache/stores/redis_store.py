"""Standard Redis adapter using redis-py (optional drop-in for production)."""

from __future__ import annotations

import json
import math
import time
from typing import Optional

from app.cache.stores.base import CacheEntry

_KEY_PREFIX = "scl:entry:"
_NS_INDEX_KEY = "scl:namespaces"


def _ns_set_key(namespace: str) -> str:
    return f"scl:ns:{namespace}"


class RedisStore:
    """redis-py CacheStore implementation with TTL and namespace set indexing."""

    backend_name = "redis"

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        import redis

        self._client = redis.Redis.from_url(redis_url, decode_responses=True)

    def get(self, key: str) -> Optional[CacheEntry]:
        raw = self._client.get(f"{_KEY_PREFIX}{key}")
        if not raw:
            return None
        entry = CacheEntry.from_json_dict(json.loads(raw))
        if entry.is_expired():
            self.delete_many([key])
            return None
        return entry

    def set(self, entry: CacheEntry) -> None:
        ttl_sec = max(1, int(math.ceil(entry.expires_at - time.time())))
        pipe = self._client.pipeline()
        pipe.set(f"{_KEY_PREFIX}{entry.key}", json.dumps(entry.to_json_dict()), ex=ttl_sec)
        pipe.sadd(_ns_set_key(entry.namespace), entry.key)
        pipe.sadd(_NS_INDEX_KEY, entry.namespace)
        pipe.execute()

    def touch(self, key: str, last_accessed_at: float) -> None:
        entry = self.get(key)
        if entry is None:
            return
        entry.last_accessed_at = last_accessed_at
        ttl_sec = max(1, int(math.ceil(entry.expires_at - time.time())))
        self._client.set(
            f"{_KEY_PREFIX}{key}", json.dumps(entry.to_json_dict()), ex=ttl_sec
        )

    def delete_many(self, keys: list[str]) -> int:
        if not keys:
            return 0
        raws = self._client.mget([f"{_KEY_PREFIX}{k}" for k in keys])
        pipe = self._client.pipeline()
        deleted = 0
        for key, raw in zip(keys, raws):
            pipe.delete(f"{_KEY_PREFIX}{key}")
            if raw:
                deleted += 1
                ns = json.loads(raw).get("namespace")
                if ns:
                    pipe.srem(_ns_set_key(ns), key)
        pipe.execute()
        return deleted

    def delete_namespace(self, namespace: str) -> int:
        keys = list(self._client.smembers(_ns_set_key(namespace)))
        pipe = self._client.pipeline()
        for key in keys:
            pipe.delete(f"{_KEY_PREFIX}{key}")
        pipe.delete(_ns_set_key(namespace))
        pipe.srem(_NS_INDEX_KEY, namespace)
        pipe.execute()
        return len(keys)

    def list_active(self, namespace: Optional[str] = None) -> list[CacheEntry]:
        namespaces = (
            [namespace]
            if namespace is not None
            else list(self._client.smembers(_NS_INDEX_KEY))
        )
        entries: list[CacheEntry] = []
        now = time.time()
        for ns in namespaces:
            keys = list(self._client.smembers(_ns_set_key(ns)))
            if not keys:
                continue
            raws = self._client.mget([f"{_KEY_PREFIX}{k}" for k in keys])
            pipe = self._client.pipeline()
            has_stale = False
            for key, raw in zip(keys, raws):
                if not raw:
                    pipe.srem(_ns_set_key(ns), key)
                    has_stale = True
                    continue
                entry = CacheEntry.from_json_dict(json.loads(raw))
                if entry.is_expired(now):
                    pipe.delete(f"{_KEY_PREFIX}{key}")
                    pipe.srem(_ns_set_key(ns), key)
                    has_stale = True
                    continue
                entries.append(entry)
            if has_stale:
                pipe.execute()
        entries.sort(key=lambda e: e.last_accessed_at)
        return entries

    def count(self, namespace: Optional[str] = None) -> int:
        return len(self.list_active(namespace))

    def ping(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()
