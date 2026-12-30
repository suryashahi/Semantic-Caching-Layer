"""Thread-safe in-memory CacheStore adapter for tests and ephemeral runs."""

from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from app.cache.stores.base import CacheEntry


class MemoryStore:
    """In-process dict store implementing the CacheStore protocol."""

    backend_name = "memory"

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.RLock()
        self._data: dict[str, CacheEntry] = {}

    def get(self, key: str) -> Optional[CacheEntry]:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            if entry.is_expired(self._clock()):
                self._data.pop(key, None)
                return None
            return entry

    def set(self, entry: CacheEntry) -> None:
        with self._lock:
            self._data[entry.key] = entry

    def touch(self, key: str, last_accessed_at: float) -> None:
        with self._lock:
            entry = self._data.get(key)
            if entry is not None:
                entry.last_accessed_at = last_accessed_at

    def delete_many(self, keys: list[str]) -> int:
        if not keys:
            return 0
        removed = 0
        with self._lock:
            for key in keys:
                if self._data.pop(key, None) is not None:
                    removed += 1
        return removed

    def delete_namespace(self, namespace: str) -> int:
        with self._lock:
            targets = [k for k, v in self._data.items() if v.namespace == namespace]
            for key in targets:
                self._data.pop(key, None)
            return len(targets)

    def list_active(self, namespace: Optional[str] = None) -> list[CacheEntry]:
        now = self._clock()
        with self._lock:
            expired = [k for k, v in self._data.items() if v.is_expired(now)]
            for key in expired:
                self._data.pop(key, None)
            items = [
                v for v in self._data.values()
                if namespace is None or v.namespace == namespace
            ]
            items.sort(key=lambda e: e.last_accessed_at)
            return items

    def count(self, namespace: Optional[str] = None) -> int:
        return len(self.list_active(namespace))

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return None
