"""Serverless Upstash Redis adapter over HTTPS REST (zero local Docker required)."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Optional

import httpx

from app.cache.stores.base import CacheEntry

_KEY_PREFIX = "scl:entry:"
_NS_INDEX_KEY = "scl:namespaces"


def _ns_set_key(namespace: str) -> str:
    return f"scl:ns:{namespace}"


class UpstashRestStore:
    """Calls Upstash Redis via its HTTP REST `/pipeline` endpoint using httpx."""

    backend_name = "upstash"

    def __init__(
        self,
        rest_url: str,
        rest_token: str,
        *,
        timeout_sec: float = 5.0,
    ) -> None:
        if not rest_url or not rest_token:
            raise ValueError(
                "UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN are required"
            )
        self._base_url = rest_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {rest_token}"},
            timeout=timeout_sec,
        )

    def _pipeline(self, commands: list[list[Any]]) -> list[Any]:
        resp = self._client.post("/pipeline", json=commands)
        resp.raise_for_status()
        payload = resp.json()
        results = []
        for item in payload:
            if "error" in item and item["error"]:
                raise RuntimeError(f"Upstash command error: {item['error']}")
            results.append(item.get("result"))
        return results

    def get(self, key: str) -> Optional[CacheEntry]:
        (raw,) = self._pipeline([["GET", f"{_KEY_PREFIX}{key}"]])
        if not raw:
            return None
        entry = CacheEntry.from_json_dict(json.loads(raw))
        if entry.is_expired():
            self.delete_many([key])
            return None
        return entry

    def set(self, entry: CacheEntry) -> None:
        ttl_sec = max(1, int(math.ceil(entry.expires_at - time.time())))
        payload = json.dumps(entry.to_json_dict())
        self._pipeline(
            [
                ["SET", f"{_KEY_PREFIX}{entry.key}", payload, "EX", ttl_sec],
                ["SADD", _ns_set_key(entry.namespace), entry.key],
                ["SADD", _NS_INDEX_KEY, entry.namespace],
            ]
        )

    def touch(self, key: str, last_accessed_at: float) -> None:
        entry = self.get(key)
        if entry is None:
            return
        entry.last_accessed_at = last_accessed_at
        ttl_sec = max(1, int(math.ceil(entry.expires_at - time.time())))
        self._pipeline(
            [["SET", f"{_KEY_PREFIX}{key}", json.dumps(entry.to_json_dict()), "EX", ttl_sec]]
        )

    def delete_many(self, keys: list[str]) -> int:
        if not keys:
            return 0
        # Resolve namespaces so set indices stay clean.
        get_cmds = [["GET", f"{_KEY_PREFIX}{k}"] for k in keys]
        raws = self._pipeline(get_cmds)
        cmds: list[list[Any]] = []
        deleted = 0
        for key, raw in zip(keys, raws):
            cmds.append(["DEL", f"{_KEY_PREFIX}{key}"])
            if raw:
                deleted += 1
                ns = json.loads(raw).get("namespace")
                if ns:
                    cmds.append(["SREM", _ns_set_key(ns), key])
        self._pipeline(cmds)
        return deleted

    def delete_namespace(self, namespace: str) -> int:
        (members,) = self._pipeline([["SMEMBERS", _ns_set_key(namespace)]])
        keys = list(members or [])
        cmds: list[list[Any]] = [["DEL", f"{_KEY_PREFIX}{k}"] for k in keys]
        cmds.append(["DEL", _ns_set_key(namespace)])
        cmds.append(["SREM", _NS_INDEX_KEY, namespace])
        self._pipeline(cmds)
        return len(keys)

    def list_active(self, namespace: Optional[str] = None) -> list[CacheEntry]:
        if namespace is not None:
            namespaces = [namespace]
        else:
            (ns_members,) = self._pipeline([["SMEMBERS", _NS_INDEX_KEY]])
            namespaces = list(ns_members or [])

        entries: list[CacheEntry] = []
        now = time.time()
        for ns in namespaces:
            (keys,) = self._pipeline([["SMEMBERS", _ns_set_key(ns)]])
            if not keys:
                continue
            raws = self._pipeline([["GET", f"{_KEY_PREFIX}{k}"] for k in keys])
            stale: list[list[Any]] = []
            for key, raw in zip(keys, raws):
                if not raw:
                    stale.append(["SREM", _ns_set_key(ns), key])
                    continue
                entry = CacheEntry.from_json_dict(json.loads(raw))
                if entry.is_expired(now):
                    stale.append(["DEL", f"{_KEY_PREFIX}{key}"])
                    stale.append(["SREM", _ns_set_key(ns), key])
                    continue
                entries.append(entry)
            if stale:
                self._pipeline(stale)

        entries.sort(key=lambda e: e.last_accessed_at)
        return entries

    def count(self, namespace: Optional[str] = None) -> int:
        return len(self.list_active(namespace))

    def ping(self) -> bool:
        try:
            (res,) = self._pipeline([["PING"]])
            return str(res).upper() == "PONG"
        except Exception:
            return False

    def close(self) -> None:
        self._client.close()
