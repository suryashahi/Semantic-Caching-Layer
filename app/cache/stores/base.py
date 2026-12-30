"""Base schema and protocol for pluggable semantic cache stores."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np


def encode_embedding_blob(embedding: np.ndarray | list[float]) -> bytes:
    """Serialize a float32 vector to compact raw bytes (for SQLite BLOB)."""
    return np.asarray(embedding, dtype=np.float32).reshape(-1).tobytes()


def decode_embedding_blob(blob: bytes) -> list[float]:
    """Deserialize compact float32 bytes back to a Python float list."""
    return np.frombuffer(blob, dtype=np.float32).tolist()


def encode_embedding_b64(embedding: np.ndarray | list[float]) -> str:
    """Serialize a float32 vector to base64 string (for JSON/Redis/Upstash)."""
    return base64.b64encode(encode_embedding_blob(embedding)).decode("ascii")


def decode_embedding_b64(encoded: str) -> list[float]:
    """Deserialize a base64 float32 vector back to a Python float list."""
    return decode_embedding_blob(base64.b64decode(encoded.encode("ascii")))


@dataclass(slots=True)
class CacheEntry:
    """Persisted LLM prompt/response record linked to a FAISS vector."""

    key: str
    namespace: str
    query: str
    response: str
    embedding: list[float]
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    llm_latency_ms: float
    cost_usd: float
    created_at: float
    expires_at: float
    last_accessed_at: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_expired(self, now: Optional[float] = None) -> bool:
        ts = time.time() if now is None else now
        return ts >= self.expires_at

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "namespace": self.namespace,
            "query": self.query,
            "response": self.response,
            "embedding_b64": encode_embedding_b64(self.embedding),
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_latency_ms": self.llm_latency_ms,
            "cost_usd": self.cost_usd,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "last_accessed_at": self.last_accessed_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> CacheEntry:
        return cls(
            key=str(data["key"]),
            namespace=str(data["namespace"]),
            query=str(data["query"]),
            response=str(data["response"]),
            embedding=decode_embedding_b64(data["embedding_b64"]),
            model=str(data["model"]),
            prompt_tokens=int(data["prompt_tokens"]),
            completion_tokens=int(data["completion_tokens"]),
            total_tokens=int(data["total_tokens"]),
            llm_latency_ms=float(data["llm_latency_ms"]),
            cost_usd=float(data["cost_usd"]),
            created_at=float(data["created_at"]),
            expires_at=float(data["expires_at"]),
            last_accessed_at=float(data["last_accessed_at"]),
            metadata=dict(data.get("metadata") or {}),
        )


class CacheStore(Protocol):
    """Unified interface across Memory, SQLite, Upstash REST, and Redis."""

    backend_name: str

    def get(self, key: str) -> Optional[CacheEntry]: ...
    def set(self, entry: CacheEntry) -> None: ...
    def touch(self, key: str, last_accessed_at: float) -> None: ...
    def delete_many(self, keys: list[str]) -> int: ...
    def delete_namespace(self, namespace: str) -> int: ...
    def list_active(self, namespace: Optional[str] = None) -> list[CacheEntry]: ...
    def count(self, namespace: Optional[str] = None) -> int: ...
    def ping(self) -> bool: ...
    def close(self) -> None: ...
