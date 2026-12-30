"""Zero-Docker durable CacheStore adapter backed by SQLite in WAL mode."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from app.cache.stores.base import (
    CacheEntry,
    decode_embedding_blob,
    encode_embedding_blob,
)


class SQLiteStore:
    """WAL-mode SQLite persistence storing float32 embeddings as compact BLOBs."""

    backend_name = "sqlite"

    def __init__(
        self,
        db_path: str | Path = "./data/semantic_cache.db",
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._clock = clock
        self._lock = threading.RLock()
        path_str = str(db_path)
        if path_str != ":memory:":
            Path(path_str).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path_str, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    key TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    query TEXT NOT NULL,
                    response TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    llm_latency_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_ns_exp "
                "ON cache_entries (namespace, expires_at)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_cache_ns_lru "
                "ON cache_entries (namespace, last_accessed_at)"
            )
            self._conn.commit()

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> CacheEntry:
        return CacheEntry(
            key=row["key"],
            namespace=row["namespace"],
            query=row["query"],
            response=row["response"],
            embedding=decode_embedding_blob(row["embedding"]),
            model=row["model"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
            llm_latency_ms=row["llm_latency_ms"],
            cost_usd=row["cost_usd"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            last_accessed_at=row["last_accessed_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    def get(self, key: str) -> Optional[CacheEntry]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cache_entries WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            entry = self._row_to_entry(row)
            if entry.is_expired(self._clock()):
                self._conn.execute("DELETE FROM cache_entries WHERE key = ?", (key,))
                self._conn.commit()
                return None
            return entry

    def set(self, entry: CacheEntry) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO cache_entries (
                    key, namespace, query, response, embedding, model,
                    prompt_tokens, completion_tokens, total_tokens,
                    llm_latency_ms, cost_usd, created_at, expires_at,
                    last_accessed_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    namespace=excluded.namespace,
                    query=excluded.query,
                    response=excluded.response,
                    embedding=excluded.embedding,
                    model=excluded.model,
                    prompt_tokens=excluded.prompt_tokens,
                    completion_tokens=excluded.completion_tokens,
                    total_tokens=excluded.total_tokens,
                    llm_latency_ms=excluded.llm_latency_ms,
                    cost_usd=excluded.cost_usd,
                    created_at=excluded.created_at,
                    expires_at=excluded.expires_at,
                    last_accessed_at=excluded.last_accessed_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    entry.key,
                    entry.namespace,
                    entry.query,
                    entry.response,
                    encode_embedding_blob(entry.embedding),
                    entry.model,
                    entry.prompt_tokens,
                    entry.completion_tokens,
                    entry.total_tokens,
                    entry.llm_latency_ms,
                    entry.cost_usd,
                    entry.created_at,
                    entry.expires_at,
                    entry.last_accessed_at,
                    json.dumps(entry.metadata),
                ),
            )
            self._conn.commit()

    def touch(self, key: str, last_accessed_at: float) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE cache_entries SET last_accessed_at = ? WHERE key = ?",
                (last_accessed_at, key),
            )
            self._conn.commit()

    def delete_many(self, keys: list[str]) -> int:
        if not keys:
            return 0
        with self._lock:
            placeholders = ",".join("?" for _ in keys)
            cur = self._conn.execute(
                f"DELETE FROM cache_entries WHERE key IN ({placeholders})", keys
            )
            self._conn.commit()
            return cur.rowcount

    def delete_namespace(self, namespace: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM cache_entries WHERE namespace = ?", (namespace,)
            )
            self._conn.commit()
            return cur.rowcount

    def list_active(self, namespace: Optional[str] = None) -> list[CacheEntry]:
        now = self._clock()
        with self._lock:
            self._conn.execute("DELETE FROM cache_entries WHERE expires_at <= ?", (now,))
            if namespace is None:
                rows = self._conn.execute(
                    "SELECT * FROM cache_entries ORDER BY last_accessed_at ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM cache_entries WHERE namespace = ? "
                    "ORDER BY last_accessed_at ASC",
                    (namespace,),
                ).fetchall()
            self._conn.commit()
            return [self._row_to_entry(r) for r in rows]

    def count(self, namespace: Optional[str] = None) -> int:
        now = self._clock()
        with self._lock:
            if namespace is None:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM cache_entries WHERE expires_at > ?", (now,)
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM cache_entries "
                    "WHERE namespace = ? AND expires_at > ?",
                    (namespace, now),
                ).fetchone()
            return int(row[0]) if row else 0

    def ping(self) -> bool:
        try:
            with self._lock:
                self._conn.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    def close(self) -> None:
        with self._lock:
            self._conn.close()
