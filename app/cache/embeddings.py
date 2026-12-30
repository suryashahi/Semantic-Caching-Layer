"""Pluggable embedding providers producing L2-normalized float32 vectors."""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from typing import Protocol

import numpy as np

from app.config import Settings

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Protocol implemented by all prompt embedding backends."""

    dim: int
    model_name: str

    def embed(self, text: str) -> np.ndarray: ...
    def embed_batch(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Deterministic zero-dependency feature-hashing embedder for offline tests/CI.

    Projects lowercased word unigrams + bigrams into an L2-normalized float32
    vector. Useful for fast automated tests and verifying routing/guards without
    downloading neural weights. NOT a replacement for bge-small-en-v1.5 on real
    paraphrase traffic.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.model_name = f"hash-bow-{dim}"

    def _vectorize(self, text: str) -> np.ndarray:
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            tokens = ["__empty__"]
        features = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % self.dim
            sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec

    def embed(self, text: str) -> np.ndarray:
        return self._vectorize(text)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vectorize(t) for t in texts])


class SentenceTransformerEmbedder:
    """Local CPU embedder powered by Sentence-Transformers (default bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dim: int = 384,
        *,
        lazy_load: bool = True,
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model = None
        self._lock = threading.Lock()
        if not lazy_load:
            self._ensure_loaded()

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading SentenceTransformer model: %s", self.model_name)
                model = SentenceTransformer(self.model_name, device="cpu")
                get_dim = getattr(
                    model,
                    "get_embedding_dimension",
                    model.get_sentence_embedding_dimension,
                )
                actual_dim = get_dim()
                if actual_dim is not None and actual_dim != self.dim:
                    raise ValueError(
                        f"Model {self.model_name} dim {actual_dim} != configured {self.dim}"
                    )
                self._model = model
        return self._model

    def embed(self, text: str) -> np.ndarray:
        model = self._ensure_loaded()
        vec = model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vec, dtype=np.float32)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        model = self._ensure_loaded()
        mat = model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(mat, dtype=np.float32)


def build_embedder(settings: Settings) -> Embedder:
    """Create the configured embedding provider."""
    if settings.embedding_provider == "hash":
        return HashEmbedder(dim=settings.embedding_dim)
    if settings.embedding_provider == "sentence_transformers":
        return SentenceTransformerEmbedder(
            model_name=settings.embedding_model,
            dim=settings.embedding_dim,
            lazy_load=True,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider!r}")
