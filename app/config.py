"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Semantic Caching Layer service."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Semantic Caching Layer"
    app_version: str = "0.1.0"
    host: str = "127.0.0.1"
    port: int = 8000

    # Storage backend: sqlite (zero-Docker default) | memory | upstash | redis
    cache_backend: Literal["sqlite", "memory", "upstash", "redis"] = "sqlite"
    sqlite_path: str = "./data/semantic_cache.db"
    faiss_index_dir: str = "./data/faiss_indexes"
    fallback_to_sqlite: bool = True

    # Upstash Serverless Redis (HTTPS REST)
    upstash_redis_rest_url: str = ""
    upstash_redis_rest_token: str = ""

    # Standard Redis (optional production drop-in)
    redis_url: str = "redis://localhost:6379/0"

    # Embeddings: sentence_transformers | hash (deterministic offline fallback)
    embedding_provider: Literal["sentence_transformers", "hash"] = "sentence_transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Semantic cache routing & eviction
    similarity_threshold: float = Field(default=0.90, ge=-1.0, le=1.0)
    default_ttl_sec: int = Field(default=86_400, gt=0)
    max_entries_per_namespace: int = Field(default=5_000, gt=0)
    top_k: int = Field(default=5, gt=0)
    max_cacheable_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    enable_volatile_bypass: bool = True
    enable_entity_guard: bool = True
    enable_negation_guard: bool = True
    enable_antonym_guard: bool = True

    # Optional JSON map of per-namespace thresholds & TTLs, e.g. {"billing:v1": 0.94}
    namespace_thresholds: dict[str, float] = Field(default_factory=dict)
    namespace_ttls: dict[str, int] = Field(default_factory=dict)

    # LLM provider: mock | openai | gemini
    llm_provider: Literal["mock", "openai", "gemini"] = "mock"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    mock_llm_latency_ms: float = 350.0  # Simulated baseline latency for cost/speed demos

    # Default token pricing (USD per 1,000 tokens) for savings estimation
    price_per_1k_input_usd: float = 0.00015   # e.g. gpt-4o-mini input
    price_per_1k_output_usd: float = 0.00060  # e.g. gpt-4o-mini output

    # Public demo safety: per-IP rate limit (0 = disabled) and optional admin token
    rate_limit_per_min: int = Field(default=10, ge=0)
    admin_token: str = ""


def get_settings() -> Settings:
    return Settings()
