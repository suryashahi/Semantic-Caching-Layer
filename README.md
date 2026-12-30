---
title: Semantic Caching Layer
emoji: ⚡
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Semantic Caching Layer

Low-latency FastAPI middleware that intercepts incoming LLM prompts, checks a per-namespace FAISS cosine similarity index with false-hit guards, and returns cached responses from a zero-Docker storage adapter (`sqlite`, `upstash`, `memory`, or optional `redis`).

## Quick Start (Zero Docker / Zero API Keys)

```powershell
# 1. Install dependencies (if not already installed)
pip install -r requirements.txt

# 2. Optional: copy and customize environment settings
Copy-Item .env.example .env

# 3. Start the server (defaults to SQLite WAL + bge-small-en-v1.5 + Mock LLM)
uvicorn app.main:app --reload
```

Open:
- **Live Analytics Dashboard:** `http://127.0.0.1:8000/dashboard`
- **Interactive API Docs:** `http://127.0.0.1:8000/docs`
- **Analytics JSON:** `http://127.0.0.1:8000/v1/analytics`
- **Health Check:** `http://127.0.0.1:8000/health`

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/v1/query` | Native semantic cache proxy (`query`, `namespace`, `bypass_cache`, `temperature`, `ttl_sec`) |
| `POST` | `/v1/chat/completions` | OpenAI-compatible drop-in proxy with cache headers (`X-Cache: HIT \| MISS \| BYPASS`) |
| `DELETE` | `/v1/cache/{namespace}` | Instant invalidation of all vectors & entries for a namespace |
| `GET` | `/v1/analytics` | Total requests, hit rate, P50/P95 latency, avg latency saved, tokens & `$` saved |
| `POST` | `/v1/analytics/reset` | Reset rolling analytics counters |
| `GET` | `/dashboard` | Auto-refreshing HTML analytics dashboard |
| `GET` | `/health` | Backend, embedder, LLM provider, and active vector counts |

## Storage Backends (Zero-Docker Friendly)

Set `CACHE_BACKEND` in `.env`:
- `sqlite` *(default)* — Durable WAL-mode local SQLite file with compact `float32` BLOB embeddings. Rebuilds FAISS on startup with zero re-embedding.
- `upstash` — Serverless Redis over HTTPS REST (`UPSTASH_REDIS_REST_URL` + `UPSTASH_REDIS_REST_TOKEN`). Falls back to SQLite automatically if unreachable when `FALLBACK_TO_SQLITE=true`.
- `memory` — Ephemeral in-process dict adapter (great for tests).
- `redis` — Optional standard `redis-py` adapter (`REDIS_URL`).

## LLM Providers

Set `LLM_PROVIDER` in `.env`:
- `mock` *(default)* — Deterministic replies with simulated latency (`MOCK_LLM_LATENCY_MS`) so you can benchmark cache hits with zero API spend.
- `openai` — Set `OPENAI_API_KEY` (default `gpt-4o-mini`).
- `gemini` — Set `GEMINI_API_KEY` (default `gemini-2.5-flash`).

## Calibrate Similarity Threshold (τ)

Sweep `τ` across `0.78–0.95` on the 100-pair labeled dataset (50 true paraphrases + 50 hard negatives covering years, numbers, versions, antonyms, negations, and unrelated prompts):

```powershell
python scripts/calibrate_threshold.py --provider sentence_transformers
# Fast offline dry run without downloading model weights:
python scripts/calibrate_threshold.py --provider hash
```

## Run Tests

```powershell
python -m pytest -v
```
