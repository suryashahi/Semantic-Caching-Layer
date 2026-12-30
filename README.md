# Semantic Caching Layer for LLMs

[![Live Demo](https://img.shields.io/badge/Live_Demo-Render-22c55e?style=for-the-badge)](https://semantic-caching-layer.onrender.com/dashboard)
[![API Docs](https://img.shields.io/badge/API_Docs-Swagger-0ea5e9?style=for-the-badge)](https://semantic-caching-layer.onrender.com/docs)

**Live Demo:** [https://semantic-caching-layer.onrender.com/dashboard](https://semantic-caching-layer.onrender.com/dashboard) · **Swagger UI:** [https://semantic-caching-layer.onrender.com/docs](https://semantic-caching-layer.onrender.com/docs) · **Health Check:** [https://semantic-caching-layer.onrender.com/health](https://semantic-caching-layer.onrender.com/health)

**Make AI chatbots respond hundreds of times faster and cut LLM API costs by remembering previous answers—even when users reword their questions.**

Built with **FastAPI**, **FAISS**, **SQLite (WAL) / Upstash fallback**, **Sentence Transformers (`BAAI/bge-small-en-v1.5`)**, and **Gemini 2.5 Flash**, with built-in guardrails that block stale answers when years or live facts change.

![Semantic Caching Layer Live Analytics Dashboard](docs/dashboard.png)

---

## Why This Project Exists

* **Exact-match caches fail on humans:** `"Who won the 2025 IPL?"` and `"Which team won the IPL trophy in 2025?"` mean the exact same thing, but traditional key-value caches treat them as completely different queries and pay for the LLM twice.
* **Naive semantic caches return wrong answers:** `"Who won the 2025 IPL?"` and `"Who won the 2026 IPL?"` have a **0.9431** vector similarity—a naive cache would serve the 2025 answer for 2026.
* **Live queries should never be cached:** Questions asking for `"current"` or `"right now"` facts must bypass the cache completely.

This proxy sits cleanly in front of your LLM with an OpenAI-compatible API, solving all three problems out of the box.

---

## Live Demo Results (Plain-English Summary)

| User Query | What Happened | Similarity | Latency | Result |
| :--- | :--- | :---: | :---: | :--- |
| `"Who won the 2025 IPL?"` | First time asked → calls Gemini & caches answer | — | `15,357.61 ms` | `MISS` (`empty_namespace`) |
| `"Which team won the IPL trophy in 2025?"` | Paraphrase matched → served instantly from memory | `0.9414` | **`36.41 ms`** | `HIT` (**~420× faster**, 53 tokens saved) |
| `"Who won the 2026 IPL?"` | Year mismatch detected (`2026 != 2025`) → blocked stale hit | `0.9431` | `8,606.60 ms` | `MISS` (`guard:entity_mismatch`) |
| `"What is the current stock price of Apple right now?"` | Time-sensitive keyword detected → skipped cache lookup | — | `8,600.60 ms` | `BYPASS` (`bypass:volatile_keyword`) |

---

## Architecture & Request Flowchart

GitHub renders the Mermaid diagram below automatically:

```mermaid
flowchart TD
    Client["Client App / Swagger UI (/docs)"] --> API["FastAPI Proxy\nPOST /v1/query\nPOST /v1/chat/completions"]
    API --> RateLimit["Rate Limiter & Namespace Check"]
    RateLimit --> Volatile{"Volatile Keyword\nCheck? (e.g. current, now)"}

    Volatile -- "Yes (BYPASS)" --> LLM["Upstream LLM\n(Gemini 2.5 Flash)"]
    LLM --> LogOnly["Log Bypass Metrics\n(Do Not Cache)"]
    LogOnly --> Response["JSON Response + x-cache Headers"]

    Volatile -- "No" --> Embed["Embed Query\nBAAI/bge-small-en-v1.5"]
    Embed --> FAISS["FAISS Vector Search\n(Threshold τ = 0.82)"]
    FAISS --> SimCheck{"Similarity ≥ τ?"}

    SimCheck -- "No (MISS)" --> LLM2["Upstream LLM\n(Gemini 2.5 Flash)"]
    SimCheck -- "Yes" --> Guard{"Entity / Year Guard\n(e.g. 2025 vs 2026)"}

    Guard -- "Mismatch (GUARD BLOCK)" --> LLM2
    Guard -- "Match (HIT)" --> StoreRead["Return Cached Answer\n(WAL SQLite / Upstash)"]

    LLM2 --> StoreWrite["Persist Q&A + Vector\n(SQLite / Upstash + FAISS)"]
    StoreWrite --> LogMetrics["Update Live Analytics"]
    StoreRead --> LogMetrics
    LogMetrics --> Response
