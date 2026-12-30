"""Live end-to-end verification & P50/P95 latency benchmark through FastAPI.

Uses the active `.env` configuration (bge-small-en-v1.5 + FAISS + SQLite + Gemini)
with a temporary SQLite database so your production cache stays clean.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.main import build_orchestrator, create_app


def main() -> None:
    settings = get_settings()
    tmp_dir = tempfile.mkdtemp(prefix="scl_bench_")
    bench_settings = settings.model_copy(
        update={
            "cache_backend": "sqlite",
            "sqlite_path": str(Path(tmp_dir) / "bench.db"),
            "rate_limit_per_min": 0,
        }
    )

    orch = build_orchestrator(bench_settings)
    # Warm up the embedding model once before timing steady-state lookups.
    orch.embedder.embed("warmup query")

    app = create_app(bench_settings, orchestrator=orch)
    with TestClient(app) as client:
        print(
            f"Stack: store={orch.store.backend_name} | embedder={orch.embedder.model_name} | "
            f"llm={orch.llm.provider_name} ({orch.llm.model_name}) | "
            f"threshold={orch.config.similarity_threshold}"
        )
        print("-" * 72)

        # 1. Seed cache with initial query (real LLM call -> MISS)
        r_miss = client.post(
            "/v1/query",
            json={
                "query": "Steps to reset a forgotten password?",
                "namespace": "support_v2",
            },
        ).json()
        print(
            f"[1] MISS  | latency={r_miss['latency_ms']:.1f} ms | "
            f"hit={r_miss['cache_hit']} | reason={r_miss['reason']}"
        )

        # 2. Paraphrase query (should HIT via bge-small-en-v1.5 cosine >= threshold)
        r_hit = client.post(
            "/v1/query",
            json={
                "query": "How can I change my account password if I forgot it?",
                "namespace": "support_v2",
            },
        ).json()
        print(
            f"[2] PARA  | latency={r_hit['latency_ms']:.1f} ms | "
            f"hit={r_hit['cache_hit']} | sim={r_hit['similarity']} | "
            f"tokens_saved={r_hit['tokens_saved']}"
        )

        # 3. Seed 2025 billing query, then send 2026 variant (guard must block false HIT!)
        client.post(
            "/v1/query",
            json={
                "query": "What is the refund window for Pro plans in 2025?",
                "namespace": "billing_v1",
            },
        )
        r_guard = client.post(
            "/v1/query",
            json={
                "query": "What is the refund window for Pro plans in 2026?",
                "namespace": "billing_v1",
            },
        ).json()
        print(
            f"[3] GUARD | latency={r_guard['latency_ms']:.1f} ms | "
            f"hit={r_guard['cache_hit']} | sim={r_guard['similarity']} | "
            f"blocked={r_guard['guard_rejected_count']} | reason={r_guard['reason']}"
        )

        # 4. Volatile keyword bypass
        r_vol = client.post(
            "/v1/query",
            json={
                "query": "What is the latest refund window?",
                "namespace": "billing_v1",
            },
        ).json()
        print(
            f"[4] BYPASS| latency={r_vol['latency_ms']:.1f} ms | "
            f"bypassed={r_vol['bypassed']} | reason={r_vol['reason']}"
        )

        # 5. Steady-state hit latency benchmark (30 paraphrase/repeat lookups)
        paraphrases = [
            "How can I change my account password if I forgot it?",
            "How do I reset my password if I forgot it?",
            "Steps to reset a forgotten password?",
        ]
        for i in range(30):
            client.post(
                "/v1/query",
                json={"query": paraphrases[i % len(paraphrases)], "namespace": "support_v2"},
            )

        analytics = client.get("/v1/analytics").json()
        print("-" * 72)
        print("Analytics Summary:")
        summary = {
            k: analytics[k]
            for k in (
                "total_requests",
                "cache_hits",
                "cache_misses",
                "cache_bypasses",
                "guard_rejections",
                "hit_rate_pct",
                "hit_latency_p50_ms",
                "hit_latency_p95_ms",
                "embed_latency_p95_ms",
                "miss_latency_p95_ms",
                "avg_latency_saved_ms",
                "total_tokens_saved",
                "estimated_dollars_saved",
            )
        }
        print(json.dumps(summary, indent=2))
        target_ok = analytics["hit_latency_p95_ms"] <= 40.0
        print(
            f"PRD Target (Hit P95 <= 40 ms): "
            f"{'PASS' if target_ok else 'EXCEEDED'} "
            f"({analytics['hit_latency_p95_ms']:.2f} ms)"
        )

    orch.store.close()


if __name__ == "__main__":
    main()
