"""Sweep cosine threshold τ (0.78–0.95) on labeled paraphrase & hard-negative pairs.

Usage:
    python scripts/calibrate_threshold.py --provider sentence_transformers
    python scripts/calibrate_threshold.py --provider hash   # fast offline dry run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure project root is importable when invoked directly.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cache.embeddings import HashEmbedder, SentenceTransformerEmbedder
from app.cache.faiss_lookup import SemanticCacheConfig, default_guard


def load_pairs(path: Path) -> list[dict]:
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            pairs.append(json.loads(line))
    return pairs


def sweep(
    pairs: list[dict],
    embedder,
    *,
    t_start: float = 0.78,
    t_end: float = 0.95,
    t_step: float = 0.01,
    target_fpr: float = 0.02,
) -> None:
    q1_texts = [p["q1"] for p in pairs]
    q2_texts = [p["q2"] for p in pairs]
    labels = np.array([int(p["label"]) for p in pairs], dtype=np.int32)

    v1 = embedder.embed_batch(q1_texts)
    v2 = embedder.embed_batch(q2_texts)
    # Vectors from both embedders are L2-normalized, so row-wise dot product == cosine.
    sims = np.sum(v1 * v2, axis=1)

    cfg = SemanticCacheConfig(embedding_dim=embedder.dim)
    guard_blocked = np.array(
        [default_guard(q1, q2, cfg) is not None for q1, q2 in zip(q1_texts, q2_texts)],
        dtype=bool,
    )

    pos_mask = labels == 1
    neg_mask = labels == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())

    print(f"Loaded {len(pairs)} pairs ({n_pos} positive paraphrases, {n_neg} hard negatives)")
    print(f"Embedder: {embedder.model_name}")
    print("-" * 78)
    print(
        f"{'τ':>6} | {'Hit Rate (Raw)':>14} {'FPR (Raw)':>10} | "
        f"{'Hit Rate (Guard)':>16} {'FPR (Guard)':>11}"
    )
    print("-" * 78)

    best_tau = None
    best_hit = -1.0
    best_fpr = 1.0

    tau = t_start
    while tau <= t_end + 1e-9:
        raw_pred = sims >= tau
        guarded_pred = raw_pred & (~guard_blocked)

        raw_hit = float(raw_pred[pos_mask].sum() / n_pos) if n_pos else 0.0
        raw_fpr = float(raw_pred[neg_mask].sum() / n_neg) if n_neg else 0.0
        g_hit = float(guarded_pred[pos_mask].sum() / n_pos) if n_pos else 0.0
        g_fpr = float(guarded_pred[neg_mask].sum() / n_neg) if n_neg else 0.0

        print(
            f"{tau:>6.2f} | {raw_hit * 100:>13.1f}% {raw_fpr * 100:>9.1f}% | "
            f"{g_hit * 100:>15.1f}% {g_fpr * 100:>10.1f}%"
        )

        if g_fpr <= target_fpr and g_hit > best_hit:
            best_tau = tau
            best_hit = g_hit
            best_fpr = g_fpr

        tau = round(tau + t_step, 4)

    print("-" * 78)
    if best_tau is not None:
        print(
            f"Recommended τ = {best_tau:.2f} "
            f"(guarded hit rate={best_hit * 100:.1f}%, FPR={best_fpr * 100:.1f}% <= {target_fpr * 100:.1f}%)"
        )
    else:
        print(
            f"No τ in [{t_start:.2f}, {t_end:.2f}] achieved guarded FPR <= {target_fpr * 100:.1f}%. "
            "Consider raising τ above 0.95 or adding domain-specific custom_guard rules."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate semantic cache cosine threshold τ.")
    parser.add_argument(
        "--pairs",
        type=Path,
        default=ROOT / "tests" / "data" / "calibration_pairs.jsonl",
    )
    parser.add_argument(
        "--provider",
        choices=("sentence_transformers", "hash"),
        default="sentence_transformers",
    )
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--dim", type=int, default=384)
    parser.add_argument("--target-fpr", type=float, default=0.02)
    args = parser.parse_args()

    pairs = load_pairs(args.pairs)
    embedder = (
        HashEmbedder(dim=args.dim)
        if args.provider == "hash"
        else SentenceTransformerEmbedder(model_name=args.model, dim=args.dim, lazy_load=False)
    )
    sweep(pairs, embedder, target_fpr=args.target_fpr)


if __name__ == "__main__":
    main()
