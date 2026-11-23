"""Retrieval metrics: Top-K accuracy and mean reciprocal rank (MRR).

A query's input is a ranked list of candidate song IDs (best first) and the
ground-truth song ID. Rank is 1-based; a query whose truth is not in its list
has no rank, counts as a miss at every K, and contributes 0 to MRR.
"""
from __future__ import annotations

from collections.abc import Hashable, Sequence

KS = (1, 5, 10)


def rank_of(ranked: Sequence[Hashable], truth: Hashable) -> int | None:
    """1-based rank of the first occurrence of truth, or None if absent."""
    for i, cand in enumerate(ranked, start=1):
        if cand == truth:
            return i
    return None


def evaluate(
    rankings: Sequence[Sequence[Hashable]],
    truths: Sequence[Hashable],
    ks: Sequence[int] = KS,
) -> dict[str, float]:
    """Return {"top1": .., "top5": .., "top10": .., "mrr": .., "n": ..}."""
    if len(rankings) != len(truths):
        raise ValueError(f"{len(rankings)} rankings but {len(truths)} truths")
    if not truths:
        raise ValueError("no queries to evaluate")
    ranks = [rank_of(r, t) for r, t in zip(rankings, truths)]
    n = len(ranks)
    out: dict[str, float] = {
        f"top{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks
    }
    out["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    out["n"] = n
    return out


def format_results(m: dict[str, float]) -> str:
    """One-line summary suitable for pasting into RESULTS.md."""
    tops = ", ".join(f"{k}={v:.3f}" for k, v in m.items() if k.startswith("top"))
    return f"n={int(m['n'])}: {tops}, mrr={m['mrr']:.3f}"
