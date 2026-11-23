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


def bootstrap_by_group(
    rankings: Sequence[Sequence[Hashable]],
    truths: Sequence[Hashable],
    groups: Sequence[Hashable] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float]]:
    """Percentile CI for each metric, resampling *groups* (default: the truth song)
    with replacement and keeping all of a group's queries together.

    Queries of one song are not independent (same melody, same 10 people), so the
    unit of resampling is the song, not the query.
    """
    import numpy as np

    groups = list(truths) if groups is None else list(groups)
    ranks = [rank_of(r, t) for r, t in zip(rankings, truths)]
    by_group: dict = {}
    for g, r in zip(groups, ranks):
        by_group.setdefault(g, []).append(r)
    keys = list(by_group)
    # per-group sufficient statistics: n, hits@k, sum of reciprocal ranks
    stats = np.array([
        [len(v)] + [sum(r is not None and r <= k for r in v) for k in KS]
        + [sum(1 / r for r in v if r is not None)]
        for v in by_group.values()
    ], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    tot = stats[idx].sum(axis=1)  # (n_boot, 5)
    vals = tot[:, 1:] / tot[:, :1]
    names = [f"top{k}" for k in KS] + ["mrr"]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2], axis=0)
    return {n: (float(a), float(b)) for n, a, b in zip(names, lo, hi)}
