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


def metrics_from_ranks(ranks: Sequence[int | None], ks: Sequence[int] = KS) -> dict[str, float]:
    """Same output as evaluate(), from precomputed 1-based ranks (None = absent)."""
    n = len(ranks)
    out: dict[str, float] = {f"top{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks}
    out["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    out["n"] = n
    return out


def _group_stats(ranks, groups):
    """Per-group sufficient statistics [n, hits@k..., sum 1/rank], groups in sorted order."""
    import numpy as np

    by: dict = {}
    for g, r in zip(groups, ranks):
        by.setdefault(g, []).append(r)
    keys = sorted(by, key=str)
    stats = np.array([
        [len(by[k])] + [sum(r is not None and r <= kk for r in by[k]) for kk in KS]
        + [sum(1 / r for r in by[k] if r is not None)]
        for k in keys
    ], dtype=float)
    return keys, stats


METRIC_NAMES = [f"top{k}" for k in KS] + ["mrr"]


def bootstrap_ranks(ranks, groups, n_boot=2000, seed=0, alpha=0.05) -> dict[str, tuple[float, float]]:
    """Percentile CI for each metric, resampling *groups* (songs) with replacement,
    keeping all of a group's queries together (queries of one song are not independent)."""
    import numpy as np

    _, stats = _group_stats(ranks, groups)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(stats), size=(n_boot, len(stats)))
    tot = stats[idx].sum(axis=1)
    vals = tot[:, 1:] / tot[:, :1]
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2], axis=0)
    return {n: (float(a), float(b)) for n, a, b in zip(METRIC_NAMES, lo, hi)}


def bootstrap_paired(ranks_a, ranks_b, groups, n_boot=2000, seed=0, alpha=0.05):
    """(point, lo, hi) of metric(A) - metric(B) on the SAME queries, resampling groups jointly."""
    import numpy as np

    _, sa = _group_stats(ranks_a, groups)
    _, sb = _group_stats(ranks_b, groups)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sa), size=(n_boot, len(sa)))
    ta, tb = sa[idx].sum(axis=1), sb[idx].sum(axis=1)
    d = ta[:, 1:] / ta[:, :1] - tb[:, 1:] / tb[:, :1]
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2], axis=0)
    point = sa[:, 1:].sum(0) / sa[:, 0].sum() - sb[:, 1:].sum(0) / sb[:, 0].sum()
    return {n: (float(p), float(a), float(b)) for n, p, a, b in zip(METRIC_NAMES, point, lo, hi)}


def bootstrap_by_group(rankings, truths, groups=None, n_boot=2000, seed=0, alpha=0.05):
    """Like bootstrap_ranks but from ranked lists (default group: the truth song)."""
    groups = list(truths) if groups is None else list(groups)
    ranks = [rank_of(r, t) for r, t in zip(rankings, truths)]
    return bootstrap_ranks(ranks, groups, n_boot, seed, alpha)
