"""Full-sequence DTW on 1-D contours (numba), parallel over references."""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True, fastmath=True)
def dtw_cost(a, b):
    """DTW with steps (1,0),(0,1),(1,1) and |a-b| local cost.
    Returns accumulated cost / (len(a)+len(b)) so lengths are comparable."""
    n, m = len(a), len(b)
    prev = np.full(m + 1, np.inf)
    cur = np.full(m + 1, np.inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur[0] = np.inf
        ai = a[i - 1]
        for j in range(1, m + 1):
            best = min(prev[j], prev[j - 1], cur[j - 1])
            cur[j] = abs(ai - b[j - 1]) + best
        prev, cur = cur, prev
    return prev[m] / (n + m)


@njit(parallel=True, cache=True)
def dtw_to_all(q, refs_flat, offsets):
    """Cost of query q against every reference stored in refs_flat[offsets[i]:offsets[i+1]]."""
    k = len(offsets) - 1
    out = np.empty(k)
    for i in prange(k):
        out[i] = dtw_cost(q, refs_flat[offsets[i]:offsets[i + 1]])
    return out


@njit(cache=True, fastmath=True)
def subseq_cost(a, b):
    """Subsequence DTW: all of query a must be matched to ANY contiguous part of
    reference b (open begin and end on b). Same steps and local cost as dtw_cost.
    Cost is divided by len(a), the only length that is fixed across references."""
    n, m = len(a), len(b)
    prev = np.zeros(m + 1)
    cur = np.full(m + 1, np.inf)
    for i in range(1, n + 1):
        cur[0] = np.inf
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur[j] = abs(ai - b[j - 1]) + min(prev[j], prev[j - 1], cur[j - 1])
        prev, cur = cur, prev
    best = np.inf
    for j in range(1, m + 1):
        if prev[j] < best:
            best = prev[j]
    return best / n


@njit(parallel=True, cache=True)
def match_all(q, refs_flat, offsets, shifts, subseq):
    """Per-reference cost = min over key shifts (semitones added to q) of the DTW cost.
    subseq=False: full-sequence DTW; True: subsequence DTW. shifts=[0.] means no search."""
    k = len(offsets) - 1
    out = np.empty(k)
    for i in prange(k):
        ref = refs_flat[offsets[i]:offsets[i + 1]]
        best = np.inf
        for s in shifts:
            c = subseq_cost(q + s, ref) if subseq else dtw_cost(q + s, ref)
            if c < best:
                best = c
        out[i] = best
    return out
