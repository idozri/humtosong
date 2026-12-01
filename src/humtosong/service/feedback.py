"""Feedback on a take: quality indicators, confidence, and the contour overlay data.

Nothing here changes matching: it only describes the take and the result it produced.
The matcher (frozen-v1) decides the ranking; these helpers read its outputs.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .. import contour, pitch
from ..dtw import subseq_cost
from ..match import BASE

TIP_BELOW = 0.65           # voiced share below this gets the "hum louder / no pauses" tip
TIP = "Tip: hum louder and without pauses, e.g. 'la' or 'mmm'."
MARGIN_SURE = 0.10         # top-2 minus top-1 class cost; below this the answer is "not sure".
                           # Chosen on VALID (RESULTS 2026-12-01): flags 26% of queries, catches
                           # 113 of 126 wrong top-1s, 98% of kept answers are correct.
NOT_SURE = "Not sure - try again"
LEVEL_FRAME = 800          # 50 ms at 16 kHz, for loudness and noise


def voiced_share(f0: np.ndarray, per: np.ndarray) -> float:
    """Share (0..1) of 10 ms frames over the WHOLE recording that count as voiced for the
    matcher (periodicity > frozen threshold and f0 > 0); leading/trailing silence counts."""
    if len(f0) == 0:
        return 0.0
    return float(np.mean((per > BASE["thr"]) & (f0 > 0)))


def voicing_tip(share: float) -> str | None:
    return TIP if share < TIP_BELOW else None


def quality(wav: np.ndarray, f0: np.ndarray, per: np.ndarray) -> dict:
    """Indicators of the take, from 50 ms frame levels (dBFS). Loudness = 90th percentile (the
    sung parts, not the pauses); noise = 10th percentile (the quiet parts, a rough noise-floor
    estimate); SNR = loudness minus noise. Rough by design: a few dB of error is expected on a
    laptop microphone."""
    n = len(wav) // LEVEL_FRAME
    if n:
        frames = wav[: n * LEVEL_FRAME].astype(np.float64).reshape(n, LEVEL_FRAME)
        db = np.maximum(20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9), -96.0)  # 16-bit floor
        loud, noise = float(np.percentile(db, 90)), float(np.percentile(db, 10))
    else:
        loud = noise = float("nan")
    voiced = (per > BASE["thr"]) & (f0 > 0)
    return {
        "duration_sec": round(len(wav) / pitch.SR, 2),
        "voiced_share": round(voiced_share(f0, per), 3),
        "voiced_sec": round(float(voiced.sum()) * 0.01, 2),
        "loudness_dbfs": None if n == 0 else round(loud, 1),
        "noise_dbfs": None if n == 0 else round(noise, 1),
        "snr_db": None if n == 0 else round(loud - noise, 1),
    }


def confidence(c1: float, c2: float | None) -> dict:
    """c1 = best class cost, c2 = second-best class cost. Presentation only: all top-5 rows are still returned."""
    if c2 is None:
        return {"margin": None, "sure": False, "message": NOT_SURE}
    margin = float(c2) - float(c1)
    sure = margin >= MARGIN_SURE
    return {"margin": round(margin, 4), "sure": sure, "message": None if sure else NOT_SURE}


@njit(cache=True)
def subseq_align(a, b):
    """Subsequence DTW with backtracking, the same recursion as dtw.subseq_cost.
    -> (cost / len(a), start, end) where b[start:end] is the matched stretch."""
    n, m = len(a), len(b)
    d = np.full((n + 1, m + 1), np.inf)
    st = np.zeros((n + 1, m + 1), dtype=np.int64)
    for j in range(m + 1):
        d[0, j] = 0.0
        st[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = d[i - 1, j - 1]
            s = st[i - 1, j - 1]
            if d[i - 1, j] < best:
                best = d[i - 1, j]
                s = st[i - 1, j]
            if d[i, j - 1] < best:
                best = d[i, j - 1]
                s = st[i, j - 1]
            d[i, j] = abs(a[i - 1] - b[j - 1]) + best
            st[i, j] = s
    end = 1
    for j in range(2, m + 1):
        if d[n, j] < d[n, end]:
            end = j
    return d[n, end] / n, st[n, end], end


def best_alignment(q: np.ndarray, ref: np.ndarray, shifts: np.ndarray, include_reference: bool) -> dict:
    """Where the take sits in the top match. Key shift = the one with the lowest subsequence cost
    (as in the matcher); the reference stretch is the one the DTW path starts and ends on.
    The reference contour is only returned when include_reference is True (see settings)."""
    costs = [subseq_cost(q + s, ref) for s in shifts]
    shift = float(shifts[int(np.argmin(costs))])
    _, a, b = subseq_align(q + shift, ref)
    return {
        "frame_sec": contour.FRAME,
        "key_shift": shift,
        "query": [round(float(x), 2) for x in q + shift],
        "reference": None if not include_reference else [round(float(x), 2) for x in ref[a:b]],
        "reference_span_sec": [round(float(a) * contour.FRAME, 2), round(float(b) * contour.FRAME, 2)],
    }
