"""Feedback on a take: how much of it is voiced. Descriptive only, never affects matching or rejects."""
from __future__ import annotations

import numpy as np

from ..match import BASE

TIP_BELOW = 0.65
TIP = "Tip: hum louder and without pauses, e.g. 'la' or 'mmm'."


def voiced_share(f0: np.ndarray, per: np.ndarray) -> float:
    """Share (0..1) of 10 ms frames over the WHOLE recording that count as voiced for the
    matcher (periodicity > frozen threshold and f0 > 0); leading/trailing silence counts."""
    if len(f0) == 0:
        return 0.0
    return float(np.mean((per > BASE["thr"]) & (f0 > 0)))


def voicing_tip(share: float) -> str | None:
    return TIP if share < TIP_BELOW else None
