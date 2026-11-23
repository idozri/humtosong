import numpy as np

from humtosong import contour
from humtosong.dtw import dtw_cost
from humtosong.eval import bootstrap_by_group


def _f0(semis, n=100):
    f0 = 440 * 2 ** ((np.repeat(semis, n) - 69) / 12)
    return f0, np.ones_like(f0)


def test_contour_key_independent_and_trims_silence():
    f0, per = _f0([60, 64, 67])
    a = contour.query_contour(f0, per)
    f0b, perb = _f0([72, 76, 79])  # one octave up
    b = contour.query_contour(f0b, perb)
    assert np.allclose(a, b, atol=1e-4)
    # leading/trailing silence is trimmed
    f0s = np.concatenate([np.zeros(50), f0, np.zeros(50)])
    pers = np.concatenate([np.zeros(50), per, np.zeros(50)])
    assert len(contour.query_contour(f0s, pers)) == len(a)


def test_dtw_identity_and_time_warp():
    a = np.array([0, 0, 2, 2, 4, 4, 4], dtype=np.float64)
    b = np.array([0, 2, 4], dtype=np.float64)
    assert dtw_cost(a, a) == 0 and dtw_cost(a, b) == 0
    assert dtw_cost(a, b + 3) > 0


def test_bootstrap_ci_brackets_and_degenerate():
    rankings = [["a", "b"], ["b", "a"]] * 5
    truths = ["a", "a"] * 5  # song a: half correct
    ci = bootstrap_by_group(rankings, truths, n_boot=200)
    assert ci["top1"] == (0.5, 0.5)  # one song -> no resampling variance
