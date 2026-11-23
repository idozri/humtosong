import numpy as np
import pytest

from humtosong import contour
from humtosong.dtw import dtw_cost, match_all, subseq_cost
from humtosong.eval import bootstrap_paired, metrics_from_ranks
from humtosong.match import crop_window, ref_classes


def test_subseq_finds_embedded_window_where_full_dtw_cannot():
    ref = np.array([0, 0, 5, 7, 2, 2, 9, 9, 1, 1, 1, 4], dtype=np.float64)
    q = ref[4:9].copy()
    assert subseq_cost(q, ref) == 0
    assert dtw_cost(q, ref) > 0
    assert subseq_cost(q + 3, ref) > 0


def test_match_all_shift_search_and_subseq_flag():
    ref = np.array([0, 2, 4, 2, 0, -2], dtype=np.float64)
    flat, off = ref, np.array([0, len(ref)])
    q = ref + 3
    assert match_all(q, flat, off, np.array([0.0]), False)[0] > 0
    assert match_all(q, flat, off, np.arange(-4.0, 5.0), False)[0] == 0
    assert match_all(q[1:4], flat, off, np.arange(-4.0, 5.0), True)[0] == 0


def test_drop_short_runs():
    m = np.array([1, 1, 0, 1, 1, 1, 1, 0, 1], dtype=bool)
    out = contour.drop_short_runs(m, 3)
    assert out.tolist() == [0, 0, 0, 1, 1, 1, 1, 0, 0]
    assert contour.drop_short_runs(m, 0) is m


def test_ref_classes_merge_only_exact_equal():
    a = np.array([0, 1, 2], dtype=np.float32)
    cls = ref_classes(["a", "b", "c"], [a, a.copy(), a + 0.5])
    assert cls[0] == cls[1] != cls[2]


def test_crop_window_inside_voiced_span_and_short_span():
    f0 = np.concatenate([np.zeros(50), np.full(1000, 220.0), np.zeros(50)])
    per = (f0 > 0).astype(float)
    a, _, cropped = crop_window(f0, per, 5, 0.999)
    assert cropped and len(a) == 500 and (a > 0).all()
    b, _, cropped = crop_window(f0, per, 12, 0.5)
    assert not cropped and len(b) == 1000


def test_paired_bootstrap_identical_is_zero_and_metrics_from_ranks():
    r = [1, 2, None, 1]
    d = bootstrap_paired(r, r, ["a", "a", "b", "b"], n_boot=100)
    assert d["top1"] == (0.0, 0.0, 0.0)
    assert metrics_from_ranks(r)["top1"] == pytest.approx(0.5)
