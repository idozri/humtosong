import pytest

from humtosong.eval import evaluate, format_results, rank_of


def test_rank_of():
    assert rank_of(["a", "b", "c"], "a") == 1
    assert rank_of(["a", "b", "c"], "c") == 3
    assert rank_of(["a", "b", "c"], "z") is None
    assert rank_of([], "a") is None


def test_toy_data():
    # truth ranks: 1, 3, 7, 12 (outside top10), missing
    ids = [f"s{i}" for i in range(20)]
    rankings = [
        ["t0"] + ids,
        ids[:2] + ["t1"] + ids[2:],
        ids[:6] + ["t2"] + ids[6:],
        ids[:11] + ["t3"] + ids[11:],
        ids,
    ]
    truths = ["t0", "t1", "t2", "t3", "absent"]
    m = evaluate(rankings, truths)
    assert m["n"] == 5
    assert m["top1"] == pytest.approx(1 / 5)
    assert m["top5"] == pytest.approx(2 / 5)
    assert m["top10"] == pytest.approx(3 / 5)
    assert m["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 7 + 1 / 12 + 0) / 5)


def test_perfect_and_worst():
    perfect = evaluate([["a"], ["b"]], ["a", "b"])
    assert perfect == {"top1": 1.0, "top5": 1.0, "top10": 1.0, "mrr": 1.0, "n": 2}
    worst = evaluate([["x"], ["y"]], ["a", "b"])
    assert worst["top10"] == 0.0 and worst["mrr"] == 0.0


def test_top_k_is_monotonic_and_boundaries():
    # rank exactly 5 and exactly 10 are inside their K
    r5 = ["a", "b", "c", "d", "T"]
    r10 = list("abcdefghi") + ["T"]
    m = evaluate([r5, r10], ["T", "T"])
    assert m["top1"] == 0.0
    assert m["top5"] == 0.5
    assert m["top10"] == 1.0
    assert m["top1"] <= m["top5"] <= m["top10"]
    assert m["mrr"] == pytest.approx((1 / 5 + 1 / 10) / 2)


def test_duplicate_candidates_use_first_occurrence():
    assert rank_of(["a", "T", "T"], "T") == 2


def test_integer_ids():
    assert evaluate([[3, 1, 2]], [1])["top5"] == 1.0


def test_validation():
    with pytest.raises(ValueError):
        evaluate([["a"]], ["a", "b"])
    with pytest.raises(ValueError):
        evaluate([], [])


def test_format():
    s = format_results(evaluate([["a"]], ["a"]))
    assert s == "n=1: top1=1.000, top5=1.000, top10=1.000, mrr=1.000"
