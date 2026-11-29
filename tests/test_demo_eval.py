"""scripts/demo_eval.py candidates on synthetic contours (no data needed)."""
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("demo_eval", ROOT / "scripts" / "demo_eval.py")
de = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(de)


def melody(seed, n=1200):
    rng = np.random.default_rng(seed)
    return np.repeat(rng.integers(-7, 8, n // 10), 10).astype(float)


def test_windows_cover_the_whole_song_and_are_centred():
    c = np.arange(1234, dtype=float)
    ws = de.windows(c)
    assert all(len(w) == de.WIN and np.median(w) == 0 for w in ws)
    assert ws[-1][-1] + np.median(c[-de.WIN:]) == c[-1]
    assert len(de.windows(c[:300])) == 1


def test_a_high_excerpt_needs_more_than_the_frozen_key_search():
    low, high = melody(1, 600), melody(2, 600) + 10
    song = np.concatenate([low, low, high])
    song -= np.median(song)
    m = de.Matcher([song, melody(3), melody(4)])
    q = song[1200:1400] - np.median(song[1200:1400])
    assert m.cost("A", q)[0] > 0.5
    for name in ("B", "C", "D"):
        cost = m.cost(name, q)
        assert cost.argmin() == 0 and cost[0] < 0.2, name


def test_d_ignores_transposition():
    m = de.Matcher([melody(1), melody(2)])
    q = melody(1)[100:300]
    np.testing.assert_allclose(m.cost("D", q), m.cost("D", q + 5.5))


def test_identical_melodies_are_one_answer():
    m = de.Matcher([melody(1), melody(1), melody(2)])
    assert m.rank(np.array([0.5, 0.1, 0.3]), 0) == 1
    ranks, _ = m.run([melody(1)[:200], np.zeros(0)], [1, 0])
    assert ranks["A"] == [1, None]
