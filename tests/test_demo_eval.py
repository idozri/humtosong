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


def test_capped_contour_cuts_only_the_time_beyond_the_cap(tmp_path):
    import mido

    from humtosong import contour

    mid = mido.MidiFile(ticks_per_beat=480)  # default tempo: 960 ticks per second
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    # 0.25 s note, 5 s rest, then one pitch twice (2 s and 0.25 s)
    for note, wait, length in ((60, 0, 240), (62, 4800, 1920), (62, 0, 240)):
        tr.append(mido.Message("note_on", note=note, velocity=80, time=wait))
        tr.append(mido.Message("note_off", note=note, velocity=0, time=length))
    path = tmp_path / "x.mid"
    mid.save(path)
    np.testing.assert_array_equal(de.capped_contour(path, np.inf), contour.midi_contour(path))
    c = de.capped_contour(path, 0.5)
    assert abs(len(c) * 0.05 - (0.5 + 0.5 + 0.25)) <= 0.05  # both notes of the repeated pitch stay
    assert (c == c.max()).sum() > (c == c.min()).sum()
