"""Pure-logic tests for scripts/demo_private.py (no Lakh data needed)."""
import importlib.util
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("demo_private", Path(__file__).parents[1] / "scripts" / "demo_private.py")
dp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dp)


def test_parse_file_strips_version_suffix():
    assert dp.parse_file(Path("The Beatles/Let It Be.4.mid")) == ("The Beatles", "Let It Be", "let it be")
    assert dp.parse_file(Path("ABBA/Dancing Queen.mid"))[1] == "Dancing Queen"


def test_norm_collapses_variants():
    assert dp.norm("Yesterday (Live)") == dp.norm("yesterday") == "yesterday"
    assert dp.norm("The Sound of Silence") == "sound of silence"


def test_title_ok_rejects_junk():
    assert not dp.title_ok("") and not dp.title_ok("untitled") and not dp.title_ok("123")
    assert dp.title_ok("let it be")


def test_to_mono_skyline_and_legato():
    # chord (C4+E4+G4 at t=0) then a note at t=1 overlapping the chord's tail
    notes = np.array([[0.0, 1.5, 60], [0.0, 1.5, 64], [0.01, 1.5, 67], [1.0, 2.0, 72]])
    m = dp.to_mono(notes)
    assert m[:, 2].tolist() == [67, 72]           # highest of the chord, then the next note
    assert m[0, 1] == 1.0                           # first note is cut where the next starts


def test_poly_share():
    mono = np.array([[0.0, 1.0, 60], [1.0, 2.0, 62]])
    assert dp.poly_share(mono)[1] == 0.0
    over = np.array([[0.0, 2.0, 60], [1.0, 2.0, 64]])
    assert abs(dp.poly_share(over)[1] - 0.5) < 1e-9


def test_segment_list_parsing_and_limits(tmp_path):
    import pytest

    f = tmp_path / "segments.csv"
    f.write_text("song_id,start,end\n# a comment\nL0001_0001,1:05,1:25\nL0002_0001,10,32.5\n", encoding="utf-8")
    assert dp.read_segments(f) == {"L0001_0001": (65.0, 85.0), "L0002_0001": (10.0, 32.5)}
    for bad in ("L0001_0001,0,10\n", "L0001_0001,0,40\n", "L0001_0001,0,20\nL0001_0001,30,50\n", "L0001_0001,x,20\n"):
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            dp.read_segments(f)


def test_segments_cut_the_listed_part_and_refuse_a_partial_list(tmp_path):
    from humtosong.service import refset

    long = np.concatenate([np.zeros(400), np.full(400, 5.0), np.zeros(400)])
    refset.build({"L0001_0001": long, "L0002_0001": long[::-1] + 1}, tmp_path / "src",
                 {i: {"artist": "A", "title": i} for i in ("L0001_0001", "L0002_0001")})
    csv, out = tmp_path / "s.csv", tmp_path / "out"
    args = ["segments", str(csv), "--source", str(tmp_path / "src"), "--out", str(out)]
    csv.write_text("L0001_0001,20,40\n", encoding="utf-8")
    assert dp.main(args) == 1 and not out.exists()
    assert dp.main(args + ["--allow-partial"]) == 0
    ref = refset.load(out)
    assert np.diff(ref.offsets).tolist() == [400, 1200]
    assert np.all(ref.flat[:400] == 0)  # the 5-semitone block, re-centred
    csv.write_text("L0001_0001,50,70\n", encoding="utf-8")
    assert dp.main(args + ["--allow-partial"]) == 1  # past the end of the melody
