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
