"""Reference sets for the service: titles / no titles, and the "no audio or MIDI" rules."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from humtosong import contour
from humtosong.service import refset
from humtosong.service.app import STATIC, create_app
from humtosong.service.settings import Settings

RNG = np.random.default_rng(0)
A = RNG.normal(size=40).astype(np.float32)
B = RNG.normal(size=55).astype(np.float32)
CONTOURS = {"0001_0001": A, "0001_0002": B, "0002_0001": A.copy()}  # 0001_0001 and 0002_0001: same melody
META = {"0001_0001": {"artist": "Queen", "title": "Bohemian Rhapsody"},
        "0001_0002": {"title": "Only A Title"}}  # no artist: not enough for "Artist - Title"


def _rows(ref: refset.RefSet, top_k: int = 3):
    """Rank the classes by their index so the order is fixed; the formatting is what is tested."""
    ccost = np.arange(ref.n_classes, dtype=np.float64) / 10
    return refset.result_rows(ref, ccost, top_k)


def test_without_titles_results_use_music_and_segment_ids(tmp_path):
    refset.build(CONTOURS, tmp_path)
    rows = _rows(refset.load(tmp_path))
    assert [r["label"] for r in rows] == ["Music 0001 · segment 1", "Music 0001 · segment 2"]
    for r in rows:
        assert r["title"] is None and r["artist"] is None
    assert (rows[0]["music_id"], rows[0]["segment_id"], rows[0]["song"]) == ("0001", "0001", "0001_0001")
    assert rows[0]["same_melody_as"] == ["0002_0001"]      # identical contours are one answer


def test_with_titles_results_show_artist_dash_title(tmp_path):
    refset.build(CONTOURS, tmp_path, META)
    rows = _rows(refset.load(tmp_path))
    assert rows[0]["label"] == "Queen - Bohemian Rhapsody"
    assert (rows[0]["artist"], rows[0]["title"]) == ("Queen", "Bohemian Rhapsody")
    assert rows[0]["song"] == "0001_0001" and rows[0]["music_id"] == "0001"   # IDs stay available
    # a title without an artist does not make an "Artist - Title" label: fall back to the IDs
    assert rows[1]["label"] == "Music 0001 · segment 2"


def test_manifest_is_the_only_metadata_source(tmp_path):
    refset.build(CONTOURS, tmp_path, META)
    man = json.loads((tmp_path / refset.MANIFEST).read_text(encoding="utf-8"))
    assert man["format"] == refset.FORMAT
    assert man["songs"][0] == {"id": "0001_0001", "artist": "Queen", "title": "Bohemian Rhapsody"}
    assert man["songs"][2] == {"id": "0002_0001"}


def test_roundtrip_matches_the_contours_exactly(tmp_path):
    refset.build(CONTOURS, tmp_path)
    ref = refset.load(tmp_path)
    assert ref.offsets.tolist() == [0, 40, 95, 135]
    assert np.array_equal(ref.flat, np.concatenate([A, B, A]).astype(np.float64))
    assert ref.n_classes == 2 and ref.cls.tolist() == [0, 1, 0]


@pytest.mark.parametrize("bad", ["nounderscore", "a_b_c", "a b_c", "../x_y"])
def test_bad_song_ids_are_rejected(tmp_path, bad):
    with pytest.raises(refset.RefSetError):
        refset.build({bad: A}, tmp_path)


def test_titles_for_unknown_songs_are_rejected(tmp_path):
    with pytest.raises(refset.RefSetError):
        refset.build(CONTOURS, tmp_path, {"9999_0001": {"artist": "x", "title": "y"}})


def test_mismatched_manifest_is_rejected(tmp_path):
    refset.build(CONTOURS, tmp_path)
    p = tmp_path / refset.MANIFEST
    man = json.loads(p.read_text(encoding="utf-8"))
    man["songs"].pop()
    p.write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(refset.RefSetError):
        refset.load(tmp_path)
    with pytest.raises(refset.RefSetError):
        refset.load(tmp_path / "missing")


# ---- "no audio served" rule ------------------------------------------------------------

def test_reference_set_holds_only_contours_and_manifest(tmp_path):
    refset.build(CONTOURS, tmp_path, META)
    assert sorted(p.name for p in tmp_path.iterdir()) == [refset.CONTOURS, refset.MANIFEST]
    with np.load(tmp_path / refset.CONTOURS, allow_pickle=False) as z:
        assert sorted(z.files) == ["flat", "ids", "offsets"]
        assert z["flat"].dtype == np.float32      # semitone contour, not a waveform or note list


def test_loading_never_reads_midi_or_audio(tmp_path, monkeypatch):
    refset.build(CONTOURS, tmp_path, META)
    import mido

    def boom(*a, **k):
        raise AssertionError("the service must not read MIDI")

    monkeypatch.setattr(mido, "MidiFile", boom)
    monkeypatch.setattr(contour, "midi_contour", boom)
    opened: list[str] = []
    real_open = Path.open

    def spy(self, *a, **k):
        opened.append(self.name)
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, "open", spy)
    ref = refset.load(tmp_path)               # must work with MIDI reading disabled
    assert len(ref.songs) == 3 and not [n for n in opened if n.endswith((".mid", ".midi", ".wav", ".mp3"))]


def test_service_routes_serve_no_reference_audio(tmp_path):
    refset.build(CONTOURS, tmp_path, META)
    s = Settings.from_env()
    app = create_app(Settings(**{**s.__dict__, "reference_dir": tmp_path}))
    routes = {(m, r.path) for r in app.routes for m in getattr(r, "methods", ())}
    allowed = {("GET", "/"), ("GET", "/health"), ("GET", "/favicon.ico"), ("POST", "/match"),
               ("GET", "/songs"),   # names only, see tests/test_songs.py
               ("GET", "/openapi.json"), ("GET", "/docs"), ("GET", "/docs/oauth2-redirect"), ("GET", "/redoc")}
    assert {(m, p) for m, p in routes if m != "HEAD"} == allowed
    assert not [r for r in app.routes if type(r).__name__ == "Mount"]      # no StaticFiles / file mount
    assert not [p for _, p in routes if p != "/songs" and re.search(r"preview|play|audio|midi|song|track|download|file", p)]


def test_page_has_no_playback_or_preview():
    html = (STATIC / "index.html").read_text(encoding="utf-8").lower()
    # AudioContext itself is allowed: the microphone level meter reads from it. Output and loading are not.
    for forbidden in ("<audio", "<video", "<source", "new audio(", ".play(", "preview", "/play",
                      ".destination", "createbuffersource", "decodeaudiodata", "createoscillator",
                      "createmediaelementsource"):
        assert forbidden not in html, forbidden
    assert sorted(p.name for p in STATIC.iterdir()) == ["index.html"]   # nothing else is served


def test_result_rows_expose_no_paths_or_file_names(tmp_path):
    refset.build(CONTOURS, tmp_path, META)
    blob = json.dumps(_rows(refset.load(tmp_path)), ensure_ascii=False)
    assert not re.search(r"\.(mid|midi|wav|mp3|npz)|[\\/]", blob)
