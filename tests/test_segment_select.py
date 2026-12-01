"""Segment selection page (scripts/segment_select.py) on a synthetic song with two versions."""
import importlib.util
import io
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location("demo_private_sel", Path(__file__).parents[1] / "scripts" / "demo_private.py")
dp = importlib.util.module_from_spec(_spec)
sys.modules["demo_private_sel"] = dp
_spec.loader.exec_module(dp)

SID = "L0001_0001"
V1, V2 = "Artist/Tune.mid", "Artist/Tune.1.mid"


def tune(pitches, n=120, step=0.5):
    return np.array([[i * step, i * step + step * 0.9, pitches[i % len(pitches)]] for i in range(n)])


@pytest.fixture
def lib(tmp_path, monkeypatch):
    """A private-data tree: one song, two MIDI versions with different melodies."""
    priv = tmp_path / "private"
    for name, path in (("PRIV", priv), ("MIDI_ROOT", priv / "clean_midi"), ("MELODY", priv / "melody_midi"),
                       ("CANDIDATES", priv / "candidates.json"), ("SEGMENTS", priv / "segments.csv"),
                       ("ORIG_NAMES", priv / "orig_names.json")):
        monkeypatch.setattr(dp, name, path)
    (dp.MIDI_ROOT / "Artist").mkdir(parents=True)
    dp.MELODY.mkdir()
    dp.write_midi(tune([60, 62, 64, 65]), dp.MIDI_ROOT / V1)
    dp.write_midi(tune([67, 72, 69, 64, 62]), dp.MIDI_ROOT / V2)
    dp.write_midi(tune([60, 62, 64, 65]), dp.MELODY / f"{SID}.mid")
    track = dp.read_tracks(dp.MIDI_ROOT / V1)[0]["index"]
    row = {"id": SID, "rank": 1, "artist": "Artist", "title": "Tune", "usable": True, "source": V1,
           "track": track, "name": "", "program": 0, "n_versions": 2}
    dp.CANDIDATES.write_text(json.dumps({"songs": [row]}), encoding="utf-8")
    return dp.segment_select().Selector(dp)


def body(sel, **kw):
    source, track = sel.default_track(SID)
    return {"id": SID, "status": "", "start": None, "end": None, "source": source, "track": track, **kw}


def test_candidate_tracks_list_the_default_first_and_the_other_version(lib):
    tracks = lib.tracks(SID)
    assert [t["source"] for t in tracks] == [V1, V2]
    assert tracks[0]["default"] and not tracks[1]["default"]


def test_save_and_reload_round_trip_through_csv(lib):
    lib.save(body(lib, status="correct", start=10, end=30))
    assert dp.read_selection(dp.SEGMENTS)[SID] == {"start": 10.0, "end": 30.0, "status": "correct",
                                                   "source": V1, "track": lib.default_track(SID)[1]}
    lib.save(body(lib))                                       # everything cleared: the row goes away
    assert dp.read_selection(dp.SEGMENTS) == {}


def test_save_rejects_bad_segments_and_foreign_tracks(lib):
    for kw in ({"start": 0, "end": 10}, {"start": 0, "end": 40}, {"status": "maybe"},
               {"source": "../../secret.mid"}, {"track": 99}):
        with pytest.raises(ValueError):
            lib.save(body(lib, **kw))
    assert not dp.SEGMENTS.exists()
    with pytest.raises(ValueError):
        lib.preview(SID, "../../secret.mid", 0)


def test_previews_are_full_length_and_differ_between_tracks(lib):
    import soundfile as sf

    a, b = (lib.preview(SID, t["source"], t["track"]) for t in lib.tracks(SID))
    assert a != b
    wav, sr = sf.read(io.BytesIO(a))
    assert len(wav) / sr == pytest.approx(59.95, abs=0.1)     # 120 notes, 0.5 s apart
    assert (dp.PRIV / "previews_full" / f"{SID}.wav").is_file()


def test_http_routes_and_origin_check(lib):
    srv = dp.make_server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert b"Pick songs" in urllib.request.urlopen(base + "/segments").read()
        state = json.load(urllib.request.urlopen(base + "/api/selection"))
        assert [s["id"] for s in state["songs"]] == [SID] and state["saved"] == {}

        def post(obj, headers=()):
            req = urllib.request.Request(base + "/api/selection", data=json.dumps(obj).encode(),
                                         headers={"Content-Type": "application/json", **dict(headers)})
            return json.load(urllib.request.urlopen(req))

        assert post(body(lib, status="wrong"))["saved"][SID]["status"] == "wrong"
        with pytest.raises(urllib.error.HTTPError) as e:
            post(body(lib, status="correct"), {"Origin": "http://evil.example"})
        assert e.value.code == 403
        assert dp.read_selection(dp.SEGMENTS)[SID]["status"] == "wrong"
    finally:
        srv.shutdown()
        srv.server_close()
