"""scripts/record_hums.py against a temporary data directory (no real songs or audio needed)."""
import base64
import importlib.util
import json
import re
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("record_hums", ROOT / "scripts" / "record_hums.py")
rh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rh)

SID = "L0001_0001"


@pytest.fixture
def store(tmp_path):
    ref = tmp_path / "data" / "demo_private"
    ref.mkdir(parents=True)
    songs = [{"id": SID, "artist": "Artist A", "title": "Title A", "source": "secret/path.mid"},
             {"id": "L0002_0001", "artist": "Artist B", "title": "Title B"}]
    (ref / "manifest.json").write_text(json.dumps({"songs": songs}), encoding="utf-8")
    return rh.Store(tmp_path / "data")


def test_save_writes_file_manifest_and_counter(store):
    a = store.save(SID, "chorus", "hum", "audio/webm;codecs=opus", b"one")
    b = store.save(SID, "verse", "la", "audio/webm", b"two")
    assert a["file"] != b["file"] and a["file"].startswith(SID + "__") and a["file"].endswith("__chorus.webm")
    assert (store.out / a["file"]).read_bytes() == b"one"
    lines = [json.loads(x) for x in store.manifest.read_text(encoding="utf-8").splitlines()]
    assert [(r["song_id"], r["part"]) for r in lines] == [(SID, "chorus"), (SID, "verse")]
    assert [(r["style"], r["voiced_share"]) for r in lines] == [("hum", None), ("la", None)]
    assert re.match(r"\d{4}-\d\d-\d\dT", lines[0]["date"])
    assert store.state() == {"hums": 2, "songs_hummed": 1, "per_song": {SID: 2}}
    store.save("L0002_0001", "other", "na", "audio/mp4", b"three")
    assert (store.state()["hums"], store.state()["songs_hummed"]) == (3, 2)
    (store.out / a["file"]).unlink()                      # deleting a bad take lowers the count
    assert store.state()["hums"] == 2


@pytest.mark.parametrize("args", [
    ("../../evil", "chorus", "hum", "audio/webm", b"x"),
    (SID, "../../evil", "hum", "audio/webm", b"x"),
    (SID, "chorus", "whistle", "audio/webm", b"x"),
    (SID, "chorus", "", "audio/webm", b"x"),
    (SID, "chorus", "hum", "text/html", b"x"),
    (SID, "chorus", "hum", "audio/webm", b""),
])
def test_save_rejects_bad_input_and_writes_nothing(store, args):
    with pytest.raises(ValueError):
        store.save(*args)
    assert not store.out.exists()


def test_refuses_output_folder_linked_outside_data(store, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        store.out.symlink_to(outside, target_is_directory=True)
    except OSError:                                       # Windows without symlink rights: use a junction
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(store.out), str(outside)], capture_output=True)
        if r.returncode:
            pytest.skip("cannot create a link on this machine")
    with pytest.raises(ValueError, match="outside"):
        store.save(SID, "chorus", "hum", "audio/webm", b"x")
    assert not list(outside.iterdir())


def test_http_round_trip_and_origin_checks(store):
    srv = rh.make_server(store, 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    def call(path, data=None, **headers):
        req = urllib.request.Request(base + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    try:
        status, body = call("/api/songs")
        assert status == 200 and len(json.loads(body)["songs"]) == 2 and b"secret" not in body
        url = f"/api/hums?song_id={SID}&part=chorus&style=la"
        webm = {"Content-Type": "audio/webm"}
        assert call(url, b"x", Origin="http://example.com", **webm)[0] == 403
        assert call(url, b"x", Host="example.com", **webm)[0] == 403
        assert call("/api/hums?song_id=nope&part=chorus&style=la", b"x", **webm)[0] == 400
        assert not store.out.exists()
        status, body = call(url, b"x", Origin=base, **webm)
        assert status == 200 and json.loads(body)["hums"] == 1
        assert json.loads(body)["saved"]["style"] == "la" and json.loads(body)["tip"] is None
        store.analyze = lambda audio: 0.4                  # a mostly unvoiced take: saved, with a tip
        status, body = call(url, b"x", Origin=base, **webm)
        j = json.loads(body)
        assert status == 200 and j["hums"] == 2 and j["saved"]["voiced_share"] == 0.4 and "'la'" in j["tip"]
        assert call("/../data/demo_private/manifest.json")[0] == 404
    finally:
        srv.shutdown()
        srv.server_close()


def test_recorder_matches_the_demo_page():
    demo = (ROOT / "src/humtosong/service/static/index.html").read_text(encoding="utf-8")
    for pattern in (r"function pickMime\(\) \{.*?\n\}", r"getUserMedia\(\{ audio: .*?\}\)", r"const SECONDS = \d+;"):
        assert re.search(pattern, demo, re.S)[0] == re.search(pattern, rh.PAGE, re.S)[0]


def test_failing_analysis_still_saves_the_take(store):
    def broken(audio):
        raise RuntimeError("decoder exploded")

    store.analyze = broken
    row = store.save(SID, "chorus", "hum", "audio/webm", b"x")
    assert row["voiced_share"] is None and (store.out / row["file"]).read_bytes() == b"x"
    assert store.state()["hums"] == 1


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="not a git checkout")
def test_recordings_are_gitignored():
    for path in ("data/demo_hums/a.webm", "data/demo_hums/manifest.jsonl", "a.webm", "a.ogg", "a.mp4"):
        assert subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0, path


def test_segment_mode_is_blind_separate_and_records_the_segment(tmp_path):
    data = tmp_path / "data"
    (data / "demo_segments").mkdir(parents=True)
    (data / "demo_segments" / "manifest.json").write_text(
        json.dumps({"songs": [{"id": SID, "artist": "A", "title": "T"}]}), encoding="utf-8")
    (data / "demo_segments_selection.json").write_text(json.dumps(
        {"songs": {SID: {"start": 5.0, "end": 25.0, "source": "x.mid", "track": 1}}, "changed_tracks": []}), encoding="utf-8")
    melody = data / "private" / "melody_midi"
    melody.mkdir(parents=True)
    rh.diagnose_hum.dp.write_midi(np.array([[i * 0.5, i * 0.5 + 0.4, 60 + i % 5] for i in range(80)]), melody / f"{SID}.mid")
    with pytest.raises(ValueError, match="blind"):
        rh.Store(data, judge=lambda *a: None, segments=True)

    shares = iter([0.8, ValueError("unreadable")])

    def analyze(_):
        x = next(shares)
        if isinstance(x, Exception):
            raise x
        return x

    store = rh.Store(data, analyze=analyze, segments=True)
    row = store.save(SID, "chorus", "hum", "audio/webm", b"x", listened=True)
    assert (row["seg_start"], row["seg_end"], row["track"], row["listened"]) == (5.0, 25.0, 1, True)
    assert row["report"] is None and "true_rank" not in row
    assert store.out.name == "demo_hums_segments" and not store.results.exists() and not (data / "demo_hums").exists()
    store.save(SID, "chorus", "hum", "audio/webm", b"y")      # unreadable: kept, but does not count
    assert store.state()["per_song"] == {SID: 1}
    wav = store.segment_wav(SID)
    assert wav[:4] == b"RIFF" and len(wav) == pytest.approx(20 * 16000 * 2, rel=0.03)
    with pytest.raises(ValueError):
        store.segment_wav("L9999_0001")


def test_ngrok_host_needs_the_flag_and_the_password(store):
    def status(srv, host, password=None, origin=None, data=None, path="/api/state"):
        headers = {"Host": host, "Content-Type": "audio/webm"}
        if origin:
            headers["Origin"] = origin
        if password is not None:
            headers["Authorization"] = "Basic " + base64.b64encode(f"me:{password}".encode()).decode()
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}{path}", data=data, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    host, local_only, tunnel = "abc.ngrok-free.app", rh.make_server(store, 0), rh.make_server(store, 0, "s3cret-pass")
    for srv in (local_only, tunnel):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert status(local_only, host) == 403                          # without --ngrok nothing changes
        assert status(tunnel, "example.com", "s3cret-pass") == 403
        assert status(tunnel, host) == 401
        assert status(tunnel, host, "wrong") == 401
        assert status(tunnel, "localhost") == 401                       # a rewritten Host header is no way round
        assert status(tunnel, host, "s3cret-pass") == 200
        post = {"data": b"x", "path": f"/api/hums?song_id={SID}&part=chorus&style=hum"}
        assert status(tunnel, host, origin=f"https://{host}", **post) == 401
        assert status(tunnel, host, "s3cret-pass", origin="https://other.ngrok-free.app", **post) == 403
        assert not store.out.exists()
        assert status(tunnel, host, "s3cret-pass", origin=f"https://{host}", **post) == 200
        opened = rh.make_server(store, 0, public=True)       # --public: no host check, no password
        threading.Thread(target=opened.serve_forever, daemon=True).start()
        try:
            assert status(opened, "any.example", origin="https://any.example", **post) == 200
        finally:
            opened.shutdown()
            opened.server_close()
    finally:
        for srv in (local_only, tunnel):
            srv.shutdown()
            srv.server_close()
