"""GET /songs: the public catalogue of a reference set (names only)."""
import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from humtosong.service import refset
from humtosong.service.app import create_app
from humtosong.service.settings import Settings

RNG = np.random.default_rng(1)
CONTOURS = {f"000{i}_0001": RNG.normal(size=30 + i).astype(np.float32) for i in range(1, 6)}
META = {"0001_0001": {"artist": "queen", "title": "Zebra"},
        "0002_0001": {"artist": "Abba", "title": "Waterloo"},
        "0003_0001": {"artist": "Abba", "title": "Dancing Queen"},
        "0004_0001": {"title": "Only A Title"}}   # no artist: not listed


def _client(tmp_path, monkeypatch, meta):
    refset.build(CONTOURS, tmp_path, meta)
    monkeypatch.setenv("HTS_REFERENCE_DIR", str(tmp_path))   # the set is chosen the way the container does it
    return TestClient(create_app(Settings.from_env()))


def test_songs_lists_only_id_artist_title_sorted(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, META) as c:
        j = c.get("/songs").json()
    assert j["titles_available"] is True and j["count"] == 3
    assert j["songs"] == [{"id": "0003_0001", "artist": "Abba", "title": "Dancing Queen"},
                          {"id": "0002_0001", "artist": "Abba", "title": "Waterloo"},
                          {"id": "0001_0001", "artist": "queen", "title": "Zebra"}]
    for s in j["songs"]:
        assert set(s) == {"id", "artist", "title"}
    assert not re.search(r"\.(mid|midi|wav|mp3|npz)|[\\/]|contour|offsets|flat", json.dumps(j))


def test_songs_matches_the_loaded_reference_set(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, META) as c:
        listed = {s["id"] for s in c.get("/songs").json()["songs"]}
    ref = refset.load(tmp_path)
    assert listed == {s.id for s in ref.songs if s.artist and s.title}


def test_songs_without_titles_says_so(tmp_path, monkeypatch):
    with _client(tmp_path, monkeypatch, None) as c:
        r = c.get("/songs")
    j = r.json()
    assert r.status_code == 200 and j["titles_available"] is False and j["songs"] == [] and j["count"] == 0
    assert "no titles available" in j["message"]


def test_songs_before_startup_is_503(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch, META)   # no `with`: lifespan not run, engine not loaded
    assert c.get("/songs").status_code == 503
