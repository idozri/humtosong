"""scripts/segment_eval.py on synthetic references and queries."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from humtosong.service import refset
from humtosong.service.engine import ServiceError

_spec = importlib.util.spec_from_file_location("segment_eval", Path(__file__).parents[1] / "scripts" / "segment_eval.py")
se = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(se)

IDS = ["L0001_0001", "L0002_0001", "L0003_0001"]
SEL = IDS[:2]


def melody(seed, n=1200):
    steps = np.random.default_rng(seed).integers(-5, 6, size=n // 10)
    x = np.repeat(steps, 10).astype(np.float32)
    return x - np.median(x)


def centred(x):
    return x - np.median(x)


@pytest.fixture
def data(tmp_path):
    whole = {sid: melody(i) for i, sid in enumerate(IDS)}
    meta = {sid: {"artist": "A", "title": sid} for sid in IDS}
    refset.build(whole, tmp_path / "demo_verified", meta)
    refset.build({s: whole[s] for s in SEL}, tmp_path / "demo_selected", {s: meta[s] for s in SEL})
    refset.build({s: centred(whole[s][200:600]) for s in SEL}, tmp_path / "demo_segments", {s: meta[s] for s in SEL})
    snap = {"songs": {s: {"start": 10.0, "end": 30.0, "source": "x.mid", "track": 1} for s in SEL}, "changed_tracks": []}
    (tmp_path / "demo_segments_selection.json").write_text(json.dumps(snap), encoding="utf-8")
    return tmp_path


def row(sid, n, **kw):
    return {"file": f"{sid}_{n}", "song_id": sid, "date": f"2026-12-02T10:00:0{n}", "seg_start": 10.0,
            "seg_end": 30.0, "source": "x.mid", "track": 1, **kw}


def test_sets_must_match_the_snapshot(data):
    sets, snap = se.load_sets(data)
    assert list(sets) == ["A", "B", "C"] and len(sets["A"].songs) == 3
    snap["songs"][SEL[0]]["start"] = 12.0
    (data / "demo_segments_selection.json").write_text(json.dumps(snap), encoding="utf-8")
    with pytest.raises(ValueError, match="rebuild"):
        se.load_sets(data)


def test_first_two_decodable_takes_by_date(data):
    _, snap = se.load_sets(data)
    rows = [row(SEL[0], n) for n in (4, 1, 2, 3)] + [row(SEL[1], 1)]

    def decode(r):
        if r["file"].endswith("_1") and r["song_id"] == SEL[0]:
            raise ServiceError(422, "undecodable_audio", "x")
        return np.zeros(1)

    used, info = se.select_takes(rows, snap, decode)
    assert [r["file"] for r, _ in used if r["song_id"] == SEL[0]] == [f"{SEL[0]}_2", f"{SEL[0]}_3"]
    assert info["extra"] == [f"{SEL[0]}_4"] and len(info["undecodable"]) == 1 and info["missing"] == {SEL[1]: 1}
    with pytest.raises(ValueError, match="different selection"):
        se.select_takes([row(SEL[0], 1, seg_end=31.0)], snap, decode)
    with pytest.raises(ValueError, match="different selection"):
        se.select_takes([row(IDS[2], 1)], snap, decode)


def test_score_and_summary_on_exact_excerpts(data):
    sets, _ = se.load_sets(data)
    q = [centred(melody(0)[250:450]), centred(melody(1)[250:450])]
    queries = {0: q, 1: [q[0], np.zeros(0)]}                     # the second take has no pitch under seed 1
    res = se.score(sets, queries, SEL)
    assert res["C"]["ranks"] == [1, 1, 1, None] and res["B"]["ranks"][:2] == [1, 1]
    s = se.summarise(res, sets, SEL, 2)
    c = s["sets"]["C"]
    assert c["metrics"]["top1"] == 0.75 and c["chance"]["top1"] == 0.5 and c["no_pitch"] == 0
    assert c["top1_seed_range"] == (0.5, 1.0) and s["sets"]["A"]["chance"]["top1"] == pytest.approx(1 / 3)
    assert set(s["paired"]) == {"B-A", "C-B", "C-A"} and s["winner"] in ("B", "C")
    assert "| C | 2 |" in se.report(s, 2, 2, 0)


def test_winner_rule_prefers_b_on_a_tie(data):
    sets, _ = se.load_sets(data)
    same = {"ranks": [1, 2], "margin": [0.5, 0.0]}
    s = se.summarise({"A": same, "B": same, "C": same}, sets, SEL, 1)
    assert s["winner"] == "B" and s["sets"]["B"]["not_sure"] == 0.5
    assert (s["sets"]["B"]["top1_when_flagged"], s["sets"]["B"]["top1_when_sure"]) == (0.0, 1.0)


def test_check_runs_without_takes_and_score_refuses(data, capsys):
    assert se.main(["check"], data=data) == 0
    assert "0 of 4 usable" in capsys.readouterr().out
    assert se.main(["score"], data=data) == 1
