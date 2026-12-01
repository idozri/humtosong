"""scripts/diagnose_hum.py and the recorder's judge hook: logic on synthetic arrays, the results table,
and one check that the diagnoser reproduces a rank already in data/results (skipped without data)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import diagnose_hum as dh  # noqa: E402

_spec = importlib.util.spec_from_file_location("record_hums", ROOT / "scripts" / "record_hums.py")
rh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rh)

SID = "L0001_0001"


def steady(n=100, hz=220.0, p=0.9):
    return np.full(n, hz), np.full(n, p)


def test_octave_events_counts_a_jump_and_a_spike():
    f0, per = steady()
    f0[50] = 440.0                                  # one frame an octave up: 2 jumps (up and back), 1 spike
    ev = dh.octave_events(f0, per)
    assert ev["jumps"] == 2 and ev["spikes"] == 1


def test_octave_events_on_a_steady_take_is_clean():
    f0, per = steady()
    assert dh.octave_events(f0, per)["jumps"] == 0 and dh.octave_events(f0, per)["spikes"] == 0


def test_fold_octaves_brings_a_spike_back_into_the_octave():
    f0, per = steady()
    f0[50] = 440.0
    out, _ = dh.fold_octaves(f0, per)
    assert out[50] == pytest.approx(220.0, rel=1e-6)
    assert np.allclose(np.delete(out, 50), 220.0)


def test_fill_short_gaps_fills_only_short_gaps():
    f0, per = steady(120)
    per[20:30] = 0.0; f0[20:30] = 0.0     # 10 frames = 0.1 s: filled
    per[60:110] = 0.0; f0[60:110] = 0.0   # 50 frames = 0.5 s: left alone
    out_f, out_p = dh.fill_short_gaps(f0, per)
    assert np.all(out_p[20:30] == 1.0) and np.allclose(out_f[20:30], 220.0)
    assert np.all(out_p[60:110] == 0.0)


def test_drop_quiet_frames_removes_only_the_quiet_second():
    t = np.arange(16000) / 16000
    wav = np.concatenate([0.5 * np.sin(2 * np.pi * 220 * t), 0.001 * np.sin(2 * np.pi * 220 * t)])
    per = np.ones(200)
    out = dh.drop_quiet_frames(per, wav)
    assert np.all(out[:100] == 1.0) and np.all(out[100:] == 0.0)


def test_tempo_ratio_is_reference_frames_over_query_frames():
    assert dh.tempo_ratio([0.0, 2.0], 20) == pytest.approx(2.0)   # 2 s of song in 1 s of hum: hum is faster
    assert dh.tempo_ratio([0.0, 1.0], 20) == pytest.approx(1.0)


def test_reliability_counts_takes_and_rank_one_per_song():
    rows = [{"song_id": "A", "song_label": "a", "true_rank": "1"}, {"song_id": "A", "song_label": "a", "true_rank": "3"},
            {"song_id": "B", "song_label": "b", "true_rank": ""}, {"song_id": "A", "song_label": "a", "true_rank": "1"}]
    table = dh.reliability(rows)
    assert table[0] == {"song_id": "A", "label": "a", "hummed": 3, "rank1": 2}
    assert table[1] == {"song_id": "B", "label": "b", "hummed": 1, "rank1": 0}


def test_rank_causes_counts_flagged_checks_and_helping_changes():
    checks = [{"id": "voiced_share", "name": "voiced share", "flag": False, "text": "87% is clear pitch."},
              {"id": "octave_spikes", "name": "octave jumps and spikes", "flag": True, "text": "octaves."},
              {"id": "aligned_part", "name": "best-aligned part", "flag": True, "text": "ambiguous."},
              {"id": "wobble", "name": "pitch wobble", "flag": False, "text": "steady."}]
    causes = dh.rank_causes(checks, {"key_shift_12": 30, "gap_fill": 16, "silence_trim": 22, "octave_fold": 9}, base_rank=22)
    # octave: flagged (1) + no prior (0) + folding helped to 9 (1) = 2.0; voiced share: inside its limit,
    # but gap filling helped to 16: prior 0.43 + 1 = 1.43; aligned part: flagged (1) + prior 0.17 = 1.17.
    assert [c["check"] for c in causes] == ["octave_spikes", "voiced_share", "aligned_part"]
    assert causes[1]["text"].startswith("Unvoiced gaps up to 0.3 s filled by interpolation would have moved the true song from rank 22 to 16")
    assert "wobble" not in [c["check"] for c in causes]
    assert dh.rank_causes(checks[3:], {}, base_rank=5) == []


def test_results_csv_appends_with_one_header(tmp_path):
    path = tmp_path / "demo_hums" / "results.csv"
    row = {"file": "f1.webm", "date": "2026-12-01T10:00:00", "song_id": SID, "artist": "A", "title": "T",
           "part": "chorus", "style": "hum", "voiced_share": 0.8, "true_rank": 3, "winner_song": "L0002_0001",
           "winner_label": "B - U", "true_cost": 1.5, "winner_cost": 1.1, "query_sec": 9.2, "snr_db": 25.0,
           "loudness_dbfs": -12.0}
    dh.append_result(path, row, {"rank": 3, "causes": []})
    dh.append_result(path, {**row, "file": "f2.webm", "true_rank": None}, None)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == list(dh.RESULT_COLS) and len(lines) == 3
    back = dh.read_results(path)
    assert back[0]["song_label"] == "A - T" and json.loads(back[0]["report_json"]) == {"rank": 3, "causes": []}
    assert back[1]["true_rank"] == "" and back[1]["report_json"] == ""


def test_format_report_is_plain_and_never_says_the_cause():
    report = {"no_pitch": False, "found": False, "rank": 4, "true": {"cost": 1.2}, "winner": {"label": "B - U", "cost": 0.9},
              "checks": [{"name": "voiced share", "value": "41%", "flag": True, "text": "only 41% is clear pitch."}],
              "causes": [{"text": "only 41% is clear pitch."}],
              "rescues": [{"name": "gap fill", "rank": 1, "effect": "better"}], "note": dh.NOTE}
    text = dh.format_report(report)
    assert "Most likely causes, ranked by evidence" in text and "rank 1 (better)" in text
    assert "the cause" not in text.lower()
    assert dh.format_report({"found": True, "rank": 1, "true": {"cost": 1}, "winner": {"label": "X", "cost": 1}}).count("\n") == 0


def test_recorder_keeps_the_take_and_writes_a_result_row(tmp_path):
    ref = tmp_path / "data" / "demo_private"
    ref.mkdir(parents=True)
    (ref / "manifest.json").write_text(json.dumps({"songs": [{"id": SID, "artist": "A", "title": "T"}]}), encoding="utf-8")
    calls = []

    def judge(audio, song_id):
        calls.append(song_id)
        return {"voiced_share": 0.5, "true_rank": 4, "winner_song": "L0002_0001", "winner_label": "B - U"}, {"rank": 4, "found": False}

    store = rh.Store(tmp_path / "data", judge=judge)
    row = store.save(SID, "chorus", "hum", "audio/webm", b"x")
    assert calls == [SID] and row["true_rank"] == 4 and row["report"] == {"rank": 4, "found": False}
    manifest = json.loads(store.manifest.read_text(encoding="utf-8").splitlines()[0])
    assert manifest["voiced_share"] == 0.5 and "report" not in manifest
    assert dh.read_results(store.results)[0]["winner_label"] == "B - U"

    def broken(audio, song_id):
        raise RuntimeError("no pitch decoder")

    store.judge = broken
    row = store.save(SID, "verse", "la", "audio/webm", b"y")
    assert row["judge_error"] == "no pitch decoder" and row["report"] is None
    assert (store.out / row["file"]).read_bytes() == b"y"
    assert len(dh.read_results(store.results)) == 1          # the failed take has no result row yet


def test_page_shows_the_verdict_with_text_only():
    page = rh.PAGE
    assert 'id="verdict"' in page and "Show diagnosis" in page and "function verdict(saved)" in page
    assert "innerHTML" not in page and "insertAdjacentHTML" not in page


@pytest.mark.skipif(not (ROOT / "data" / "demo_hums" / "manifest.jsonl").is_file()
                    or not (ROOT / "data" / "results" / "demo_eval_hums.json").is_file()
                    or not (ROOT / "data" / "demo_private" / "contours.npz").is_file(),
                    reason="needs the local own-voice takes and the demo reference set")
def test_diagnoser_reproduces_the_matcher_rank_for_an_existing_take():
    run = json.loads((ROOT / "data" / "results" / "demo_eval_hums.json").read_text(encoding="utf-8"))
    used, expected = run["used"][0], run["ranks"]["A"][0]
    bench = dh.Diagnoser()
    flat, report = bench.take((ROOT / "data" / "demo_hums" / used["file"]).read_bytes(), used["song"])
    assert flat["true_rank"] == expected
    assert report["found"] == (expected == 1)
    if expected > 1:
        assert len(report["checks"]) == 7 and len(report["rescues"]) == 4
