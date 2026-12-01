"""Feedback logic: voiced share and tip, quality indicators, confidence, alignment, and /match output and log."""
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from humtosong.dtw import subseq_cost
from humtosong.service import app as service_app
from humtosong.service import feedback
from humtosong.service.engine import Engine, ServiceError, Timings
from humtosong.service.settings import Settings


def test_voiced_share_counts_the_whole_recording():
    f0 = np.array([0, 220, 220, 220, 220, 220, 220, 220, 220, 220.0])
    per = np.array([.9, .9, .9, .9, .9, .9, .5, .1, .1, .1])   # frame 0 has no f0; 0.5 is not > 0.5
    assert feedback.voiced_share(f0, per) == pytest.approx(0.5)
    assert feedback.voiced_share(np.zeros(0), np.zeros(0)) == 0.0


@pytest.mark.parametrize("share, tipped", [(0.0, True), (0.649, True), (0.65, False), (1.0, False)])
def test_tip_only_below_65_percent(share, tipped):
    assert feedback.voicing_tip(share) == (feedback.TIP if tipped else None)


# ---- confidence ---------------------------------------------------------------------------
@pytest.mark.parametrize("margin, sure", [(0.0, False), (0.0999, False), (0.10, True), (0.5, True)])
def test_confidence_threshold(margin, sure):
    c = feedback.confidence(1.0, 1.0 + margin)
    assert c["sure"] is sure and c["margin"] == pytest.approx(margin, abs=1e-4)
    assert c["message"] == (None if sure else feedback.NOT_SURE)


def test_confidence_without_a_second_match_is_not_sure():
    assert feedback.confidence(1.0, None) == {"margin": None, "sure": False, "message": feedback.NOT_SURE}


def test_not_sure_message_text():
    assert feedback.confidence(1.0, 1.01)["message"] == "Not sure - try again"


# ---- alignment ----------------------------------------------------------------------------
@pytest.fixture
def ref():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.normal(size=400))
    return x - np.median(x)


def test_subseq_align_agrees_with_the_matcher_cost(ref):
    rng = np.random.default_rng(4)
    for _ in range(5):
        q = rng.normal(size=60)
        cost, a, b = feedback.subseq_align(q, ref)
        assert cost == pytest.approx(subseq_cost(q, ref), rel=1e-9)
        assert 0 <= a < b <= len(ref)


def test_best_alignment_finds_the_stretch_and_key_shift(ref):
    shifts = np.arange(-4.0, 5.0)
    q = ref[120:200] - 2.0                      # the hum is sung 2 semitones low
    al = feedback.best_alignment(q, ref, shifts, include_reference=False)
    assert al["key_shift"] == 2.0
    assert al["reference_span_sec"] == [120 * 0.05, 200 * 0.05]
    assert al["reference"] is None
    assert len(al["query"]) == 80


def test_reference_contour_only_when_allowed(ref):
    al = feedback.best_alignment(ref[10:50], ref, np.array([0.0]), include_reference=True)
    assert al["reference"] == [round(float(x), 2) for x in ref[10:50]]


# ---- quality ------------------------------------------------------------------------------
def test_quality_levels_on_a_synthetic_take():
    sr = 16000
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 220 * t)                       # 1 s sung, rms 0.354 -> -9.0 dBFS
    hiss = 0.01 * np.random.default_rng(0).uniform(-1, 1, sr)      # 1 s background, rms ~0.0058 -> -44.7 dBFS
    wav = np.concatenate([tone, hiss]).astype(np.float32)
    f0 = np.full(200, 220.0)
    per = np.concatenate([np.full(100, 0.9), np.full(100, 0.1)])
    q = feedback.quality(wav, f0, per)
    assert q["duration_sec"] == 2.0 and q["voiced_share"] == 0.5 and q["voiced_sec"] == 1.0
    assert q["noise_dbfs"] == pytest.approx(-44.7, abs=1.0)
    assert q["loudness_dbfs"] == pytest.approx(-9.0, abs=0.5)     # the sung half, not the pauses
    assert q["snr_db"] == pytest.approx(q["loudness_dbfs"] - q["noise_dbfs"], abs=0.1)


def test_quality_of_an_empty_take_has_no_levels():
    q = feedback.quality(np.zeros(0, dtype=np.float32), np.zeros(0), np.zeros(0))
    assert q["loudness_dbfs"] is None and q["noise_dbfs"] is None and q["snr_db"] is None


# ---- /match -------------------------------------------------------------------------------
def _info(share, costs):
    c1, c2 = costs
    return {"query_sec": 8.0, "query_frames": 160, "voiced_share": share,
            "quality": {"duration_sec": 10.0, "voiced_share": share, "voiced_sec": 8.0,
                        "loudness_dbfs": -20.0, "noise_dbfs": -50.0, "snr_db": 30.0},
            "confidence": feedback.confidence(c1, c2),
            "alignment": {"frame_sec": 0.05, "key_shift": 0.0, "query": [0.0, 1.0], "reference": None,
                          "reference_span_sec": [0.0, 0.1]}}


@pytest.fixture
def served(monkeypatch):
    """The real app with decoding and matching replaced (no models or references)."""
    outcome = {"share": 0.9, "costs": (0.5, 0.9)}

    def fake_match(self, wav):
        if "error" in outcome:
            raise outcome["error"]
        results = [{"song": "s", "cost": 0.5}, {"song": "t", "cost": 0.9}]
        return results, Timings(), _info(outcome["share"], outcome["costs"])

    monkeypatch.setattr(Engine, "decode", lambda self, data: np.zeros(160000, dtype=np.float32))
    monkeypatch.setattr(Engine, "match", fake_match)
    logged = []

    class Capture(logging.Handler):
        def emit(self, record):
            logged.append({"event": record.getMessage(), **getattr(record, "fields", {})})

    client = TestClient(service_app.create_app(Settings.from_env()))   # no `with`: lifespan not run
    handler = Capture()
    logging.getLogger("hts").addHandler(handler)
    yield client, outcome, logged
    logging.getLogger("hts").removeHandler(handler)


@pytest.mark.parametrize("share, tip", [(0.4, feedback.TIP), (0.9, None)])
def test_match_answers_and_logs_the_share(served, share, tip):
    client, outcome, logged = served
    outcome["share"] = share
    r = client.post("/match", files={"audio": ("hum.webm", b"x")})
    body = r.json()
    assert r.status_code == 200 and body["results"] and (body["voiced_share"], body["tip"]) == (share, tip)
    shares = {e["event"]: e.get("voiced_share") for e in logged}
    assert (shares["match"], shares["request"]) == (share, share)


def test_small_margin_is_not_sure_but_still_lists_results(served):
    client, outcome, _ = served
    outcome["costs"] = (0.5, 0.55)
    body = client.post("/match", files={"audio": ("hum.webm", b"x")}).json()
    assert body["confidence"]["sure"] is False and body["confidence"]["message"] == feedback.NOT_SURE
    assert len(body["results"]) == 2


def test_quality_and_confidence_are_logged_per_request(served):
    client, outcome, logged = served
    outcome["costs"] = (0.5, 0.9)
    client.post("/match", files={"audio": ("hum.webm", b"x")})
    match = next(e for e in logged if e["event"] == "match")
    assert match["quality"]["loudness_dbfs"] == -20.0 and match["quality"]["noise_dbfs"] == -50.0
    assert match["sure"] is True and match["margin"] == pytest.approx(0.4)


def test_reference_melody_is_not_in_the_response_by_default(served):
    client, _, _ = served
    body = client.post("/match", files={"audio": ("hum.webm", b"x")}).json()
    assert body["alignment"]["reference"] is None


def test_no_pitch_rejection_still_logs_the_share(served):
    client, outcome, logged = served
    outcome["error"] = ServiceError(422, "no_pitch", "no voiced pitch", voiced_share=0.01)
    assert client.post("/match", files={"audio": ("hum.webm", b"x")}).status_code == 422
    assert next(e for e in logged if e["event"] == "request")["voiced_share"] == 0.01
