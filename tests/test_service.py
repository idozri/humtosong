import json
import logging
import shutil

import pytest

from humtosong.service import jsonlog
from humtosong.service.engine import FROZEN, Engine, ServiceError
from humtosong.service.settings import Settings


def test_settings_defaults_and_validation(monkeypatch):
    for k in ("HTS_CREPE_MODEL", "HTS_TOP_K", "HTS_MAX_AUDIO_SEC", "HTS_DATA_DIR", "HTS_REFERENCE_SET"):
        monkeypatch.delenv(k, raising=False)
    s = Settings.from_env()
    assert (s.crepe_model, s.top_k, s.max_audio_sec) == ("tiny", 5, 30.0)
    assert s.reference_set == s.data_dir / "reference_set.json"
    monkeypatch.setenv("HTS_DATA_DIR", "/x")
    assert Settings.from_env().reference_set.as_posix() == "/x/reference_set.json"
    monkeypatch.setenv("HTS_TOP_K", "many")
    with pytest.raises(SystemExit):
        Settings.from_env()
    monkeypatch.setenv("HTS_TOP_K", "5")
    monkeypatch.setenv("HTS_CREPE_MODEL", "huge")
    with pytest.raises(SystemExit):
        Settings.from_env()


def test_frozen_config_matches_the_frozen_tag():
    assert FROZEN["thr"] == 0.5 and FROZEN["min_run"] == 0
    assert FROZEN["shifts"] == tuple(float(x) for x in range(-4, 5))


def test_json_formatter_is_valid_json_with_fields_and_exception():
    rec = logging.LogRecord("hts", logging.ERROR, __file__, 1, "boom", None, None)
    rec.fields = {"request_id": "abc", "timings_ms": {"pitch": 1.5}}
    try:
        raise ValueError("bad")
    except ValueError:
        import sys
        rec.exc_info = sys.exc_info()
    d = json.loads(jsonlog.JsonFormatter().format(rec))
    assert d["event"] == "boom" and d["request_id"] == "abc" and d["timings_ms"]["pitch"] == 1.5
    assert d["error_type"] == "ValueError" and d["level"] == "ERROR" and d["ts"].endswith("Z")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_decode_rejects_garbage(monkeypatch):
    eng = Engine(Settings.from_env())
    with pytest.raises(ServiceError) as e:
        eng.decode(b"definitely not audio" * 50)
    assert e.value.status == 422 and e.value.code == "undecodable_audio"
