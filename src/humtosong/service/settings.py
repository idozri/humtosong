"""Service configuration from environment variables (prefix HTS_).

Only deployment knobs live here. The matching configuration itself (CREPE-tiny
voicing, key search -4..+4, subsequence DTW) is the frozen-v1 config and is NOT
configurable: see engine.FROZEN.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..paths import DATA


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"config error: {name}={raw!r} is not an integer")


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(f"config error: {name}={raw!r} is not a number")


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    reference_set: Path          # JSON {song_id: midi path relative to data_dir}
    crepe_model: str             # tiny | full
    top_k: int
    max_audio_sec: float         # longer uploads are rejected
    warn_below_sec: float        # shorter hums get an accuracy warning
    max_upload_mb: int
    decode_timeout_sec: float
    ffmpeg: str
    threads: int                 # 0 = library default
    log_level: str
    git_sha: str

    @staticmethod
    def from_env() -> "Settings":
        data_dir = Path(os.environ.get("HTS_DATA_DIR") or DATA)
        s = Settings(
            data_dir=data_dir,
            reference_set=Path(os.environ.get("HTS_REFERENCE_SET") or data_dir / "reference_set.json"),
            crepe_model=os.environ.get("HTS_CREPE_MODEL", "tiny"),
            top_k=_int("HTS_TOP_K", 5),
            max_audio_sec=_float("HTS_MAX_AUDIO_SEC", 30.0),
            warn_below_sec=_float("HTS_WARN_BELOW_SEC", 5.0),
            max_upload_mb=_int("HTS_MAX_UPLOAD_MB", 10),
            decode_timeout_sec=_float("HTS_DECODE_TIMEOUT_SEC", 20.0),
            ffmpeg=os.environ.get("HTS_FFMPEG", "ffmpeg"),
            threads=_int("HTS_THREADS", 0),
            log_level=os.environ.get("HTS_LOG_LEVEL", "INFO").upper(),
            git_sha=os.environ.get("HTS_GIT_SHA", "dev"),
        )
        if s.crepe_model not in ("tiny", "full"):
            raise SystemExit(f"config error: HTS_CREPE_MODEL must be tiny or full, got {s.crepe_model!r}")
        if s.top_k < 1:
            raise SystemExit("config error: HTS_TOP_K must be >= 1")
        return s
