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


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    if raw not in ("0", "1"):
        raise SystemExit(f"config error: {name}={raw!r} must be 0 or 1")
    return raw == "1"


@dataclass(frozen=True)
class Settings:
    reference_dir: Path          # read-only dir with manifest.json + contours.npz (see refset.py)
    crepe_model: str             # tiny | full
    top_k: int
    max_audio_sec: float         # longer uploads are rejected
    warn_below_sec: float        # shorter hums get an accuracy warning
    show_reference_contour: bool # HTS_SHOW_REFERENCE_CONTOUR. Default off. 1 = /match also returns the
                                 # reference melody stretch for the overlay plot. For the LOCAL PRIVATE DEMO
                                 # ONLY: reference melodies are private data and must not be served publicly.
    max_upload_mb: int
    decode_timeout_sec: float
    ffmpeg: str
    threads: int                 # 0 = library default
    log_level: str
    git_sha: str

    @staticmethod
    def from_env() -> "Settings":
        s = Settings(
            reference_dir=Path(os.environ.get("HTS_REFERENCE_DIR") or DATA / "refset"),
            crepe_model=os.environ.get("HTS_CREPE_MODEL", "tiny"),
            top_k=_int("HTS_TOP_K", 5),
            max_audio_sec=_float("HTS_MAX_AUDIO_SEC", 30.0),
            warn_below_sec=_float("HTS_WARN_BELOW_SEC", 5.0),
            show_reference_contour=_flag("HTS_SHOW_REFERENCE_CONTOUR", False),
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
