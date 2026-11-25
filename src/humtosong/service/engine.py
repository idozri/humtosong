"""Matching engine: frozen-v1 pipeline wrapped for serving.

Reuses the research code unchanged (pitch.extract, contour.*, dtw.match_all,
match.ref_classes); this module only decodes audio, loads references from
configurable paths, and formats results.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np

from .. import contour, pitch
from ..dtw import match_all
from ..match import BASE, FIX2, ref_classes
from .settings import Settings

# frozen-v1: base voicing (thr 0.5, min_run 0) + key search -4..+4 + subsequence DTW.
# Deliberately not configurable; identical to humtosong.final.CFG.
FROZEN = {**BASE, "shifts": FIX2["shifts"]}
TAG = "frozen-v1"


class ServiceError(Exception):
    """Expected, user-facing failure with an HTTP status and a stable code."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class Timings:
    queue_ms: float = 0.0
    decode_ms: float = 0.0
    pitch_ms: float = 0.0
    match_ms: float = 0.0   # contour construction + key-offset subsequence DTW


class Engine:
    def __init__(self, s: Settings):
        self.s = s
        self.lock = threading.Lock()  # torch and numba-parallel run one request at a time
        self.ready = False

    # ---- startup -----------------------------------------------------------------
    def load(self) -> dict:
        s = self.s
        if s.threads:
            import numba
            import torch
            numba.set_num_threads(s.threads)
            torch.set_num_threads(s.threads)
        t0 = time.perf_counter()
        if not s.reference_set.is_file():
            raise SystemExit(f"startup error: reference set not found: {s.reference_set}")
        ref = json.loads(s.reference_set.read_text())
        self.songs = sorted(ref)
        conts = []
        for song in self.songs:
            path = s.data_dir / ref[song]
            if not path.is_file():
                raise SystemExit(f"startup error: MIDI for {song} not found: {path}")
            conts.append(contour.midi_contour(path))
        self.flat = np.concatenate(conts).astype(np.float64)
        self.offsets = np.concatenate([[0], np.cumsum([len(c) for c in conts])]).astype(np.int64)
        self.cls = np.array(ref_classes(self.songs, conts))
        self.n_classes = int(self.cls.max()) + 1
        self.members = [[] for _ in range(self.n_classes)]
        for i, c in enumerate(self.cls):
            self.members[c].append(self.songs[i])
        self.shifts = np.asarray(FROZEN["shifts"], dtype=np.float64)
        t_refs = time.perf_counter() - t0
        # warm-up: numba JIT of match_all and the first torch/CREPE call
        t0 = time.perf_counter()
        tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(pitch.SR) / pitch.SR)).astype(np.float32)
        pitch.extract(tone, s.crepe_model)
        match_all(np.zeros(20), self.flat, self.offsets, self.shifts, True)
        t_warm = time.perf_counter() - t0
        self.ready = True
        return {"songs": len(self.songs), "classes": self.n_classes,
                "load_references_ms": round(t_refs * 1000), "warmup_ms": round(t_warm * 1000)}

    # ---- stages ------------------------------------------------------------------
    def decode(self, data: bytes) -> np.ndarray:
        """Any ffmpeg-readable container/codec (browser webm/opus, mp4, wav, ...) -> 16 kHz mono float32."""
        s = self.s
        cmd = [s.ffmpeg, "-nostdin", "-v", "error", "-i", "pipe:0", "-t", str(s.max_audio_sec + 1),
               "-vn", "-f", "f32le", "-ac", "1", "-ar", str(pitch.SR), "pipe:1"]
        try:
            p = subprocess.run(cmd, input=data, capture_output=True, timeout=s.decode_timeout_sec)
        except FileNotFoundError:
            raise RuntimeError(f"ffmpeg not found ({s.ffmpeg})")
        except subprocess.TimeoutExpired:
            raise ServiceError(422, "decode_timeout", "audio decoding timed out")
        if p.returncode != 0 or not p.stdout:
            raise ServiceError(422, "undecodable_audio",
                               "could not decode the audio: " + p.stderr.decode(errors="replace").strip()[-200:])
        wav = np.frombuffer(p.stdout, dtype=np.float32).copy()
        if len(wav) / pitch.SR > s.max_audio_sec:
            raise ServiceError(422, "audio_too_long", f"audio is longer than {s.max_audio_sec:g} s")
        return wav

    def match(self, wav: np.ndarray):
        """-> (top-k results, timings, info). Raises ServiceError if no pitch is found."""
        s, tm = self.s, Timings()
        t0 = time.perf_counter()
        with self.lock:
            tm.queue_ms = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            f0, per = pitch.extract(wav, s.crepe_model)
            tm.pitch_ms = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            q = contour.query_contour(f0, per, thr=FROZEN["thr"], min_run=FROZEN["min_run"]).astype(np.float64)
            if len(q) == 0:
                raise ServiceError(422, "no_pitch", "no voiced pitch detected: hum louder or closer to the microphone")
            cost = match_all(q, self.flat, self.offsets, self.shifts, True)
            tm.match_ms = (time.perf_counter() - t0) * 1000
        # class-level ranking (identical reference melodies are one answer), as in evaluation
        ccost = np.full(self.n_classes, np.inf)
        np.minimum.at(ccost, self.cls, cost)
        order = np.argsort(ccost, kind="stable")[: s.top_k]
        results = []
        for rank, c in enumerate(order, start=1):
            members = self.members[c]
            music, segment = members[0].split("_")
            results.append({
                "rank": rank,
                "song": members[0],
                "music_id": music,
                "segment_id": segment,
                "same_melody_as": members[1:],
                "cost": round(float(ccost[c]), 4),                 # mean semitone error per query frame; lower is better
                "score": round(1.0 / (1.0 + float(ccost[c])), 4),  # similarity in (0,1]; NOT a probability
                "title": None,                                      # HumTrans has no song titles
            })
        info = {"query_frames": int(len(q)), "query_sec": round(len(q) * contour.FRAME, 2)}
        return results, tm, info
