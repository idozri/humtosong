"""Matching engine: frozen-v1 pipeline wrapped for serving.

Reuses the research code unchanged (pitch.extract, contour.*, dtw.match_all,
match.ref_classes); this module only decodes audio, loads references from
a reference-set directory (contours + manifest, no MIDI), and formats results.
"""
from __future__ import annotations

import subprocess
import threading
import time
from dataclasses import dataclass

import numpy as np

from .. import contour, pitch
from ..dtw import match_all
from ..match import BASE, FIX2
from . import feedback, refset
from .settings import Settings

# frozen-v1: base voicing (thr 0.5, min_run 0) + key search -4..+4 + subsequence DTW.
# Deliberately not configurable; identical to humtosong.final.CFG.
FROZEN = {**BASE, "shifts": FIX2["shifts"]}
TAG = "frozen-v1"


class ServiceError(Exception):
    """Expected, user-facing failure with an HTTP status and a stable code."""

    def __init__(self, status: int, code: str, message: str, voiced_share: float | None = None):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.voiced_share = voiced_share   # set when pitch was extracted before the failure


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
        try:
            self.ref = refset.load(s.reference_dir)
        except (refset.RefSetError, OSError, ValueError, KeyError) as e:
            raise SystemExit(f"startup error: reference set {s.reference_dir}: {e}")
        self.flat, self.offsets = self.ref.flat, self.ref.offsets
        self.n_classes = self.ref.n_classes
        self.shifts = np.asarray(FROZEN["shifts"], dtype=np.float64)
        t_refs = time.perf_counter() - t0
        # warm-up: numba JIT of match_all and the first torch/CREPE call
        t0 = time.perf_counter()
        tone = (0.3 * np.sin(2 * np.pi * 220 * np.arange(pitch.SR) / pitch.SR)).astype(np.float32)
        pitch.extract(tone, s.crepe_model)
        match_all(np.zeros(20), self.flat, self.offsets, self.shifts, True)
        feedback.subseq_align(np.zeros(3), np.zeros(5))
        t_warm = time.perf_counter() - t0
        self.ready = True
        return {"songs": len(self.ref.songs), "classes": self.n_classes,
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
            share = round(feedback.voiced_share(f0, per), 3)
            qual = feedback.quality(wav, f0, per)
            t0 = time.perf_counter()
            q = contour.query_contour(f0, per, thr=FROZEN["thr"], min_run=FROZEN["min_run"]).astype(np.float64)
            if len(q) == 0:
                raise ServiceError(422, "no_pitch", "no voiced pitch detected: hum louder or closer to the microphone",
                                   voiced_share=share)
            cost = match_all(q, self.flat, self.offsets, self.shifts, True)
            tm.match_ms = (time.perf_counter() - t0) * 1000
        # class-level ranking (identical reference melodies are one answer), as in evaluation
        ccost = np.full(self.n_classes, np.inf)
        np.minimum.at(ccost, self.ref.cls, cost)
        results = refset.result_rows(self.ref, ccost, s.top_k)
        order = np.argsort(ccost, kind="stable")
        conf = feedback.confidence(ccost[order[0]], ccost[order[1]] if len(order) > 1 else None)
        ref_idx = self.ref.members[int(order[0])][0]   # the top class's first member (as result_rows shows)
        ref = self.flat[self.offsets[ref_idx]:self.offsets[ref_idx + 1]]
        align = feedback.best_alignment(q, ref, self.shifts, s.show_reference_contour)
        info = {"query_frames": int(len(q)), "query_sec": round(len(q) * contour.FRAME, 2), "voiced_share": share,
                "quality": qual, "confidence": conf, "alignment": align}
        return results, tm, info
