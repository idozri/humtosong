"""Key-independent, silence-trimmed relative contours for queries and reference MIDI.

Both sides become a 1-D array of semitone offsets from the melody's own median
pitch, sampled every FRAME seconds. Absolute key (and octave) therefore drops out.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FRAME = 0.05          # contour step in seconds (20 Hz)
VOICED_PERIODICITY = 0.5
MIN_VOICED_FRAMES = 10  # at 10 ms: need >= 0.1 s of voiced pitch


def drop_short_runs(mask: np.ndarray, min_run: int) -> np.ndarray:
    """Set to False every run of True shorter than min_run frames."""
    if min_run <= 1 or not mask.any():
        return mask
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    out = mask.copy()
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if b - a < min_run:
            out[a:b] = False
    return out


def query_contour(f0: np.ndarray, per: np.ndarray, hop_sec: float = 0.01,
                  thr: float = VOICED_PERIODICITY, frame: float = FRAME,
                  min_run: int = 0) -> np.ndarray:
    """CREPE output -> relative contour in semitones (median-centred).

    Steps: voiced = periodicity>thr and f0>0 (voiced runs shorter than min_run
    frames are dropped when min_run>0); trim leading/trailing unvoiced;
    fill internal gaps by holding the last voiced pitch; median-filter 5 frames
    to kill octave/glitch spikes; average to `frame` seconds; subtract median.
    """
    voiced = drop_short_runs((per > thr) & (f0 > 0), min_run)
    idx = np.flatnonzero(voiced)
    if len(idx) < MIN_VOICED_FRAMES:
        return np.zeros(0, dtype=np.float32)
    semi = np.zeros(len(f0))
    semi[voiced] = 69 + 12 * np.log2(f0[voiced] / 440.0)
    lo, hi = idx[0], idx[-1] + 1
    semi, voiced = semi[lo:hi], voiced[lo:hi]
    # hold last voiced pitch through gaps
    last = np.maximum.accumulate(np.where(voiced, np.arange(len(semi)), 0))
    semi = semi[last]
    # 5-frame running median
    pad = np.pad(semi, 2, mode="edge")
    semi = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    step = max(1, round(frame / hop_sec))
    n = len(semi) // step
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    out = semi[: n * step].reshape(n, step).mean(axis=1)
    return (out - np.median(out)).astype(np.float32)


def midi_contour(path: Path, frame: float = FRAME) -> np.ndarray:
    """Reference MIDI -> relative contour: hold each note's pitch until the next
    note starts; start at the first onset and end at the last note-off (rests
    in the middle are filled by holding, mirroring the query side)."""
    import mido

    t, active, notes = 0.0, {}, []  # notes: (start, end, pitch)
    for msg in mido.MidiFile(path):  # iterating yields delta time in seconds
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = t
        elif msg.type in ("note_off", "note_on") and msg.note in active:
            notes.append((active.pop(msg.note), t, msg.note))
    notes.sort()
    if not notes:
        return np.zeros(0, dtype=np.float32)
    start, end = notes[0][0], max(n[1] for n in notes)
    grid = np.arange(start, end, frame)
    onsets = np.array([n[0] for n in notes])
    pitches = np.array([n[2] for n in notes], dtype=float)
    out = pitches[np.clip(np.searchsorted(onsets, grid, side="right") - 1, 0, None)]
    return (out - np.median(out)).astype(np.float32)
