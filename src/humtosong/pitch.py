"""CREPE pitch extraction with an on-disk cache.

Usage:  python -m humtosong.pitch VALID [TEST] [--model full|tiny] [--limit N]

Raw CREPE output (f0 in Hz + periodicity, 10 ms hop) is cached per wav in
data/pitch/<model>/<stem>.npz, so voicing thresholds can be tuned later
without re-running CREPE. Cached files are skipped, so reruns are free.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np

from .paths import DATA, HUMTRANS

SR = 16000
HOP = 160  # 10 ms at 16 kHz
FMIN, FMAX = 50.0, 1000.0
PITCH_DIR = DATA / "pitch"
WAV_DIR = HUMTRANS / "wav" / "wav_data_sync_with_midi"


def load_audio(path: Path) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(SR, sr)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def cache_path(stem: str, model: str) -> Path:
    return PITCH_DIR / model / f"{stem}.npz"


def extract(wav: np.ndarray, model: str = "full", device: str = "cpu"):
    """Return (f0_hz, periodicity), one value per 10 ms frame."""
    import torch
    import torchcrepe

    audio = torch.from_numpy(wav)[None]
    f0, per = torchcrepe.predict(
        audio, SR, HOP, FMIN, FMAX, model,
        batch_size=512, device=device, return_periodicity=True,
    )
    # Mask unvoiced frames with the periodicity-based median/threshold filters
    # from torchcrepe; keep the raw periodicity so we can re-threshold later.
    return f0[0].numpy(), per[0].numpy()


def load_pitch(stem: str, model: str = "full"):
    z = np.load(cache_path(stem, model))
    return z["f0"], z["periodicity"]


def extract_cached(stem: str, model: str = "full") -> tuple[float, bool]:
    """Ensure the cache has stem. Returns (seconds spent, was_cached)."""
    out = cache_path(stem, model)
    if out.exists():
        return 0.0, True
    out.parent.mkdir(parents=True, exist_ok=True)
    wav = load_audio(WAV_DIR / f"{stem}.wav")
    t0 = time.perf_counter()
    f0, per = extract(wav, model)
    dt = time.perf_counter() - t0
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez_compressed(tmp, f0=f0.astype(np.float32), periodicity=per.astype(np.float32),
                        audio_sec=np.float32(len(wav) / SR), crepe_sec=np.float32(dt))
    tmp.replace(out)
    return dt, False


def split_stems(split: str) -> list[str]:
    keys = json.loads((HUMTRANS / "train_valid_test_keys.json").read_text())
    return keys[split]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+", choices=["VALID", "TEST"])  # TRAIN deliberately not allowed
    ap.add_argument("--model", default="full", choices=["full", "tiny"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args(argv)
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    from tqdm import tqdm

    for split in args.splits:
        stems = split_stems(split)[: args.limit]
        cached = 0
        for s in tqdm(stems, desc=f"{split} CREPE-{args.model}"):
            cached += extract_cached(s, args.model)[1]
        # Timing comes from the cache, so it is reported even on a free rerun.
        z = [np.load(cache_path(s, args.model)) for s in stems]
        times = np.array([float(x["crepe_sec"]) for x in z])
        audio = np.array([float(x["audio_sec"]) for x in z])
        print(f"{split}: {len(stems)} files ({cached} were already cached this run); "
              f"{times.mean():.2f} s/file CREPE-only (median {np.median(times):.2f}), "
              f"mean audio {audio.mean():.1f} s, real-time factor {times.sum()/audio.sum():.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
