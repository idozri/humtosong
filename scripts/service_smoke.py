"""HTTP smoke test + latency report for the demo service (VALID wavs only).

Usage:  python scripts/service_smoke.py [--url http://127.0.0.1:8000] [--per-person 3]

Sends, for 3 VALID queries per person, (a) the original wav and (b) a browser-like
webm/opus recording (first 10 s, streamed webm made with ffmpeg), through POST /match.
Reports end-to-end client latency, server stage timings, a tiny accuracy sanity check
(n is small: this is a smoke test, NOT a benchmark) and agreement with the offline
frozen-v1 run. Also exercises the error paths. Never reads TEST.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
WAV_DIR = ROOT / "data" / "humtrans" / "wav" / "wav_data_sync_with_midi"
OFFLINE = ROOT / "data" / "results" / "VALID_crops_fix2_subseq_0_s0.json"  # frozen config, full query


def to_webm(wav: Path, seconds: float = 10.0) -> bytes:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(wav), "-t", str(seconds), "-ac", "1", "-ar", "48000",
           "-c:a", "libopus", "-b:a", "32k", "-f", "webm", "pipe:1"]
    return subprocess.run(cmd, capture_output=True, check=True).stdout


def pct(x, q):
    return float(np.percentile(x, q))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--per-person", type=int, default=3)
    a = ap.parse_args()

    keys = json.loads((ROOT / "data/humtrans/train_valid_test_keys.json").read_text())["VALID"]  # VALID only
    by_person: dict[str, list[str]] = {}
    for s in keys:
        by_person.setdefault(s.split("_")[0], []).append(s)
    stems = []
    for p, v in sorted(by_person.items()):
        idx = np.linspace(0, len(v) - 1, a.per_person).round().astype(int)
        stems += [v[i] for i in sorted(set(idx))]
    offline = {r["stem"]: r for r in json.loads(OFFLINE.read_text())} if OFFLINE.exists() else {}

    print(requests.get(a.url + "/health", timeout=10).json())
    rows = []
    for fmt in ("wav", "webm"):
        for i, stem in enumerate(stems):
            path = WAV_DIR / f"{stem}.wav"
            data = path.read_bytes() if fmt == "wav" else to_webm(path)
            truth = "_".join(stem.split("_")[1:3])
            t0 = time.perf_counter()
            r = requests.post(a.url + "/match", files={"audio": (f"{stem}.{fmt}", data)}, timeout=120,
                              headers={"X-Request-ID": f"smoke-{fmt}-{i}"})
            e2e = (time.perf_counter() - t0) * 1000
            j = r.json()
            assert r.status_code == 200, (stem, fmt, r.status_code, j)
            assert j["request_id"] == f"smoke-{fmt}-{i}" == r.headers["X-Request-ID"]
            res = j["results"]
            hit = [truth in [x["song"]] + x["same_melody_as"] for x in res]
            rows.append({"fmt": fmt, "stem": stem, "bytes": len(data), "e2e": e2e, "t": j["timings_ms"],
                         "top1": hit[0], "top5": any(hit), "song": res[0]["song"],
                         "audio_sec": j["audio_sec"], "first": (fmt == "wav" and i == 0)})

    print(f"\n{len(stems)} VALID queries x 2 formats = {len(rows)} requests")
    print("fmt   n   e2e ms p50 / p95 / max | decode / pitch / match / total (server p50 ms) | upload KB p50")
    for fmt in ("wav", "webm"):
        rr = [r for r in rows if r["fmt"] == fmt]
        e = [r["e2e"] for r in rr]
        st = {k: np.median([r["t"][k] for r in rr]) for k in ("decode", "pitch", "match", "total")}
        print(f"{fmt:5s} {len(rr):2d}  {pct(e,50):6.0f} / {pct(e,95):6.0f} / {max(e):6.0f} | "
              f"{st['decode']:5.0f} / {st['pitch']:5.0f} / {st['match']:5.0f} / {st['total']:5.0f} | "
              f"{np.median([r['bytes'] for r in rr])/1024:6.0f}")
    print("first request after startup (wav):", f"{rows[0]['e2e']:.0f} ms")
    print("\nsanity accuracy (smoke test only, n per row is small)")
    for fmt in ("wav", "webm"):
        rr = [r for r in rows if r["fmt"] == fmt]
        print(f"  {fmt:5s} top-1 {sum(r['top1'] for r in rr)}/{len(rr)}, truth in top-5 {sum(r['top5'] for r in rr)}/{len(rr)}")
    if offline:
        wav_rows = [r for r in rows if r["fmt"] == "wav"]
        same = sum(r["song"] == offline[r["stem"]]["top1"] or
                   (offline[r["stem"]]["top1_class"] == offline[r["stem"]]["truth_class"] and r["top1"])
                   for r in wav_rows)
        off_ok = sum(offline[r["stem"]]["rank_class"] == 1 for r in wav_rows)
        print(f"  offline frozen-v1 (scipy resampling) on the same {len(wav_rows)} queries: top-1 {off_ok}/{len(wav_rows)}; "
              f"HTTP wav and offline agree on the Top-1 answer for {same}/{len(wav_rows)}")

    print("\nerror paths")
    def post(label, **kw):
        r = requests.post(a.url + "/match", timeout=60, **kw)
        j = r.json()
        print(f"  {label:28s} -> {r.status_code} {j.get('error', {}).get('code')}  rid={r.headers.get('X-Request-ID')}")
    post("missing 'audio' field", data={"x": "1"})
    post("empty file", files={"audio": ("e.wav", b"")})
    post("garbage bytes", files={"audio": ("g.webm", b"not audio at all" * 100)})
    sil = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
                          "-t", "8", "-f", "wav", "pipe:1"], capture_output=True, check=True).stdout
    post("8 s of silence", files={"audio": ("s.wav", sil)})
    long_ = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "sine=f=220:r=16000",
                            "-t", "40", "-f", "wav", "pipe:1"], capture_output=True, check=True).stdout
    post("40 s tone (too long)", files={"audio": ("l.wav", long_)})
    post("oversize upload (11 MB)", files={"audio": ("big.wav", b"\0" * (11 * 1024 * 1024))})
    return 0


if __name__ == "__main__":
    sys.exit(main())
