"""Baseline matcher: CREPE contour -> DTW vs the reference MIDI contours.

Usage:  python -m humtosong.match VALID [--model full] [--limit N]
Writes data/results/<split>_<model>.json (per-query ranking) and prints metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from . import contour, eval as ev, pitch
from .paths import DATA
from .reference import parse_id


def load_references():
    ref = json.loads((DATA / "reference_set.json").read_text())
    songs = sorted(ref)
    conts = [contour.midi_contour(DATA / ref[s]) for s in songs]
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in conts])]).astype(np.int64)
    return songs, np.concatenate(conts).astype(np.float64), offsets, conts


def main(argv: list[str] | None = None) -> int:
    from .dtw import dtw_to_all

    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["VALID", "TEST"])
    ap.add_argument("--model", default="full")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--thr", type=float, default=contour.VOICED_PERIODICITY)
    ap.add_argument("--tag", default="baseline")
    args = ap.parse_args(argv)

    songs, flat, offsets, conts = load_references()
    lens = np.array([len(c) for c in conts]) * contour.FRAME
    print(f"{len(songs)} reference songs; contour length {lens.min():.1f}-{lens.max():.1f} s "
          f"(median {np.median(lens):.1f})")
    stems = pitch.split_stems(args.split)[: args.limit]
    dtw_to_all(np.zeros(5), flat, offsets)  # JIT warm-up

    rows, empty, t_dtw = [], 0, []
    for s in stems:
        f0, per = pitch.load_pitch(s, args.model)
        q = contour.query_contour(f0, per, thr=args.thr).astype(np.float64)
        truth = parse_id(s).song
        if len(q) == 0:
            empty += 1
            rows.append({"stem": s, "truth": truth, "ranking": []})
            continue
        t0 = time.perf_counter()
        cost = dtw_to_all(q, flat, offsets)
        t_dtw.append(time.perf_counter() - t0)
        order = np.argsort(cost, kind="stable")
        rows.append({"stem": s, "truth": truth, "ranking": [songs[i] for i in order],
                     "best_cost": float(cost[order[0]]), "truth_cost": float(cost[songs.index(truth)])})
    out = DATA / "results"
    out.mkdir(exist_ok=True)
    (out / f"{args.split}_{args.model}_{args.tag}.json").write_text(json.dumps(rows))

    truths = [r["truth"] for r in rows]
    rankings = [r["ranking"] for r in rows]
    m = ev.evaluate(rankings, truths)
    ci = ev.bootstrap_by_group(rankings, truths)
    print(f"{args.split} {ev.format_results(m)}  (empty contours: {empty})")
    for k, (lo, hi) in ci.items():
        print(f"  {k}: {m[k]:.3f}  95% CI over songs [{lo:.3f}, {hi:.3f}]")
    n_songs = len(set(truths))
    print(f"  songs: {n_songs}; DTW {np.mean(t_dtw):.2f} s/query vs {len(songs)} refs")

    # Error analysis: is the wrong top-1 the sibling segment of the same music ID?
    wrong = [r for r in rows if r["ranking"] and r["ranking"][0] != r["truth"]]
    sib = sum(r["ranking"][0].split("_")[0] == r["truth"].split("_")[0] for r in wrong)
    music_ok = sum(bool(r["ranking"]) and r["ranking"][0].split("_")[0] == r["truth"].split("_")[0]
                   for r in rows)
    print(f"  top-1 errors: {len(wrong)}; of those, other segment of same music ID: {sib} "
          f"({sib / max(len(wrong), 1):.1%}); chance would be {1/(len(songs)-1):.2%}")
    print(f"  music-level Top-1 (either segment counts): {music_ok / len(rows):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
