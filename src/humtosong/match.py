"""Matcher: CREPE contour -> DTW (or subsequence DTW) vs reference MIDI contours.

Core API: rank_queries(...) -> one row per query with the truth's rank at song level
(raw, ties by song order) and at class level (identical reference melodies merged).
CLI:  python -m humtosong.match VALID [--fix1] [--fix2] [--subseq] [--crop 8]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import contour, eval as ev, pitch
from .dtw import match_all
from .paths import DATA
from .reference import parse_id

# the two proposed fixes (RESULTS.md 2026-11-23 error analysis); no other knobs
FIX1 = dict(thr=0.7, min_run=10)  # stricter voicing + drop voiced runs < 100 ms
FIX2 = dict(shifts=tuple(float(s) for s in range(-4, 5)))  # key-offset search, +-4 semitones
BASE = dict(thr=contour.VOICED_PERIODICITY, min_run=0, shifts=(0.0,))


def load_references():
    ref = json.loads((DATA / "reference_set.json").read_text())
    songs = sorted(ref)
    conts = [contour.midi_contour(DATA / ref[s]) for s in songs]
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in conts])]).astype(np.int64)
    return songs, np.concatenate(conts).astype(np.float64), offsets, conts


def ref_classes(songs, conts) -> list[int]:
    """Class id per song: songs whose contours are exactly equal (rounded to 1e-3
    semitone) share a class, so indistinguishable references are one answer."""
    ids: dict = {}
    return [ids.setdefault((len(c), np.round(c, 3).tobytes()), len(ids)) for c in conts]


def crop_window(f0, per, length_s, u):
    """Window of length_s inside the voiced span (periodicity > 0.5), start chosen by
    u in [0,1). Spans not longer than the window are returned whole (second value False)."""
    v = np.flatnonzero((per > 0.5) & (f0 > 0))
    if len(v) == 0:
        return f0, per, False
    lo, hi, L = v[0], v[-1] + 1, int(round(length_s / 0.01))
    if hi - lo <= L:
        return f0[lo:hi], per[lo:hi], False
    s = lo + int(u * (hi - lo - L + 1))
    return f0[s:s + L], per[s:s + L], True


def rank_queries(stems, refs, *, model="tiny", thr=0.5, min_run=0, shifts=(0.0,),
                 subseq=False, crop=None, seed=0):
    songs, flat, offsets, conts = refs
    cls = np.array(ref_classes(songs, conts))
    sidx = {s: i for i, s in enumerate(songs)}
    shifts = np.asarray(shifts, dtype=np.float64)
    rng = np.random.default_rng(seed * 1000 + int(crop or 0))
    rows = []
    for stem in stems:
        f0, per = pitch.load_pitch(stem, model)
        u = rng.random()  # always drawn, so windows are identical across configs
        cropped = False
        if crop:
            f0, per, cropped = crop_window(f0, per, crop, u)
        q = contour.query_contour(f0, per, thr=thr, min_run=min_run).astype(np.float64)
        truth = parse_id(stem).song
        t = sidx[truth]
        row = {"stem": stem, "truth": truth, "truth_class": int(cls[t]), "cropped": cropped,
               "qlen_s": len(q) * contour.FRAME}
        if len(q) == 0:
            row.update(rank_song=None, rank_class=None, top1=None, top1_class=None)
        else:
            cost = match_all(q, flat, offsets, shifts, subseq)
            ct = cost[t]
            # song level: stable order, ties go to the earlier song (as the original eval did)
            row["rank_song"] = int((cost < ct).sum() + (cost[:t] == ct).sum()) + 1
            ccost: dict = {}
            for c, v in zip(cls, cost):
                ccost[c] = min(ccost.get(c, np.inf), v)
            row["rank_class"] = int(1 + sum(v < ccost[cls[t]] for v in ccost.values()))
            top = int(np.argmin(cost))
            row["top1"], row["top1_class"] = songs[top], int(cls[top])
            row["truth_cost"] = float(ct)
        rows.append(row)
    return rows


def summarize(rows, key="rank_class"):
    ranks = [r[key] for r in rows]
    groups = [r["truth_class"] if key == "rank_class" else r["truth"] for r in rows]
    return ev.metrics_from_ranks(ranks), ev.bootstrap_ranks(ranks, groups), ranks, groups


def fmt(m, ci):
    return " | ".join(f"{k} {m[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
                      for k in ("top1", "top5", "top10", "mrr"))


def sibling_stats(rows):
    wrong = [r for r in rows if r["rank_class"] and r["rank_class"] > 1]
    sib = sum(r["top1"].split("_")[0] == r["truth"].split("_")[0] for r in wrong)
    return len(wrong), sib


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["VALID"])  # TEST intentionally not selectable here
    ap.add_argument("--model", default="tiny")
    ap.add_argument("--fix1", action="store_true")
    ap.add_argument("--fix2", action="store_true")
    ap.add_argument("--subseq", action="store_true")
    ap.add_argument("--crop", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = dict(BASE)
    if a.fix1:
        cfg.update(FIX1)
    if a.fix2:
        cfg["shifts"] = FIX2["shifts"]
    rows = rank_queries(pitch.split_stems(a.split), load_references(), model=a.model,
                        subseq=a.subseq, crop=a.crop, seed=a.seed, **cfg)
    for key in ("rank_song", "rank_class"):
        m, ci, _, _ = summarize(rows, key)
        print(f"{key:10s} n={m['n']}: {fmt(m, ci)}")
    n_wrong, sib = sibling_stats(rows)
    print(f"class-level top-1 errors {n_wrong}; other segment of same music ID: {sib}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
