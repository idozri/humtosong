"""VALID error analysis for the baseline (diagnostic only; changes no pipeline code).

Usage:  python -m humtosong.errors [--model tiny]      (VALID only; TEST is refused)

1. Breaks Top-1 failures down by person, song, query length.
2. Tags each failure with cheap signal features (octave jumps, unvoiced gaps,
   tempo ratio, low periodicity).
3. "Rescue" diagnostics: re-ranks ONLY the failures under one change at a time
   (octave folding, length-normalised DTW, key-offset search, voicing threshold)
   and counts how many reach rank 1. This is an upper bound on the gain: it does
   not measure the damage to queries that are already correct.
4. Plots 5 example failures to data/results/plots/.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict

import numpy as np

from . import contour, pitch
from .dtw import dtw_cost, dtw_to_all
from .match import load_references
from .paths import DATA
from .reference import parse_id

MODEL = "tiny"


def fold_octaves(f0, per, thr=contour.VOICED_PERIODICITY, win=100, dev=10.0):
    """Shift voiced frames by whole octaves toward the local (±1 s) median pitch.
    Returns (new f0, fraction of voiced frames that were shifted)."""
    v = (per > thr) & (f0 > 0)
    s = np.full(len(f0), np.nan)
    s[v] = 69 + 12 * np.log2(f0[v] / 440.0)
    out, moved = f0.copy(), 0
    for i in np.flatnonzero(v):
        w = s[max(0, i - win): i + win + 1]
        m = np.nanmedian(w)
        k = round((s[i] - m) / 12)
        if k != 0 and abs(s[i] - m) >= dev and abs(s[i] - 12 * k - m) <= 4:
            out[i] = f0[i] * 2 ** (-k)
            moved += 1
    return out, moved / max(v.sum(), 1)


def features(f0, per, q, ref_len):
    v = (per > 0.5) & (f0 > 0)
    idx = np.flatnonzero(v)
    lo, hi = idx[0], idx[-1] + 1
    inner = v[lo:hi]
    semi = 69 + 12 * np.log2(f0[v] / 440.0)
    d = np.abs(np.diff(semi))
    return {
        "dur": len(q) * contour.FRAME,
        "tempo_ratio": len(q) / ref_len,
        "gap_frac": 1 - inner.mean(),
        "octave_jumps": int(((d >= 10) & (d <= 14)).sum()),
        "fold_frac": fold_octaves(f0, per)[1],
        "mean_per": float(per[v].mean()),
        "range": float(np.percentile(q, 95) - np.percentile(q, 5)),
    }


def rescue(stem, truth, songs, flat, offsets, conts, variant, tidx):
    """Rank of the truth song for one query under a diagnostic variant."""
    f0, per = pitch.load_pitch(stem, MODEL)
    if variant == "octave_fold":
        q = contour.query_contour(fold_octaves(f0, per)[0], per).astype(np.float64)
        cost = dtw_to_all(q, flat, offsets)
    elif variant.startswith("thr"):
        q = contour.query_contour(f0, per, thr=float(variant[3:])).astype(np.float64)
        if len(q) == 0:
            return None
        cost = dtw_to_all(q, flat, offsets)
    elif variant == "key_offset":  # best of -4..+4 semitone shifts per reference
        q = contour.query_contour(f0, per).astype(np.float64)
        cost = np.min([dtw_to_all(q + s, flat, offsets) for s in range(-4, 5)], axis=0)
    elif variant == "len_norm":  # stretch query to each reference's length first
        q = contour.query_contour(f0, per).astype(np.float64)
        cost = np.empty(len(conts))
        for i, c in enumerate(conts):
            qs = np.interp(np.linspace(0, len(q) - 1, len(c)), np.arange(len(q)), q)
            cost[i] = dtw_cost(qs, c.astype(np.float64))
    else:
        raise ValueError(variant)
    return int((cost < cost[tidx]).sum()) + 1


def plot_examples(picks, rows_by_stem, songs, conts, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(len(picks), 2, figsize=(14, 3.2 * len(picks)), squeeze=False)
    for r, (label, stem) in enumerate(picks):
        row = rows_by_stem[stem]
        f0, per = pitch.load_pitch(stem, MODEL)
        q = contour.query_contour(f0, per)
        truth, wrong = row["truth"], row["ranking"][0]
        tq = np.arange(len(q)) * contour.FRAME
        a = ax[r, 0]
        a.plot(tq, q, "b", lw=2, label="query")
        for name, sid, col in (("truth", truth, "g"), (f"top-1 wrong {wrong}", wrong, "r")):
            c = conts[songs.index(sid)]
            a.plot(np.arange(len(c)) * contour.FRAME, c, col, lw=1.2, alpha=.8, label=f"{name} ({sid})" if name == "truth" else name)
        a.set_title(f"{label}: {stem}  truth rank {row['rank']}", fontsize=9)
        a.set_ylabel("semitones vs median"); a.legend(fontsize=7); a.set_xlabel("s")
        b = ax[r, 1]
        t = np.arange(len(f0)) * 0.01
        v = f0 > 0
        s = np.where(v, 69 + 12 * np.log2(np.where(v, f0, 440) / 440.0), np.nan)
        sc = b.scatter(t, s, c=per, s=4, cmap="viridis", vmin=0, vmax=1)
        b.set_title("raw CREPE-tiny pitch (colour = periodicity; voiced if > 0.5)", fontsize=9)
        b.set_ylabel("MIDI note"); b.set_xlabel("s")
        fig.colorbar(sc, ax=b)
    fig.tight_layout()
    p = out_dir / "valid_failure_examples.png"
    fig.savefig(p, dpi=90)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tiny")
    args = ap.parse_args(argv)
    global MODEL
    MODEL = args.model
    rows = json.loads((DATA / "results" / f"VALID_{MODEL}_baseline.json").read_text())
    songs, flat, offsets, conts = load_references()
    sidx = {s: i for i, s in enumerate(songs)}
    for r in rows:
        r["rank"] = r["ranking"].index(r["truth"]) + 1
        r["person"] = parse_id(r["stem"]).person
        r["fail"] = r["rank"] > 1
    fails = [r for r in rows if r["fail"]]
    print(f"VALID: {len(rows)} queries, {len(fails)} Top-1 failures ({len(fails)/len(rows):.1%})")
    print("failure ranks: rank2={}, 3-5={}, 6-10={}, 11-100={}, >100={}".format(
        *[sum(lo <= r["rank"] <= hi for r in fails) for lo, hi in ((2, 2), (3, 5), (6, 10), (11, 100), (101, 10**9))]))

    def table(title, key, minn=1):
        g = defaultdict(lambda: [0, 0])
        for r in rows:
            g[key(r)][0] += 1
            g[key(r)][1] += r["fail"]
        print(f"\n{title}")
        for k, (n, f) in sorted(g.items(), key=lambda kv: -kv[1][1] / kv[1][0]):
            if n >= minn:
                print(f"  {str(k):>14}  n={n:3d}  fail={f:3d}  rate={f/n:.2f}")

    table("By person", lambda r: r["person"])
    g = defaultdict(lambda: [0, 0])
    for r in rows:
        g[r["truth"]][0] += 1
        g[r["truth"]][1] += r["fail"]
    worst = sorted(g.items(), key=lambda kv: -kv[1][1])
    print("\nBy song (50 songs): top 10 by failure count")
    for s, (n, f) in worst[:10]:
        print(f"  {s}  n={n}  fail={f}  rate={f/n:.2f}")
    cum = np.cumsum([f for _, (n, f) in worst])
    print(f"  songs with 0 failures: {sum(f == 0 for _, (n, f) in worst)}; "
          f"top 5 songs hold {cum[4]/len(fails):.0%} of failures, top 10 hold {cum[9]/len(fails):.0%}")
    print(f"  songs with failure rate >= 50%: {sum(f/n >= .5 for _, (n, f) in worst)}")

    # features
    feats = {}
    for r in rows:
        f0, per = pitch.load_pitch(r["stem"], MODEL)
        q = contour.query_contour(f0, per)
        feats[r["stem"]] = features(f0, per, q, len(conts[sidx[r["truth"]]]))
        r.update(feats[r["stem"]])
    bins = [(0, 8), (8, 12), (12, 16), (16, 20), (20, 99)]
    print("\nBy query duration (voiced span, s)")
    for lo, hi in bins:
        sel = [r for r in rows if lo <= r["dur"] < hi]
        if sel:
            print(f"  {lo:2d}-{hi:2d}s  n={len(sel):3d}  fail rate={np.mean([r['fail'] for r in sel]):.2f}")
    print("\nBy tempo ratio (query duration / reference duration)")
    for lo, hi in ((0, .6), (.6, .8), (.8, 1.0), (1.0, 1.25), (1.25, 1.6), (1.6, 99)):
        sel = [r for r in rows if lo <= r["tempo_ratio"] < hi]
        if sel:
            print(f"  {lo:.2f}-{hi:.2f}  n={len(sel):3d}  fail rate={np.mean([r['fail'] for r in sel]):.2f}")

    flags = {
        "octave (>=2% frames folded)": lambda r: r["fold_frac"] >= 0.02,
        "unvoiced gaps (>25% inside span)": lambda r: r["gap_frac"] > 0.25,
        "tempo (ratio <0.6 or >1.6)": lambda r: not 0.6 <= r["tempo_ratio"] <= 1.6,
        "low periodicity (mean<0.7)": lambda r: r["mean_per"] < 0.7,
    }
    print("\nSignal flags: share of failures vs share of successes carrying the flag")
    ok = [r for r in rows if not r["fail"]]
    for name, fn in flags.items():
        print(f"  {name:36s} fail {np.mean([fn(r) for r in fails]):.2f} ({sum(fn(r) for r in fails)})   "
              f"ok {np.mean([fn(r) for r in ok]):.2f}")
    none = [r for r in fails if not any(fn(r) for fn in flags.values())]
    print(f"  failures with NO flag: {len(none)} ({len(none)/len(fails):.0%})")

    print("\nRescue diagnostics on the 140 failures (rank-1 after one change; upper bound, ignores damage to correct queries)")
    variants = ["octave_fold", "thr0.3", "thr0.7", "key_offset", "len_norm"]
    resc = {}
    for v in variants:
        ranks = {}
        for r in fails:
            ranks[r["stem"]] = rescue(r["stem"], r["truth"], songs, flat, offsets, conts, v, sidx[r["truth"]])
        resc[v] = ranks
        got = [x for x in ranks.values() if x is not None]
        print(f"  {v:12s} rescued to rank 1: {sum(x == 1 for x in got):3d}/{len(fails)}   "
              f"to top-5: {sum(x <= 5 for x in got):3d}   median rank {np.median(got):.0f} (was {np.median([r['rank'] for r in fails]):.0f})")
    any_fix = sum(any(resc[v][r["stem"]] == 1 for v in variants) for r in fails)
    print(f"  rescued by at least one variant: {any_fix}/{len(fails)}")
    for v in variants:
        only = sum(resc[v][r["stem"]] == 1 and not any(resc[u][r["stem"]] == 1 for u in variants if u != v) for r in fails)
        print(f"    uniquely rescued by {v}: {only}")
    for name, fn in flags.items():
        sel = [r for r in fails if fn(r)]
        if sel:
            line = ", ".join(f"{v} {sum(resc[v][r['stem']] == 1 for r in sel)}" for v in variants)
            print(f"  among '{name}' failures ({len(sel)}): rescued -> {line}")
    sel = none
    line = ", ".join(f"{v} {sum(resc[v][r['stem']] == 1 for r in sel)}" for v in variants)
    print(f"  among unflagged failures ({len(sel)}): rescued -> {line}")

    # examples: one per category, distinct songs/people
    by_stem = {r["stem"]: r for r in rows}
    picks, used = [], set()

    def pick(label, cands):
        for r in cands:
            if r["truth"] not in used:
                used.add(r["truth"]); picks.append((label, r["stem"])); return

    pick("sibling segment", [r for r in fails if r["ranking"][0].split("_")[0] == r["truth"].split("_")[0]])
    pick("octave/folding fixes it", [r for r in fails if resc["octave_fold"][r["stem"]] == 1])
    pick("tempo/length-norm fixes it", [r for r in fails if resc["len_norm"][r["stem"]] == 1])
    pick("key offset fixes it", [r for r in fails if resc["key_offset"][r["stem"]] == 1])
    pick("unexplained (no flag, no fix)", sorted([r for r in none if not any(resc[v][r["stem"]] == 1 for v in variants)], key=lambda r: -r["rank"]))
    p = plot_examples(picks, by_stem, songs, conts, DATA / "results" / "plots")
    print(f"\nexamples: {[(l, s, by_stem[s]['rank']) for l, s in picks]}\nplot: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
