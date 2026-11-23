"""VALID-only experiments: merge fix, the two proposed fixes, and demo-style crops.

Usage:  python -m humtosong.experiments fixes
        python -m humtosong.experiments crops [--config fix1|fix2|both|base]
TEST is not selectable anywhere in this module.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from . import eval as ev, pitch
from .match import BASE, FIX1, FIX2, fmt, load_references, rank_queries, sibling_stats, summarize
from .paths import DATA

CONFIGS = {
    "base": dict(BASE),
    "fix1": {**BASE, **FIX1},
    "fix2": {**BASE, "shifts": FIX2["shifts"]},
    "both": {**BASE, **FIX1, "shifts": FIX2["shifts"]},
}
OUT = DATA / "results"


def save(name, rows):
    OUT.mkdir(exist_ok=True)
    (OUT / f"VALID_{name}.json").write_text(json.dumps(rows))


def cmd_fixes(refs, stems):
    res = {}
    for name, cfg in CONFIGS.items():
        t0 = time.perf_counter()
        res[name] = rank_queries(stems, refs, **cfg)
        dt = time.perf_counter() - t0
        save(f"fixes_{name}", res[name])
        m, ci, _, _ = summarize(res[name])
        print(f"{name:5s} {fmt(m, ci)}   [{dt:.0f}s, {dt/len(stems)*1000:.0f} ms/query]")
    base = res["base"]
    r0 = [r["rank_class"] for r in base]
    groups = [r["truth_class"] for r in base]
    print("\nvs base (paired, song-level bootstrap), class-level ranks:")
    for name in ("fix1", "fix2", "both"):
        r1 = [r["rank_class"] for r in res[name]]
        d = ev.bootstrap_paired(r1, r0, groups)
        broken = sum(a == 1 and b != 1 for a, b in zip(r0, r1))
        fixed = sum(a != 1 and b == 1 for a, b in zip(r0, r1))
        n_ok = sum(a == 1 for a in r0)
        print(f"{name:5s} broke {broken}/{n_ok} previously-correct, fixed {fixed}/{len(r0)-n_ok} previously-wrong, "
              f"net {fixed-broken:+d}; " + ", ".join(f"d{k} {d[k][0]:+.3f} [{d[k][1]:+.3f}, {d[k][2]:+.3f}]" for k in ("top1", "top5", "mrr")))
        n_wrong, sib = sibling_stats(res[name])
        print(f"      errors {n_wrong}, of which other segment of same music ID: {sib}")
    n_wrong, sib = sibling_stats(base)
    print(f"base  errors {n_wrong}, of which other segment of same music ID: {sib}")
    # per-person view of the best Top-1
    best = max(CONFIGS, key=lambda k: summarize(res[k])[0]["top1"])
    print(f"\nbest Top-1 config: {best}")
    for name in ("base", best):
        by = {}
        for r in res[name]:
            p = r["stem"].split("_")[0]
            by.setdefault(p, []).append(r["rank_class"] == 1)
        print(f"  {name:5s} per-person Top-1: " + " ".join(f"{p} {np.mean(v):.2f}" for p, v in sorted(by.items())))
    return res


def cmd_crops(refs, stems, config):
    cfg = CONFIGS[config]
    print(f"config: {config}  {cfg}")
    table = {}
    for matcher, subseq in (("subseq", True), ("full-DTW", False)):
        for crop in (None, 12.0, 8.0, 5.0):
            seeds = (0,) if crop is None else (0, 1, 2)
            per_seed = []
            for sd in seeds:
                t0 = time.perf_counter()
                rows = rank_queries(stems, refs, subseq=subseq, crop=crop, seed=sd, **cfg)
                save(f"crops_{config}_{matcher}_{int(crop or 0)}_s{sd}", rows)
                m, ci, ranks, groups = summarize(rows)
                per_seed.append((m, ci, rows))
                print(f"  {matcher:8s} crop={crop or 'full'!s:>4} seed={sd}: {fmt(m, ci)} "
                      f"(actually cropped {sum(r['cropped'] for r in rows)}/{len(rows)}, "
                      f"mean query {np.mean([r['qlen_s'] for r in rows]):.1f}s, {time.perf_counter()-t0:.0f}s)", flush=True)
            table[(matcher, crop)] = per_seed
    print("\nSummary: Top-1 / Top-5 / Top-10 / MRR (mean over 3 seeds; Top-1 range across seeds; CI = seed 0, song-level)")
    for matcher in ("subseq", "full-DTW"):
        for crop in (None, 12.0, 8.0, 5.0):
            ps = table[(matcher, crop)]
            mean = {k: np.mean([p[0][k] for p in ps]) for k in ("top1", "top5", "top10", "mrr")}
            t1 = [p[0]["top1"] for p in ps]
            ci = ps[0][1]["top1"]
            print(f"  {matcher:8s} {str(crop or 'full'):>5}: top1 {mean['top1']:.3f} (range {min(t1):.3f}-{max(t1):.3f}, "
                  f"CI [{ci[0]:.3f}, {ci[1]:.3f}]) top5 {mean['top5']:.3f} top10 {mean['top10']:.3f} mrr {mean['mrr']:.3f}")
    return table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fixes", "crops"])
    ap.add_argument("--config", default="both", choices=list(CONFIGS))
    a = ap.parse_args(argv)
    refs = load_references()
    stems = pitch.split_stems("VALID")
    if a.cmd == "fixes":
        cmd_fixes(refs, stems)
    else:
        cmd_crops(refs, stems, a.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
