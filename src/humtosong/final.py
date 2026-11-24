"""Frozen-v1 evaluation on TEST. Runs exactly once.

Usage:  python -m humtosong.final

Configuration is fixed in code (no arguments): CREPE-tiny pitch, base voicing,
key-offset search -4..+4 semitones, subsequence DTW, 5/8/12 s random crops with
seeds 0-2. Safety guards, so that nothing can change after TEST has been seen:
  * git tag `frozen-v1` must point at HEAD and tracked files must be unmodified;
  * data/results/TEST_frozen-v1.md must not exist yet (a second run is refused).
Also runs full-sequence DTW with the same key search as the comparison rows of the
VALID table; it is a reference row, not a selection.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np

from . import eval as ev, pitch
from .match import BASE, FIX2, fmt, load_references, rank_queries, ref_classes, sibling_stats, summarize
from .paths import DATA, ROOT
from .reference import parse_id

TAG = "frozen-v1"
CFG = {**BASE, "shifts": FIX2["shifts"]}  # base voicing (thr 0.5, min_run 0) + key search
OUT = DATA / "results"
REPORT = OUT / f"TEST_{TAG}.md"
CROPS = (None, 12.0, 8.0, 5.0)
SEEDS = (0, 1, 2)


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def guard():
    if REPORT.exists():
        sys.exit(f"REFUSED: {REPORT} exists; TEST is run once.")
    try:
        tag = git("rev-parse", f"{TAG}^{{commit}}")
    except subprocess.CalledProcessError:
        sys.exit(f"REFUSED: tag {TAG} does not exist.")
    head = git("rev-parse", "HEAD")
    if tag != head:
        sys.exit(f"REFUSED: HEAD {head[:8]} is not tag {TAG} ({tag[:8]}).")
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("REFUSED: tracked files are modified.")
    return head


def run(split: str, head: str, out_dir, report, limit: int | None = None) -> None:
    """The whole evaluation. main() calls it on TEST behind the guards; the same code
    path is dry-run on VALID (scratch output dir) before the freeze to catch bugs."""
    refs = load_references()
    songs, _, _, conts = refs
    cls = ref_classes(songs, conts)
    sidx = {s: i for i, s in enumerate(songs)}
    stems = pitch.split_stems(split)[:limit]
    lines = [f"# {split} results, tag {TAG} (commit {head[:8]})", "", f"config: {CFG}", ""]

    def log(s=""):
        print(s, flush=True)
        lines.append(s)

    truth_idx = [sidx[parse_id(x).song] for x in stems]
    log(f"{split}: {len(stems)} queries, {len(set(truth_idx))} songs ({len({cls[i] for i in truth_idx})} merged "
        f"classes), {len(songs)} references ({len(set(cls))} classes)")
    merged = {cls[i] for i in truth_idx if cls.count(cls[i]) > 1}
    log(f"merged identical-reference groups containing a {split} song: {len(merged)}")

    runs = {}
    for matcher, subseq in (("subseq", True), ("full-DTW", False)):
        for crop in CROPS:
            for sd in ((0,) if crop is None else SEEDS):
                t0 = time.perf_counter()
                rows = rank_queries(stems, refs, subseq=subseq, crop=crop, seed=sd, **CFG)
                runs[(matcher, crop, sd)] = rows
                (out_dir / f"{split}_{TAG}_{matcher}_{int(crop or 0)}_s{sd}.json").write_text(json.dumps(rows))
                m, ci, _, _ = summarize(rows)
                log(f"- {matcher:8s} crop={crop or 'full'!s:>4} seed={sd}: {fmt(m, ci)} "
                    f"(cropped {sum(r['cropped'] for r in rows)}/{len(rows)}, mean query "
                    f"{np.mean([r['qlen_s'] for r in rows]):.1f}s, {time.perf_counter()-t0:.0f}s)")

    log("\n## Summary (mean over 3 seeds; Top-1 range across seeds; CI = seed 0, song-level bootstrap)")
    log("| Matcher | Input | Top-1 (range) [CI] | Top-5 | Top-10 | MRR |")
    log("|---|---|---|---|---|---|")
    for matcher in ("subseq", "full-DTW"):
        for crop in CROPS:
            ps = [summarize(runs[(matcher, crop, sd)]) for sd in ((0,) if crop is None else SEEDS)]
            mean = {k: np.mean([p[0][k] for p in ps]) for k in ("top1", "top5", "top10", "mrr")}
            t1 = [p[0]["top1"] for p in ps]
            ci = ps[0][1]["top1"]
            log(f"| {matcher} | {crop or 'full'} | {mean['top1']:.3f} ({min(t1):.3f}-{max(t1):.3f}) "
                f"[{ci[0]:.3f}, {ci[1]:.3f}] | {mean['top5']:.3f} | {mean['top10']:.3f} | {mean['mrr']:.3f} |")

    log("\n## Paired comparisons (seed 0), song-level bootstrap")
    ref = runs[("full-DTW", None, 0)]
    groups = [r["truth_class"] for r in ref]
    rk = lambda rows: [r["rank_class"] for r in rows]

    def cmp(a, b, label):
        d = ev.bootstrap_paired(rk(a), rk(b), groups)
        log(f"- {label}: dTop-1 {d['top1'][0]:+.3f} [{d['top1'][1]:+.3f}, {d['top1'][2]:+.3f}], "
            f"dMRR {d['mrr'][0]:+.3f} [{d['mrr'][1]:+.3f}, {d['mrr'][2]:+.3f}]")

    cmp(runs[("subseq", None, 0)], ref, "subseq vs full-seq DTW on the full query")
    for L in (12.0, 8.0, 5.0):
        cmp(runs[("subseq", L, 0)], ref, f"subseq {int(L)} s crop vs full-seq DTW full query")
        cmp(runs[("subseq", L, 0)], runs[("subseq", None, 0)], f"subseq {int(L)} s crop vs subseq full query")

    log("\n## Per-person Top-1, frozen config (subseq + key search); crops = mean over 3 seeds")
    people = sorted({r["stem"].split("_")[0] for r in ref})
    log("| Person | n | full | 12 s | 8 s | 5 s |")
    log("|---|---|---|---|---|---|")
    for p in people:
        cells = []
        for crop in CROPS:
            vals = []
            for sd in ((0,) if crop is None else SEEDS):
                rows = [r for r in runs[("subseq", crop, sd)] if r["stem"].startswith(p + "_")]
                vals.append(np.mean([r["rank_class"] == 1 for r in rows]))
            cells.append(f"{np.mean(vals):.2f}")
        n = sum(r["stem"].startswith(p + "_") for r in ref)
        log(f"| {p} | {n} | " + " | ".join(cells) + " |")

    rows = runs[("subseq", None, 0)]
    n_wrong, sib = sibling_stats(rows)
    log(f"\nfrozen config, full query: {n_wrong} Top-1 errors; other segment of same music ID: {sib}")
    by_song: dict = {}
    for r in rows:
        by_song.setdefault(r["truth"], []).append(r["rank_class"] == 1)
    worst = sorted(by_song.items(), key=lambda kv: np.mean(kv[1]))[:5]
    log("worst songs (full query, Top-1): " + ", ".join(f"{s} {np.mean(v):.2f} (n={len(v)})" for s, v in worst))
    log(f"songs with Top-1 = 1.00: {sum(np.mean(v) == 1 for v in by_song.values())}/{len(by_song)}")
    ranks = [r["rank_class"] for r in rows if r["rank_class"] is not None]
    log("truth rank of failures: " + ", ".join(
        f"{lab} {sum(lo <= x <= hi for x in ranks)}" for lab, lo, hi in
        (("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-100", 11, 100), (">100", 101, 10**9))))
    log(f"empty contours (full query): {sum(r['rank_class'] is None for r in rows)}")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    head = guard()
    run("TEST", head, OUT, REPORT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
