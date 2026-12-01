"""Segment references vs whole songs, on new hums of the selected segments. frozen-v1 only.

  uv run python scripts/segment_eval.py check   # are the sets and takes complete? nothing is scored
  uv run python scripts/segment_eval.py score   # the comparison, once the recording is finished

Everything below was fixed before any of these hums was recorded or scored (RESULTS.md):
  A   data/demo_verified   whole songs, the full catalogue
  B   data/demo_selected   whole songs, selected songs only
  C   data/demo_segments   the chosen segments, selected songs only
  A0  data/demo_private    only if a melody track was replaced: the catalogue as it was
  takes     the first 2 decodable takes per song, by date, from data/demo_hums_segments
  matching  frozen-v1 (CREPE-tiny, thr 0.5, key shifts -4..+4, subsequence DTW, class-level rank)
  pitch     CREPE dither seeds 0..4; every metric is the mean over seeds; a take with no pitch is a miss
  CI        95% bootstrap over songs (all takes and seeds of a song stay together)
  not sure  margin between the two best classes below feedback.MARGIN_SURE, as in the service
  winner    C if its Top-1 is above B's (equal Top-1: higher MRR), else B
TEST is never read. data/demo_hums (the earlier takes) is never read.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from humtosong import contour, eval as ev, pitch
from humtosong.dtw import match_all
from humtosong.paths import DATA
from humtosong.service import feedback, refset
from humtosong.service.engine import FROZEN, Engine, ServiceError
from humtosong.service.settings import Settings

SEEDS = (0, 1, 2, 3, 4)
TAKES = 2
SHIFTS = np.asarray(FROZEN["shifts"], dtype=np.float64)


def contour_of(ref: refset.RefSet, song_id: str) -> np.ndarray:
    i = [s.id for s in ref.songs].index(song_id)
    return ref.flat[ref.offsets[i]:ref.offsets[i + 1]]


def load_sets(data) -> tuple[dict, dict]:
    """-> ({name: RefSet}, selection snapshot). Fails if the sets do not fit the snapshot."""
    snap = json.loads((data / "demo_segments_selection.json").read_text(encoding="utf-8"))
    dirs = {"A": "demo_verified", "B": "demo_selected", "C": "demo_segments"}
    if snap["changed_tracks"]:
        dirs = {"A0": "demo_private", **dirs}
    sets = {n: refset.load(data / d) for n, d in dirs.items()}
    ids = sorted(snap["songs"])
    for name in ("B", "C"):
        if [s.id for s in sets[name].songs] != ids:
            raise ValueError(f"set {name} does not list the selected songs: rebuild with `demo_private.py segments`")
    for sid in ids:
        whole = contour_of(sets["B"], sid)
        i, j = (round(snap["songs"][sid][k] / contour.FRAME) for k in ("start", "end"))
        part = whole[i:j] - np.median(whole[i:j])
        if not (np.array_equal(whole, contour_of(sets["A"], sid))
                and part.shape == contour_of(sets["C"], sid).shape
                and np.allclose(part, contour_of(sets["C"], sid), atol=1e-4)):
            raise ValueError(f"{sid}: sets A, B, C do not agree with the snapshot: rebuild them")
    return sets, snap


def select_takes(rows: list[dict], snap: dict, decode) -> tuple[list[tuple[dict, np.ndarray]], dict]:
    """The first TAKES decodable takes of each selected song, by date. Takes recorded for a
    different segment or track than the sets were built from are an error, not skipped."""
    used, per = [], {sid: 0 for sid in snap["songs"]}
    info = {"undecodable": [], "extra": [], "missing": {}}
    for r in sorted(rows, key=lambda r: (r["date"], r["file"])):
        sid = r["song_id"]
        want = snap["songs"].get(sid)
        if want is None or (r.get("seg_start"), r.get("seg_end"), r.get("source"), r.get("track")) != (
                want["start"], want["end"], want["source"], want["track"]):
            raise ValueError(f"{r['file']}: recorded for a different selection than the one in the sets")
        if per[sid] >= TAKES:
            info["extra"].append(r["file"])
            continue
        try:
            wav = decode(r)
        except ServiceError as e:
            info["undecodable"].append(f"{r['file']} ({e.code})")
            continue
        per[sid] += 1
        used.append((r, wav))
    info["missing"] = {sid: TAKES - n for sid, n in per.items() if n < TAKES}
    return used, info


def score(sets: dict, queries: dict[int, list[np.ndarray]], truths: list[str]) -> dict:
    """{set: {"ranks": [...], "margin": [...]}} pooled over seeds, in seed then take order.
    rank None = no pitch (a miss); margin None then too."""
    out = {}
    for name, ref in sets.items():
        index = {s.id: i for i, s in enumerate(ref.songs)}
        ranks, margins = [], []
        for seed in sorted(queries):
            for q, sid in zip(queries[seed], truths):
                if len(q) < 2:
                    ranks.append(None)
                    margins.append(None)
                    continue
                cost = match_all(np.asarray(q, dtype=np.float64), ref.flat, ref.offsets, SHIFTS, True)
                ccost = np.full(ref.n_classes, np.inf)
                np.minimum.at(ccost, ref.cls, cost)
                ranks.append(int(1 + (ccost < ccost[ref.cls[index[sid]]]).sum()))
                best = np.sort(ccost)
                margins.append(feedback.confidence(best[0], best[1] if len(best) > 1 else None)["margin"])
        out[name] = {"ranks": ranks, "margin": margins}
    return out


def summarise(res: dict, sets: dict, groups: list[str], n_seeds: int) -> dict:
    """Metrics, CIs, chance level, 'not sure' rate and paired differences. `groups` is per take."""
    pooled = groups * n_seeds
    summary = {"sets": {}, "paired": {}}
    for name, r in res.items():
        ranks, margins = r["ranks"], r["margin"]
        n_cls = sets[name].n_classes
        ranked = [i for i, rk in enumerate(ranks) if rk is not None]
        flagged = [m is None or m < feedback.MARGIN_SURE for m in margins]
        flag_hits = [1 if flagged[i] else None for i in ranked]
        flag_ci = ev.bootstrap_ranks(flag_hits, [pooled[i] for i in ranked])["top1"] if ranked else None
        share = lambda idx: float(np.mean([ranks[i] == 1 for i in idx])) if idx else None
        per_seed = [ev.metrics_from_ranks(ranks[k * len(groups):(k + 1) * len(groups)])["top1"] for k in range(n_seeds)]
        summary["sets"][name] = {
            "songs": len(sets[name].songs),
            "metrics": {k: v for k, v in ev.metrics_from_ranks(ranks).items() if k != "n"},
            "ci": ev.bootstrap_ranks(ranks, pooled),
            "chance": {**{f"top{k}": min(k, n_cls) / n_cls for k in ev.KS},
                       "mrr": sum(1 / i for i in range(1, n_cls + 1)) / n_cls},
            "top1_seed_range": (min(per_seed), max(per_seed)),
            "not_sure": float(np.mean([flagged[i] for i in ranked])) if ranked else None,
            "not_sure_ci": flag_ci,
            "top1_when_flagged": share([i for i in ranked if flagged[i]]),
            "top1_when_sure": share([i for i in ranked if not flagged[i]]),
            "no_pitch": (len(ranks) - len(ranked)) // n_seeds,
        }
    for a, b in (("A", "A0"), ("B", "A"), ("C", "B"), ("C", "A")):
        if a in res and b in res:
            summary["paired"][f"{a}-{b}"] = ev.bootstrap_paired(res[a]["ranks"], res[b]["ranks"], pooled)
    b, c = summary["sets"]["B"]["metrics"], summary["sets"]["C"]["metrics"]
    summary["winner"] = "C" if (c["top1"], c["mrr"]) > (b["top1"], b["mrr"]) else "B"
    return summary


def report(summary: dict, n_takes: int, n_songs: int, listened: int) -> str:
    keys = ("top1", "top5", "top10", "mrr")
    lines = [f"{n_takes} takes of {n_songs} songs (segment played just before the take: {listened}); "
             "mean over CREPE seeds, 95% CI over songs",
             "| set | songs | Top-1 | Top-5 | Top-10 | MRR | Top-1 across seeds |", "|---|---|---|---|---|---|---|"]
    for name, s in summary["sets"].items():
        cells = [f"{s['metrics'][k]:.3f} [{s['ci'][k][0]:.3f}, {s['ci'][k][1]:.3f}]" for k in keys]
        lo, hi = s["top1_seed_range"]
        lines.append(f"| {name} | {s['songs']} | " + " | ".join(cells) + f" | {lo:.3f}-{hi:.3f} |")
    lines += ["", "| set | chance Top-1 | chance Top-5 | chance Top-10 | chance MRR |", "|---|---|---|---|---|"]
    lines += [f"| {n} | " + " | ".join(f"{s['chance'][k]:.3f}" for k in keys) + " |" for n, s in summary["sets"].items()]
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    lines += ["", f"'Not sure' (margin < {feedback.MARGIN_SURE}; takes with a pitch):",
              "| set | fires | 95% CI | Top-1 when it fires | Top-1 when it does not | takes with no pitch |",
              "|---|---|---|---|---|---|"]
    span = lambda ci: "-" if ci is None else f"{ci[0]:.0%}-{ci[1]:.0%}"
    lines += [f"| {n} | {pct(s['not_sure'])} | {span(s['not_sure_ci'])} | "
              f"{pct(s['top1_when_flagged'])} | {pct(s['top1_when_sure'])} | {s['no_pitch']} |"
              for n, s in summary["sets"].items()]
    lines += ["", "Paired differences, 95% CI over songs:"]
    lines += [f"- {pair}: " + ", ".join(f"{k} {p:+.3f} [{lo:+.3f}, {hi:+.3f}]" for k, (p, lo, hi) in d.items())
              for pair, d in summary["paired"].items()]
    return "\n".join(lines)


def main(argv: list[str] | None = None, data=DATA) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "score"])
    ap.add_argument("--allow-incomplete", action="store_true", help="score although some songs have fewer than 2 takes")
    a = ap.parse_args(argv)
    out = data / "demo_hums_segments"
    try:
        sets, snap = load_sets(data)
        man = out / "manifest.jsonl"
        rows = [json.loads(x) for x in man.read_text(encoding="utf-8").splitlines() if x.strip()] if man.is_file() else []
        rows = [r for r in rows if (out / r["file"]).is_file()]
        decoder = Engine(Settings.from_env())   # decode() only
        used, info = select_takes(rows, snap, lambda r: decoder.decode((out / r["file"]).read_bytes()))
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}")
        return 1
    print("sets: " + ", ".join(f"{n} {len(s.songs)} songs" for n, s in sets.items())
          + f"; {len(snap['changed_tracks'])} replaced tracks")
    print(f"takes: {len(used)} of {TAKES * len(snap['songs'])} usable; undecodable {len(info['undecodable'])}; "
          f"beyond the first {TAKES} (ignored) {len(info['extra'])}; songs short of takes {len(info['missing'])}")
    for line in info["undecodable"]:
        print(f"  undecodable: {line}")
    for sid, n in info["missing"].items():
        label = next(s.label for s in sets["C"].songs if s.id == sid)
        print(f"  needs {n} more: {label}".encode("ascii", "replace").decode())
    if a.mode == "check":
        return 0
    if not used or (info["missing"] and not a.allow_incomplete):
        print("not scored: record the missing takes (or pass --allow-incomplete)")
        return 1
    queries = {}
    for seed in SEEDS:
        queries[seed] = []
        for _, wav in used:
            np.random.seed(seed)
            f0, per = pitch.extract(wav, "tiny")
            queries[seed].append(contour.query_contour(f0, per, thr=FROZEN["thr"], min_run=FROZEN["min_run"]))
    truths = [r["song_id"] for r, _ in used]
    res = score(sets, queries, truths)
    summary = summarise(res, sets, truths, len(SEEDS))
    n_songs = len(set(truths))
    listened = sum(bool(r.get("listened")) for r, _ in used)
    print("\n" + report(summary, len(used), n_songs, listened))
    path = data / "results" / "segment_eval.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seeds": SEEDS, "takes": [r["file"] for r, _ in used], "truths": truths,
                                "per_set": res, "summary": summary, "excluded": info}, indent=1), encoding="utf-8")
    win = {"B": "demo_selected", "C": "demo_segments"}[summary["winner"]]
    p, lo, hi = summary["paired"]["C-B"]["top1"]
    print(f"\nwinner by the fixed rule: {summary['winner']} (C-B Top-1 {p:+.3f} [{lo:+.3f}, {hi:+.3f}]"
          + (", CI includes 0: the difference is not established)" if lo <= 0 <= hi else ")"))
    print(f"service:  $env:HTS_REFERENCE_DIR = \"data\\{win}\"")
    print(f"details -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
