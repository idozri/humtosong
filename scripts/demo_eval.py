"""Compare four matching candidates on the private demo set and on HumTrans VALID.

  python scripts/demo_eval.py excerpts   # perfect-pitch 10 s excerpts of the demo references
  python scripts/demo_eval.py hums       # own-voice recordings in data/demo_hums
  python scripts/demo_eval.py valid      # HumTrans VALID vs the 1,000 references (TEST is never read)

All candidates use subsequence DTW and the frozen-v1 query voicing; only the
representation and the key search differ:
  A  whole-song reference, shifts -4..+4 (frozen-v1)
  B  whole-song reference, shifts -12..+12
  C  reference cut into 20 s windows every 5 s, each median-centred, shifts -4..+4
  D  frame-to-frame pitch differences on both sides, no key search

Identical reference melodies (decided on the original contours) are one answer.
Per-query ranks go to data/results/demo_eval_<mode>.json; only song IDs, no names.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from humtosong import contour, eval as ev, pitch
from humtosong.dtw import match_all
from humtosong.match import BASE, FIX2, load_references, ref_classes
from humtosong.paths import DATA
from humtosong.reference import parse_id

WIN = 400   # 20 s in 50 ms frames
HOP = 100   # 5 s
EXCERPT = 200  # 10 s
SHIFTS_4 = np.asarray(FIX2["shifts"], dtype=np.float64)
SHIFTS_12 = np.arange(-12.0, 13.0)
NO_SHIFT = np.zeros(1)
NAMES = ("A", "B", "C", "D")


def windows(c: np.ndarray, win: int = WIN, hop: int = HOP) -> list[np.ndarray]:
    """Overlapping windows, each centred on its own median. The last one ends at the
    end of the song, so no tail is lost. A short song is one window."""
    if len(c) <= win:
        starts = [0]
    else:
        starts = list(range(0, len(c) - win + 1, hop))
        if starts[-1] != len(c) - win:
            starts.append(len(c) - win)
    return [c[s:s + win] - np.median(c[s:s + win]) for s in starts]


def intervals(c: np.ndarray) -> np.ndarray:
    """Pitch differences between consecutive frames: unchanged by transposition."""
    return np.diff(c)


def _pack(conts):
    offsets = np.concatenate([[0], np.cumsum([len(c) for c in conts])]).astype(np.int64)
    return np.concatenate(conts).astype(np.float64), offsets


class Matcher:
    def __init__(self, conts: list[np.ndarray]):
        conts = [np.asarray(c, dtype=np.float64) for c in conts]
        self.cls = np.array(ref_classes(list(range(len(conts))), conts))
        self.whole = _pack(conts)
        wins = [windows(c) for c in conts]
        self.win = _pack([w for ws in wins for w in ws])
        self.win_start = np.concatenate([[0], np.cumsum([len(ws) for ws in wins])[:-1]])
        self.diff = _pack([intervals(c) for c in conts])

    def cost(self, name: str, q: np.ndarray) -> np.ndarray:
        """Cost per song (lower is better) for candidate `name`."""
        q = np.asarray(q, dtype=np.float64)
        if name == "A":
            return match_all(q, *self.whole, SHIFTS_4, True)
        if name == "B":
            return match_all(q, *self.whole, SHIFTS_12, True)
        if name == "C":
            return np.minimum.reduceat(match_all(q, *self.win, SHIFTS_4, True), self.win_start)
        if name == "D":
            return match_all(intervals(q), *self.diff, NO_SHIFT, True)
        raise ValueError(name)

    def rank(self, cost: np.ndarray, truth: int) -> int:
        """Class-level rank of song index `truth` (ties do not push it down)."""
        ccost = np.full(self.cls.max() + 1, np.inf)
        np.minimum.at(ccost, self.cls, cost)
        return int(1 + (ccost < ccost[self.cls[truth]]).sum())

    def run(self, queries: list[np.ndarray], truths: list[int]):
        """-> ({name: ranks}, {name: match ms per query}). An empty query is a miss."""
        warm = np.linspace(-1, 1, 40)
        for name in NAMES:
            self.cost(name, warm)  # numba compile / thread start, not timed
        ranks = {n: [] for n in NAMES}
        ms = {n: [] for n in NAMES}
        for q, t in zip(queries, truths):
            for n in NAMES:
                if len(q) < 2:
                    ranks[n].append(None)
                    continue
                t0 = time.perf_counter()
                cost = self.cost(n, q)
                ms[n].append((time.perf_counter() - t0) * 1000)
                ranks[n].append(self.rank(cost, t))
        return ranks, ms


def report(title: str, ranks, ms, groups) -> None:
    print(f"\n== {title}: n={len(ranks['A'])}, {len(set(groups))} songs")
    print("cand  Top-1  Top-5  Top-10  MRR    match ms (median)")
    for n in NAMES:
        m = ev.metrics_from_ranks(ranks[n])
        print(f"{n}     {m['top1']:.3f}  {m['top5']:.3f}  {m['top10']:.3f}   {m['mrr']:.3f}  {np.median(ms[n]):.0f}")
    print("paired difference against A, 95% bootstrap over songs:")
    for n in NAMES[1:]:
        d = ev.bootstrap_paired(ranks[n], ranks["A"], groups)
        print(f"{n}-A  " + "  ".join(f"{k} {p:+.3f} [{lo:+.3f}, {hi:+.3f}]" for k, (p, lo, hi) in d.items()))


def save(mode: str, payload) -> None:
    out = DATA / "results" / f"demo_eval_{mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def demo_refs():
    from humtosong.service import refset

    ref = refset.load(DATA / "demo_private")
    conts = [ref.flat[ref.offsets[i]:ref.offsets[i + 1]] for i in range(len(ref.songs))]
    return [s.id for s in ref.songs], conts


def excerpts(seed: int = 0) -> None:
    ids, conts = demo_refs()
    m = Matcher(conts)
    rng = np.random.default_rng(seed)
    for where in ("first", "random"):
        queries = []
        for c in conts:
            s = 0 if where == "first" else int(rng.integers(0, max(1, len(c) - EXCERPT + 1)))
            x = c[s:s + EXCERPT]
            queries.append(x - np.median(x))
        ranks, ms = m.run(queries, list(range(len(ids))))
        report(f"perfect-pitch excerpts, {where} 10 s", ranks, ms, ids)
        save(f"excerpts_{where}", {"ids": ids, "ranks": ranks})


def hums() -> None:
    from humtosong.service.engine import Engine, ServiceError
    from humtosong.service.settings import Settings

    ids, conts = demo_refs()
    index = {s: i for i, s in enumerate(ids)}
    d = DATA / "demo_hums"
    rows = [json.loads(x) for x in (d / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    decoder = Engine(Settings.from_env())  # decode() only; no reference set is loaded
    queries, used, excluded = [], [], []
    for r in rows:
        path = d / r["file"]
        if not path.is_file():
            continue  # a take removed by deleting its audio file
        try:
            wav = decoder.decode(path.read_bytes())
        except ServiceError as e:
            excluded.append({"file": r["file"], "reason": e.code})
            continue
        f0, per = pitch.extract(wav, "tiny")
        queries.append(contour.query_contour(f0, per, thr=BASE["thr"], min_run=BASE["min_run"]))
        used.append({"file": r["file"], "song": r["song_id"], "part": r["part"],
                     "audio_sec": round(len(wav) / pitch.SR, 2),
                     "voiced_sec": round(len(queries[-1]) * contour.FRAME, 2)})
    print(f"{len(used)} hums scored, {len(excluded)} excluded")
    for e in excluded:
        print(f"  excluded {e['file']}: {e['reason']}")
    songs = [u["song"] for u in used]
    ranks, ms = Matcher(conts).run(queries, [index[s] for s in songs])
    report("own hums", ranks, ms, songs)
    print("\nrank per hum")
    print(f"{'song':11s} {'part':7s} voiced_s    A    B    C    D")
    for i, u in enumerate(used):
        print(f"{u['song']:11s} {u['part']:7s} {u['voiced_sec']:8.1f} "
              + " ".join(f"{ranks[n][i] or '-':>4}" for n in NAMES))
    print("\nby part (descriptive only)")
    for part in ("chorus", "verse", "other"):
        sel = [i for i, u in enumerate(used) if u["part"] == part]
        if sel:
            print(f"{part:7s} n={len(sel):2d} " + "  ".join(
                f"{n} top1={sum(ranks[n][i] == 1 for i in sel)} top5={sum((ranks[n][i] or 999) <= 5 for i in sel)}"
                for n in NAMES))
    save("hums", {"used": used, "excluded": excluded, "ranks": ranks})


def valid() -> None:
    songs, _, _, conts = load_references()
    index = {s: i for i, s in enumerate(songs)}
    m = Matcher(conts)
    queries, truths = [], []
    stems = pitch.split_stems("VALID")
    for stem in stems:
        f0, per = pitch.load_pitch(stem, "tiny")
        queries.append(contour.query_contour(f0, per, thr=BASE["thr"], min_run=BASE["min_run"]))
        truths.append(index[parse_id(stem).song])
    ranks, ms = m.run(queries, truths)
    groups = [int(m.cls[t]) for t in truths]
    report("HumTrans VALID, 1,000 references", ranks, ms, groups)
    save("valid", {"stems": stems, "ranks": ranks})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["excerpts", "hums", "valid"])
    a = ap.parse_args(argv)
    {"excerpts": excerpts, "hums": hums, "valid": valid}[a.mode]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
