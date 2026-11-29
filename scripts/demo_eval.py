"""Compare four matching candidates on the private demo set and on HumTrans VALID.

  python scripts/demo_eval.py excerpts   # perfect-pitch 10 s excerpts of the demo references
  python scripts/demo_eval.py hums       # own-voice recordings in data/demo_hums
  python scripts/demo_eval.py valid      # HumTrans VALID vs the 1,000 references (TEST is never read)
  python scripts/demo_eval.py heldnote   # candidate A with held reference notes capped at 0.5 s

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
HELD_CAP = 0.5  # s; fixed before the run, not tuned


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


def capped_contour(path, cap: float, frame: float = contour.FRAME) -> np.ndarray:
    """contour.midi_contour, but no note is held longer than `cap` seconds: the time
    beyond the cap is cut out of the timeline. Applied per note, so repeated notes of
    one pitch each keep up to `cap`. cap=inf gives midi_contour exactly."""
    import mido

    t, active, notes = 0.0, {}, []
    for msg in mido.MidiFile(path):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = t
        elif msg.type in ("note_off", "note_on") and msg.note in active:
            notes.append((active.pop(msg.note), t, msg.note))
    notes.sort()
    if not notes:
        return np.zeros(0, dtype=np.float32)
    onsets = np.array([n[0] for n in notes])
    pitches = np.array([n[2] for n in notes], dtype=float)
    end = max(n[1] for n in notes)
    held = np.diff(np.append(onsets, end))                      # until the next onset
    removed = np.concatenate([[0.0], np.cumsum(np.maximum(held - cap, 0.0))])
    new_onsets = onsets - removed[:-1]
    grid = np.arange(new_onsets[0], end - removed[-1], frame)
    out = pitches[np.clip(np.searchsorted(new_onsets, grid, side="right") - 1, 0, None)]
    return (out - np.median(out)).astype(np.float32)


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

    def run(self, queries: list[np.ndarray], truths: list[int], names=NAMES):
        """-> ({name: ranks}, {name: match ms per query}). An empty query is a miss."""
        warm = np.linspace(-1, 1, 40)
        for name in names:
            self.cost(name, warm)  # numba compile / thread start, not timed
        ranks = {n: [] for n in names}
        ms = {n: [] for n in names}
        for q, t in zip(queries, truths):
            for n in names:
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


def hum_queries():
    """-> (query contours, used rows, excluded rows) from data/demo_hums."""
    from humtosong.service.engine import Engine, ServiceError
    from humtosong.service.settings import Settings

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
    return queries, used, excluded


def hums() -> None:
    ids, conts = demo_refs()
    index = {s: i for i, s in enumerate(ids)}
    queries, used, excluded = hum_queries()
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


def _compare(title, m_full, m_cap, queries, truths, groups):
    full, ms_full = m_full.run(queries, truths, names=("A",))
    cap, ms_cap = m_cap.run(queries, truths, names=("A",))
    print(f"\n== {title}: n={len(truths)}")
    print("refs     Top-1  Top-5  Top-10  MRR    match ms (median)")
    for label, r, t in (("full", full["A"], ms_full["A"]), ("capped", cap["A"], ms_cap["A"])):
        x = ev.metrics_from_ranks(r)
        print(f"{label:7s}  {x['top1']:.3f}  {x['top5']:.3f}  {x['top10']:.3f}   {x['mrr']:.3f}  {np.median(t):.0f}")
    d = ev.bootstrap_paired(cap["A"], full["A"], groups)
    print("capped-full  " + "  ".join(f"{k} {p:+.3f} [{lo:+.3f}, {hi:+.3f}]" for k, (p, lo, hi) in d.items()))
    return full["A"], cap["A"]


def heldnote() -> None:
    ids, stored = demo_refs()
    midis = [DATA / "private" / "melody_midi" / f"{i}.mid" for i in ids]
    for path, c in zip(midis, stored):  # the MIDI must be the source of the stored reference
        assert np.array_equal(capped_contour(path, np.inf), c.astype(np.float32)), path.name
    capped = [capped_contour(p, HELD_CAP) for p in midis]
    print(f"demo references: median length {np.median([len(c) for c in stored]) * contour.FRAME:.0f} s -> "
          f"{np.median([len(c) for c in capped]) * contour.FRAME:.0f} s with notes capped at {HELD_CAP} s")
    m_full, m_cap = Matcher(stored), Matcher(capped)
    m_cap.cls = m_full.cls  # same set of answers as the uncapped references
    queries, used, excluded = hum_queries()
    songs = [u["song"] for u in used]
    index = {s: i for i, s in enumerate(ids)}
    full, cap = _compare("own hums", m_full, m_cap, queries, [index[s] for s in songs], songs)
    print("\nsong        part    full  capped")
    for u, a, b in zip(used, full, cap):
        print(f"{u['song']:11s} {u['part']:7s} {a or '-':>4}  {b or '-':>6}")
    save("heldnote_hums", {"used": used, "excluded": excluded, "full": full, "capped": cap})

    vsongs, _, _, vstored = load_references()
    paths = json.loads((DATA / "reference_set.json").read_text())
    for s, c in zip(vsongs, vstored):
        assert np.array_equal(capped_contour(DATA / paths[s], np.inf), c), s
    vcapped = [capped_contour(DATA / paths[s], HELD_CAP) for s in vsongs]
    print(f"\nHumTrans references: median length {np.median([len(c) for c in vstored]) * contour.FRAME:.1f} s -> "
          f"{np.median([len(c) for c in vcapped]) * contour.FRAME:.1f} s")
    m_full, m_cap = Matcher(vstored), Matcher(vcapped)
    m_cap.cls = m_full.cls
    vindex = {s: i for i, s in enumerate(vsongs)}
    stems = pitch.split_stems("VALID")
    vq = [contour.query_contour(*pitch.load_pitch(s, "tiny"), thr=BASE["thr"], min_run=BASE["min_run"]) for s in stems]
    truths = [vindex[parse_id(s).song] for s in stems]
    full, cap = _compare("HumTrans VALID", m_full, m_cap, vq, truths, [int(m_full.cls[t]) for t in truths])
    save("heldnote_valid", {"stems": stems, "full": full, "capped": cap})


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
    ap.add_argument("mode", choices=["excerpts", "hums", "valid", "heldnote"])
    a = ap.parse_args(argv)
    {"excerpts": excerpts, "hums": hums, "valid": valid, "heldnote": heldnote}[a.mode]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
