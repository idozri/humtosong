"""Descriptive per-hum table for the own-voice recordings. No matching or tuning.

  python scripts/hum_table.py   # needs data/results/demo_eval_hums.json (demo_eval.py hums)

Ranks are read from that file (candidate A, frozen-v1); nothing is re-ranked. Output
contains song names, so it goes to gitignored data/results/hum_table.{md,csv}.

Features (definitions fixed before looking at the table):
  sounding %      melody track sounding time / source MIDI length
  range           highest minus lowest note of the melody track, semitones
  repeats (est.)  the hum is aligned to its TRUE song (same subsequence DTW and key
                  shifts as frozen-v1); that stretch of the reference is slid over the
                  whole reference, and non-overlapping places with mean pitch error
                  <= 0.5 semitone (each median-centred) are counted, itself included.
                  The hummed section is not annotated, so this is an estimate.
  repeats (song)  the same count for windows of that length starting every 1 s, median.
                  Does not depend on where the hum aligned.
  repeats (8 s)   as "repeats (song)" with a fixed 8 s window. Added after the first
                  output: the aligned stretch was 1-21 s long, and short stretches repeat
                  more, so the two counts above are mixed up with how the hum aligned.
  voiced % trim   voiced share between the first and last voiced frame (no end silence)
  voiced %        10 ms frames with periodicity > 0.5, over the whole recording
  wobble          std of pitch in each fully voiced 200 ms window, median, semitones
                  (higher = less stable; note changes inside a window count too)
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

import demo_eval
import demo_private as dp
from humtosong import contour, pitch
from humtosong.dtw import subseq_cost
from humtosong.match import BASE
from humtosong.paths import DATA

REPEAT_TOL = 0.5   # semitones
WOBBLE_WIN = 20    # 10 ms frames


def align(q: np.ndarray, ref: np.ndarray) -> tuple[float, int, int]:
    """Subsequence DTW with backtracking -> (cost / len(q), start, end exclusive)."""
    n, m = len(q), len(ref)
    d = np.full((n + 1, m + 1), np.inf)
    start = np.zeros((n + 1, m + 1), dtype=np.int64)
    d[0] = 0.0
    start[0] = np.arange(m + 1)
    for i in range(1, n + 1):
        local = np.abs(q[i - 1] - ref)
        for j in range(1, m + 1):
            best, s = d[i - 1, j - 1], start[i - 1, j - 1]
            if d[i - 1, j] < best:
                best, s = d[i - 1, j], start[i - 1, j]
            if d[i, j - 1] < best:
                best, s = d[i, j - 1], start[i, j - 1]
            d[i, j] = local[j - 1] + best
            start[i, j] = s
    end = int(np.argmin(d[n, 1:])) + 1
    return float(d[n, end] / n), int(start[n, end]), end


def count_repeats(segment: np.ndarray, ref: np.ndarray, tol: float = REPEAT_TOL) -> int:
    """Non-overlapping places in ref that match segment (transposition ignored)."""
    L = len(segment)
    w = np.lib.stride_tricks.sliding_window_view(ref, L)
    w = w - np.median(w, axis=1, keepdims=True)
    err = np.abs(w - (segment - np.median(segment))).mean(axis=1)
    taken: list[int] = []
    for i in np.argsort(err, kind="stable"):
        if err[i] > tol:
            break
        if all(abs(int(i) - j) >= L for j in taken):
            taken.append(int(i))
    return len(taken)


def song_repeats(ref: np.ndarray, L: int, hop: int = 20) -> float:
    return float(np.median([count_repeats(ref[s:s + L], ref) for s in range(0, len(ref) - L + 1, hop)]))


def wobble(f0: np.ndarray, voiced: np.ndarray, win: int = WOBBLE_WIN) -> float:
    if len(f0) < win:
        return float("nan")
    semi = 12 * np.log2(np.where(voiced, f0, 1.0))
    full = np.lib.stride_tricks.sliding_window_view(voiced, win).all(axis=1)
    if not full.any():
        return float("nan")
    return float(np.median(np.lib.stride_tricks.sliding_window_view(semi, win)[full].std(axis=1)))


def auc(low: np.ndarray, high: np.ndarray) -> float:
    """Chance that a value from `high` exceeds one from `low` (ties half); 0.5 = no separation."""
    diff = high[:, None] - low[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def build_rows() -> list[dict]:
    import mido

    from humtosong.service.engine import Engine
    from humtosong.service.settings import Settings

    run = json.loads((DATA / "results" / "demo_eval_hums.json").read_text(encoding="utf-8"))
    ids, conts = demo_eval.demo_refs()
    index = {s: i for i, s in enumerate(ids)}
    cands = {r["id"]: r for r in json.loads(dp.CANDIDATES.read_text(encoding="utf-8"))["songs"] if r["usable"]}
    decoder = Engine(Settings.from_env())
    np.random.seed(0)  # torchcrepe dithers pitch with numpy's global generator
    rows = []
    for used, rank in zip(run["used"], run["ranks"]["A"]):
        sid = used["song"]
        wav = decoder.decode((DATA / "demo_hums" / used["file"]).read_bytes())
        f0, per = pitch.extract(wav, "tiny")
        voiced = (per > BASE["thr"]) & (f0 > 0)
        q = contour.query_contour(f0, per, thr=BASE["thr"], min_run=BASE["min_run"]).astype(np.float64)
        ref = np.asarray(conts[index[sid]], dtype=np.float64)
        cost, shift = min((align(q + s, ref)[0], s) for s in demo_eval.SHIFTS_4)
        cost, a, b = align(q + shift, ref)
        assert np.isclose(cost, subseq_cost(q + shift, ref), rtol=1e-4), "alignment differs from the matcher"
        notes = dp.read_tracks(dp.MELODY / f"{sid}.mid")[0]["notes"]
        track = dp.track_summary(cands[sid], notes, mido.MidiFile(dp.MIDI_ROOT / cands[sid]["source"], clip=True).length)
        rows.append({
            "rank": rank, "id": sid, "song": f"{track['artist']} - {track['title']}", "style": used["part"],
            "track": track["track"], "instrument": track["instrument"], "guessed_track": track["guess"],
            "sounding_pct": track["sounding_pct"], "range_st": int(notes[:, 2].max() - notes[:, 2].min()),
            "repeats_est": count_repeats(ref[a:b], ref), "repeats_song": song_repeats(ref, b - a),
            "repeats_8s": song_repeats(ref, round(8 / contour.FRAME)),
            "segment_s": round((b - a) * contour.FRAME, 1), "segment_at": dp.mmss(a * contour.FRAME),
            "voiced_pct": round(100 * float(voiced.mean())),
            "voiced_trim_pct": round(100 * float(voiced[np.flatnonzero(voiced)[0]:np.flatnonzero(voiced)[-1] + 1].mean())),
            "wobble_st": round(wobble(f0, voiced), 2),
            "voiced_s": used["voiced_sec"], "true_song_cost": round(cost, 2), "key_shift": int(shift),
        })
    return sorted(rows, key=lambda r: (r["rank"], r["id"]))


COLS = (("rank", "rank"), ("song", "song"), ("style", "hum style"), ("track", "track name"),
        ("instrument", "instrument"), ("sounding_pct", "sounding %"), ("range_st", "range (st)"),
        ("repeats_est", "repeats (est.)"), ("repeats_song", "repeats (song)"),
        ("repeats_8s", "repeats (8 s)"), ("segment_s", "aligned s"), ("voiced_pct", "voiced %"), ("wobble_st", "wobble (st)"))
FEATURES = ("sounding_pct", "range_st", "repeats_est", "repeats_song", "repeats_8s", "segment_s",
            "voiced_pct", "voiced_trim_pct", "wobble_st", "voiced_s")


def main() -> int:
    rows = build_rows()
    out = DATA / "results" / "hum_table"
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| " + " | ".join(h for _, h in COLS) + " |", "|" + "---|" * len(COLS)]
    lines += ["| " + " | ".join(str(r[k]).replace("|", "/") for k, _ in COLS) + " |" for r in rows]
    low = [r for r in rows if r["rank"] <= 2]
    high = [r for r in rows if r["rank"] >= 50]
    stats = [f"rank 1-2: {len(low)} hums, {len({r['id'] for r in low})} songs; "
             f"rank 50+: {len(high)} hums, {len({r['id'] for r in high})} songs; "
             f"in between: {len(rows) - len(low) - len(high)} hums",
             "feature        median[min,max] 1-2        median[min,max] 50+        AUC"]
    for f in FEATURES:
        x, y = (np.array([r[f] for r in g], dtype=float) for g in (low, high))
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]  # wobble is undefined for very broken hums
        fmt = lambda v: f"{np.median(v):g} [{v.min():g}, {v.max():g}]"
        stats.append(f"{f:14s} {fmt(x):26s} {fmt(y):26s} {auc(x, y):.2f}  n={len(x)}/{len(y)}")
    for label, g in (("1-2", low), ("50+", high)):
        styles = {s: sum(r["style"] == s for r in g) for s in ("chorus", "verse", "other")}
        stats.append(f"{label}: styles {styles}, guessed melody track {sum(r['guessed_track'] for r in g)}/{len(g)}")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n\n```\n" + "\n".join(stats) + "\n```\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines + [""] + stats))
    print(f"-> {out}.md / .csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
