"""Diagnosis for own-voice takes: why the frozen matcher ranked the true song low. Local, diagnostic only.

Nothing here changes matching, the reference set or the service. The ranking is frozen-v1
(candidate A of scripts/demo_eval.py) against the private demo set (data/demo_private), the same
set and matcher the own-voice experiments in RESULTS.md used.

  python scripts/diagnose_hum.py show <take file name in data/demo_hums>   # one take, as text
  python scripts/diagnose_hum.py backfill      # run the tool on takes that have no results row yet
  python scripts/diagnose_hum.py reliability   # per-song table -> data/demo_hums/reliability.csv

Written under data/ (gitignored):
  data/demo_hums/results.csv      one row per take: rank, winner, costs, and the full report as JSON
  data/demo_hums/reliability.csv  per song: hums, found at rank 1

Wording rule: causes are "most likely causes, ranked by evidence", never "the cause".
"""
from __future__ import annotations

import csv
import json
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import demo_eval as de  # noqa: E402  Matcher: candidate A = frozen-v1, B = key search +-12
import demo_private as dp  # noqa: E402
import hum_table as ht  # noqa: E402  wobble and count_repeats, same definitions as RESULTS 2026-11-29
from humtosong import contour, pitch  # noqa: E402
from humtosong.match import BASE  # noqa: E402
from humtosong.paths import DATA  # noqa: E402
from humtosong.service import feedback, refset  # noqa: E402
from humtosong.service.engine import Engine, ServiceError  # noqa: E402
from humtosong.service.settings import Settings  # noqa: E402

THR = BASE["thr"]
MIN_RUN = BASE["min_run"]
SHIFTS_4 = de.SHIFTS_4
FOUND_RANK = 1
RESULTS = DATA / "demo_hums" / "results.csv"
RELIABILITY = DATA / "demo_hums" / "reliability.csv"

# Limits fixed before looking at any take. They are NOT fitted to the own hums.
LIMITS = {"voiced_share": feedback.TIP_BELOW, "snr_db": 20.0, "loudness_dbfs": -30.0,
          "octave_per_10s": 3.0, "wobble_st": 0.5, "tempo_low": 0.75, "tempo_high": 1.33,
          "repeats": 3, "sounding_pct": 40.0}
# How well each measure separated found (rank 1-2) from missed (rank 50+) own hums: AUC, 0.5 = none
# (RESULTS.md 2026-11-29, 5 vs 15 hums). Only used to order causes that are flagged; a weak prior.
PRIOR_AUC = {"voiced_share": 0.07, "reference": 0.19, "aligned_part": 0.67, "wobble": 0.56}
# Single changes that are tested as rescues (diagnostic only). Each maps to the check it addresses.
RESCUES = (
    ("key_shift_12", "key search widened to +-12 semitones", ("octave_spikes",)),
    ("gap_fill", "unvoiced gaps up to 0.3 s filled by interpolation", ("voiced_share",)),
    ("silence_trim", "voiced frames 20 dB below the loud parts dropped", ("loudness_noise",)),
    ("octave_fold", "pitch folded to within 6 semitones of its local median", ("octave_spikes",)),
)
RESULT_COLS = ("file", "date", "song_id", "song_label", "part", "style", "voiced_share", "true_rank",
               "winner_song", "winner_label", "true_cost", "winner_cost", "query_sec", "snr_db",
               "loudness_dbfs", "report_json")
NOTE = ("Evidence: each measure against a limit fixed before looking at any take, plus how well that "
        "measure separated found and missed own hums (RESULTS 2026-11-29; only 5 vs 15 hums). "
        "The rank is one run: CREPE's random dither moves it between runs (see `seeds`), so read "
        "any single rank as approximate. Diagnostic only: the service is unchanged.")


# ----------------------------------------------------------------------------- pure helpers
def octave_events(f0: np.ndarray, per: np.ndarray, thr: float = THR) -> dict:
    """Octave jumps (consecutive voiced frames 11-13 semitones apart) and spikes (voiced frames
    6+ semitones from their local median over 21 voiced frames). The two counts may overlap."""
    idx = np.flatnonzero((per > thr) & (f0 > 0))
    sec = len(idx) * 0.01
    if len(idx) < 3:
        return {"jumps": 0, "spikes": 0, "per_10s": None, "voiced_sec": round(sec, 2)}
    semi = 69 + 12 * np.log2(f0[idx] / 440.0)
    step = np.abs(np.diff(semi))
    jumps = int(np.sum((np.diff(idx) <= 3) & (step >= 11) & (step <= 13)))
    local = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(semi, 10, mode="edge"), 21), axis=1)
    spikes = int(np.sum(np.abs(semi - local) >= 6))
    return {"jumps": jumps, "spikes": spikes, "per_10s": round((jumps + spikes) / sec * 10, 2),
            "voiced_sec": round(sec, 2)}


def fold_octaves(f0: np.ndarray, per: np.ndarray, thr: float = THR) -> tuple[np.ndarray, np.ndarray]:
    """Rescue variant: every voiced frame moved by whole octaves to lie within 6 semitones of its local median."""
    idx = np.flatnonzero((per > thr) & (f0 > 0))
    out = f0.copy()
    if len(idx) < 3:
        return out, per
    semi = 69 + 12 * np.log2(f0[idx] / 440.0)
    local = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(semi, 10, mode="edge"), 21), axis=1)
    out[idx] = 440.0 * 2.0 ** ((semi - 12 * np.round((semi - local) / 12) - 69) / 12)
    return out, per


def fill_short_gaps(f0: np.ndarray, per: np.ndarray, max_frames: int = 30, thr: float = THR):
    """Rescue variant: unvoiced gaps of 1..max_frames (0.3 s) between voiced frames are filled by
    interpolating pitch in log-frequency. Longer gaps are left alone (the matcher holds the last pitch)."""
    idx = np.flatnonzero((per > thr) & (f0 > 0))
    out_f, out_p = f0.copy(), per.copy()
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_frames + 1:
            x = np.arange(a, b + 1)
            out_f[a:b + 1] = 2.0 ** np.interp(x, [a, b], np.log2([f0[a], f0[b]]))
            out_p[a + 1:b] = 1.0
    return out_f, out_p


def drop_quiet_frames(per: np.ndarray, wav: np.ndarray, drop_db: float = 20.0) -> np.ndarray:
    """Rescue variant: 10 ms frames more than drop_db below the take's 90th-percentile level become
    unvoiced. Frames are matched to CREPE output by index (both 10 ms), which is approximate."""
    m = len(wav) // 160
    if m == 0:
        return per.copy()
    x = wav[: m * 160].astype(np.float64).reshape(m, 160)
    db = 20 * np.log10(np.sqrt((x ** 2).mean(axis=1)) + 1e-9)
    db = np.pad(db, (0, max(0, len(per) - m)), constant_values=-96.0)[: len(per)]
    out = per.copy()
    out[db < np.percentile(db, 90) - drop_db] = 0.0
    return out


def tempo_ratio(span_sec: list[float], query_frames: int) -> float:
    """Reference frames covered by the best alignment divided by query frames. >1: the hum is faster."""
    return (span_sec[1] - span_sec[0]) / (query_frames * contour.FRAME)


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _check(cid: str, name: str, value: str, flagged: bool, text_flag: str, text_ok: str) -> dict:
    return {"id": cid, "name": name, "value": value, "flag": bool(flagged),
            "text": _sentence(text_flag if flagged else text_ok)}


def format_report(report: dict) -> str:
    """Plain text for the terminal (the page renders the same dict)."""
    if report.get("no_pitch"):
        return "No pitch found in this take: the true song was not ranked."
    lines = [f"True song: rank {report['rank']} (cost {report['true']['cost']}). "
             f"Winner: {report['winner']['label']} (cost {report['winner']['cost']})."]
    if report["found"]:
        return lines[0]
    lines += ["", "Evidence checks:"]
    lines += [f"  [{'!' if c['flag'] else ' '}] {c['name']}: {c['value']}. {c['text']}" for c in report["checks"]]
    lines += ["", "Most likely causes, ranked by evidence:"]
    lines += [f"  {i}. {c['text']}" for i, c in enumerate(report["causes"], 1)] or ["  none of the measured checks is outside its limit"]
    lines += ["", "What would have rescued it (diagnostic only, one change at a time):"]
    lines += [f"  {r['name']}: rank {r['rank']} ({r['effect']})" for r in report["rescues"]]
    lines += ["", NOTE]
    return "\n".join(lines)


def rank_causes(checks: list[dict], rescue_rank: dict, base_rank: int) -> list[dict]:
    """Most likely causes, best evidence first.

    A check is a cause if it is flagged, or if a single change addressing it moved the true song up
    (a helping change is evidence even when its check is inside its limit). Score = 1 if flagged
    + prior separation (|AUC - 0.5| from own hums, 0 if unknown) + rescue bonus (2 if the change
    reached rank 5 or better, 1 if it only moved the true song up)."""
    causes = []
    for c in checks:
        helped = [(rescue_rank[rid], name) for rid, name, addresses in RESCUES
                  if c["id"] in addresses and rescue_rank.get(rid) is not None and rescue_rank[rid] < base_rank]
        if not c["flag"] and not helped:
            continue
        best = min(helped, default=None)
        text = c["text"]
        if best is not None and c["flag"]:
            text += f" A single change ({best[1]}) would have moved the true song to rank {best[0]}."
        elif best is not None:
            text = (f"{best[1][0].upper() + best[1][1:]} would have moved the true song from rank {base_rank} "
                    f"to {best[0]}, although the {c['name']} check is within its limit.")
        bonus = 0 if best is None else 2 if best[0] <= 5 else 1
        score = (1 if c["flag"] else 0) + abs(PRIOR_AUC.get(c["id"], 0.5) - 0.5) + bonus
        causes.append({"check": c["id"], "name": c["name"], "score": round(score, 2), "text": text})
    return sorted(causes, key=lambda c: -c["score"])


# ----------------------------------------------------------------------------- the tool
def _usable_candidates() -> dict:
    path = dp.CANDIDATES
    if not path.is_file():
        return {}
    return {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))["songs"] if r.get("usable")}


class Diagnoser:
    """Frozen-v1 over the demo set, plus the diagnosis for takes the true song was not ranked first in."""

    def __init__(self):
        self.ref = refset.load(DATA / "demo_private")
        self.conts = [self.ref.flat[self.ref.offsets[i]:self.ref.offsets[i + 1]] for i in range(len(self.ref.songs))]
        self.matcher = de.Matcher(self.conts)
        self.index = {s.id: i for i, s in enumerate(self.ref.songs)}
        self.decoder = Engine(Settings.from_env())   # decode() only; the service reference set is not loaded
        self.cands = _usable_candidates()
        self.lock = threading.Lock()

    def _label(self, i: int) -> str:
        s = self.ref.songs[i]
        return s.label or s.id

    def _score(self, f0, per, t: int, wide: bool = False):
        """(class rank of song t, index of the top song) for a take; (None, None) if no pitch is left."""
        q = contour.query_contour(f0, per, thr=THR, min_run=MIN_RUN).astype(np.float64)
        if len(q) == 0:
            return None, None
        cost = self.matcher.cost("B" if wide else "A", q)
        return self.matcher.rank(cost, t), int(np.argmin(cost))

    def take(self, audio: bytes, song_id: str, seed: int = 0) -> tuple[dict, dict]:
        """-> (flat result for the results table, report). Raises ServiceError for undecodable audio.
        seed fixes torchcrepe's dither (it changes the pitch track by a few Hz; see `seeds`)."""
        t = self.index[song_id]
        wav = self.decoder.decode(audio)
        with self.lock:
            np.random.seed(seed)
            f0, per = pitch.extract(wav, "tiny")
        share = feedback.voiced_share(f0, per)
        qual = feedback.quality(wav, f0, per)
        flat = {"voiced_share": round(share, 3), "query_sec": round(qual["voiced_sec"], 2),
                "snr_db": qual["snr_db"], "loudness_dbfs": qual["loudness_dbfs"]}
        q = contour.query_contour(f0, per, thr=THR, min_run=MIN_RUN).astype(np.float64)
        if len(q) == 0:
            flat.update(true_rank=None, winner_song=None, winner_label=None, true_cost=None, winner_cost=None)
            return flat, {"no_pitch": True, "found": False, "rank": None, "true": {"song_id": song_id}}
        cost = self.matcher.cost("A", q)
        rank = self.matcher.rank(cost, t)
        top = int(np.argmin(cost))
        winner = {"song_id": self.ref.songs[top].id, "label": self._label(top), "cost": round(float(cost[top]), 4)}
        true = {"song_id": song_id, "label": self._label(t), "cost": round(float(cost[t]), 4)}
        flat.update(true_rank=rank, winner_song=winner["song_id"], winner_label=winner["label"],
                    true_cost=true["cost"], winner_cost=winner["cost"])
        report = {"no_pitch": False, "found": rank == FOUND_RANK, "rank": rank, "true": true, "winner": winner}
        if rank > FOUND_RANK:
            with self.lock:
                report.update(self._diagnose(wav, f0, per, q, qual, t, rank))
        return flat, report

    def _reference_info(self, sid: str):
        cand = self.cands.get(sid)
        if cand is None:
            return None
        try:
            notes = dp.read_tracks(dp.MELODY / f"{sid}.mid")[0]["notes"]
            import mido
            song_sec = mido.MidiFile(dp.MIDI_ROOT / cand["source"], clip=True).length
            return dp.track_summary(cand, notes, song_sec)
        except (OSError, ValueError, IndexError, KeyError):
            return None

    def _diagnose(self, wav, f0, per, q, qual, t: int, rank: int) -> dict:
        conts = self.conts[t]
        song_sec = len(conts) * contour.FRAME
        voiced = (per > THR) & (f0 > 0)
        al = feedback.best_alignment(q, conts, SHIFTS_4, False)
        a, b = (round(x / contour.FRAME) for x in al["reference_span_sec"])
        b = max(b, a + 1)
        ratio = tempo_ratio([a * contour.FRAME, b * contour.FRAME], len(q))
        repeats = ht.count_repeats(conts[a:b], conts)
        oct_ = octave_events(f0, per)
        wob = ht.wobble(f0, voiced)
        share = feedback.voiced_share(f0, per)
        ref = self._reference_info(self.ref.songs[t].id)
        span = (dp.mmss(a * contour.FRAME), dp.mmss(b * contour.FRAME))
        covers = round(100 * (b - a) / len(conts))
        snr, loud, noise = qual["snr_db"], qual["loudness_dbfs"], qual["noise_dbfs"]
        lim = LIMITS

        checks = [
            _check("voiced_share", "voiced share", f"{100 * share:.0f}%",
                   share < lim["voiced_share"],
                   f"only {100 * share:.0f}% of the take is clear pitch; the matcher needs about {100 * lim['voiced_share']:.0f}% or more.",
                   f"{100 * share:.0f}% of the take is clear pitch."),
            _check("loudness_noise", "loudness and noise",
                   f"loud {loud} dBFS, noise {noise} dBFS, SNR {snr} dB",
                   (snr is not None and snr < lim["snr_db"]) or (loud is not None and loud < lim["loudness_dbfs"]),
                   f"quiet or noisy: SNR {snr} dB (limit {lim['snr_db']:g}) or loudness {loud} dBFS (limit {lim['loudness_dbfs']:g}).",
                   f"loud enough and clean: SNR {snr} dB."),
            _check("octave_spikes", "octave jumps and spikes",
                   f"{oct_['jumps']} jumps, {oct_['spikes']} spikes, {oct_['per_10s']} per 10 s",
                   oct_["per_10s"] is not None and oct_["per_10s"] >= lim["octave_per_10s"],
                   f"pitch jumped an octave or spiked {oct_['per_10s']} times per 10 s of sound; each one is a wrong note to the contour.",
                   "no octave jumps or spikes beyond the limit."),
            _check("wobble", "pitch wobble",
                   "too short to measure" if np.isnan(wob) else f"{wob:.2f} semitones",
                   not np.isnan(wob) and wob >= lim["wobble_st"],
                   f"pitch moves about {wob:.2f} semitones inside steady notes; the matcher expects steadier pitch.",
                   "pitch is steady enough." if not np.isnan(wob) else "too short to measure."),
            _check("tempo", "tempo stretch of the best alignment",
                   f"ratio {ratio:.2f}",
                   not lim["tempo_low"] <= ratio <= lim["tempo_high"],
                   f"in the best alignment the hum is about {abs(ratio - 1) * 100:.0f}% "
                   f"{'faster' if ratio > 1 else 'slower'} than the recording.",
                   f"tempo within {abs(ratio - 1) * 100:.0f}% of the recording."),
            _check("aligned_part", "best-aligned part of the song",
                   f"{span[0]}-{span[1]}, {covers}% of the song, repeats {repeats} times",
                   repeats >= lim["repeats"],
                   f"the best-matching stretch ({span[0]}-{span[1]}) appears {repeats} times in this song, so the match is ambiguous.",
                   f"the best-matching stretch ({span[0]}-{span[1]}) is {covers}% of the song and appears {repeats} times."),
        ]
        if ref is None:
            checks.append(_check("reference", "reference quality", "details unavailable", False, "", "reference details not available for this song."))
        else:
            sounding = ref["sounding_pct"]
            guessed = ref["track"] == "(unnamed)" or ref.get("guess")
            checks.append(_check("reference", "reference quality",
                                 f"melody track sounds {sounding}% of the song; instrument: {ref['instrument']}",
                                 sounding < lim["sounding_pct"] or bool(guessed),
                                 f"the reference melody sounds only {sounding}% of the song or its track is unnamed; the reference may be the wrong line.",
                                 f"the reference melody sounds {sounding}% of the song (instrument: {ref['instrument']})."))

        # rescues: each change on its own, the whole catalogue re-scored, the true song's rank reported
        base_rank = rank
        fold_f, fold_p = fold_octaves(f0, per)
        gap_f, gap_p = fill_short_gaps(f0, per)
        variants = {
            "key_shift_12": (f0, per, True),
            "gap_fill": (gap_f, gap_p, False),
            "silence_trim": (f0, drop_quiet_frames(per, wav), False),
            "octave_fold": (fold_f, fold_p, False),
        }
        rescues, rescue_rank = [], {}
        for rid, name, _ in RESCUES:
            f_, p_, wide = variants[rid]
            r, top = self._score(f_, p_, t, wide)
            rescue_rank[rid] = r
            effect = "no pitch left" if r is None else "better" if r < base_rank else "same" if r == base_rank else "worse"
            rescues.append({"id": rid, "name": name, "rank": r,
                            "winner": None if top is None else self._label(top), "effect": effect})

        # Causes: flagged checks, plus checks whose single change helped even though the check is inside its
        # limit (a helping change is evidence too). Score = flagged (1) + prior separation + rescue bonus
        # (2 if the change reached rank 5 or better, 1 if it only moved the true song up).
        causes = rank_causes(checks, rescue_rank, base_rank)
        return {"checks": checks, "causes": causes, "rescues": rescues,
                "alignment": {"key_shift": al["key_shift"], "span": list(span), "covers_pct": covers,
                              "tempo_ratio": round(ratio, 3), "repeats": repeats},
                "note": NOTE}


# ----------------------------------------------------------------------------- results table
def append_result(path: Path, row: dict, report: dict | None) -> None:
    """One CSV row per take; the header is written once. Used by the recorder and by backfill."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.is_file()
    flat = {k: row.get(k) for k in RESULT_COLS if k != "report_json"}
    flat.update(song_label=f"{row.get('artist')} - {row.get('title')}", report_json=json.dumps(report, ensure_ascii=False) if report else "")
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS)
        if new:
            w.writeheader()
        w.writerow({k: "" if flat.get(k) is None else flat.get(k) for k in RESULT_COLS})


def read_results(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def reliability(rows: list[dict]) -> list[dict]:
    """Per song: how many takes, and how many were found at rank 1."""
    per: dict[str, dict] = {}
    for r in rows:
        s = per.setdefault(r["song_id"], {"song_id": r["song_id"], "label": r.get("song_label", ""), "hummed": 0, "rank1": 0})
        s["hummed"] += 1
        s["rank1"] += int(r.get("true_rank") == str(FOUND_RANK))
    return sorted(per.values(), key=lambda s: (-s["hummed"], s["song_id"]))


def write_reliability(rows: list[dict], path: Path = RELIABILITY) -> list[dict]:
    table = reliability(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["song_id", "label", "hummed", "rank1"])
        w.writeheader()
        w.writerows(table)
    return table


def read_manifest(out: Path) -> list[dict]:
    p = out / "manifest.jsonl"
    if not p.is_file():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if (out / r["file"]).is_file():
                rows.append(r)
    return rows


# ----------------------------------------------------------------------------- command line
def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backfill", help="run the tool on takes without a results row")
    sub.add_parser("reliability", help="per-song table: hummed N times, found at rank 1: k")
    sh = sub.add_parser("show", help="diagnosis of one take")
    sh.add_argument("file")
    sd = sub.add_parser("seeds", help="rank of every take under CREPE dither seeds 0..N-1 -> seed_spread.csv")
    sd.add_argument("n", type=int, nargs="?", default=5)
    a = ap.parse_args(argv)
    out = DATA / "demo_hums"
    if a.cmd == "reliability":
        table = write_reliability(read_results(RESULTS))
        print("| song | hummed | found at rank 1 |\n|---|---|---|")
        print("\n".join(f"| {s['label'] or s['song_id']} | {s['hummed']} | {s['rank1']} |" for s in table))
        total, k = sum(s["hummed"] for s in table), sum(s["rank1"] for s in table)
        print(f"\n{total} takes, {len(table)} songs, found at rank 1: {k}/{total}  -> {RELIABILITY}")
        return 0
    bench = Diagnoser()
    if a.cmd == "show":
        song = a.file.split("__")[0]
        flat, report = bench.take((out / a.file).read_bytes(), song)
        print(format_report(report))
        return 0
    if a.cmd == "seeds":
        rows = []
        for r in read_manifest(out):
            ranks = []
            for seed in range(a.n):
                try:
                    flat, _ = bench.take((out / r["file"]).read_bytes(), r["song_id"], seed=seed)
                    ranks.append(flat["true_rank"])
                except ServiceError:
                    ranks.append(None)
            rows.append({"file": r["file"], "song_id": r["song_id"], "ranks": ranks})
            print(f"{r['file'][:40]:40s} {ranks}")
        path = out / "seed_spread.csv"
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "song_id"] + [f"seed{s}" for s in range(a.n)])
            w.writerows([[x["file"], x["song_id"], *x["ranks"]] for x in rows])
        spread = [len({k for k in x["ranks"] if k is not None}) > 1 for x in rows]
        print(f"takes whose rank changed with the seed: {sum(spread)}/{len(rows)} -> {path}")
        return 0
    done = {r["file"] for r in read_results(RESULTS)}
    todo = [r for r in read_manifest(out) if r["file"] not in done]
    added = 0
    for r in todo:
        try:
            flat, report = bench.take((out / r["file"]).read_bytes(), r["song_id"])
        except ServiceError as e:   # not decodable: no row, so a later backfill tries it again
            print(f"{r['file']}: skipped ({e.code})")
            continue
        append_result(RESULTS, {**r, **flat}, report)
        added += 1
        print(f"{r['file']}: rank {flat['true_rank']}")
    print(f"backfill: {added} takes added to {RESULTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
