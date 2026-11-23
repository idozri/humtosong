# RESULTS log

## 2026-11-23 Day 1: data download
- MIR-QBSH: FAILED. All guessed mirlab.org URLs return 404 (mirlab.org root is a placeholder page). Need a mirror or a copy from the instructor/Roger Jang.
- HumTrans: see below once the download finishes.

## 2026-11-23 Decision: HumTrans is the primary benchmark
- MIR-QBSH dropped (unavailable). All baseline numbers will come from the HumTrans test split (769 queries, official split). PLAN.md updated.
- Consequence: single-dataset results; no 48-song benchmark comparison. MTG-QBH stays for the laptop-microphone test.
- Added `src/humtosong/eval.py` (Top-1/5/10, MRR) with unit tests. No experiment numbers yet.

## 2026-11-23 HumTrans downloaded and verified
- Direct download from this PC stalled (~1 MB/s, 0-byte partial file). all_wav.zip was downloaded on another machine and copied over (size matched exactly: 14,685,583,595 bytes); added `--wav-zip` to download.py.
- Loader check: 14,614 wav, 14,614 midi, 14,614 paired, 0 wav without midi, 0 midi without wav (matches the README count).
- Official split coverage: TRAIN 13,080 / VALID 765 / TEST 769, all present with both wav and midi.

## 2026-11-23 Reference set and split overlap (`python -m humtosong.reference`)
**Deduplicated reference set**
- 14,614 label MIDIs collapse to **1,000 unique (music, segment) songs** (500 music IDs x 2 segments). Written to `data/reference_set.json` (gitignored).
- Files of one song are the same melody: constant octave transposition (`D` = -12, `DD` = -24, `U` = +12) and different tick resolution (480 vs 1024 per beat). Verified for all 1,000 songs (same note count, same onsets in beats within 0.01 beat, one constant pitch offset). 0 inconsistent songs.
- Canonical file per song: the untouched original (no suffix); if none exists, the fewest shifts. 158 songs have only shifted variants. This does not matter for a key-independent contour.

**Train/test overlap**
| Split | Queries | Songs | Songs also in TRAIN | Queries whose song is in TRAIN | Music IDs also in TRAIN |
|---|---|---|---|---|---|
| TRAIN | 13,080 | 895 | - | - | - |
| VALID | 765 | 50 | 0 | 0 | 0 of 25 |
| TEST | 769 | 55 | 0 | 0 | 0 of 25 |
- The official split is disjoint by song: no TEST (or VALID) song appears in TRAIN, and TEST and VALID share none either. There is no leakage.

**Consequences for the experiments**
- The baseline uses no training, so leakage does not affect it. It matters only for the optional neural stage, where the split is already clean.
- The TEST queries cover only **55 distinct songs**. Reference database for the main evaluation: all 1,000 songs (945 distractors per query). The database-size experiment can grow from 55 (test songs only) to 1,000.
- 769 queries over 55 songs means about 14 queries per song from 10 people, so per-song and per-person error analysis is possible, but song-level confidence intervals will be wide.

## 2026-11-23 Baseline v0: CREPE-tiny -> relative contour -> DTW, VALID split
**Pitch extraction** (`python -m humtosong.pitch VALID TEST --model tiny`; torchcrepe, CPU, 16 cores, 10 ms hop, viterbi; raw f0 + periodicity cached in `data/pitch/tiny/`, reruns free; TRAIN deliberately not extractable)
- **CREPE-tiny: ~0.3 s for a 5 s clip (~0.06x real time).** CREPE-full: ~6.6 s for the same 5 s clip (1.35x real time; 15-25 s/file on 12 s VALID clips, first file 52 s with warm-up). Full over VALID+TEST would take ~7 h, so **the baseline uses tiny**. Full-vs-tiny accuracy is NOT measured yet (5 VALID files extracted with full, nothing else).
- Measured on the full runs (CREPE only, excluding wav read): VALID 765 files 1.03 s/file (median 0.95), TEST 769 files 1.05 s/file (median 0.99), mean audio 14.1-14.3 s, real-time factor 0.07x. All 1,534 files cached. (An earlier note here blaming I/O was wrong.)

**Method** (`contour.py`, `dtw.py`, `match.py`)
- Query: voiced = periodicity > 0.5; trim leading/trailing unvoiced; hold last pitch through internal gaps; 5-frame median filter; average to 50 ms; subtract median (key- and octave-independent).
- Reference: MIDI -> seconds via tempo map, hold each note until the next onset, start at first onset, 50 ms grid, subtract median. 1,000 canonical songs (5-30 s, median 12.6 s).
- Matching: full-sequence DTW, |a-b| cost, steps (1,0)/(0,1)/(1,1), cost / (len_q + len_ref). No band, no tempo normalisation, no key search. 0.01 s per query against all 1,000 refs (numba, parallel).
- Nothing tuned: every parameter above is a first guess, run once.

**VALID results** (765 queries, 50 songs, 1,000-song database; CI = 95% percentile bootstrap resampling the 50 songs, 2,000 draws)
| Metric | Value | 95% CI over songs |
|---|---|---|
| Top-1 | 0.817 | [0.762, 0.866] |
| Top-5 | 0.876 | [0.836, 0.912] |
| Top-10 | 0.893 | [0.857, 0.926] |
| MRR | 0.847 | [0.803, 0.887] |

**Error analysis:** 140 Top-1 errors. In 10 of them (7.1%) the wrong answer is the other segment of the same music ID (chance for that would be 0.1%, so it is ~70x over-represented but not the main failure mode). Counting either segment as correct, Top-1 = 0.830 (+1.3 pt).
- Caveat: the reference MIDI of a query's song is derived from the same dataset labels (one canonical file per song, possibly from a different person than the query). This is the standard HumTrans setup but is easier than an external reference collection.
- Not yet looked at: which songs/people fail, query length effect, whether the 18% failures are octave/voicing errors or tempo. TEST has not been scored (kept untouched until the method is frozen).
