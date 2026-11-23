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
