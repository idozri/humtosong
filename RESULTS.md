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
