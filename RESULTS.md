# RESULTS log

## 2026-11-23 Day 1: data download
- MIR-QBSH: FAILED. All guessed mirlab.org URLs return 404 (mirlab.org root is a placeholder page). Need a mirror or a copy from the instructor/Roger Jang.
- HumTrans: see below once the download finishes.

## 2026-11-23 Decision: HumTrans is the primary benchmark
- MIR-QBSH dropped (unavailable). All baseline numbers will come from the HumTrans test split (769 queries, official split). PLAN.md updated.
- Consequence: single-dataset results; no 48-song benchmark comparison. MTG-QBH stays for the laptop-microphone test.
- Added `src/humtosong/eval.py` (Top-1/5/10, MRR) with unit tests. No experiment numbers yet.
