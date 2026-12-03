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

## 2026-11-23 VALID error analysis of the baseline (diagnostic only, nothing implemented, TEST untouched)
Code: `python -m humtosong.errors` + `scripts/err_extra_*.py`. Plot (gitignored): `data/results/plots/valid_failure_examples.png`. "Rescue" = failures that reach rank 1 when ONE change is applied to the failures only. It is an **upper bound**: damage to the 625 correct queries is NOT measured.

**Failures: 140/765 (18.3%).** Truth rank: 2 -> 29, 3-5 -> 16, 6-10 -> 13, 11-100 -> 44, >100 -> 38. So ~60% are near misses or mid-list, ~27% are complete misses.

**By person** (strongest effect): M03 35/70 (0.50), M02 32/92 (0.35), M01 .18, F02 .17, F01 .15, M04 .13, M05 .11, F04/F03/F05 .05. M02+M03 = 67 of 140 failures from 162 queries. Failure rate rises as median sung pitch falls (M03 MIDI 48, M02 51 vs F-singers 60-64), and their median DTW cost to the true reference is 0.42-0.49 vs ~0.2 for the F-singers.
- Hypothesis "CREPE-tiny is bad at low voices" tested on 12 failing M03 queries with CREPE-full: only 2/12 reach rank 1 (truth ranks mostly 80-390), 6 improved, 5 got worse. **Tracker size is not the main cause for M03**; the contour itself is far from the reference. n=12, indicative only.

**By song:** 11/50 songs have 0 failures; top 5 songs hold 32% of failures, top 10 hold 51%. 4 songs fail >=50%. 0291_0002 fails 13/13.
- **Evaluation artifact:** 7 of 403 two-segment music IDs have *identical* melodies in segment 1 and 2 (DTW cost 0.0); in VALID only music 0291. Ties are broken by song order, so 0291_0002 always loses to 0291_0001 (9 of the 10 "sibling" errors, and 0291_0001 queries win by tie-break). 31 VALID queries (4%) are affected. The sibling statistic of 7.1% is therefore mostly this one song; the identical references should be merged or ties scored as correct.

**By query length:** not a usable signal. Failure rate by voiced duration: <8 s .20, 8-12 .13, 12-16 .38, 16-20 .05, >20 .10 (non-monotone, confounded by song and person). Every query is 0.85-1.19x the duration of its true reference (dataset property: the query hums the whole segment).

**Likely causes**
| Cause | Evidence | Verdict |
|---|---|---|
| Wrong tempo | 0 failures have query/truth duration ratio outside 0.6-1.6; range is 0.85-1.19 | not a cause for the true reference |
| Wrong-length winner | 93/140 wrong top-1 refs differ >25% in length from the query (79 shorter-than-0.8x, 14 longer than 1.25x) | big contributor; see length-prior note |
| Unvoiced gaps (>25% of voiced span) | 62% of failures vs 30% of successes | strong correlate |
| Octave jumps (>=2% frames folded) | 14% (19) of failures vs 3% of successes; octave folding rescues only 18, just 1 among the flagged ones | minor |
| Low periodicity (mean < 0.7) | 0 failures flagged | flag useless as set, no evidence either way |
| Key/offset (median-centring mismatch) | best shift of -4..+4 semitones per reference rescues 47/140 (22 of the 67 M02+M03) | major |
| Interval compression | scale 0.6-1.1 alone rescues 7/140 | no |
| Unflagged by any signal | 52/140 (37%) | 24 of these rescued by key shift |

**Rescue (rank 1 / top-5 / median rank, was 16):** octave_fold 18/49/16, voicing thr 0.3 14/41/24, **voicing thr 0.7 51/77/4**, **key shift 47/68/7**, length-normalised DTW 19/46/16, shift+scale 32/49/50 (worse than shift alone: a bigger search also lowers the cost of wrong references). Any of the five: 89/140. Uniquely rescued: thr0.7 30, key shift 23, others <=3. thr0.7 and key shift together rescue between 77 and 89 of 140.

**Five examples** (plot): sibling segment (F01_0291_0002_1, the two contours are identical); octave/pickup spike (F01_0256_0002_1_D, rank 2); wrong ref twice the query length (F02_0034_0002_1_D, rank 2); key-offset case (F01_0034_0001_2_D, rank 30); unexplained low male voice (M03_0348_0001_1_DD, rank 900).

**Proposed fixes (not implemented), ranked by expected gain (upper bounds, to be measured on VALID with full Top-1, ideally after the identical references are merged)**
1. Stricter, cleaner voicing: threshold 0.7, plus drop voiced runs shorter than ~100 ms before gap filling. Upper bound +51/765 = +6.7 pt Top-1; risk: it changes every query's contour, so net gain may be much lower.
2. Key-offset search: take the minimum DTW cost over shifts of -4..+4 semitones (10x DTW time, ~0.1 s/query). Upper bound +47/765 = +6.1 pt; targets M02/M03. Risk: also lowers wrong refs' cost.
- Not proposed: a length gate (query length within ~0.8-1.25x of reference). It would probably help most on this benchmark but only because every HumTrans query hums the full segment; the live demo (5-15 s of an arbitrary part) needs subsequence matching, so a gate would inflate the benchmark and not carry to the demo.

## 2026-11-23 VALID: evaluation fix, the two proposed fixes, demo-style crops (TEST untouched)
Code: `python -m humtosong.experiments fixes|crops`, `match.py` (rank_queries), `dtw.py` (subseq_cost, match_all), `contour.py` (min_run). Raw per-query ranks in `data/results/VALID_*.json` (gitignored). All CIs: 95% percentile bootstrap resampling songs, 2,000 draws; "paired" CIs resample the same songs for both systems.
CREPE-tiny, VALID 765 queries, 1,000-song database, unless stated.

### 1. Evaluation fix (not a model change): merge identical reference melodies
- Rule: references whose 50 ms contours are exactly equal (rounded to 0.001 semitone) are one answer. 7 groups of 2 (music 0016, 0028 [segments 2 and 4], 0101, 0128 [segments 1 and 3], 0133, 0291, 0301). Only 0291 occurs in VALID (31 queries). 0072 has DTW cost 0 between its segments but unequal contours (time-stretched copy), so it is NOT merged. Groups are also the bootstrap unit now (49 VALID classes instead of 50 songs).
- Before (song-level, ties to earlier song): Top-1 0.817 [0.762, 0.866], Top-5 0.876, Top-10 0.893, MRR 0.847. Reproduces the earlier run exactly.
- After (merged): **Top-1 0.829 [0.785, 0.871]**, Top-5 0.877 [0.838, 0.913], Top-10 0.893 [0.857, 0.926], MRR 0.853 [0.813, 0.890]. Top-1 errors 140 -> 131; errors whose winner is the other segment of the same music ID 10 -> 1. **This +1.2 pt is a measurement correction, not a model improvement.** All numbers below use the merged evaluation.

### 2. The two proposed fixes on the full query (full-sequence DTW)
Fix 1 = periodicity threshold 0.7 and drop voiced runs < 100 ms (bundled, as proposed; the harm cannot be attributed to either part). Fix 2 = min DTW cost over key shifts -4..+4 semitones (1 semitone steps).
| Config | Top-1 | Top-5 | Top-10 | MRR | ms/query |
|---|---|---|---|---|---|
| base | 0.829 [0.785, 0.871] | 0.877 [0.838, 0.913] | 0.893 [0.857, 0.926] | 0.853 [0.813, 0.890] | 10 |
| fix1 | 0.771 [0.708, 0.830] | 0.842 [0.795, 0.883] | 0.854 [0.814, 0.890] | 0.802 [0.749, 0.852] | 10 |
| fix2 | **0.865 [0.820, 0.907]** | 0.906 [0.869, 0.939] | 0.919 [0.886, 0.949] | 0.885 [0.847, 0.921] | 63 |
| fix1+fix2 | 0.855 [0.814, 0.893] | 0.916 [0.890, 0.941] | 0.936 [0.915, 0.955] | 0.884 [0.853, 0.913] | 63 |

Paired vs base, and what each fix breaks (634 queries were correct, 131 wrong):
| Config | broke (of 634 correct) | fixed (of 131 wrong) | net | dTop-1 [95% CI] | dTop-5 | dMRR |
|---|---|---|---|---|---|---|
| fix1 | **97** | 53 | -44 | -0.058 [-0.117, +0.003] | -0.035 [-0.079, +0.011] | -0.050 [-0.100, 0.000] |
| fix2 | 10 | 38 | +28 | **+0.037 [+0.013, +0.061]** | +0.029 [+0.012, +0.047] | +0.033 [+0.015, +0.052] |
| both | 63 | 83 | +20 | +0.026 [-0.021, +0.075] | +0.039 [+0.001, +0.079] | +0.031 [-0.008, +0.072] |
- **Fix 1 did not help: it made Top-1 worse (-5.8 pt, CI touches 0) and broke 97 correct queries.** The rescue upper bound (51 rescued) ignored this damage, as warned: the stricter threshold changes every contour. Not adopted.
- **Fix 2 helps and is cheap in damage (10 broken)**: +3.7 pt Top-1, CI excludes 0, at 6x DTW time (63 ms/query). Adopted. Its realised gain (+28 net, +38 fixed) is below the 47-query upper bound.
- Combining them is no better than fix 2 alone on Top-1 (0.855 vs 0.865) but best on Top-5/10 (0.916/0.936); Top-1 CI for the delta includes 0. Not adopted (VALID-selected: fix2 chosen on best Top-1; with 49 classes the 1 pt difference between fix2 and both is noise).
- Per-person Top-1 base -> fix2: M03 0.53 -> 0.63, M02 0.65 -> 0.72, M01 .84 -> .86, F01 .87 -> .91, F02 .83 -> .87, F05 .95 -> 1.00, M05 .92 -> .97, others unchanged. The two hardest singers are still the weakest.

### 3. Demo-realistic crops: random 5/8/12 s window of each VALID query, subsequence DTW vs full-sequence DTW
Config: base voicing + fix 2 (key search). The window is drawn inside the voiced span (periodicity > 0.5); spans not longer than the window are used whole, so "cropped" counts are below 765 for long windows: 12 s -> 389/765 truly cropped, 8 s -> 706, 5 s -> 765. Mean query length 10.8 / 7.9 / 4.9 s. 3 random windows per query (seeds 0-2), identical across matchers. Subsequence DTW: open begin and end on the reference, cost / len(query); full query matched with the same steps as before.
| Matcher | Input | Top-1 (mean of 3 seeds; range) | Top-5 | Top-10 | MRR |
|---|---|---|---|---|---|
| full-seq DTW | full query | 0.865 [0.820, 0.907] | 0.906 | 0.919 | 0.885 |
| subseq DTW | full query | 0.837 [0.783, 0.883] | 0.882 | 0.897 | 0.858 |
| subseq DTW | 12 s | 0.850 (0.850-0.851) [0.809, 0.886] | 0.886 | 0.900 | 0.867 |
| subseq DTW | 8 s | 0.827 (0.821-0.833) [0.780, 0.859] | 0.879 | 0.892 | 0.852 |
| subseq DTW | 5 s | **0.669** (0.664-0.672) [0.604, 0.734] | 0.773 | 0.812 | 0.718 |
| full-seq DTW | 12 s | 0.585 (0.576-0.595) [0.478, 0.686] | 0.658 | 0.678 | 0.621 |
| full-seq DTW | 8 s | 0.230 (0.220-0.241) [0.157, 0.332] | 0.319 | 0.348 | 0.276 |
| full-seq DTW | 5 s | 0.013 (0.010-0.014) [0.000, 0.035] | 0.034 | 0.044 | 0.028 |
(CIs in brackets are for seed 0 only; spread across windows is small compared with the CI over songs.)

Paired comparisons (seed 0): subseq vs full-seq DTW on the full query: dTop-1 -0.029 [-0.060, 0.000], dMRR -0.028 [-0.054, -0.006] (the price of open ends). Subseq crop vs full-seq full query: 12 s -0.016 [-0.054, +0.020], 8 s -0.044 [-0.091, +0.005], **5 s -0.193 [-0.276, -0.118]**. Subseq crop vs subseq full query: 12 s +0.013 [-0.026, +0.054], 8 s -0.016 [-0.060, +0.034], 5 s -0.165 [-0.240, -0.091].
- Subsequence DTW is what makes crops usable: at 8 s full-sequence DTW collapses to 0.23 and at 5 s to chance-level 0.01, subsequence keeps 0.83 and 0.67.
- 8-12 s windows are statistically indistinguishable from the full query under the same matcher. 12 s looking marginally above the full query is noise (on the 389 truly cropped queries: 0.815 cropped vs 0.789 uncropped, not significant).
- **5 s is the cliff: -17 pt vs the same matcher on the full query, CI excludes 0.** PLAN.md experiment 3 (query length) now has its first numbers; 5 s hums are the weak point for the demo.
- Caveats: crops are cut from queries that hum a whole reference segment, from the same 10 people; only ±4 semitone key shifts cover the offset between the crop's median and the reference's whole-song median (no extra search added, per the instruction); the matcher/config was chosen on VALID (4 configs compared), so these VALID numbers are slightly optimistic for TEST.
- Not looked at: why 5 s fails (too few notes to disambiguate vs wrong key offset vs repeated motifs); per-person results for crops; reference database size effect.

## 2026-11-24 FROZEN CONFIGURATION `frozen-v1` (written and tagged BEFORE any TEST run)
Demo configuration: **fix 2 (key-offset search) + subsequence DTW, no voicing changes.** Chosen on VALID (RESULTS 2026-11-23); nothing below may change after TEST has been seen. TEST is run once by `python -m humtosong.final`, which refuses to run unless git tag `frozen-v1` is HEAD with tracked files unmodified, and refuses a second run (`data/results/TEST_frozen-v1.md` must not exist). The same code path was dry-run on VALID into a scratch directory and reproduced every VALID number above to 3 decimals (e.g. subseq Top-1 full 0.837, 12 s 0.850, 8 s 0.827, 5 s 0.669; full-DTW 0.865/0.585/0.230/0.013).

**Pitch.** torchcrepe 0.0.24 (torch 2.15.0+cpu), model `tiny`, 16 kHz mono (scipy resample_poly), hop 160 samples (10 ms), fmin 50 / fmax 1000 Hz, viterbi decoder (torchcrepe default), batch 512, CPU. Raw f0 and periodicity cached in `data/pitch/tiny/`.
**Query contour** (`contour.query_contour`, thr=0.5, min_run=0): voiced = periodicity > 0.5 and f0 > 0; trim leading/trailing unvoiced; hold last voiced pitch through gaps; 5-frame running median; average to 50 ms; subtract median (semitones).
**Reference contour** (`contour.midi_contour`): MIDI to seconds with the file's tempo map, hold each note's pitch until the next onset, first onset to last note-off, 50 ms grid, subtract median. 1,000 canonical songs from `data/reference_set.json`. Identical contours (exact equality at 0.001 semitone; 7 groups of 2) merged into one answer; ranks are class-level, bootstrap unit = truth class.
**Matching** (`dtw.match_all`): subsequence DTW (query fully matched, open begin and end on the reference), steps (1,0)/(0,1)/(1,1), local cost |a-b|, cost divided by query length; per-reference cost = minimum over query key shifts -4,-3,...,+4 semitones; rank by ascending cost.
**Crops:** one random window of 5, 8 and 12 s inside the voiced span (periodicity > 0.5) per query, seeds 0, 1, 2; spans not longer than the window are used whole. Comparison rows: full-sequence DTW with the same key search (a reference row, not a candidate).
**Metrics:** Top-1/5/10, MRR; 95% percentile bootstrap over songs (2,000 draws, seed 0); paired bootstrap for differences.
**Environment:** Python 3.14.6 (venv), numpy 2.5.5, scipy 1.18.1, numba 0.68.1, soundfile 0.14.0, mido 1.3.3, torch 2.15.0+cpu, torchcrepe 0.0.24; 16-core CPU.

## 2026-11-24 TEST, run once with tag `frozen-v1` (commit beff517; no code changed after seeing TEST)
Generated by `python -m humtosong.final` (report: `data/results/TEST_frozen-v1.md`, per-query ranks `data/results/TEST_frozen-v1_*.json`, gitignored). Frozen config: CREPE-tiny, base voicing, key search -4..+4, subsequence DTW; full-sequence DTW + key search is a reference row only. TEST = 769 queries, 55 songs, 55 classes, 1,000-song database (993 classes); none of the 7 merged groups contains a TEST song, so the merge does not affect TEST. TEST songs are disjoint from VALID and TRAIN songs, but the same 10 singers appear in all splits (split is by song, not person), so this is NOT an unseen-voice test.

### Summary (mean over 3 seeds; Top-1 range across seeds; CI = seed 0, song-level bootstrap)
| Matcher | Input | Top-1 (range) [CI] | Top-5 | Top-10 | MRR |
|---|---|---|---|---|---|
| subseq | full | 0.810 (0.810-0.810) [0.771, 0.848] | 0.869 | 0.893 | 0.839 |
| subseq | 12.0 | 0.811 (0.808-0.815) [0.776, 0.841] | 0.877 | 0.894 | 0.842 |
| subseq | 8.0 | 0.770 (0.761-0.776) [0.720, 0.815] | 0.840 | 0.860 | 0.802 |
| subseq | 5.0 | 0.580 (0.568-0.598) [0.528, 0.659] | 0.703 | 0.739 | 0.638 |
| full-DTW | full | 0.893 (0.893-0.893) [0.864, 0.920] | 0.921 | 0.938 | 0.907 |
| full-DTW | 12.0 | 0.638 (0.637-0.638) [0.540, 0.730] | 0.699 | 0.729 | 0.668 |
| full-DTW | 8.0 | 0.282 (0.274-0.289) [0.200, 0.381] | 0.364 | 0.399 | 0.325 |
| full-DTW | 5.0 | 0.011 (0.009-0.013) [0.003, 0.018] | 0.052 | 0.082 | 0.039 |

### Paired comparisons (seed 0), song-level bootstrap
- subseq vs full-seq DTW on the full query: dTop-1 -0.083 [-0.107, -0.059], dMRR -0.068 [-0.087, -0.050]
- subseq 12 s crop vs full-seq DTW full query: dTop-1 -0.083 [-0.114, -0.052], dMRR -0.066 [-0.090, -0.040]
- subseq 12 s crop vs subseq full query: dTop-1 +0.000 [-0.026, +0.027], dMRR +0.003 [-0.019, +0.027]
- subseq 8 s crop vs full-seq DTW full query: dTop-1 -0.121 [-0.174, -0.075], dMRR -0.097 [-0.139, -0.061]
- subseq 8 s crop vs subseq full query: dTop-1 -0.038 [-0.092, +0.009], dMRR -0.029 [-0.073, +0.010]
- subseq 5 s crop vs full-seq DTW full query: dTop-1 -0.295 [-0.372, -0.228], dMRR -0.258 [-0.330, -0.198]
- subseq 5 s crop vs subseq full query: dTop-1 -0.212 [-0.290, -0.143], dMRR -0.189 [-0.259, -0.130]

### Per-person Top-1, frozen config (subseq + key search); crops = mean over 3 seeds
| Person | n | full | 12 s | 8 s | 5 s |
|---|---|---|---|---|---|
| F01 | 106 | 0.83 | 0.88 | 0.86 | 0.71 |
| F02 | 86 | 0.91 | 0.93 | 0.88 | 0.72 |
| F03 | 61 | 0.98 | 0.98 | 0.95 | 0.74 |
| F04 | 75 | 0.96 | 0.98 | 0.92 | 0.68 |
| F05 | 33 | 0.82 | 0.85 | 0.88 | 0.62 |
| M01 | 97 | 0.70 | 0.69 | 0.66 | 0.52 |
| M02 | 106 | 0.77 | 0.79 | 0.78 | 0.54 |
| M03 | 58 | 0.47 | 0.34 | 0.26 | 0.16 |
| M04 | 107 | 0.86 | 0.83 | 0.74 | 0.51 |
| M05 | 40 | 0.72 | 0.73 | 0.72 | 0.53 |

frozen config, full query: 146 Top-1 errors; other segment of same music ID: 6
worst songs (full query, Top-1): 0126_0002 0.47 (n=17), 0208_0001 0.50 (n=12), 0047_0002 0.57 (n=14), 0126_0001 0.57 (n=14), 0233_0001 0.59 (n=17)
songs with Top-1 = 1.00: 8/55
truth rank of failures: 2 23, 3-5 22, 6-10 19, 11-100 34, >100 48
empty contours (full query): 0

### TEST vs VALID, frozen config (Top-1; CI over songs)
| Input | VALID (50 songs, 765 q) | TEST (55 songs, 769 q) |
|---|---|---|
| subseq, full query | 0.837 [0.783, 0.883] | 0.810 [0.771, 0.848] |
| subseq, 12 s | 0.850 | 0.811 |
| subseq, 8 s | 0.827 | 0.770 |
| subseq, 5 s | 0.669 | 0.580 |
| full-seq DTW + key search, full query | 0.865 [0.820, 0.907] | 0.893 [0.864, 0.920] |

### Observations (reported, nothing changed)
- **The frozen configuration generalises roughly as VALID predicted for the full query and 12 s crops** (0.810 vs 0.837 full, 0.811 vs 0.850 at 12 s; CIs overlap). It is lower for short crops: 8 s 0.770 (VALID 0.827) and 5 s 0.580 (VALID 0.669). VALID selection optimism and different songs/people mix are both possible explanations; not separable with one TEST run.
- **Subsequence DTW costs more on TEST than on VALID: -8.3 pt Top-1 vs full-sequence DTW on the full query** (paired CI [-0.107, -0.059], excludes 0; VALID -2.9 pt, CI touching 0). On a benchmark where every query hums the entire segment, open ends are a pure handicap. The subsequence choice is justified only by the crop results (full-seq DTW collapses to 0.64 / 0.28 / 0.01 at 12 / 8 / 5 s).
- Query length: 12 s crops equal the full query (dTop-1 +0.000 [-0.026, +0.027]); 8 s is -3.8 pt [-0.092, +0.009]; **5 s is -21.2 pt [-0.290, -0.143], the cliff seen on VALID, larger here.** Window-to-window spread across seeds is small (5 s: 0.568-0.598).
- Per-person: M03 is again the weakest and gets much worse on short crops (0.47 full, 0.34 at 12 s, 0.26 at 8 s, 0.16 at 5 s); F03/F04 are best (0.96-0.98 full). Other persons drop by 0.1-0.35 from full to 5 s. M01 (0.70 vs 0.82 on VALID), M05 (0.72 vs 0.94) and F05 (0.82 vs 0.95) are noticeably lower on TEST than VALID, but those persons have 33-97 queries over only 55 songs; per-person numbers are descriptive, not tested.
- Failures (full query, 146 of 769): truth rank 2: 23, 3-5: 22, 6-10: 19, 11-100: 34, >100: 48. Wrong winner is the other segment of the same music ID in 6 (4%). 8 of 55 songs have Top-1 = 1.00; worst songs 0126_0002 (0.47), 0208_0001 (0.50), 0047_0002 (0.57). (VALID, same config and input: 125 of 765 failures = 16%; TEST 146 of 769 = 19%. Failure concentration across songs was not computed on TEST.)
- Nothing looked wrong in the run (no empty contours, 0 crash, all counts as expected: 418/722/769 truly cropped queries at 12/8/5 s).
- Not looked at: error causes on TEST (not analysed, to avoid tuning on it), database-size effect, unseen speakers (needs the own-recordings set), CREPE-full vs tiny.

## 2026-11-25 Demo service built from `frozen-v1` (no matching code changed; no TEST data used)
**Step 0, song titles:** HumTrans has none. The MIDI files carry only an instrument track name ("钢琴, Piano"; 4 distinct values over 14,614 files), the README lists no metadata, and the HuggingFace repo contains only all_wav.zip, all_midi.zip, train_valid_test_keys.json and README.md. No `data/titles.csv` was written; the service and page show HumTrans music ID + segment. A reference set with titles (the 50-100 well-known songs in PLAN.md) can be swapped in with `HTS_REFERENCE_SET`/`HTS_DATA_DIR`.

**What was built** (`src/humtosong/service/`, `Dockerfile`, `scripts/service_smoke.py`, `tests/test_service.py`)
- `POST /match` (multipart field `audio`): ffmpeg decodes any container (browser webm/opus, mp4, wav) to 16 kHz mono, then the unchanged research code runs (CREPE-tiny `pitch.extract`, `contour.query_contour` with thr 0.5, `dtw.match_all` with shifts -4..+4 and subsequence DTW, class-level ranking). Returns top 5 with `cost` (mean semitone error per query frame, lower is better), `score = 1/(1+cost)` (similarity, not a probability), per-stage `timings_ms` (decode, pitch, match, queue, total), `request_id` and warnings (e.g. under 5 s of voiced humming).
- `GET /health` (503 until the references are loaded and the models warmed up); `GET /` recording page (record button, 10 s countdown with early stop, top-5 list, timings).
- JSON logs, one object per line (`startup`, `request`, `match`, `match_rejected`, `match_failed`, `unhandled_error`) carrying request id (client `X-Request-ID` honoured, else generated), durations and errors. Errors are structured `{"error": {"code", "message"}, "request_id"}`.
- Config by env vars: `HTS_DATA_DIR`, `HTS_REFERENCE_SET`, `HTS_CREPE_MODEL`, `HTS_TOP_K`, `HTS_MAX_AUDIO_SEC`, `HTS_WARN_BELOW_SEC`, `HTS_MAX_UPLOAD_MB`, `HTS_DECODE_TIMEOUT_SEC`, `HTS_FFMPEG`, `HTS_THREADS`, `HTS_LOG_LEVEL`, `HTS_GIT_SHA`. The matching configuration itself is frozen in code, not configurable.
- Reference contours (1,000 MIDI -> 993 classes) are computed at startup; torch/CREPE and numba are warmed up before `/health` turns 200. One request computes at a time (a lock around pitch + match: torch and parallel numba are not safe to interleave); decoding is concurrent.
- Docker image (python 3.12-slim, ffmpeg, CPU-only torch + torchaudio, non-root user, HEALTHCHECK). References are not baked in: mount `data/` read-only at `/data`. **First build was broken**: torchcrepe pulled the default PyPI torchaudio, which fails to load against CPU torch (`OSError: Could not load ... _torchaudio.so`, container exited on startup). Fixed by installing `torch torchaudio` together from the CPU index. Image size 3.09 GB (not optimised).

**Test through HTTP** (`scripts/service_smoke.py`; 30 VALID queries, 3 per person, each sent as the original wav and as a browser-like 10 s webm/opus (32 kbps) made with ffmpeg: 60 requests per target, one at a time, localhost, 16-core CPU, CREPE-tiny)
| Target | Input | n | End-to-end p50 / p95 / max | Server p50: decode / pitch / match / total |
|---|---|---|---|---|
| local uvicorn | wav (mean ~14 s audio, 1.4 MB) | 30 | 1528 / 2174 / 2325 ms | 63 / 1331 / 90 / 1512 ms |
| local uvicorn | webm (<=10 s, 47 KB) | 30 | 896 / 956 / 1000 ms | 53 / 777 / 53 / 881 ms |
| Docker | wav | 30 | 1532 / 1807 / 2027 ms | 102 / 1293 / 77 / 1485 ms |
| Docker | webm | 30 | 901 / 951 / 1022 ms | 103 / 736 / 42 / 882 ms |
- **A 10 s browser recording is answered in about 0.9 s end to end; CREPE-tiny pitch extraction is ~85% of it, matching is 40-55 ms, decoding ~100 ms.** First request after startup: 1.8-2.3 s. Idle container: 0.15% CPU, 497 MiB. Startup to healthy: 17 s in Docker (13.8 s in-process: 6.2 s references + 7.6 s warm-up); the very first local start took 45 s (numba JIT compile, cached afterwards).
- Smoke accuracy (n=30 per row, NOT a benchmark): wav Top-1 26/30, truth in Top-5 28/30; webm Top-1 24/30, Top-5 24/30. The HTTP wav path (ffmpeg resampling) gives the same Top-1 answer as the offline frozen-v1 run (scipy resampling) on 29/30 queries, and offline itself gets 26/30 on these queries. The webm rows use only the first 10 s of each hum and Opus compression, so they are not directly comparable; 24/30 vs 26/30 is within what 30 queries can resolve, no conclusion drawn.
- Error paths verified over HTTP, both targets: missing field 422 `bad_request`, empty file 422, garbage bytes 422 `undecodable_audio`, silence 422 `no_pitch`, 40 s audio 422 `audio_too_long`, 11 MB upload 413 `upload_too_large`; each response carries `X-Request-ID`.
- Not tested: a real microphone and browser (the page was served and its JavaScript syntax-checked with node only), concurrent users (requests are serialised by design), HTTPS, CREPE-full in the service.

## 2026-11-25 Service: microphone blocked on a phone over plain http (not a model change)
Opening the page on a phone at `http://10.0.0.8:8000` failed with "Cannot read properties of undefined (reading 'getUserMedia')": browsers expose `navigator.mediaDevices` only in a secure context (https or localhost), so the page cannot record from another device over plain http. Fix for the user: serve over https (self-signed certificate valid for 10.0.0.8, 127.0.0.1, localhost, 30 days, in gitignored `data/certs/`; `uvicorn ... --ssl-keyfile/--ssl-certfile`, no code change). Verified with the existing image on a test port: `/health` 200 over https, plain http refused, certificate verifies. Page change: an explicit message when the context is insecure instead of the TypeError. Not verified: the phone itself (browser behaviour with a self-signed certificate is expected to allow the microphone after the warning is accepted, not tested here).

## 2026-11-25 Private demo reference set from Lakh Clean MIDI (tooling only; no matching code changed)
Code: `scripts/demo_private.py` (`extract | select | serve | finalize`), tests `tests/test_demo_private.py`. All data stays in gitignored/dockerignored `data/private/` (download, extracted MIDI, melody MIDI, previews, listening page) and `data/demo_private/` (final contours + manifest). It is an ADDITIONAL reference set: `data/refset` (HumTrans), frozen-v1 and every measurement script are untouched. The service loads exactly one directory (`HTS_REFERENCE_DIR`); the demo set is never merged into the HumTrans one. Song names are deliberately not logged here.

- **Source:** Lakh MIDI Clean MIDI subset (`clean_midi.tar.gz`, 234 MB, 17,256 .mid files; layout `Artist/Title.n.mid`). The archive has filenames Windows rejects (`?`), so they are sanitised on extraction and the original names kept in `data/private/orig_names.json` for artist/title parsing.
- **Candidates:** 10,205 (artist, title) groups -> 9,020 titles after deduping by normalised title (1,185 same-title groups from other artists dropped, keeping the artist with most versions; a generic title shared by two different songs would lose one). Popularity = number of MIDI versions in the subset, tie-break artist total. No artist cap.
- **Melody track heuristic** (per track of every version, drums excluded): >= 80 notes, >= 45 s sounding, <= 25% of sounding time polyphonic, median pitch G3-D6, 5-95% range <= 30 semitones, no bass/percussive/sfx program; best by score (track name melody/vocal/lead bonus, bass/harmony/backing/etc. penalty, coverage, monophony, register). Then skyline to monophonic (highest of simultaneous onsets, note ends where the next starts) and written as one-track MIDI; the contour is made by the same `contour.midi_contour` as the other references.
- **Result:** walking the popularity ranking until 150 usable songs: **152 songs examined, 150 with a usable melody track, 2 with none** (both: every track failed, mostly polyphonic or too few notes; 0 unreadable). Of the 150, 134 come from a track whose name says melody/vocal/lead/etc.; **16 are guesses by the heuristic** (e.g. flute, guitar or piano tracks) and are flagged on the listening page. "Usable" is a heuristic, not verified: whether the extracted track is the tune is only established by listening, which is what the tick page is for. Many picks are Beatles/ABBA/Queen (21/10/9 of 150), a consequence of "no artist restriction" + popularity by version count.
- **Listening page:** local `http.server` on 127.0.0.1 only (Host check, JSON-only POST, id whitelist), serves just the page and `previews/L*.wav` (25 s plain synth rendering of the extracted melody, 16 kHz); ticks saved to `data/private/ticked.json`. `finalize` writes `data/demo_private/{manifest.json,contours.npz}` (artist, title, source file per song) and loads them back with the service's own `refset.load`. Tested with a 3-song fake tick written to a scratch directory (not to `data/demo_private/`); the real tick step is the user's.
- **VALID reproduction check** (`python -m humtosong.experiments crops --config fix2`, cached pitch): subseq full/12/8/5 s Top-1 0.837/0.850/0.827/0.669, full-seq DTW 0.865/0.585/0.230/0.013, i.e. identical to the frozen-v1 record above; all 25 pre-existing `data/results/VALID_*.json` are byte-identical (md5) after the run. (The default `--config both` run also executed once by mistake and created extra `VALID_crops_both_*` files; it is a different configuration and its numbers, e.g. subseq 12 s 0.800, are not the frozen ones.)
- **Not done / not tested:** accuracy of the demo set (no hum recordings of these songs exist yet; this set has no ground-truth evaluation), the melody choice per song, Docker with this set (by design it is never mounted there).

## 2026-11-29 Private demo set: self-retrieval with perfect pitch (diagnostic; nothing changed)
150 songs, whole-song references (median 209 s, 60-467 s). Query = an exact 10 s excerpt of the song's own reference contour, median-centred like a real query; frozen subsequence DTW. This is a best case with no singing or pitch-tracking error (n=150, one excerpt per song; not a hum benchmark).
| Excerpt | Key shifts | Top-1 | Top-5 | MRR |
|---|---|---|---|---|
| first 10 s | ±4 (frozen-v1) | 0.793 | 0.813 | 0.808 |
| first 10 s | ±12 | 1.000 | 1.000 | 1.000 |
| random 10 s | ±4 (frozen-v1) | 0.867 | 0.887 | 0.879 |
| random 10 s | ±12 | 0.987 | 0.993 | 0.988 |
- Cause: queries are centred on the excerpt's median, references on the whole song's median; 18-22% of excerpts are more than 4.5 semitones apart, outside the ±4 search. HumTrans references are short segments, so frozen-v1 was never exposed to this.
- Not measured: real hums on this set, the effect of ±12 on false matches with noisy queries, match latency with ±12, and the alternative of cutting references into short overlapping segments. No config changed.

## 2026-11-29 Own-voice recording tool (tooling only; nothing measured, no matching code changed)
Code: `scripts/record_hums.py` (loopback-only page over the 150 demo songs), tests `tests/test_record_hums.py`. Run `python scripts/record_hums.py`, open http://127.0.0.1:8766/. Recorder settings are copied from the demo page (test checks they stay identical); up to 10 s, saved as received (no transcoding) to gitignored `data/demo_hums/` as `<song_id>__<timestamp>__<part>.<ext>` plus one line in `manifest.jsonl` (file, song_id, artist, title, date, part). The counter ignores manifest lines whose audio file was deleted. `.gitignore` now also excludes webm/ogg/mp4/m4a.
- Checked in headless Chrome with a fake microphone against a scratch data directory: auto-stop take decoded to 9.96 s opus, manual stop 2.46 s, counter 2 hums / 1 song, no JS errors. Not checked: a real microphone.
- No test-set hums recorded yet. Before evaluating them, note the key-search finding in the self-retrieval entry above.

## 2026-11-29 Demo set: four matching candidates on own hums (negative result; frozen-v1 kept)
Code: `scripts/demo_eval.py excerpts|hums|valid`, tests `tests/test_demo_eval.py`. Per-query ranks in `data/results/demo_eval_*.json` (gitignored). Candidates were fixed before any hum was scored; all use subsequence DTW and base voicing. **A** whole song, ±4 (frozen-v1). **B** whole song, ±12. **C** 20 s reference windows every 5 s, each median-centred, ±4. **D** frame-to-frame pitch differences on both sides, no key search. Window/hop were not tuned. TEST not read.

**Own hums** (150 songs; 32 takes, 2 excluded as undecodable 110-byte files, so n=30 of 26 songs)
| Cand | Top-1 | Top-5 | Top-10 | MRR | Match ms (median) | MRR minus A, 95% CI over songs |
|---|---|---|---|---|---|---|
| A | 0.133 | 0.233 | 0.300 | 0.191 | 91 | - |
| B | 0.133 | 0.267 | 0.333 | 0.202 | 241 | +0.011 [-0.048, +0.091] |
| C | 0.133 | 0.267 | 0.333 | 0.202 | 283 | +0.011 [-0.048, +0.091] |
| D | 0.033 | 0.133 | 0.133 | 0.079 | 11 | -0.112 [-0.239, -0.003] |

**Perfect-pitch 10 s excerpts** (n=150; Top-1 first / random): A 0.793 / 0.867, B 1.000 / 0.987, C 0.940 / 0.953, D 1.000 / 1.000. A reproduces the earlier self-retrieval entry.

**HumTrans VALID** (765 queries, 1,000 references)
| Cand | Top-1 | Top-5 | Top-10 | MRR | Match ms (median) |
|---|---|---|---|---|---|
| A | 0.837 | 0.882 | 0.897 | 0.858 | 58 |
| B | 0.837 | 0.880 | 0.895 | 0.857 | 151 |
| C | 0.830 | 0.877 | 0.890 | 0.851 | 65 |
| D | 0.112 | 0.216 | 0.277 | 0.169 | 7 |
A reproduces the logged frozen-v1 VALID row.

**Decision:** no candidate beats A on real hums, so the service is unchanged (plan step 5 skipped).
- The key-range problem seen on perfect excerpts is real but is **not** what limits real hums: B and C remove it and Top-1 stays 4/30.
- D is perfect on clean excerpts and fails on sung queries (VALID and own hums). Frame differences as built here are not usable; note-level intervals were not tried.
- Limits: one hummer, one session, 30 hums (one hum = 3.3 points of Top-1). Whether each extracted melody track is the tune the hummer sang was not verified per song.

**Follow-up look (read-only, nothing changed), hypotheses only**
- Wrong answers are spread out: 22 different Top-1 winners over 30 hums. Median cost of the winner 0.63, of the true song 0.78.
- In the median demo reference, 28% of the time is one pitch lasting over 3 s (30% for the hummed songs). `midi_contour` holds a note until the next onset, so instrumental breaks and rests probably become long flat stretches. Whether this hurts matching is **not tested**.
- Other untested candidates for the cause: wrong melody track per song, and the hum itself (pitch accuracy, tempo, part sung differing from the MIDI).

## 2026-11-29 Held reference notes capped at 0.5 s (one run; not adopted)
Code: `scripts/demo_eval.py heldnote`. Reference side only: per note, time beyond 0.5 s until the next onset is cut from the timeline (queries unchanged, ±4, subsequence DTW, same answer classes as uncapped). The cap was fixed before the run. With the cap off, the code reproduces every stored reference exactly. Median reference length: demo 209 -> 114 s, HumTrans 12.6 -> 9.5 s.
| Set | Refs | Top-1 | Top-5 | Top-10 | MRR | Match ms (median) |
|---|---|---|---|---|---|---|
| own hums (n=30) | full | 0.133 | 0.200 | 0.300 | 0.177 | 90 |
| own hums (n=30) | capped | 0.133 | 0.200 | 0.300 | 0.184 | 48 |
| VALID (n=765) | full | 0.837 | 0.882 | 0.897 | 0.858 | 57 |
| VALID (n=765) | capped | 0.831 | 0.882 | 0.897 | 0.855 | 42 |
- Capped minus full, MRR, 95% CI over songs: own hums +0.008 [-0.047, +0.070]; VALID -0.003 [-0.010, +0.005]. No measurable gain. Not adopted; no further variants tried on these 30 hums.

**Pitch extraction is not deterministic.** `torchcrepe` adds random dither in `convert.bins_to_cents`. Repeated calls on one decoded recording (8 hums checked): identical periodicity, f0 differs by up to 5 Hz, query contour by up to 0.35 semitones. So the "full" hum row above (Top-5 6/30, MRR 0.177) differs from candidate A in the previous entry (7/30, 0.191) with the same files and references. Both sides of each comparison share one extraction. VALID/TEST use cached pitch, so their numbers reproduce, but are one draw; the live service gives a new draw per request. Not changed.

## 2026-11-29 Two undecodable hum recordings
- Both files are 110 bytes: a WebM/EBML header followed by zeros, no audio. The 30 other takes from the same recorder and codec decode.
- Reproduced in headless Chrome with a fake microphone: `MediaRecorder` stopped 0-20 ms after `start()` produces a byte-identical 110-byte file; at 50 ms and later it does not. Most likely an immediate stop (the Record button turns into Stop in place, so a double click would do it). A microphone delivering no samples was not ruled out.
- Not a decoder or service bug: the service correctly rejects such audio (422 `undecodable_audio`). The recording page and the demo page accept and send an empty take; not changed.

## 2026-11-29 Full-length previews and segment-reference builder (tooling; not run for accuracy)
- `scripts/demo_private.py full-previews --ids ...|--all`: whole-melody WAV, track name, instrument, range, share of song sounding, in `data/private/previews_full/`. Rendered for the 8 songs with the worst best-rank in the first own-hum run (candidate A).
- `scripts/demo_private.py segments <csv>`: cuts each reference to a listed 15-25 s segment into `data/demo_segments/`; refuses a partial list unless `--allow-partial`. Tested on synthetic data only; not run on the demo set.
- Before scoring that variant: segments picked knowing which parts were hummed would favour the existing 30 hums, so it needs new hums.

## 2026-11-29 Own hums: per-hum feature table (descriptive; no matching or tuning change)
Code: `scripts/hum_table.py`. Table with song names: `data/results/hum_table.{md,csv}` (gitignored). Ranks are the stored candidate-A ranks from the four-candidate run, not re-ranked. Features other than rank come from a new pitch extraction (numpy seed 0). **Small sample, clues only:** rank 1-2 = 5 hums (5 songs), rank 50+ = 15 hums (14 songs), 10 in between left out; one hummer; ten features compared, no significance test.
| Feature (median) | rank 1-2 | rank 50+ | AUC (0.5 = none) |
|---|---|---|---|
| voiced share of recording | 77% | 58% | 0.07 |
| melody track sounding share of song | 63% | 48% | 0.19 |
| voiced seconds | 9.25 | 7.75 | 0.23 |
| repeats of aligned-length windows, song median | 2 | 6 | 0.85 |
| repeats of fixed 8 s windows, song median | 2 | 3 | 0.73 |
| repeats of the aligned stretch | 2 | 4 | 0.67 |
| melody range, semitones | 17 | 15 | 0.35 |
| pitch wobble, semitones (n=14 in 50+) | 0.34 | 0.29 | 0.56 |
- AUC = chance that a random 50+ hum has a higher value than a random 1-2 hum.
- The hummed section is not annotated. It was estimated by aligning each hum inside its true song; those stretches are 1.0-21.2 s long and are unreliable when the rank is poor. Short stretches repeat more, which inflates the first and third repeat rows. The fixed 8 s row was added after seeing the first output, as a check on this.
- Four songs hummed twice got different ranks against the same reference (1/26, 25/115, 29/134, 52/86), so reference properties alone do not decide the rank.

## 2026-12-01 Live feedback on takes (page, service, recorder; matching not changed)
- Demo page: microphone level meter while recording ("too quiet" when the loudest moment of the last 1.5 s is below -35 dBFS). Display only; the recorded stream is untouched.
- `/match` returns `voiced_share` (10 ms frames over the whole recording with periodicity > 0.5 and f0 > 0) and `tip` (set when the share is below 0.65). Never rejects. The share is in the `match` and `request` log lines, also for `no_pitch` rejections.
- Recorder: new `style` field (hum / la / na), `voiced_share` stored per take and shown. The 32 earlier takes have neither (not backfilled). Needs `uv run`.
- How often the 65% tip would have fired on the 30 stored own hums (shares from `data/results/hum_table.csv`): 12/30; rank 1-2: 0/5; rank 3-49: 2/10; rank 50+: 10/15. Same hums the observation came from, so not a validation, and no evidence that following the tip improves rank.
- The meter threshold comes from those hums (90th percentile of 50 ms RMS per take: median -12 dBFS, minimum -35). Other microphones may differ.
- `eval.py` not re-run: contour, DTW, voicing threshold and ranking are unchanged. 78 tests pass. Checked in headless Chrome with a fake microphone (synthetic tones: loud, very quiet, gappy); not checked with a real microphone or phone.
- `tests/test_refset.py` no longer bans `AudioContext` on the page (the meter needs it); it now bans the Web Audio output and loading calls.

## 2026-12-01 Result explanation panel: quality, confidence, contour plot (no matching change)
- **Confidence (presentation only):** margin = second-best minus best class cost (frozen-v1, class level). Margin below 0.10 shows "Not sure - try again"; the top 5 are still listed, and no song is highlighted in the catalogue. Threshold chosen on **VALID** (765 queries, cached tiny pitch, frozen-v1 settings, not tuned for the UI):

| margin < | flagged | top-1 correct among flagged | top-1 correct among kept | wrong top-1s caught |
|---|---|---|---|---|
| 0.02 | 7% | 22% | 88% | 43/126 |
| 0.05 | 16% | 35% | 93% | 80/126 |
| 0.10 (chosen) | 26% | 44% | 98% | 113/126 |
| 0.15 | 33% | 51% | 99% | 122/126 |
| 0.20 | 40% | 60% | 99% | 123/126 |

  Top-1 correct on this run: 0.835 (639/765); the RESULTS log gives 0.837 for frozen-v1 on VALID. One query apart; not investigated. At 0.10, 57 correct answers are also shown as "not sure": the cost of the flag. Not measured on TEST, and not on real hums (own hums: 30 takes, too few for a threshold).
- **Quality indicators** (per take): duration, voiced share and voiced seconds, loudness (90th percentile of 50 ms frame levels, dBFS: the sung parts), noise floor (10th percentile, dBFS, floored at -96), signal over noise (dB). Rough: a few dB of error is expected on a laptop microphone. Shown in the panel and logged per request.
- **Contour plot:** the take's contour over the best-aligned stretch of the top match. Key shift = the lowest subsequence cost over -4..+4 (as in the matcher); the stretch = where the DTW path starts and ends (numba backtracking, checked against the matcher's cost in tests). Time is stretched to fit, since the plot is not in seconds.
- **Reference melody is not sent by default.** The overlay needs the top match's contour, and the service otherwise never returns contours (`tests/test_songs.py`, `tests/test_refset.py`). Behind `HTS_SHOW_REFERENCE_CONTOUR=1` (default off), `/match` returns the reference stretch; without it the plot shows only the take. **Decision needed:** whether the overlay should be on in the demo. Not decided here.
- **Checks:** 92 unit tests pass (`tests/test_feedback.py`: threshold edges, no-second-match, alignment vs matcher cost, key shift and span on a synthetic reference, quality levels, empty take, /match output, per-request log, reference off by default). Headless Chrome with a real service on the HumTrans reference set: panel, "Not sure - try again" and quality values render; synthetic tones (not hums) are "not sure", as expected. One VALID query with the overlay on: key shift 0, span 0.1-15.05 s for a 15 s query of the true song (plausible, not a benchmark).
- Not tested: real microphone and phone; a visible overlay with a real reference melody (needs the flag on, i.e. the decision above).

## 2026-12-01 Local diagnostic tool for own hums (matching and frozen-v1 not changed)
Code: `scripts/diagnose_hum.py`, wired into `scripts/record_hums.py` (loopback only). Run: `uv run python scripts/record_hums.py`.
- Each take is ranked by frozen-v1 (candidate A) against the 150-song demo set; the page shows the true song's rank and the winner, and for rank > 1 a report: evidence checks, most likely causes ranked by evidence, and four single-change "rescues" (diagnostic only).
- Every judged take is appended to `data/demo_hums/results.csv`; `python scripts/diagnose_hum.py reliability` writes the per-song table (`data/demo_hums/reliability.csv`). The earlier takes were added with `backfill`: 30 rows, 26 songs; 2 takes are undecodable and have no row.
- **Check limits are guesses** fixed before looking at takes, not fitted or validated. Cause order uses the 2026-11-29 AUCs (5 vs 15 hums). The causes are hints, not findings.
- **Finding: ranks depend on CREPE's random dither.** Same seed gives the same pitch track; another seed shifts f0 by a few Hz. The same 30 takes under seeds 0-4 (`python scripts/diagnose_hum.py seeds 5`):

| seed | Top-1 | Top-5 | Top-10 | MRR |
|---|---|---|---|---|
| 0 | 3/30 | 7/30 | 9/30 | 0.163 |
| 1 | 4/30 | 6/30 | 9/30 | 0.181 |
| 2 | 4/30 | 6/30 | 8/30 | 0.184 |
| 3 | 4/30 | 7/30 | 9/30 | 0.182 |
| 4 | 4/30 | 6/30 | 8/30 | 0.174 |

  26/30 takes changed rank across the seeds (max - min: median 5.5, largest 40 places; largest among takes that reached the top 10: 11). The tool uses seed 0. The earlier own-hum runs and the service do not seed, so their per-take ranks are single draws: 20 of the 30 stored `demo_eval` ranks differ from the seed-0 ranks.
- Consequence for the rescues: they are also one draw each. A rescue that moves a take by a few places is within this noise and is weak evidence; it has not been repeated over seeds.
- `eval.py` not re-run: contour, DTW, voicing threshold and ranking code are unchanged. 105 tests pass (`tests/test_diagnose_hum.py`, including one that reproduces a stored rank from a local take). Page: script syntax checked, panel rendered in headless Chrome from a stored report, server started with the command above. Not tried: a real take through the microphone in the extended page.

## 2026-12-01 Segment references: tooling and protocol, written BEFORE any selection, hum or score
Matching (frozen-v1) is unchanged; TEST not read. **No accuracy numbers yet.**

**Tooling**
- Selection page (`python -I scripts/demo_private.py serve`, `/segments`; `scripts/segment_select.py`): full-length melody preview per demo song, track correct/wrong, one 15-25 s segment, other candidate tracks from every MIDI version of the song (40+ track notes; identical melodies once). Saved to `data/private/segments.csv`.
- `demo_private.py segments data/private/segments.csv` builds `data/demo_segments` (selected songs, cut), `data/demo_selected` (same songs, whole), `data/demo_verified` (all 150, replaced tracks swapped in) and a selection snapshot. `data/demo_private` is not modified.
- `record_hums.py --segments`: blind (no rank, diagnosis or results.csv), separate folder `data/demo_hums_segments`, segment stored with each take.
- `scripts/segment_eval.py check | score`.
- Checked: 117 unit tests; the selection page and the segment recorder driven in headless Chrome (fake microphone) with saves in a scratch directory; sets built from a 3-song scratch selection with one replaced track; the evaluation run on the fake takes (no pitch, so it shows only that it runs). Not checked: a real microphone in segment mode.

**Protocol (fixed now)**
- Songs: 20-30 of the 150, chosen by the hummer; only rows marked correct that have a segment.
- Takes: new hums of those segments, 2 per song, up to 10 s as in the live demo. The evaluation uses the first 2 decodable takes per song by date; the earlier 30 hums are not used (the segments are chosen after seeing them). A take with no pitch is a miss.
- Sets: A = 150 whole songs; B = selected songs, whole; C = selected songs, segments. All three use the same melody track per song. If any track is replaced, A0 (the 150 as before the replacement) is reported too, so the track fix is not mixed into B or C.
- Metrics: Top-1/5/10 and MRR (`eval.py`), mean over CREPE dither seeds 0-4, 95% bootstrap CI over songs, paired differences B-A, C-B, C-A, chance level per set. Share of takes where "Not sure" fires (margin < 0.10) and Top-1 with and without it.
- Which set the demo uses: C if its Top-1 is above B's (equal: higher MRR), else B. A is the context for what the smaller catalogue buys.
- Limits known in advance: B and C rank among 20-30 songs, so chance Top-10 is 33-50% and their numbers are not comparable to A as a matching improvement; one hummer; songs and segments are picked by the person who hums them, and may be replayed just before a take (recorded per take as `listened`); the 0.10 threshold was chosen on VALID with 993 references, not on catalogues this small.

## 2026-12-01 Recorder: optional ngrok access (no matching change)
- `scripts/record_hums.py --ngrok` accepts ngrok hostnames besides localhost; every request then needs a password (HTTP Basic; `HTS_RECORD_PASSWORD` or random per start). Without the flag behaviour is unchanged. The server still binds to 127.0.0.1.
- This relaxes the earlier "local only" rule, at the author's request: the song list, results and (with `--segments`) reference audio are reachable by anyone who has the link and the password.
- `eval.py` not re-run: matching is unchanged. Checked with tests that send an ngrok Host header; not tried through a real tunnel.
- Later the same day, at the author's request: `--public` on `record_hums.py` and on `demo_private.py serve` (selection page) drops the host check and the password. Anyone with the tunnel URL can listen to the previews and change the selection or add takes. Default behaviour unchanged; matching unchanged.

## 2026-12-01 Segment sets built (before any new hum; nothing scored)
- 23 songs selected; 2 use a replaced melody track; none left marked wrong or without a segment. Segment length 15.7-25.0 s (median 21.0 s). Song names are not logged.
- Built: A = 150 songs, B = 23 whole songs, C = 23 segments, plus A0 (the 150 before the two replacements). `segment_eval.py check` loads them consistently; 0 of 46 takes recorded.
- Chance Top-1/5/10: 23 songs 4.3% / 21.7% / 43.5%; 150 songs 0.7% / 3.3% / 6.7%.

## 2026-12-03 Segment references on new hums: chosen segments beat whole songs (frozen-v1, TEST not read)
- 46 takes of the 23 selected songs (2 each), recorded 2026-12-03, one hummer; all decodable, none ignored, none with no pitch. 34 labelled chorus, 12 verse; all style "na"; the segment was not played just before any take (`listened` 0/46). Recorded on the author's phone (stated by the author; the manifest does not store the device).
- Protocol as written on 2026-12-01: `segment_eval.py score`, CREPE dither seeds 0-4 (mean), 95% bootstrap CI over songs. Details in `data/results/segment_eval.json`.

| set | refs | Top-1 | Top-5 | Top-10 | MRR | Top-1 across seeds | chance Top-1 / 5 / 10 |
|---|---|---|---|---|---|---|---|
| A0 | 150 whole, before track fixes | 0.261 [0.135, 0.391] | 0.304 [0.174, 0.435] | 0.387 [0.243, 0.535] | 0.308 [0.187, 0.431] | 0.239-0.283 | 0.7 / 3.3 / 6.7% |
| A | 150 whole | 0.257 [0.130, 0.387] | 0.322 [0.187, 0.457] | 0.400 [0.257, 0.548] | 0.303 [0.181, 0.427] | 0.239-0.261 | 0.7 / 3.3 / 6.7% |
| B | 23 whole | 0.322 [0.187, 0.457] | 0.683 [0.539, 0.813] | 0.757 [0.609, 0.887] | 0.478 [0.362, 0.598] | 0.304-0.326 | 4.3 / 21.7 / 43.5% |
| C | 23 segments | 0.557 [0.417, 0.696] | 0.826 [0.717, 0.935] | 0.887 [0.778, 0.978] | 0.672 [0.560, 0.785] | 0.543-0.587 | 4.3 / 21.7 / 43.5% |

| paired | Top-1 | Top-5 | Top-10 | MRR |
|---|---|---|---|---|
| A-A0 | -0.004 [-0.061, +0.039] | +0.017 [-0.013, +0.065] | +0.013 [+0.000, +0.035] | -0.005 [-0.046, +0.025] |
| B-A | +0.065 [+0.000, +0.130] | +0.361 [+0.248, +0.474] | +0.357 [+0.217, +0.504] | +0.175 [+0.125, +0.229] |
| C-B | +0.235 [+0.091, +0.391] | +0.143 [+0.030, +0.278] | +0.130 [+0.022, +0.265] | +0.194 [+0.089, +0.311] |
| C-A | +0.300 [+0.157, +0.452] | +0.504 [+0.357, +0.657] | +0.487 [+0.326, +0.643] | +0.369 [+0.250, +0.500] |

| "Not sure" (margin < 0.10) | fires [95% CI] | Top-1 when it fires | Top-1 when it does not |
|---|---|---|---|
| A0 | 89% [80, 97] | 22% | 58% |
| A | 89% [80, 97] | 20% | 68% |
| B | 72% [57, 85] | 18% | 68% |
| C | 57% [43, 71] | 39% | 79% |

- **Winner by the fixed rule: C** (`HTS_REFERENCE_DIR=data/demo_segments`).
- Reading: cutting each reference to the chosen segment raises Top-1 over the same songs whole, and the CI excludes 0. Shrinking the catalogue alone (B-A) mostly helps Top-5/10, where chance rises too; its Top-1 gain is not established. The two replaced tracks show no measurable effect.
- Post hoc (not part of the protocol), C: of 23 songs, 6 are Top-1 on both takes in all seeds, 4 in none. Per-song results are not used to drop songs here; any set trimmed on these hums would need new hums to be measured.
- Limits: one hummer; 23 songs picked and cut by the person humming them; the number describes humming a chosen segment of a known 23-song list, not finding a song in a catalogue; "Not sure" still fires on most takes and 21 of 98 answers it let through were wrong.
