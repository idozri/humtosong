# Hum-to-Song: Query-by-Humming Graduation Project Plan (v2)

Nov 23, 2026 · @עידו

## 1. Summary

Hum-to-Song identifies a song from 5 to 15 seconds of humming or singing and is demonstrated live from the microphone. A classical pitch-contour baseline is built and measured first. A small neural embedding model is an optional second stage that starts only if the baseline and the service are finished early.

This is a solo project running 23 Nov to 7 Dec 2026. The final presentation is between 8 and 15 Dec (exact date not yet known): 12 minutes, no code on slides.

## 2. Motivation and research question

Everyone has had a song stuck in their head without knowing its name. Commercial systems exist (Google's Hum to Search), but they are closed. The contribution here is an open, reproducible, honestly measured system, deployed as a working service rather than a notebook.

**Research question.** How accurately does a classical pitch-contour matcher retrieve songs from humming, and how does accuracy change with query length, with the speaker (dataset voices vs. new voices), and with reference database size?

**Stretch question (optional).** Does a neural embedding model beat the baseline? A negative result is acceptable: the analysis of why is itself a finding.

## 3. Related work

- **Hum to Search (Google Research, 2020).** Maps a spectrogram of the hummed query to an embedding and retrieves nearest embeddings from a database built from studio recordings.
- **CHAD (Amatov et al., ISMIR 2023).** A public humming dataset plus a semi-supervised way to expand it by treating query-by-humming as a case of cover song identification.
- **Classical tonal approaches (Salamon, Serra, Gomez).** Pitch-based representations for version identification and query-by-humming; source of the small MTG-QBH set.
- **Neural audio fingerprinting.** Contrastive embeddings for identifying a song from degraded recordings. Related, but it targets the original recording, not a human voice.

## 4. Data

The baseline needs no audio downloads: HumTrans and MIR-QBSH ship with MIDI, so the reference database for evaluation is built from MIDI files that come with the datasets. CHAD is used only in the optional neural stage, because its reference audio must be fetched from YouTube.

| Source | What it gives | Role |
| --- | --- | --- |
| [HumTrans](https://huggingface.co/datasets/dadinghh2/HumTrans) | Humming wav with matching MIDI, official splits, CC-BY-NC-4.0 | **Primary benchmark** (evaluation and reference MIDI) |
| MIR-QBSH | 4,431 queries of 48 MIDI songs, 8 s, 8 kHz | **Dropped (23 Nov): original download links return 404, no mirror found.** Revisit only if a mirror turns up |
| MTG-QBH | 118 sung queries, 17 subjects, laptop microphone; reference collection not included | Realistic-microphone evaluation |
| [CHAD hummings](https://huggingface.co/datasets/amanteur/CHAD_hummings) | 5,314 wav files, 693 fragment groups, 311 songs | Optional neural training |
| Own recordings | 30 hummed queries from me, plus a few other voices | Held-out test on unseen speakers |

The live demo uses a separate database of 50 to 100 well-known songs in MIDI. The source and license for these files are still to be checked. Licenses of every dataset are re-checked at download time; all use is non-commercial research.

## 5. Methodology and experiments

**Baseline (CPU, cloud notebook).** Extract the pitch contour of the query with CREPE, convert it to a key-independent relative contour, and match it against melody contours of the reference MIDI with dynamic time warping. Return the ranked list.

**Optional neural stage (free cloud GPU).** A small encoder maps a query spectrogram to an embedding with a contrastive loss; retrieval is nearest-neighbor search. It starts only if the baseline numbers and the service are done by 3 Dec.

**Experiments**

1. Baseline accuracy on the HumTrans test split (primary benchmark; MIR-QBSH is unavailable).
2. Laptop-microphone queries (MTG-QBH).
3. Query length: 5, 10 and 15 seconds.
4. Reference database size, growing step by step.
5. Unseen voices: my 30 own recordings.

**Metrics.** Top-1, Top-5 and Top-10 accuracy, and mean reciprocal rank. Error analysis lists the queries that fail and why.

## 6. Demo and production deployment

The demo is a real service, not a notebook. This is the part that shows I can bring a system to production.

- **API.** A small web service that accepts an audio recording and returns the top five matches with similarity scores.
- **Packaging.** A Docker image, configuration through environment variables, and a health endpoint.
- **Browser page.** A record button that captures the microphone and shows the results.
- **Observability.** Latency per stage (pitch extraction, matching) and error logging, reported in the presentation.
- **Fallback.** A recorded video of the demo, in case the microphone or network fails in the room.

## 7. Timeline: 23 Nov to 7 Dec

Everything is ready by 6 Dec, with 7 Dec as buffer, because the presentation may be as early as 8 Dec.

**Week 1: baseline**

- [ ] Mon 23 – Tue 24 Nov: project set up, HumTrans downloaded and loading (MIR-QBSH unavailable, dropped), evaluation metrics module (`eval.py`, done with unit tests)
- [ ] Wed 25 – Thu 26 Nov: pitch extraction and relative contour on the query sets
- [ ] Fri 27 – Sat 28 Nov: rest or light buffer
- [ ] Sun 29 Nov: dynamic time warping against the MIDI reference, first Top-1/5/10 numbers

**Week 2: improve, ship, measure**

- [ ] Mon 30 Nov: improvements measured against the baseline; MTG-QBH laptop-microphone evaluation
- [ ] Tue 1 Dec: API in Docker plus browser recording page, first end-to-end run
- [ ] Wed 2 Dec: demo database of 50 to 100 songs; record my 30 own queries and evaluate
- [ ] Thu 3 Dec: curves for query length and database size, error analysis; decide whether the optional neural stage fits (default: it does not)
- [ ] Fri 4 – Sat 5 Dec: rest, slide draft
- [ ] Sun 6 Dec: rehearsal, backup demo video, final slides
- [ ] Mon 7 Dec: buffer

## 8. Risks and fallbacks

- **A dataset is not downloadable.** *Happened:* MIR-QBSH is gone (23 Nov), so HumTrans is the only large benchmark. Consequence: results rest on one dataset, and the 48-song MIR-QBSH comparison is lost. MTG-QBH (Zenodo, downloadable) remains for the laptop-microphone test.
- **Demo songs: MIDI source or license unclear.** Fallback: restrict the demo to songs available in the datasets, or use MIDI I can obtain legally.
- **Neural stage does not fit.** The baseline plus its analysis is a complete result; the neural model becomes future work.
- **Evaluation only on my own voice is weak.** Record a few other speakers and report unseen voices separately.
- **Live demo fails in the room.** Recorded backup video, tested microphone, short fixed song list.
- **Novelty.** The task is established; the claim is an open, honestly measured, deployed system, not a new product.

## 9. Limitations, open questions and sources

**Limitations.** Small reference database compared with commercial systems, few speakers, mostly Western pop songs. Hebrew and Israeli music would need additional data. Future work: a larger database, the neural embedding model, and on-device inference.

**Open questions for the instructor**

- [ ] Is a measured comparison with a deployed live demo an acceptable project type under "functional prototype / data-driven study"?
- [ ] Is it acceptable to restrict the reference database to songs available as MIDI?

**Sources**

- Amatov et al., *A Semi-Supervised Deep Learning Approach to Dataset Collection for Query-by-Humming Task*, ISMIR 2023 (arXiv 2312.01092)
- Google Research, *The Machine Learning Behind Hum to Search* (2020)
- [CHAD hummings subset, Hugging Face](https://huggingface.co/datasets/amanteur/CHAD_hummings)
- [HumTrans, Hugging Face](https://huggingface.co/datasets/dadinghh2/HumTrans)
- UPF Music Technology Group, MTG-QBH dataset page
