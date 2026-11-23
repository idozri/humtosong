# Hum-to-Song

Solo grad project (AI Engineers course). Query-by-humming: identify a song
from 5-15s of humming. Deadline: ready by Dec 6, 2026. Read PLAN.md first.

Rules:

- Baseline first (CREPE pitch -> relative contour -> DTW vs MIDI). No neural model until baseline is measured.
- Every change must be measured with eval.py (Top-1/5/10, MRR). No claims without numbers.
- Small steps, commit after each working step.
- Keep a RESULTS.md log of every experiment.
- Datasets go in data/ (gitignored). Never commit audio.
