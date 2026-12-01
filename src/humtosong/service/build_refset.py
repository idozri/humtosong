"""Build a service reference set (derived contours + manifest) from MIDI. Offline tool.

This is the only place that reads MIDI for the service's reference data; the running
service loads the resulting directory and never touches MIDI or audio.

Usage:
  python -m humtosong.service.build_refset --out data/refset
         [--midi-dir data/humtrans/midi] [--titles titles.json]

titles.json (optional): {"0001_0002": {"artist": "...", "title": "..."}, ...}
Songs without an entry are shown by their music/segment IDs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import contour
from ..paths import HUMTRANS
from ..reference import build_reference_set
from . import refset


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path, help="output reference-set directory")
    ap.add_argument("--midi-dir", type=Path, default=HUMTRANS / "midi")
    ap.add_argument("--titles", type=Path, help="JSON {id: {artist, title}}")
    a = ap.parse_args(argv)

    meta = json.loads(a.titles.read_text(encoding="utf-8")) if a.titles else {}
    canon, inconsistent = build_reference_set(a.midi_dir)
    contours = {song: contour.midi_contour(path) for song, path in canon.items()}
    refset.build(contours, a.out, meta)
    print(f"reference set: {len(contours)} songs, {len(meta)} with metadata -> {a.out}")
    if inconsistent:
        print(f"warning: {len(inconsistent)} songs have MIDIs that are not one melody: {inconsistent[:5]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
