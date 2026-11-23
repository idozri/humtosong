"""Deduplicated reference set and split-overlap analysis for HumTrans.

HumTrans file stems are  person_music_segment_repetition[_variant]  with variant
in {U, D, DD, DDD} (octave shifts). A song in the reference database is a
(music, segment) pair; many label MIDIs describe the same pair.

Usage:  python -m humtosong.reference
Writes data/reference_set.json  {"music_segment": "relative/path.mid", ...}
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from .paths import HUMTRANS

# Preference for the canonical file: untouched original first.
ONSET_TOL_BEATS = 0.01  # tick quantisation between 480 and 1024 ticks/beat files
VARIANT_ORDER = {"": 0, "D": 1, "DD": 2, "DDD": 3, "U": 4}


class QueryId(NamedTuple):
    person: str
    music: str
    segment: str
    repetition: str
    variant: str

    @property
    def song(self) -> str:
        """Reference ID: unique (music, segment)."""
        return f"{self.music}_{self.segment}"


def parse_id(stem: str) -> QueryId:
    p = stem.split("_")
    if len(p) not in (4, 5):
        raise ValueError(f"unexpected HumTrans id: {stem!r}")
    return QueryId(p[0], p[1], p[2], p[3], p[4] if len(p) == 5 else "")


def choose_canonical(stems: list[str]) -> str:
    """Deterministic pick: original (no suffix) first, then fewest shifts, then name."""
    return min(stems, key=lambda s: (VARIANT_ORDER.get(parse_id(s).variant, 9), s))


def note_events(path: Path) -> list[tuple[float, int]]:
    """[(onset in beats, pitch)] sorted by onset. Beats make it tick-resolution independent."""
    import mido

    mid = mido.MidiFile(path)
    t, out = 0, []
    for msg in mido.merge_tracks(mid.tracks):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            out.append((t / mid.ticks_per_beat, msg.note))
    return sorted(out)


def same_melody(a: Path, b: Path) -> bool:
    """True if b equals a up to a constant transposition (same onsets in beats)."""
    ea, eb = note_events(a), note_events(b)
    if len(ea) != len(eb):
        return False
    if any(abs(x[0] - y[0]) > ONSET_TOL_BEATS for x, y in zip(ea, eb)):
        return False
    return len({x[1] - y[1] for x, y in zip(ea, eb)}) <= 1


def group_by_song(midi_dir: Path = HUMTRANS / "midi") -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for f in sorted(midi_dir.rglob("*.mid")):
        groups[parse_id(f.stem).song].append(f)
    return dict(groups)


def build_reference_set(midi_dir: Path = HUMTRANS / "midi", verify: bool = True):
    """Return ({song: canonical path}, [songs whose MIDIs disagree])."""
    ref, inconsistent = {}, []
    for song, files in group_by_song(midi_dir).items():
        by_stem = {f.stem: f for f in files}
        canon = by_stem[choose_canonical(list(by_stem))]
        ref[song] = canon
        if verify and not all(same_melody(canon, f) for f in files):
            inconsistent.append(song)
    return ref, inconsistent


def split_overlap(keys: dict[str, list[str]]) -> dict:
    """Do the (music, segment) IDs of TEST (and VALID) queries appear in TRAIN?"""
    songs = {k: {parse_id(s).song for s in v} for k, v in keys.items()}
    music = {k: {parse_id(s).music for s in v} for k, v in keys.items()}
    out = {}
    for name in ("VALID", "TEST"):
        out[name] = {
            "queries": len(keys[name]),
            "songs": len(songs[name]),
            "songs_in_train": len(songs[name] & songs["TRAIN"]),
            "queries_in_train": sum(parse_id(s).song in songs["TRAIN"] for s in keys[name]),
            "music_ids": len(music[name]),
            "music_ids_in_train": len(music[name] & music["TRAIN"]),
        }
    out["TEST_vs_VALID_songs_shared"] = len(songs["TEST"] & songs["VALID"])
    out["TRAIN"] = {"queries": len(keys["TRAIN"]), "songs": len(songs["TRAIN"])}
    return out


def main() -> int:
    ref, bad = build_reference_set()
    n_files = sum(len(v) for v in group_by_song().values())
    no_orig = sum(parse_id(p.stem).variant != "" for p in ref.values())
    print(f"label MIDIs: {n_files}  unique (music, segment): {len(ref)}")
    print(f"canonical file is a shifted variant (no untouched original): {no_orig}")
    print(f"songs whose MIDIs are NOT one melody up to transposition: {len(bad)} {bad[:5]}")
    out = HUMTRANS.parent / "reference_set.json"
    out.write_text(json.dumps({s: p.relative_to(HUMTRANS.parent).as_posix() for s, p in sorted(ref.items())}, indent=1))
    print(f"wrote {out}")
    keys = json.loads((HUMTRANS / "train_valid_test_keys.json").read_text())
    for k, v in split_overlap(keys).items():
        print(k, v)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
