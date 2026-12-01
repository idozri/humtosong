"""Reference set for the service: derived melody contours plus a manifest.

A reference set is a directory that is mounted read-only into the container. It
holds exactly these two files:

  manifest.json  {"format": "hts-refset-v1",
                  "songs": [{"id": "0001_0002", "artist": "...", "title": "..."}, ...]}
                 artist and title are optional. A song is labelled "Artist - Title"
                 only when both are present; otherwise its music/segment IDs are shown.
  contours.npz   flat     float32, all contours concatenated (semitones, median-centred)
                 offsets  int64, n+1 boundaries into flat
                 ids      unicode, song IDs in the same order as the manifest

The service never reads MIDI or audio from a reference set. The contours are made
offline by `humtosong.service.build_refset`, which is the only code that reads MIDI.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..match import ref_classes

FORMAT = "hts-refset-v1"
MANIFEST = "manifest.json"
CONTOURS = "contours.npz"
_ID = re.compile(r"^[A-Za-z0-9-]+_[A-Za-z0-9-]+$")  # music_segment


class RefSetError(ValueError):
    """The reference set is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class Song:
    id: str                      # music_segment
    artist: str | None = None
    title: str | None = None

    @property
    def label(self) -> str | None:
        """'Artist - Title' when the manifest has both fields, else None."""
        return f"{self.artist} - {self.title}" if self.artist and self.title else None


@dataclass
class RefSet:
    songs: list[Song]            # sorted by id
    flat: np.ndarray             # float64, all contours concatenated
    offsets: np.ndarray          # int64, n+1 boundaries into flat
    cls: np.ndarray              # equivalence class per song (identical melodies share one)
    n_classes: int
    members: list[list[int]]     # song indices per class, in song order


def id_label(song_id: str) -> str:
    music, segment = song_id.split("_")
    seg = str(int(segment)) if segment.isdigit() else segment
    return f"Music {music} · segment {seg}"


def _check_id(song_id: str) -> None:
    if not isinstance(song_id, str) or not _ID.match(song_id):
        raise RefSetError(f"song id must look like music_segment (letters, digits, '-'): {song_id!r}")


def build(contours: dict[str, np.ndarray], out_dir: Path, meta: dict[str, dict] | None = None) -> None:
    """Write manifest.json and contours.npz. `meta` maps song id -> {"artist", "title"}."""
    meta = meta or {}
    unknown = sorted(set(meta) - set(contours))
    if unknown:
        raise RefSetError(f"titles given for songs not in the reference set: {unknown[:5]}")
    ids = sorted(contours)
    arrs = []
    songs = []
    for sid in ids:
        _check_id(sid)
        a = np.asarray(contours[sid], dtype=np.float32)
        if a.ndim != 1 or len(a) == 0:
            raise RefSetError(f"empty or malformed contour for {sid}")
        arrs.append(a)
        entry = {"id": sid}
        for k in ("artist", "title"):
            v = meta.get(sid, {}).get(k)
            if v:
                entry[k] = str(v)
        songs.append(entry)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / CONTOURS,
             flat=np.concatenate(arrs),
             offsets=np.concatenate([[0], np.cumsum([len(a) for a in arrs])]).astype(np.int64),
             ids=np.array(ids))
    (out_dir / MANIFEST).write_text(json.dumps({"format": FORMAT, "songs": songs},
                                               ensure_ascii=False, indent=1), encoding="utf-8")


def load(ref_dir: Path) -> RefSet:
    """Read a reference set. Opens only manifest.json and contours.npz."""
    mpath, cpath = ref_dir / MANIFEST, ref_dir / CONTOURS
    if not mpath.is_file() or not cpath.is_file():
        raise RefSetError(f"reference set not found in {ref_dir} (needs {MANIFEST} and {CONTOURS})")
    man = json.loads(mpath.read_text(encoding="utf-8"))
    if man.get("format") != FORMAT:
        raise RefSetError(f"{mpath}: unsupported format {man.get('format')!r}, expected {FORMAT}")
    entries = man.get("songs")
    if not isinstance(entries, list):
        raise RefSetError(f"{mpath}: 'songs' must be a list")
    with np.load(cpath, allow_pickle=False) as z:
        f32, offsets = z["flat"], z["offsets"].astype(np.int64)
        ids = [str(x) for x in z["ids"]]
    if [e.get("id") for e in entries] != ids:
        raise RefSetError("manifest and contours list different songs, or in a different order")
    if ids != sorted(ids) or len(set(ids)) != len(ids):
        raise RefSetError("song ids must be unique and sorted")
    if len(offsets) != len(ids) + 1 or offsets[0] != 0 or offsets[-1] != len(f32) or np.any(np.diff(offsets) <= 0):
        raise RefSetError("contour offsets are inconsistent")
    songs = []
    for e in entries:
        _check_id(e["id"])
        for k in ("artist", "title"):
            if e.get(k) is not None and not isinstance(e[k], str):
                raise RefSetError(f"{e['id']}: {k} must be a string")
        songs.append(Song(e["id"], e.get("artist") or None, e.get("title") or None))
    conts = [f32[offsets[i]:offsets[i + 1]] for i in range(len(ids))]
    cls = np.array(ref_classes(ids, conts))
    n_classes = int(cls.max()) + 1
    members: list[list[int]] = [[] for _ in range(n_classes)]
    for i, c in enumerate(cls):
        members[c].append(i)
    return RefSet(songs=songs, flat=f32.astype(np.float64), offsets=offsets, cls=cls,
                  n_classes=n_classes, members=members)


def song_list(ref: RefSet) -> list[dict]:
    """Public catalogue: only {id, artist, title}, only songs that have both names, sorted by artist then title.

    Nothing else from the reference set (contours, files, paths) is exposed here."""
    rows = [{"id": s.id, "artist": s.artist, "title": s.title} for s in ref.songs if s.artist and s.title]
    rows.sort(key=lambda r: (r["artist"].casefold(), r["title"].casefold(), r["id"]))
    return rows


def result_rows(ref: RefSet, ccost: np.ndarray, top_k: int) -> list[dict]:
    """Top-k classes as API rows. Identical reference melodies are one answer (class level)."""
    order = np.argsort(ccost, kind="stable")[:top_k]
    rows = []
    for rank, c in enumerate(order, start=1):
        members = [ref.songs[i] for i in ref.members[c]]
        rep = members[0]
        music, segment = rep.id.split("_")
        rows.append({
            "rank": rank,
            "label": rep.label or id_label(rep.id),   # "Artist - Title" or the dataset IDs
            "title": rep.title,
            "artist": rep.artist,
            "song": rep.id,
            "music_id": music,
            "segment_id": segment,
            "same_melody_as": [m.id for m in members[1:]],
            "cost": round(float(ccost[c]), 4),                 # mean semitone error per query frame; lower is better
            "score": round(1.0 / (1.0 + float(ccost[c])), 4),  # similarity in (0,1]; NOT a probability
        })
    return rows
