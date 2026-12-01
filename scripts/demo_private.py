"""PRIVATE demo reference set from the Lakh MIDI "Clean MIDI" subset. Offline, local only.

Everything this script reads or writes lives under data/ (gitignored, dockerignored):
  data/private/dl/clean_midi.tar.gz   download (untrusted)
  data/private/clean_midi/            extracted archive (untrusted)
  data/private/melody_midi/*.mid      extracted monophonic melodies
  data/private/previews/*.wav         synthesised previews of those melodies
  data/private/candidates.json        ranked pool with per-song status
  data/private/listen/index.html      listening page ("I know this song")
  data/private/ticked.json            what you ticked (written by the page via `serve`)
  data/demo_private/                  FINAL reference set: manifest.json + contours.npz

Steps (run with an isolated interpreter, since the archive is untrusted data):
  python -I scripts/demo_private.py extract
  python -I scripts/demo_private.py select [--want 150]
  python -I scripts/demo_private.py serve          # http://127.0.0.1:8765/, tick songs
  python -I scripts/demo_private.py finalize       # ticked -> data/demo_private/

`serve` also has the segment selection page at http://127.0.0.1:8765/segments
(scripts/segment_select.py), which writes data/private/segments.csv.
`serve --public` accepts any host name (ngrok); anyone with the tunnel URL can then use it.

Checking and trimming the finished set:
  python -I scripts/demo_private.py full-previews --ids L0001_0001 L0002_0001   # or --all
      whole-melody WAVs + track details in data/private/previews_full/
  python -I scripts/demo_private.py segments data/private/segments.csv
      With the CSV written by the selection page, builds three sets (only status=correct rows,
      each with the melody track chosen on the page):
        data/demo_segments/                 the selected songs cut to their segment
        data/demo_selected/                 the selected songs, whole
        data/demo_verified/                 all songs of --source, replaced tracks swapped in
        data/demo_segments_selection.json   what was built (read by the recorder and the evaluation)
      A hand-written CSV (song_id,start,end; times in seconds or m:ss as heard in the full-length
      preview) builds only the cut set, for the songs in --source.

This never touches data/refset, the HumTrans data or any matching code.
Serve the result with:  HTS_REFERENCE_DIR=data/demo_private  (local run only, never in Docker).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
import tarfile
import types
import unicodedata
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIV = ROOT / "data" / "private"
ARCHIVE = PRIV / "dl" / "clean_midi.tar.gz"
MIDI_ROOT = PRIV / "clean_midi"
ORIG_NAMES = PRIV / "orig_names.json"
MELODY = PRIV / "melody_midi"
PREVIEWS = PRIV / "previews"
LISTEN = PRIV / "listen"
CANDIDATES = PRIV / "candidates.json"
TICKED = PRIV / "ticked.json"
SEGMENTS = PRIV / "segments.csv"
FINAL = ROOT / "data" / "demo_private"

PREVIEW_SEC = 25.0
SR = 16000

# ---- usability thresholds for a melody track (heuristic; the listening page is the real check)
MIN_NOTES = 80
MIN_SOUNDING_SEC = 45.0
MAX_POLY = 0.25            # share of sounding time with 2+ notes at once (skyline is applied)
PITCH_LO, PITCH_HI = 55, 86  # median pitch window (G3..D6): drops bass and very high pads
MAX_SPREAD = 30            # p95-p5 pitch range in semitones

GOOD_NAME = re.compile(r"melod|vocal|voice|lead|sing|vox|main|solo|tune|theme", re.I)
BAD_NAME = re.compile(r"bass|drum|perc|chord|pad|rhythm|harm|back|bgv|chorus|strum|comp|arp|accomp|organ|string|choir", re.I)


# ----------------------------------------------------------------------------- extract
def cmd_extract(a) -> int:
    if MIDI_ROOT.exists() and any(MIDI_ROOT.iterdir()):
        print(f"already extracted: {MIDI_ROOT}")
        return 0
    if not ARCHIVE.is_file():
        print(f"missing {ARCHIVE}: download http://hog.ee.columbia.edu/craffel/lmd/clean_midi.tar.gz there")
        return 1
    MIDI_ROOT.mkdir(parents=True)
    bad = re.compile('[<>:"|?*' + ''.join(map(chr, range(32))) + ']')
    index, skipped = {}, 0
    with tarfile.open(ARCHIVE) as tf:
        for m in tf:                      # regular .mid files only; names sanitised for Windows
            parts = [x for x in m.name.split("/") if x not in ("", ".")]
            if not m.isfile() or ".." in parts or not parts[-1].lower().endswith(".mid") or len(parts) < 2:
                skipped += 1
                continue
            rel = parts[1:] if parts[0] == "clean_midi" else parts
            safe = [bad.sub("_", x).rstrip(". ") or "_" for x in rel]
            dest = MIDI_ROOT.joinpath(*safe)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(tf.extractfile(m).read())
            index["/".join(safe)] = "/".join(rel)   # sanitised path -> original archive path
    ORIG_NAMES.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    print(f"extracted {len(index)} .mid files to {MIDI_ROOT} ({skipped} other archive entries skipped)")
    return 0


# ----------------------------------------------------------------------------- names
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)          # (live), [remix], (1)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    s = re.sub(r"^(the|a) ", "", s)
    return s


def parse_file(rel: Path) -> tuple[str, str, str]:
    """Clean MIDI layout: <Artist>/<Title>.<n>.mid  ->  (artist, title, normalised title)."""
    artist = rel.parts[0].replace("_", " ").strip() if len(rel.parts) > 1 else ""
    stem = re.sub(r"\.\d+$", "", rel.stem)
    title = stem.replace("_", " ").strip()
    return artist, title, norm(title)


def title_ok(norm_title: str) -> bool:
    return len(norm_title) >= 2 and norm_title not in {"untitled", "unknown", "track", "song", "intro", "midi"} \
        and not norm_title.isdigit()


def rank_songs() -> list[dict]:
    """Group versions by (artist, title), dedupe by title keeping the artist with most versions.

    Popularity = number of MIDI versions of the song in the Clean MIDI subset (more
    independent transcriptions = better known); ties by the artist's total versions."""
    groups: dict[tuple[str, str], dict] = {}
    artist_total: dict[str, int] = defaultdict(int)
    orig = json.loads(ORIG_NAMES.read_text(encoding="utf-8")) if ORIG_NAMES.is_file() else {}
    for p in sorted(MIDI_ROOT.rglob("*.mid")):
        rel = p.relative_to(MIDI_ROOT)
        artist, title, nt = parse_file(Path(orig.get(rel.as_posix(), rel.as_posix())))
        if not artist or not title_ok(nt):
            continue
        na = norm(artist)
        artist_total[na] += 1
        g = groups.setdefault((na, nt), {"artist": artist, "title": title, "versions": []})
        g["versions"].append(rel.as_posix())
    best: dict[str, dict] = {}   # title-level dedupe
    dropped = 0
    for (na, nt), g in groups.items():
        g["n_versions"] = len(g["versions"])
        g["artist_total"] = artist_total[na]
        cur = best.get(nt)
        if cur is None:
            best[nt] = g
        else:
            dropped += 1
            if (g["n_versions"], g["artist_total"]) > (cur["n_versions"], cur["artist_total"]):
                best[nt] = g
    ranked = sorted(best.values(), key=lambda g: (-g["n_versions"], -g["artist_total"], g["artist"], g["title"]))
    print(f"{len(groups)} (artist,title) groups -> {len(ranked)} titles ({dropped} dropped as same title, other artist)")
    return ranked


# ----------------------------------------------------------------------------- MIDI analysis
def read_tracks(path: Path) -> list[dict]:
    """Per-track notes in seconds. Tempo map is global (all tracks). Drums (ch 10) skipped."""
    import mido

    mf = mido.MidiFile(path, clip=True)
    if mf.type == 2:
        raise ValueError("type 2 midi")
    tpb = mf.ticks_per_beat
    tempos = [(0, 500000)]
    for tr in mf.tracks:
        t = 0
        for m in tr:
            t += m.time
            if m.type == "set_tempo":
                tempos.append((t, m.tempo))
    tempos.sort()
    tt = np.array([x[0] for x in tempos], dtype=np.float64)
    tm = np.array([x[1] for x in tempos], dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(np.diff(tt) * tm[:-1] / 1e6 / tpb)])

    def sec(tick: float) -> float:
        i = max(int(np.searchsorted(tt, tick, side="right")) - 1, 0)
        return float(cum[i] + (tick - tt[i]) * tm[i] / 1e6 / tpb)

    out = []
    for ti, tr in enumerate(mf.tracks):
        name, t, open_, notes, prog = "", 0, defaultdict(list), [], None
        for m in tr:
            t += m.time
            if m.type == "track_name" and not name:
                name = m.name.strip()
            elif m.type == "program_change" and prog is None:
                prog = m.program
            elif m.type == "note_on" and m.velocity > 0 and m.channel != 9:
                open_[(m.channel, m.note)].append(t)
            elif m.type in ("note_off", "note_on") and m.channel != 9:
                st = open_.get((m.channel, m.note))
                if st:
                    notes.append((sec(st.pop(0)), sec(t), m.note))
        for (_, note), sts in open_.items():
            for st in sts:
                notes.append((sec(st), sec(t), note))
        if notes:
            arr = np.array(sorted(notes), dtype=np.float64)
            out.append({"index": ti, "name": name, "program": prog, "notes": arr})
    return out


def poly_share(notes: np.ndarray) -> tuple[float, float]:
    """(sounding seconds, share of sounding time with 2+ simultaneous notes)."""
    ev = np.concatenate([np.c_[notes[:, 0], np.ones(len(notes))], np.c_[notes[:, 1], -np.ones(len(notes))]])
    ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]          # ends before starts at equal time
    cnt = np.cumsum(ev[:, 1])
    dt = np.diff(ev[:, 0])
    c = cnt[:-1]
    sounding = float(dt[c >= 1].sum())
    return sounding, (float(dt[c >= 2].sum()) / sounding if sounding > 0 else 1.0)


def to_mono(notes: np.ndarray, chord_window: float = 0.03) -> np.ndarray:
    """Skyline: simultaneous onsets keep the highest note; a note ends where the next starts."""
    keep: list[list[float]] = []
    for s, e, p in notes:
        if keep and s - keep[-1][0] <= chord_window:
            if p > keep[-1][2]:
                keep[-1] = [s, e, p]
            continue
        keep.append([s, e, p])
    m = np.array(keep)
    m[:-1, 1] = np.minimum(m[:-1, 1], m[1:, 0])
    m = m[(m[:, 1] - m[:, 0]) >= 0.02]
    return m


def score_track(tr: dict) -> dict | None:
    notes = tr["notes"]
    if len(notes) < MIN_NOTES:
        return None
    sounding, poly = poly_share(notes)
    pitches = notes[:, 2]
    med, spread = float(np.median(pitches)), float(np.percentile(pitches, 95) - np.percentile(pitches, 5))
    reasons = []
    if sounding < MIN_SOUNDING_SEC:
        reasons.append("short")
    if poly > MAX_POLY:
        reasons.append("polyphonic")
    if not PITCH_LO <= med <= PITCH_HI:
        reasons.append("register")
    if spread > MAX_SPREAD:
        reasons.append("wide")
    prog = tr["program"]
    if prog is not None and (prog >= 112 or 32 <= prog <= 39):   # percussive/sfx, bass
        reasons.append("instrument")
    name = tr["name"]
    score = (3.0 if GOOD_NAME.search(name) else 0.0) - (2.0 if BAD_NAME.search(name) else 0.0) \
        + min(sounding / 150.0, 1.0) * 2 - poly * 4 - abs(med - 70) / 20.0
    return {"track": tr["index"], "name": name, "program": prog, "notes": len(notes), "sounding_sec": round(sounding, 1),
            "poly": round(poly, 3), "median_pitch": med, "usable": not reasons, "fail": reasons, "score": round(score, 3)}


def analyse_song(g: dict) -> tuple[dict, np.ndarray | None]:
    """Best melody track over all versions of the song, or a reason it has none."""
    best, best_notes, errors, fails = None, None, 0, defaultdict(int)
    for rel in g["versions"]:
        try:
            tracks = read_tracks(MIDI_ROOT / rel)
        except Exception:
            errors += 1
            continue
        for tr in tracks:
            sc = score_track(tr)
            if sc is None:
                fails["few_notes"] += 1
                continue
            for r in sc["fail"]:
                fails[r] += 1
            if sc["usable"] and (best is None or sc["score"] > best["score"]):
                best, best_notes = {**sc, "source": rel}, tr["notes"]
    info = {"unreadable_versions": errors, "fail_counts": dict(fails)}
    if best is None:
        return {**info, "usable": False}, None
    return {**info, "usable": True, **best}, to_mono(best_notes)


# ----------------------------------------------------------------------------- outputs
def write_midi(notes: np.ndarray, path: Path) -> None:
    import mido

    tpb, tempo = 480, 500000                      # 1 tick = 1/960 s
    mid = mido.MidiFile(ticks_per_beat=tpb)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    tr.append(mido.Message("program_change", program=0, time=0))
    ev = []
    for s, e, p in notes:
        ev.append((round(s * 960), 1, int(p)))
        ev.append((round(e * 960), 0, int(p)))
    ev.sort()
    last = 0
    for tick, on, p in ev:
        tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=80 if on else 0, time=tick - last))
        last = tick
    mid.save(path)


def render_preview(notes: np.ndarray, path: Path, seconds: float = PREVIEW_SEC) -> None:
    import soundfile as sf

    t0 = notes[0, 0]
    n = notes[notes[:, 0] < t0 + seconds]
    y = np.zeros(int((seconds + 1.0) * SR), dtype=np.float64)
    for s, e, p in n:
        a, b = int((s - t0) * SR), int((min(e, t0 + seconds) - t0) * SR)
        if b - a < 8:
            continue
        t = np.arange(b - a) / SR
        f = 440.0 * 2 ** ((p - 69) / 12)
        w = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) + 0.15 * np.sin(6 * np.pi * f * t)
        env = np.minimum(t / 0.01, 1.0) * np.minimum((t[-1] - t) / 0.03 + 0.0, 1.0) * np.exp(-1.2 * t)
        y[a:b] += w * np.maximum(env, 0) * 0.5
    y = y[: int(seconds * SR)]
    pk = np.max(np.abs(y)) or 1.0
    sf.write(path, (0.8 * y / pk).astype(np.float32), SR, subtype="PCM_16")


def cmd_select(a) -> int:
    if not MIDI_ROOT.exists():
        print("run `extract` first")
        return 1
    for d in (MELODY, PREVIEWS, LISTEN):
        d.mkdir(parents=True, exist_ok=True)
    ranked = rank_songs()
    out, usable, examined = [], 0, 0
    for g in ranked:
        if usable >= a.want or examined >= a.max_examine:
            break
        examined += 1
        info, mono = analyse_song(g)
        sid = f"L{examined:04d}_0001"
        row = {"id": sid, "rank": examined, "artist": g["artist"], "title": g["title"],
               "n_versions": g["n_versions"], **info}
        if mono is not None:
            write_midi(mono, MELODY / f"{sid}.mid")
            render_preview(mono, PREVIEWS / f"{sid}.wav")
            row["mono_notes"] = int(len(mono))
            usable += 1
        out.append(row)
        if examined % 25 == 0:
            print(f"  examined {examined}, usable {usable}", flush=True)
    CANDIDATES.write_text(json.dumps({"want": a.want, "songs": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    nomel = [r for r in out if not r["usable"]]
    unreadable = [r for r in nomel if r["unreadable_versions"] == r["n_versions"]]
    print(f"\nexamined {examined} most popular titles in order; usable melody: {usable}; "
          f"NO usable melody track: {len(nomel)} ({len(unreadable)} of them unreadable files)")
    why: dict[str, int] = defaultdict(int)
    for r in nomel:
        for k in r["fail_counts"]:
            why[k] += 1
    print("songs with no usable melody, by failure reason seen in at least one track:", dict(why))
    write_page(out)
    print(f"listening page: {LISTEN / 'index.html'}  (open it with `serve`)")
    return 0


# ----------------------------------------------------------------------------- page + server
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Private demo songs: listening page</title>
<style>
:root{--bg:#fff;--fg:#1d2129;--mut:#667;--card:#f4f5f8;--acc:#2a6df4;--ok:#17803d}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e6e8ec;--mut:#99a;--card:#1e2128;--acc:#6f9bff;--ok:#4cc27a}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.4 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid #8884;padding:10px 16px;z-index:2}
h1{font-size:1.1rem;margin:0 0 4px}.mut{color:var(--mut);font-size:.85rem}
main{padding:12px 16px;max-width:760px;margin:auto}
.card{background:var(--card);border-radius:10px;padding:10px 12px;margin:8px 0;display:grid;gap:6px}
.card.on{outline:2px solid var(--ok)}
.t{font-weight:600}.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
audio{width:100%;max-width:420px}label{display:flex;gap:8px;align-items:center;cursor:pointer;font-weight:600}
input[type=checkbox]{width:22px;height:22px}button{font:inherit;padding:6px 12px;border-radius:8px;border:1px solid #8886;background:var(--card);color:var(--fg)}
#status{margin-left:8px}
</style></head><body>
<header><h1>Do you know this song? (LOCAL ONLY, never served by the demo)</h1>
<div class="row"><span id="count"></span><label class="mut"><input type="checkbox" id="only"> ticked only</label>
<button id="save">Save ticks</button><span id="status" class="mut"></span></div>
<div class="mut">Previews are the extracted melody, played as plain synth tones. If it is not the tune, leave it unticked.</div></header>
<main id="list"></main>
<script>
const SONGS = __SONGS__;
let ticked = new Set();
const $ = id => document.getElementById(id);
function render(){
  const only = $('only').checked, box = $('list'); box.textContent = '';
  for (const s of SONGS){
    if (only && !ticked.has(s.id)) continue;
    const d = document.createElement('div'); d.className = 'card' + (ticked.has(s.id) ? ' on' : '');
    const t = document.createElement('div'); t.className = 't'; t.textContent = '#' + s.rank + '  ' + s.artist + ' \\u2013 ' + s.title;
    const m = document.createElement('div'); m.className = 'mut';
    m.textContent = s.n_versions + ' MIDI versions \\u00b7 track "' + (s.name || '(unnamed)') + '" \\u00b7 ' + s.mono_notes + ' notes' + (s.guess ? ' \u00b7 GUESSED track (name does not say melody/vocal)' : '');
    const a = document.createElement('audio'); a.controls = true; a.preload = 'none'; a.src = '/previews/' + s.id + '.wav';
    const l = document.createElement('label'), c = document.createElement('input'); c.type = 'checkbox'; c.checked = ticked.has(s.id);
    c.onchange = () => { c.checked ? ticked.add(s.id) : ticked.delete(s.id); d.classList.toggle('on', c.checked); save(false); counts(); };
    l.append(c, 'I know this song'); d.append(t, m, a, l); box.append(d);
  }
  counts();
}
function counts(){ $('count').textContent = ticked.size + ' ticked of ' + SONGS.length; }
async function save(show){
  try {
    const r = await fetch('/api/ticked', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({ids:[...ticked]})});
    $('status').textContent = r.ok ? 'saved ' + ticked.size : 'save failed (' + r.status + ')';
  } catch(e){ $('status').textContent = 'save failed: ' + e; }
}
$('save').onclick = () => save(true); $('only').onchange = render;
fetch('/api/ticked').then(r => r.json()).then(j => { ticked = new Set(j.ids); render(); }).catch(() => render());
</script></body></html>
"""


def write_page(rows: list[dict]) -> None:
    keep = [{**{k: r[k] for k in ("id", "rank", "artist", "title", "n_versions", "name", "mono_notes")},
             "guess": not GOOD_NAME.search(r["name"] or "")}
            for r in rows if r["usable"]]
    blob = json.dumps(keep, ensure_ascii=False).replace("</", "<\\/")
    LISTEN.mkdir(parents=True, exist_ok=True)
    (LISTEN / "index.html").write_text(PAGE.replace("__SONGS__", blob), encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "private-listen"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        """Audio honours a Range request, so a browser can start playing and seek without the whole file."""
        total, part = len(body), None
        if code == 200 and ctype == "audio/wav":
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if m and (m[1] or m[2]):
                first = int(m[1]) if m[1] else max(0, total - int(m[2]))
                last = min(int(m[2]), total - 1) if m[1] and m[2] else total - 1
                if first <= last:
                    code, part, body = 206, f"bytes {first}-{last}/{total}", body[first:last + 1]
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if ctype == "audio/wav":
            self.send_header("Accept-Ranges", "bytes")
        if part:
            self.send_header("Content-Range", part)
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:      # the browser stops a stream when you seek or close the song
            pass

    def _host_ok(self) -> bool:  # refuse DNS-rebinding style requests
        return self.server.public or self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def do_GET(self):
        if not self._host_ok():
            return self._send(403, b"forbidden", "text/plain")
        path = self.path.split("?")[0]
        if path == "/":
            return self._send(200, (LISTEN / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/ticked":
            ids = json.loads(TICKED.read_text(encoding="utf-8"))["ids"] if TICKED.is_file() else []
            return self._send(200, json.dumps({"ids": ids}).encode(), "application/json")
        m = re.fullmatch(r"/previews/(L\d{4}_0001)\.wav", path)
        if m and (PREVIEWS / f"{m[1]}.wav").is_file():
            return self._send(200, (PREVIEWS / f"{m[1]}.wav").read_bytes(), "audio/wav")
        if self.server.selector is not None:
            reply = self.server.segments.handle_get(self.server.selector, self.path)
            if reply is not None:
                return self._send(*reply)
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        origin_ok = self.server.public or self.headers.get("Origin") in (None, f"http://{self.headers.get('Host', '')}")
        if not self._host_ok() or not origin_ok or self.path not in ("/api/ticked", "/api/selection") \
                or self.headers.get("Content-Type") != "application/json":
            return self._send(403, b"forbidden", "text/plain")
        n = int(self.headers.get("Content-Length", "0"))
        if n > 100_000:
            return self._send(413, b"too large", "text/plain")
        if self.path == "/api/selection":
            if self.server.selector is None:
                return self._send(404, b"not found", "text/plain")
            return self._send(*self.server.segments.handle_post(self.server.selector, self.rfile.read(n)))
        try:
            ids = json.loads(self.rfile.read(n))["ids"]
            known = {r["id"] for r in json.loads(CANDIDATES.read_text(encoding="utf-8"))["songs"] if r["usable"]}
            ids = sorted({i for i in ids if i in known})
        except (ValueError, KeyError, TypeError):
            return self._send(400, b"bad request", "text/plain")
        TICKED.write_text(json.dumps({"ids": ids}), encoding="utf-8")
        self._send(200, b"{}", "application/json")


def make_server(port: int, public: bool = False) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)   # binds to loopback; a tunnel connects locally
    srv.public = public
    srv.segments = segment_select()
    srv.selector = srv.segments.Selector(sys.modules[__name__]) if CANDIDATES.is_file() else None
    return srv


def cmd_serve(a) -> int:
    if not (LISTEN / "index.html").is_file():
        print("run `select` first")
        return 1
    srv = make_server(a.port, a.public)
    if a.public:
        print("PUBLIC, no protection: anyone with the tunnel URL can use this page")
    print(f"http://127.0.0.1:{a.port}/            tick songs (saved to {TICKED})")
    print(f"http://127.0.0.1:{a.port}/segments    pick songs and segments (saved to {SEGMENTS})")
    print("Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


# ----------------------------------------------------------------------------- segment choices
SEL_COLS = ("song_id", "start", "end", "status", "source", "track")


def read_selection(path: Path) -> dict[str, dict]:
    """The choices saved by the selection page: song id -> {start, end, status, source, track}."""
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != SEL_COLS:
            raise ValueError(f"{path}: expected the header {','.join(SEL_COLS)}")
        out = {}
        for r in reader:
            if r["song_id"] in out:
                raise ValueError(f"{path}: {r['song_id']} listed twice")
            out[r["song_id"]] = {"start": parse_time(r["start"]) if r["start"] else None,
                                 "end": parse_time(r["end"]) if r["end"] else None,
                                 "status": r["status"], "source": r["source"], "track": int(r["track"])}
    return out


def write_selection(path: Path, rows: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(SEL_COLS)
        for sid in sorted(rows):
            r = rows[sid]
            w.writerow([sid] + ["" if r[k] is None else r[k] for k in SEL_COLS[1:]])
    tmp.replace(path)


def segment_select():
    """The selection page module, loaded by path (this script is run with `python -I`)."""
    spec = importlib.util.spec_from_file_location("segment_select", Path(__file__).with_name("segment_select.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------- finalize
def cmd_finalize(a) -> int:
    from humtosong import contour
    from humtosong.service import refset

    ticked = json.loads(a.ticked.read_text(encoding="utf-8"))["ids"]
    rows = {r["id"]: r for r in json.loads(CANDIDATES.read_text(encoding="utf-8"))["songs"] if r["usable"]}
    missing = [i for i in ticked if i not in rows]
    if missing:
        print(f"unknown ids in {a.ticked}: {missing[:5]}")
        return 1
    if not ticked:
        print("nothing ticked")
        return 1
    contours = {i: contour.midi_contour(MELODY / f"{i}.mid") for i in ticked}
    meta = {i: {"artist": rows[i]["artist"], "title": rows[i]["title"]} for i in ticked}
    refset.build(contours, a.out, meta)
    mpath = a.out / refset.MANIFEST                         # add the source file to each entry
    man = json.loads(mpath.read_text(encoding="utf-8"))
    for e in man["songs"]:
        e["source"] = f"clean_midi/{rows[e['id']]['source']}"
    mpath.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    ref = refset.load(a.out)                                # same loader the service uses
    print(f"{len(ref.songs)} songs, {ref.n_classes} distinct melodies -> {a.out}")
    return 0


# ----------------------------------------------------------------------------- full previews
GM = """Acoustic Grand Piano|Bright Acoustic Piano|Electric Grand Piano|Honky-tonk Piano|Electric Piano 1|Electric Piano 2|Harpsichord|Clavinet|Celesta|Glockenspiel|Music Box|Vibraphone|Marimba|Xylophone|Tubular Bells|Dulcimer|Drawbar Organ|Percussive Organ|Rock Organ|Church Organ|Reed Organ|Accordion|Harmonica|Tango Accordion|Nylon Guitar|Steel Guitar|Jazz Guitar|Clean Electric Guitar|Muted Guitar|Overdriven Guitar|Distortion Guitar|Guitar Harmonics|Acoustic Bass|Finger Bass|Pick Bass|Fretless Bass|Slap Bass 1|Slap Bass 2|Synth Bass 1|Synth Bass 2|Violin|Viola|Cello|Contrabass|Tremolo Strings|Pizzicato Strings|Orchestral Harp|Timpani|String Ensemble 1|String Ensemble 2|Synth Strings 1|Synth Strings 2|Choir Aahs|Voice Oohs|Synth Choir|Orchestra Hit|Trumpet|Trombone|Tuba|Muted Trumpet|French Horn|Brass Section|Synth Brass 1|Synth Brass 2|Soprano Sax|Alto Sax|Tenor Sax|Baritone Sax|Oboe|English Horn|Bassoon|Clarinet|Piccolo|Flute|Recorder|Pan Flute|Blown Bottle|Shakuhachi|Whistle|Ocarina|Square Lead|Sawtooth Lead|Calliope Lead|Chiff Lead|Charang Lead|Voice Lead|Fifths Lead|Bass + Lead|New Age Pad|Warm Pad|Polysynth Pad|Choir Pad|Bowed Pad|Metallic Pad|Halo Pad|Sweep Pad|FX Rain|FX Soundtrack|FX Crystal|FX Atmosphere|FX Brightness|FX Goblins|FX Echoes|FX Sci-fi|Sitar|Banjo|Shamisen|Koto|Kalimba|Bagpipe|Fiddle|Shanai|Tinkle Bell|Agogo|Steel Drums|Woodblock|Taiko Drum|Melodic Tom|Synth Drum|Reverse Cymbal|Guitar Fret Noise|Breath Noise|Seashore|Bird Tweet|Telephone Ring|Helicopter|Applause|Gunshot""".split("|")


def note_name(p: float) -> str:
    n = int(round(p))
    return "C C# D D# E F F# G G# A A# B".split()[n % 12] + str(n // 12 - 1)


def mmss(sec: float) -> str:
    return f"{int(sec) // 60}:{int(sec) % 60:02d}"


def track_summary(row: dict, notes: np.ndarray, song_sec: float) -> dict:
    """What the chosen melody track is: instrument, range, share of the song it sounds."""
    sounding, _ = poly_share(notes)
    p = notes[:, 2]
    prog = row.get("program")
    return {"id": row["id"], "artist": row["artist"], "title": row["title"], "track": row.get("name") or "(unnamed)",
            "instrument": GM[prog] if prog is not None else "(none set in this track)",
            "range": f"{note_name(p.min())}-{note_name(p.max())}",
            "range_5_95": f"{note_name(np.percentile(p, 5))}-{note_name(np.percentile(p, 95))}",
            "sounding_pct": round(100 * sounding / song_sec) if song_sec else 0,
            "length": mmss(notes[:, 1].max() - notes[0, 0]),
            "guess": not GOOD_NAME.search(row.get("name") or "")}


def cmd_full_previews(a) -> int:
    import mido

    rows = {r["id"]: r for r in json.loads(CANDIDATES.read_text(encoding="utf-8"))["songs"] if r["usable"]}
    ids = sorted(rows) if a.all else a.ids
    unknown = [i for i in ids if i not in rows]
    if unknown or not ids:
        print(f"unknown ids: {unknown}" if unknown else "give --ids or --all")
        return 1
    out = PRIV / "previews_full"
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for sid in ids:
        notes = read_tracks(MELODY / f"{sid}.mid")[0]["notes"]
        # preview time 0 = first note = time 0 of the reference contour
        render_preview(notes, out / f"{sid}.wav", seconds=float(notes[:, 1].max() - notes[0, 0]))
        song_sec = mido.MidiFile(MIDI_ROOT / rows[sid]["source"], clip=True).length
        table.append(track_summary(rows[sid], notes, song_sec))
    cols = ("id", "artist", "title", "track", "instrument", "range", "range_5_95", "sounding_pct", "length", "guess")
    esc = lambda v: str(v).replace("&", "&amp;").replace("<", "&lt;")
    body = "".join("<tr>" + "".join(f"<td>{esc(t[c])}</td>" for c in cols)
                   + f'<td><audio controls preload="none" src="{t["id"]}.wav"></audio></td></tr>' for t in table)
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Full melody previews (private)</title>'
        "<style>body{font:14px system-ui}td,th{padding:4px 8px;border-bottom:1px solid #8884;text-align:left}</style>"
        "<table><tr>" + "".join(f"<th>{c}</th>" for c in cols) + "<th>listen</th></tr>" + body + "</table>",
        encoding="utf-8")
    (out / "tracks.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    for t in table:
        print(json.dumps(t, ensure_ascii=True))
    print(f"-> {out / 'index.html'}")
    return 0


# ----------------------------------------------------------------------------- hummable segments
SEG_MIN, SEG_MAX = 15.0, 25.0


def parse_time(text: str) -> float:
    m = re.fullmatch(r"\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*", text)
    if not m:
        raise ValueError(f"time must be seconds or m:ss, got {text!r}")
    return 60 * int(m[1] or 0) + float(m[2])


def read_segments(path: Path) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#") or line.lower().startswith("song_id"):
            continue
        parts = line.split(",")
        if len(parts) != 3:
            raise ValueError(f"line {n}: expected song_id,start,end")
        sid, start, end = parts[0].strip(), parse_time(parts[1]), parse_time(parts[2])
        if sid in out:
            raise ValueError(f"line {n}: {sid} listed twice")
        if not SEG_MIN <= end - start <= SEG_MAX:
            raise ValueError(f"line {n}: segment of {sid} is {end - start:g} s, must be {SEG_MIN:g}-{SEG_MAX:g} s")
        out[sid] = (start, end)
    return out


def cut(c: np.ndarray, start: float, end: float, sid: str) -> np.ndarray:
    """The segment of a reference contour (seconds from its first note), median-centred again."""
    from humtosong import contour

    i, j = (round(t / contour.FRAME) for t in (start, end))
    if j > len(c) + 1:
        raise ValueError(f"{sid}: segment ends after the melody ({mmss(len(c) * contour.FRAME)})")
    return c[i:j] - np.median(c[i:j])


def is_page_csv(path: Path) -> bool:
    with open(path, encoding="utf-8-sig") as f:
        return f.readline().strip() == ",".join(SEL_COLS)


def build_selection(a) -> int:
    """The three reference sets of the segment comparison, from the selection page's CSV."""
    from humtosong import contour
    from humtosong.service import refset

    rows = read_selection(a.list)
    correct = {i: r for i, r in rows.items() if r["status"] == "correct"}
    selected = {i: r for i, r in correct.items() if r["start"] is not None and r["end"] is not None}
    if not selected:
        raise ValueError("no song is marked correct AND has a segment")
    ref = refset.load(a.source)
    unknown = sorted(set(correct) - {s.id for s in ref.songs})
    if unknown:
        raise ValueError(f"not in {a.source}: {unknown[:5]}")
    sel = segment_select().Selector(types.SimpleNamespace(**globals()))

    whole = {s.id: ref.flat[ref.offsets[i]:ref.offsets[i + 1]] for i, s in enumerate(ref.songs)}
    meta = {s.id: {"artist": s.artist, "title": s.title} for s in ref.songs}
    changed = []
    for sid, r in sorted(correct.items()):
        if (r["source"], r["track"]) == sel.default_track(sid):
            continue                                   # the stored contour, byte for byte
        path = PRIV / "melody_alt" / f"{sid}.mid"
        path.parent.mkdir(parents=True, exist_ok=True)
        write_midi(sel.notes(sid, r["source"], r["track"]), path)
        whole[sid] = contour.midi_contour(path)
        changed.append(sid)

    segments = {}
    for sid, r in selected.items():
        if not SEG_MIN <= r["end"] - r["start"] <= SEG_MAX:
            raise ValueError(f"{sid}: segment must be {SEG_MIN:g}-{SEG_MAX:g} s")
        segments[sid] = cut(whole[sid], r["start"], r["end"], sid)

    base = a.out.parent
    for out, contours in ((base / "demo_verified", whole),
                          (base / "demo_selected", {i: whole[i] for i in selected}),
                          (a.out, segments)):
        refset.build(contours, out, {i: meta[i] for i in contours})
        print(f"{len(refset.load(out).songs):4d} songs -> {out}")
    snapshot = base / f"{a.out.name}_selection.json"
    snapshot.write_text(json.dumps({
        "songs": {i: {k: r[k] for k in ("start", "end", "source", "track")} for i, r in sorted(selected.items())},
        "changed_tracks": changed}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"selection snapshot -> {snapshot}")
    print(f"selected {len(selected)} songs; {len(changed)} use a replaced track; "
          f"{sum(r['status'] == 'wrong' for r in rows.values())} marked wrong (left out); "
          f"{len(correct) - len(selected)} correct without a segment (left out)")
    if not 20 <= len(selected) <= 30:
        print(f"note: the plan was 20-30 songs, this is {len(selected)}")
    return 0


def cmd_segments(a) -> int:
    from humtosong import contour
    from humtosong.service import refset

    try:
        if is_page_csv(a.list):
            return build_selection(a)
        segs = read_segments(a.list)
        ref = refset.load(a.source)
        ids = [s.id for s in ref.songs]
        unknown = sorted(set(segs) - set(ids))
        if unknown:
            raise ValueError(f"not in {a.source}: {unknown[:5]}")
        missing = [i for i in ids if i not in segs]
        if missing and not a.allow_partial:
            raise ValueError(f"{len(missing)} of {len(ids)} songs have no segment. Mixing short and whole-song "
                             "references skews the ranking; use --allow-partial only if you want that")
        contours, meta = {}, {}
        for i, song in enumerate(ref.songs):
            c = ref.flat[ref.offsets[i]:ref.offsets[i + 1]]
            if song.id in segs:
                c = cut(c, *segs[song.id], song.id)
            contours[song.id] = c
            meta[song.id] = {"artist": song.artist, "title": song.title}
    except (OSError, ValueError) as e:
        print(f"error: {e}")
        return 1
    refset.build(contours, a.out, meta)
    refset.load(a.out)
    print(f"{len(segs)} songs cut to a segment, {len(missing)} left whole -> {a.out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("extract").set_defaults(fn=cmd_extract)
    sub.add_parser("page", help="rewrite the listening page from candidates.json").set_defaults(
        fn=lambda a: write_page(json.loads(CANDIDATES.read_text(encoding="utf-8"))["songs"]) or 0)
    s = sub.add_parser("select")
    s.add_argument("--want", type=int, default=150, help="stop after this many usable songs")
    s.add_argument("--max-examine", type=int, default=600)
    s.set_defaults(fn=cmd_select)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--public", action="store_true", help="accept any host name (ngrok); no protection")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("finalize")
    s.add_argument("--ticked", type=Path, default=TICKED)
    s.add_argument("--out", type=Path, default=FINAL)
    s.set_defaults(fn=cmd_finalize)
    s = sub.add_parser("full-previews")
    s.add_argument("--ids", nargs="+", default=[])
    s.add_argument("--all", action="store_true")
    s.set_defaults(fn=cmd_full_previews)
    s = sub.add_parser("segments")
    s.add_argument("list", type=Path)
    s.add_argument("--source", type=Path, default=FINAL)
    s.add_argument("--out", type=Path, default=ROOT / "data" / "demo_segments")
    s.add_argument("--allow-partial", action="store_true")
    s.set_defaults(fn=cmd_segments)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
