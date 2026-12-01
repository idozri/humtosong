"""Local recording tool for the own-voice test set. Binds to loopback, never part of the service.
With --ngrok it can also be reached through an ngrok tunnel, behind a password.
With --public there is no host check and no password: anyone with the tunnel URL can use it.

  uv run python scripts/record_hums.py [--port 8766]      then open http://127.0.0.1:8766/
  uv run python scripts/record_hums.py --segments         new takes for the segment comparison

--segments lists only the songs of data/demo_segments_selection.json (built by
`demo_private.py segments`), asks for 2 takes per song and saves to data/demo_hums_segments/.
It is BLIND: takes are not judged, no rank or diagnosis is shown, no results.csv is written.
Each manifest line also holds the segment (seg_start, seg_end, source, track) and `listened`
(the segment was played on this page just before the take).

Reads the song list from data/demo_private/manifest.json (only id, artist, title).
Writes only under data/demo_hums/ (gitignored, dockerignored):
  <song_id>__<YYYYmmdd-HHMMSS-ffffff>__<part>.<webm|ogg|mp4>   the browser recording, as received
  manifest.jsonl   one JSON line per recording: file, song_id, artist, title, date, part, style,
                   voiced_share (0..1, null if the take could not be analysed). Takes recorded
                   before 2026-12-01 have no style or voiced_share.

Each saved take is judged by the frozen matcher (scripts/diagnose_hum.py): the rank of the true
song and the winner are shown on the page, the row is appended to data/demo_hums/results.csv,
and a rank above 1 gets a diagnosis report on the page. The manifest also keeps the voiced share.
Judging is diagnostic only and never changes matching.

The counter only counts manifest lines whose file still exists, so a bad take is
removed by deleting its audio file. Takes removed this way stay in results.csv (run
`python scripts/diagnose_hum.py reliability` after deleting, or delete their row).
"""
from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
import re
import secrets
import sys
import tempfile
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:   # so this file also works when loaded by path (tests)
    sys.path.insert(0, str(HERE))

import diagnose_hum  # noqa: E402
from humtosong.service import feedback  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data"
PARTS = ("chorus", "verse", "other")
STYLES = ("hum", "la", "na")
EXT = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "mp4"}   # what the demo recorder can produce
MAX_BYTES = 10 * 1024 * 1024
# --ngrok only: tunnel hostnames accepted next to localhost. Every request then needs the password.
NGROK_SUFFIXES = (".ngrok-free.app", ".ngrok-free.dev", ".ngrok.app", ".ngrok.dev", ".ngrok.io")
TAKES_PER_SONG = 2      # segment mode


class Store:
    """Song list and recordings under one data directory. `data` is only changed by tests."""

    def __init__(self, data: Path = DATA, analyze=None, judge=None, segments: bool = False):
        if segments and judge is not None:
            raise ValueError("segment takes are recorded blind: no judge")
        self.analyze = analyze   # audio bytes -> voiced share; None = do not analyse
        self.judge = judge       # (audio bytes, song id) -> (flat result, report); None = do not judge
        self.segments = segments
        self.data = data.resolve()
        self.out = self.data / ("demo_hums_segments" if segments else "demo_hums")
        self.manifest = self.out / "manifest.jsonl"
        self.results = self.out / "results.csv"
        refdir = self.data / ("demo_segments" if segments else "demo_private")
        man = json.loads((refdir / "manifest.json").read_text(encoding="utf-8"))
        self.songs = {s["id"]: {"id": s["id"], "artist": s["artist"], "title": s["title"]} for s in man["songs"]}
        self.protocol, self.changed = {}, set()
        if segments:
            snap = json.loads((self.data / "demo_segments_selection.json").read_text(encoding="utf-8"))
            self.protocol, self.changed = snap["songs"], set(snap["changed_tracks"])
            if set(self.protocol) != set(self.songs):
                raise ValueError("demo_segments and its selection snapshot differ: rebuild with `demo_private.py segments`")
            for sid, song in self.songs.items():
                song.update(start=self.protocol[sid]["start"], end=self.protocol[sid]["end"])
        bad = [i for i in self.songs if not re.fullmatch(r"[A-Za-z0-9_-]+", i)]
        if bad:
            raise ValueError(f"song ids unusable in a file name: {bad[:5]}")
        self.lock = threading.Lock()
        self._check_inside()

    def _check_inside(self) -> None:
        """Refuse to write if data/demo_hums (or its manifest) is a link leading out of data/."""
        for p in (self.out, self.manifest):
            if not p.resolve().is_relative_to(self.data):
                raise ValueError(f"{p} resolves outside {self.data}: refusing to write")

    def recordings(self) -> list[dict]:
        if not self.manifest.is_file():
            return []
        rows = []
        for line in self.manifest.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                if (self.out / row["file"]).is_file():
                    rows.append(row)
            except (ValueError, KeyError, TypeError):
                print(f"warning: unreadable line in {self.manifest}: {line[:80]!r}", file=sys.stderr)
        return rows

    def state(self) -> dict:
        per_song: dict[str, int] = {}
        for r in self.recordings():
            if self.segments and r.get("voiced_share") is None:
                continue   # unreadable take: it does not count towards the 2 takes
            per_song[r["song_id"]] = per_song.get(r["song_id"], 0) + 1
        return {"hums": sum(per_song.values()), "songs_hummed": len(per_song), "per_song": per_song}

    def _share(self, audio: bytes) -> float | None:
        """Analysis is informational: a failure must never lose or block a take."""
        if self.analyze is None:
            return None
        try:
            return round(self.analyze(audio), 3)
        except Exception as e:
            print(f"warning: could not analyse the take: {e}", file=sys.stderr)
            return None

    def _judged(self, audio: bytes, song_id: str) -> tuple[dict, dict | None]:
        """The matcher's verdict on the take. Like _share, a failure is logged and never loses the take."""
        try:
            return self.judge(audio, song_id)
        except Exception as e:
            print(f"warning: could not judge the take: {e}", file=sys.stderr)
            return {"judge_error": str(e)[:200]}, None

    def segment_wav(self, song_id: str) -> bytes:
        """The chosen segment of the chosen melody, as plain synth tones."""
        if song_id not in self.protocol:
            raise ValueError("unknown song id")
        dp = diagnose_hum.dp
        folder = "melody_alt" if song_id in self.changed else "melody_midi"
        notes = dp.read_tracks(self.data / "private" / folder / f"{song_id}.mid")[0]["notes"]
        start, end = self.protocol[song_id]["start"], self.protocol[song_id]["end"]
        notes = notes - [notes[0, 0], notes[0, 0], 0]           # time 0 = first note, as on the selection page
        notes = notes[(notes[:, 1] > start) & (notes[:, 0] < end)]
        if not len(notes):
            raise ValueError("the segment has no notes")
        notes[:, 0] = notes[:, 0].clip(min=start)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "segment.wav"
            dp.render_preview(notes, path, seconds=end - float(notes[0, 0]))
            return path.read_bytes()

    def save(self, song_id: str, part: str, style: str, mime: str, audio: bytes, listened: bool = False) -> dict:
        """The file name is built from whitelisted values only; nothing from the client is used as a path."""
        if song_id not in self.songs:
            raise ValueError("unknown song id")
        if part not in PARTS:
            raise ValueError(f"part must be one of {', '.join(PARTS)}")
        if style not in STYLES:
            raise ValueError(f"style must be one of {', '.join(STYLES)}")
        ext = EXT.get(mime.split(";")[0].strip().lower())
        if ext is None:
            raise ValueError(f"unsupported audio type {mime!r}")
        if not 0 < len(audio) <= MAX_BYTES:
            raise ValueError("recording is empty or too large")
        song = self.songs[song_id]
        with self.lock:
            self._check_inside()
            self.out.mkdir(parents=True, exist_ok=True)
            now = datetime.now().astimezone()
            name = f"{song_id}__{now:%Y%m%d-%H%M%S-%f}__{part}.{ext}"
            with open(self.out / name, "xb") as f:      # never overwrites an earlier take
                f.write(audio)
            row = {"file": name, "song_id": song_id, "artist": song["artist"], "title": song["title"],
                   "date": now.isoformat(timespec="seconds"), "part": part, "style": style,
                   "voiced_share": None if self.judge else self._share(audio)}
            if self.segments:
                p = self.protocol[song_id]
                row.update(seg_start=p["start"], seg_end=p["end"], source=p["source"], track=p["track"],
                           listened=listened)
            report = None
            if self.judge is not None:
                flat, report = self._judged(audio, song_id)
                row.update(flat)
            with open(self.manifest, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if self.judge is not None and "judge_error" not in row:
                try:
                    diagnose_hum.append_result(self.results, row, report)
                except OSError as e:
                    print(f"warning: could not write {self.results}: {e}", file=sys.stderr)
        return {**row, "report": report}   # the report goes to the page, not into the manifest


# pickMime() and the getUserMedia constraints are copied from the demo page
# (src/humtosong/service/static/index.html); tests/test_record_hums.py checks they stay identical.
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Record test hums</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--acc:#2f6fed;--rec:#d93b3b;--sel:#cfdcfb}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#9a9993;--card:#1f1f1d;--line:#33332f;--acc:#7aa2ff;--rec:#ff6b6b;--sel:#27375e}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,"Segoe UI",sans-serif}
main{max-width:620px;margin:0 auto;padding:0 16px 48px}
header{position:sticky;top:0;background:var(--bg);padding:12px 0;border-bottom:1px solid var(--line)}
#counter{font-weight:700;font-variant-numeric:tabular-nums}
#picked{margin:8px 0;min-height:1.5em;overflow-wrap:anywhere}
.row{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
button{font:inherit;cursor:pointer}
#btn{font-weight:600;color:#fff;background:var(--acc);border:0;border-radius:999px;padding:10px 24px}
#btn.rec{background:var(--rec)}
#btn:disabled{opacity:.5;cursor:default}
fieldset{border:0;padding:0;margin:0;display:flex;gap:12px}
#status{color:var(--mut);min-height:1.5em;margin-top:6px}
#err{color:var(--rec)}
#verdict{margin:8px 0;font-weight:600}
#verdict .big{font-size:1.05rem}
#verdict .mut{color:var(--mut);font-weight:400}
.diag{font-weight:400;border-top:1px solid var(--line);margin-top:8px;padding-top:4px}
.diag h3{font-size:.95rem;margin:12px 0 4px}
.diag ol{padding-left:20px;margin:0}
.diag li{margin-bottom:4px;overflow-wrap:anywhere}
.diag[hidden]{display:none}
#filter{width:100%;font:inherit;padding:10px 14px;margin:12px 0;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:10px}
ul{list-style:none;padding:0;margin:0}
li button{display:flex;justify-content:space-between;gap:12px;width:100%;text-align:left;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 14px;margin-bottom:6px}
li button.on{background:var(--sel);border-color:var(--acc)}
#takes{color:var(--mut);font-size:.9rem}
.n{color:var(--mut);white-space:nowrap;font-variant-numeric:tabular-nums}
</style></head><body><main>
<header>
  <div id="counter" aria-live="polite">Loading...</div>
  <div id="picked">Pick a song below.</div>
  <div class="row">
    <fieldset id="parts" aria-label="Which part">
      <label><input type="radio" name="part" value="chorus"> chorus</label>
      <label><input type="radio" name="part" value="verse"> verse</label>
      <label><input type="radio" name="part" value="other"> other</label>
    </fieldset>
    <fieldset id="styles" aria-label="How you sing it">
      <label><input type="radio" name="style" value="hum"> hum</label>
      <label><input type="radio" name="style" value="la"> la</label>
      <label><input type="radio" name="style" value="na"> na</label>
    </fieldset>
    <button id="btn" disabled>Record</button>
  </div>
  <div class="row" id="seg" hidden><button id="listen" type="button">Listen to the segment</button><span id="segtimes"></span></div>
  <div id="status" aria-live="polite"></div>
  <div id="err" role="alert"></div>
</header>
<div id="verdict" aria-live="polite"></div>
<input id="filter" type="search" placeholder="Search artist or title" aria-label="Search songs" autocomplete="off">
<ul id="takes" aria-label="Takes this session"></ul>
<ul id="list"></ul>
</main>
<script>
const SECONDS = 10;
const $ = id => document.getElementById(id);
let takes = 0, heard = false, player = null;   // takes > 0: segment mode
let songs = [], perSong = {}, selected = null, recorder = null, chunks = [], timer = null, stream = null, busy = false;

function pickMime() {
  const c = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  return c.find(t => window.MediaRecorder && MediaRecorder.isTypeSupported(t)) || "";
}
const part = () => { const r = document.querySelector("input[name=part]:checked"); return r ? r.value : null; };
const style = () => { const r = document.querySelector("input[name=style]:checked"); return r ? r.value : null; };
const name = s => s.artist + " - " + s.title;
const recording = () => recorder && recorder.state === "recording";

// song and part are locked from the click until the take is saved, so it cannot be mislabelled
function controls() {
  $("btn").disabled = !recording() && (busy || !selected || !part() || !style());
  $("parts").disabled = busy;
  $("styles").disabled = busy;
  $("listen").disabled = busy;
  document.querySelectorAll("#list button").forEach(b => b.disabled = busy);
}
function render() {
  const q = $("filter").value.trim().toLowerCase();
  $("list").textContent = "";
  for (const s of songs.filter(s => !q || name(s).toLowerCase().includes(q))) {
    const li = document.createElement("li"), b = document.createElement("button");
    const t = document.createElement("span"), n = document.createElement("span");
    t.textContent = name(s);
    n.className = "n";
    n.textContent = takes ? (perSong[s.id] || 0) + " of " + takes + " takes" : perSong[s.id] ? perSong[s.id] + " recorded" : "";
    b.type = "button";
    b.classList.toggle("on", !!selected && selected.id === s.id);
    b.append(t, n);
    b.onclick = () => select(s);
    li.append(b);
    $("list").append(li);
  }
  controls();
}
function select(s) {
  if (!selected || selected.id !== s.id) document.querySelectorAll("input[name=part]").forEach(r => r.checked = false);
  if (takes && (!selected || selected.id !== s.id)) { stopPlayer(); heard = false; }
  selected = s;
  if (takes) {
    const t = x => Math.floor(x / 60) + ":" + (x % 60).toFixed(1).padStart(4, "0");
    $("seg").hidden = false;
    $("segtimes").textContent = "Segment " + t(s.start) + " to " + t(s.end);
  }
  $("picked").textContent = "Selected: " + name(s);
  $("status").textContent = "Choose the part and style, then record.";
  $("err").textContent = "";
  render();
}
function stopPlayer() { if (player) player.pause(); player = null; }
$("listen").onclick = () => {
  stopPlayer();
  player = new Audio("/api/segment.wav?song_id=" + selected.id);
  heard = true;
  player.play().catch(e => { $("err").textContent = "Cannot play: " + e.message; });
};
function showState(j) {
  perSong = j.per_song;
  if (takes) {
    const done = songs.reduce((n, s) => n + Math.min(perSong[s.id] || 0, takes), 0);
    $("counter").textContent = done + " of " + takes * songs.length + " takes recorded, " + songs.length + " songs (blind: no ranks shown)";
    return;
  }
  $("counter").textContent = j.hums + " hum" + (j.hums === 1 ? "" : "s") + " recorded, " +
    j.songs_hummed + " different song" + (j.songs_hummed === 1 ? "" : "s");
}
async function api(url, options) {
  const r = await fetch(url, options);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
  return j;
}
async function start() {
  $("err").textContent = "";
  stopPlayer();
  busy = true; controls();
  const song = selected, which = part(), how = style();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    const mime = pickMime();
    recorder = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
    chunks = [];
    recorder.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
    recorder.onstop = () => save(song, which, how);
    recorder.start();
  } catch (e) {
    if (stream) stream.getTracks().forEach(t => t.stop());
    busy = false; controls();
    $("err").textContent = "Cannot use the microphone: " + e.message;
    return;
  }
  let left = SECONDS;
  $("status").textContent = "Recording... " + left + " s";
  $("btn").textContent = "Stop";
  $("btn").classList.add("rec");
  controls();
  timer = setInterval(() => {
    left -= 1;
    $("status").textContent = "Recording... " + left + " s";
    if (left <= 0) stop();
  }, 1000);
}
function stop() {
  clearInterval(timer);
  if (recording()) recorder.stop();
  if (stream) stream.getTracks().forEach(t => t.stop());
  $("btn").classList.remove("rec");
  $("btn").textContent = "Record";
  controls();
}
// Verdict from the matcher. Everything is written with textContent: report text is never parsed as HTML.
function rankText(r) {
  if (!r) return "not ranked";
  if (r.no_pitch) return "no pitch";
  return "rank " + r.rank;
}
function section(title, items, empty) {
  const wrap = document.createElement("div"), h = document.createElement("h3"), ol = document.createElement("ol");
  h.textContent = title;
  wrap.append(h, ol);
  if (!items.length) {
    const li = document.createElement("li");
    li.textContent = empty;
    ol.append(li);
  }
  for (const text of items) {
    const li = document.createElement("li");
    li.textContent = text;
    ol.append(li);
  }
  return wrap;
}
function verdict(saved) {
  const box = $("verdict");
  box.textContent = "";
  const r = saved.report;
  if (!r) {
    if (saved.judge_error) box.textContent = "Not ranked: " + saved.judge_error;
    return;
  }
  if (r.no_pitch) {
    box.textContent = "No pitch found in this take, so the true song was not ranked.";
    return;
  }
  const top = document.createElement("div");
  top.className = "big";
  top.textContent = r.found ? "Found: the true song is at rank 1."
    : "True song at rank " + r.rank + ". Winner: " + r.winner.label + ".";
  box.append(top);
  if (r.found) return;
  const det = document.createElement("div"), btn = document.createElement("button");
  det.className = "diag";
  det.hidden = true;
  btn.type = "button";
  btn.textContent = "Show diagnosis";
  btn.onclick = () => {
    det.hidden = !det.hidden;
    btn.textContent = det.hidden ? "Show diagnosis" : "Hide diagnosis";
  };
  det.append(
    section("Most likely causes, ranked by evidence", r.causes.map(c => c.text), "None of the measured checks is outside its limit."),
    section("Evidence checks", r.checks.map(c => (c.flag ? "[flag] " : "") + c.name + ": " + c.value + ". " + c.text), ""),
    section("What would have rescued it (diagnostic only, one change at a time)",
      r.rescues.map(x => x.name + ": rank " + (x.rank === null ? "none" : x.rank) + " (" + x.effect + ")"), ""));
  const note = document.createElement("p");
  note.className = "mut";
  note.textContent = r.note;
  det.append(note);
  box.append(btn, det);
}
async function save(song, which, how) {
  $("status").textContent = "Saving...";
  const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
  try {
    const j = await api("/api/hums?" + new URLSearchParams({ song_id: song.id, part: which, style: how, listened: heard ? 1 : 0 }),
      { method: "POST", headers: { "Content-Type": blob.type }, body: blob });
    showState(j);
    heard = false;
    const v = j.saved.voiced_share;
    const voiced = v === null ? "voiced share unavailable" : "voiced " + Math.round(100 * v) + "%";
    $("status").textContent = "Saved, " + voiced + "." + (j.tip ? " " + j.tip : "");
    verdict(j.saved);
    window.scrollTo(0, 0);   // the verdict is just under the header, not inside it (it can be long)
    const li = document.createElement("li");
    li.textContent = name(song) + " · " + which + " · " + how + " · " + voiced + (takes ? "" : " · " + rankText(j.saved.report));
    $("takes").prepend(li);
  } catch (e) {
    $("status").textContent = "";
    $("err").textContent = "NOT saved: " + e.message;
  } finally {
    busy = false; render();
  }
}
$("btn").onclick = () => recording() ? stop() : start();
$("filter").oninput = render;
$("parts").onchange = controls;
$("styles").onchange = controls;
Promise.all([api("/api/songs"), api("/api/state")])
  .then(([s, st]) => { songs = s.songs; takes = s.takes; showState(st); render(); })
  .catch(e => { $("err").textContent = "Could not load: " + e.message; });
</script>
</body></html>
"""


def make_server(store: Store, port: int, password: str | None = None,
                public: bool = False) -> ThreadingHTTPServer:
    """password=None: localhost only. With a password: ngrok hostnames too, and every request must send it."""
    class Handler(BaseHTTPRequestHandler):
        server_version = "record-hums"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _known_host(self) -> bool:   # refuse DNS rebinding and pages from other origins
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            name = host.split(":")[0].lower()
            if name in ("127.0.0.1", "localhost"):
                return origin in (None, f"http://{host}")
            return password is not None and name.endswith(NGROK_SUFFIXES) and origin in (None, f"https://{host}")

        def _signed_in(self) -> bool:   # HTTP Basic; any user name
            if password is None:
                return True
            kind, _, token = self.headers.get("Authorization", "").partition(" ")
            try:
                given = base64.b64decode(token, validate=True).partition(b":")[2]
            except ValueError:
                return False
            return kind.lower() == "basic" and hmac.compare_digest(given, password.encode())

        def _refused(self) -> bool:
            """Send 403 or 401 and return True when the request may not proceed."""
            if public:
                return False
            if not self._known_host():
                self._json(403, {"error": "forbidden"})
            elif not self._signed_in():
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Basic realm="record-hums", charset="UTF-8"')
                self.send_header("Content-Length", "0")
                self.end_headers()
            else:
                return False
            return True

        def do_GET(self):
            if self._refused():
                return
            path = urlsplit(self.path).path
            if path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/songs":
                rows = sorted(store.songs.values(), key=lambda s: (s["artist"].casefold(), s["title"].casefold()))
                return self._json(200, {"songs": rows, "takes": TAKES_PER_SONG if store.segments else 0})
            if path == "/api/state":
                return self._json(200, store.state())
            if path == "/api/segment.wav" and store.segments:
                try:
                    q = parse_qs(urlsplit(self.path).query)
                    return self._send(200, store.segment_wav(q.get("song_id", [""])[0]), "audio/wav")
                except (ValueError, OSError, IndexError) as e:
                    return self._json(400, {"error": str(e)})
            self._json(404, {"error": "not found"})

        def do_POST(self):
            url = urlsplit(self.path)
            if self._refused():
                return
            if url.path != "/api/hums":
                return self._json(403, {"error": "forbidden"})
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._json(411, {"error": "length required"})
            if not 0 < n <= MAX_BYTES:
                return self._json(413, {"error": "recording is empty or too large"})
            audio = self.rfile.read(n)
            q = parse_qs(url.query)
            try:
                if len(audio) != n:
                    raise ValueError("upload was cut off")
                row = store.save(q.get("song_id", [""])[0], q.get("part", [""])[0], q.get("style", [""])[0],
                                 self.headers.get("Content-Type", ""), audio, q.get("listened", ["0"])[0] == "1")
            except (ValueError, OSError) as e:
                return self._json(400, {"error": str(e)})
            share = row["voiced_share"]
            tip = None if share is None else feedback.voicing_tip(share)
            self._json(200, {"saved": row, "tip": tip, **store.state()})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)   # loopback only


def voiced_share_of():
    """audio bytes -> voiced share. Decoding and pitch only: nothing is matched."""
    from humtosong import pitch
    from humtosong.service.engine import Engine
    from humtosong.service.settings import Settings

    decoder = Engine(Settings.from_env())   # decode() only; no reference set is loaded
    return lambda audio: feedback.voiced_share(*pitch.extract(decoder.decode(audio), "tiny"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--segments", action="store_true", help="blind takes of the selected segments")
    ap.add_argument("--ngrok", action="store_true",
                    help="also accept requests through an ngrok tunnel; every request then needs a password "
                         "(HTS_RECORD_PASSWORD, or a random one printed at start)")
    ap.add_argument("--public", action="store_true", help="no host check and no password (any tunnel)")
    a = ap.parse_args(argv)
    password = None
    if a.ngrok and not a.public:
        password = os.environ.get("HTS_RECORD_PASSWORD") or secrets.token_urlsafe(9)
        if len(password) < 8:
            print("cannot start: HTS_RECORD_PASSWORD must be at least 8 characters")
            return 1
    try:
        if a.segments:
            store = Store(analyze=voiced_share_of(), segments=True)
        else:
            bench = diagnose_hum.Diagnoser()   # loads the demo reference set and the decoder once
            store = Store(judge=bench.take)
    except (OSError, ValueError, KeyError) as e:
        print(f"cannot start: {e}")
        return 1
    srv = make_server(store, a.port, password, a.public)
    if a.public:
        print(f"PUBLIC, no protection: run `ngrok http {a.port}`; anyone with that URL can use this page")
    print(f"http://127.0.0.1:{a.port}/   (Ctrl+C to stop; {len(store.songs)} songs, saving to {store.out})")
    if password:
        print(f"ngrok mode: run `ngrok http {a.port}` in another terminal. User name: anything. Password: {password}")
    sys.stdout.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
