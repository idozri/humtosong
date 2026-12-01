"""Segment selection page, served by `demo_private.py serve` at /segments. Loopback only.

For each demo song: play the full-length melody preview, mark the melody track correct or
wrong, mark one 15-25 s segment, and (if wrong) preview and choose another track of the song.
Every change is saved to data/private/segments.csv, one row per touched song:

  song_id,start,end,status,source,track
  status  correct | wrong | empty (not judged)
  source  MIDI file under data/private/clean_midi/ that holds the chosen melody
  track   track index in that file
  start,end  seconds on the full-length preview of THAT track (0 = its first note)

Choosing another track clears the status and the segment: both belonged to the old track.
Nothing here touches data/demo_private or the matcher. `dp` is the demo_private module.
"""
from __future__ import annotations

import json
import threading
from urllib.parse import parse_qs, urlsplit

MIN_CANDIDATE_NOTES = 40   # tracks with fewer notes are not offered
_LOCK = threading.Lock()


class Selector:
    def __init__(self, dp):
        self.dp = dp
        cands = json.loads(dp.CANDIDATES.read_text(encoding="utf-8"))["songs"]
        self.rows = {r["id"]: r for r in cands if r.get("usable")}
        self._versions: dict[str, list[str]] | None = None
        self._tracks: dict[str, list[dict]] = {}

    # ---- tracks --------------------------------------------------------------------------
    def versions(self, sid: str) -> list[str]:
        """All MIDI files of the song, as in `select` (grouped by artist and title)."""
        if self._versions is None:
            by = {(g["artist"], g["title"]): g["versions"] for g in self.dp.rank_songs()}
            self._versions = {i: by.get((r["artist"], r["title"]), []) for i, r in self.rows.items()}
        return self._versions[sid] or [self.rows[sid]["source"]]

    def default_track(self, sid: str) -> tuple[str, int]:
        r = self.rows[sid]
        return r["source"], int(r["track"])

    def tracks(self, sid: str) -> list[dict]:
        """Candidate melody tracks over all versions, usable ones first, identical melodies once."""
        if sid in self._tracks:
            return self._tracks[sid]
        dp, found = self.dp, {}
        default = self.default_track(sid)
        versions = self.versions(sid)
        for source in sorted(versions, key=lambda v: (v != default[0], v)):   # default file wins a tie
            try:
                tracks = dp.read_tracks(dp.MIDI_ROOT / source)
            except Exception:
                continue
            for tr in tracks:
                if len(tr["notes"]) < MIN_CANDIDATE_NOTES:
                    continue
                mono = dp.to_mono(tr["notes"])
                if not len(mono):
                    continue
                key = mono[:, 2].astype(int).tobytes()
                is_default = (source, tr["index"]) == default
                if key in found and not is_default:
                    continue
                sc = dp.score_track(tr) or {"usable": False, "fail": ["few notes"], "score": -99.0}
                prog = tr["program"]
                found[key] = {"source": source, "track": tr["index"], "name": tr["name"] or "(unnamed)",
                              "instrument": dp.GM[prog] if prog is not None else "(none set)",
                              "notes": int(len(mono)), "sounding_sec": round(dp.poly_share(mono)[0]),
                              "range": f"{dp.note_name(mono[:, 2].min())}-{dp.note_name(mono[:, 2].max())}",
                              "usable": bool(sc["usable"]), "fail": sc["fail"], "score": sc["score"],
                              "default": is_default}
        out = sorted(found.values(), key=lambda t: (not t["default"], not t["usable"], -t["score"]))
        self._tracks[sid] = out
        return out

    def notes(self, sid: str, source: str, track: int):
        """Monophonic notes of one track. Only files that belong to the song are ever opened."""
        dp = self.dp
        if (source, track) == self.default_track(sid):
            return dp.read_tracks(dp.MELODY / f"{sid}.mid")[0]["notes"]
        if source not in self.versions(sid):
            raise ValueError("this file does not belong to the song")
        for tr in dp.read_tracks(dp.MIDI_ROOT / source):
            if tr["index"] == track:
                return dp.to_mono(tr["notes"])
        raise ValueError("no such track")

    def preview(self, sid: str, source: str, track: int) -> bytes:
        """Full-length WAV of the track, rendered once. Same files as `full-previews` for the default."""
        dp = self.dp
        out = dp.PRIV / "previews_full"
        if (source, track) == self.default_track(sid):
            path = out / f"{sid}.wav"
        else:
            if source not in self.versions(sid):
                raise ValueError("this file does not belong to the song")
            path = out / "alt" / f"{sid}__{self.versions(sid).index(source)}_{track}.wav"
        with _LOCK:
            if not path.is_file():
                notes = self.notes(sid, source, track)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.stem + ".part.wav")
                dp.render_preview(notes, tmp, seconds=float(notes[:, 1].max() - notes[0, 0]))
                tmp.replace(path)
        return path.read_bytes()

    # ---- saved choices -------------------------------------------------------------------
    def state(self) -> dict:
        dp = self.dp
        saved = dp.read_selection(dp.SEGMENTS)
        songs = []
        for sid, r in sorted(self.rows.items(), key=lambda kv: kv[1]["rank"]):
            source, track = self.default_track(sid)
            songs.append({"id": sid, "artist": r["artist"], "title": r["title"], "name": r.get("name") or "(unnamed)",
                          "guess": not dp.GOOD_NAME.search(r.get("name") or ""), "source": source, "track": track})
        return {"songs": songs, "saved": saved, "min": dp.SEG_MIN, "max": dp.SEG_MAX}

    def save(self, body: dict) -> dict:
        """Replace the row of one song. A row with nothing in it is removed."""
        dp = self.dp
        sid = body.get("id")
        if sid not in self.rows:
            raise ValueError("unknown song id")
        status = body.get("status") or ""
        if status not in ("", "correct", "wrong"):
            raise ValueError("status must be correct, wrong or empty")
        source, track = str(body.get("source")), int(body.get("track"))
        if (source, track) != self.default_track(sid) and not any(
                (t["source"], t["track"]) == (source, track) for t in self.tracks(sid)):
            raise ValueError("not a candidate track of this song")
        start, end = (None if body.get(k) is None else round(float(body[k]), 1) for k in ("start", "end"))
        for t in (start, end):
            if t is not None and not 0 <= t < 36000:
                raise ValueError("times must be positive seconds")
        if start is not None and end is not None and not dp.SEG_MIN <= end - start <= dp.SEG_MAX:
            raise ValueError(f"segment is {end - start:.1f} s, must be {dp.SEG_MIN:g}-{dp.SEG_MAX:g} s")
        with _LOCK:
            saved = dp.read_selection(dp.SEGMENTS)
            if status or start is not None or end is not None or (source, track) != self.default_track(sid):
                saved[sid] = {"start": start, "end": end, "status": status, "source": source, "track": track}
            else:
                saved.pop(sid, None)
            dp.write_selection(dp.SEGMENTS, saved)
        return {"saved": saved}


def handle_get(sel: Selector, path: str):
    """-> (code, body, content type), or None if the path is not ours."""
    url = urlsplit(path)
    q = {k: v[0] for k, v in parse_qs(url.query).items()}
    as_json = lambda obj: (200, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")
    if url.path == "/segments":
        return 200, PAGE.encode(), "text/html; charset=utf-8"
    if url.path == "/api/selection":
        return as_json(sel.state())
    if url.path not in ("/api/tracks", "/full.wav"):
        return None
    sid = q.get("id", "")
    if sid not in sel.rows:
        return 404, b"unknown song", "text/plain"
    try:
        if url.path == "/api/tracks":
            return as_json({"tracks": sel.tracks(sid)})
        return 200, sel.preview(sid, q.get("source", ""), int(q.get("track", ""))), "audio/wav"
    except (ValueError, OSError, IndexError) as e:
        return 400, str(e).encode(), "text/plain; charset=utf-8"


def handle_post(sel: Selector, raw: bytes):
    try:
        return 200, json.dumps(sel.save(json.loads(raw))).encode(), "application/json"
    except (ValueError, KeyError, TypeError, OSError) as e:
        return 400, json.dumps({"error": str(e)}).encode(), "application/json"


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pick demo segments</title>
<style>
:root{--bg:#fff;--fg:#1d2129;--mut:#667;--card:#f4f5f8;--acc:#2a6df4;--ok:#17803d;--bad:#c0392b;--line:#8884}
@media (prefers-color-scheme:dark){:root{--bg:#14161a;--fg:#e6e8ec;--mut:#99a;--card:#1e2128;--acc:#6f9bff;--ok:#4cc27a;--bad:#ff7b6b}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;z-index:2}
h1{font-size:1.1rem;margin:0 0 4px}.mut{color:var(--mut);font-size:.85rem}
main{padding:12px 16px;max-width:820px;margin:auto}
.card{background:var(--card);border-radius:10px;padding:10px 12px;margin:8px 0;border:2px solid transparent}
.card.ready{border-color:var(--ok)}.card.wrong{border-color:var(--bad)}
.head{display:flex;justify-content:space-between;gap:8px;align-items:baseline;flex-wrap:wrap;cursor:pointer}
.t{font-weight:600}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-top:8px}
audio{width:100%;margin-top:8px}
button{font:inherit;cursor:pointer;padding:5px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
button.on{background:var(--acc);border-color:var(--acc);color:#fff}
input[type=number]{font:inherit;width:6em;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:6px;padding:4px}
input[type=search]{font:inherit;padding:6px 10px;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:8px}
.msg{min-height:1.3em;margin-top:6px;font-size:.9rem}.msg.err{color:var(--bad)}
.track{border-top:1px solid var(--line);padding:6px 0}
</style></head><body>
<header><h1>Pick songs and segments (local only)</h1>
<div class="row"><span id="count"></span><input id="filter" type="search" placeholder="Search artist or title" aria-label="Search">
<label><input type="checkbox" id="only"> marked only</label></div>
<div class="mut">Open a song, listen, mark the track correct or wrong, then set the start and end of the part you would hum (15-25 s).
Everything is saved as you go. A song counts when it is marked correct and has a segment.</div></header>
<main id="list"></main>
<script>
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text) e.textContent = text; if (cls) e.className = cls; return e; };
const btn = (text, fn) => { const b = el("button", text); b.type = "button"; b.onclick = fn; return b; };
const fmt = s => s === null || s === undefined ? "-" : Math.floor(s / 60) + ":" + (s % 60).toFixed(1).padStart(4, "0");
let songs = [], saved = {}, MIN = 15, MAX = 25, open = null;

const row = s => saved[s.id] || {start: null, end: null, status: "", source: s.source, track: s.track};
const ready = r => r.status === "correct" && r.start !== null && r.end !== null;

function counts() {
  const rows = Object.values(saved), n = rows.filter(ready).length;
  $("count").textContent = n + " songs ready (aim 20-30) · " + rows.filter(r => r.status === "wrong").length + " marked wrong";
}
function summary(s) {
  const r = row(s), parts = [];
  if (r.status) parts.push("track " + r.status);
  if (r.start !== null || r.end !== null) parts.push(fmt(r.start) + " to " + fmt(r.end));
  if (r.source !== s.source || r.track !== s.track) parts.push("other track chosen");
  return parts.join(" · ");
}
function paint(card, s) {
  const r = row(s);
  card.classList.toggle("ready", ready(r));
  card.classList.toggle("wrong", r.status === "wrong");
  card.querySelector(".sum").textContent = summary(s);
  counts();
}
async function save(s, next, msg, card) {
  msg.className = "msg"; msg.textContent = "Saving...";
  try {
    const res = await fetch("/api/selection", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({id: s.id, ...next})});
    const j = await res.json();
    if (!res.ok) throw new Error(j.error);
    saved = j.saved; msg.textContent = "Saved."; paint(card, s); return true;
  } catch (e) { msg.className = "msg err"; msg.textContent = "Not saved: " + e.message; return false; }
}
const wavUrl = (s, source, track) => "/full.wav?" + new URLSearchParams({id: s.id, source, track});
async function loadAudio(audio, url, msg) {
  if (audio.dataset.url === url) return true;
  msg.className = "msg"; msg.textContent = "Rendering the preview...";
  const res = await fetch(url);
  if (!res.ok) { msg.className = "msg err"; msg.textContent = await res.text(); return false; }
  if (audio.src) URL.revokeObjectURL(audio.src);
  audio.src = URL.createObjectURL(await res.blob());   // a blob can be seeked; the plain server cannot
  audio.dataset.url = url; msg.textContent = "";
  return true;
}
function body(card, s) {
  const box = el("div"), audio = el("audio"), msg = el("div", "", "msg"), r0 = row(s);
  audio.controls = true;
  let stopAt = null;
  audio.ontimeupdate = () => { if (stopAt !== null && audio.currentTime >= stopAt) { audio.pause(); stopAt = null; } };
  const play = (from, to) => { if (from === null) return; stopAt = to; audio.currentTime = from; audio.play(); };
  const draft = {start: r0.start, end: r0.end};
  const state = () => ({...row(s), start: draft.start, end: draft.end});

  const verdict = el("div", "", "row"), ok = btn("Melody track is correct"), no = btn("Melody track is wrong");
  const mark = () => { const r = row(s); ok.classList.toggle("on", r.status === "correct"); no.classList.toggle("on", r.status === "wrong"); };
  const setStatus = async v => {
    const r = row(s);
    await save(s, {...r, status: r.status === v ? "" : v}, msg, card); mark();
    if (row(s).status === "wrong") showTracks();
  };
  ok.onclick = () => setStatus("correct"); no.onclick = () => setStatus("wrong");
  verdict.append(ok, no);

  const len = el("span", "", "mut"), inputs = {};
  const showLen = () => {
    if (draft.start === null || draft.end === null) { len.textContent = "set both markers"; return false; }
    const d = draft.end - draft.start, good = d >= MIN - 0.001 && d <= MAX + 0.001;
    len.textContent = d.toFixed(1) + " s" + (good ? "" : " (must be " + MIN + "-" + MAX + " s)");
    return good;
  };
  const setMark = async (key, value) => {
    draft[key] = value === null ? null : Math.max(0, Math.round(value * 10) / 10);
    inputs[key].value = draft[key] === null ? "" : draft[key];
    const good = showLen();
    if (draft.start !== null && draft.end !== null && !good) {
      msg.className = "msg err"; msg.textContent = "Not saved yet: the segment must be " + MIN + "-" + MAX + " s."; return;
    }
    await save(s, state(), msg, card);
  };
  const markers = ["start", "end"].map(key => {
    const line = el("div", "", "row"), input = el("input");
    input.type = "number"; input.step = "0.5"; input.min = "0"; input.value = draft[key] === null ? "" : draft[key];
    input.setAttribute("aria-label", key + " in seconds");
    input.onchange = () => setMark(key, input.value === "" ? null : Number(input.value));
    inputs[key] = input;
    line.append(el("span", key === "start" ? "Start (s)" : "End (s)"), input,
      btn("Set " + key + " here", () => setMark(key, audio.currentTime)));
    if (key === "start") line.append(btn("Play from start marker", () => play(draft.start, null)));
    else line.append(btn("Play from 3 s before end", () => play(draft.end === null ? null : Math.max(0, draft.end - 3), draft.end)));
    return line;
  });
  const segLine = el("div", "", "row");
  segLine.append(btn("Play segment", () => play(draft.start, draft.end)),
    btn("End = start + 20 s", () => { if (draft.start !== null) setMark("end", draft.start + 20); }), len);

  const others = el("div"), toggle = btn("Show other tracks of this song", () => showTracks());
  let listed = false;
  async function showTracks() {
    if (listed) return;
    listed = true; toggle.disabled = true;
    others.append(el("div", "Reading every version of the song...", "mut"));
    const j = await (await fetch("/api/tracks?id=" + s.id)).json();
    others.textContent = "";
    others.append(el("div", j.tracks.length + " candidate tracks. Preview one, then choose it. Choosing clears the verdict and segment.", "mut"));
    for (const t of j.tracks) {
      const d = el("div", "", "track"), r = row(s), current = r.source === t.source && r.track === t.track;
      d.append(el("div", t.name + " · " + t.instrument + (t.default ? " · original pick" : "") + (current ? " · IN USE" : "")),
        el("div", t.source + " #" + t.track + " · " + t.notes + " notes · sounds " + t.sounding_sec + " s · " + t.range +
          (t.usable ? "" : " · failed: " + t.fail.join(", ")), "mut"));
      const line = el("div", "", "row"), a = el("audio");
      a.controls = true; a.hidden = true;
      line.append(btn("Preview", async () => { if (await loadAudio(a, wavUrl(s, t.source, t.track), msg)) { a.hidden = false; a.play(); } }),
        btn("Use this track", async () => {
          if (await save(s, {start: null, end: null, status: "", source: t.source, track: t.track}, msg, card)) redraw();
        }));
      d.append(line, a); d.hidden = others.querySelectorAll(".track").length >= 10; others.append(d);
    }
    const hidden = () => others.querySelectorAll(".track[hidden]");
    if (hidden().length) {
      const more = btn("", () => { [...hidden()].slice(0, 10).forEach(d => d.hidden = false); label(); });
      const label = () => { more.textContent = "Show more tracks (" + hidden().length + " left)"; more.hidden = !hidden().length; };
      label(); others.append(more);
    }
  }
  function redraw() { box.replaceWith(body(card, s)); }

  box.append(el("div", "Track in use: " + (r0.source === s.source && r0.track === s.track ? "original pick (\\"" + s.name + "\\")" : r0.source + " #" + r0.track), "mut"),
    audio, verdict, ...markers, segLine, msg, toggle, others);
  box.className = "body";
  mark(); showLen();
  loadAudio(audio, wavUrl(s, r0.source, r0.track), msg);
  return box;
}
function render() {
  const q = $("filter").value.trim().toLowerCase(), only = $("only").checked, list = $("list");
  list.textContent = "";
  for (const s of songs) {
    if (only && !saved[s.id]) continue;
    if (q && !(s.artist + " " + s.title).toLowerCase().includes(q)) continue;
    const card = el("div", "", "card"), head = el("div", "", "head");
    head.append(el("span", s.artist + " - " + s.title + (s.guess ? "  (guessed track)" : ""), "t"), el("span", "", "sum mut"));
    head.tabIndex = 0;
    const toggle = () => {
      const was = card.querySelector(".body");
      document.querySelectorAll(".card .body").forEach(b => { b.querySelectorAll("audio").forEach(a => a.pause()); b.remove(); });
      if (!was) card.append(body(card, s));
      open = was ? null : s.id;
    };
    head.onclick = toggle;
    head.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } };
    card.append(head);
    list.append(card);
    paint(card, s);
    if (open === s.id) card.append(body(card, s));
  }
  counts();
}
$("filter").oninput = render;
$("only").onchange = render;
fetch("/api/selection").then(r => r.json()).then(j => { songs = j.songs; saved = j.saved; MIN = j.min; MAX = j.max; render(); })
  .catch(e => { $("count").textContent = "Could not load: " + e; });
</script></body></html>
"""
