"""Substitute-swear editor: a local page for tweaking how replacement words
sound in a speaker's voice, on a video processed by companion/offline.py.

    companion/.venv/bin/python companion/editor_server.py
    then open http://127.0.0.1:47824

Only listens on this computer. Projects are the folders in media/.
"""
import io
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile

from editor_audio import DEFAULTS, SR, Editor, Project, export, mux_video

HERE = Path(__file__).resolve().parent
MEDIA = HERE.parent / "media"
SUBS = HERE.parent / "substitutes"  # stand-in map and its review page (/subs)
SUBS_FILES = {"sense.js": "text/javascript", "fit.js": "text/javascript", "senses.json": "application/json", "map.json": "application/json", "review.json": "application/json"}
PAGE = HERE / "editor" / "index.html"
REVIEW = HERE / "editor" / "review.html"  # watch a finished video and report swears that got through
MISSES = HERE.parent / "training" / "misses.jsonl"
PORT = 47824

projects = {}
editor = Editor()
render_lock = threading.Lock()
rendered = {}  # render id -> {context, original, word}


def project(pid):
    if pid not in projects:
        d = MEDIA / pid
        if not (d / "swears.json").exists():
            raise KeyError(pid)
        projects[pid] = Project(d)
    return projects[pid]


def wav_bytes(x, sr=SR):
    x = np.asarray(x, np.float32)
    buf = io.BytesIO()
    soundfile.write(buf, (x.T if x.ndim == 2 else x), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def presets_path(pid):
    return MEDIA / pid / "presets.json"


def edits_path(pid):
    """Each swear's settings as last made in the editor (used by export)."""
    return MEDIA / pid / "edits.json"


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def safe_id(pid):
    import re

    if not re.fullmatch(r"[\w-]+", pid or ""):
        raise KeyError(pid)
    return pid


def read_misses():
    if not MISSES.exists():
        return []
    return [json.loads(line) for line in MISSES.read_text().splitlines() if line.strip()]


def write_misses(items):
    MISSES.parent.mkdir(exist_ok=True)
    MISSES.write_text("".join(json.dumps(m) + "\n" for m in items))


def export_video(pid, edits):
    """Whole audio with every substitute, then the video with that audio
    (if the video was downloaded as media/<id>.video.mp4)."""
    p = project(pid)
    t = time.perf_counter()
    wav = MEDIA / pid / "final.wav"
    with render_lock:
        done = export(editor, p, edits, wav)
    video = MEDIA / f"{pid}.video.mp4"
    out = wav
    if video.exists():
        out = mux_video(video, wav, MEDIA / pid / "final.mp4")
    return {"path": str(out), "video": out.suffix == ".mp4", "swears": done, "seconds": round(time.perf_counter() - t, 1)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path, ctype):
        """A file with HTTP Range support, so the video can be scrubbed."""
        size = path.stat().st_size
        rng = self.headers.get("Range")
        a, b = 0, size - 1
        if rng and rng.startswith("bytes="):
            lo, _, hi = rng[6:].partition("-")
            a = int(lo) if lo else max(0, size - int(hi))
            b = int(hi) if lo and hi else size - 1
        b = min(b, size - 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(b - a + 1))
        if rng:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(a)
                left = b - a + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/review":
                return self.send(200, REVIEW.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/video":  # final.mp4 (finished) or the downloaded original
                pid = safe_id(q["id"])
                f = MEDIA / pid / "final.mp4" if q.get("which", "final") == "final" else MEDIA / f"{pid}.video.mp4"
                if not f.exists():
                    return self.send(404, {"error": f"no {f.name}"})
                return self.send_file(f, "video/mp4")
            if u.path == "/api/review":  # fresh from disk: what the pipeline caught, and what it only suspected
                d = MEDIA / safe_id(q["id"])
                meta = MEDIA / f"{q['id']}.txt"
                return self.send(200, {"swears": read_json(d / "swears.json") or [], "suspects": read_json(d / "suspects.json") or [],
                                       "title": meta.read_text().split("|")[0] if meta.exists() else q["id"]})
            if u.path == "/api/peaks":  # waveform for the review page: [min, max] per pixel
                d = MEDIA / safe_id(q["id"])
                f = d / ("final.wav" if q.get("which", "final") == "final" else "mix.wav")
                info = soundfile.info(str(f))
                a, b = max(0.0, float(q["start"])), min(info.duration, float(q["end"]))
                x, sr = soundfile.read(str(f), start=int(a * info.samplerate), stop=max(int(a * info.samplerate) + 1, int(b * info.samplerate)), dtype="float32", always_2d=True)
                x = x.mean(axis=1)
                n = max(1, min(2000, int(q.get("n", 800))))
                edges = np.linspace(0, len(x), n + 1).astype(int)
                mins = [float(x[i:j].min()) if j > i else 0.0 for i, j in zip(edges[:-1], edges[1:])]
                maxs = [float(x[i:j].max()) if j > i else 0.0 for i, j in zip(edges[:-1], edges[1:])]
                return self.send(200, {"start": a, "end": b, "min": mins, "max": maxs})
            if u.path == "/api/misses":
                pid = q.get("id")
                return self.send(200, [m for m in read_misses() if not pid or m["video"] == pid])
            if u.path == "/subs":
                return self.send(200, (SUBS / "review.html").read_bytes(), "text/html; charset=utf-8")
            if u.path.startswith("/subs/") and u.path[6:] in SUBS_FILES:
                f = SUBS / u.path[6:]
                return self.send(200, f.read_bytes() if f.exists() else b"{}", SUBS_FILES[u.path[6:]])
            if u.path == "/api/projects":
                items = []
                for d in sorted(MEDIA.glob("*/swears.json")):
                    meta = MEDIA / f"{d.parent.name}.txt"  # "title|seconds"
                    title = meta.read_text().split("|")[0] if meta.exists() else d.parent.name
                    items.append({"id": d.parent.name, "title": title, "final": (d.parent / "final.mp4").exists(),
                                  "original": (MEDIA / f"{d.parent.name}.video.mp4").exists()})
                return self.send(200, items)
            if u.path == "/api/project":
                p = project(q["id"])
                pr = json.loads(presets_path(q["id"]).read_text()) if presets_path(q["id"]).exists() else {}
                speakers = {}
                for w in p.words:
                    if w.get("speaker") is not None:
                        speakers[w["speaker"]] = speakers.get(w["speaker"], 0) + 1
                words = [{"text": w["text"], "start": w["start"], "end": w["end"]} for w in p.words]
                return self.send(200, {"swears": p.swears, "words": words, "speakers": speakers, "voices": p.voices, "presets": pr, "defaults": DEFAULTS,
                                       "edits": read_json(edits_path(q["id"])), "hasVideo": (MEDIA / f"{q['id']}.video.mp4").exists()})
            if u.path == "/api/audio":
                p = project(q["id"])
                return self.send(200, wav_bytes(p.slice(q.get("track", "mix"), float(q["start"]), float(q["end"]))), "audio/wav")
            if u.path == "/api/rendered":
                r = rendered[q["rid"]]
                return self.send(200, wav_bytes(r[q.get("which", "context")]), "audio/wav")
            return self.send(404, {"error": "not found"})
        except KeyError as e:
            return self.send(404, {"error": f"unknown {e}"})
        except Exception as e:
            return self.send(500, {"error": str(e)})

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if u.path == "/api/render":
                p = project(body["id"])
                t = time.perf_counter()
                with render_lock:  # one OmniVoice run at a time
                    r = editor.render(p, int(body["index"]), body.get("settings") or {})
                rid = uuid.uuid4().hex[:12]
                rendered[rid] = {"context": r["context"], "original": r["original"], "word": r["word"] if len(r["word"]) else np.zeros(SR // 10, np.float32),
                                 "sentence": r["sentence"] if r.get("sentence") is not None else np.zeros(SR // 10, np.float32)}
                while len(rendered) > 40:
                    rendered.pop(next(iter(rendered)))
                return self.send(200, {"rid": rid, "info": r["info"], "start": r["start"], "seconds": round(time.perf_counter() - t, 2), "hasSentence": r.get("sentence") is not None})
            if u.path == "/api/subs-review":
                (SUBS / "review.json").write_text(json.dumps(body, indent=1))
                return self.send(200, {"ok": True})
            if u.path == "/api/edits":
                path = edits_path(body["id"])
                ed = read_json(path)
                ed[str(body["index"])] = body["settings"]
                path.write_text(json.dumps(ed, indent=1))
                return self.send(200, {"ok": True})
            if u.path == "/api/export":
                return self.send(200, export_video(body["id"], body.get("edits") or {}))
            if u.path == "/api/reveal":  # show the exported file in Finder
                import subprocess

                f = MEDIA / body["id"] / body["name"]
                if body["name"] in ("final.mp4", "final.wav") and f.exists():
                    subprocess.run(["open", "-R", str(f)])
                return self.send(200, {"ok": True})
            if u.path == "/api/misses":  # a swear that got through, from the review page
                pid = safe_id(body["video"])
                a, b = round(float(body["start"]), 3), round(float(body["end"]), 3)
                word = str(body.get("word", "")).strip()
                if not word or not b > a:
                    return self.send(400, {"error": "needs what was said and an end after the start"})
                items = read_misses()
                items.append({"id": uuid.uuid4().hex[:10], "video": pid, "start": a, "end": b, "word": word,
                              "kind": body.get("kind") if body.get("kind") in ("missed", "leftover", "false", "other") else "missed",
                              "note": str(body.get("note", "")).strip(), "added": time.strftime("%Y-%m-%d %H:%M"), "by": "review page"})
                write_misses(items)
                return self.send(200, [m for m in items if m["video"] == pid])
            if u.path == "/api/misses/delete":
                items = read_misses()
                gone = [m for m in items if m["id"] == body["mid"]]
                write_misses([m for m in items if m["id"] != body["mid"]])
                pid = gone[0]["video"] if gone else None
                return self.send(200, [m for m in read_misses() if m["video"] == pid])
            if u.path == "/api/presets":
                path = presets_path(body["id"])
                pr = json.loads(path.read_text()) if path.exists() else {}
                pr[str(body["speaker"])] = body["settings"]
                path.write_text(json.dumps(pr, indent=1))
                return self.send(200, {"ok": True, "presets": pr})
            return self.send(404, {"error": "not found"})
        except Exception as e:
            return self.send(500, {"error": str(e)})


def main():
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Substitute-swear editor: http://127.0.0.1:{PORT}  (projects in {MEDIA})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
