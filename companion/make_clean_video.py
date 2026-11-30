"""One command from a YouTube link to a finished clean video: every swear
replaced by an auto-fitted stand-in in the speaker's own voice.

    companion/.venv/bin/python companion/make_clean_video.py URL [--from 2:40 --to 7:40]

Steps (each timed, saved to media/<project>/pipeline.json):
  1. download   720p video + audio (yt-dlp; only the section if --from/--to)
  2. process    offline.py in its own process: separate voice/music, Whisper,
                align the swears, speakers, find swears, voice samples
  3. fit        the editor's auto-fit for each swear (substitutes/fit.js via
                companion/tools/autofit.js), made in the voice heard right
                around that swear (editor_audio.local_pieces): OmniVoice clones
                it, IndexTTS2 re-says the sentence with the original's emotion
                and the stand-in is cut out (--engine omni: OmniVoice only);
                then re-fitted with the made word's real length
  4. export     whole audio with every stand-in, each spot checked by Whisper,
                then the video with that audio: media/<project>/final.mp4

The project opens in the editor (companion/editor_server.py) like any other.
Swears you've already edited there (edits.json) keep your settings; the rest
use the auto-fit, saved to auto-edits.json.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MEDIA = ROOT / "media"
YTDLP = HERE / ".venv" / "bin" / "yt-dlp"
PY = sys.executable


def seconds(t):
    """'2:40' / '160' / '1:02:03' -> seconds."""
    if t is None:
        return None
    s = 0.0
    for part in str(t).split(":"):
        s = s * 60 + float(part)
    return s


def video_id(url):
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", url)
    return m.group(1) if m else (url if re.fullmatch(r"[\w-]{11}", url) else None)


def download(url, pid, start, end):
    video = MEDIA / f"{pid}.video.mp4"
    audio = MEDIA / f"{pid}.flac"
    meta = MEDIA / f"{pid}.txt"
    if not video.exists():
        cmd = [str(YTDLP), "-q", "--no-warnings", "-f", "bv*[height<=720][ext=mp4]+ba/b[height<=720]", "--merge-output-format", "mp4",
               "-o", str(video)]
        if start is not None:
            # Cut on exact frames so the picture and the processed audio line up.
            cmd += ["--download-sections", f"*{start}-{end}", "--force-keyframes-at-cuts"]
        subprocess.run(cmd + [url], check=True)
    if not audio.exists():  # offline.py works on the same audio the video has
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-c:a", "flac", str(audio)], check=True)
    if not meta.exists():
        info = subprocess.run([str(YTDLP), "--no-warnings", "--skip-download", "--print", "%(title)s|%(duration)s", url],
                              capture_output=True, text=True, check=True).stdout.strip()
        title, dur = info.rsplit("|", 1)
        if start is not None:
            f = lambda s: f"{int(s // 60)}:{int(s % 60):02d}"  # noqa: E731
            title, dur = f"{title} ({f(start)}–{f(end)})", str(int(end - start))
        meta.write_text(f"{title}|{dur}")
    return video, audio


def auto_fits(folder, measured, engine):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(measured, f)
    out = subprocess.run(["node", str(HERE / "tools" / "autofit.js"), str(folder), f.name, engine], capture_output=True, text=True, check=True).stdout
    Path(f.name).unlink()
    return json.loads(out)


def spanned(sw, s):
    """The swear as the stand-in replaces it (the auto-fit can swap more words), as render() does."""
    if s.get("span"):
        a, b = float(s["span"][0]), float(s["span"][1])
        return {**sw, "start": a, "end": b, "roomEnd": max(sw["roomEnd"], b)}
    return sw


def plan_all(project, fits, mine, presets, engine):
    from editor_audio import DEFAULTS

    out = {}
    for i, sw in enumerate(project.swears):
        if str(i) in mine:  # yours from the editor, as you left it
            out[str(i)] = {**DEFAULTS, **mine[str(i)]}
            continue
        # Said over someone else: the sentence around it is the other person's, so
        # IndexTTS2 would copy the wrong words and delivery; OmniVoice says the word alone.
        s = {**DEFAULTS, **presets.get(str(sw["speaker"]), {}), "say": sw["say"], "auto": True,
             "engine": "omni" if sw.get("overlap") else engine, "check": False}
        f = fits[i]
        if f:
            s.update(say=f["say"], place=f["place"], allowed=f["allowed"], speed=f["speed"], span=f["span"])
        out[str(i)] = s
    return out


def fit_all(editor, project, folder, engine):
    """Settings for every swear: your saved edit if any, else the auto-fit,
    re-fitted (up to 3 passes) once each word is made and its real length
    known. With IndexTTS2, every speaker voice is made by OmniVoice first,
    then IndexTTS2 stays loaded for all the swears (one model at a time);
    a swear IndexTTS2 can't do falls back to OmniVoice (made at export)."""
    mine = json.loads((folder / "edits.json").read_text()) if (folder / "edits.json").exists() else {}
    presets = json.loads((folder / "presets.json").read_text()) if (folder / "presets.json").exists() else {}
    measured, failed = {}, {}
    settings = plan_all(project, auto_fits(folder, measured, engine), mine, presets, engine)
    todo = [i for i, sw in enumerate(project.swears) if sw["speaker"] is not None]
    if engine == "index":
        for i in todo:
            s = settings[str(i)]
            if s["engine"] == "index":
                editor.styled_word(project, project.swears[i]["speaker"], spanned(project.swears[i], s), s, s["say"].strip(), voice_only=True)
        editor.keep_index = True
    try:
        for p in range(3):
            for k, i in enumerate(todo):
                s = settings[str(i)]
                if str(i) in failed:
                    continue
                try:
                    r = editor.render(project, i, s, context=0.5)
                    why = r["info"].get("why")
                except Exception as e:  # IndexTTS2 too big / failed: OmniVoice instead
                    r, why = None, f"{type(e).__name__}: {e}"
                if why:
                    if s["engine"] == "index":
                        failed[str(i)] = why
                    continue
                measured[f"{s['engine']}|{project.swears[i]['speaker']}|{s['say'].lower().strip()}"] = r["info"]["natural"]
                print(f"  pass {p + 1}: {k + 1}/{len(todo)} {project.swears[i]['start']:.1f} s -> {s['say']}", flush=True)
            new = plan_all(project, auto_fits(folder, measured, engine), mine, presets, engine)
            changed = [k for k in new if new[k] != settings[k] and k not in failed]
            settings = {k: (settings[k] if k in failed else new[k]) for k in new}
            if not changed:
                break
    finally:
        editor.keep_index = False
        editor.index.stop()
    for k in failed:
        settings[k] = {**settings[k], "engine": "omni"}
    return settings, {k for k in settings if k in mine}, failed


def log_processing(t0, what):
    """Count this run in the project's time log (tools/timelog.py), even the
    part that runs after Claude's reply has finished."""
    from datetime import datetime, timezone

    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    subprocess.run([sys.executable, str(ROOT / "tools" / "timelog.py"), "processing", iso(t0), iso(time.time()), what], check=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", help="YouTube link or video id")
    ap.add_argument("--from", dest="start", help="start of the section, e.g. 2:40")
    ap.add_argument("--to", dest="end", help="end of the section, e.g. 7:40")
    ap.add_argument("--engine", choices=["index", "omni"], default="index",
                    help="index: IndexTTS2 restyles each stand-in with the emotion of its sentence (default, ~10 s each); omni: OmniVoice only (faster)")
    a = ap.parse_args()
    vid = video_id(a.url)
    if not vid:
        sys.exit("not a YouTube link or id")
    url = f"https://www.youtube.com/watch?v={vid}"
    start, end = seconds(a.start), seconds(a.end)
    if (start is None) != (end is None):
        sys.exit("give both --from and --to")
    pid = vid if start is None else f"{vid}-{int(start)}-{int(end)}"
    MEDIA.mkdir(exist_ok=True)
    folder = MEDIA / pid
    times, t0 = {}, time.time()
    mark = [t0]

    def step(name):
        now = time.time()
        times[name] = round(now - mark[0], 1)
        mark[0] = now
        print(f"[{now - t0:6.0f} s] {name}: {times[name]} s", flush=True)

    video, audio = download(url, pid, start, end)
    step("1 download")
    # Its own process, so Whisper and the separator give their memory back
    # before OmniVoice loads (16 GB Mac: one heavy model at a time).
    subprocess.run([PY, str(HERE / "offline.py"), str(audio)], check=True)
    step("2 process (offline.py)")

    sys.path.insert(0, str(HERE))
    from editor_audio import Editor, Project, export, mux_video

    project, editor = Project(folder), Editor()
    print(f"{len(project.swears)} swears", flush=True)
    settings, yours, failed = fit_all(editor, project, folder, a.engine)
    (folder / "auto-edits.json").write_text(json.dumps({k: v for k, v in settings.items() if k not in yours}, indent=1))
    step(f"3 fit + make the stand-ins ({'IndexTTS2' if a.engine == 'index' else 'OmniVoice'})")
    done = export(editor, project, settings, folder / "final.wav")
    out = mux_video(video, folder / "final.wav", folder / "final.mp4")
    step("4 export (mix, Whisper check, video)")

    total = round(time.time() - t0, 1)
    log_processing(t0, f"make_clean_video {pid}")
    proc = json.loads((folder / "timing.json").read_text()) if (folder / "timing.json").exists() else {}
    report = {"project": pid, "url": url, "section": [start, end] if start is not None else None, "video_seconds": proc.get("video_seconds"),
              "total_seconds": total, "engine": a.engine, "index_fell_back": failed, "steps": times, "process_steps": proc.get("steps"),
              "swears": [{**d, "yours": str(d["index"]) in yours, "fit": settings[str(d["index"])].get("say")} for d in done]}
    (folder / "pipeline.json").write_text(json.dumps(report, indent=1))
    left = [d for d in done if not d.get("ok")]
    print(f"\ndone in {total / 60:.1f} min for {proc.get('video_seconds')} s of video: {out}")
    print(f"{len(done)} swears replaced, {len(left)} still heard as a swear by the check" + (":" if left else ""))
    for d in left:
        print(f"  {d['start']:.1f} s: heard “{d.get('heard')}”")
    if failed:
        print(f"{len(failed)} made with OmniVoice instead of IndexTTS2:")
        for k, why in failed.items():
            print(f"  {project.swears[int(k)]['start']:.1f} s: {why}")


if __name__ == "__main__":
    main()
