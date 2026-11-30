"""Audio side of the substitute-swear editor (companion/editor_server.py).

Works on a project made by companion/offline.py (media/<id>/). For one swear
and a set of settings it makes the substitute word in the speaker's voice
with OmniVoice and places it over the separated background, so the result
can be compared with the original in context.

Settings (each group can be switched off in the editor):
  say                 the substitute text
  ref_on, ref_seconds, ref_pieces
                      voice reference: the best `ref_seconds` of the
                      speaker's clean sample, or the listed pieces [[a, b], ...]
  pitch_on, pitch     shift in semitones
  tone_on, tone       match the brightness/EQ of the original swear (0–1 strength)
  loud_on, loud_db    loudness: matched to the original swear, then ± dB
  quality_on, steps   OmniVoice decoding steps (more: slower, cleaner)
  speed               how fast the made word is played (1 = as the model said
                      it; >1 faster), pitch kept: the word is made once at its
                      natural pace and stretched, so it's never cut
  engine              "omni": the word as OmniVoice makes it; "index": OmniVoice
                      says the whole sentence (with the substitute), then
                      IndexTTS2 says it again in that voice but with the
                      emotion of the original sentence, and the substitute is
                      cut out of that (forced alignment)
  emo_alpha           how strongly IndexTTS2 copies the original's emotion (0–1)
  index_steps         IndexTTS2's clean-up steps on the final sound (25 its
                      default; fewer is faster and rougher)
  place               where the substitute starts (seconds in the video; None:
                      at the swear, or as `take` says). Set by dragging it.
  blend_on, blend_strength, blend_room, blend_noise
                      fit the word into the recording (companion/blend.py):
                      pitch, tone, top frequency and loudness of the words
                      around it, a little of the room's reverb, the room's
                      hiss under it; smoother crossfades at the cut
  span                [start, end] of the words replaced, when a rule swaps more
                      than the swear ("the fuck's" -> "is"; substitutes/fit.js)
  allowed, take       seconds the substitute gets (None: as long as it needs
                      at that speed). Time beyond the swear is taken from the
                      words around it: "after", "before" or "both"; whatever it
                      overlaps is covered by the background. The word is never
                      cut: if it can't fit at that speed it's said faster.
"""

import json
from pathlib import Path

import numpy as np
import soundfile

SR = 48000
DEFAULTS = {
    "say": None,
    "ref_on": True, "ref_seconds": 6.0, "ref_pieces": None, "ref_local": True,
    "pitch_on": False, "pitch": 0.0,
    "tone_on": False, "tone": 0.7,
    "loud_on": True, "loud_db": 0.0,
    "quality_on": False, "steps": 32,
    "speed": 1.0, "allowed": None, "take": "after", "place": None,
    "engine": "omni", "emo_alpha": 0.6, "index_steps": 25, "span": None,
    "blend_on": True, "blend_strength": 1.0, "blend_room": 0.5, "blend_noise": True,
}


def plan(swear, natural, speed=1.0, allowed=None, take="after", place=None):
    """Where the substitute goes. `natural`: the word's length at its natural
    pace (seconds; measured once it's made, estimated before). Returns
    (gap start, gap end, word seconds at this speed, overruns?). Same rules
    as the editor page's timeline (companion/editor/index.html planGap).
    The word is never cut: if it's longer than the time given it runs on
    (and covers what's there), which the page shows."""
    start, end = swear["start"], swear["end"]
    swear_len = end - start
    word = natural / max(0.3, float(speed or 1))
    allow = max(0.15, float(allowed)) if allowed else max(swear_len, word)
    extra = allow - swear_len
    if place is not None:
        g0, g1 = float(place), float(place) + allow
    elif extra <= 0:
        g0, g1 = start, start + allow
    elif take == "before":
        g0, g1 = end - allow, end
    elif take == "both":
        g0, g1 = start - extra / 2, end + extra / 2
    else:
        g0, g1 = start, start + allow
    g0 = max(0.0, g0)
    return g0, g1, word, word > (g1 - g0) + 0.02


def _resample(x, a, b):
    import librosa

    return librosa.resample(np.asarray(x, np.float32), orig_sr=a, target_sr=b) if a != b else np.asarray(x, np.float32)


class Project:
    """A processed video: tracks, words, swears, speakers' voice samples."""

    def __init__(self, folder):
        self.dir = Path(folder)
        self.words = json.loads((self.dir / "words.json").read_text())
        self.swears = json.loads((self.dir / "swears.json").read_text())
        vj = self.dir / "voices" / "voices.json"
        self.voices = {int(k): v for k, v in json.loads(vj.read_text()).items()} if vj.exists() else {}
        self._tracks = {}

    def track(self, name):
        """mix / vocals / background as float32 [2, n] at 48 kHz (memory-mapped read)."""
        if name not in self._tracks:
            x, sr = soundfile.read(str(self.dir / f"{name}.wav"), dtype="float32", always_2d=True)
            self._tracks[name] = x.T
        return self._tracks[name]

    def slice(self, name, t0, t1):
        x = self.track(name)
        a, b = max(0, int(t0 * SR)), min(x.shape[1], int(t1 * SR))
        return x[:, a:b]

    def text_between(self, a, b):
        return " ".join(w["text"] for w in self.words if a <= (w["start"] + w["end"]) / 2 < b)

    def reference(self, speaker, seconds=6.0, pieces=None):
        """(audio 24 kHz mono, transcript, pieces used) for a speaker."""
        if pieces is None:
            all_pieces = sorted(self.voices.get(speaker, {}).get("pieces", []), key=lambda p: -p.get("score", 0))
            pieces, tot = [], 0.0
            for p in all_pieces:
                d = p["end"] - p["start"]
                if tot + d > seconds and pieces:
                    continue
                pieces.append([p["start"], p["end"]])
                tot += d
                if tot >= seconds * 0.8:
                    break
        pieces = sorted(pieces)
        audio = [self.slice("vocals", a, b).mean(axis=0) for a, b in pieces]
        text = " ".join(self.text_between(a, b) for a, b in pieces).strip()
        if not audio:
            return None, "", []
        return _resample(np.concatenate(audio), SR, 24000), text, pieces


LOCAL_SIM = 0.5  # voice-fingerprint similarity to the swear's own breath (diarize.SAME is 0.55)


def local_pieces(project, sw, seconds=6.0, reach=12.0):
    """The voice to clone for one swear: speech right around it by whoever
    says it. Speaker labels can lump several people together (a reality show
    with shouting chefs came out as one "speaker"), so a per-speaker sample
    can be someone else entirely: stand-ins came out too high and in the
    wrong voice. Here the stretch said in the same breath as the swear is the
    anchor, and other stretches within `reach` s join only if their voice
    fingerprint (WeSpeaker) matches it. Nearest first, up to `seconds`.
    Returns [[start, end], ...] or None (then the speaker's sample is used)."""
    from diarize import Embedder

    s0, s1 = sw["start"], sw["end"]
    runs, cur = [], []
    for w in project.words:
        if w["end"] < s0 - reach or w["start"] > s1 + reach:
            continue
        if w["start"] < s1 + 0.02 and w["end"] > s0 - 0.02:  # the swear itself is never cloned
            if cur:
                runs.append(cur)
            cur = []
            continue
        if cur and w["start"] - cur[-1]["end"] > 0.35:
            runs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        runs.append(cur)
    runs = [(r[0]["start"], r[-1]["end"]) for r in runs if r[-1]["end"] - r[0]["start"] >= 0.4]
    if not runs:
        return None
    dist = lambda r: max(0.0, s0 - r[1], r[0] - s1)  # noqa: E731
    runs.sort(key=dist)
    emb = Embedder.shared()

    def fp(a, b):
        return emb.embed(_resample(project.slice("vocals", a, b).mean(axis=0), SR, 16000))

    near = [r for r in runs if dist(r) < 0.6] or runs[:1]
    anchor = fp(min([s0] + [r[0] for r in near]), max([s1] + [r[1] for r in near]))
    picked, tot = [], 0.0
    for r in runs:
        if tot >= seconds:
            break
        if dist(r) >= 0.6:  # not in the same breath: must sound like the same person
            e = fp(*r)
            if anchor is None or e is None or float(e @ anchor) < LOCAL_SIM:
                continue
        picked.append([round(r[0], 3), round(r[1], 3)])
        tot += r[1] - r[0]
    return sorted(picked) if tot >= 2.0 else None


def swear_edges(project, start, end):
    """Where the swear's sound really starts and ends (its "f"/"sh" before the
    vowel, a final "k") by energy alone (swearcheck.sound_edges). render()
    uses the phoneme model's edges from swears.json instead where the span is
    the swear's own; this is for words a rule swaps in addition."""
    from swearcheck import BACK_S, FWD_S, sound_edges

    t0 = max(0.0, start - BACK_S)
    x = project.slice("vocals", t0, end + FWD_S).mean(axis=0)
    return sound_edges(x, SR, t0, start, end)


def _tone_match(word, target, sr, strength):
    """EQ the word towards the original swear's average spectrum (smoothed,
    limited to ±12 dB), so it sits in the same "colour" of voice."""
    import librosa

    if len(target) < 2048 or len(word) < 2048:
        return word
    n_fft = 2048
    W = np.abs(librosa.stft(word, n_fft=n_fft)).mean(axis=1) + 1e-6
    T = np.abs(librosa.stft(target, n_fft=n_fft)).mean(axis=1) + 1e-6
    ratio_db = 20 * np.log10(T / W)
    k = 24  # smooth across ~0.6 kHz so it shapes tone, not detail
    ratio_db = np.convolve(ratio_db, np.ones(k) / k, mode="same")
    ratio_db = np.clip(ratio_db, -12, 12) * strength
    S = librosa.stft(word, n_fft=n_fft)
    S *= (10 ** (ratio_db / 20))[:, None]
    return librosa.istft(S, length=len(word)).astype(np.float32)


NEED_GB = 11.5  # IndexTTS2 measured: 9.2 GB loaded and idle, 11.3 GB peak while speaking


def free_gb():
    """Memory the Mac can hand out now, GB (macOS's own "memory free
    percentage", which counts cache it can drop), or None if unknown."""
    import re
    import subprocess

    try:
        pct = float(re.search(r"free percentage: (\d+)%", subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=10).stdout).group(1))
        total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5).stdout)
    except Exception:
        return None
    return pct / 100 * total / 1e9


class IndexTTSWorker:
    """companion/index_tts_worker.py running in .venv-indextts (started on
    first use, ~30 s to load, then kept)."""

    def __init__(self):
        import atexit

        self.proc = None
        atexit.register(self.stop)  # never leave an 8 GB process behind

    def running(self):
        return bool(self.proc and self.proc.poll() is None)

    def stop(self):
        if self.running():
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
        self.proc = None

    def ready(self):
        import subprocess

        if self.running():
            return
        here = Path(__file__).resolve().parent
        py = here / ".venv-indextts" / "bin" / "python"
        if not py.exists():
            raise RuntimeError("IndexTTS2 isn't installed (companion/.venv-indextts missing)")
        free = free_gb()
        if free is not None and free < NEED_GB:
            raise RuntimeError(f"not starting IndexTTS2: it needs ~{NEED_GB:.0f} GB and only {free:.1f} GB of memory is free (close other apps or programs using models)")
        log = open("/tmp/index_tts_worker.log", "a")
        self.proc = subprocess.Popen([str(py), str(here / "index_tts_worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        hello = self._read()
        if not hello.get("ready"):
            raise RuntimeError("IndexTTS2 didn't start: " + str(hello))

    def _read(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("IndexTTS2 stopped (see /tmp/index_tts_worker.log)")
            if line.startswith("{"):
                return json.loads(line)

    MAX_GB = 12.0  # stopped if it grows past this (its use grows with the sentence's length)

    def footprint_gb(self):
        import re
        import subprocess

        try:
            out = subprocess.run(["footprint", "-p", str(self.proc.pid)], capture_output=True, text=True, timeout=5).stdout
            m = re.search(r"phys_footprint:\s+([\d.]+)\s*(KB|MB|GB)", out)
            return float(m.group(1)) * {"KB": 1e-6, "MB": 1e-3, "GB": 1.0}[m.group(2)] if m else None
        except Exception:
            return None

    def say(self, spk, emo, text, out, emo_alpha, steps=25):
        self.ready()
        import threading

        self.too_big = None
        done = threading.Event()

        def watch():  # never let it swap the Mac to a crawl
            while not done.wait(0.5):
                gb = self.footprint_gb()
                if gb and gb > self.MAX_GB:
                    self.too_big = gb
                    self.proc.kill()
                    return

        threading.Thread(target=watch, daemon=True).start()
        try:
            return self._say(spk, emo, text, out, emo_alpha, steps)
        except RuntimeError:
            if self.too_big:
                raise RuntimeError(f"stopped IndexTTS2: it grew to {self.too_big:.1f} GB (limit {self.MAX_GB:.0f} GB on this 16 GB Mac). Try a shorter sentence, or use OmniVoice")
            raise
        finally:
            done.set()

    def _say(self, spk, emo, text, out, emo_alpha, steps=25):
        self.proc.stdin.write(json.dumps({"spk": str(spk), "emo": str(emo), "text": text, "out": str(out), "emo_alpha": emo_alpha, "steps": int(steps)}) + "\n")
        self.proc.stdin.flush()
        r = self._read()
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
        return r["seconds"]


def sentence_around(project, sw, max_side=2.0, max_pause=0.6):
    """The words the speaker says around the swear, in one breath: indices
    (first, swear first, swear last, last) into project.words."""
    W = project.words
    inside = [i for i, w in enumerate(W) if sw["start"] - 0.02 <= (w["start"] + w["end"]) / 2 <= sw["end"] + 0.02]
    if not inside:
        return None
    a, b = inside[0], inside[-1]
    spk = sw.get("speaker")
    same = lambda w: spk is None or w.get("speaker") in (None, spk)
    lo = a
    while lo > 0 and same(W[lo - 1]) and W[lo]["start"] - W[lo - 1]["end"] < max_pause and W[a]["start"] - W[lo - 1]["start"] <= max_side:
        lo -= 1
    hi = b
    while hi + 1 < len(W) and same(W[hi + 1]) and W[hi + 1]["start"] - W[hi]["end"] < max_pause and W[hi + 1]["end"] - W[b]["end"] <= max_side:
        hi += 1
    return lo, a, b, hi


class Editor:
    def __init__(self):
        self.cloner = None
        self.prompts = {}  # (project dir, speaker, pieces) -> prompt
        self.words = {}  # (prompt key, text, steps) -> word at natural pace, 48 kHz
        self.styled = {}  # (prompt key, sentence, steps, emo_alpha) -> (word, sentence audio, info)
        self.index = IndexTTSWorker()
        self.aligner = None
        self.blenders = {}  # (project, swear span) -> Blender (measurements)
        self.checks = {}  # word key -> what Whisper heard in the kept take
        self.asr = None
        self.local = {}  # (project, swear start, end) -> local_pieces
        # The editor stops IndexTTS2 after each Generate (~9 GB idle); a
        # whole-video run (make_clean_video.py) keeps it loaded between swears.
        self.keep_index = False

    def make_room(self, need_gb, keep, force=False):
        """The Mac has 16 GB: OmniVoice (~5 GB) and IndexTTS2 (~8 GB) can't
        both stay loaded. Unload the other one if there isn't `need_gb` free."""
        free = free_gb()
        if not force and (free is None or free >= need_gb):
            return
        free = free or 0.0
        if keep == "index" and self.cloner is not None:
            import gc

            import torch

            self.cloner = None
            self.prompts.clear()
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            print(f"unloaded OmniVoice to make room for IndexTTS2 ({free:.1f} GB free)", flush=True)
        elif keep == "omni" and self.index.running():
            self.index.stop()
            print(f"stopped IndexTTS2 to make room for OmniVoice ({free:.1f} GB free)", flush=True)

    def _cloner(self):
        if self.cloner is None:
            self.make_room(6.0, keep="omni")
            from voice_clone import OmniVoiceCloner

            self.cloner = OmniVoiceCloner()
        return self.cloner

    TAKES = 4  # most takes per word

    def heard(self, word48):
        """What Whisper hears in a made word on its own (small model on the
        CPU, ~0.5 GB, no prompt, so it can't be told what to expect)."""
        if self.asr is None:
            from faster_whisper import WhisperModel

            self.asr = WhisperModel("small.en", device="cpu", compute_type="int8")
        y = _resample(word48, SR, 16000)
        segs, _ = self.asr.transcribe(np.pad(y, (3200, 3200)), language="en", beam_size=1, condition_on_previous_text=False)
        return " ".join(x.text for x in segs).strip()

    def still_swearing(self, audio48, region=None, word_list=None):
        """Safety net after every edit: does Whisper still hear a swear in the
        finished stretch? Catches anything that leaves one audible (a
        leftover "f", a garbled stand-in it reads as the swear, bleed in the
        background). `region`: (a, b) seconds within the audio where this
        swear was; only swears heard there count (a neighbouring swear that
        is replaced separately doesn't). Returns (what it heard, swears found)."""
        from swearcheck import SwearList

        if not hasattr(self, "_swears"):
            self._swears = SwearList(word_list)
        self.heard(np.zeros(SR // 10, np.float32)) if self.asr is None else None
        x = audio48.mean(axis=0) if audio48.ndim == 2 else audio48
        segs, _ = self.asr.transcribe(_resample(x, SR, 16000), language="en", beam_size=1, word_timestamps=True, condition_on_previous_text=False)
        ws = [w for sg in segs for w in (sg.words or [])]
        heard = "".join(w.word for w in ws).strip()
        found = []
        for w in ws:
            t = w.word.strip().lower()
            # Whisper writes some swears it hears as "s**t", "f***": those count too.
            swear = self._swears.is_swear(t.replace("*", "")) or ("*" in t and len(t) > 2)
            if swear and (region is None or (w.end > region[0] - 0.15 and w.start < region[1] + 0.15)):
                found.append(w.word.strip())
        return heard, found

    @staticmethod
    def match(target, heard):
        import difflib
        import re

        norm = lambda t: re.sub(r"[^a-z ]+", "", t.lower()).strip()
        a, b = norm(target), norm(heard)
        return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0

    def _best_take(self, key, say, steps):
        """OmniVoice often garbles one short word on its own ("crap" came out
        as "co-", "stinking" as "stay"). Make up to TAKES takes (different
        random starts, a little more time on alternate ones) and keep the
        first one Whisper hears as the word; else the closest."""
        import torch
        import voice_clone as V

        text = say if say[-1:] in ".!?" else say + "."  # a full stop helps it end cleanly
        base = V.estimate_seconds(say)  # natural pace ≈ the syllable estimate (left free it pads words)
        best = None
        old = V.NUM_STEP
        V.NUM_STEP = steps
        try:
            for k in range(self.TAKES):
                torch.manual_seed(1000 + k)
                dur = base * (1.0, 1.25, 1.1, 1.4)[k % 4]
                w, sr = self._cloner().say(text, self.prompts[key], duration=dur)
                w48 = _resample(w, sr, SR)
                h = self.heard(w48)
                score = self.match(say, h)
                if best is None or score > best[1]:
                    best = (w48, score, h, k + 1)
                if score >= 0.8:
                    break
        finally:
            V.NUM_STEP = old
        w48, score, h, n = best
        return w48, {"heard": h, "score": round(score, 2), "takes": n, "ok": score >= 0.8}

    def ref_pieces(self, project, sw, s):
        """Hand-picked pieces if set, else the speech around this swear by the
        same voice (local_pieces), else None (the speaker's sample)."""
        if s["ref_on"] and s["ref_pieces"]:
            return s["ref_pieces"]
        if not s.get("ref_local", True) or sw is None or sw.get("overlap"):
            return None  # said over someone else: the speech around it is the other person's
        k = (str(project.dir), round(sw["start"], 3), round(sw["end"], 3))
        if k not in self.local:
            self.local[k] = local_pieces(project, sw, s["ref_seconds"] if s["ref_on"] else 6.0)
        return self.local[k]

    def natural_word(self, project, spk, s, say, sw=None):
        """The substitute in the speaker's voice at its natural pace (made
        once per word/voice/quality and kept), or (None, why)."""
        ref, text, pieces = project.reference(spk, s["ref_seconds"] if s["ref_on"] else 6.0, self.ref_pieces(project, sw, s))
        if ref is None or not text:
            return None, "no voice sample for this speaker", None
        key = (str(project.dir), spk, tuple(map(tuple, pieces)))
        if key not in self.prompts:
            self.prompts[key] = self._cloner().prompt(ref, 24000, text)
        steps = int(s["steps"]) if s["quality_on"] else 12
        wkey = (key, say.lower(), steps)
        made = False
        if wkey not in self.words:
            self.words[wkey], self.checks[wkey] = self._best_take(key, say, steps)
            made = True
        ref_info = {"pieces": pieces, "seconds": round(sum(b - a for a, b in pieces), 2), "text": text}
        return self.words[wkey], {"steps": steps, "made": made, "reference": ref_info, "check": self.checks.get(wkey)}, key

    def styled_word(self, project, spk, sw, s, say, voice_only=False):
        """The substitute restyled by IndexTTS2: OmniVoice says the whole
        sentence with the substitute in it (that's the voice), IndexTTS2 says
        the sentence again in that voice with the emotion of the original
        sentence, and the substitute is cut out of it by forced alignment.
        Returns (word 48 kHz, info, sentence 48 kHz) or (None, why, None).
        voice_only: just make step 1's OmniVoice voice (so a whole-video run
        can make every voice first, then unload OmniVoice for IndexTTS2)."""
        import hashlib
        import re
        import voice_clone as V

        span = sentence_around(project, sw, max_side=1.0)  # IndexTTS2 memory grows with the sentence (2 s each side went past 12 GB)
        if span is None:
            return None, "couldn't find the sentence around the swear", None
        lo, a, b, hi = span
        W = project.words
        before = " ".join(w["text"] for w in W[lo:a]).strip()
        after = " ".join(w["text"] for w in W[b + 1:hi + 1]).strip()
        text = " ".join(x for x in (before, say, after) if x)
        text = re.sub(r"\s+", " ", text)
        ref, rtext, pieces = project.reference(spk, s["ref_seconds"] if s["ref_on"] else 6.0, self.ref_pieces(project, sw, s))
        if ref is None or not rtext:
            return None, "no voice sample for this speaker", None
        key = (str(project.dir), spk, tuple(map(tuple, pieces)))
        steps = int(s["steps"]) if s["quality_on"] else 12
        alpha = round(float(s["emo_alpha"]), 2)
        isteps = max(2, min(50, int(s["index_steps"] or 25)))
        skey = (key, text.lower(), steps, alpha, isteps)
        if skey in self.styled:
            word, sent, info = self.styled[skey]
            return word, dict(info, made=False), sent
        cache = project.dir / "cache"
        cache.mkdir(exist_ok=True)
        h = hashlib.sha1(repr(skey).encode()).hexdigest()[:12]
        # 1. OmniVoice: their voice for IndexTTS2 to copy. Only the voice
        # matters, not the words, so it's made once per speaker and kept on
        # disk; after that IndexTTS2 runs without OmniVoice in memory.
        spk_path = cache / f"omni-voice-{hashlib.sha1(repr((key, steps)).encode()).hexdigest()[:12]}.wav"
        if not spk_path.exists():
            if key not in self.prompts:
                self.prompts[key] = self._cloner().prompt(ref, 24000, rtext)
            old = V.NUM_STEP
            V.NUM_STEP = steps
            try:
                omni, osr = self._cloner().say(text, self.prompts[key], duration=V.estimate_seconds(text))
            finally:
                V.NUM_STEP = old
            soundfile.write(spk_path, omni, osr)
        if voice_only:
            return spk_path, {}, None
        # 2. The original sentence (separated voice) for its emotion.
        t0, t1 = W[lo]["start"], W[hi]["end"]
        emo_path = cache / f"emo-{hashlib.sha1(f'{t0:.3f}-{t1:.3f}'.encode()).hexdigest()[:12]}.wav"
        if not emo_path.exists():
            soundfile.write(emo_path, project.slice("vocals", t0, t1).mean(axis=0), SR)
        # 3. IndexTTS2: same words, OmniVoice's voice, the original's emotion.
        out_path = cache / f"index-{h}.wav"
        if not self.index.running():
            # Always: macOS's "free" counts cache it can drop, so OmniVoice
            # (~4.5 GB) + IndexTTS2 (~11 GB peak) could both load and swap.
            # The video's tracks (~1-2 GB for 15 min) go too; they reload from
            # disk in about a second.
            self.make_room(NEED_GB, keep="index", force=True)
            project._tracks.clear()
            import gc

            gc.collect()
        try:
            took = self.index.say(spk_path, emo_path, text, out_path, alpha, isteps)
        finally:
            # Never leave ~9 GB sitting idle on a 16 GB Mac: shut it down after
            # each use (next IndexTTS2 Generate loads it again, ~40 s).
            if not self.keep_index:
                self.index.stop()
        sent, isr = soundfile.read(out_path, dtype="float32", always_2d=True)
        sent = sent.mean(axis=1)
        # 4. Find the substitute in it.
        if self.aligner is None:
            from align import Aligner

            self.aligner = Aligner()
        toks = [t for t in text.split(" ") if t]
        nb = len([t for t in before.split(" ") if t])
        ns = len([t for t in say.split(" ") if t])
        s16 = _resample(sent, isr, 16000)
        al = self.aligner.align(s16, 0.0, [{"text": t, "start": 0, "end": 0} for t in toks])
        part = al[nb:nb + ns]
        sent48 = _resample(sent, isr, SR)
        if not part or not all(w["aligned"] for w in part):
            return None, "couldn't find the substitute in IndexTTS2's sentence", sent48
        w0 = max(0.0, part[0]["start"] - 0.02)
        w1 = part[-1]["end"] + 0.03
        nxt = al[nb + ns]["start"] if nb + ns < len(al) and al[nb + ns]["aligned"] else None
        if nxt is not None:
            w1 = min(w1, max(part[-1]["end"], nxt - 0.01))
        word = sent48[int(w0 * SR):int(w1 * SR)].copy()
        ref_info = {"pieces": pieces, "seconds": round(sum(q - p for p, q in pieces), 2), "text": rtext}
        info = {"steps": steps, "made": True, "reference": ref_info, "sentence": text, "index_seconds": took, "index_steps": isteps,
                "cut": [round(w0, 3), round(w1, 3)], "emo_from": [round(t0, 3), round(t1, 3)]}
        self.styled[skey] = (word, sent48, info)
        return word, info, sent48

    def render(self, project, index, settings, context=2.0, base=None):
        """Returns dict with 'context' (mix with the substitute in place,
        [2, n] 48 kHz), 'original' (same stretch untouched), 'word' (the
        substitute alone) and info about what was done. Speed, timing,
        pitch, tone and loudness are applied to the kept natural-pace word,
        so changing them doesn't remake it.

        `base`: a whole-video track [2, n] to edit in place instead (export:
        each swear is applied on top of the ones before it)."""
        import voice_clone as V

        import time as _t

        s = {**DEFAULTS, **(settings or {})}
        times, tick = {}, [_t.perf_counter()]

        def lap(name):
            now = _t.perf_counter()
            times[name] = round(times.get(name, 0) + now - tick[0], 2)
            tick[0] = now

        sw = project.swears[index]
        if s["span"]:  # the auto-fit replaces more than the swear's own words
            a, b = float(s["span"][0]), float(s["span"][1])
            sw = {**sw, "start": a, "end": b, "roomEnd": max(sw["roomEnd"], b)}
        start, end, room_end, spk = sw["start"], sw["end"], sw["roomEnd"], sw["speaker"]
        say = (s["say"] or sw["say"]).strip()
        info = {"say": say, "speaker": spk}
        raw, sentence = None, None
        info["engine"] = s["engine"]
        if spk is None:
            info["why"] = "speaker unknown: background only"
        elif s["engine"] == "index":
            raw, extra, sentence = self.styled_word(project, spk, sw, s, say)
            if raw is None:
                info["why"] = extra
            else:
                info.update(extra)
        else:
            raw, extra, _ = self.natural_word(project, spk, s, say, sw)
            if raw is None:
                info["why"] = extra
            else:
                info.update(extra)
        lap("make the word (model load + takes + Whisper check)")
        natural = len(raw) / SR if raw is not None else V.estimate_seconds(say)
        speed = float(s["speed"] or 1)
        gs, ge, word_len, overrun = plan(sw, natural, speed, s["allowed"], s["take"], s["place"])
        we = gs + word_len
        info.update(gap=[round(gs, 3), round(ge, 3)], natural=round(natural, 3), word=round(word_len, 3), overrun=overrun)
        cut0, cut1 = swear_edges(project, start, end)  # the swear's whole sound, "f" included
        own = project.swears[index]  # edges heard by the phoneme model at processing (offline.py)
        if own.get("soundStart") is not None and abs(start - own["start"]) < 0.002:
            cut0 = own["soundStart"]
        if own.get("soundEnd") is not None and abs(end - own["end"]) < 0.002:
            cut1 = own["soundEnd"]
        info["cut"] = [round(cut0, 3), round(cut1, 3)]
        cover0, cover1 = min(gs, cut0), max(ge, cut1, we if raw is not None else ge)
        c0, c1 = max(0.0, cover0 - context), max(cover1, room_end) + context
        if base is not None:
            i0, i1 = int(c0 * SR), min(base.shape[1], int(c1 * SR))
            original = base[:, i0:i1].copy()
        else:
            original = project.slice("mix", c0, c1)
        out = original.copy()
        # The swear and the time the substitute uses are replaced by the background.
        g0 = max(0, int((cover0 - c0 - 0.03) * SR))
        g1 = min(out.shape[1], int((cover1 - c0 + 0.05) * SR))
        bg = project.slice("background", c0, c1)
        ov = own.get("overlap")
        if ov:  # said over someone else: keep the other person's voice under the gap (overlap.py)
            other, osr = soundfile.read(str(project.dir / ov["other"]), dtype="float32")
            other = _resample(other, osr, SR)
            a = int((ov["t0"] - c0) * SR)
            i0, j0 = max(0, a), max(0, -a)
            n = min(bg.shape[1] - i0, len(other) - j0)
            if n > 0:
                bg = bg.copy()
                bg[:, i0:i0 + n] += other[None, j0:j0 + n]
        fade = int((0.02 if s["blend_on"] else 0.008) * SR)
        env = np.ones(out.shape[1], np.float32)
        env[g0:g1] = 0
        n_in, n_out = g0 - max(0, g0 - fade), min(fade, out.shape[1] - g1)
        if s["blend_on"]:  # equal-power: no dip in loudness across the join
            env[g0 - n_in:g0] = np.cos(np.linspace(0, np.pi / 2, n_in)) ** 2
            env[g1:g1 + n_out] = np.sin(np.linspace(0, np.pi / 2, n_out)) ** 2
        else:
            env[g0 - n_in:g0] = np.linspace(1, 0, n_in)
            env[g1:g1 + n_out] = np.linspace(0, 1, n_out)
        out = out * env[None, :] + bg[:, : out.shape[1]] * (1 - env)[None, :]

        word = np.zeros(0, np.float32)
        if raw is not None:
            import librosa

            word = raw.copy()
            if abs(speed - 1) > 0.01:  # faster/slower, same pitch
                word = librosa.effects.time_stretch(word, rate=speed).astype(np.float32)
            orig_voice = project.slice("vocals", start, end).mean(axis=0)
            if s["blend_on"]:
                from blend import Blender

                bk = (str(project.dir), round(start, 3), round(end, 3))
                if bk not in self.blenders:
                    self.blenders[bk] = Blender(project, sw)
                lap("speed + find swear edges + mix")
                word, binfo = self.blenders[bk].apply(word, float(s["blend_strength"]), float(s["blend_room"]), bool(s["blend_noise"]))
                info["blend"] = binfo
                lap("blend")
            if s["pitch_on"] and abs(s["pitch"]) > 0.01:
                word = librosa.effects.pitch_shift(word, sr=SR, n_steps=float(s["pitch"])).astype(np.float32)
            if s["tone_on"] and not s["blend_on"]:
                word = _tone_match(word, orig_voice, SR, float(s["tone"]))
            if s["loud_on"] and s["blend_on"] and abs(float(s["loud_db"])) > 0.01:
                word *= 10 ** (float(s["loud_db"]) / 20)  # on top of the blend's matched loudness
            elif s["loud_on"] and not s["blend_on"]:
                rms = float(np.sqrt(np.mean(orig_voice ** 2))) or 0.05
                word *= rms / (float(np.sqrt(np.mean(word ** 2))) + 1e-9) * 10 ** (float(s["loud_db"]) / 20)
            f = min(len(word) // 4, int(0.01 * SR))
            if f:
                word[:f] *= np.linspace(0, 1, f)
                word[-f:] *= np.linspace(1, 0, f)
            a = int((gs - c0) * SR)
            b = min(out.shape[1], a + len(word))
            out[:, a:b] += word[None, : b - a]
            info["seconds"] = round(len(word) / SR, 3)
        if base is None and raw is not None and s.get("check", True):
            # Listen to the swear's stretch (with a little either side) as edited.
            a = max(0, int((min(cover0, start) - c0 - 0.6) * SR))
            b = min(out.shape[1], int((max(cover1, end) - c0 + 0.6) * SR))
            heard, found = self.still_swearing(np.clip(out[:, a:b], -1, 1), region=(cover0 - c0 - a / SR, cover1 - c0 - a / SR))
            info["after"] = {"heard": heard, "swears": found, "ok": not found}
            lap("check the result (Whisper)")
        lap("other")
        info["times"] = times
        if base is not None:
            base[:, i0:i0 + out.shape[1]] = np.clip(out, -1, 1)
        return {"context": np.clip(out, -1, 1), "original": original, "word": word, "sentence": sentence, "info": info, "start": c0}


def mux_video(video, wav, out):
    """The video's picture with the cleaned audio (ffmpeg; picture copied, not re-encoded)."""
    import subprocess

    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out)], check=True)
    return out


def export(editor, project, edits, out_wav, progress=None):
    """The whole video's audio with every swear replaced as set in the editor.
    `edits`: {swear index: settings}; swears without settings use the
    defaults. Writes 48 kHz stereo WAV and returns a per-swear summary."""
    full = project.track("mix").copy()
    done = []
    order = sorted(range(len(project.swears)), key=lambda i: project.swears[i]["start"])
    for k, i in enumerate(order):
        s = edits.get(str(i)) or edits.get(i) or {}
        r = editor.render(project, i, s, context=0.5, base=full)  # base already holds earlier swears
        done.append({"index": i, "start": project.swears[i]["start"], "say": r["info"].get("say"), "why": r["info"].get("why")})
        if progress:
            progress(k + 1, len(order))
    # Safety net: listen to every swear's spot in the finished track.
    for d in done:
        sw = project.swears[d["index"]]
        a, b = max(0, int((sw["start"] - 1.2) * SR)), int((sw["end"] + 1.2) * SR)
        d["heard"], found = editor.still_swearing(full[:, a:b], region=(sw["start"] - a / SR, sw["end"] - a / SR))
        d["ok"] = not found
    soundfile.write(str(out_wav), full.T, SR, subtype="PCM_16")
    return done
