"""Two checks shared by every part of the pipeline (live companion, offline
processing, editor):

1. SwearList.any(words): does Whisper's text contain a swear? Exact word
   timings (forced alignment, align.py) are only needed around swears, so
   windows without one skip it (~95% of windows; 26 s -> 1.4 s on a 14-min
   video). Same patterns as the extension's word list ("*fuck*", "shit*",
   "holy shit"); without a list, the roots in substitutes/map.json.

2. sound_edges(x, sr, t0, start, end): where a swear's *sound* starts and
   ends. Word timings (Whisper or forced alignment) mark the vowel: the
   aligner's letters fire at their peak, and "f", "s", "sh", "th", "h" are
   unvoiced hiss that sits before it, so cutting at the timed start leaves
   it in ("no f|ucking clue" kept 0.13 s of "f"; "give a sh|it" 0.11 s of
   "sh"). The same goes for a final "k"/"t"/"ck" burst. This walks out from
   the timed edges while the audio is unvoiced (energy below 1 kHz more than
   25 dB under the word's loudest) and stops where the neighbouring word's
   voicing begins, reaching at most 0.22 s back and 0.15 s forward. Unvoiced
   there means the swear's own consonant or silence, and covering silence
   costs nothing. (A "hiss above 3 kHz" test worked on 48 kHz audio but not
   on the live companion's 16 kHz, where most of an "f" is cut off.) It
   never shrinks the word. Used for muting (live), cutting (editor/export)
   and swears.json.
"""

import fnmatch
import json
import re
from pathlib import Path

import numpy as np

BACK_S = 0.22
FWD_S = 0.15
VOICED_DB = 25.0  # under the loudest low band = not voiced


class SwearList:
    def __init__(self, patterns=None):
        pats = [p.strip().lower() for p in (patterns or []) if p and p.strip()]
        self.words = [p for p in pats if " " not in p]
        self.phrases = [p for p in pats if " " in p]
        self.roots = []
        if not pats:
            m = json.loads((Path(__file__).resolve().parent.parent / "substitutes" / "map.json").read_text())
            self.roots = [re.compile("^(?:" + r["token"] + ")$") for r in m["roots"].values()]

    def is_swear(self, token):
        t = re.sub(r"[^a-z'*]", "", token.lower()).strip("'")
        if not t:
            return False
        stem = t[:-2] if t.endswith("'s") else t
        if self.roots:
            return any(r.match(t) or r.match(stem) for r in self.roots)
        return any(fnmatch.fnmatchcase(t, p) or fnmatch.fnmatchcase(stem, p) for p in self.words)

    def any(self, words):
        """True if any of Whisper's words (dicts with "text") is a swear."""
        toks = [t for w in words for t in re.findall(r"[a-z'*]+", w["text"].lower())]
        if any(self.is_swear(t) for t in toks):
            return True
        text = " ".join(toks)
        return any(fnmatch.fnmatchcase(text, "*" + p + "*") for p in self.phrases)


def _bands(x, sr):
    import librosa

    hop = int(0.005 * sr)
    n_fft = 1024 if sr > 24000 else 512
    S = np.abs(librosa.stft(np.asarray(x, np.float32), n_fft=n_fft, hop_length=hop))
    f = np.linspace(0, sr / 2, S.shape[0])
    hi = 20 * np.log10(S[f > 3000].mean(axis=0) + 1e-7)
    lo = 20 * np.log10(S[(f > 80) & (f < 1000)].mean(axis=0) + 1e-7)
    return hi, lo, hop


def sound_edges(x, sr, t0, start, end, back=BACK_S, fwd=FWD_S):
    """`x`: mono audio starting at time `t0` (seconds) that covers at least
    [start - back, end + fwd] where available. Returns (start, end) widened
    to the swear's unvoiced consonants."""
    a0 = max(t0, start - back)
    i0 = int((a0 - t0) * sr)
    i1 = min(len(x), int((end + fwd - t0) * sr))
    seg = x[i0:i1]
    if len(seg) < 1024:
        return start, end
    hi, lo, hop = _bands(seg, sr)
    t = a0 + np.arange(len(hi)) * hop / sr
    inside = (t >= start) & (t <= end)
    if not inside.any():
        return start, end
    consonant = lo < lo.max() - VOICED_DB  # unvoiced: consonant or silence
    a = int(np.argmax(inside))
    while a - 1 >= 0 and consonant[a - 1]:
        a -= 1
    b = len(t) - 1 - int(np.argmax(inside[::-1]))
    while b + 1 < len(t) and consonant[b + 1]:
        b += 1
    return float(min(start, t[a])), float(max(end, t[b]))
