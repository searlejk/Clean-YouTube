"""Two checks shared by every part of the pipeline (live companion, offline
processing, editor):

1. SwearList.any(words): does Whisper's text contain a swear? Exact word
   timings (forced alignment, align.py) are only needed around swears, so
   windows without one skip it (~95% of windows; 26 s -> 1.4 s on a 14-min
   video). Same patterns as the extension's word list ("*fuck*", "shit*",
   "holy shit"); without a list, the roots in substitutes/map.json.

2. uncensor(text): Whisper sometimes writes swears already censored
   ("f***", "F***ing", "s**t"). Everything after it needs the real word:
   the aligner times letters (from "f***" it only had an "f"), the meaning
   rules look for "fuck" (a starred word fell back to a default stand-in, 14
   of 38 in a Gordon Ramsay clip). So transcripts are uncensored right after
   Whisper, live and offline. Each "*" is one hidden letter; the first
   swear form that fits is used (f*** -> fuck, f****** -> fucking).

3. sound_edges(x, sr, t0, start, end) (energy only; processed videos use
   the phoneme model in phonemes.py and fall back to this): where a swear's *sound* starts and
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


# Most likely first where a starred word fits more than one ("d***": damn, not dick).
ROOTS = ["motherfuck", "fuck", "bullshit", "shit", "bitch", "asshole", "ass", "goddamn", "damn", "bastard",
         "arsehole", "arse", "dickhead", "dick", "piss", "cunt", "cock", "crap", "hell", "whore", "slut", "pussies", "pussy", "prick", "twat", "wanker"]
ENDINGS = ["", "s", "ing", "er", "in", "ed", "ers", "es", "y", "ty", "ting", "ter", "ters", "ted", "head", "hole", "holes"]
_FORMS = [r + e for r in ROOTS for e in ENDINGS]
_STARRED = re.compile(r"[A-Za-z]*\*+[A-Za-z*]*")


def uncensor(text):
    """'F***ing...' -> 'Fucking...'; words without a '*' are unchanged; a
    starred word that fits no swear is left as it is."""

    def fix(m):
        w = m.group(0)
        if not re.search(r"[A-Za-z]", w):
            return w
        pat = re.compile("^" + "".join("[a-z]" if c == "*" else re.escape(c.lower()) for c in w) + "$")
        form = next((f for f in _FORMS if pat.match(f)), None)
        if form is None:
            return w
        return form.upper() if sum(c.isupper() for c in w) > 1 else (form.capitalize() if w[0].isupper() else form)

    return _STARRED.sub(fix, text) if "*" in text else text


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
