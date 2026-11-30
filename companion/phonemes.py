"""Where a swear's sounds really start and end, heard by a phoneme model.

Word timings (Whisper, wav2vec2 letters) mark roughly where a word is, and
the cut used to be widened blindly over any unvoiced audio next to it. This
listens instead: a phoneme recognizer (Meta's wav2vec2-lv-60-espeak-cv-ft,
companion/models/, 1.26 GB, runs locally) writes the sounds it hears every
20 ms ("n oʊ f ɑː k ɪ n k l uː" for "no fucking clue"). From the swear's
spelling we know its first and last sounds (f…ŋ, ʃ…t, b…tʃ); the model's
peaks show where each one is heard, and which sounds belong to the words
next to it.

A recognizer like this marks each sound at one 20 ms peak, usually late in
the sound (the "f" of "no f|ucking" peaks at 270.80 s but starts at ~270.69).
So the cut starts where the voice changes between the previous word's last
sound and the swear's first one: for a hissy first sound (f, sh, s, h, p, t,
k, th) where the voicing of the word before stops; for a voiced one (b, d, g,
m, w, v) a little before its peak. It never goes back past the previous
word's last sound. The end is found the same way forwards (the "k" burst of
"fuck", the "t" of "shit", the "ng" of "-ing"), never past the next word's
first sound.

    edges = PhonemeEdges()
    start, end, info = edges.find(x16, t0, first_word, last_word, start, end)

Falls back to swearcheck.sound_edges (energy only) when the model doesn't
hear the expected sound there.
"""
import json
import re
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "wav2vec2-lv-60-espeak-cv-ft"
SR = 16000
REACH = 0.3  # how far from the timed edge the swear's first/last sound may be heard
MOVE_S = 1.0  # if neither is heard there, how far either side the swear is looked for
VOICED_DB = 25.0  # as swearcheck: low-band energy this far under the loudest = not voiced

# Sounds the model may write for each first/last sound of a swear (close
# sounds it confuses: f/v/th, sh/s/ch, k/g, t/d/flap).
F = {"f", "v", "θ"}
SH = {"ʃ", "s", "tʃ", "ʒ", "ç", "ɕ"}
K = {"k", "ɡ", "q", "c"}
T = {"t", "d", "ɾ", "ʔ", "θ"}
UNVOICED = {"f", "θ", "ʃ", "s", "tʃ", "ç", "ɕ", "h", "x", "p", "t", "k", "q", "c"}


def first_sound(word):
    """The sounds the model may write for the first sound of `word` (by its
    spelling), or None for a vowel start ("ass", "arse")."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return None
    for pre, s in (("sh", SH), ("ch", SH), ("th", {"θ", "ð", "f"}), ("ph", F), ("wh", {"w", "h"})):
        if w.startswith(pre):
            return s
    return {"f": F, "s": SH, "b": {"b", "p"}, "d": {"d", "t", "ɾ"}, "c": K, "k": K, "g": {"ɡ", "k"}, "h": {"h", "x"},
            "p": {"p", "b"}, "m": {"m", "n"}, "w": {"w"}, "t": T, "j": {"dʒ", "j"}, "n": {"n", "m"}, "r": {"ɹ", "r", "w"},
            "l": {"l", "ɫ"}, "v": F, "z": {"z", "s"}}.get(w[0])


def last_sound(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return None
    w = re.sub(r"(?<=[a-z]{3})s$", "", w) if not w.endswith(("ss", "ass", "arse")) else w  # plural: last sound before the s
    for end, s in (("ing", {"ŋ", "n", "ɪ"}), ("in", {"n", "ŋ", "ɪ"}), ("er", {"ɚ", "ə", "ɹ", "ɜː", "ɐ", "ɜ"}), ("ed", {"t", "d"}),
                   ("tch", SH), ("ch", SH), ("sh", SH), ("ck", K), ("ss", {"s", "z"}), ("se", {"s", "z"}), ("mn", {"m", "n"}),
                   ("ll", {"l", "ɫ", "o", "ʊ"}), ("le", {"l", "ɫ"}), ("y", {"i", "iː", "ɪ", "ᵻ"}), ("rd", {"d", "t", "ɾ"})):
        if w.endswith(end):
            return s
    return {"k": K, "t": T, "s": {"s", "z"}, "m": {"m", "n"}, "l": {"l", "ɫ"}, "d": {"d", "t", "ɾ"}, "p": {"p", "b"},
            "e": None, "h": None}.get(w[-1])


def _low_band_db(x, sr, hop):
    """Energy below 1 kHz per frame, in dB (voicing lives there)."""
    n = 1 + max(0, len(x) - 512) // hop
    if n < 1:
        return np.zeros(0)
    idx = np.arange(512)[None, :] + hop * np.arange(n)[:, None]
    idx = np.minimum(idx, len(x) - 1)
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(512), axis=1)) ** 2
    f = np.fft.rfftfreq(512, 1 / sr)
    return 10 * np.log10(spec[:, (f >= 80) & (f <= 1000)].sum(axis=1) + 1e-12)


class PhonemeEdges:
    _shared = None

    @classmethod
    def shared(cls):
        if cls._shared is None:
            cls._shared = cls()
        return cls._shared

    def __init__(self):
        import torch
        from transformers import Wav2Vec2ForCTC

        if not (MODEL_DIR / "pytorch_model.bin").exists():
            raise FileNotFoundError(f"{MODEL_DIR} missing (see companion/README.md)")
        self.torch = torch
        self.model = Wav2Vec2ForCTC.from_pretrained(str(MODEL_DIR)).eval()
        vocab = json.loads((MODEL_DIR / "vocab.json").read_text())
        self.names = {v: k for k, v in vocab.items()}
        self.blank = vocab.get("<pad>", 0)

    def peaks(self, x16, t0):
        """[(time, sound, prob)]: each sound the model hears, at its peak frame."""
        x = (x16 - x16.mean()) / (x16.std() + 1e-7)
        with self.torch.no_grad():
            p = self.model(self.torch.tensor(x, dtype=self.torch.float32)[None]).logits[0].softmax(-1).numpy()
        step = len(x16) / SR / max(1, len(p))
        out, prev = [], None
        for i, k in enumerate(p.argmax(axis=1)):
            if k != self.blank and k != prev:
                out.append((t0 + (i + 0.5) * step, self.names[int(k)], float(p[i, k])))
            prev = k if k != self.blank else None
        return out

    def find(self, x16, t0, first_word, last_word, start, end):
        """`x16`: mono 16 kHz audio starting at `t0` covering [start - 1.2, end + 1.2].
        Returns (start, end, info). Normally start/end only widen the timed
        span. If neither the swear's first nor its last sound is heard there,
        Whisper's timing is off (a Rogan clip's "fuck" was timed over "the
        original b..."): the swear is looked for up to MOVE_S either side, as
        its first sound followed within 0.6 s by its last, and if found the
        edges are found there instead (info["moved"] = the old timing)."""
        pk = self.peaks(x16, t0)
        fw, lw = first_sound(first_word), last_sound(last_word)
        near_first = any(fw and s in fw and start - REACH <= t <= start + 0.2 for t, s, _ in pk)
        near_last = any(lw and s in lw and end - 0.25 <= t <= end + REACH for t, s, _ in pk)
        if fw and lw and not near_first and not near_last:
            pairs = [(i, j) for i, (ti, si, _) in enumerate(pk) if si in fw and start - MOVE_S <= ti <= end + MOVE_S
                     for j in range(i + 1, len(pk)) if pk[j][1] in lw and pk[j][0] - ti <= 0.6]
            if pairs:
                i, j = min(pairs, key=lambda q: abs(pk[q[0]][0] - start))
                a, b, info = self._edges(x16, t0, pk, first_word, last_word, pk[i][0] - 0.02, pk[j][0] + 0.02)
                info["moved"] = [round(start, 3), round(end, 3)]
                return a, b, info
        return self._edges(x16, t0, pk, first_word, last_word, start, end)

    def _edges(self, x16, t0, pk, first_word, last_word, start, end):
        lo = _low_band_db(x16, SR, 160)  # 10 ms frames
        ft = lambda i: t0 + (i * 160 + 256) / SR  # noqa: E731  frame centre
        voiced = lo > (lo.max() if len(lo) else 0) - VOICED_DB
        info = {"heard": " ".join(s for t, s, _p in pk if start - 0.4 <= t <= end + 0.4)}
        from swearcheck import sound_edges

        cut0, cut1 = sound_edges(x16, SR, t0, start, end)  # used for an edge whose sound the model doesn't hear

        want = first_sound(first_word)
        cands = [i for i, (t, s, _) in enumerate(pk) if want and s in want and start - REACH <= t <= start + 0.2]
        if cands:
            j = min(cands, key=lambda i: abs(pk[i][0] - start))
            tp, s, _ = pk[j]
            floor = max(tp - 0.25, pk[j - 1][0] + 0.02 if j > 0 else t0)  # the previous word's last sound (or silence)
            if s in UNVOICED:  # back to where the voicing before it stops
                i = int((tp - t0) * SR / 160)
                while i - 1 >= 0 and ft(i - 1) > floor and not voiced[i - 1]:
                    i -= 1
                onset = ft(i)
            else:  # voiced: a little before its peak
                onset = max(floor, tp - 0.06)
            cut0 = min(start, max(floor, onset - 0.01))
            info["first"] = {"by": "phonemes", "sound": s, "peak": round(tp, 3), "prev_sound_at": round(floor - 0.02, 3), "cut": round(cut0, 3)}
        else:
            info["first"] = {"by": "energy", "cut": round(cut0, 3)}

        want = last_sound(last_word)
        cands = [i for i, (t, s, _) in enumerate(pk) if want and s in want and end - 0.25 <= t <= end + REACH]
        if cands:
            j = min(cands, key=lambda i: abs(pk[i][0] - end))
            tp, s, _ = pk[j]
            ceil = min(tp + 0.2, pk[j + 1][0] - 0.02 if j + 1 < len(pk) else t0 + len(x16) / SR)  # the next word's first sound
            if s in UNVOICED:  # on through the burst/hiss until voicing starts again
                i = int((tp - t0) * SR / 160)
                while i + 1 < len(voiced) and ft(i + 1) < ceil and not voiced[i + 1]:
                    i += 1
                off = ft(i) + 0.01
            else:  # voiced (ng, n, m, l, -er): its peak is early; half way to the next sound, at most 0.08 s on
                off = min(ceil, tp + min(0.08, (ceil - tp) / 2))
            cut1 = max(end, min(ceil, off))
            info["last"] = {"by": "phonemes", "sound": s, "peak": round(tp, 3), "next_sound_at": round(ceil + 0.02, 3), "cut": round(cut1, 3)}
        else:
            info["last"] = {"by": "energy", "cut": round(cut1, 3)}
        return float(cut0), float(cut1), info
