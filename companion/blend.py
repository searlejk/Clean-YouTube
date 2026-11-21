"""Make a made substitute word sit in the real recording (editor "Blend").

Plain audio editing, no model. Everything is measured from the speaker's own
words just before and after the swear (separated voice track), not from the
swear itself (often shouted):

  pitch   the word is shifted so its median pitch matches the neighbours'
          (at most ±5 semitones; librosa pyin + pitch shift)
  tone    EQ'd towards the neighbours' average spectrum
  band    low-passed to the recording's own top frequency (YouTube audio is
          cut off around 16 kHz; generated speech isn't)
  room    a short reverb with the decay measured from how the neighbours'
          words fade out, so it isn't bone-dry next to them
  noise   the voice track's own hiss/room tone from a quiet moment nearby,
          laid under the word so the silence inside it isn't dead
  loud    loudness matched to the neighbours, not to the swear

    b = Blender(project, sw)          # measures around the swear (cached per swear)
    word = b.apply(word, strength)    # 48 kHz mono
"""

import numpy as np

SR = 48000
AN = 16000  # analysis rate


def _rs(x, a, b):
    import librosa

    return librosa.resample(np.asarray(x, np.float32), orig_sr=a, target_sr=b) if a != b else np.asarray(x, np.float32)


def median_f0(x, sr):
    """Median pitch (Hz) of the voiced parts, or None."""
    import librosa

    if len(x) < sr * 0.12:
        return None
    y = _rs(x, sr, AN)
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=500, sr=AN, frame_length=1024)
    f = f0[voiced & np.isfinite(f0)]
    return float(np.median(f)) if len(f) >= 4 else None


def cutoff_hz(x, sr):
    """Highest frequency with real content in the recording (where the
    average spectrum drops 45 dB below its peak)."""
    import librosa

    S = np.abs(librosa.stft(np.asarray(x, np.float32), n_fft=4096)).mean(axis=1) + 1e-9
    db = 20 * np.log10(S / S.max())
    freqs = np.linspace(0, sr / 2, len(S))
    above = np.where(db > -45)[0]
    return float(freqs[above[-1]]) if len(above) else sr / 2


def decay_seconds(voice, sr, ends):
    """RT60-ish: how long the voice takes to fade 60 dB after words end,
    from the slope of the first 120 ms after each word (median)."""
    hop = int(0.005 * sr)
    slopes = []
    for t in ends:
        seg = voice[int(t * sr): int((t + 0.12) * sr)]
        if len(seg) < hop * 10:
            continue
        n = len(seg) // hop
        env = 20 * np.log10(np.sqrt((seg[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-7)
        if env[0] - env.min() < 10:  # not a clean fade (next word, music)
            continue
        k = np.polyfit(np.arange(n) * hop / sr, env, 1)[0]  # dB per second
        if k < -20:
            slopes.append(-60.0 / k)
    return float(np.clip(np.median(slopes), 0.15, 0.8)) if slopes else 0.3


def reverb_ir(rt60, sr, seed=0):
    """Exponentially decaying noise: a plain room impulse response."""
    n = int(min(rt60, 1.2) * sr)
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.91 * t / rt60).astype(np.float32)
    ir[: int(0.004 * sr)] = 0  # first reflections arrive after a few ms
    return ir / (np.sqrt((ir ** 2).sum()) + 1e-9)


class Blender:
    def __init__(self, project, sw, words=None, side=1.5):
        voc = project.track("vocals").mean(axis=0)
        mix = project.track("mix").mean(axis=0)
        words = words if words is not None else project.words
        spk = sw.get("speaker")
        near = [w for w in words if (sw["start"] - side <= w["start"] < sw["start"] - 0.02 or sw["end"] + 0.02 < w["end"] <= sw["end"] + side)
                and (spk is None or w.get("speaker") in (None, spk))]
        self.ok = bool(near)
        pieces = [voc[int(w["start"] * SR): int(w["end"] * SR)] for w in near]
        self.neigh = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
        self.f0 = median_f0(self.neigh, SR) if len(self.neigh) else None
        self.rms = float(np.sqrt(np.mean(self.neigh ** 2))) if len(self.neigh) else None
        a, b = max(0.0, sw["start"] - 6), sw["end"] + 6
        self.cutoff = cutoff_hz(mix[int(a * SR): int(b * SR)], SR)
        self.rt60 = decay_seconds(voc, SR, [w["end"] for w in near])
        self.noise = self._room_tone(voc, words, sw)

    def _room_tone(self, voc, words, sw, want=0.4):
        """The voice track between words near the swear (its hiss/room)."""
        gaps = []
        ws = [w for w in words if sw["start"] - 15 < w["start"] < sw["end"] + 15]
        for p, q in zip(ws, ws[1:]):
            if q["start"] - p["end"] > 0.15:
                gaps.append((p["end"] + 0.05, q["start"] - 0.03))
        best = None
        for a, b in gaps:
            seg = voc[int(a * SR): int(b * SR)]
            if len(seg) < SR * 0.08:
                continue
            r = float(np.sqrt(np.mean(seg ** 2)))
            if best is None or r < best[0]:
                best = (r, seg)
        if best is None:
            return None
        seg = best[1]
        reps = int(np.ceil(want * SR / len(seg)))
        return np.tile(seg, reps)

    def info(self):
        return {"pitch_hz": round(self.f0, 1) if self.f0 else None, "cutoff_hz": round(self.cutoff), "room_s": round(self.rt60, 2)}

    def apply(self, word, strength=1.0, room=0.5, noise=True):
        """`strength` 0–1 scales the pitch and tone correction; `room` 0–1 the
        reverb level (0.5 = as measured)."""
        import librosa
        from scipy.signal import butter, fftconvolve, sosfilt

        out = {"shift_st": 0.0}
        w = np.asarray(word, np.float32).copy()
        if len(w) < SR * 0.05:
            return w, out
        # Pitch: the word's median towards the neighbours'.
        wf = median_f0(w, SR)
        if self.f0 and wf:
            st = float(np.clip(12 * np.log2(self.f0 / wf), -5, 5)) * strength
            if abs(st) > 0.15:
                w = librosa.effects.pitch_shift(w, sr=SR, n_steps=st).astype(np.float32)
            out["shift_st"] = round(st, 2)
        # Tone: EQ towards the neighbours' spectrum.
        if len(self.neigh) > 4096 and strength > 0:
            from editor_audio import _tone_match

            w = _tone_match(w, self.neigh, SR, 0.8 * strength)
        # Band: same top frequency as the recording.
        if self.cutoff < SR / 2 - 500:
            sos = butter(8, min(self.cutoff, SR / 2 - 100), btype="low", fs=SR, output="sos")
            w = sosfilt(sos, w).astype(np.float32)
        # Loudness: as loud as the words around it.
        if self.rms:
            w *= self.rms / (float(np.sqrt(np.mean(w ** 2))) + 1e-9)
        # Room: a little of the room's reverb, with a tail.
        if room > 0:
            ir = reverb_ir(self.rt60, SR)
            wet = fftconvolve(w, ir)[: len(w) + int(0.15 * SR)].astype(np.float32)
            dry = np.concatenate([w, np.zeros(len(wet) - len(w), np.float32)])
            w = dry + wet * (0.25 * room)
        # Noise: the recording's own room tone under it.
        if noise and self.noise is not None:
            n = np.resize(self.noise, len(w)).astype(np.float32)
            f = min(len(n) // 4, int(0.02 * SR))
            if f:
                n[:f] *= np.linspace(0, 1, f)
                n[-f:] *= np.linspace(1, 0, f)
            w = w + n
        out.update(self.info())
        return w, out
