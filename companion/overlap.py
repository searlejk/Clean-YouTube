"""Swears said while someone else is talking.

Whisper writes down the louder voice when two people talk at once, and the
keyword spotter and phoneme model hear the same mix, so a swear under
someone else's words is invisible to all three ("that dude just killed
himself" over "this is that fucking slut" in a Joe Rogan clip). This splits
the speech into one track per voice with a speaker-separation model
(SpeechBrain SepFormer trained on noisy, echoey two-person mixtures,
companion/models/sepformer-whamr16k, runs locally), and where a second
voice is really talking, transcribes each voice on its own. Swears only the
quieter voice said are added to the transcript with both voices' audio, so
the editor can take out just the swearing voice and keep the other person's
words, and the speaker can be told from the swearer's own voice.

    finder = OverlapFinder()
    added = finder.find(v16, words, swear_list, asr, al, out_dir)   # adds to `words`
"""
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "sepformer-whamr16k"
SR = 16000
CHUNK_S, HOP_S = 8.0, 6.0  # separated in 8 s chunks every 6 s; words taken from the middle 6 s
SECOND_VOICE_DB = 18.0  # the quieter voice counts where it's within this of the louder voice's peak
MIN_SECOND_S = 0.4  # ...for at least this long in the chunk


def _frame_rms(y, hop=480):
    n = len(y) // hop
    return np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)) if n else np.zeros(0)


class OverlapFinder:
    def __init__(self, device="cpu"):
        from speechbrain.inference.separation import SepformerSeparation

        if not (MODEL_DIR / "masknet.ckpt").exists():
            raise FileNotFoundError(f"{MODEL_DIR} missing (see companion/README.md)")
        import torch

        self.torch = torch
        self.sep = SepformerSeparation.from_hparams(source=str(MODEL_DIR), savedir=str(MODEL_DIR), run_opts={"device": device})

    def separate(self, x16):
        """[n] 16 kHz -> [n, 2]: one track per voice."""
        with self.torch.no_grad():
            est = self.sep.separate_batch(self.torch.tensor(np.asarray(x16, np.float32))[None])[0].numpy()
        return est[: len(x16)]

    def find(self, v16, words, swear_list, asr, al, out_dir):
        """Adds swears heard only in a separated voice to `words` (marked
        "overlap": {t0, me, other} with the two voices saved in out_dir).
        Returns (swears added, chunks with two voices)."""
        from swearcheck import uncensor

        out_dir = Path(out_dir)
        total = len(v16) / SR
        added = two = 0
        for off in np.arange(0, total, HOP_S):
            off = float(off)
            seg = v16[int(off * SR): int(min(total, off + CHUNK_S) * SR)]
            if len(seg) < SR or float(np.sqrt(np.mean(seg ** 2))) < 1e-3:
                continue
            est = self.separate(seg)
            e = np.stack([_frame_rms(est[:, k]) for k in range(est.shape[1])])
            if e.size == 0:
                continue
            loud = int(np.argmax(e.sum(axis=1)))
            quiet = 1 - loud
            on = e[quiet] > e[loud].max() * 10 ** (-SECOND_VOICE_DB / 20)
            if on.sum() * 480 / SR < MIN_SECOND_S:
                continue  # one voice only: the transcript already has it
            two += 1
            lo = -1.0 if off == 0 else off + (CHUNK_S - HOP_S) / 2
            hi = total + 1 if off + HOP_S >= total else off + (CHUNK_S + HOP_S) / 2
            for k in range(est.shape[1]):
                y = est[:, k] / (np.abs(est[:, k]).max() + 1e-9) * 0.9
                segs, _ = asr.transcribe(y, language="en", beam_size=5, word_timestamps=True, condition_on_previous_text=False)
                ws = [{"text": uncensor(w.word).strip(), "start": off + w.start, "end": off + w.end} for s in segs for w in s.words]
                if not any(swear_list.is_swear(w["text"]) for w in ws):
                    continue
                if al.usable(y):
                    ws = al.align(y, off, ws)
                for w in ws:
                    if not swear_list.is_swear(w["text"]) or not lo <= (w["start"] + w["end"]) / 2 < hi:
                        continue
                    if any(swear_list.is_swear(x["text"]) and x["start"] < w["end"] + 0.15 and w["start"] - 0.15 < x["end"] for x in words):
                        continue  # the transcript already has it
                    import soundfile

                    out_dir.mkdir(parents=True, exist_ok=True)
                    tag = f"{w['start']:.2f}"
                    soundfile.write(out_dir / f"{tag}-me.wav", est[:, k], SR)
                    soundfile.write(out_dir / f"{tag}-other.wav", est[:, 1 - k], SR)
                    words.append({"text": w["text"], "start": round(w["start"], 3), "end": round(w["end"], 3),
                                  "overlap": {"t0": round(off, 3), "me": f"overlap/{tag}-me.wav", "other": f"overlap/{tag}-other.wav"}})
                    added += 1
        words.sort(key=lambda w: w["start"])
        return added, two
