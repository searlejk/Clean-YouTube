"""Controlled benchmark: can a small voice-conversion model turn the shaped
"swear" (sounds/ recording given the speaker's pitch, length and loudness by
lookahead/swear-shaper.js) into the speaker's own voice in well under the
~6 s the read-ahead gives us?

    companion/.venv/bin/python companion/tests/vc_bench.py MODEL [--setting NAME ...]

Same inputs for every model and setting:
  source  voice-demos/swear-shaped/<video>/<t>-shaped.wav  (node tests/lookahead/test-swear-shaper.js <video> --save)
  target  the first REF_S seconds of media/<video>/voices/speaker<N>.wav (clean voice, separated)
Measured:
  setup_ms   once per speaker: the speaker's voice fingerprint for the model
  ms         per swear, after one warm-up (what has to fit in the ~6 s)
  sim        voice-fingerprint (WeSpeaker) similarity of the result to the speaker,
             next to the unconverted shaped clip's ("sim_before")
Results: voice-demos/vc-bench/<model>-<setting>/<video>/<t>.wav and results.json.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
ROOT = COMP.parent
sys.path.insert(0, str(COMP))
from diarize import Embedder  # noqa: E402

VIDEOS = ["h6a_Br9tAKQ", "WJhCrJ_JLuk"]
REF_S = 8.0


def cases():
    out = []
    for vid in VIDEOS:
        sw = json.loads((ROOT / "media" / vid / "swears.json").read_text())
        for w in sw:
            if w.get("overlap"):
                continue
            t = f"{w.get('soundStart', w['start']):.2f}"
            src = ROOT / "voice-demos" / "swear-shaped" / vid / f"{t}-shaped.wav"
            ref = ROOT / "media" / vid / "voices" / f"speaker{w.get('speaker')}.wav"
            if src.exists() and ref.exists():
                out.append({"video": vid, "t": t, "swear": w["swear"], "speaker": w.get("speaker"), "src": src, "ref": ref})
    return out


def load(path, sr, seconds=None):
    y, _ = librosa.load(str(path), sr=sr, mono=True, duration=seconds)
    return y.astype(np.float32)


# ───────────── models ─────────────

class OpenVoice:
    """OpenVoice V2 tone-colour converter (companion/models/openvoice-v2,
    code in companion/vendor/OpenVoice). One pass, no diffusion steps; speed
    settings are the device, precision and CPU threads."""

    def __init__(self, device="cpu", dtype="fp32", threads=0):
        import types

        import torch

        sys.path.insert(0, str(COMP / "vendor" / "OpenVoice"))
        text = types.ModuleType("openvoice.text")  # only text-to-speech needs it
        text.text_to_sequence = None
        sys.modules["openvoice.text"] = text
        from openvoice.api import ToneColorConverter
        from openvoice.mel_processing import spectrogram_torch

        if threads:
            torch.set_num_threads(threads)
        d = COMP / "models" / "openvoice-v2"
        self.torch, self.spec = torch, spectrogram_torch
        from openvoice.api import OpenVoiceBaseClass

        self.tcc = ToneColorConverter.__new__(ToneColorConverter)  # no watermark model
        OpenVoiceBaseClass.__init__(self.tcc, str(d / "config.json"), device=device)
        self.tcc.watermark_model = None
        self.tcc.load_ckpt(str(d / "checkpoint.pth"))
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[dtype]
        if self.dtype != torch.float32:
            self.tcc.model = self.tcc.model.to(self.dtype)
        self.device = device
        self.sr = self.tcc.hps.data.sampling_rate
        self.src_se = {}

    def _spec(self, y):
        h = self.tcc.hps.data
        t = self.torch.tensor(y)[None].to(self.device)
        return self.spec(t, h.filter_length, h.sampling_rate, h.hop_length, h.win_length, center=False).to(self.dtype)

    def _se(self, y):
        with self.torch.no_grad():
            return self.tcc.model.ref_enc(self._spec(y).transpose(1, 2)).unsqueeze(-1)

    def speaker(self, ref):
        return self._se(load(ref, self.sr, REF_S))

    def convert(self, src, spk, plain):
        y = load(src, self.sr)
        if plain not in self.src_se:  # the stored recording's own voice, once
            self.src_se[plain] = self._se(load(plain, self.sr))
        with self.torch.no_grad():
            s = self._spec(y)
            out = self.tcc.model.voice_conversion(s, self.torch.LongTensor([s.size(-1)]).to(self.device), sid_src=self.src_se[plain], sid_tgt=spk, tau=0.3)[0][0, 0]
            if self.device == "mps":
                self.torch.mps.synchronize()
        return out.float().cpu().numpy(), self.sr


class MeanVC2:
    """companion/meanvc2.py. Speed settings: ODE steps (1-3) and threads."""

    def __init__(self, **kw):
        from meanvc2 import MeanVC2 as M

        self.m, self.sr = M(**kw), 16000

    def speaker(self, ref):
        return self.m.speaker(load(ref, 16000, REF_S))

    def convert(self, src, spk, plain):
        from loudness import loudness

        loud = loudness(load(src, 48000), 48000)  # what the extension sends: the shaped clip's level
        return self.m.convert(load(src, 16000), spk, loudness_target=loud), 16000

MODELS = {
    "openvoice": {
        "cpu-fp32": dict(device="cpu"),
        "cpu-1thread": dict(device="cpu", threads=1),
        "mps-fp32": dict(device="mps"),
        "mps-fp16": dict(device="mps", dtype="fp16"),
    },
    "meanvc2": {
        "int8-1step-1thread": dict(steps=1, threads=1),
        "int8-2step-1thread": dict(steps=2, threads=1),
        "int8-3step-1thread": dict(steps=3, threads=1),
        "int8-2step-4thread": dict(steps=2, threads=4),
        "int8-1step-4thread": dict(steps=1, threads=4),
    },
}
BUILD = {"openvoice": OpenVoice, "meanvc2": MeanVC2}


def run(model, setting, emb):
    kw = MODELS[model][setting]
    t0 = time.perf_counter()
    m = BUILD[model](**kw)
    load_s = time.perf_counter() - t0
    out_dir = ROOT / "voice-demos" / "vc-bench" / f"{model}-{setting}"
    spk, setup = {}, []
    rows = []
    cs = cases()
    for i, c in enumerate(cs):
        key = str(c["ref"])
        if key not in spk:
            t0 = time.perf_counter()
            spk[key] = m.speaker(c["ref"])
            setup.append((time.perf_counter() - t0) * 1000)
        plain = c["src"].with_name(c["src"].name.replace("-shaped", "-plain"))
        if i == 0:
            m.convert(c["src"], spk[key], plain)  # warm-up
        t0 = time.perf_counter()
        y, sr = m.convert(c["src"], spk[key], plain)
        ms = (time.perf_counter() - t0) * 1000
        d = out_dir / c["video"]
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"{c['t']}.wav", y, sr)
        ref16 = load(c["ref"], 16000, REF_S)
        e_ref = emb.embed(ref16)
        e_out = emb.embed(librosa.resample(y, orig_sr=sr, target_sr=16000))
        e_src = emb.embed(load(c["src"], 16000))
        said = c["src"].with_name(c["src"].name.replace("-shaped", "-said"))
        e_said = emb.embed(load(said, 16000)) if said.exists() else None
        sim = float(e_ref @ e_out) if e_out is not None else None
        before = float(e_ref @ e_src) if e_src is not None else None
        dur = len(y) / sr
        rows.append({**{k: c[k] for k in ("video", "t", "swear", "speaker")}, "ms": round(ms, 1), "seconds": round(dur, 3),
                     "rtf": round(ms / 1000 / max(dur, 1e-3), 3), "sim": sim and round(sim, 3), "sim_before": before and round(before, 3),
                     "sim_real": e_said is not None and round(float(e_ref @ e_said), 3) or None})
        print(f"  {c['video']} {c['t']:>7} {c['swear']:<9} {ms:7.1f} ms  {dur:.2f} s  sim {rows[-1]['sim']} (before {rows[-1]['sim_before']})", flush=True)
    ms = [r["ms"] for r in rows]
    sims = [r["sim"] for r in rows if r["sim"] is not None]
    before = [r["sim_before"] for r in rows if r["sim_before"] is not None]
    summary = {"model": model, "setting": setting, "load_s": round(load_s, 2), "swears": len(rows),
               "setup_ms_median": round(statistics.median(setup), 1), "ms_median": round(statistics.median(ms), 1),
               "ms_max": round(max(ms), 1), "rtf_median": round(statistics.median(r["rtf"] for r in rows), 3),
               "sim_median": round(statistics.median(sims), 3), "sim_before_median": round(statistics.median(before), 3),
               "sim_real_median": round(statistics.median(r["sim_real"] for r in rows if r["sim_real"] is not None), 3)}
    (out_dir / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print("SUMMARY", json.dumps(summary), flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(MODELS))
    ap.add_argument("--setting", action="append")
    a = ap.parse_args()
    emb = Embedder()
    for s in a.setting or list(MODELS[a.model]):
        print(f"== {a.model} {s}", flush=True)
        run(a.model, s, emb)


if __name__ == "__main__":
    main()
