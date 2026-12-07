"""MeanVC2 voice conversion (8-bit ONNX, runs on ONNX Runtime, no PyTorch).

Turns a short clip (the shaped "swear") into a speaker's voice from a few
seconds of their speech. Models: companion/models/meanvc2-onnx (from
huggingface.co/kiarina/MeanVC2-ONNX; conversion graphs Apache-2.0, speaker
encoder CC BY-SA 3.0). The streaming host loop is ported from that project's
tool/onnx_stream.py (Apache-2.0), itself a port of upstream MeanVC2
runtime/run_rt.py.

    vc = MeanVC2()
    target = vc.speaker(ref16k)        # ~1 s, once per speaker
    out16k = vc.convert(clip16k, target)  # ~25-50 ms for a 0.2-0.8 s word

Speed settings: steps (ODE steps, 1-3; fewer = faster, a little less like the
speaker) and threads (1 is fastest for clips this short). Measured on the M4
(companion/tests/vc_bench.py): 2 steps, 1 thread, 33 ms per swear typically.
"""
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "meanvc2-onnx"


class MeanVC2:

    CHUNK, BN_WINDOW, BN_STRIDE, REQ, OFF0, OFFSTEP = 2560, 19, 16, 8, 8, 4
    CHUNK_SIZE, BLOCK, VOC_OVER, WAV_OVER = 12, 4, 2, 160

    def __init__(self, steps=2, threads=1, provider="cpu", model_dir=MODEL_DIR):
        import onnxruntime as ort

        d = Path(model_dir)
        if not (d / "dit.int8.onnx").exists():
            raise FileNotFoundError(f"{d} missing (see companion/README.md)")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        prov = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if provider == "coreml" else ["CPUExecutionProvider"]
        names = {"fbank": "fbank.onnx", "asr": "asr.int8.onnx", "gtm": "gtm.onnx", "dit": "dit.int8.onnx", "vocos": "vocos.int8.onnx"}
        self.s = {k: ort.InferenceSession(str(d / f), so, providers=prov) for k, f in names.items()}
        self.spk_sess = ort.InferenceSession(str(d / "speaker" / "speaker.int8.onnx"), so, providers=["CPUExecutionProvider"])
        self.steps, self.sr = steps, 16000
        self.down = np.linspace(1, 0, self.WAV_OVER, dtype=np.float32)
        self.up = np.linspace(0, 1, self.WAV_OVER, dtype=np.float32)

    def speaker(self, y):
        """Speaker fingerprint and timbre memory from mono 16 kHz speech."""
        y = np.asarray(y, np.float32)
        spk = self.spk_sess.run(None, {"wav": y[None]})[0].reshape(1, 256).astype(np.float32)
        k, v = self.s["gtm"].run(None, {"spks": spk})
        return (spk, k, v)

    def _reset(self, target):
        self.spk, self.k_mem, self.v_mem = target
        self.samples_cache = np.zeros(0, np.float32)
        self.frame_cache = self.enc_cache = self.noise_cache = self.voc_cache = self.last_wav = self.bn_buf = None
        self.asr_offset, self.vc_offset = self.OFF0, 0
        self.att = np.zeros((6, 4, self.REQ, 128), np.float32)
        self.cnn = np.zeros((6, 1, 256, 8), np.float32)
        self.kv = [np.zeros((1, 2, 0, 64), np.float32) for _ in range(8)]
        self.rng = np.random.default_rng(0)

    @staticmethod
    def _interp(x, size):
        n = x.shape[0]
        if n == 1:
            return np.repeat(x, size, axis=0)
        pos = np.arange(size, dtype=np.float32) * np.float32((n - 1) / (size - 1))
        lo = np.minimum(np.floor(pos).astype(np.int64), n - 2)
        w = (pos - lo.astype(np.float32))[:, None]
        return (x[lo] * (1 - w) + x[lo + 1] * w).astype(np.float32)

    def _encode(self, samples):
        padded = np.concatenate((self.samples_cache, samples)) if self.samples_cache.size else samples
        if len(padded) < 400:
            self.samples_cache = padded
            return None
        n = 1 + (len(padded) - 400) // 160
        idx = np.arange(400)[None, :] + 160 * np.arange(n)[:, None]
        fb = self.s["fbank"].run(None, {"frames": (padded[idx] * np.float32(1 << 15)).astype(np.float32)})[0]
        self.samples_cache = padded[160 * n:]
        if self.frame_cache is not None:
            fb = np.concatenate([self.frame_cache, fb], axis=0)
        bns, i = [], 0
        while i + self.BN_WINDOW <= fb.shape[0]:
            out, self.att, self.cnn = self.s["asr"].run(None, {
                "xs": fb[None, i:i + self.BN_WINDOW], "offset": np.array(self.asr_offset, np.int64),
                "required_cache_size": np.array(self.REQ, np.int64), "att_cache": self.att, "cnn_cache": self.cnn})
            bns.append(out[0])
            self.asr_offset += self.OFFSTEP
            i += self.BN_STRIDE
        self.frame_cache = fb[i:]
        if not bns:
            return None
        bn = np.concatenate(bns, axis=0)
        if self.enc_cache is not None:
            bn = np.concatenate([self.enc_cache, bn], axis=0)
        self.enc_cache = bn[-1:]
        return None if bn.shape[0] < 2 else self._interp(bn, 17)[1:]

    def _vc(self, cond):
        n = self.steps
        dt = 1.0 / n
        x = self.rng.standard_normal((1, cond.shape[0], 80), dtype=np.float32)
        if self.noise_cache is not None:
            x[:, :self.BLOCK, :] = self.noise_cache
        self.noise_cache = x[:, -self.BLOCK:, :].copy()
        feed = {"cond": cond[None], "spks": self.spk, "k_mem": self.k_mem, "v_mem": self.v_mem, "offset": np.array(self.vc_offset, np.int64)}
        for j in range(4):
            feed[f"k_cache{j}"], feed[f"v_cache{j}"] = self.kv[2 * j], self.kv[2 * j + 1]
        for i in range(n):
            t = 1.0 - i * dt
            feed["x"], feed["t"], feed["r"] = x, np.array([t], np.float32), np.array([max(0.0, t - dt)], np.float32)
            outs = self.s["dit"].run(None, feed)
            x = (x - np.float32(dt) * outs[0]).astype(np.float32)
            if i == n - 1:
                self.kv = outs[1:]
        self.vc_offset += self.CHUNK_SIZE
        return np.ascontiguousarray(x[:, :self.CHUNK_SIZE, :].transpose(0, 2, 1))

    def _decode(self, mel):
        if self.voc_cache is not None:
            mel = np.concatenate([self.voc_cache, mel], axis=-1)
        self.voc_cache = mel[:, :, -self.VOC_OVER:]
        wav = self.s["vocos"].run(None, {"mel": ((mel + 1) / 2).astype(np.float32)})[0].reshape(-1)
        if self.last_wav is not None:
            new = np.concatenate([self.last_wav * self.down + wav[:self.WAV_OVER] * self.up, wav[self.WAV_OVER:-self.WAV_OVER]])
        else:
            new = wav[:-self.WAV_OVER]
        self.last_wav = wav[-self.WAV_OVER:]
        return new.astype(np.float32)

    def _process(self, samples):
        bn = self._encode(samples.astype(np.float32))
        if bn is None:
            return np.zeros(0, np.float32)
        self.bn_buf = bn if self.bn_buf is None else np.concatenate([self.bn_buf, bn], axis=0)
        parts = []
        while self.bn_buf.shape[0] >= self.CHUNK_SIZE + self.BLOCK:
            cond = self.bn_buf[:self.CHUNK_SIZE + self.BLOCK]
            self.bn_buf = self.bn_buf[self.CHUNK_SIZE:]
            parts.append(self._decode(self._vc(cond)))
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def run_stream(self, y, target):
        self._reset(target)
        out = []
        for i in range(0, len(y), self.CHUNK):
            c = y[i:i + self.CHUNK]
            if len(c) < self.CHUNK:
                c = np.pad(c, (0, self.CHUNK - len(c)))
            out.append(self._process(c))
        return np.concatenate(out)

    def convert(self, y, target, match_loudness=True, loudness_target=None):
        """Mono 16 kHz clip -> the same clip in the target voice, same length.
        The stream's output is aligned with its input sample for sample (the
        buffering only delays when it comes out), so a short lead-in and a
        silent tail to flush it are enough."""
        y = np.asarray(y, np.float32)
        pre = np.zeros(4000, np.float32)  # a little lead-in so the first sound isn't cut
        tail = np.zeros(3 * self.CHUNK, np.float32)  # flush the stream
        o = self.run_stream(np.concatenate([pre, y, tail]), target)
        out = o[len(pre):len(pre) + len(y)]
        out = np.pad(out, (0, len(y) - len(out))) if len(out) < len(y) else out
        if match_loudness:  # as loud as the clip it was made from (perceived loudness, loudness.py)
            from loudness import loudness, match

            # the caller's target if given (the extension measures it at full bandwidth), else the clip's own
            out = match(out, 16000, loudness_target if loudness_target is not None else loudness(y, 16000))
        return out
