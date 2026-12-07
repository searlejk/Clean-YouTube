// Gives the pre-recorded "swear" the speaker's own intonation (pitch
// contour), timing (length) and loudness, from the swear they actually said.
//
// No model weights: pitch is tracked by autocorrelation and the recording is
// re-pitched and re-timed with TD-PSOLA (pitch-synchronous overlap-add), so
// pitch and length change independently and the voice keeps its own sound.
// It runs when the mute is scheduled (seconds before the swear plays), on the
// read-ahead audio, so it adds no delay.
//
//   const clip = PFSwearShaper.analyze(samples, sampleRate);        // once per recording
//   const out = PFSwearShaper.shape(clip, said16k, 16000, seconds); // per swear
//   // out.samples at clip's sample rate, out.info for diagnostics
(function (root) {
  const HOP_S = 0.01;
  const FRAME_S = 0.04;
  const FMIN = 70;
  const FMAX = 400;

  // Pitch (Hz, 0 = unvoiced) and loudness (RMS) every HOP_S.
  function track(x, sr) {
    const hop = Math.round(HOP_S * sr);
    const n = Math.round(FRAME_S * sr);
    const lo = Math.floor(sr / FMAX);
    const hi = Math.ceil(sr / FMIN);
    const frames = Math.max(0, Math.floor((x.length - n - hi) / hop) + 1);
    const f0 = new Float32Array(frames);
    const rms = new Float32Array(frames);
    let peakRms = 0;
    for (let f = 0; f < frames; f++) {
      const i = f * hop;
      let e = 0;
      for (let k = 0; k < n; k++) e += x[i + k] * x[i + k];
      rms[f] = Math.sqrt(e / n);
      peakRms = Math.max(peakRms, rms[f]);
    }
    for (let f = 0; f < frames; f++) {
      if (rms[f] < peakRms * 0.12) continue;
      const i = f * hop;
      let e0 = 0;
      for (let k = 0; k < n; k++) e0 += x[i + k] * x[i + k];
      let best = 0;
      let lag = 0;
      for (let l = lo; l <= hi; l++) {
        let c = 0;
        let el = 0;
        for (let k = 0; k < n; k++) {
          c += x[i + k] * x[i + k + l];
          el += x[i + k + l] * x[i + k + l];
        }
        const r = c / Math.sqrt(e0 * el + 1e-12);
        if (r > best) (best = r), (lag = l);
      }
      if (best > 0.5) {
        f0[f] = sr / lag;
      }
    }
    return { f0: medianSmooth(fixOctaves(f0)), rms, hop: HOP_S, offset: n / 2 / sr };
  }

  // A tracker jumps an octave now and then (it hears every other period, or
  // half of one). Fold each frame to within half an octave of the word's
  // median pitch.
  function fixOctaves(f0) {
    const m = median(f0);
    if (!m) return f0;
    const out = new Float32Array(f0.length);
    for (let i = 0; i < f0.length; i++) {
      let f = f0[i];
      if (!f) continue;
      while (f > m * 1.5) f /= 2;
      while (f < m / 1.5) f *= 2;
      out[i] = f;
    }
    return out;
  }

  // Loudness contour only (no pitch), for the shaped output.
  function rmsTrack(x, sr) {
    const hop = Math.round(HOP_S * sr);
    const n = Math.round(FRAME_S * sr);
    const frames = Math.max(1, Math.floor((x.length - n) / hop) + 1);
    const rms = new Float32Array(frames);
    for (let f = 0; f < frames; f++) {
      let e = 0;
      const i = f * hop;
      for (let k = 0; k < n && i + k < x.length; k++) e += x[i + k] * x[i + k];
      rms[f] = Math.sqrt(e / n);
    }
    return { rms, hop: HOP_S, offset: n / 2 / sr };
  }

  function medianSmooth(f0) {
    const out = new Float32Array(f0.length);
    for (let i = 0; i < f0.length; i++) {
      if (!f0[i]) continue;
      const w = [];
      for (let j = Math.max(0, i - 2); j <= Math.min(f0.length - 1, i + 2); j++) if (f0[j]) w.push(f0[j]);
      w.sort((a, b) => a - b);
      out[i] = w[w.length >> 1];
    }
    return out;
  }

  // BS.1770 K-weighting (high shelf, then high-pass), coefficients for `sr`.
  function kweight(x, sr) {
    const biquad = (inp, b, a) => {
      const y = new Float64Array(inp.length);
      let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
      for (let i = 0; i < inp.length; i++) {
        const v = b[0] * inp[i] + b[1] * x1 + b[2] * x2 - a[1] * y1 - a[2] * y2;
        (x2 = x1), (x1 = inp[i]), (y2 = y1), (y1 = v);
        y[i] = v;
      }
      return y;
    };
    let f0 = 1681.974450955533, q = 0.7071752369554196;
    let k = Math.tan((Math.PI * f0) / sr);
    const vh = Math.pow(10, 3.999843853973347 / 20);
    const vb = Math.pow(vh, 0.4996667741545416);
    let a0 = 1 + k / q + k * k;
    let y = biquad(x, [(vh + (vb * k) / q + k * k) / a0, (2 * (k * k - vh)) / a0, (vh - (vb * k) / q + k * k) / a0], [1, (2 * (k * k - 1)) / a0, (1 - k / q + k * k) / a0]);
    (f0 = 38.13547087602444), (q = 0.5003270373238773);
    k = Math.tan((Math.PI * f0) / sr);
    a0 = 1 + k / q + k * k;
    return biquad(y, [1, -2, 1], [1, (2 * (k * k - 1)) / a0, (1 - k / q + k * k) / a0]);
  }

  // Loudness of a short clip's active part (50 ms blocks, 25 ms hop, blocks
  // 20 dB under the loudest left out), like companion/loudness.py. null if silent.
  function loudness(x, sr) {
    const y = kweight(x, sr);
    const n = Math.round(0.05 * sr);
    const h = Math.round(0.025 * sr);
    const e = [];
    if (y.length < n) {
      let s = 0;
      for (let i = 0; i < y.length; i++) s += y[i] * y[i];
      if (y.length) e.push(s / y.length);
    } else {
      for (let i = 0; i + n <= y.length; i += h) {
        let s = 0;
        for (let k = i; k < i + n; k++) s += y[k] * y[k];
        e.push(s / n);
      }
    }
    const top = Math.max(0, ...e);
    if (top <= 1e-12) return null;
    const act = e.filter((v) => v > top * 0.01);
    return -0.691 + 10 * Math.log10(act.reduce((a, b) => a + b, 0) / act.length);
  }

  // Bends samples over 0.8 smoothly towards 0.98 instead of turning the whole clip down.
  function softLimit(v) {
    const a = Math.abs(v);
    if (a <= 0.8) return v;
    return Math.sign(v) * (0.8 + 0.18 * Math.tanh((a - 0.8) / 0.18));
  }

  function median(a) {
    const v = [...a].filter((x) => x > 0).sort((p, q) => p - q);
    return v.length ? v[v.length >> 1] : 0;
  }

  // Value of a per-frame track at time t (s), linear between frames.
  function at(tr, arr, t) {
    const p = (t - tr.offset) / tr.hop;
    const i = Math.max(0, Math.min(arr.length - 1, Math.floor(p)));
    const j = Math.min(arr.length - 1, i + 1);
    const a = Math.max(0, Math.min(1, p - i));
    return arr[i] * (1 - a) + arr[j] * a;
  }

  // The recording's pitch marks: one per glottal period where voiced, every
  // 5 ms where not.
  function analyze(x, sr) {
    const tr = track(x, sr);
    const marks = [];
    let t = 0.002;
    const dur = x.length / sr;
    while (t < dur - 0.002) {
      const f = at(tr, tr.f0, t);
      const voiced = at(tr, tr.f0, t) > 0 && tr.f0[Math.max(0, Math.min(tr.f0.length - 1, Math.round((t - tr.offset) / tr.hop)))] > 0;
      const period = voiced ? 1 / f : 0.005;
      if (voiced) {
        // snap to the biggest peak within a third of a period
        const c = Math.round(t * sr);
        const r = Math.round((period * sr) / 3);
        let best = c;
        for (let k = Math.max(0, c - r); k <= Math.min(x.length - 1, c + r); k++) if (Math.abs(x[k]) > Math.abs(x[best])) best = k;
        if (marks.length && best <= marks[marks.length - 1].i) best = marks[marks.length - 1].i + Math.round(period * sr * 0.5);
        marks.push({ i: best, period: Math.round(period * sr), voiced: true });
        t = best / sr + period;
      } else {
        marks.push({ i: Math.round(t * sr), period: Math.round(period * sr), voiced: false });
        t += period;
      }
    }
    const voicedF0 = median(tr.f0);
    // the voiced stretch, so the speaker's contour maps onto the right part
    const vIdx = [...tr.f0].map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    const vStart = vIdx.length ? tr.offset + vIdx[0] * tr.hop : 0;
    const vEnd = vIdx.length ? tr.offset + vIdx[vIdx.length - 1] * tr.hop : dur;
    return { x, sr, dur, marks, track: tr, f0: voicedF0, vStart, vEnd };
  }

  // Re-pitch and re-time `clip` to the swear the speaker said (`said`, 16 kHz
  // or any rate `saidSr`, covering just the word) and make it `seconds` long.
  function shape(clip, said, saidSr, seconds, context = null) {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const sr = clip.sr;
    const st = track(said, saidSr);
    const saidDur = said.length / saidSr;
    const D = Math.max(0.12, Math.min(seconds, clip.dur * 2)); // drawn-out swears are stretched at most 2x
    const alpha = D / clip.dur;

    // speaker's pitch contour over their voiced stretch (normalised time)
    const sv = [...st.f0].map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
    const saidF0 = median(st.f0);
    const contour = sv.length >= 3 ? sv.map((i) => st.f0[i]) : null;
    const target = (u) => {
      if (!contour) return saidF0 || clip.f0;
      const p = Math.max(0, Math.min(1, u)) * (contour.length - 1);
      const i = Math.floor(p);
      const j = Math.min(contour.length - 1, i + 1);
      return contour[i] * (1 - (p - i)) + contour[j] * (p - i);
    };

    const n = Math.round(D * sr);
    const y = new Float32Array(n + sr);
    const marks = clip.marks;
    let k = 0;
    let tOut = marks.length ? (marks[0].i / sr) * alpha : 0;
    const ratios = [];
    while (tOut < D && marks.length) {
      const tIn = tOut / alpha;
      while (k + 1 < marks.length && Math.abs(marks[k + 1].i / sr - tIn) <= Math.abs(marks[k].i / sr - tIn)) k++;
      const m = marks[k];
      let step = m.period;
      if (m.voiced) {
        const u = (tIn - clip.vStart) / Math.max(0.05, clip.vEnd - clip.vStart);
        let f = target(u);
        const ratio = Math.max(0.5, Math.min(2.5, f / (sr / m.period)));
        ratios.push(ratio);
        step = Math.round(m.period / ratio);
      }
      // overlap-add two analysis periods around the mark, Hann-windowed
      const L = m.period;
      const pos = Math.round(tOut * sr);
      for (let j = -L; j <= L; j++) {
        const src = m.i + j;
        const dst = pos + j;
        if (src < 0 || src >= clip.x.length || dst < 0 || dst >= y.length) continue;
        y[dst] += clip.x[src] * (0.5 + 0.5 * Math.cos((Math.PI * j) / L));
      }
      tOut += Math.max(1, step) / sr;
    }
    const out = y.subarray(0, n);

    // loudness: follow the speaker's envelope, at their level
    const yt = rmsTrack(out, sr);
    const target01 = (u) => at(st, st.rms, st.offset + u * Math.max(0, saidDur - 2 * st.offset));
    let saidPeak = 0;
    for (const v of st.rms) saidPeak = Math.max(saidPeak, v);
    let outPeak = 0;
    for (const v of yt.rms) outPeak = Math.max(outPeak, v);
    const hop = Math.round(HOP_S * sr);
    for (let i = 0; i < n; i++) {
      const u = i / n;
      const want = saidPeak > 0 ? target01(u) / saidPeak : 1;
      const have = outPeak > 0 ? at(yt, yt.rms, i / sr) / outPeak : 1;
      // reshape towards the speaker's envelope without boosting silence
      const g = have > 0.05 ? Math.min(3, Math.max(0.2, want / have)) : 1;
      out[i] *= g;
    }
    // level: the speaker's perceived loudness (BS.1770 K-weighting, as
    // companion/loudness.py) for the swear itself, but never more than 1 LU
    // under their speech just before it, so a mumbled swear isn't replaced
    // by something quieter than the voice around it
    const sayL = loudness(said, saidSr);
    const ctxL = context && context.length ? loudness(context, saidSr) : null;
    const want = sayL == null ? ctxL : ctxL == null ? sayL : Math.max(sayL, ctxL - 1);
    const haveL = loudness(out, sr);
    const level = want != null && haveL != null ? Math.pow(10, (want - haveL) / 20) : 1;
    for (let i = 0; i < n; i++) out[i] = softLimit(out[i] * level);
    // short fades so the edges never click
    const fade = Math.min(Math.round(0.008 * sr), n >> 2);
    for (let i = 0; i < fade; i++) {
      out[i] *= i / fade;
      out[n - 1 - i] *= i / fade;
    }
    const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    void hop;
    return {
      samples: out,
      info: {
        ms: +ms.toFixed(1),
        saidF0: Math.round(saidF0),
        clipF0: Math.round(clip.f0),
        voicedFrames: sv.length,
        seconds: +D.toFixed(3),
        stretch: +alpha.toFixed(2),
        pitchRatio: ratios.length ? +median(ratios).toFixed(2) : 1,
        loudness: { said: sayL && +sayL.toFixed(1), before: ctxL && +ctxL.toFixed(1), target: want && +want.toFixed(1), gainDb: +(20 * Math.log10(level || 1)).toFixed(1) },
        contour: contour ? [Math.round(contour[0]), Math.round(contour[contour.length >> 1]), Math.round(contour[contour.length - 1])] : null,
      },
    };
  }

  root.PFSwearShaper = { analyze, shape, track, loudness };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.PFSwearShaper;
})(typeof globalThis !== 'undefined' ? globalThis : self);
