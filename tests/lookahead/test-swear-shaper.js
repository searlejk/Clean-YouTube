// Shapes the stored "swear" recordings to real swears from a processed video
// and checks the result: pitch follows the speaker, length is what was asked,
// and it's fast enough to do while the mute is scheduled.
//
//   node tests/lookahead/test-swear-shaper.js [videoId] [--save]
//
// --save writes listening samples to voice-demos/swear-shaped/<video>/:
// <time>-said.wav (the real swear), -plain.wav (stored recording),
// -shaped.wav (after shaping). Needs ffmpeg and media/<video>.flac +
// media/<video>/swears.json (from companion/offline.py).
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const S = require('../../lookahead/swear-shaper.js');

const ROOT = path.resolve(__dirname, '../..');
const video = process.argv.slice(2).find((a) => !a.startsWith('--')) || 'h6a_Br9tAKQ';
const save = process.argv.includes('--save');

function decode(file, sr, ss, t) {
  const args = ['-loglevel', 'error'];
  if (ss != null) args.push('-ss', String(ss), '-t', String(t));
  // average the channels like the extension's decoder (ffmpeg's own -ac 1 is ~3 dB hotter)
  const stereo = file.endsWith('.flac');
  args.push('-i', file, ...(stereo ? ['-af', 'pan=mono|c0=0.5*c0+0.5*c1'] : ['-ac', '1']), '-ar', String(sr), '-f', 'f32le', '-');
  const b = execFileSync('ffmpeg', args, { maxBuffer: 1 << 28 });
  return new Float32Array(b.buffer, b.byteOffset, b.length / 4).slice();
}

function wav(file, x, sr) {
  const b = Buffer.alloc(44 + x.length * 2);
  b.write('RIFF', 0); b.writeUInt32LE(36 + x.length * 2, 4); b.write('WAVE', 8); b.write('fmt ', 12);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22); b.writeUInt32LE(sr, 24);
  b.writeUInt32LE(sr * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write('data', 36); b.writeUInt32LE(x.length * 2, 40);
  for (let i = 0; i < x.length; i++) b.writeInt16LE(Math.max(-32768, Math.min(32767, Math.round(x[i] * 32767))), 44 + i * 2);
  fs.writeFileSync(file, b);
}

const median = (a) => { const v = [...a].filter((x) => x > 0).sort((p, q) => p - q); return v.length ? v[v.length >> 1] : 0; };

const SR = 48000; // what decodeAudioData gives in Chrome
const clips = {};
for (const v of ['male', 'female']) {
  const t0 = Date.now();
  clips[v] = S.analyze(decode(path.join(ROOT, `sounds/swear-${v}.wav`), SR), SR);
  console.log(`${v} recording: ${clips[v].dur.toFixed(2)} s, ${Math.round(clips[v].f0)} Hz, ${clips[v].marks.length} marks, analysed in ${Date.now() - t0} ms`);
}

const swears = JSON.parse(fs.readFileSync(path.join(ROOT, 'media', video, 'swears.json'), 'utf8')).filter((w) => !w.overlap);
const src = path.join(ROOT, 'media', `${video}.flac`);
const out = path.join(ROOT, 'voice-demos', 'swear-shaped', video);
if (save) fs.mkdirSync(out, { recursive: true });

let ok = 0;
let worst = 0;
for (const w of swears) {
  const a = w.soundStart ?? w.start;
  const b = w.soundEnd ?? w.end;
  const said = decode(src, 16000, a, b - a);
  const saidF0 = median(S.track(said, 16000).f0);
  const voice = saidF0 && saidF0 < 160 ? 'male' : 'female';
  const before = decode(src, 16000, Math.max(0, a - 2.5), Math.min(2.4, a));
  const r = S.shape(clips[voice], said, 16000, b - a, before);
  const outL = S.loudness(r.samples, SR);
  const loudOk = r.info.loudness.target == null || Math.abs(outL - r.info.loudness.target) < 1.5;
  const gotF0 = median(S.track(r.samples, SR).f0);
  const lenOk = Math.abs(r.samples.length / SR - Math.min(b - a, clips[voice].dur * 2)) < 0.02;
  const pitchOk = !saidF0 || (gotF0 && Math.abs(Math.log2(gotF0 / saidF0)) < 0.25); // within a minor third
  ok += lenOk && pitchOk && loudOk;
  worst = Math.max(worst, r.info.ms);
  console.log(`${a.toFixed(2)} ${w.swear.padEnd(9)} said ${String(Math.round(saidF0)).padStart(3)} Hz -> ${voice.padEnd(6)} shaped ${String(Math.round(gotF0)).padStart(3)} Hz, ${(r.samples.length / SR).toFixed(2)} s (asked ${(b - a).toFixed(2)}), ${r.info.ms} ms, loudness ${outL.toFixed(1)} (target ${r.info.loudness.target}, swear ${r.info.loudness.said}, before ${r.info.loudness.before}) ${lenOk && pitchOk && loudOk ? 'ok' : 'CHECK'}`);
  if (save) {
    const tag = a.toFixed(2);
    wav(path.join(out, `${tag}-said.wav`), said, 16000);
    wav(path.join(out, `${tag}-plain.wav`), clips[voice].x, SR);
    wav(path.join(out, `${tag}-shaped.wav`), r.samples, SR);
  }
}
console.log(`\n${ok} of ${swears.length} shaped to the speaker's pitch and length; slowest ${worst} ms`);
if (save) console.log(`listening samples in ${path.relative(ROOT, out)}/`);
process.exit(ok === swears.length ? 0 : 1);
