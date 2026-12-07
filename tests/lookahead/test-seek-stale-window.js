// Node test: after a seek, the transcriber doesn't wait for a slow window
// that was asked for at the old position (in the companion such a window can
// wait seconds for the separated voice). The new spot must be transcribed at
// once, and the slow window's words still land when they arrive.
const assert = require('assert');
const path = require('path');
const PcmTimeline = require(path.join(__dirname, '../../lookahead/pcm-timeline.js'));
const WordTimeline = require(path.join(__dirname, '../../lookahead/word-timeline.js'));
const LookaheadTranscriber = require(path.join(__dirname, '../../lookahead/lookahead-transcriber.js'));

const SR = 16000;
const timeline = new PcmTimeline({ keepAhead: 600 });
const words = new WordTimeline();
for (let t = 0; t < 30; t++) timeline.add({ time: t, samples: new Float32Array(SR).fill(0.1) });
for (let t = 300; t < 330; t++) timeline.add({ time: t, samples: new Float32Array(SR).fill(0.1) });

let clock = 0;
const slowMs = 3000;
const asked = [];
const transcribe = (samples, offset) => {
  asked.push({ offset: +offset.toFixed(1), at: Date.now() });
  const ms = offset < 100 && offset > 5 ? slowMs : 30; // windows after the first, at the old spot, are slow
  return new Promise((r) => setTimeout(() => r({ words: [{ text: ' at' + Math.round(offset), start: offset + 1.5, end: offset + 1.8 }] }), ms));
};

const lt = new LookaheadTranscriber({ timeline, words, transcribe, playhead: () => clock, duration: () => 400, idleMs: 10 });
(async () => {
  lt.start();
  await new Promise((r) => setTimeout(r, 300)); // first window done, a slow one in flight
  const seekAt = Date.now();
  clock = 300.06; // seek to an untranscribed spot just after where the decoded audio starts (as YouTube does)
  while (words.coveredUntil(300.06) == null && Date.now() - seekAt < 5000) await new Promise((r) => setTimeout(r, 10));
  const tookMs = Date.now() - seekAt;
  await new Promise((r) => setTimeout(r, slowMs + 200)); // let the slow one land
  lt.stop();
  const lateWordsKept = words.words.some((w) => w.start > 5 && w.start < 100);
  console.log({ newSpotTranscribedAfterMs: tookMs, abandoned: lt.stats.abandoned || 0, lateWordsKept, asked: asked.map((a) => a.offset) });
  assert.ok(tookMs < 500, `new spot took ${tookMs} ms (waited for the stale window)`);
  assert.ok(lateWordsKept, "the stale window's words were lost");
  console.log('seek / stale window test passed');
})();
