// Fails if a stand-in from never.json can be said anywhere, and checks that
// Whisper's pre-censored swears ("f***") get a real stand-in, not a default.
//   node substitutes/check-never.js
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..');
const never = JSON.parse(fs.readFileSync(path.join(__dirname, 'never.json'), 'utf8')).never.map((w) => w.toLowerCase());
let bad = 0;

// Every file a stand-in can come from.
const files = ['settings.js', 'filter.js', 'substitutes/senses.json', 'substitutes/map.json', 'substitutes/fit.js', 'substitutes/sense.js',
  'companion/replace.py', 'companion/editor_audio.py', 'companion/voice_clone.py', 'companion/editor/index.html'];
for (const f of files) {
  const text = fs.readFileSync(path.join(root, f), 'utf8').toLowerCase();
  for (const w of never) {
    if (text.includes(w)) {
      console.log(`BAD ${f} says "${w}"`);
      bad++;
    }
  }
}

// Pre-censored words get the stand-in of the real swear.
require(path.join(root, 'settings.js'));
const F = require(path.join(root, 'filter.js'));
const PF = globalThis.PF;
const compiled = F.compileWordList(PF.DEFAULT_WORDS, PF.DEFAULT_ALLOW);
const cases = [
  [['why', 'f***', 'off'], 'get out'],
  [['f***ing', 'wake', 'up'], 'flipping'],
  [['oh', 'f***'], 'oh fudge'],
  [['f***'], 'fudge'],
  [['holy', 's**t'], 'holy guacamole'],
];
for (const [ws, want] of cases) {
  const words = ws.map((text, i) => ({ text, start: i * 0.4, end: i * 0.4 + 0.3 }));
  const m = F.findMatches(words, compiled)[0];
  const r = m && F.funnyReplacement(words, m, PF.FUNNY_PHRASES, PF.FUNNY_WORDS);
  const got = r ? (r.phrase ? words.filter((w) => w.start < r.start - 0.01).map((w) => w.text).concat(r.say).join(' ') : r.say) : null;
  const ok = got === want || (r && r.say === want);
  if (!ok) bad++;
  console.log(`${ok ? 'ok ' : 'BAD'} "${ws.join(' ')}" -> ${r ? r.say : 'not caught'} (want ${want})`);
}
console.log(bad ? `${bad} failed` : 'all good');
process.exit(bad ? 1 : 0);
