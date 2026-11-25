// The editor's auto-fit for every swear in a processed video, without the page
// (same substitutes/fit.js + sense map, same length estimate).
//   node companion/tools/autofit.js media/<id> [measured.json] > fits.json
// measured.json: {"<engine>|<speaker>|<word>": seconds} lengths of words
// already made (the editor re-fits with the real length once a word is made).
// Prints [fit or null] in swears.json order (see fit.js for the fields).
const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '..', '..');
const PFSense = require(path.join(root, 'substitutes', 'sense.js'));
const PFFit = require(path.join(root, 'substitutes', 'fit.js'));

const dir = process.argv[2];
const measured = process.argv[3] ? JSON.parse(fs.readFileSync(process.argv[3], 'utf8')) : {};
const engine = process.argv[4] || 'omni';
const read = (f) => JSON.parse(fs.readFileSync(f, 'utf8'));
const S = PFSense.create(read(path.join(root, 'substitutes', 'map.json')), read(path.join(root, 'substitutes', 'senses.json')));
const words = read(path.join(dir, 'words.json')).map((w) => ({ text: w.text, start: w.start, end: w.end }));
const swears = read(path.join(dir, 'swears.json'));

// Same as companion/voice_clone.py estimate_seconds and the editor's naturalSeconds.
function naturalSeconds(text) {
  const ws = text.toLowerCase().match(/[a-z']+/g) || [];
  const syll = ws.reduce((n, w) => n + Math.max(1, (w.match(/[aeiouy]+/g) || []).length), 0);
  return 0.12 + 0.2 * syll;
}
const fits = swears.map((sw) => {
  const lengthOf = (t) => {
    const k = engine + '|' + sw.speaker + '|' + t.toLowerCase().trim();
    return k in measured ? measured[k] : naturalSeconds(t);
  };
  return PFFit.fit(S, words, sw, lengthOf, null);
});
process.stdout.write(JSON.stringify(fits));
