// Word-list matching. Pure functions so they can be unit tested in Node.
(function (root) {
  // Turn a transcribed word like " F***ing," or "Mother-Fucker!" into
  // comparable forms: the joined word plus each hyphen-separated part.
  function normalizeToken(text) {
    const lower = String(text)
      .toLowerCase()
      .replace(/[‘’ʼ`]/g, "'")
      .replace(/'/g, '');
    const parts = lower
      .split(/[-‐-―]+/)
      .map((p) => p.replace(/[^a-z0-9*]/g, ''))
      .filter(Boolean);
    const joined = parts.join('');
    const forms = joined ? [joined] : [];
    if (parts.length > 1) forms.push(...parts);
    return forms;
  }

  // Whisper occasionally writes swears pre-censored, e.g. "f***" or "s**t".
  function looksCensored(form) {
    return /[a-z0-9]/.test(form) && /\*/.test(form);
  }

  // The swear a pre-censored word stands for ("f***" -> "fuck", "f******" ->
  // "fucking"): each * is one letter, first fitting form wins. Same lists as
  // companion/swearcheck.py uncensor(); used to pick the right stand-in.
  const ROOTS = ['motherfuck', 'fuck', 'bullshit', 'shit', 'bitch', 'asshole', 'ass', 'goddamn', 'damn', 'bastard',
    'arsehole', 'arse', 'dickhead', 'dick', 'piss', 'cunt', 'cock', 'crap', 'hell', 'whore', 'slut', 'pussies', 'pussy', 'prick', 'twat', 'wanker'];
  const ENDINGS = ['', 's', 'ing', 'er', 'in', 'ed', 'ers', 'es', 'y', 'ty', 'ting', 'ter', 'ters', 'ted', 'head', 'hole', 'holes'];
  const FORMS = ROOTS.flatMap((r) => ENDINGS.map((e) => r + e));
  function uncensor(form) {
    if (!looksCensored(form)) return form;
    const re = new RegExp('^' + form.split('').map((c) => (c === '*' ? '[a-z]' : c.replace(/[^a-z0-9]/g, '\\$&'))).join('') + '$');
    return FORMS.find((f) => re.test(f)) || form;
  }

  function patternToRegex(pattern) {
    const clean = String(pattern)
      .toLowerCase()
      .replace(/[‘’ʼ`']/g, '')
      .replace(/[^a-z0-9*]/g, '');
    if (!clean.replace(/\*/g, '')) return null;
    const body = clean
      .split('*')
      .map((s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
      .join('[a-z0-9]*');
    return new RegExp('^' + body + '$');
  }

  // Entries with spaces become phrases ("son of a bitch"); everything else is
  // a single-word pattern where * is a wildcard. `allow` (roadmap step 7.4)
  // is compiled the same way: words inside an allowed phrase ("Dick Van
  // Dyke") are never filtered.
  function compileWordList(list, allow) {
    const compiled = compileEntries(list);
    compiled.allow = allow && allow.length ? compileEntries(allow) : null;
    return compiled;
  }

  function compileEntries(list) {
    const singles = [];
    const phrases = [];
    for (const raw of list || []) {
      const entry = String(raw).trim();
      if (!entry || entry.startsWith('#')) continue;
      const pieces = entry.split(/\s+/);
      if (pieces.length === 1) {
        const re = patternToRegex(entry);
        if (re) singles.push({ re, source: entry });
      } else {
        const res = pieces.map(patternToRegex);
        if (res.every(Boolean)) phrases.push({ res, source: entry });
      }
    }
    return { singles, phrases };
  }

  function tokenMatches(forms, re) {
    return forms.some((f) => re.test(f));
  }

  // words: [{ text, start, end, aligned? }] -> [{ start, end, text, rule, aligned }]
  // (`aligned`: every word in the match was placed by forced alignment)
  function findMatches(words, compiled) {
    const out = [];
    const norm = words.map((w) => normalizeToken(w.text));
    const span = (a, b, rule) => ({
      start: words[a].start,
      end: words[b].end,
      text: words.slice(a, b + 1).map((w) => w.text.trim()).join(' '),
      rule,
      aligned: words.slice(a, b + 1).every((w) => w.aligned),
      speaker: words[a].speaker ?? null, // who said it (step 8), from the first word
      speakerConf: Math.min(...words.slice(a, b + 1).map((w) => w.speakerConf ?? 0)),
    });

    for (let i = 0; i < words.length; i++) {
      const forms = norm[i];
      if (!forms.length) continue;
      if (forms.some(looksCensored)) {
        out.push(span(i, i, '(pre-censored)'));
        continue;
      }
      const hit = compiled.singles.find((s) => tokenMatches(forms, s.re));
      if (hit) out.push(span(i, i, hit.source));
    }

    for (const phrase of compiled.phrases) {
      const n = phrase.res.length;
      for (let i = 0; i + n <= words.length; i++) {
        let ok = true;
        for (let k = 0; k < n && ok; k++) ok = tokenMatches(norm[i + k], phrase.res[k]);
        if (ok) {
          out.push(span(i, i + n - 1, phrase.source));
        }
      }
    }

    // Drop anything that sits inside an allowed phrase.
    const allowed = allowedIndices(words, norm, compiled.allow);
    const kept = allowed.size ? out.filter((m) => !rangeAllowed(words, m, allowed)) : out;
    return kept.sort((a, b) => a.start - b.start);
  }

  function allowedIndices(words, norm, allow) {
    const idx = new Set();
    if (!allow) return idx;
    for (let i = 0; i < words.length; i++) if (norm[i].length && allow.singles.some((s) => tokenMatches(norm[i], s.re))) idx.add(i);
    for (const phrase of allow.phrases) {
      const n = phrase.res.length;
      for (let i = 0; i + n <= words.length; i++) {
        let ok = true;
        for (let k = 0; k < n && ok; k++) ok = tokenMatches(norm[i + k], phrase.res[k]);
        if (ok) for (let k = 0; k < n; k++) idx.add(i + k);
      }
    }
    return idx;
  }

  function rangeAllowed(words, m, allowed) {
    for (let i = 0; i < words.length; i++) {
      if (words[i].start >= m.start - 1e-6 && words[i].end <= m.end + 1e-6 && !allowed.has(i)) return false;
    }
    return true;
  }

  // Time spans of allowed phrases in `words`, so hits from other detectors
  // (the swear spotter) can be dropped there too.
  function findAllowed(words, compiled) {
    if (!compiled.allow) return [];
    const norm = words.map((w) => normalizeToken(w.text));
    const idx = [...allowedIndices(words, norm, compiled.allow)].sort((a, b) => a - b);
    return idx.map((i) => ({ start: words[i].start, end: words[i].end }));
  }

  // Replace mode (funny stand-ins): what to say for a caught swear, looking
  // at the words around it. `words` sorted by time, `m` a match from
  // findMatches. Returns { start, end, say } where start/end cover the words
  // being replaced (a phrase can replace a neighbour too: "fuck off" -> "get
  // out"; or keep one: "holy shit" -> "holy guacamole" replaces only "shit").
  const _re = new Map();
  function _pat(p) {
    if (!_re.has(p)) _re.set(p, patternToRegex(p));
    return _re.get(p);
  }
  function funnyReplacement(words, m, phrases, singles) {
    const norm = (w) => normalizeToken(w.text).map(uncensor);
    const i = words.findIndex((w) => Math.abs(w.start - m.start) < 0.02);
    if (i >= 0) {
      for (const [pat, say] of phrases || []) {
        for (let k = 0; k < pat.length; k++) {
          const s0 = i - k;
          if (s0 < 0 || s0 + pat.length > words.length) continue;
          let ok = true;
          for (let j = 0; j < pat.length && ok; j++) ok = norm(words[s0 + j]).some((f) => _pat(pat[j])?.test(f));
          if (!ok || !norm(words[i]).some((f) => _pat(pat[k])?.test(f))) continue;
          const changed = say.map((x, j) => (x === null ? null : j)).filter((j) => j !== null);
          if (!changed.length) continue;
          const a = words[s0 + changed[0]];
          const b = words[s0 + changed[changed.length - 1]];
          // What's replaced must overlap the caught swear (not just a neighbour).
          if (a.start > m.end - 0.01 || b.end < m.start + 0.01) continue;
          return { start: a.start, end: b.end, say: say.filter((x) => x).join(' ').trim(), phrase: pat.join(' ') };
        }
      }
    }
    const text = (m.text || '').toLowerCase();
    const tokens = text.split(/\s+/).flatMap((t) => normalizeToken(t)).map(uncensor);
    for (const [p, say] of singles || []) {
      if (tokens.some((t) => _pat(p)?.test(t))) return { start: m.start, end: m.end, say };
    }
    return { start: m.start, end: m.end, say: 'shoot' };
  }

  root.PFFilter = { normalizeToken, uncensor, patternToRegex, compileWordList, findMatches, findAllowed, funnyReplacement };
  if (typeof module !== 'undefined' && module.exports) module.exports = root.PFFilter;
})(typeof globalThis !== 'undefined' ? globalThis : self);
