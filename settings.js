// Shared defaults. Loaded by the content script, popup and background worker.
(function (root) {
  const DEFAULT_WORDS = [
    '*fuck*',
    'shit*',
    'bullshit*',
    'horseshit*',
    'bitch*',
    'ass',
    'asses',
    'asshole*',
    'arse',
    'arses',
    'arsehole*',
    'jackass*',
    'dumbass*',
    'bastard*',
    'cunt*',
    'dick',
    'dicks',
    'dickhead*',
    'cock',
    'cocks',
    'cocksucker*',
    'damn*',
    'goddamn*',
    'goddam*',
    'piss',
    'pissed',
    'pissing',
    'whore*',
    'slut*',
    'pussy',
    'pussies',
    'prick*',
    'twat*',
    'wanker*',
    'son of a bitch',
  ];

  // Names and phrases that contain a listed word but aren't swearing.
  const DEFAULT_ALLOW = ['pussy cat', 'pussycat', 'pussy willow', 'Dick Van Dyke', 'Moby Dick', 'Dick Tracy', 'Philip K Dick', 'Dick Cheney', 'cock a doodle doo'];

  // Replace mode: funny stand-ins, said in the speaker's own voice.
  // Single words: first matching pattern wins (lowercase, * = anything).
  const FUNNY_WORDS = [
    ['motherfuck*', 'mother trucker'], ['fucking', 'flipping'], ['fuckin', 'flippin'], ['fucked', 'flipped'],
    ['fucker*', 'fudge nugget'], ['*fuck*', 'fudge'],
    ['bullshit*', 'baloney'], ['horseshit*', 'horse feathers'], ['shitty', 'poopy'], ['shit*', 'poop'],
    ['bitches', 'biscuits'], ['bitch*', 'biscuit'], ['asshole*', 'butthead'], ['arsehole*', 'butthead'], ['arses', 'bums'], ['arse', 'bum'], ['jackass*', 'jackalope'],
    ['dumbass*', 'doofus'], ['asses', 'booties'], ['ass', 'booty'], ['bastard*', 'buttercup'],
    ['goddamn*', 'gosh darn'], ['goddam*', 'gosh darn'], ['damn*', 'dagnabbit'], ['hell', 'heck'],
    ['dickhead*', 'doofus'], ['dick*', 'doofus'], ['cocksucker*', 'rascal'], ['cock*', 'rooster'],
    ['pissed', 'peeved'], ['pissing', 'tinkling'], ['piss', 'tinkle'],
    ['whore*', 'hooligan'], ['slut*', 'hooligan'], ['pussies', 'wimps'], ['pussy', 'wimp'], ['prick*', 'pickle'], ['twat*', 'twit'],
    ['wanker*', 'wally'], ['cunt*', 'numpty'],
  ];
  // Phrases: the words around a swear change what fits. Each word of the
  // pattern pairs with what's said instead; null keeps the speaker's own word.
  const FUNNY_PHRASES = [
    [['holy', 'shit*'], [null, 'guacamole']],
    [['holy', 'fuck*'], [null, 'moly']],
    [['oh', 'shit*'], [null, 'snap']],
    [['oh', 'fuck*'], [null, 'fudge']],
    [['fuck*', 'off'], ['get', 'out']],
    [['fuck', 'you'], ['bite', 'me']],
    [['shut', 'the', 'fuck', 'up'], [null, 'your', 'pie', 'hole']],
    [['what', 'the', 'fuck*'], [null, null, 'fudgesicle']],
    [['what', 'the', 'hell'], [null, null, 'heck']],
    [['son', 'of', 'a', 'bitch'], [null, null, null, 'biscuit']],
    [['piece', 'of', 'shit*'], [null, null, 'junk']],
    [['get', 'the', 'fuck', 'out'], [null, null, 'heck', null]],
    [['mother', 'fucker*'], [null, 'trucker']],
    [['god', 'damn*'], ['gosh', 'darn']],
    [['kick', 'ass'], [null, 'booty']],
    [['my', 'ass'], [null, 'patootie']],
    [['dumb', 'ass'], [null, 'doofus']],
    [['bull', 'shit*'], ['baloney', '']],
  ];

  const MODELS = {
    'tiny.en': {
      id: 'onnx-community/whisper-tiny.en_timestamped',
      label: 'Tiny – fastest, recommended (~120 MB download)',
      timestampLag: { start: 0.85, end: 0.55 }, // seconds its word edges run late (measured)
    },
    'base.en': {
      id: 'onnx-community/whisper-base.en_timestamped',
      label: 'Base – more accurate, slower (~210 MB download)',
      timestampLag: { start: 0.3, end: 0.1 },
    },
    'small.en': {
      id: 'onnx-community/whisper-small.en_timestamped',
      label: 'Small – most accurate, needs a strong GPU (~590 MB)',
      timestampLag: { start: 0.3, end: 0.1 },
    },
  };

  const DEFAULTS = {
    enabled: true,
    mode: 'bleep', // 'bleep' (a soft beep) | 'silence'. ('swear' and 'replace' are experiments, not offered in the popup.)
    swearShape: true, // 'swear' mode: give it the speaker's pitch, length and loudness (lookahead/swear-shaper.js)
    swearClone: true, // 'swear' mode with the companion app: said in the speaker's own voice (MeanVC2)
    swearVoice: 'auto', // 'swear' mode: 'auto' (by the speaker's pitch) | 'male' | 'female'
    words: DEFAULT_WORDS,
    lookahead: true, // read YouTube's downloaded audio ahead of time: no delay when possible
    autoDelay: true, // pick the shortest safe delay for this computer
    delay: 3, // seconds the video and audio are held back when autoDelay is off
    model: 'tiny.en',
    useCompanion: true, // use (and start) the companion app when it's installed; off = only the built-in model
    bleepVolume: 0.2,
    cover: 0.25, // extra seconds muted before and after each caught word
    showBadge: true,
    muteUntilReady: false, // keep the sound off until the model has loaded
    allow: DEFAULT_ALLOW, // phrases never filtered (roadmap step 7.4)
  };

  // Bumped when stored settings need a one-time migration (see background.js).
  // Models the companion app (roadmap step 2.2) may run, with how its word
  // edges are off. Positive = late, negative = early. Measured on 61 words of
  // synthetic speech with exact timings; set so the mute still covers the
  // latest start and earliest end seen.
  const COMPANION_MODELS = {
    'small.en': { label: 'Whisper small', timestampLag: { start: 0.05, end: -0.2 } },
    'base.en': { label: 'Whisper base', timestampLag: { start: -0.1, end: -0.35 } },
    'tiny.en': { label: 'Whisper tiny', timestampLag: { start: 0.25, end: -0.05 } },
  };

  const SETTINGS_VERSION = 6;

  root.PF = { DEFAULTS, DEFAULT_WORDS, DEFAULT_ALLOW, FUNNY_WORDS, FUNNY_PHRASES, MODELS, COMPANION_MODELS, SETTINGS_VERSION };
})(typeof globalThis !== 'undefined' ? globalThis : self);
