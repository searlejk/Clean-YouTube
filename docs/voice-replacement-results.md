# Voice replacement experiments: OmniVoice and IndexTTS2

What we measured while trying to replace each swear with a clean word in the
speaker's own cloned voice. This was an experiment. The finished extension
only mutes swears or covers them with a soft beep (see
[final-report.md](final-report.md)).

The large model downloads for OmniVoice (~3.3 GB) and IndexTTS2 (~8.6 GB with
its Python environment) were removed from the development Mac on Dec 7, 2026
to free disk space. The code that used them is still in `companion/`
(`voice_clone.py`, `index_tts_worker.py`, `editor_audio.py`,
`make_clean_video.py`). The raw per-video run data is in
[data/voice-replacement/](data/voice-replacement/).

## OmniVoice (k2-fsa, Apache-2.0, ~3.3 GB)

- **What it does:** zero-shot voice cloning. From 3–10 s of the speaker plus
  its transcript, it says a new phrase in their voice, at a set duration.
- **Similarity to the speaker** (WeSpeaker voice fingerprint): 0.47–0.53,
  against 0.07–0.29 for OpenVoice V2, the first model tried.
- **Speed:** 2.4–4.3 s per phrase on the M4 GPU, with a 6 s reference and
  8–16 steps. Plus ~3.3 GB to download and a GPU-heavy process.
- **Live use:** too slow for every swear to be ready in the ~6 s read-ahead
  window, so replacements had to be requested as soon as a swear appeared in
  the transcript (up to 60 s ahead). A seek or a burst of swears could still
  leave some not ready.
- **What the user heard:**
  - On a Joe Rogan clip, OmniVoice sounded close to the speaker.
  - On a Gordon Ramsay compilation, several stand-ins between 0:43 and 1:00
    came out too high-pitched, and "jerk" came out too fast. These were
    caused by one "speaker" that lumped several people together. A
    per-swear voice reference (speech near the swear whose fingerprint
    matches) fixed most of it.
- **Offline editor:** because it was still not quite the speaker's voice, an
  editor (`companion/editor_server.py`) let the user tweak each swear's
  reference, pitch, tone, loudness and timing, and save per-speaker settings.

## IndexTTS2 (own Python environment, ~7.1 GB checkpoints + 1.5 GB env)

- **What it does:** expressive text-to-speech. Used here to re-say the whole
  sentence with the original line's emotion and intonation, then cut the
  stand-in word out of it.
- **Memory:** needs about 12 GB of a 16 GB Mac. It ran in its own process
  with a watchdog that stopped it at 12–13 GB. On long sentences it grew past
  that, and the pipeline fell back to OmniVoice for that swear.
- **Whole-video runs** (`make_clean_video.py --engine index`, M4 Mac, 16 GB):

| Video | Length | Swears | Time making stand-ins | Per swear | Fell back to OmniVoice | Whole pipeline |
|---|---|---|---|---|---|---|
| Gordon Ramsay, Boiling Point (5-min section) | 300 s | 42 | 795 s | 18.9 s | 8 | 23 min |
| "i tested illegal school products…" | 801 s | 10 | 451 s | 45.1 s | 2 | 2 h 20 min |
| Joe Rogan, Roman Emperor Nero | 471 s | 27 | 2,354 s | 87.2 s | 6 | 2 h 38 min |

  Fallbacks were either "not enough free memory to start" (10–11.3 GB free
  of the ~12 GB it needs) or "grew past the 12–13 GB limit".
  The long whole-pipeline times are mostly the offline detection steps
  (voice separation and two-voice separation), not IndexTTS2.

## Why they aren't in the final product

Live filtering has about 6 s between finding a swear and playing it. Neither
model fits that reliably on a 16 GB laptop:
- OmniVoice: ~2.4–4.3 s per phrase, plus a large GPU load.
- IndexTTS2: 19–87 s per swear and ~12 GB of memory.

A later benchmark found much smaller voice-conversion models that do fit:
MeanVC2 (8-bit) at ~33 ms per swear, as close to the speaker by voice
fingerprint as the speaker's own real swears. See
`companion/tests/vc_bench.py` and the project log. For the class project, the
finished extension mutes or soft-beeps, which is simple, fast and reliable.
