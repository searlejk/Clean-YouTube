# Things to test by hand

A running list of checks that need you at the computer. Work through them
whenever is convenient; tick each box and note anything that looks wrong.
Newest items are at the bottom of each section.

**Before you start:** reload Clean Ears at `chrome://extensions` (circular
arrow) and check the version number shown matches the one below.

---

## “Swear” in the speaker's voice, live (extension 1.21.0 + companion)

- [ ] **Listen live.** Popup: “Swear”, *In the speaker's own voice* ticked,
      *Use the companion app* ticked. Each “swear” should sound like the
      person who swore, with no delay. The first swear of a video may still
      be the plain voice (the model loads, ~1.6 s).

## Speaker-voice “swear” (voice conversion benchmark, Nov 30)

Results: `voice-demos/vc-bench/RESULTS.md`. Each folder there has the
converted “swear” for every test swear (named by its time in the video).
- [ ] **Listen: MeanVC2 vs OpenVoice.** Compare
      `voice-demos/vc-bench/meanvc2-int8-2step-1thread/` with
      `openvoice-cpu-fp32/` and the unconverted `voice-demos/swear-shaped/`.
      Does MeanVC2 sound like the speaker? Is 1 step (`…-1step-1thread`)
      clearly worse than 2 or 3?

## “Swear” mode (extension 1.19.0)

- [ ] **Listen.** In the popup pick **“Swear”**, play a video with swearing:
      each swear is replaced by “swear” with no delay, in about the right spot.
- [ ] **Male / female.** (Measured Nov 30: the pitch guess gave the male
      YouTuber in the school-products video the female voice for his 2:56
      swear, because his excited voice is ~180–200 Hz. Set *Male* by hand for
      now.) With *Match the speaker*, a man's swear gets the
      male voice and a woman's the female one (try a video with a woman
      swearing). Then try *Male* and *Female* by hand.
- [ ] **Said like the speaker (1.20.0).** Listen to
      `voice-demos/swear-shaped/h6a_Br9tAKQ/` (`-said` real swear, `-plain`
      stored “swear”, `-shaped` after matching pitch, length and loudness),
      then live on YouTube. Does the shaped one follow how the swear was said,
      and does it sound clean (no buzz or warble)? Measured live: 5–16 ms per
      swear, scheduled ~5.9 s ahead, 0 s delay, no stalls.
- [ ] **Loudness.** “Swear” is about as loud as the speech around it, and
      follows the YouTube volume slider and mute.

## Home page → video → suggested video (measured Nov 30, Tiny only)

Measured muted: from the home page, clicking a video reached no delay 4.5 s
after the click (about 2 s of that is YouTube itself starting the video, then
a ~1 s "reading ahead…" hold at 0:00); clicking a suggested video, 3.6 s.
Never played with a delay. Not yet checked:
- [ ] **A swear in the first seconds** of a video opened from the home page
      is still muted (none came up in the test videos).
- [ ] **The short hold at 0:00 feels like normal YouTube loading**, not a
      stall, when you click a video yourself.

## Companion on/off switch (extension 1.18.0)

- [ ] **Off.** In the popup, untick *Use the companion app*. Play a video:
      the label has no "companion app", and the companion isn't started
      (Activity Monitor shows no `server.py`).
- [ ] **On again.** Tick it: within a few seconds the label shows
      "companion app" again (it starts the companion if needed).

## Swears said over someone else (Nero 2:57 "f***ing slut")

- [ ] **Remade Nero clip.** At 2:57 the "f***ing slut" said under "that dude
      just killed himself" should be replaced while the other person's words
      stay. Note whether the other voice sounds muffled there (it's rebuilt
      from the separated track) and whether the stand-in sounds like the right
      person.

## Review page: report swears that got through

- [ ] **Report a swear.** Run `companion/.venv/bin/python companion/editor_server.py`,
      open http://127.0.0.1:47824/review, pick a video, play it, press M right
      after a swear, drag the red box's left/right edges over it, type what
      was said, Submit. It should appear red on the bar under the video and in
      the list; ✕ twice deletes it.
- [ ] **Finished / Original** switch keeps the same spot in the video.

## Joe Rogan: Roman Emperor Nero (whole 7:51 clip)

- [ ] **Watch `media/WJhCrJ_JLuk/final.mp4`.** Stand-ins are now the shortest
      word for the meaning, and each swear is cut from where the phoneme model
      hears its first sound (the "f", "sh", "d") to its last ("k", "t",
      "ng"). Listen for any leftover start or end of a swear, and for cuts
      that clip the word before or after. 6:27 ("what the f***?", mumbled)
      may still be heard.

## One-command clean video (Gordon Ramsay, Boiling Point 2:40–7:40)

- [ ] **Watch the finished video.** Open
      `media/p1X11aLACso-160-460/final.mp4` and watch it through. Every swear
      should be replaced by a stand-in in the speaker's voice, with no leftover
      "f"/"sh". Note each spot that still swears, sounds robotic, or covers a
      real word (time + what you heard).
- [ ] **Remade with IndexTTS2 + local voice (Nov 25).** At 0:25 the "f***ing"
      Whisper had skipped is now replaced; at 0:27 and 0:34 "arsehole" is
      replaced; 0:43–1:02 stand-ins should sound like Ramsay (not high-pitched),
      with his shouting delivery. Note any that still sound like someone else.
- [ ] **Then tweak in the editor.** Open the project in the editor, fix the
      worst ones and press Export: the new `final.mp4` should have your fixes.
      Running `make_clean_video.py` again keeps your edits (`edits.json`).

## Editor · Blend, merged speakers, export (Smash Bros. OSHA video)

- [ ] **Blend.** Open the OSHA video, 4:30 "no f***ing clue" → "stinking",
      press Regenerate and flip "Blend into the voice around it" on/off.
      Does it sound more like it belongs (pitch, tone, room)? Try the "Match
      pitch & tone" and "Room echo" dials. Comparison clips:
      voice-demos/osha-blend/.
- [ ] **No swear left at the start.** 4:30 "no f***ing clue": no "f" before
      "stinking"; 10:00 no "sh" before "crap".
- [ ] **Generate only on the button.** Moving dials or typing never makes
      anything; every press of Generate makes and plays it (status counts
      the seconds while it works).
- [ ] **Result check.** After Generate the status says "result checked: no
      swear heard ✓", or warns "⚠ Whisper still hears …". Export says
      "checked: no swears heard ✓" or lists the times to fix.
- [ ] **IndexTTS2 doesn't bog the Mac down.** Use "+ IndexTTS2 emotion" on a
      swear: it takes ~35 s each time, the Mac stays usable, and afterwards
      Activity Monitor shows no IndexTTS2 Python process. If it grows past
      12 GB the page says it was stopped instead of the Mac slowing down.
- [ ] **Live mode catches the "f" too.** Play the OSHA video on YouTube in
      Silence mode at 4:30 ("no f***ing clue"): no "f" before the mute.
- [ ] **Clear words.** The status says "Whisper hears “crap” ✓"; if it
      shows ✗, the word came out garbled even after 4 takes.
- [ ] **One narrator.** The swear list shows speaker 1 for every swear
      (it used to split the narrator into 4 speakers).
- [ ] **Export finished video** makes media/<id>/final.mp4 (or final.wav
      when only the audio was downloaded) with every swear replaced.

## Editor · IndexTTS2 emotion, drag to place (Rogan test clips)

- [ ] **Two voice models.** Open http://127.0.0.1:47824, pick "Joe Rogan: I
      SWEAR in front of my KIDS…" or the Joey Diaz rant, pick a swear, and
      switch Voice model between OmniVoice and "OmniVoice + IndexTTS2
      emotion". Compare: does the IndexTTS2 one sound more like the feeling
      of the original line? Try the "Copy the emotion" dial (a little ↔
      fully) and ▶ IndexTTS2 sentence to hear the whole restyled line.
- [ ] **Drag to place.** Drag the green box on the timeline left/right: the
      word is said where you drop it ("At the swear" puts it back).
- [ ] **Speed and time** dials still work with both models.
- [ ] **Auto-fit.** Open each swear: the word, its position and its time are
      already set so it fits in the gap without covering other words (e.g.
      3:48 "what the f***'s going on" → "what is going on"). Press
      Regenerate: once the word is made it's re-fitted to its real length.
      Note any where you'd still move it by hand, and what you did.

## Version 1.17.x · OmniVoice, funny stand-ins, auto-start, editor

- [ ] **Auto-start.** With the companion stopped, play a YouTube video: within
      ~20 s the popup's "Companion app" says Running (it quits again 15 min
      after you stop watching).
- [ ] **Funny stand-ins in Replace mode**: "shit" → poop, "holy shit" → holy
      guacamole, "fuck off" → get out, said in the speaker's voice, made
      ahead of time so none are late.
- [ ] **Editor.** Run `companion/.venv/bin/python companion/editor_server.py`,
      open http://127.0.0.1:47824, pick a swear, press Regenerate, compare
      Original vs Substitute, try the switches (voice reference, pitch, tone
      match, loudness, quality, timing), and Save for the speaker when it
      sounds right. Note which settings make it sound most like the person.

## Version 1.16.2 · Replace mode fixes after the first real test

- [ ] **Companion warning.** Choose Replace with the companion stopped: the
      popup shows "⚠ The companion app isn't running, so Replace works like
      Silence".
- [ ] **Re-test the Gordon Ramsay video** (U4gOr2OfEf4) with the companion
      running: swears are caught (incl. ones missed before), the timing is
      tight, and Gordon's swears become "fudge"/"shoot"/"jerk" in his voice.
      The before/after clips I captured are in `voice-demos/index.html`.

## Version 1.16.0 · Replace mode (rough first pass at steps 11–12)

Start the companion, reload Clean Ears, and in the popup choose **Replace**.

- [ ] **On a YouTube video with swearing** (a talk, vlog or podcast where
      people talk normally for a while before swearing): for the first
      minute or so swears just go quiet with the music still playing (no
      voice sample yet); after that each swear should be replaced by a clean
      word ("shoot", "fudge", "dang"…) in roughly that person's voice.
- [ ] **How does it sound?** Note per video: does the word sound like the
      speaker, is it the right length, is it too loud/quiet, any clicks?
- [ ] **Save examples (optional):** start the companion with
      `CLEAN_EARS_DUMP_PATCHES=~/Desktop/patches companion/start.sh` to save
      a before/after WAV pair for every swear.

## Roadmap step 10.1 · voice cloning, first try (OpenVoice v2)

- [ ] **Listen.** Open `voice-demos/index.html` in a browser (or play the
      WAVs in `voice-demos/<speaker>/`). For each speaker compare the real
      voice with "converted" words: does it sound like that person? Note
      which speakers/words work and which don't.
- [ ] **On a real voice (optional).** After watching a talk with the
      companion running (so it saved voice samples), run
      `companion/.venv/bin/python companion/tests/voice_demo.py --voices ~/Library/Application\ Support/CleanEars/voices/<video ID>`
      and listen to the new folders in `voice-demos/`.

## Version 1.15.0 · roadmap steps 8.2–9 (stable speakers, voice samples)

- [ ] **Same numbers after a reload.** On a two-person video, note who is
      "speaker 1" in the popup, reload the page and play on: same numbers.
- [ ] **Voice samples.** After a few minutes of a talk or podcast with the
      companion running, the popup's status line shows "Voice samples:
      speaker 1 30 s ✓ …". The files are in
      `~/Library/Application Support/CleanEars/voices/<video ID>/`; play a
      `speaker1.wav`: it should be only that person, no swearing, little or
      no music.

## Version 1.14.0 · roadmap step 8.1 (who's speaking)

Re-run `companion/install.sh` once (it downloads the 27 MB speaker model).

- [ ] **Two-person video.** On an interview or podcast with swearing, hover
      caught words in the popup: the tooltip says "said by speaker 1/2", and
      the same person keeps the same number through the video. Note any video
      where it mixes the two up.

## Version 1.13.0 · roadmap steps 6–7 (swear spotter, allow-list)

- [ ] **Never filter.** The popup has a "Never filter" box with names like
      Moby Dick. On a video that says "Moby Dick", it isn't muted; a plain
      "dick" still is.
- [ ] **Who caught it.** Hover a word in the popup's caught list: the
      tooltip says whether Whisper, the swear spotter, or both caught it
      (both shows ✓✓).
- [ ] **Spotter catches more.** With the companion running, swears that
      Whisper mishears are still muted. Note any video where a normal word
      gets muted that shouldn't (a spotter false alarm) and what the word was.

## Version 1.12.0 · roadmap step 5.3 (tighter word cover)

- [ ] **Less cut around swears.** With the companion running, the words
      right before and after a swear are clipped much less than before
      (about 0.16 s extra in total instead of ~0.8 s).
- [ ] **Still the whole word.** No start or end of a swear is audible. If
      one is, raise "Word cover" in the popup a little and note the video.

## Version 1.11.0 · roadmap step 5.2 (exact word timings)

Re-run `companion/install.sh` once first: it downloads the alignment model
(~378 MB).

- [ ] **Whole words muted, nothing extra.** With the companion running, the
      start and end of each swear are silenced (no "s…" or "…t" leaking),
      and neighbouring words aren't clipped more than before.
- [ ] **Compare (optional).** `companion/start.sh --no-align` uses the old
      timing method, so you can hear the difference on the same video.

## Version 1.9.0 · roadmap step 4.4 (background clips for the mixer)

Nothing you can hear changes yet (step 12 will use the clips).

- [ ] **Still filters normally** with the companion running: no delay,
      swears muted, the popup's totals go up.
- [ ] **Voice stem from the start.** In the companion's Terminal, the
      per-minute line *served N windows (…, M from the separated voice)*:
      M should now be nearly all of N, even in the first minute of a video.

## Version 1.8.0 · roadmap step 4.3 (transcribing the separated voice)

- [ ] **Voice stem used.** With the companion running, play a video with
      music under the speech for a minute. The companion's Terminal prints
      *served N windows (… , M from the separated voice)*; M should be most
      of N after the first few seconds.
- [ ] **Swears under music.** On a video where someone swears over loud
      music, the swears are caught (compare with `companion/start.sh
      --asr-input mix` if you want to see the difference).

## Version 1.7.0 · roadmap step 4.2 (voice/music separation)

Start the companion so it saves a sample of what it separates:

```sh
CLEAN_EARS_DUMP_STEMS=~/Desktop/clean-ears-stems companion/start.sh
```

- [ ] **Stems keep up.** Play a YouTube video that has music under the
      speech (a vlog, a trailer) for a minute. The companion's Terminal window
      prints a line like *separated N blocks (… s of audio) in the last 60 s*.
- [ ] **Listen to the stems (optional).** After ~30 s of playback, the folder
      `~/Desktop/clean-ears-stems` has `01-vocals.wav`, `01-background.wav`
      and `01-mix.wav`. The vocals file should be mostly voices, the
      background mostly music and effects.
- [ ] **Nothing else changed.** Filtering, the no-delay label and swear
      muting behave as in 1.6.0.

## Version 1.6.0 · lifetime stats in the popup

- [ ] **Words blocked total.** Open the popup: the first box shows
      *N words blocked*. Play a video with swearing; each swear that's bleeped
      or silenced adds one, and a phrase ("son of a bitch") adds only one.
      The number updates while the popup is open and survives closing Chrome.
- [ ] **Days profanity free.** The box to its right shows *1 day profanity
      free* today and goes up by one each calendar day (it counts from when
      you first loaded 1.6.0).

## Version 1.5.1 · roadmap step 2.3 (companion setup)

Start the companion first (in Terminal, from the project folder):

```sh
companion/start.sh
```

- [ ] **Popup shows the companion.** Open the Clean Ears popup on any page.
      Under "Companion app" it should say *Running · Whisper small on GPU*.
- [ ] **Popup when it's off.** Quit the companion (Ctrl-C in Terminal) and
      reopen the popup. It should say *Not running* with instructions for
      starting it. Start it again; within ~3 s the popup should switch back to
      *Running*.
- [ ] **Normal video, no delay.** Play any video with swearing. The label on
      the video should read *Clean Ears on · no delay · companion app · N
      filtered*, and swears should be fully silenced/bleeped (none of the word
      audible, start or end).
- [ ] **Quit mid-video.** While a video plays, quit the companion. The video
      should keep playing with no pause and no delay; "companion app" drops off
      the label within a few seconds; swears after that point are still
      filtered.
- [ ] **Restart mid-video.** Start the companion again while the video plays;
      "companion app" should come back on the label within ~5 s.
- [ ] **Live stream.** Open any live news stream. Label: *… s delay (live
      stream)*. Speech is being filtered (the popup shows a time per pass —
      it should be about 1 s or less; it was 2.4 s before a fix in 1.5.1).
- [ ] **Less memory with the companion running.** In Chrome's Task Manager
      (⋮ → More tools → Task manager), the "Extension: Clean Ears" offscreen
      entry should stay small while the companion runs (the built-in model
      isn't loaded). After you quit the companion it grows (the built-in model
      loads as the fallback).
- [ ] **Start at login (optional).** `companion/login-item.sh on`, log out and
      back in, open the popup: *Running*. Turn it off again with
      `companion/login-item.sh off` if you don't want it.

## Version 1.3.0 · roadmap step 1.7 (edge cases not seen in automated tests)

- [ ] **Ads.** If an ad plays before or during a video, the filter keeps
      working through it and the video afterwards (label stays sensible).
- [ ] **Protected video.** A paid/rented YouTube film: label should read
      *… s delay (protected video)*.
