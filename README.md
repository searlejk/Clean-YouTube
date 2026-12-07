# Clean YouTube (Clean Ears)

**C S 452 final report:** [docs/final-report.md](docs/final-report.md). The finished extension mutes each swear or covers it with a soft beep, live, with no delay.

A Chrome extension that removes profanity from YouTube videos as they play. It
doesn't use YouTube's captions. Instead it reads the audio YouTube has already
downloaded, transcribes it a few seconds ahead with OpenAI's Whisper model, and
covers each swear with a soft beep (or silence) before you hear it, with no
delay. Everything runs on your computer; no audio leaves the browser.

## Demo

https://github.com/user-attachments/assets/3a462462-3297-4888-a792-dd71eb83c35a

15 s with sound: 10:12–10:27 of Polygon's OSHA Unraveled video, with exactly what Clean Ears played over it. The swear at 10:25 is muted and covered by the soft beep, with no delay. (File in the repo: [docs/media/demo-osha-soft-beep.mp4](docs/media/demo-osha-soft-beep.mp4).)

## Install

1. Open `chrome://extensions` in Chrome.
2. Turn on **Developer mode** (top right).
3. Click **Load unpacked** and select this folder (the one containing `manifest.json`).
4. Open or refresh a YouTube video. The first run downloads the speech model
   (about 120 MB for the default Tiny model); after that it loads from cache.

## Settings (toolbar icon)

| Setting | What it does |
|---|---|
| **Bleep / Silence** | Plays a soft tone over caught words (a low, rounded beep that eases in and out, not the sharp TV bleep), or just mutes them. The beep follows the YouTube volume. |
| **Delay → Automatic** | Measures how fast Whisper runs on this computer and holds the video back only as long as needed. Untick to set a fixed delay. |
| **Word cover** | Extra silence before and after each caught word. |
| **Speech model** | Tiny (default, fastest), Base (more accurate, tighter cuts, slower) or Small. |
| **Use the companion app** | On (default): the companion app transcribes when installed, and is started if it isn't running. Off: only the built-in model runs, and the companion isn't started. |
| **Words to filter** | One per line. `*` is a wildcard (`*fuck*`, `shit*`); phrases with spaces work. |
| **Mute until ready** | Keeps the sound off until the model has loaded. |

## How it works

### From audio in to clean audio out

```mermaid
flowchart LR
    A["🎬 YouTube audio"] --> B["Read ahead"]
    B --> C["🤖 Whisper<br/>speech → words"]
    C --> D["🤖 wav2vec2<br/>word timing"]
    D --> E["Swear check"]
    E --> F["🔇 Mute or<br/>🔔 soft beep"]
    F --> G["🎧 Clean audio"]
```

🤖 = AI model, running on your own computer. Without the companion app, Whisper Tiny runs in the browser and the timing step is skipped.

### Under the hood

```
<video> ─► Web Audio ─┬─► DelayNode (delay) ─► mute / bleep ─► speakers
                      └─► capture worklet ─► 16 kHz ─► Whisper (offscreen worker) ─► word timestamps
```

- **Audio** is routed through a Web Audio graph. A delay line holds it back while
  a worklet sends the undelayed audio to Whisper.
- **Video** is hidden behind a canvas that shows frames from the same delay
  ago. Frames are compressed with the hardware video encoder while they wait,
  so the buffer stays at a few MB.
- **Whisper** runs via [transformers.js](https://github.com/huggingface/transformers.js)
  (WebGPU, with a CPU fallback) in an offscreen document's worker, on a sliding
  window of audio, using the `onnx-community/whisper-*.en_timestamped` models.
- **Timing:** Whisper's word timestamps run late by a model-specific amount, so
  each caught word is shifted earlier and padded so no part of it is heard.
- **Seeking and pausing** work from what's on screen rather than from the real
  (ahead) playhead, and the model unloads when nothing has played for a few
  minutes.

## Files

| File | Role |
|---|---|
| `manifest.json` | Manifest V3 |
| `background.js` | Creates the offscreen document; seeds and migrates settings |
| `offscreen.html/js` | Bridges tab connections to the Whisper worker |
| `whisper-worker.js` | Loads Whisper, transcribes with word timestamps, recovers from GPU errors |
| `content.js/css` | Audio delay graph, delayed-video canvas, mute/bleep scheduling, automatic delay, status label |
| `capture-worklet.js` | Taps the audio before the delay |
| `filter.js` | Word-list and wildcard matching |
| `settings.js` | Defaults, word list, model list |
| `popup.html/css/js` | Settings and live status |
| `lib/` | Bundled transformers.js 4.3.1 (Apache-2.0) and ONNX Runtime Web WASM (MIT) |
