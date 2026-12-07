# Clean YouTube: Final Report

C S 452 Final Project. Repo: <https://github.com/searlejk/Clean-YouTube>

## Project summary

Clean YouTube (the "Clean Ears" Chrome extension) removes swearing from any YouTube video while you watch it. It needs no captions and runs entirely on your own computer. It reads the audio YouTube has already downloaded, transcribes it seconds ahead of the playhead with a local Whisper model, and **mutes each swear or covers it with a soft beep** before you hear it. The video plays with no added delay.

**The finished, working project is the mute / soft-beep extension.** I also built and measured a much heavier experiment: replacing each swear with a clean word in the speaker's own cloned voice. Those parts live in `companion/` and are described under "What I learned", but they aren't part of the final product. The measurements are saved in [voice-replacement-results.md](voice-replacement-results.md). The popup offers only **Bleep** (a soft tone) and **Silence**.

## Demo

https://github.com/user-attachments/assets/3a462462-3297-4888-a792-dd71eb83c35a

**[▶ demo-osha-soft-beep.mp4](media/demo-osha-soft-beep.mp4)** (15 s, with sound; only the video itself is shown). This is a clip from Polygon's "Smash Bros. owes millions of dollars in OSHA violations | Unraveled" (10:12–10:27) with exactly what Clean Ears played over it.
- The swear at 10:25 is muted and covered by the soft beep, at the exact mute window the extension scheduled live (10:24.91–10:25.60, set up 5.9 s ahead, with no delay).
- The label is the extension's on-video counter. Its count started at 1 because of an earlier swear at 10:00.
- The file was rendered from that logged window with the same tone and fades as the extension, because test playback in the browser is kept silent.

## Diagrams

### How it works while you watch

```mermaid
flowchart LR
    YT["YouTube player<br/>(downloads audio 20–100 s ahead)"] -->|"MSE tap: buffered Opus audio"| DEC["Decode to 16 kHz<br/>(WebCodecs)"]
    DEC --> TL["PCM timeline<br/>(audio by video time)"]
    TL -->|"window at / after the playhead"| ASR{"Speech to text"}
    ASR -->|"in the browser"| TINY["Whisper Tiny<br/>(transformers.js, WebGPU)"]
    ASR -->|"optional companion app"| SMALL["Whisper small.en + wav2vec2 word timing<br/>(Python, Mac GPU)"]
    TINY --> WORDS["Word timeline<br/>+ transcript cache"]
    SMALL --> WORDS
    WORDS --> MATCH["Word list + allow list<br/>(wildcards, phrases)"]
    MATCH -->|"each swear, ~6 s ahead"| SCHED["Mute window<br/>(clock-synced to the video)"]
    SCHED --> OUT["🔇 Silence or 🔔 soft beep<br/>exactly over the word"]
    YT -->|"audio + picture, no delay"| OUT
```

### Jumping around a video

```mermaid
sequenceDiagram
    participant V as Viewer
    participant P as YouTube player
    participant E as Extension
    participant W as Whisper
    V->>P: click the progress bar
    P->>E: seek (new spot not transcribed)
    E->>P: hold playback (like buffering)
    E-->>W: drop the stale request for the old spot
    E->>W: transcribe the window at the new playhead now
    W->>E: words (no waiting for voice separation)
    E->>P: play, no delay, mutes scheduled ahead
```

### Data the project reads and writes

```mermaid
erDiagram
    SETTINGS ||--o{ WORD_PATTERN : "words to filter"
    SETTINGS ||--o{ ALLOW_PHRASE : "never filter"
    VIDEO ||--o{ TRANSCRIPT_WORD : "cached transcript"
    VIDEO ||--o{ CAUGHT_WORD : "recently caught"
    STATS ||--|| SETTINGS : "lifetime words blocked"
    MISS_REPORT }o--|| VIDEO : "swears that got through"
    SETTINGS {
        bool enabled
        string mode "bleep or silence"
        float bleepVolume
        string model "tiny.en ..."
        bool useCompanion
    }
    TRANSCRIPT_WORD {
        string videoId_model PK
        string text
        float start
        float end
    }
    MISS_REPORT {
        string video
        float start
        float end
        string word
        string kind "missed, leftover, false"
    }
```

- **Settings** (`chrome.storage.sync`) are read by every YouTube tab and written by the popup, with versioned migrations.
- **Transcript cache** (`chrome.storage.local`, keyed `videoId:model`, ~25 bytes a word, 8 MB cap with least-recently-watched eviction) means a rewatched video plays with no delay from the first frame.
- **Lifetime stats** count words blocked and days profanity-free.
- **Miss reports** (`training/misses.jsonl`) come from a review page where I mark swears that got through. A check script scores the pipeline against them.

## What I learned

1. **Flow diagrams are super useful** for planning out how different models will interact with each other.
2. **The best tools are sometimes way too bulky** for the job you need completed.
3. **It's important to take laws and regulations into consideration** for projects, so that you don't create something that isn't allowed to be published at all.

## Does the project integrate with AI?

Yes. AI is the core of the product, and **all of it runs locally**: no cloud calls, no audio uploaded, and no LLM anywhere in the pipeline.

- **Speech recognition:** OpenAI's Whisper. Tiny runs inside Chrome (transformers.js on WebGPU, with a CPU fallback). The optional companion app runs small.en on the Mac's GPU.
- **Word alignment:** a wav2vec2 model (ONNX) times each word precisely so the mute fits the swear.
- **Also built and measured** (used in the experiments and the offline pipeline): a keyword spotter for swears Whisper mishears, speaker fingerprints (WeSpeaker), voice/music separation, a phoneme model for word edges, and voice-conversion models (OpenVoice, MeanVC2) for the cloned-voice experiment.

The final product uses the speech model and the word list to decide what to mute; the decision itself is plain code.

## How I used AI to build it

I built the project with **Claude Code** (an AI coding agent) as a pair programmer, while I directed, tested and decided.

- **Writing and changing code:** the extension, the Python companion app, the offline pipeline, the editor and the test harnesses.
- **Testing on real YouTube:** it drove Chrome through the Claude in Chrome extension with the sound routed to a silent output, so tests never played audio aloud. It measured delay, how far ahead the transcript ran, and whether each mute landed in time.
- **Research and benchmarks:** finding small voice and speech models, checking their licenses and sizes, and asking before any download. It then built controlled benchmarks to compare them.
- **Bookkeeping:** a time tracker (`tools/timelog.py`) that counts its working time, model processing and my time, plus the project log and the `TESTING.md` checklist of things only a human can judge by ear.

My part: choosing the goals, watching and listening to the results, reporting each swear that got through (with timestamps), deciding what to keep, and setting rules: never play test audio aloud, local models only, quality first, and ask before downloads.

## Why this project is interesting to me

I like watching YouTube, but a lot of good content (cooking, podcasts, gaming, history) is full of swearing. The usual fixes are captions-based filters that miss words and cut late, or not watching at all. I wanted something that works on any video with no setup, sounds natural, and keeps everything on my own computer. It was also a chance to dig into real-time audio, speech recognition and running AI models locally, all of which I'd like to keep working with.

## Running it

1. `chrome://extensions` → Developer mode → **Load unpacked** → select this folder (or `Clean-Ears-Extension/`).
2. Open a YouTube video. The first run downloads Whisper Tiny (~120 MB), then caches it.
3. In the toolbar popup, choose **Bleep** (soft tone) or **Silence**. Edit the word list if you like.

Optional: `companion/install.sh` sets up the local companion app, which gives more accurate transcription (Whisper small.en with word alignment).

Project log and hours: [PROJECT_LOG.md](../PROJECT_LOG.md). Initial design: [initial-design.md](initial-design.md).
