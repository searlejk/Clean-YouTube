# Clean YouTube: Initial Design

C S 452 Final Project, Initial Design

## Purpose and goals

Clean YouTube lets you watch any YouTube video without swearing. You don't need captions and you don't have to wait for someone to make a clean cut.

- **Live mode (Chrome extension):** it listens to the video's audio as it plays and mutes or bleeps each swear before you hear it.
- **Replace mode (local companion app + editor):** it swaps each swear for a harmless stand-in spoken **in the speaker's own cloned voice**. For example, "no f\*\*\*ing clue" becomes "no stinking clue". The stand-in is fitted into the gap so it sounds like the person really said it.

```mermaid
flowchart LR
    A["🎬 Original video<br/>“no f***ing clue”"] --> B["🔇 Live mode<br/>“no ▁▁▁ clue”"]
    A --> C["🗣️ Replace mode<br/>“no <b>stinking</b> clue”<br/>(same voice)"]
```

**Goals**

1. Catch every swear, including the start of the word. A leftover "f" or "sh" counts as a miss.
2. Make stand-ins that are hard to notice: same voice, pitch, loudness and room sound, and a word that fits the meaning ("what the f\*\*\*'s going on" → "what is going on").
3. Run entirely on a 16 GB Mac. No cloud and no uploads.
4. Do the fitting deterministically in code, so a human only has to fine-tune.

## Initial ERD

The project stores its data as files and JSON rather than in a SQL database. Each processed video gets its own folder (`media/<videoId>/`). The extension keeps the user's settings in `chrome.storage`.

```mermaid
erDiagram
    USER_SETTINGS ||--o{ SWEAR_PATTERN : "word list"
    USER_SETTINGS ||--o{ ALLOW_PHRASE : "never filter"
    VIDEO ||--|| AUDIO_STEMS : "separated into"
    VIDEO ||--o{ WORD : "transcribed into"
    VIDEO ||--o{ SPEAKER : "has"
    VIDEO ||--|| TIMING : "processing times"
    SPEAKER ||--o{ WORD : "says"
    SPEAKER ||--o{ VOICE_SAMPLE : "clean clips for cloning"
    WORD ||--o| SWEAR : "matches"
    SWEAR_PATTERN ||--o{ SWEAR : "caught by"
    SWEAR }o--|| SENSE : "meaning from nearby words"
    SENSE ||--o{ STAND_IN : "candidate words"
    SWEAR ||--o| EDIT : "user's tweaks"
    EDIT ||--o| GENERATED_TAKE : "cached audio"
    VIDEO ||--o| EXPORT : "final video"

    USER_SETTINGS {
        bool enabled
        string mode "bleep | silence"
        string model "tiny.en ..."
        float cover "extra seconds muted"
        bool lookahead
    }
    SWEAR_PATTERN {
        string glob "e.g. *f*ck*"
    }
    ALLOW_PHRASE {
        string phrase "e.g. Moby Dick"
    }
    VIDEO {
        string id PK "YouTube id"
        float seconds
        string mix_wav
        string video_mp4
    }
    AUDIO_STEMS {
        string vocals_wav "48 kHz"
        string background_wav "music + effects"
    }
    WORD {
        int index PK
        string text
        float start
        float end
        int speaker FK
        float speaker_conf
    }
    SPEAKER {
        int id PK
        float_array fingerprint "WeSpeaker embedding"
        int alias "merged into"
    }
    VOICE_SAMPLE {
        int speaker FK
        float start
        float end
        float score
        float music_ratio
    }
    SWEAR {
        int index PK
        string swear
        string rule FK
        float start "timed"
        float end
        float soundStart "where the sound really starts"
        float soundEnd
        float roomEnd "free time after"
        string say "stand-in"
        string phrase "reworded phrase"
        int speaker FK
    }
    SENSE {
        string id PK "e.g. f.dismay"
        string root
        string meaning
        string_array examples
    }
    STAND_IN {
        string sense FK
        string word "goof + ending = goofing"
    }
    EDIT {
        int swear FK
        string say
        float place "start time"
        float_array span
        float speed
        string engine "omni | index"
        float emo_alpha
        int index_steps
        bool blend_on
        float blend_strength
        float blend_room
    }
    GENERATED_TAKE {
        string hash PK
        string wav
        float seconds
        string heard "Whisper check"
    }
    TIMING {
        string step
        float seconds
    }
    EXPORT {
        string final_wav
        string final_mp4
    }
```

## System design

Shapes are technologies or models, and arrows show how the audio moves. There are two paths: **live** (in the browser while you watch) and **replace** (offline processing, then the editor).

```mermaid
flowchart TD
    YT(["YouTube tab"]) -->|"tab audio (tabCapture)"| EXT["Chrome extension<br/>offscreen page + audio worklet"]
    EXT -->|"no companion running"| TJS["Whisper tiny.en<br/>transformers.js / ONNX in browser"]
    EXT -->|"WebSocket, 16 kHz PCM"| COMP

    subgraph COMP["Python companion (local, localhost)"]
        direction TB
        SEP["Kim_Vocal_2 (ONNX)<br/>voice / music separation"]
        FW["faster-whisper small.en<br/>words + rough times"]
        CHK{"window has a<br/>swear-list word?"}
        AL["wav2vec2-base-960h (ONNX)<br/>exact word times"]
        EDGE["sound_edges<br/>widen to the unvoiced f / s / sh"]
        SEP --> FW --> CHK
        CHK -->|yes| AL --> EDGE
        CHK -->|"no (~90% of audio)"| SKIP["keep Whisper times"]
    end

    TJS --> MATCH
    EDGE --> MATCH
    SKIP --> MATCH
    MATCH["match.js: swear list + allow list"] -->|"mute / bleep times"| YT

    DL(["yt-dlp download"]) --> FF["ffmpeg decode, 48 kHz"]
    FF --> OFF

    subgraph OFF["offline.py (whole video)"]
        direction TB
        S2["Kim_Vocal_2 separation<br/>+ WeSpeaker ResNet34 fingerprints"]
        W2["faster-whisper small.en<br/>10 s windows"]
        A2["wav2vec2: swear windows only"]
        SPK["diarize + merge speakers"]
        FIND["match.js + sense map<br/>find swears, sound edges"]
        VC["VoiceCollector<br/>clean voice clips per speaker"]
        S2 --> W2 --> A2 --> SPK --> FIND --> VC
    end

    OFF -->|"words.json, swears.json,<br/>voices/, stems"| ED

    subgraph ED["Editor (local web page + editor_server.py)"]
        direction TB
        FIT["fit.js: pick stand-in by meaning,<br/>place it, reword phrase"]
        OV["OmniVoice: clone voice<br/>best of 4 takes"]
        WC["faster-whisper check:<br/>did it say the word?"]
        IX["IndexTTS2 (optional, own venv)<br/>match the line's emotion"]
        BL["Blend: pitch (pyin), EQ, loudness,<br/>room echo, room noise, crossfades"]
        RC["Whisper result check:<br/>no swear left?"]
        FIT --> OV --> WC --> IX --> BL --> RC
        WC -.->|skip| BL
    end

    ED -->|"ffmpeg mux"| OUT(["final.mp4 with clean audio"])
```

**Memory rule:** on a 16 GB Mac only one heavy model is loaded at a time. OmniVoice is unloaded before IndexTTS2 starts. IndexTTS2 stops after every use, and a watchdog stops it if it grows past 12 GB.

**Measured on a 14.5 min video:** processing takes about 3.5 min.

| Step | Share of the time |
|---|---|
| Separation | 56% |
| Whisper | 39% |
| Alignment (swear windows only, 26 s → 1.4 s) | about 1% |

Each stand-in takes 3–7 s with OmniVoice, or about 35 s with IndexTTS2.

## Daily goals (Nov 22 – Dec 10)

About 19 hours are logged so far. The target is 30–40.

| Date | Goal |
|---|---|
| Nov 22 | Test Blend and the leftover-"f" fix on the OSHA video; note what still sounds off |
| Nov 23 | Live mode: check the leftover-"f" fix inside YouTube |
| Nov 24 | Break down export timing (43 s for 5 swears) and speed up the slowest part |
| Nov 25 | Whisper check for IndexTTS2 words (same as OmniVoice) |
| Nov 26–27 | Thanksgiving, light day: tidy TESTING.md backlog |
| Nov 28 | Voice library: reuse a speaker's voice across videos |
| Nov 29 | Try a faster separation model or MLX Whisper (separation + Whisper = 95% of the time) |
| Nov 30 | Bring the meaning-based stand-ins into live Replace mode |
| Dec 1 | Clean up background bleed under the stand-in (spectral clean-up) |
| Dec 2 | Run the full pipeline on 3 new videos; record misses and timing |
| Dec 3 | Fix the misses found on Dec 2, in the pipeline rather than one at a time |
| Dec 4 | Editor UX polish: clearer status, fewer clicks per swear |
| Dec 5 | Install and setup docs; one-command start |
| Dec 6–7 | Demo video and presentation slides |
| Dec 8 | Final report draft |
| Dec 9 | Peer reviews and collaboration notes; final fixes |
| Dec 10 | Submit final project and report |

## UX sketch

```mermaid
flowchart LR
    subgraph EDITOR["Editor page"]
        direction TB
        L["Swear list<br/>▸ 270.8 s ‘no ___ clue’<br/>▸ 600.0 s ‘give a ___’"]
        T["Timeline: waveform<br/>[ green box = stand-in, drag to place ]"]
        C["Type stand-in · Voice model: OmniVoice / + IndexTTS2<br/>Speed · Time · Emotion · Blend dials"]
        B["▶ original   ▶ result   [Generate]   [Auto-fit]   [Export video]"]
        L --> T --> C --> B
    end
```
