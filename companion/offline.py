"""Process a downloaded video's audio offline, the way the companion does
live, into a folder an editor can work from.

    companion/.venv/bin/python companion/offline.py media/<id>.webm

Writes media/<id>/:
  mix.wav, vocals.wav, background.wav   48 kHz stereo (separated, step 4)
  words.json    every word: text, start, end (aligned, step 5), speaker (step 8)
  swears.json   each swear: its words' span, the pause after, the funny
                stand-in (same logic as the extension), speaker
  voices/speaker<N>.wav + voices.json   clean voice sample per speaker (step 9)
"""
import json, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import soundfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stems as S
from separation import Separator
from diarize import Embedder
from align import Aligner
from voices import VoiceCollector
from stems import resample
from swearcheck import uncensor

SR = 48000
WIN_S, WIN_HOP = 10.0, 5.0  # Whisper windows: length and step (seconds)


def speech_gaps(v16, words, min_gap=1.5, sr=16000):
    """Stretches of at least `min_gap` s with no words where the voice track
    is active for at least 0.8 s (and 30% of the stretch): [(start, end)]."""
    hop = int(0.03 * sr)
    n = len(v16) // hop
    if n == 0:
        return []
    rms = np.sqrt(np.mean(v16[: n * hop].reshape(n, hop) ** 2, axis=1))
    on = rms > max(0.01, 0.15 * float(np.percentile(rms, 95)))  # well above the floor = someone talking
    edges = [0.0] + [t for w in words for t in (w["start"], w["end"])] + [len(v16) / sr]
    out = []
    for a, b in zip(edges[0::2], edges[1::2]):
        if b - a < min_gap:
            continue
        seg = on[int(a / 0.03): int(b / 0.03)]
        voiced = seg.sum() * 0.03
        if voiced >= 0.8 and seg.mean() >= 0.3:
            out.append((a, b))
    return out


def relisten(asr, v16, words, has_swear, al, sr=16000):
    """Transcribe each speech_gaps stretch on its own; adds the words found
    (aligned if a swear is among them). Returns (stretches, words) or None."""
    gaps = speech_gaps(v16, words)
    added = 0
    for a, b in gaps:
        a0, b0 = max(0.0, a - 0.3), min(len(v16) / sr, b + 0.3)
        seg = v16[int(a0 * sr): int(b0 * sr)]
        segs, _ = asr.transcribe(seg, language="en", beam_size=5, word_timestamps=True, condition_on_previous_text=False)
        ws = [{"text": uncensor(w.word), "start": a0 + w.start, "end": a0 + w.end} for s in segs for w in s.words]
        ws = [w for w in ws if a - 0.05 <= (w["start"] + w["end"]) / 2 <= b + 0.05]
        if ws and has_swear(ws):
            ws = al.align(seg, a0, ws)
        words += ws
        added += len(ws)
    words.sort(key=lambda w: w["start"])
    return (len(gaps), added) if gaps else None


SPOT_CHUNK_S = 20.0  # keyword spotting runs on the whole voice track in chunks this long (1 s overlap)
SUSPECT_SCORE = -0.25  # spotter hits Whisper didn't confirm are kept as suspects (review page) from this score up,
SUSPECT_MIN_S = 0.15  # at least this long, and only if the phoneme model hears the word's first and last sounds there
# When Whisper writes a sound-alike instead ("pauses" for "pussies"), the swear
# wins if all three agree: the spotter is this sure, the phoneme model hears its
# first and last sounds, and Whisper's word is spelled like it. Not for words
# under 4 letters ("as" would pass for "ass").
STRONG_SCORE = -0.15
ALIKE = 0.5  # spelling similarity of Whisper's word to the swear (difflib ratio)
# Even with no sound-alike ("places" for "pussies"), a spotter this sure on a
# word of 5+ letters whose first and last sounds the phoneme model hears wins.
SURE_SCORE = -0.1


def sounds_like(ph, v16, h, sr=16000):
    """The phoneme model hears the word's first and last sounds (in that
    order) in the spotted stretch. True when there's no phoneme model."""
    if ph is None:
        return True
    from phonemes import first_sound, last_sound

    word = h["word"].strip("*").split()[-1]
    a0 = max(0.0, h["start"] - 0.3)
    pk = [(t, s) for t, s, _ in ph.peaks(v16[int(a0 * sr): int((h["end"] + 0.3) * sr)], a0) if h["start"] - 0.1 <= t <= h["end"] + 0.1]
    fw, lw = first_sound(word), last_sound(word)
    i = next((k for k, (_, s) in enumerate(pk) if fw is None or s in fw), None)
    return i is not None and (lw is None or any(s in lw for _, s in pk[i + 1:]))


def spot_swears(asr, v16, words, swear_list, word_list, al, ph=None, sr=16000):
    """A second swear detector that doesn't depend on Whisper's transcript:
    the keyword spotter (kws.py) looks for every word-list spelling in
    wav2vec2's letter probabilities across the whole video. Where it hears a
    swear and the transcript has none, Whisper listens again to just that
    stretch (beam 5); if it then writes a swear there, that replaces the
    words it had for the stretch (aligned). Hits Whisper doesn't confirm are
    returned as suspects (shown on the review page, not replaced).
    Returns (confirmed, suspects)."""
    from kws import KeywordSpotter

    spot = KeywordSpotter(al.vocab)
    spot.set_words(word_list)
    total = len(v16) / sr
    hits = []
    for off in np.arange(0, total, SPOT_CHUNK_S - 1.0):
        seg = v16[int(off * sr): int(min(total, off + SPOT_CHUNK_S) * sr)]
        if len(seg) < sr // 2:
            continue
        em = al.emissions(seg)
        hits += spot.find(em, len(seg) / sr / em.shape[0], float(off))
    hits.sort(key=lambda h: -h["score"])
    kept = []
    for h in hits:  # one per stretch (chunks overlap, patterns overlap: "fuck" inside "fucking")
        if not any(h["start"] < k["end"] + 0.1 and k["start"] < h["end"] + 0.1 for k in kept):
            kept.append(h)
    confirmed, suspects = 0, []
    for h in sorted(kept, key=lambda h: h["start"]):
        if any(swear_list.is_swear(w["text"]) and w["start"] < h["end"] + 0.15 and h["start"] - 0.15 < w["end"] for w in words):
            continue  # already in the transcript
        a0, b0 = max(0.0, h["start"] - 1.5), min(total, h["end"] + 1.5)
        seg = v16[int(a0 * sr): int(b0 * sr)]
        segs, _ = asr.transcribe(seg, language="en", beam_size=5, word_timestamps=True, condition_on_previous_text=False)
        ws = [{"text": uncensor(w.word).strip(), "start": a0 + w.start, "end": a0 + w.end} for sg in segs for w in sg.words]
        new = [w for w in ws if swear_list.is_swear(w["text"]) and w["start"] < h["end"] + 0.3 and h["start"] - 0.3 < w["end"]]
        if not new:
            import difflib

            core = h["word"].strip("*").split()[-1]
            # Whisper's words there: from listening again, and from the first pass.
            near = [w for w in ws + words if w["start"] < h["end"] and h["start"] < w["end"]]
            alike = sorted(((difflib.SequenceMatcher(None, re.sub(r"[^a-z]", "", w["text"].lower()), core).ratio(), w) for w in near),
                           key=lambda q: -q[0])
            ok_alike = len(core) >= 4 and h["score"] >= STRONG_SCORE and alike and alike[0][0] >= ALIKE
            ok_sure = len(core) >= 5 and h["score"] >= SURE_SCORE and bool(near)
            if (ok_alike or ok_sure) and sounds_like(ph, v16, h, sr):
                w = alike[0][1] if alike else {"text": "", "start": h["start"], "end": h["end"]}
                words[:] = [x for x in words if not (x["start"] < w["end"] - 0.02 and w["start"] + 0.02 < x["end"])]
                words.append({"text": core, "start": w["start"], "end": w["end"], "spotted": round(h["score"], 3), "heardAs": w["text"]})
                confirmed += 1
                continue
            if h["score"] >= SUSPECT_SCORE and h["end"] - h["start"] >= SUSPECT_MIN_S and sounds_like(ph, v16, h, sr):
                suspects.append({"word": h["word"].strip("*"), "start": h["start"], "end": h["end"], "score": h["score"], "whisper": " ".join(w["text"] for w in ws)})
            continue
        new = al.align(seg, a0, new) if al.usable(seg) else new
        for w in new:  # replaces whatever the transcript had there
            words[:] = [x for x in words if not (x["start"] < w["end"] - 0.02 and w["start"] + 0.02 < x["end"])]
            words.append({"text": w["text"], "start": w["start"], "end": w["end"], "spotted": round(h["score"], 3)})
            confirmed += 1
    words.sort(key=lambda w: w["start"])
    return confirmed, suspects


def main():
    src = Path(sys.argv[1])
    out = src.with_suffix("")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    steps = {}  # step -> seconds (printed at the end)
    mark = [time.time()]

    def step(name):
        now = time.time()
        steps[name] = steps.get(name, 0.0) + now - mark[0]
        mark[0] = now

    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(src), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    mix = np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()
    dur = mix.shape[1] / SR
    print(f"decoded {dur:.0f} s")
    step("decode audio (ffmpeg)")

    # Separation, voice detection and speaker fingerprints (as live).
    S.IDLE_FLUSH_S = 0.0
    store = S.StemStore(Separator("Kim_Vocal_2"), Embedder.shared())
    stream = "offline"
    for i in range(0, mix.shape[1], SR):
        store.add(stream, i / SR, SR, mix[:, i:i + SR])
    while True:
        job, run = store.next_job()
        if not job:
            break
        store.finish(job())
    voc, bg = store.get(stream, 0.0, dur - 0.01)
    step("separate voice/music + speaker fingerprints")
    soundfile.write(out / "mix.wav", mix[:, : voc.shape[1]].T, SR)
    soundfile.write(out / "vocals.wav", voc.T, SR)
    soundfile.write(out / "background.wav", bg.T, SR)
    print(f"separated in {time.time() - t0:.0f} s")
    step("write tracks")

    # Transcribe the separated voice in 10 s windows, align, label speakers.
    from faster_whisper import WhisperModel
    asr = WhisperModel("small.en", device="mps", compute_type="float16")
    al = Aligner()
    step("load Whisper + aligner")
    v16 = resample(voc.mean(axis=0, keepdims=True), int(round(voc.shape[1] * 16000 / SR)))[0]
    # Exact word timings (forced alignment) matter only around swears: where
    # the cut and the stand-in go. Windows with no swear keep Whisper's own
    # timings; that skips ~95% of the aligning (26 s -> ~1.5 s on a 14-min video).
    from swearcheck import SwearList, sound_edges
    word_list = json.loads(subprocess.run(["node", "-e", "require(process.argv[1]); console.log(JSON.stringify(globalThis.PF.DEFAULT_WORDS))", str(HERE.parent / "settings.js")], capture_output=True, text=True).stdout)
    swear_list = SwearList(word_list)
    has_swear = swear_list.any
    t_asr = t_align = 0.0

    words, aligned_windows = [], 0
    total_s = len(v16) / 16000
    # 10 s windows every 5 s; each word is taken from the window where it sits
    # nearest the middle (its centre in the window's middle 5 s). With 9 s hops
    # a word just past a window's 9th second was thrown away there and arrived
    # cut off at the very start of the next window, where Whisper missed it
    # ("look at that ass" at 18.14 s in a Rogan clip, heard fine in one window).
    for off in np.arange(0, total_s, WIN_HOP):
        a, b = int(off * 16000), int(min(len(v16), (off + WIN_S) * 16000))
        seg = v16[a:b]
        if len(seg) < 3200:
            continue
        tt = time.time()
        segs, _ = asr.transcribe(seg, language="en", beam_size=1, word_timestamps=True, condition_on_previous_text=False)
        ws = [{"text": uncensor(w.word), "start": off + w.start, "end": off + w.end} for s in segs for w in s.words]
        t_asr += time.time() - tt
        if has_swear(ws):
            tt = time.time()
            ws = al.align(seg, off, ws)
            t_align += time.time() - tt
            aligned_windows += 1
        lo = -1.0 if off == 0 else off + (WIN_S - WIN_HOP) / 2
        hi = total_s + 1 if off + WIN_HOP >= total_s else off + (WIN_S + WIN_HOP) / 2
        words += [w for w in ws if lo <= (w["start"] + w["end"]) / 2 < hi]
    words.sort(key=lambda w: w["start"])
    # Whisper sometimes returns nothing for a whole window that has speech
    # (Ramsay: 18-27 s, a swear in it, came back empty). Find stretches with
    # no words where the separated voice is clearly active and listen again
    # to just that stretch, with a wider search (beam 5).
    tt = time.time()
    found = relisten(asr, v16, words, has_swear, al)
    t_asr += time.time() - tt
    if found:
        print(f"re-listened to {found[0]} stretches with speech but no words: {found[1]} words recovered")
    steps["transcribe (Whisper)"] = t_asr
    tt = time.time()
    try:
        from phonemes import PhonemeEdges

        ph = PhonemeEdges.shared()
    except Exception as e:
        print(f"phoneme model not available ({e}); swear edges by energy only")
        ph = None
    confirmed, suspects = spot_swears(asr, v16, words, swear_list, word_list, al, ph)
    steps["second swear detector (keyword spotting + Whisper check)"] = time.time() - tt
    (out / "suspects.json").write_text(json.dumps(suspects, indent=1))
    print(f"second detector: {confirmed} swears Whisper had missed, {len(suspects)} suspects left for review")
    # Swears said while someone else talks: split the voices and listen to each (overlap.py).
    tt = time.time()
    try:
        from overlap import OverlapFinder

        added, two = OverlapFinder().find(v16, words, swear_list, asr, al, out / "overlap")
        print(f"overlapping voices: {two} chunks with two people talking, {added} swears only the quieter voice said")
    except Exception as e:
        print(f"overlap check skipped ({type(e).__name__}: {e})")
    steps["overlapping voices (separate + transcribe each)"] = time.time() - tt
    steps["align swear windows (wav2vec2)"] = t_align
    mark[0] = time.time()
    print(f"aligned {aligned_windows} windows with swears (the rest keep Whisper's timings)")
    diar = store.streams[stream]["diar"]
    diar.label_words(words)
    # One voice is often split into several speakers: join those that sound alike.
    from diarize import merge_speakers
    alias, used = merge_speakers(words, voc.mean(axis=0), SR, Embedder.shared())
    if alias:
        diar.alias = alias
        diar.label_words(words)
        print("merged speakers that are the same voice: " + ", ".join(f"{a} -> {b}" for a, b in sorted(alias.items())))
    step("label + merge speakers")
    for w in words:
        w["text"] = w["text"].strip()
        w["start"], w["end"] = round(w["start"], 3), round(w["end"], 3)
        w.pop("aligned", None)
    (out / "words.json").write_text(json.dumps(words, indent=0))
    print(f"transcribed {len(words)} words in {time.time() - t0:.0f} s")

    swears = json.loads(subprocess.run(["node", str(HERE / "tools" / "match.js"), str(out / "words.json")], capture_output=True, check=True, text=True).stdout)
    # Where each swear's sound really starts/ends ("f"/"sh" before the vowel,
    # a final "k"), heard by a phoneme model (phonemes.py): everything that
    # cuts or mutes uses these. Energy only (sound_edges) if it can't load.
    vm = voc.mean(axis=0)
    moved = 0
    for sw in swears:
        if ph is None:
            a, b = sound_edges(vm, SR, 0.0, sw["start"], sw["end"])
            sw["soundBy"] = "energy"
        else:
            inside = [w for w in words if sw["start"] - 0.02 <= (w["start"] + w["end"]) / 2 <= sw["end"] + 0.02] or [{"text": sw["swear"]}]
            w0 = max(0.0, sw["start"] - 1.2)
            x16 = v16[int(w0 * 16000): int((sw["end"] + 1.2) * 16000)]
            ov = next((w["overlap"] for w in inside if w.get("overlap")), None)
            if ov:  # said over someone else: listen to the swearer's own separated voice
                sw["overlap"] = ov
                me, _ = soundfile.read(str(out / ov["me"]), dtype="float32")
                w0 = max(ov["t0"], sw["start"] - 1.2)
                x16 = me[int((w0 - ov["t0"]) * 16000): int((sw["end"] + 1.2 - ov["t0"]) * 16000)]
            a, b, info = ph.find(x16, w0, inside[0]["text"], inside[-1]["text"], sw["start"], sw["end"])
            sw["soundBy"] = {"first": info["first"], "last": info["last"], "heard": info["heard"]}
            if info.get("moved"):  # Whisper had it in the wrong place: move the swear (and its word) to where it's heard
                moved += 1
                sw["movedFrom"] = info["moved"]
                sw["start"], sw["end"] = round(max(a, info["first"].get("peak", a) - 0.05), 3), round(b, 3)
                if len(inside) == 1 and "start" in inside[0]:
                    inside[0]["start"], inside[0]["end"] = sw["start"], sw["end"]
        sw["soundStart"], sw["soundEnd"] = round(a, 3), round(b, 3)
    if moved:
        words.sort(key=lambda w: w["start"])
        (out / "words.json").write_text(json.dumps(words, indent=0))
        print(f"moved {moved} swears to where the phoneme model hears them")
    (out / "swears.json").write_text(json.dumps(swears, indent=1))
    step("find swears + their sound edges")

    vc = VoiceCollector()
    vc.update(store, stream, words, word_list)
    meta = vc.save(store, stream, out / "voices")
    step("pick voice samples")
    over = [sw for sw in swears if sw.get("overlap")]
    if over:  # the label came from the mix (the louder voice): match the swearer's own voice to a speaker
        emb = Embedder.shared()
        refs = {}
        for k in meta:
            f = out / "voices" / f"speaker{k}.wav"
            if f.exists():
                y, ysr = soundfile.read(str(f), dtype="float32", always_2d=True)
                e = emb.embed(resample(y.mean(axis=1)[None], int(round(len(y) * 16000 / ysr)))[0])
                if e is not None:
                    refs[int(k)] = e
        for sw in over:
            me, _ = soundfile.read(str(out / sw["overlap"]["me"]), dtype="float32")
            e = emb.embed(me)
            sims = {k: float(e @ r) for k, r in refs.items()} if e is not None else {}
            best = max(sims, key=sims.get) if sims else None
            sw["overlap"]["speakerSim"] = {str(k): round(v, 3) for k, v in sims.items()}
            if best is not None and sims[best] >= 0.3:
                sw["speaker"] = best
        (out / "swears.json").write_text(json.dumps(swears, indent=1))
    speakers = sorted({w.get("speaker") for w in words if w.get("speaker") is not None})
    print(f"{len(swears)} swears, {len(speakers)} speakers; voice samples: " + ", ".join(f"speaker {k}: {v['seconds']} s" for k, v in meta.items()))
    print(f"done in {time.time() - t0:.0f} s -> {out}")
    total = sum(steps.values())
    for name, sec in sorted(steps.items(), key=lambda kv: -kv[1]):
        print(f"  {sec:7.1f} s  {100 * sec / total:4.0f}%  {name}")
    (out / "timing.json").write_text(json.dumps({"video_seconds": round(dur, 1), "steps": {k: round(v, 2) for k, v in steps.items()}}, indent=1))
    from datetime import datetime, timezone  # count this run in the project's time log (tools/timelog.py)

    iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")  # noqa: E731
    subprocess.run([sys.executable, str(HERE.parent / "tools" / "timelog.py"), "processing", iso(t0), iso(time.time()), f"offline.py {out.name}"], check=False)


if __name__ == "__main__":
    main()
