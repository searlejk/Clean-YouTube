"""Regression check: swears are cut from where their sound starts, not where
the word timing says: the phoneme model (phonemes.py, used for processed
videos) and the energy-only fallback (swearcheck.sound_edges, live). Known cases where the timed
start left the consonant audible. Needs the processed test videos in media/
(skips any that aren't there). Checks 48 kHz (editor/export) and 16 kHz
(live companion).

    companion/.venv/bin/python companion/tests/sound_edges_check.py
"""
import sys
from pathlib import Path

import numpy as np
import soundfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from swearcheck import sound_edges  # noqa: E402

MEDIA = HERE.parent.parent / "media"
# (video, timed start, timed end, first word, the consonant's real start: the
# cut must reach it, the previous word's end: the cut must not go past it)
CASES = [
    ("8nRC7PdNsHg", 270.82, 271.20, "fucking", 270.70, 270.60),  # "no f|ucking clue": "f" starts ~270.69, "no" voiced to ~270.66
    ("8nRC7PdNsHg", 600.03, 600.27, "shit", 599.95, 599.85),  # "give a sh|it": "sh" starts ~599.92
]


def main():
    import librosa

    bad = 0
    from phonemes import PhonemeEdges

    ph = PhonemeEdges.shared()
    for vid, a, b, word, need, floor in CASES:
        f = MEDIA / vid / "vocals.wav"
        if not f.exists():
            print(f"skip {vid} {a}: not processed")
            continue
        t0 = a - 1.2
        x, sr = soundfile.read(str(f), start=int(t0 * 48000), stop=int((b + 1.2) * 48000), dtype="float32")
        x = x.mean(axis=1)
        s, e, info = ph.find(librosa.resample(x, orig_sr=48000, target_sr=16000), t0, word, word, a, b)
        ok = floor <= s <= need and (info["first"] or {}).get("by") == "phonemes"
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {vid} {a:.2f} phonemes: cut starts {s:.3f} (must be {floor:.2f}..{need:.2f}), heard {info['first'].get('sound')}")
        for rate, y in [(48000, x), (16000, librosa.resample(x, orig_sr=48000, target_sr=16000))]:
            s, e = sound_edges(y, rate, t0, a, b)
            ok = s <= need
            bad += not ok
            print(f"{'ok ' if ok else 'BAD'} {vid} {a:.2f} @{rate // 1000} kHz: cut starts {s:.3f} (must be <= {need:.2f})")
    print("all good" if not bad else f"{bad} failed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
