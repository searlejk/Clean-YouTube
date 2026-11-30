"""How many of the swears you reported (training/misses.jsonl) the pipeline
catches now.

    companion/.venv/bin/python companion/tests/misses_check.py [--reprocess]

missed:   caught if a found swear overlaps at least 30% of the reported time
leftover: caught if a found swear's cut (soundStart..soundEnd) covers it all
false:    (replaced but wasn't a swear) right if no found swear overlaps it now
other:    listed only

--reprocess runs offline.py on each video first (current code), so the
numbers show what a change does. It replaces that video's words.json and
swears.json; edits.json (your editor settings) is kept.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MEDIA = ROOT / "media"
MISSES = ROOT / "training" / "misses.jsonl"


def load():
    if not MISSES.exists():
        return []
    return [json.loads(line) for line in MISSES.read_text().splitlines() if line.strip()]


def source(video):
    for ext in (".flac", ".webm", ".m4a", ".mp3", ".wav"):
        if (MEDIA / f"{video}{ext}").exists():
            return MEDIA / f"{video}{ext}"
    return None


def caught(m, swears):
    a, b = float(m["start"]), float(m["end"])
    need = max(0.05, 0.3 * (b - a))
    for sw in swears:
        s0, s1 = sw.get("soundStart", sw["start"]), sw.get("soundEnd", sw["end"])
        if m["kind"] == "leftover":
            if s0 <= a + 0.02 and s1 >= b - 0.02:
                return sw
        elif min(b, s1) - max(a, s0) >= need:
            return sw
    return None


def main():
    misses = load()
    if not misses:
        print("no reported misses yet (training/misses.jsonl)")
        return
    videos = sorted({m["video"] for m in misses})
    if "--reprocess" in sys.argv:
        for v in videos:
            src = source(v)
            if src is None:
                print(f"skip {v}: no downloaded audio in media/")
                continue
            print(f"processing {v} ...", flush=True)
            subprocess.run([sys.executable, str(HERE.parent / "offline.py"), str(src)], check=True, stdout=subprocess.DEVNULL)
    hit = total = 0
    for v in videos:
        f = MEDIA / v / "swears.json"
        if not f.exists():
            print(f"skip {v}: not processed")
            continue
        swears = json.loads(f.read_text())
        for m in sorted((m for m in misses if m["video"] == v), key=lambda m: m["start"]):
            if m["kind"] == "other":
                print(f"     {v} {m['start']:7.2f} {m['word']!r}: (other) {m.get('note', '')}")
                continue
            total += 1
            sw = caught(m, swears)
            if m["kind"] == "false":
                ok = sw is None
                hit += ok
                print(f"{'ok ' if ok else 'BAD'} {v} {m['start']:7.2f}-{m['end']:.2f} {m['word']!r} (not a swear): {'left alone' if ok else 'still replaced as ' + repr(sw['swear'])}")
                continue
            hit += sw is not None
            got = f"caught as {sw['swear']!r} {sw.get('soundStart', sw['start']):.2f}-{sw.get('soundEnd', sw['end']):.2f}" if sw else "NOT caught"
            print(f"{'ok ' if sw else 'MISS'} {v} {m['start']:7.2f}-{m['end']:.2f} {m['word']!r} ({m['kind']}): {got}")
    print(f"\nright on {hit} of {total} reports")
    sys.exit(0 if hit == total else 1)


if __name__ == "__main__":
    main()
