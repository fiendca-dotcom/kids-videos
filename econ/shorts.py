"""Choose three ~30-second Shorts from the finished full video.

The model reads the timed script and picks self-contained stretches of consecutive lines that open with a hook;
the code checks each pick (length 24-38 s, no overlap, the on-screen hook adds no number that isn't spoken) and
falls back to its own scoring if the model's picks don't pass. Writes shorts.json and adds the Shorts' titles to
metadata.md.

    python econ/shorts.py --out out/econ [--count 3]
"""
import argparse
import os
import re

from common import load, save
from llm import ask_json
from script import nums

MIN_S, MAX_S, TARGET = 24.0, 38.0, 30.0


def span_secs(lines, i, j, fps):
    return (lines[j]["end"] - lines[i]["start"]) / fps + 0.5


def valid(lines, picks, fps):
    out, used = [], set()
    for p in picks:
        try:
            i, j = int(p["start"]), int(p["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0 <= i <= j < len(lines)):
            continue
        d = span_secs(lines, i, j, fps)
        # trim or extend by a line to get into range
        while d > MAX_S and j > i:
            j -= 1
            d = span_secs(lines, i, j, fps)
        while d < MIN_S and j + 1 < len(lines):
            j += 1
            d = span_secs(lines, i, j, fps)
        if not (MIN_S <= d <= MAX_S) or used & set(range(i, j + 1)):
            continue
        hook = re.sub(r"\s+", " ", str(p.get("hook") or "")).strip()[:70]
        spoken = " ".join(l["text"] for l in lines[i: j + 1])
        if not hook or not nums(hook) <= nums(spoken):
            hook = short_hook(lines[i]["text"])
        used |= set(range(i, j + 1))
        out.append({"start": i, "end": j, "seconds": round(d, 1), "hook": hook,
                    "title": str(p.get("title") or hook)[:90]})
    return out


def short_hook(text, n=8):
    first = re.split(r"(?<=[.?!])\s", text.strip())[0]
    ws = first.split()
    return " ".join(ws[:n]) + ("..." if len(ws) > n else "")


def fallback(lines, fps, n, taken):
    cands = []
    for i in range(len(lines)):
        for j in range(i, len(lines)):
            d = span_secs(lines, i, j, fps)
            if d > MAX_S:
                break
            if d < MIN_S:
                continue
            first = lines[i]["text"]
            score = (2 if "?" in first else 0) + (1.5 if nums(first) else 0) \
                + sum(1 for l in lines[i: j + 1] if l["visual"]["type"] != "host") * 0.6 \
                - abs(d - TARGET) * 0.1 - (3 if lines[j]["text"].rstrip().endswith("?") else 0)
            cands.append((score, i, j))
    cands.sort(reverse=True)
    out, used = [], set(taken)
    for score, i, j in cands:
        if len(out) >= n:
            break
        if used & set(range(i, j + 1)):
            continue
        used |= set(range(i, j + 1))
        out.append({"start": i, "end": j, "hook": short_hook(lines[i]["text"]), "title": short_hook(lines[i]["text"], 10)})
    return valid(lines, out, fps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/econ")
    ap.add_argument("--count", type=int, default=3)
    a = ap.parse_args()
    tl = load(os.path.join(a.out, "timeline.json"))
    fps, lines = tl["fps"], tl["lines"]
    rows = [f"{k} ({(l['end'] - l['start']) / fps:.1f}s) {'THEO' if l['who'] == 'A' else 'MIA'}: {l['text']}"
            for k, l in enumerate(lines)]
    picks = []
    try:
        out = ask_json(
            "You cut viral YouTube Shorts from a longer explainer video. A great Short opens on a surprising fact or "
            "question in its first 2 seconds, makes sense with no context, and ends on a payoff, not a question.",
            f"Video: {tl['title']}\n\nTimed lines (index, length, speaker, text):\n" + "\n".join(rows) +
            f"\n\nPick {a.count} non-overlapping stretches of consecutive lines, each {MIN_S:.0f}-{MAX_S:.0f} seconds "
            "long in total (add about 0.35 s per gap between lines). Return JSON {\"shorts\": [{\"start\": first line "
            "index, \"end\": last line index, \"hook\": on-screen hook text under 8 words that only says what the "
            "lines say, \"title\": Short title under 60 characters with #shorts}]}",
            temperature=0.4, key="shorts")
        picks = valid(lines, out.get("shorts") or [], fps)
    except Exception as e:  # the model is optional here
        print("model pick failed:", e)
    if len(picks) < a.count:
        taken = {k for p in picks for k in range(p["start"], p["end"] + 1)}
        picks += fallback(lines, fps, a.count - len(picks), taken)[: a.count - len(picks)]
    picks.sort(key=lambda p: p["start"])
    for p in picks:
        p["t0"] = max(0.0, lines[p["start"]]["start"] / fps - 0.15)
        p["t1"] = lines[p["end"]]["end"] / fps + 0.45
    save(os.path.join(a.out, "shorts.json"), picks)
    with open(os.path.join(a.out, "metadata.md"), "a", encoding="utf-8") as fh:
        fh.write("\n## Shorts\n\n")
        for k, p in enumerate(picks):
            fh.write(f"{k + 1}. {p['title']} ({p['seconds']}s, lines {p['start']}-{p['end']}). "
                     f"Hook on screen: \"{p['hook']}\"\n")
    for p in picks:
        print(f"short {p['seconds']}s lines {p['start']}-{p['end']}: {p['hook']}")


if __name__ == "__main__":
    main()
