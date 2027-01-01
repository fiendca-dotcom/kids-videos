"""Speak the script and lay out the video's timeline.

Each line is spoken with a free Microsoft edge-tts voice; word timings come from the voice service (used for the
Shorts' captions). Writes to --out:
  dialog.wav        the voice track
  timeline.json     25 fps timing: lines (with words, visual, section), mouth opening per host, camera shots,
                    which frames show the 3D hosts, and chapters
  metadata.md       YouTube title, description with chapters and sources (for later, publishing is off)

    python econ/voice.py --out out/econ [--offline]
"""
import argparse
import asyncio
import time
import os
import subprocess
import wave

import numpy as np

from common import load, save

SR = 44100
FPS = 25
LEAD, GAP, TAIL = 3.0, 0.35, 2.4  # title card, pause between lines, end
SECTION_PAUSE = 0.5
TTS_TRIES = 8
TTS_WAIT = [10, 20, 40, 60, 120, 180, 300]  # seconds before each new try of the same line (about 12 minutes in all)
VOICES = {"A": ("en-US-AndrewNeural", "+4%"), "B": ("en-US-AvaNeural", "+6%")}


def tts(text, voice, rate, wav):
    import edge_tts
    mp3 = wav + ".mp3"
    words = []

    async def run():
        c = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
        with open(mp3, "wb") as fh:
            async for ch in c.stream():
                if ch["type"] == "audio":
                    fh.write(ch["data"])
                elif ch["type"] == "WordBoundary":
                    words.append([ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7, ch["text"]])

    asyncio.run(run())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3, "-ac", "1", "-ar", str(SR), wav], check=True)
    os.remove(mp3)
    return words


def read_wav(path):
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        if w.getnchannels() == 2:
            a = a.reshape(-1, 2).mean(1)
    return a


def trim(a, thresh=0.01):
    idx = np.nonzero(np.abs(a) > thresh)[0]
    if not len(idx):
        return a, 0.0
    s = max(0, idx[0] - int(0.02 * SR))
    return a[s: idx[-1] + int(0.06 * SR)], s / SR


def babble(text, base_hz, seed):
    rng = np.random.default_rng(seed)
    n = max(3, int(len(text.replace(" ", "")) / 4.2))
    parts = []
    for _ in range(n):
        d = rng.uniform(0.12, 0.2)
        t = np.arange(int(d * SR)) / SR
        f0 = base_hz * 2 ** (rng.uniform(-2, 3) / 12)
        ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.03 * np.sin(2 * np.pi * 5 * t))) / SR
        s = sum(a * np.sin(ph * h) for h, a in ((1, 1.0), (2, 0.5), (3, 0.25)))
        parts.append(s * np.sin(np.pi * t / d) ** 0.7 * 0.25)
        if rng.random() < 0.3:
            parts.append(np.zeros(int(0.07 * SR)))
    return np.concatenate(parts).astype(np.float32)


def even_words(text, dur):
    ws = text.split()
    tot = sum(len(w) + 1 for w in ws) or 1
    out, t = [], 0.0
    for w in ws:
        d = dur * (len(w) + 1) / tot
        out.append([t, t + d * 0.92, w])
        t += d
    return out


def mouth_track(a, fps):
    hop = SR / fps
    n = int(np.ceil(len(a) / hop))
    rms = np.array([np.sqrt(np.mean(a[int(i * hop): int((i + 1) * hop)] ** 2) + 1e-12) for i in range(n)])
    if rms.max() <= 0:
        return np.zeros(n)
    loud = rms > rms.max() * 0.05
    ref = np.percentile(rms[loud], 85) if np.any(loud) else rms.max()
    m = np.clip((rms / ref - 0.12) / 0.88, 0, 1) ** 0.8
    out = np.zeros_like(m)
    for i, v in enumerate(m):
        prev = out[i - 1] if i else 0
        out[i] = v if v > prev else prev * 0.55 + v * 0.45
    for i in range(2, n, 3):
        if out[i] > 0.6 and out[i - 1] > 0.6:
            out[i] *= 0.55
    return out


def fmt_time(s):
    s = int(s)
    return f"{s // 60}:{s % 60:02d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/econ")
    ap.add_argument("--offline", action="store_true", help="no edge-tts: babble voices (for local tests)")
    a = ap.parse_args()
    sc = load(os.path.join(a.out, "script.json"))
    lines_in = []
    for s in sc["sections"]:
        for k, ln in enumerate(s["lines"]):
            lines_in.append(dict(ln, section=s["title"], section_start=(k == 0)))
    clips, engine = [], "edge-tts"
    for i, ln in enumerate(lines_in):
        voice, rate = VOICES[ln["who"]]
        wav = os.path.join(a.out, f"line{i:03d}.wav")
        audio, words = None, None
        if not a.offline:
            for attempt in range(TTS_TRIES):
                if attempt:
                    # the free voice service sometimes drops connections for a few minutes: wait longer each time
                    time.sleep(TTS_WAIT[min(attempt - 1, len(TTS_WAIT) - 1)])
                try:
                    words = tts(ln["text"], voice, rate, wav)
                    audio, off = trim(read_wav(wav))
                    words = [[max(0.0, w0 - off), max(0.0, w1 - off), w] for w0, w1, w in words]
                    os.remove(wav)
                    break
                except Exception as e:
                    print("edge-tts failed", attempt + 1, repr(e)[:200], flush=True)
                    audio = None
        if audio is None:
            if not a.offline:
                raise SystemExit("edge-tts is not reachable; not making a video with placeholder voices")
            engine = "babble"
            audio = babble(ln["text"], 150 if ln["who"] == "A" else 230, i)
            words = None
        if not words:
            words = even_words(ln["text"], len(audio) / SR)
        clips.append((audio, words))

    gaps = [GAP + (SECTION_PAUSE if lines_in[i + 1]["section_start"] else 0) for i in range(len(lines_in) - 1)]
    total = LEAD + sum(len(c[0]) / SR for c in clips) + sum(gaps) + TAIL
    frames = int(np.ceil(total * FPS))
    track = np.zeros(int(frames / FPS * SR) + SR, np.float32)
    mouth = {"A": [0.0] * frames, "B": [0.0] * frames}
    lines, t = [], LEAD
    for i, (ln, (clip, words)) in enumerate(zip(lines_in, clips)):
        s = int(t * SR)
        track[s: s + len(clip)] += clip
        f0 = int(round(t * FPS))
        mt = mouth_track(clip, FPS)
        for j, v in enumerate(mt):
            if f0 + j < frames:
                mouth[ln["who"]][f0 + j] = round(float(v), 3)
        f1 = f0 + len(mt)
        lines.append({"who": ln["who"], "start": f0, "end": f1, "emotion": ln.get("emotion", "neutral"),
                      "text": ln["text"], "facts": ln.get("facts", []), "visual": ln["visual"],
                      "section": ln["section"], "section_start": ln["section_start"],
                      "words": [[round(t + w0, 3), round(t + w1, 3), w] for w0, w1, w in words]})
        t += len(clip) / SR + (gaps[i] if i < len(gaps) else 0)
    # which visual owns each frame: a line owns frames from its start to the next line's start
    owner = [-1] * frames
    for i, ln in enumerate(lines):
        e = lines[i + 1]["start"] if i + 1 < len(lines) else frames
        for f in range(ln["start"], e):
            owner[f] = i
    # hold a graphic through the pause after it, and let the hosts come back with a short lead
    host = [owner[f] >= 0 and lines[owner[f]]["visual"]["type"] == "host" for f in range(frames)]
    host[-int(TAIL * FPS):] = [True] * int(TAIL * FPS)
    # camera shots over host frames: wide to start each stretch, then close-ups on longer lines
    shots, last_kind, n_in_stretch = [{"start": 0, "kind": "wide"}], "wide", 0
    prev_host = False
    for i, ln in enumerate(lines):
        is_host = ln["visual"]["type"] == "host"
        if not is_host:
            prev_host = False
            continue
        if not prev_host:
            n_in_stretch = 0
        dur = (ln["end"] - ln["start"]) / FPS
        if n_in_stretch == 0 or ln["section_start"]:
            kind = "wide"
        elif dur > 3.2 and n_in_stretch % 3 != 2:
            kind = "close"
        else:
            kind = "wide" if last_kind == "close" else "two"
        shot = {"start": max(0, ln["start"] - 3), "kind": kind}
        if kind == "close":
            shot.update(who=ln["who"], push=1.0)
        shots.append(shot)
        last_kind, prev_host = kind, True
        n_in_stretch += 1
    shots.append({"start": frames - int(TAIL * FPS), "kind": "wide"})
    track = track[: int(frames / FPS * SR)]
    track = track / (np.abs(track).max() or 1) * 0.9
    with wave.open(os.path.join(a.out, "dialog.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((track * 32767).astype("<i2").tobytes())
    chapters, seen = [], set()
    for ln in lines:
        if ln["section_start"] and ln["section"] not in seen:
            seen.add(ln["section"])
            chapters.append({"t": 0.0 if not chapters else ln["start"] / FPS, "title": ln["section"]})
    tl = {"fps": FPS, "frames": frames, "voice_engine": engine, "lead": LEAD, "tail": TAIL, "title": sc["title"],
          "lines": lines, "owner": owner, "host": host, "mouth": mouth, "shots": shots, "chapters": chapters,
          "end_emotion": "happy",
          "cast": {"A": {"name": sc["hosts"]["A"]}, "B": {"name": sc["hosts"]["B"]}}}
    save(os.path.join(a.out, "timeline.json"), tl)

    res = load(os.path.join(a.out, "research.json"))
    srcs = {s["id"]: s for s in res["sources"]}
    with open(os.path.join(a.out, "metadata.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# {sc['title']}\n\n## Description\n\n{sc['topic'].get('hook', '')} "
                 f"{sc['topic'].get('why_now', '')}\n\n")
        for c in chapters:
            fh.write(f"{fmt_time(c['t'])} {c['title']}\n")
        fh.write("\nSources:\n")
        for sid in sc["sources_used"]:
            s = srcs[sid]
            fh.write(f"- {s['publisher']}: {s['title']} {s['url']}\n")
        fh.write("\nThis video explains economic history for general education. It is not financial advice.\n")
    n_host = sum(host)
    print(f"{len(lines)} lines, {frames} frames ({frames / FPS / 60:.1f} min), {n_host} frames with the hosts "
          f"({n_host / max(1, frames):.0%}), voices: {engine}")


if __name__ == "__main__":
    main()
