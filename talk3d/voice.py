"""Voices and timing for a Talk 3D episode.

Reads an episode file (cast + lines), speaks each line with Microsoft's free edge-tts voices, lays the lines
out one after another, and writes:
  out/talk3d/dialog.wav       the voice track
  out/talk3d/timeline.json    frame timings, per-frame mouth opening for each character, and camera shots

If edge-tts can't be reached, each line gets a soft cartoon 'babble' instead, so the pipeline still runs.

    python talk3d/voice.py --episode talk3d/episode.json --out out/talk3d
"""
import argparse
import asyncio
import json
import os
import subprocess
import wave

import numpy as np

SR = 44100
LEAD, GAP, TAIL = 0.7, 0.32, 1.6  # seconds before the first line, between lines, after the last


def tts(text, voice, rate, pitch, wav):
    import edge_tts
    mp3 = wav + ".mp3"
    asyncio.run(edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(mp3))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3, "-ac", "1", "-ar", str(SR), wav], check=True)
    os.remove(mp3)


def babble(text, base_hz, seed):
    """Wordless sing-song syllables, one per ~2.5 characters of the line."""
    rng = np.random.default_rng(seed)
    n = max(3, int(len(text.replace(" ", "")) / 2.4))
    parts = []
    for i in range(n):
        d = rng.uniform(0.1, 0.17)
        t = np.arange(int(d * SR)) / SR
        f0 = base_hz * 2 ** (rng.uniform(-3, 4) / 12)
        ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.04 * np.sin(2 * np.pi * 6 * t))) / SR
        s = sum(a * np.sin(ph * h) for h, a in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)))
        env = np.sin(np.pi * t / d) ** 0.7
        parts.append(s * env * 0.25)
        if " " in text and rng.random() < 0.25:
            parts.append(np.zeros(int(0.08 * SR)))
    return np.concatenate(parts).astype(np.float32)


def read_wav(path):
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
        if w.getnchannels() == 2:
            a = a.reshape(-1, 2).mean(1)
    return a


def trim(a, thresh=0.01):
    idx = np.nonzero(np.abs(a) > thresh)[0]
    if not len(idx):
        return a
    return a[max(0, idx[0] - int(0.02 * SR)): idx[-1] + int(0.05 * SR)]


def mouth_track(a, fps):
    """Mouth opening 0..1 per video frame from the loudness of the voice."""
    hop = SR / fps
    n = int(np.ceil(len(a) / hop))
    rms = np.array([np.sqrt(np.mean(a[int(i * hop): int((i + 1) * hop)] ** 2) + 1e-12) for i in range(n)])
    if rms.max() <= 0:
        return np.zeros(n)
    ref = np.percentile(rms[rms > rms.max() * 0.05], 85) if np.any(rms > rms.max() * 0.05) else rms.max()
    m = np.clip((rms / ref - 0.12) / 0.88, 0, 1) ** 0.8
    # quick open, slightly slower close, so it reads as talking and not flickering
    out = np.zeros_like(m)
    for i, v in enumerate(m):
        prev = out[i - 1] if i else 0
        out[i] = v if v > prev else prev * 0.55 + v * 0.45
    # break long open stretches into syllables
    for i in range(2, n, 3):
        if out[i] > 0.6 and out[i - 1] > 0.6:
            out[i] *= 0.55
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", default="talk3d/episode.json")
    ap.add_argument("--out", default="out/talk3d")
    ap.add_argument("--offline", action="store_true", help="skip edge-tts and use babble voices")
    a = ap.parse_args()
    with open(a.episode, encoding="utf-8") as fh:
        ep = json.load(fh)
    fps = ep.get("fps", 25)
    os.makedirs(a.out, exist_ok=True)
    cast = ep["cast"]
    clips, engine = [], "edge-tts"
    for i, ln in enumerate(ep["lines"]):
        c = cast[ln["who"]]
        wav = os.path.join(a.out, f"line{i:02d}.wav")
        audio = None
        if not a.offline:
            for attempt in range(3):
                try:
                    tts(ln["text"], c["voice"], c.get("rate", "+0%"), c.get("pitch", "+0Hz"), wav)
                    audio = trim(read_wav(wav))
                    break
                except Exception as e:  # network hiccup or voice service down
                    print("edge-tts failed", attempt + 1, repr(e)[:200], flush=True)
        if audio is None:
            engine = "babble"
            base = 330 if "Hila" in c["voice"] else 270
            audio = babble(ln["text"], base + 10 * (i % 3), seed=i)
        clips.append(audio)
    # lay out the lines
    total = LEAD + sum(len(c) / SR for c in clips) + GAP * (len(clips) - 1) + TAIL
    frames = int(np.ceil(total * fps))
    track = np.zeros(int(frames / fps * SR) + SR, np.float32)
    mouth = {k: [0.0] * frames for k in cast}
    lines, shots = [], [{"start": 0, "kind": "wide"}]
    t = LEAD
    for i, (ln, clip) in enumerate(zip(ep["lines"], clips)):
        s = int(t * SR)
        track[s: s + len(clip)] += clip
        f0 = int(round(t * fps))
        mt = mouth_track(clip, fps)
        for j, v in enumerate(mt):
            if f0 + j < frames:
                mouth[ln["who"]][f0 + j] = round(float(v), 3)
        f1 = f0 + len(mt)
        lines.append({"who": ln["who"], "start": f0, "end": f1, "emotion": ln.get("emotion", "neutral"),
                      "react": ln.get("react"), "text": ln["text"],
                      "look_camera": bool(ln.get("look_camera", ln.get("close_up", False)))})
        if ln.get("close_up"):
            shots.append({"start": max(0, f0 - 6), "kind": "close", "who": ln["who"], "push": 1.0})
        elif shots[-1]["kind"] != "wide":
            shots.append({"start": max(0, f0 - 4), "kind": "wide"})
        t += len(clip) / SR + GAP
    track = track[: int(frames / fps * SR)]
    peak = np.abs(track).max() or 1
    track = track / peak * 0.9
    with wave.open(os.path.join(a.out, "dialog.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((track * 32767).astype("<i2").tobytes())
    tl = {"fps": fps, "frames": frames, "voice_engine": engine, "lines": lines, "mouth": mouth, "shots": shots,
          "cast": {k: {kk: vv for kk, vv in v.items() if kk not in ("voice", "rate", "pitch")} for k, v in cast.items()}}
    if ep.get("end_emotion"):
        tl["end_emotion"] = ep["end_emotion"]
    with open(os.path.join(a.out, "timeline.json"), "w", encoding="utf-8") as fh:
        json.dump(tl, fh, ensure_ascii=False)
    print(f"{len(lines)} lines, {frames} frames ({frames / fps:.1f}s), voices: {engine}")


if __name__ == "__main__":
    main()
