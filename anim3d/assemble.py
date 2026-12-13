"""Join the rendered Nuni 3D frames into a vertical MP4 with the bot's own music and a few sound effects.

    python anim3d/assemble.py --frames out/nuni3d --out out/nuni3d_test.mp4
"""
import argparse
import glob
import os
import subprocess
import sys
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import studio  # noqa: E402  (music and sound effects from the 2D renderer)

FPS = 25
HOPS = (140, 165)  # frames where Nuni takes off (see nuni3d.animate)
SPIN = 185
BALL_ROLL = 60
BALL_KICK = 180


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="out/nuni3d")
    ap.add_argument("--out", default="out/nuni3d_test.mp4")
    a = ap.parse_args()
    frames = sorted(glob.glob(os.path.join(a.frames, "f*.png")))
    if not frames:
        sys.exit("no frames found")
    first = int(os.path.basename(frames[0])[1:5])
    total = len(frames) / FPS
    sr = studio.SR
    audio = studio.music(total + 0.5, seed=7)[: int(total * sr)] * 0.9
    for f in HOPS:
        studio._add(audio, (f - first) / FPS, studio.sfx_pop(), 0.8)
    studio._add(audio, (SPIN - first) / FPS, studio.sfx_whoosh(1), 0.6)
    studio._add(audio, (BALL_ROLL - first) / FPS, studio.sfx_whoosh(2), 0.35)
    studio._add(audio, (BALL_KICK - first) / FPS, studio.sfx_pop(), 0.6)
    studio._add(audio, max(0.0, total - 1.6), studio.sfx_tada(), 0.5)
    audio = np.clip(audio / max(1e-6, np.abs(audio).max()) * 0.85, -1, 1)
    wav = a.out + ".wav"
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((audio * 32767).astype("<i2").tobytes())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-start_number", str(first),
                    "-i", os.path.join(a.frames, "f%04d.png"), "-i", wav,
                    "-vf", "fade=t=in:st=0:d=0.4,fade=t=out:st=%.2f:d=0.5" % (total - 0.5),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", a.out], check=True)
    os.remove(wav)
    print("wrote", a.out, f"{total:.1f}s")


if __name__ == "__main__":
    main()
