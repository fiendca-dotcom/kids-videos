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
# story beats, in frames (see nuni3d.py)
PIP_HOPS = (50, 66, 82)
BALL_ROLL = 52
PIP_NUDGE = 134
NUNI_HOPS = (140, 158)
BALL_FLY = 160
BO_CATCH = 182
CHEER_HOPS = (200, 204, 208, 222, 226, 230)  # Nuni, Pip and Bo jump one after another
NUNI_SPIN = 200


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
    def at(frame, clip, vol):
        if frame >= first:
            studio._add(audio, (frame - first) / FPS, clip, vol)

    for f in PIP_HOPS:
        at(f, studio.sfx_pop(), 0.45)
    at(BALL_ROLL, studio.sfx_whoosh(2), 0.3)
    at(PIP_NUDGE, studio.sfx_pop(), 0.5)
    for f in NUNI_HOPS:
        at(f, studio.sfx_pop(), 0.8)
    at(BALL_FLY, studio.sfx_whoosh(1), 0.55)
    at(BO_CATCH, studio.sfx_pop(), 0.7)
    for f in CHEER_HOPS:
        at(f, studio.sfx_pop(), 0.45)
    at(NUNI_SPIN, studio.sfx_whoosh(3), 0.5)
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
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,fade=t=in:st=0:d=0.4,fade=t=out:st=%.2f:d=0.5" % (total - 0.5),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", a.out], check=True)
    os.remove(wav)
    print("wrote", a.out, f"{total:.1f}s")


if __name__ == "__main__":
    main()
