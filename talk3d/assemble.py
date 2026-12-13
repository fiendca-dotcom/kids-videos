"""Join Talk 3D frames with the voice track and soft background music into a vertical MP4.

    python talk3d/assemble.py --frames out/talk3d/frames --dialog out/talk3d/dialog.wav --out out/talk3d/talk3d.mp4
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
import studio  # noqa: E402  (the bot's own music generator)

FPS = 25


def read_wav(path):
    with wave.open(path) as w:
        sr = w.getframerate()
        a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    return a, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="out/talk3d/frames")
    ap.add_argument("--dialog", default="out/talk3d/dialog.wav")
    ap.add_argument("--out", default="out/talk3d/talk3d.mp4")
    ap.add_argument("--music", type=float, default=0.12, help="music level under the voices")
    a = ap.parse_args()
    frames = sorted(glob.glob(os.path.join(a.frames, "f*.png")))
    if not frames:
        sys.exit("no frames found")
    nums = [int(os.path.basename(f)[1:5]) for f in frames]
    missing = sorted(set(range(nums[0], nums[-1] + 1)) - set(nums))
    if missing:
        sys.exit(f"missing frames: {missing[:20]}")
    total = len(frames) / FPS
    voice, sr = read_wav(a.dialog)
    assert sr == studio.SR, "dialog sample rate must match the music"
    n = int(total * sr)
    voice = np.pad(voice, (0, max(0, n - len(voice))))[:n]
    music = studio.music(total + 0.5, seed=21)[:n]
    music = music / max(1e-6, np.abs(music).max())
    # duck the music a little under speech
    env = np.convolve(np.abs(voice), np.ones(4410) / 4410, mode="same")
    duck = 1.0 - 0.5 * np.clip(env / (env.max() or 1) * 3, 0, 1)
    mix = voice * 0.95 + music * a.music * duck
    mix = np.clip(mix / max(1e-6, np.abs(mix).max()) * 0.9, -1, 1)
    wav = a.out + ".wav"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((mix * 32767).astype("<i2").tobytes())
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-start_number", str(nums[0]),
                    "-i", os.path.join(a.frames, "f%04d.png"), "-i", wav,
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,fade=t=in:st=0:d=0.3,fade=t=out:st=%.2f:d=0.4" % (total - 0.4),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", a.out], check=True)
    os.remove(wav)
    print("wrote", a.out, f"{total:.1f}s")


if __name__ == "__main__":
    main()
