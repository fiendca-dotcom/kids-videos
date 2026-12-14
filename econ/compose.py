"""Put the full video and its Shorts together.

Full video (1920x1080, 25 fps): rendered 3D host frames (each shown twice), explainer graphics, short crossfades,
a section label at each new chapter, the voices and quiet background music. No subtitles.
Shorts (1080x1920): the chosen stretches, with the 3D shots cropped around the speaker, the graphics redrawn for a
tall screen, a hook line on top and word-by-word captions.

    python econ/compose.py --out out/econ --frames out/econ/frames
"""
import argparse
import bisect
import json
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import graphics as G
from common import load

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import studio  # noqa: E402  (the repo's own music generator)

XF = 6  # crossfade frames
FULL = (1920, 1080)
SHORT = (1080, 1920)
CONTENT = (1080, 1350)
CONTENT_Y = 300


def read_wav(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768, w.getframerate()


def write_wav(path, a, sr):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())


def mix_audio(out, total, music_level):
    voice, sr = read_wav(os.path.join(out, "dialog.wav"))
    n = int(total * sr)
    voice = np.pad(voice, (0, max(0, n - len(voice))))[:n]
    music = studio.music(total + 1.0, seed=37)
    if sr != studio.SR:
        raise SystemExit("sample rates differ")
    music = np.pad(music, (0, max(0, n - len(music))))[:n]
    music = music / max(1e-6, np.abs(music).max())
    env = np.convolve(np.abs(voice), np.ones(4410) / 4410, mode="same")
    duck = 1.0 - 0.6 * np.clip(env / (env.max() or 1) * 3, 0, 1)
    fade = np.minimum(1, np.minimum(np.arange(n) / (sr * 1.5), (n - np.arange(n)) / (sr * 2.5)))
    mix = voice * 0.95 + music * music_level * duck * fade
    mix = mix / max(1e-6, np.abs(mix).max()) * 0.9
    path = os.path.join(out, "mix.wav")
    write_wav(path, mix, sr)
    return path


class Frames:
    """Look up the 3D frame to show at video frame f (rendered frames are every other frame)."""

    def __init__(self, folder, tl):
        self.folder = folder
        self.have = sorted(int(n[1:-4]) for n in os.listdir(folder) if n.startswith("f") and n.endswith(".png"))
        self.last = (None, None)
        self.host = tl["host"]

    def pick(self, f):
        i = bisect.bisect_right(self.have, f) - 1
        if i >= 0 and self.have[i] >= f - 3:
            return self.have[i]
        j = bisect.bisect_left(self.have, f)
        if j < len(self.have) and self.have[j] <= f + 3:
            return self.have[j]
        return self.have[i] if i >= 0 else (self.have[0] if self.have else None)

    def get(self, f):
        r = self.pick(f)
        if r is None:
            return Image.new("RGB", FULL, G.BG)
        if self.last[0] != r:
            im = Image.open(os.path.join(self.folder, f"f{r:04d}.png")).convert("RGB")
            if im.size != FULL:
                im = im.resize(FULL, Image.LANCZOS)
            self.last = (r, im)
        return self.last[1]


class Plan:
    """What each frame shows: ('host', None) or ('gfx', visual), plus when that run started."""

    def __init__(self, tl):
        self.tl = tl
        lines, owner, host = tl["lines"], tl["owner"], tl["host"]
        title = {"type": "title", "text": tl["title"]}
        self.kind, self.vis, self.run_start, self.prev_run = [], [], [], []
        last_key, start, prev = None, 0, None
        for f in range(tl["frames"]):
            if host[f]:
                k, v = "host", None
            elif owner[f] < 0:
                k, v = "gfx", title
            else:
                v = lines[owner[f]]["visual"]
                k = "gfx" if v["type"] != "host" else "host"
                v = v if k == "gfx" else None
            key = (k, json.dumps(v, sort_keys=True) if v else None)
            if key != last_key:
                prev = (last_key, start) if last_key else None
                last_key, start = key, f
                self.cur_obj = v
            self.kind.append(k)
            self.vis.append(self.cur_obj if k == "gfx" else None)
            self.run_start.append(start)
            self.prev_run.append(prev)

    def who(self, f):
        o = self.tl["owner"][f] if f < len(self.tl["owner"]) else -1
        return self.tl["lines"][o]["who"] if o >= 0 else "A"


def section_banner(im, text, t, scale=1.0):
    """Lower-third chapter label sliding in from the left for 3.5 s."""
    if t > 3.5:
        return im
    a = G.ease(t / 0.4) * G.ease((3.5 - t) / 0.4)
    d = ImageDraw.Draw(im)
    W, H = im.size
    f = G.font(int(46 * scale), "Bold")
    tw = G.text_w(d, text, f)
    x = int(-tw - 120 + (tw + 120 + 70 * scale) * a)
    y = int(H - 190 * scale)
    d.rounded_rectangle([x - 30, y - 22, x + tw + 30, y + f.size + 26], radius=16, fill=G.INK)
    d.rectangle([x - 30, y - 22, x - 18, y + f.size + 26], fill=G.RED)
    d.text((x, y), text, font=f, fill=(255, 255, 255))
    return im


def full_frame(f, plan, frames, painter, fps):
    def draw(kind, vis, start, ff):
        if kind == "host":
            return frames.get(ff)
        return painter.draw(vis, (ff - start) / fps, FULL)

    im = draw(plan.kind[f], plan.vis[f], plan.run_start[f], f)
    since = f - plan.run_start[f]
    if since < XF and plan.prev_run[f]:
        (pk, pv), ps = plan.prev_run[f]
        pvis = plan.vis[ps]
        prev = draw(pk, pvis, ps, f if pk == "gfx" else plan.run_start[f] - 1)
        im = Image.blend(prev, im, (since + 1) / (XF + 1))
    return im.copy() if im is not None else Image.new("RGB", FULL, G.BG)


def encode(path, size, fps, audio, gen, total, extra_audio_filter=None):
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(fps), "-i", "-"] + audio + [
        "-vf", f"fade=t=in:st=0:d=0.3,fade=t=out:st={total - 0.4:.2f}:d=0.4",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p"]
    if extra_audio_filter:
        cmd += ["-af", extra_audio_filter]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for im in gen:
        p.stdin.write(im.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit(f"ffmpeg failed for {path}")


# ------------------------------------------------------------------ shorts
def caption_groups(lines, i, j):
    groups = []
    for ln in lines[i: j + 1]:
        cur = []
        for w in ln["words"]:
            cur.append(w)
            if len(cur) >= 3 or w[2].rstrip()[-1:] in ".,?!;:":
                groups.append(cur)
                cur = []
        if cur:
            groups.append(cur)
    return groups


def draw_caption(im, group, t):
    d = ImageDraw.Draw(im)
    f = G.font(84, "Black")
    words = [w[2] for w in group]
    text = " ".join(words)
    while G.text_w(d, text, f) > 980 and f.size > 50:
        f = G.font(int(f.size * 0.9), "Black")
    x = (SHORT[0] - G.text_w(d, text, f)) / 2
    y = CONTENT_Y + CONTENT[1] + 60
    for k, w in enumerate(group):
        active = w[0] <= t < (group[k + 1][0] if k + 1 < len(group) else w[1] + 0.3)
        s = w[2] + (" " if k + 1 < len(group) else "")
        d.text((x, y), w[2], font=f, fill=(255, 214, 10) if active else (255, 255, 255), stroke_width=7,
               stroke_fill=(0, 0, 0))
        x += G.text_w(d, s, f) + (f.size * 0.28 if k + 1 < len(group) else 0)


def short_frames(p, plan, frames, painter, tl, fps):
    lines = tl["lines"]
    groups = caption_groups(lines, p["start"], p["end"])
    starts = [g[0][0] for g in groups]
    f0, f1 = int(round(p["t0"] * fps)), int(round(p["t1"] * fps))
    cx = 0.5
    hook_f = G.font(58 if len(p["hook"]) > 40 else 66, "Black")
    for f in range(f0, f1):
        t = f / fps
        if plan.kind[f] == "host":
            src = frames.get(f)
            shot = [s for s in tl["shots"] if s["start"] <= f][-1]
            who = shot.get("who") or plan.who(f)
            want = 0.5 + (0.13 if shot["kind"] == "close" else 0.05) * (-1 if who == "A" else 1)
            cx += (want - cx) * (0.12 if f > f0 else 1.0)
            cw = int(FULL[1] * CONTENT[0] / CONTENT[1])
            x = int(min(FULL[0] - cw, max(0, cx * FULL[0] - cw / 2)))
            content = src.crop((x, 0, x + cw, FULL[1])).resize(CONTENT, Image.LANCZOS)
        else:
            content = painter.draw(plan.vis[f], (f - plan.run_start[f]) / fps if plan.run_start[f] >= f0 else 3.0,
                                   CONTENT)
        small = content.resize((54, 96)).filter(ImageFilter.GaussianBlur(3))
        im = small.resize(SHORT, Image.BILINEAR)
        im = Image.blend(im, Image.new("RGB", SHORT, (10, 14, 24)), 0.45)
        im.paste(content, (0, CONTENT_Y))
        d = ImageDraw.Draw(im)
        # hook on top, channel name under the content
        d.text((60, 70), "THEN & NOW ECONOMICS", font=G.font(34, "Bold"), fill=(120, 205, 215))
        y = 125
        for ln in G.wrap(d, p["hook"], hook_f, 960)[:3]:
            d.text((60, y), ln, font=hook_f, fill=(255, 255, 255))
            y += 72
        k = bisect.bisect_right(starts, t) - 1
        if 0 <= k < len(groups) and t < groups[k][-1][1] + 0.6:
            draw_caption(im, groups[k], t)
        yield im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/econ")
    ap.add_argument("--frames", default="out/econ/frames")
    ap.add_argument("--music", type=float, default=0.07)
    ap.add_argument("--video-dir", default=None, help="where to write the MP4s (default: --out/video)")
    a = ap.parse_args()
    tl = load(os.path.join(a.out, "timeline.json"))
    res = load(os.path.join(a.out, "research.json"))
    shorts = load(os.path.join(a.out, "shorts.json"), [])
    fps, total = tl["fps"], tl["frames"] / tl["fps"]
    vd = a.video_dir or os.path.join(a.out, "video")
    os.makedirs(vd, exist_ok=True)
    frames = Frames(a.frames, tl)
    missing = [f for f in load(os.path.join(a.out, "render_list.json"), []) if f not in set(frames.have)]
    if missing:
        print(f"warning: {len(missing)} 3D frames missing (e.g. {missing[:8]}); neighbours are used instead")
    painter = G.Painter(res)
    plan = Plan(tl)
    mix = mix_audio(a.out, total, a.music)
    sec_starts = {ln["start"]: ln["section"] for ln in tl["lines"] if ln.get("section_start")}

    def gen_full():
        cur_sec, sec_f = None, 0
        for f in range(tl["frames"]):
            if f in sec_starts and sec_starts[f] != tl["chapters"][0]["title"]:
                cur_sec, sec_f = sec_starts[f], f
            im = full_frame(f, plan, frames, painter, fps)
            if cur_sec:
                im = section_banner(im, cur_sec, (f - sec_f) / fps)
            if f % 500 == 0:
                print(f"full video: frame {f}/{tl['frames']}", flush=True)
            yield im

    full = os.path.join(vd, "full.mp4")
    encode(full, FULL, fps, ["-i", mix], gen_full(), total)
    print("wrote", full, f"{total / 60:.1f} min")
    for k, p in enumerate(shorts):
        path = os.path.join(vd, f"short{k + 1}.mp4")
        d = p["t1"] - p["t0"]
        encode(path, SHORT, fps, ["-ss", f"{p['t0']:.3f}", "-t", f"{d:.3f}", "-i", mix],
               short_frames(p, plan, frames, painter, tl, fps), d,
               extra_audio_filter=f"afade=t=in:st=0:d=0.08,afade=t=out:st={max(0, d - 0.35):.2f}:d=0.35")
        print("wrote", path, f"{d:.1f}s")


if __name__ == "__main__":
    main()
