"""Split the 3D frames to render into shards for parallel GitHub jobs.

Only frames that show the hosts are rendered, and only every other one ("on twos"); the first frame of each
stretch is always included so cuts land cleanly. Writes frames/shard_NN.json and prints the shard ids as JSON for
the workflow's matrix.

    python econ/plan_frames.py --out out/econ --max-shards 40 --min-per-shard 30
"""
import argparse
import json
import math
import os

from common import load


def render_list(tl):
    host = tl["host"]
    out = []
    for f, h in enumerate(host):
        if not h:
            continue
        if f % 2 == 0 or f == 0 or not host[f - 1]:
            out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/econ")
    ap.add_argument("--max-shards", type=int, default=40)
    ap.add_argument("--min-per-shard", type=int, default=30)
    a = ap.parse_args()
    tl = load(os.path.join(a.out, "timeline.json"))
    frames = render_list(tl)
    n = max(1, min(a.max_shards, math.ceil(len(frames) / a.min_per_shard)))
    d = os.path.join(a.out, "shards")
    os.makedirs(d, exist_ok=True)
    ids = []
    for k in range(n):
        part = frames[k::n]  # interleaved, so every shard gets a fair mix of wide and close shots
        if part:
            with open(os.path.join(d, f"shard_{k:02d}.json"), "w") as fh:
                json.dump(part, fh)
            ids.append(f"{k:02d}")
    with open(os.path.join(a.out, "render_list.json"), "w") as fh:
        json.dump(frames, fh)
    print(json.dumps(ids))
    print(f"{len(frames)} 3D frames to render in {len(ids)} shards (~{len(frames) / len(ids):.0f} each)",
          file=__import__("sys").stderr)


if __name__ == "__main__":
    main()
