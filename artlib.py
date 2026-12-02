"""Builds the Nuni picture library with the local model (artgen.py), a little every night, until every subject exists.

Episodes then use these pictures instantly, and the script writer is told which subjects are already illustrated.
    python artlib.py --budget=3000     work for at most 3000 seconds, then stop (the next night continues)

The pictures are made in short-lived worker processes (--max=N pictures each): the big picture model,
the AI cutter and the quality checker together slowly grow the memory of one long process until the
runner starves and GitHub loses it ("The hosted runner lost communication with the server").
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SUBJECTS = [
    # winter & holidays first (season), then farm, then everything else
    "snowman", "snowflake", "penguin", "polar bear", "reindeer", "arctic fox", "mitten", "winter hat", "scarf",
    "sled", "christmas tree", "gift box", "hot cocoa", "gingerbread cookie", "candle", "bell", "ice skates",
    "cow", "calf", "sheep", "lamb", "horse", "donkey", "goat", "duck", "duckling", "chick", "hen", "rooster",
    "dog", "puppy", "cat", "kitten", "rabbit", "frog", "turtle", "snail", "butterfly", "bee", "ladybug",
    "caterpillar", "squirrel", "hedgehog", "mouse", "fox", "deer", "bear", "raccoon", "beaver",
    "elephant", "giraffe", "lion", "tiger", "zebra", "monkey", "hippo", "rhino", "crocodile", "panda", "koala",
    "kangaroo", "camel", "parrot", "flamingo", "peacock", "swan", "toucan", "dinosaur",
    "fish", "whale", "dolphin", "octopus", "crab", "starfish", "seal", "jellyfish", "seahorse", "shark",
    "apple", "banana", "strawberry", "orange", "grapes", "watermelon", "pear", "cherry", "pineapple", "lemon",
    "carrot", "pumpkin", "tomato", "corn", "broccoli", "peas", "mushroom",
    "wooden toy train", "yellow school bus", "red fire truck", "police car", "airplane", "rocket", "sailboat",
    "tractor", "bicycle", "hot air balloon", "helicopter", "submarine", "race car", "dump truck",
    "teddy bear", "ball", "kite", "umbrella", "balloon", "star", "moon", "sun", "cloud", "rainbow",
    "cupcake", "birthday cake", "ice cream cone", "honey pot", "cookie", "pizza", "milk bottle",
    "toothbrush", "soap", "rubber duck", "bed", "book", "crayons", "drum", "guitar", "piano", "trumpet",
    "alarm clock", "key", "shoe", "rain boots", "glasses", "sunflower", "tulip", "tree", "leaf", "acorn",
    "pinecone", "sandcastle", "seashell", "bucket and spade", "flower pot", "watering can", "wheelbarrow",
]
PLACES = [
    "snowy winter forest", "snowy village with little houses", "sunny farm meadow with a red barn",
    "farm pond with water lilies", "vegetable garden", "flower garden", "green forest clearing",
    "sandy beach by the sea", "underwater coral reef", "starry night sky over hills", "jungle with big leaves",
    "autumn forest with orange leaves", "playground in the park", "cozy kitchen", "cozy bedroom",
    "rainbow over green hills", "mountain lake", "desert with cactus", "inside a wooden barn with hay",
    "little town street", "outer space with planets", "savanna with acacia trees",
]


def arg(name, default):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), default)


def supervise(budget, per_worker=3):
    """Run workers one after another until the time is up or a worker has nothing left to make."""
    t0 = time.time()
    env = dict(os.environ, MALLOC_ARENA_MAX="2")
    total = 0
    while True:
        left = budget - (time.time() - t0)
        if left < 600:
            break
        p = subprocess.Popen([sys.executable, __file__, f"--budget={left:.0f}", f"--max={per_worker}", "--worker"],
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = []
        for ln in p.stdout:  # pass the worker's log through live
            sys.stdout.write(ln)
            sys.stdout.flush()
            lines.append(ln)
        code = p.wait()
        # count finished pictures from the per-picture lines: a worker killed for memory never prints its totals
        done = [ln for ln in lines if ln.startswith(("  item '", "  bg '"))]
        made = sum(ln.rstrip().split(": ")[-1].startswith("ok") for ln in done)
        tried = len(done)
        total += made
        if code != 0:
            print(f"worker stopped with code {code}; starting a fresh one", flush=True)
            if tried == 0:  # died before finishing a single picture: do not loop forever
                break
        elif tried == 0:  # nothing left to make tonight
            break
    print(f"Night total: {total} pictures in {time.time() - t0:.0f}s", flush=True)


def main():
    budget = float(arg("budget", 3000))
    if "--worker" not in sys.argv:
        return supervise(budget)
    limit = int(arg("max", 10 ** 6))
    try:  # if memory runs out, the kernel must kill this worker (the supervisor starts a fresh one), not the runner
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass
    tried_file = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "artlib_tried.txt"  # shared by tonight's workers
    tried_before = set(tried_file.read_text().splitlines()) if tried_file.exists() else set()
    import artgen
    import studio
    if not artgen.available():
        print("Local picture generator not installed - nothing to do", flush=True)
        return
    lib = studio.ArtLib(ROOT, "", budget)
    lib.models, lib.poll_on = [], False  # local model only
    t0 = time.time()
    done_v2 = studio.v2_items(lib.dir)
    have = {f.stem for f in (lib.dir / "items").glob("*.webp")}
    todo_i = [s for s in SUBJECTS if studio.slug(s) not in have]
    # pictures cut with the old colour-key cutter carry backdrop patches: remake them (old file stays until replaced)
    redo = [s for s in SUBJECTS if studio.slug(s) in have and studio.slug(s) not in done_v2]
    redo += sorted(st.replace("-", " ") for st in have - done_v2 - {studio.slug(s) for s in SUBJECTS})
    print(f"{len(redo)} old pictures will be remade with the AI cutter", flush=True)
    todo_i = redo + todo_i
    todo_b = [p for p in PLACES if not (lib.dir / "bg" / f"{studio.slug(p)}.jpg").exists()]
    print(f"Library: {len(SUBJECTS) - len(todo_i)}/{len(SUBJECTS)} subjects, "
          f"{len(PLACES) - len(todo_b)}/{len(PLACES)} places", flush=True)
    queue = []
    while todo_i or todo_b:
        for _ in range(4):
            if todo_i:
                queue.append(("item", todo_i.pop(0)))
        if todo_b:
            queue.append(("bg", todo_b.pop(0)))
    queue = [q for q in queue if f"{q[0]}:{q[1]}" not in tried_before]  # each picture at most once a night
    made = tried = 0
    for kind, name in queue:
        if time.time() - t0 > budget - 300 or tried >= limit:
            break
        t1 = time.time()
        r = lib.item(name, exact=True, redo=True) if kind == "item" else lib.background(name, exact=True)
        made += r is not None
        tried += 1
        with open(tried_file, "a") as f:
            f.write(f"{kind}:{name}\n")
        print(f"  {kind} '{name}': {'ok' if r is not None else 'failed'} ({time.time() - t1:.0f}s)", flush=True)
    print(f"Made {made} pictures in {time.time() - t0:.0f}s", flush=True)
    print(f"Tried {tried}", flush=True)


if __name__ == "__main__":
    main()
