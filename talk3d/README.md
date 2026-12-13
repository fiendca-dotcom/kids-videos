# Talk 3D: simple characters, detailed world

A separate style test for the channel: two simple cartoon kids (round white heads with drawn-on eyes, thin black
stick arms and legs) chat in a detailed 3D shopping mall. Everything is made in code and rendered for free on
GitHub Actions. It does not touch the publishing bot (`bot.py`, `studio.py`, `publish.yml`).

| File | What it does |
|---|---|
| `episode.json` | The cast (looks, voices, positions) and the lines, with an emotion per line and optional close-ups |
| `voice.py` | Speaks the lines with the free edge-tts voices and writes `timeline.json` (timings, mouth movement, shots) |
| `scene.py` | Builds the mall and the characters in Blender and renders the frames (Cycles, CPU) |
| `assemble.py` | Joins the frames, the voices and soft music into a vertical MP4 |

The `Talk 3D test render` workflow runs on every push to the `talk3d-style` branch: voices first, then 20
parallel render jobs, then the video. The finished video is pushed to the `talk3d-preview` branch.

No on-screen text or subtitles. All assets are generated from Blender primitives, so there are no licences to track.

Run locally:
```bash
pip install -r talk3d/requirements.txt          # Python 3.13
python talk3d/voice.py --out out/talk3d          # add --offline to use placeholder babble voices
python talk3d/scene.py --timeline out/talk3d/timeline.json --out out/look --still 40 200 --scale 40
```
