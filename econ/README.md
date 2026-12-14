# Then & Now Economics: automatic explainer videos

Makes an English video of at least 8 minutes about a current economic story told through a matching event from
economic history, built around one surprising historical fact and told in a playful, fun way, plus three ~30-second Shorts cut from it. Style: the talk3d look (two simple 3D hosts with round white
heads in a detailed mall atrium) mixed with clean data graphics.

Nothing is published. Each run leaves an artifact `econ-video` with `full.mp4`, `short1-3.mp4`, `sources.md`,
`factcheck.md` and `metadata.md` (title, description with chapters and sources, Shorts titles).

## Steps (workflow `.github/workflows/econ.yml`)

| Step | File | What it does |
|---|---|---|
| Popular now | `trends.py` | Google Trends (US daily searches), Google News business, BBC Business, CNBC, The Guardian, Wikipedia's most-read pages. Free, no keys. |
| Topic + facts | `research.py` | The model groups the trending items into topics with a historical parallel; the code scores them by how many separate sources carry them, skips topics already in `history.json`, then downloads Wikipedia articles, recent news articles and FRED data. Facts are kept only if their quote is really in the source. |
| Script | `script.py` | Two hosts, Theo and Mia, with banter, quiz moments and a cliffhanger at the end of each section; it opens on a vivid historical scene. If the checked script comes out under the target length, extra sections are written from facts not used yet. Every factual line cites fact ids. Checks: numbers must appear in the cited facts (code); each section is checked by the model against its facts, failing lines are rewritten from the facts or dropped; charts and numbers on screen are built from data by code. |
| Voices | `voice.py` | Free Microsoft edge-tts voices with word timings; timeline, chapters. |
| Shorts | `shorts.py` | Three self-contained 20-31 s stretches (aim 28 s) with a hook. |
| 3D | `scene3d.py` | Blender (Cycles, CPU) renders only the host shots, every other frame, split over up to 40 parallel jobs. |
| Graphics + edit | `graphics.py`, `compose.py` | Charts, big numbers, timelines, then-vs-now cards; full video 1920x1080, Shorts 1080x1920 with word-by-word captions. |

## Model for the script

Default: Google's Gemini API, free tier, with a repository secret `GEMINI_API_KEY`
(create the key at aistudio.google.com). Writing calls use the newest Flash models, checking and fact
extraction use Flash-Lite, so one video fits in a day's free quota (late 2026: Flash about 20 requests a day
per model, Flash-Lite about 500). Google may use free-tier prompts to improve its products; the prompts are
public news and data only.

Optional, paid: Claude (`claude-opus-5-5`) through the Anthropic API, used only when both a repository secret
`ANTHROPIC_API_KEY` exists and the variable `ECON_LLM=anthropic` is set. About $0.35 a video.

GitHub Models is a last resort only: in December 2026 it answered every request on this account with a bare "OK".

`run.json` with `"demo": true` skips the model entirely and renders the short hand-written test script in `demo/`.

## Running

- Push to the `econ-history` branch: runs with `run.json` (2 minutes = quick test).
- Actions > Econ history video > Run workflow: choose minutes (8 = full) and optionally a topic.
- Every 3 days at 05:00 UTC (from the `main` branch): a full video of at least 8 minutes. Its topic is added to `history.json` so it is not picked again. Nothing is uploaded to YouTube.
