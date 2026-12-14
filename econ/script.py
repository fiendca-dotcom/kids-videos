"""Write the two-host script from the checked facts, then check it.

Every line that states a fact must cite fact ids from research.json. Three checks run:
  1. numbers: every number in a line must appear in the facts it cites (done by code);
  2. claims: the model reads each section next to its cited facts and marks lines the facts don't support;
     those lines are rewritten from the facts or dropped;
  3. visuals: charts, stats, timelines and comparisons are rebuilt from data/facts by code, never typed by the model.
Writes script.json, sources.md and factcheck.md.

    python econ/script.py --out out/econ [--minutes 8]
"""
import argparse
import json
import os
import re

import catalog
from common import load, norm, save
from llm import CALLS, ask_json

WPM = 150  # edge-tts English voices speak at about this pace, with the pauses between lines
HOSTS = {"A": "Theo", "B": "Mia"}
EMOTIONS = ["neutral", "happy", "excited", "surprised", "sad", "thinking"]

STYLE = ("You write scripts for 'Then & Now Economics', a fun English YouTube channel. Two animated hosts talk to "
         "each other and to the viewer like two friends who love a good story: THEO (A), curious and a bit of a "
         "skeptic, asks what the viewer is thinking and reacts with honest surprise; MIA (B), quick, warm and "
         "playful, tells the history like a great storyteller, setting the scene so the viewer can picture it. "
         "Make it entertaining: playful banter, light teasing between the hosts, jokes about how strange the real "
         "story is, everyday comparisons, little quiz questions to each other and to the viewer, and a small "
         "cliffhanger at the end of each section. The fun comes from reactions, comparisons and how the story is "
         "told, never from made-up details. Short spoken sentences (under 22 words), plain words, no jargon "
         "without a one-line explanation, no lists read aloud, no stage directions, no emojis. Be accurate and "
         "fair: never invent numbers, dates, names, quotes or causes; use only the facts given and cite their "
         "ids. A comparison, joke or cliffhanger must not state a new fact or number, or claim what happened; a "
         "cliffhanger only asks or teases. A quiz's answer must be a cited fact, and it is revealed right after "
         "the guess. No investment advice and no partisan opinions.")


NUM_RE = re.compile(r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?")


def nums(s):
    out = set()
    for m in NUM_RE.findall(s or ""):
        v = m.lstrip("$").replace(",", "").rstrip(".")
        if not v:
            continue
        out.add(v)
        if "." in v:
            out.add(v.rstrip("0").rstrip("."))
    return out


def fact_nums(fs):
    out = set()
    for f in fs:
        out |= nums(f["text"]) | nums(f.get("quote", ""))
    # "1.4 trillion" in a fact covers "1.4"; years like 1929 also allow "'29"
    return out


def numbers_ok(text, cited):
    n = nums(text)
    if not n:
        return True
    have = fact_nums(cited)
    for v in n:
        if v in have:
            continue
        try:  # allow rounding: 4.47 -> 4.5, 1,234 -> 1,200
            x = float(v)
            if any(_close(x, float(h)) for h in have if re.fullmatch(r"\d+(\.\d+)?", h)):
                continue
        except ValueError:
            pass
        if len(v) == 1 and v in "123456789":  # "one of 2 hosts", "Part 2" style small counts
            continue
        return False
    return True


def _close(x, h):
    if h == 0:
        return x == 0
    if x == h:
        return True
    return abs(x - h) / abs(h) <= 0.03 and len(str(int(x))) == len(str(int(h)))


def fact_table(facts, ids=None, limit=None, width=260):
    rows = [f for f in facts if ids is None or f["id"] in ids]
    if limit:
        rows = rows[:limit]
    return "\n".join(f"{f['id']} [{f['source']}] {f['text'][:width]}" for f in rows)


# ------------------------------------------------------------------ writing
def spread(facts, limit):
    by = {}
    for f in facts:
        by.setdefault(f["source"], []).append(f)
    per = max(4, limit // max(1, len(by)))
    return [f for fs in by.values() for f in fs[:per]][:limit]


def outline(res, minutes):
    n = max(2, round(minutes * 1.1))
    t = res["topic"]
    series = "\n".join(f"- {s['id']}: {s['name']} ({s['rows'][0][0][:4]}-{s['rows'][-1][0][:4]})" for s in res["series"])
    story = t.get("historical_story") or ""
    user = (f"Topic: {t['topic']}\nWhy now: {t.get('why_now', '')}\nHistorical parallel: {t['historical_event']}\n"
            + (f"Story idea (not checked; use it only where the checked facts support it): {story}\n" if story else "")
            + f"Hook question: {t.get('hook', '')}\n\nChecked facts (id [source] text):\n"
            f"{fact_table(spread(res['facts'], 110), width=150)}\n\n"
            f"Data series available for charts:\n{series or '- none'}\n\n"
            f"Plan a fun {minutes:g}-minute video in exactly {n} sections, built around one surprising historical "
            "fact or moment from the checked facts (the centerpiece). Section 1 is a cold open: drop the viewer "
            "into that historical moment as a vivid scene, then jump to today and promise to connect the two. "
            "The middle sections tell the historical story in order, with its odd decisions, colorful details and "
            "the people involved (causes, what happened, who won and who lost, what fixed it), and keep comparing it "
            "with today. One middle section is a playful quiz or 'guess what happened next' moment between the hosts. "
            "Every section except the last ends on a small cliffhanger. The last section says what is the same, "
            "what is different, and what to watch next, then a one-line sign-off asking viewers which strange moment "
            "from history they want next. Return JSON {\"title\": YouTube title under 70 characters, "
            "\"centerpiece\": the fact id of the central historical fact, "
            "\"sections\": [{\"title\": 2-5 words, \"goal\": one sentence, \"fact_ids\": [6-14 fact ids to use]}]}")
    out = ask_json(STYLE, user, temperature=0.6, key="sections")
    secs = [s for s in out.get("sections") or [] if isinstance(s, dict) and s.get("title")][:n]
    if not secs:
        raise SystemExit("the model returned no outline")
    return out.get("title") or t.get("title") or t["topic"], secs


def extra_section(res, title, secs_done, unused):
    """Plan one more section from facts not used yet, to go just before the ending."""
    user = (f"Video: {title}\nHistorical parallel: {res['topic']['historical_event']}\n"
            f"Sections so far: {'; '.join(secs_done)}\n\nFacts not used yet (id [source] text):\n"
            f"{fact_table(unused, width=150)}\n\nThe video is too short. Plan ONE more fun section that fits just "
            "before the final section: more surprising details from the story, a 'did you know' round, or a quiz "
            "between the hosts, using only these facts. Return JSON {\"title\": 2-5 words, \"goal\": one sentence, "
            "\"fact_ids\": [6-14 fact ids from the list]}")
    out = ask_json(STYLE, user, temperature=0.6)
    if not isinstance(out, dict) or not out.get("title"):
        return None
    ids = {f["id"] for f in unused}
    out["fact_ids"] = [f for f in out.get("fact_ids") or [] if f in ids] or [f["id"] for f in unused[:12]]
    return out


VISUAL_HELP = (
    "Each line may carry one visual shown on screen while it is spoken (otherwise the hosts are shown):\n"
    "  {\"type\": \"host\"}\n"
    "  {\"type\": \"chart\", \"series\": a data series id, \"from\": year, \"to\": year, \"highlight\": [years], \"title\": few words}\n"
    "  {\"type\": \"stat\", \"value\": a number copied from a cited fact, e.g. \"25%\" or \"$4.2 trillion\", \"label\": few words}\n"
    "  {\"type\": \"timeline\", \"events\": [{\"year\": year from a cited fact, \"label\": 2-5 words}] (2-5 events)}\n"
    "  {\"type\": \"compare\", \"title\": few words, \"left\": {\"label\": e.g. \"1973\", \"value\": from a fact}, "
    "\"right\": {\"label\": e.g. \"2026\", \"value\": from a fact}}\n"
    "Give about half of the lines a visual other than host, and never the same chart twice in a row.")


def write_section(res, title, sec, i, n, prev_tail, words, said=()):
    said = set(said)
    ids = set(sec.get("fact_ids") or []) - said
    facts = [f for f in res["facts"] if f["id"] in ids] or [f for f in res["facts"] if f["id"] not in said][:12]
    # add the data facts for charts, they are short; skip the ones already said
    extra = [f for f in res["facts"] if f.get("series") and f["id"] not in ids and f["id"] not in said][:10]
    series = "\n".join(f"- {s['id']}: {s['name']} ({s['rows'][0][0][:4]}-{s['rows'][-1][0][:4]})" for s in res["series"])
    user = (f"Video: {title}\nHistorical parallel: {res['topic']['historical_event']}\n"
            f"Section {i + 1} of {n}: {sec['title']} - {sec.get('goal', '')}\n\n"
            f"Facts you may use (id [source] text):\n{fact_table(facts + extra)}\n\n"
            f"Data series for charts:\n{series or '- none'}\n\n"
            + (f"The previous section ended with:\n{prev_tail}\n\n" if prev_tail else "")
            + ("Already said earlier in the video (don't repeat these numbers or facts): "
               + ", ".join(sorted(said, key=lambda x: int(x[1:]))) + "\n\n" if said else "")
            + f"{VISUAL_HELP}\n\nWrite about {words} words of dialogue for this section, alternating A and B "
            "naturally (not strictly). State each fact only once in the section. Every line that states a fact cites its fact ids; a line with no facts may only "
            "react, ask, joke, compare or connect ideas. Keep it playful: banter, honest surprise, a question to the "
            "viewer now and then. "
            + ("Section 1 is the cold open: start inside the historical moment as a vivid scene, spoken straight to "
               "the viewer, then jump to today. " if i == 0 else "")
            + ("This is the last section: end with the sign-off. " if i == n - 1 else
               "Don't sign off yet; end on a small cliffhanger that makes the viewer want the next part. ")
            + "Return JSON {\"lines\": [{\"who\": \"A\" or \"B\", \"text\": spoken words, \"facts\": [ids], "
            "\"emotion\": one of " + "/".join(EMOTIONS) + ", \"visual\": {...}}]}")
    out = ask_json(STYLE, user, temperature=0.6, key="lines")
    lines = []
    for ln in out.get("lines") or []:
        if not isinstance(ln, dict):
            continue
        text = re.sub(r"\s+", " ", str(ln.get("text") or "")).strip().strip('"')
        if not text:
            continue
        who = "B" if str(ln.get("who", "A")).upper().startswith(("B", "M")) else "A"
        lines.append({"who": who, "text": text, "facts": [f for f in ln.get("facts") or [] if isinstance(f, str)],
                      "emotion": ln.get("emotion") if ln.get("emotion") in EMOTIONS else "neutral",
                      "visual": ln.get("visual") if isinstance(ln.get("visual"), dict) else {"type": "host"}})
    return lines


# ------------------------------------------------------------------ checking
def check_section(res, sec_title, lines, fmap):
    """Model check of claims against cited facts. Returns {index: {"ok": bool, "fix": str}}"""
    rows = []
    for k, ln in enumerate(lines):
        cited = [fmap[f] for f in ln["facts"] if f in fmap]
        rows.append(f"LINE {k}: {ln['text']}\n  cited: " +
                    (" | ".join(f"{c['id']}: {c['text'][:220]}" for c in cited) if cited else "none"))
    user = ("Check this video script section line by line. A line PASSES if every factual claim in it (numbers, "
            "dates, names, events, causes, comparisons) is directly supported by its cited facts, or if it makes no "
            "factual claim (a question, reaction or transition). Common knowledge does NOT count: if a claim is not "
            "in the cited facts, the line fails. For a failing line, give a corrected version that keeps the "
            "conversational tone and says only what the cited facts support, or \"\" if nothing can be saved.\n\n"
            f"Section: {sec_title}\n\n" + "\n".join(rows) +
            "\n\nReturn JSON {\"lines\": [{\"line\": index, \"pass\": true/false, \"problem\": short, \"fix\": text}]}")
    out = ask_json("You are a strict fact-checker for an economics video. You only judge against the given facts.",
                   user, temperature=0.0, tier="fast", key="lines")
    res_ = {}
    for r in out.get("lines") or []:
        if not isinstance(r, dict):
            continue
        try:
            k = int(r.get("line"))
        except (TypeError, ValueError):
            continue
        res_[k] = {"ok": bool(r.get("pass")), "fix": (r.get("fix") or "").strip(), "problem": r.get("problem", "")}
    return res_


def year_in(y, cited):
    return str(y) in " ".join(c["text"] + " " + c.get("quote", "") for c in cited)


def build_visual(v, cited, res):
    """Rebuild a visual from data and facts; return None if it isn't backed by them."""
    t = (v or {}).get("type")
    if t == "chart":
        s = next((s for s in res["series"] if s["id"] == v.get("series")), None)
        if not s:
            return None
        y0, y1 = int(s["rows"][0][0][:4]), int(s["rows"][-1][0][:4])
        try:
            a, b = int(v.get("from", y0)), int(v.get("to", y1))
        except (TypeError, ValueError):
            a, b = y0, y1
        a, b = max(y0, min(a, b)), min(y1, max(a, b))
        if b - a < 2:
            a, b = y0, y1
        hl = [int(h) for h in v.get("highlight") or [] if str(h).isdigit() and a <= int(h) <= b][:3]
        return {"type": "chart", "series": s["id"], "from": a, "to": b, "highlight": hl,
                "title": (v.get("title") or s["name"])[:48], "source": s["source"]}
    if t == "stat":
        val = str(v.get("value") or "").strip()
        if not val or not nums(val) or not nums(val) <= fact_nums(cited):
            return None
        return {"type": "stat", "value": val[:18], "label": str(v.get("label") or "")[:50],
                "source": cited[0]["source"]}
    if t == "timeline":
        ev = [e for e in v.get("events") or [] if isinstance(e, dict) and str(e.get("year", "")).strip()]
        ev = [{"year": str(e["year"])[:9], "label": str(e.get("label", ""))[:28]} for e in ev
              if year_in(str(e["year"])[:4], cited)][:5]
        if len(ev) < 2:
            return None
        return {"type": "timeline", "events": ev, "source": cited[0]["source"]}
    if t == "compare":
        L, R = v.get("left") or {}, v.get("right") or {}
        vals = [str(L.get("value", "")), str(R.get("value", ""))]
        if not all(nums(x) and nums(x) <= fact_nums(cited) for x in vals):
            return None
        return {"type": "compare", "title": str(v.get("title") or "")[:48],
                "left": {"label": str(L.get("label", ""))[:16], "value": vals[0][:16]},
                "right": {"label": str(R.get("label", ""))[:16], "value": vals[1][:16]},
                "source": cited[0]["source"]}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/econ")
    ap.add_argument("--minutes", type=float, default=float(os.environ.get("ECON_MINUTES", 8)))
    a = ap.parse_args()
    res = load(os.path.join(a.out, "research.json"))
    fmap = {f["id"]: f for f in res["facts"]}
    title, secs = outline(res, a.minutes)
    min_words = int(a.minutes * WPM)          # the floor: the video must not be shorter than this
    total_words = int(min_words * 1.08)       # aim a little above it, since the check drops some lines
    log, prev_tail, said, written = [], "", set(), 0
    stats = {"lines": 0, "fixed": 0, "dropped": 0, "visuals_dropped": 0}

    def run_section(sec, i, n, words):
        nonlocal prev_tail, written
        lines = write_section(res, title, sec, i, n, prev_tail, words, said)
        verdict = check_section(res, sec["title"], lines, fmap) if lines else {}
        kept = []
        for k, ln in enumerate(lines):
            stats["lines"] += 1
            ln["facts"] = [f for f in ln["facts"] if f in fmap]
            cited = [fmap[f] for f in ln["facts"]]
            v = verdict.get(k, {"ok": True, "fix": ""})
            note = ""
            if not v["ok"]:
                if v["fix"] and numbers_ok(v["fix"], cited):
                    note = f"rewritten ({v.get('problem', '')}): was \"{ln['text']}\""
                    ln["text"] = v["fix"]
                    stats["fixed"] += 1
                else:
                    stats["dropped"] += 1
                    log.append({"section": sec["title"], "line": ln["text"], "result": "dropped",
                                "why": v.get("problem") or "not supported by the cited facts"})
                    continue
            if not numbers_ok(ln["text"], cited):
                stats["dropped"] += 1
                log.append({"section": sec["title"], "line": ln["text"], "result": "dropped",
                            "why": "a number in the line is not in its cited facts"})
                continue
            if ln["facts"] and set(ln["facts"]) <= said and nums(ln["text"]):
                log.append({"section": sec["title"], "line": ln["text"], "result": "dropped",
                            "why": "repeats a number already said"})
                continue
            said.update(ln["facts"])
            vis = ln.get("visual") or {}
            if vis.get("type", "host") != "host":
                built = build_visual(vis, cited, res)
                if not built:
                    stats["visuals_dropped"] += 1
                ln["visual"] = built or {"type": "host"}
            else:
                ln["visual"] = {"type": "host"}
            log.append({"section": sec["title"], "line": ln["text"], "result": "rewritten" if note else "passed",
                        "why": note, "facts": ln["facts"]})
            kept.append(ln)
        written += sum(len(l["text"].split()) for l in kept)
        print(f"section {i + 1}/{n} {sec['title']}: {len(kept)}/{len(lines)} lines kept, {written} words so far")
        if not kept:
            return None
        kept[0]["section"] = sec["title"]
        prev_tail = "\n".join(f"{HOSTS[l['who']]}: {l['text']}" for l in kept[-3:])
        return {"title": sec["title"], "lines": kept}

    sections = []
    body, last = secs[:-1], secs[-1]
    for i, sec in enumerate(body):
        # carry any shortfall forward, and ask for a little extra since the check drops some lines
        left = len(secs) - i
        per = max(90, min(int(total_words / len(secs) * 1.8), int((total_words - written) / left * 1.15)))
        got = run_section(sec, i, len(secs), per)
        if got:
            sections.append(got)
    # still short before the ending? add sections from facts not used yet (the ending needs ~1/len(secs) of the words)
    end_words = max(110, int(total_words / len(secs)))
    tries = 0
    while written + end_words < total_words and tries < 4:
        tries += 1
        unused = [f for f in res["facts"] if f["id"] not in said]
        if len(unused) < 5:
            print("not enough unused facts for another section")
            break
        sec = extra_section(res, title, [s["title"] for s in sections], unused[:60])
        if not sec:
            continue
        want = max(150, min(320, int((total_words - written - end_words) * 1.15)))
        print(f"too short ({written} words), adding a section: {sec['title']}")
        got = run_section(sec, len(sections), len(sections) + 2, want)
        if got:
            sections.append(got)
    per = max(110, int((total_words - written) * 1.15))
    got = run_section(last, len(sections), len(sections) + 1, min(per, 400))
    if got:
        sections.append(got)
    if written < min_words:
        print(f"WARNING: the script is {written} words (~{written / WPM:.1f} min), under the {a.minutes:g}-minute goal")
    if stats["lines"] == 0 or stats["dropped"] > 0.3 * stats["lines"]:
        raise SystemExit(f"too many lines failed the fact check ({stats['dropped']} of {stats['lines']}); not making a video")
    words = sum(len(l["text"].split()) for s in sections for l in s["lines"])
    used = sorted({f for s in sections for l in s["lines"] for f in l["facts"]}, key=lambda x: int(x[1:]))
    used_src = sorted({fmap[f]["source"] for f in used} |
                      {l["visual"]["source"] for s in sections for l in s["lines"] if l["visual"].get("source")},
                      key=lambda x: int(x[1:]))
    script = {"title": title, "topic": res["topic"], "hosts": HOSTS, "sections": sections, "words": words,
              "fact_check": stats, "facts_used": used, "sources_used": used_src, "llm": dict(CALLS)}
    save(os.path.join(a.out, "script.json"), script)

    srcs = {s["id"]: s for s in res["sources"]}
    with open(os.path.join(a.out, "sources.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Sources: {title}\n\nRetrieved {res['sources'][0]['retrieved'][:16].replace('T', ' ')} UTC.\n\n")
        for sid in used_src:
            s = srcs[sid]
            fh.write(f"- [{sid}] {s['publisher']}, \"{s['title']}\"{', ' + s['date'] if s.get('date') else ''}. {s['url']}\n")
        fh.write("\n## Facts used in the script\n\n")
        for f in used:
            fh.write(f"- {f} [{fmap[f]['source']}]: {fmap[f]['text']}\n  quote: \"{fmap[f]['quote'][:300]}\"\n")
    with open(os.path.join(a.out, "factcheck.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Fact check: {title}\n\n{stats['lines']} lines written, {stats['fixed']} rewritten from the "
                 f"facts, {stats['dropped']} dropped, {stats['visuals_dropped']} visuals replaced by the hosts because "
                 "data or facts didn't back them.\nModel: " + f"{CALLS.get('provider')} / {CALLS.get('model')}, "
                 f"{CALLS['n']} calls.\n\n")
        for r in log:
            if r["result"] != "passed":
                fh.write(f"- **{r['result']}** ({r['section']}): \"{r['line']}\" - {r['why']}\n")
    print(f"script: {title} | {sum(len(s['lines']) for s in sections)} lines, {words} words "
          f"(~{words / WPM:.1f} min) | check {json.dumps(stats)}")


if __name__ == "__main__":
    main()
