"""Pick today's topic and collect checked facts for it.

1. The model groups the trending items into candidate topics, each tied to a past event, and the code counts how
   many separate sources back each one (popularity). Topics used in earlier videos are skipped.
2. For the chosen topic the code downloads sources: Wikipedia articles for the past event and (if any) the current
   story, recent news articles (The Guardian API, BBC/CNBC pages from the trending list) and FRED data series.
3. The model lists facts from each source, each with a quote copied from the source; the code keeps a fact only if
   its quote really is in the source and every number in the fact appears in the quote. Data facts (FRED) are
   computed by the code itself.

    python econ/research.py --out out/econ [--topic "override topic"]
"""
import argparse
import datetime as dt
import os
import re

import catalog
from common import fetch, fetch_json, load, norm, now_iso, paragraphs, save, words
from llm import ask_json

WIKI = "https://en.wikipedia.org/w/api.php"


# ------------------------------------------------------------------ topic choice
def used_articles(history):
    """Wikipedia articles whose historical story a past video already told."""
    return {norm(h["article"]) for h in history if h.get("article")}


def candidates(trends, history, override=None):
    items = sorted(trends["items"], key=lambda x: -x["score"])[:90]
    lines = []
    for i, it in enumerate(items):
        extra = f" [{it['traffic']} searches]" if it.get("traffic") else (f" [{it['views']:,} views]" if it.get("views") else "")
        lines.append(f"{i}. ({it['source']}){extra} {it['title'][:90]}" +
                     (f" | {it['summary'][:80]}" if it.get("summary") else ""))
    past = "\n".join(f"- {h['date']}: {h['topic']} (history: {h.get('historical_event', '?')}"
                     + (f"; Wikipedia article: {h['article']}" if h.get("article") else "") + ")"
                     for h in history[-30:]) or "- none yet"
    system = ("You plan videos for an English YouTube channel that explains current economic news through a matching "
              "event from economic history. Videos are at least 8 minutes, two animated hosts, fun and lively, aimed "
              "at curious adults. Pick topics that many people are reading about right now and that have a clear, "
              "well-documented historical parallel with a surprising, memorable story at its heart (a strange "
              "decision, a wild number, an unexpected twist, a person who bet everything). Avoid topics that are mainly about one person's tragedy, crime, or partisan "
              "fights; explain economics, not politics. Never invent facts.")
    user = (f"Today is {dt.date.today():%B %d, %Y}.\n\nTrending items (index, source, title):\n" + "\n".join(lines) +
            f"\n\nVideos already made (don't repeat these topics, and never reuse their historical event, story, "
            f"people or Wikipedia article, even under another name; every video tells a new historical story):\n{past}\n\n" +
            (f"The channel owner asked for this topic: {override}\n\n" if override else "") +
            "Data series you may chart (pick only from these ids):\n" + catalog.catalog_text() +
            "\n\nReturn JSON: {\"topics\": [5 objects, best first, each with: "
            "\"topic\" (short, plain words), \"why_now\" (one sentence), "
            "\"item_indexes\" (indexes of trending items about it), "
            "\"keywords\" (4-8 lowercase words or short phrases that headlines about it would contain), "
            "\"historical_event\" (name and years), "
            "\"historical_story\" (one or two sentences: the most surprising, well-documented true fact or moment "
            "from that event that the whole video is built around), \"historical_wikipedia_title\" (exact English Wikipedia article "
            "title for that event), \"current_wikipedia_title\" (English Wikipedia title for the current story, or \"\"), "
            "\"news_query\" (3-6 words to search news archives), "
            "\"series\" (1-3 objects {\"id\": catalog id, \"transform\": \"level\" or \"yoy\"}), "
            "\"hook\" (the question the video answers, under 15 words), "
            "\"title\" (YouTube title under 70 characters, curiosity-driven, no clickbait lies), "
            "\"viral\" (1-10: how strongly a general audience would want to click), "
            "\"history_fit\" (1-10: how close and well-documented the parallel is), "
            "\"fun\" (1-10: how surprising and entertaining the historical story is)}]}")
    out = ask_json(system, user, temperature=0.5, key="topics")
    topics = [t for t in out.get("topics") or [] if isinstance(t, dict)]
    for t in topics:
        kws = [k.lower() for k in t.get("keywords", []) if k]
        hit_items = set(i for i in t.get("item_indexes", []) if isinstance(i, int) and 0 <= i < len(items))
        for i, it in enumerate(items):
            text = (it["title"] + " " + it.get("summary", "")).lower()
            if sum(1 for k in kws if k in text) >= 2:
                hit_items.add(i)
        srcs = {items[i]["source"] for i in hit_items}
        pop = sum(items[i]["score"] for i in hit_items)
        t["evidence"] = {"items": len(hit_items), "sources": sorted(srcs),
                         "headlines": [f"{items[i]['source']}: {items[i]['title'][:120]}" for i in sorted(hit_items)][:12],
                         "popularity": round(pop, 1)}
        t["_urls"] = [items[i]["url"] for i in sorted(hit_items, key=lambda i: -items[i]["score"])
                      if items[i]["source"] in ("BBC Business", "CNBC Economy", "CNBC Top News", "The Guardian (business)",
                                                "Google News (business)")]
        t["score"] = round(min(10, pop / 3) + 1.5 * len(srcs) + t.get("viral", 5) + t.get("history_fit", 5) + t.get("fun", 5), 2)
        if override:
            t["score"] += 100 if topics.index(t) == 0 else 0
    done = {norm(h["topic"]) for h in history}
    used = used_articles(history)
    topics = [t for t in topics if norm(t.get("topic", "")) not in done
              and norm(t.get("historical_wikipedia_title", "")) not in used]
    topics.sort(key=lambda t: -t["score"])
    return topics


# ------------------------------------------------------------------ sources
def wiki_article(title_guess, max_chars=16000):
    if not title_guess:
        return None
    s = fetch_json(WIKI, {"action": "query", "list": "search", "srsearch": title_guess, "srlimit": 3,
                          "format": "json"})
    hits = ((s or {}).get("query") or {}).get("search") or []
    if not hits:
        return None
    exact = [h for h in hits if norm(h["title"]) == norm(title_guess)]
    title = (exact or hits)[0]["title"]
    d = fetch_json(WIKI, {"action": "query", "prop": "extracts|info", "explaintext": 1, "titles": title,
                          "inprop": "url", "redirects": 1, "format": "json"})
    pages = (((d or {}).get("query") or {}).get("pages") or {})
    for p in pages.values():
        text = p.get("extract") or ""
        text = re.split(r"\n==+ (See also|References|Notes|Further reading|External links|Bibliography) ==+", text)[0]
        if len(text) < 500:
            return None
        return {"title": p["title"], "publisher": "Wikipedia", "url": p.get("fullurl") or
                ("https://en.wikipedia.org/wiki/" + p["title"].replace(" ", "_")), "text": text[:max_chars],
                "kind": "encyclopedia"}
    return None


def guardian_articles(query, n=3):
    key = os.environ.get("GUARDIAN_API_KEY")
    if not key:
        return []
    since = (dt.date.today() - dt.timedelta(days=30)).isoformat()
    d = fetch_json("https://content.guardianapis.com/search",
                   {"q": query, "from-date": since, "order-by": "relevance", "page-size": 8, "api-key": key,
                    "show-fields": "bodyText,byline", "type": "article"})
    out = []
    for r in ((d or {}).get("response") or {}).get("results") or []:
        body = ((r.get("fields") or {}).get("bodyText") or "").strip()
        if len(body) < 1500 or r.get("sectionId") in ("commentisfree", "sport", "football"):
            continue
        out.append({"title": r["webTitle"], "publisher": "The Guardian", "url": r["webUrl"],
                    "date": r.get("webPublicationDate", "")[:10], "text": body[:9000], "kind": "news"})
        if len(out) >= n:
            break
    return out


def page_article(url):
    if not url or "news.google" in url:
        return None
    h = fetch(url, timeout=25)
    ps = paragraphs(h or "")
    text = "\n".join(ps)
    if len(text) < 1200:
        return None
    title = re.search(r"(?is)<title[^>]*>(.*?)</title>", h or "")
    pub = "BBC" if "bbc." in url else "CNBC" if "cnbc." in url else "The Guardian" if "guardian" in url else url.split("/")[2]
    return {"title": re.sub(r"\s+", " ", title.group(1)).strip()[:160] if title else url, "publisher": pub,
            "url": url, "text": text[:9000], "kind": "news"}


# ------------------------------------------------------------------ facts
NUM_RE = re.compile(r"\d[\d,.]*")


def numbers(s):
    out = set()
    for n in NUM_RE.findall(s or ""):
        n = n.rstrip(".,").replace(",", "")
        if n:
            out.add(n)
    return out


def quote_in(quote, text):
    q, t = norm(quote), norm(text)
    if len(q) < 15:
        return False
    if q in t:
        return True
    # allow small differences: 90% of the quote's words in order inside a window of the text
    qw, tw = words(quote), words(text)
    if len(qw) < 5:
        return False
    first = [i for i, w in enumerate(tw) if w == qw[0]]
    for i in first:
        j, k, hit = i, 0, 0
        while j < len(tw) and k < len(qw) and j < i + len(qw) * 1.3:
            if tw[j] == qw[k]:
                hit += 1
                k += 1
            j += 1
        if hit >= 0.9 * len(qw):
            return True
    return False


def extract_facts(src, topic, max_chars=13000):
    text = src["text"]
    chunks = [text[i: i + max_chars] for i in range(0, min(len(text), max_chars * 2), max_chars)]
    facts = []
    for ch in chunks:
        system = ("You extract facts from a source for a fact-checked economics video. Copy quotes exactly, "
                  "character for character, from the source text. Never add knowledge from outside the text.")
        user = (f"Video topic: {topic['topic']}. Historical parallel: {topic['historical_event']}.\n"
                + (f"Story the video is built around: {topic['historical_story']}\n" if topic.get("historical_story") else "")
                +
                f"Source: {src['title']} ({src['publisher']}{', ' + src['date'] if src.get('date') else ''})\n\n"
                f"SOURCE TEXT:\n{ch}\n\nList up to 20 facts from this text that would help explain the topic or the "
                "historical event: numbers, dates, causes, effects, who did what. Prefer concrete facts with numbers "
                "and years, and include the surprising, colorful details too: odd decisions, memorable moments, "
                "what ordinary people did or felt, anything about the story above. Return JSON {\"facts\": [{\"fact\": one plain sentence that states only what the quote "
                "says, \"quote\": the exact supporting words copied from the text (10-45 words)}]}")
        try:
            out = ask_json(system, user, temperature=0.1, tier="fast", key="facts")
        except Exception as e:
            print("fact extraction failed for", src["title"], e)
            continue
        for f in out.get("facts") or []:
            if not isinstance(f, dict):
                continue
            q, s = (f.get("quote") or "").strip(), (f.get("fact") or "").strip()
            if not q or not s or not quote_in(q, text):
                continue
            if not numbers(s) <= numbers(q):  # a number in the fact that is not in the quote: use the quote itself
                s = q
            facts.append({"text": s, "quote": q})
    return facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/econ")
    ap.add_argument("--history", default="econ/history.json")
    ap.add_argument("--topic", default=os.environ.get("ECON_TOPIC", ""))
    a = ap.parse_args()
    trends = load(os.path.join(a.out, "trends.json"))
    history = load(a.history, [])
    used = used_articles(history)
    topics = []
    for attempt in range(2):  # a second batch if every topic re-used a historical story
        topics = candidates(trends, history, a.topic or None)
        print("candidate topics:")
        for t in topics:
            print(f"  {t['score']:6.1f}  {t['topic']}  <- {t['historical_event']}  ({t['evidence']['items']} items, "
                  f"{len(t['evidence']['sources'])} sources)")
        if topics:
            break
        print("every proposed topic repeats a past video - asking again")
    if not topics:
        raise SystemExit("the model proposed no usable topic")

    for topic in topics:
        sources = []
        hist = wiki_article(topic.get("historical_wikipedia_title") or topic["historical_event"])
        if not hist:
            print("no Wikipedia article for", topic["historical_event"], "- trying the next topic")
            continue
        if norm(hist["title"]) in used:
            print("the historical story", hist["title"], "was already told in a past video - trying the next topic")
            continue
        sources.append(hist)
        cur = wiki_article(topic.get("current_wikipedia_title"), max_chars=10000)
        if cur and cur["title"] != hist["title"]:
            sources.append(cur)
        news = guardian_articles(topic.get("news_query") or topic["topic"])
        for u in topic.get("_urls", [])[:8]:
            if len(news) >= 4:
                break
            if any(u == s["url"] for s in news):
                continue
            p = page_article(u)
            if p:
                news.append(p)
        sources += news
        if not news and not cur:
            print("no current-news source for", topic["topic"], "- trying the next topic")
            continue
        break
    else:
        raise SystemExit("no topic had enough sources")

    retrieved = now_iso()
    facts, srcs = [], []
    for i, s in enumerate(sources):
        sid = f"S{i + 1}"
        got = extract_facts(s, topic)
        print(f"{sid} {s['publisher']}: {s['title'][:70]} -> {len(got)} checked facts")
        srcs.append({"id": sid, "title": s["title"], "publisher": s["publisher"], "url": s["url"],
                     "date": s.get("date", ""), "kind": s["kind"], "retrieved": retrieved, "text": s["text"]})
        for f in got:
            facts.append({"id": f"F{len(facts) + 1}", "source": sid, **f})
    series = []
    for pick in topic.get("series", [])[:3]:
        sid = pick.get("id")
        if sid not in catalog.SERIES:
            continue
        d = catalog.data_facts(sid, "yoy" if pick.get("transform") == "yoy" else "level")
        if not d:
            print("could not load FRED series", sid)
            continue
        src_id = f"S{len(srcs) + 1}"
        srcs.append({"id": src_id, "title": f"{d['name']} ({sid})", "publisher": f"FRED, {d['agency']}",
                     "url": d["url"], "date": d["rows"][-1][0], "kind": "data", "retrieved": retrieved,
                     "text": "\n".join(d["facts"])})
        for t in d["facts"]:
            facts.append({"id": f"F{len(facts) + 1}", "source": src_id, "text": t, "quote": t, "series": sid})
        series.append({k: d[k] for k in ("id", "name", "units", "agency", "transform", "rows", "url")} |
                      {"source": src_id})
    if len(facts) < 25:
        raise SystemExit(f"only {len(facts)} checked facts - not enough for a reliable 8-minute script")
    topic = {k: v for k, v in topic.items() if not k.startswith("_")}
    save(os.path.join(a.out, "research.json"), {"date": str(dt.date.today()), "topic": topic,
                                                "other_topics": [t["topic"] for t in topics if t is not topic][:4],
                                                "sources": srcs, "facts": facts, "series": series})
    print(f"topic: {topic['topic']} | {len(srcs)} sources | {len(facts)} checked facts | {len(series)} data series")


if __name__ == "__main__":
    main()
