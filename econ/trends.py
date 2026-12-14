"""Find what people are paying attention to right now, from free public sources (no keys):

  - Google Trends daily trending searches (US RSS feed), with approximate search volume
  - Google News business headlines (RSS)
  - BBC Business and CNBC Economy headlines (RSS)
  - The Guardian's business section (open API, public "test" key unless GUARDIAN_API_KEY is set)
  - Wikipedia's most-read English articles yesterday (Wikimedia pageviews API)

Writes out/econ/trends.json: every economy-related item with its source, plus a popularity score per item.
The model then groups these into topics (research.py) and the code counts how many sources back each topic.
"""
import argparse
import datetime as dt
import os
import re
import xml.etree.ElementTree as ET

from common import fetch, fetch_json, now_iso, save, strip_html

ECON_WORDS = r"""tariff|trade war|inflation|price|prices|cost of living|fed\b|federal reserve|interest rate|rate cut|rate hike|
recession|depression|stock|stocks|market|markets|wall street|dow|nasdaq|s&p|crash|bubble|bank|banks|banking|jobs|
unemployment|layoff|layoffs|wage|wages|minimum wage|strike|union|oil|opec|gas price|gasoline|energy|housing|mortgage|rent|
home prices|debt|deficit|budget|shutdown|treasury|bond|bonds|yield|dollar|currency|euro|yen|yuan|bitcoin|crypto|gold|
silver|economy|economic|economist|gdp|growth|imports|exports|supply chain|shortage|tax|taxes|irs|stimulus|subsidy|
bailout|default|bankrupt|bankruptcy|ipo|earnings|profit|revenue|billion|trillion|ai boom|nvidia|tesla|apple|amazon|
walmart|eggs|beef|coffee|cocoa|chocolate|food prices|grocery|retail|consumer|spending|black friday|holiday sales|
sanctions|china|tariffs|steel|chips|semiconductor|merger|antitrust|monopoly|pension|social security|student loan|
credit card|insurance|real estate|commodity|wheat|copper|lithium"""
ECON_RE = re.compile(r"(?i)\b(" + ECON_WORDS.replace("\n", "") + r")")


def rss_items(url, source, limit=60):
    t = fetch(url)
    if not t:
        return []
    try:
        root = ET.fromstring(t.encode("utf-8", errors="replace"))
    except ET.ParseError:
        return []
    ns = {"ht": "https://trends.google.com/trending/rss"}
    out = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        desc = strip_html(it.findtext("description") or "")[:400]
        link = (it.findtext("link") or "").strip()
        pub = (it.findtext("pubDate") or "").strip()
        item = {"source": source, "title": title, "summary": desc, "url": link, "published": pub}
        traffic = it.findtext("ht:approx_traffic", namespaces=ns)
        if traffic:
            item["traffic"] = traffic
            news = [n.findtext("ht:news_item_title", namespaces=ns) for n in it.findall("ht:news_item", ns)]
            item["summary"] = " | ".join(x for x in news if x)[:500]
        out.append(item)
        if len(out) >= limit:
            break
    return out


def traffic_num(s):
    m = re.match(r"([\d,.]+)\s*([KkMm]?)", (s or "").replace("+", ""))
    if not m:
        return 0
    v = float(m.group(1).replace(",", ""))
    return int(v * {"k": 1e3, "m": 1e6}.get(m.group(2).lower(), 1))


def guardian_items():
    """The Guardian's API needs a free key (repository secret GUARDIAN_API_KEY); without it, its business RSS feed."""
    key = os.environ.get("GUARDIAN_API_KEY")
    if not key:
        return rss_items("https://www.theguardian.com/uk/business/rss", "The Guardian (business)")
    d = fetch_json("https://content.guardianapis.com/search",
                   {"section": "business", "order-by": "newest", "page-size": 40, "api-key": key,
                    "show-fields": "trailText"})
    res = ((d or {}).get("response") or {}).get("results") or []
    return [{"source": "The Guardian (business)", "title": r.get("webTitle", ""), "url": r.get("webUrl", ""),
             "summary": strip_html((r.get("fields") or {}).get("trailText", ""))[:300],
             "published": r.get("webPublicationDate", "")} for r in res]


def wikipedia_top():
    out = []
    for back in (1, 2):
        day = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=back)
        d = fetch_json(f"https://wikimedia.org/api/rest_v1/metrics/pageviews/top/en.wikipedia/all-access/"
                       f"{day:%Y/%m/%d}")
        arts = (((d or {}).get("items") or [{}])[0].get("articles") or [])
        if arts:
            for a in arts[:200]:
                t = a["article"]
                if ":" in t or t == "Main_Page":
                    continue
                out.append({"source": "Wikipedia most read", "title": t.replace("_", " "), "views": a["views"],
                            "url": "https://en.wikipedia.org/wiki/" + t, "summary": "", "published": str(day)})
            break
    return out


FEEDS = [
    ("https://trends.google.com/trending/rss?geo=US", "Google Trends (US)"),
    ("https://news.google.com/rss/headlines/section/topic/BUSINESS?hl=en-US&gl=US&ceid=US:en", "Google News (business)"),
    ("https://feeds.bbci.co.uk/news/business/rss.xml", "BBC Business"),
    ("https://www.cnbc.com/id/20910258/device/rss/rss.html", "CNBC Economy"),
    ("https://www.cnbc.com/id/100003114/device/rss/rss.html", "CNBC Top News"),
]


def gather():
    items, status = [], {}
    for url, name in FEEDS:
        got = rss_items(url, name)
        status[name] = len(got)
        items += got
    g = guardian_items()
    status["The Guardian (business)"] = len(g)
    items += g
    w = wikipedia_top()
    status["Wikipedia most read"] = len(w)
    items += w
    keep = []
    for it in items:
        text = it["title"] + " " + it.get("summary", "")
        business_feed = it["source"] in ("Google News (business)", "BBC Business", "CNBC Economy",
                                         "The Guardian (business)")
        hits = set(m.lower() for m in ECON_RE.findall(text))
        if not hits and not business_feed:
            continue
        score = 1.0 + 0.3 * len(hits)
        if it.get("traffic"):
            score += min(4.0, traffic_num(it["traffic"]) / 50000)
        if it.get("views"):
            score += min(4.0, it["views"] / 200000)
        it["econ_words"] = sorted(hits)
        it["score"] = round(score, 2)
        keep.append(it)
    return keep, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/econ")
    a = ap.parse_args()
    items, status = gather()
    print("sources:", status)
    print(len(items), "economy-related items")
    if sum(status.values()) == 0:
        raise SystemExit("no trend source could be reached")
    save(os.path.join(a.out, "trends.json"), {"fetched": now_iso(), "sources": status, "items": items})


if __name__ == "__main__":
    main()
