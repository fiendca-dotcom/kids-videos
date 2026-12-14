"""Demo mode: skip trends, research and the script model and use the hand-written script in econ/demo/.

This only exists to test voices, the 3D render and the editing on GitHub while no script model is set up.
Charts still come from real FRED data fetched here."""
import argparse
import datetime as dt
import json
import os
import shutil

import catalog
from common import save

HERE = os.path.dirname(os.path.abspath(__file__))

FACTS = [
    ("F1", "S1", "US consumer prices rose 13.5% in 1980 (annual average)."),
    ("F2", "S3", "In October 1973 Arab oil producers began an oil embargo against the United States."),
    ("F3", "S4", "Paul Volcker became Chair of the Federal Reserve in August 1979."),
    ("F4", "S2", "The effective federal funds rate was close to 20% in 1981."),
    ("F5", "S4", "Inflation fell in the early 1980s after the Fed raised rates; the US had recessions in 1980 and 1981-82."),
    ("F6", "S1", "US consumer prices rose 9.1% in the 12 months to June 2022."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/econ")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    srcs = [
        {"id": "S1", "publisher": "FRED, U.S. Bureau of Labor Statistics", "title": "Consumer Price Index (CPIAUCSL)",
         "url": "https://fred.stlouisfed.org/series/CPIAUCSL", "kind": "data", "date": "", "retrieved": now, "text": ""},
        {"id": "S2", "publisher": "FRED, Federal Reserve Board", "title": "Federal funds rate (FEDFUNDS)",
         "url": "https://fred.stlouisfed.org/series/FEDFUNDS", "kind": "data", "date": "", "retrieved": now, "text": ""},
        {"id": "S3", "publisher": "Wikipedia", "title": "1973 oil crisis",
         "url": "https://en.wikipedia.org/wiki/1973_oil_crisis", "kind": "encyclopedia", "date": "", "retrieved": now, "text": ""},
        {"id": "S4", "publisher": "Wikipedia", "title": "Paul Volcker",
         "url": "https://en.wikipedia.org/wiki/Paul_Volcker", "kind": "encyclopedia", "date": "", "retrieved": now, "text": ""},
    ]
    series = []
    for sid, tr, src in (("CPIAUCSL", "yoy", "S1"), ("FEDFUNDS", "level", "S2")):
        d = catalog.data_facts(sid, tr)
        if not d:
            raise SystemExit(f"could not load FRED series {sid}")
        series.append({k: d[k] for k in ("id", "name", "units", "agency", "transform", "rows", "url")} | {"source": src})
    facts = [{"id": i, "source": s, "text": t, "quote": t} for i, s, t in FACTS]
    script = json.load(open(os.path.join(HERE, "demo", "script.json")))
    save(os.path.join(a.out, "research.json"), {"date": str(dt.date.today()), "topic": script["topic"],
                                                "other_topics": [], "sources": srcs, "facts": facts, "series": series})
    script |= {"words": sum(len(l["text"].split()) for s in script["sections"] for l in s["lines"]),
               "fact_check": {"note": "demo script written by hand, not checked by the pipeline"},
               "facts_used": [f["id"] for f in facts], "sources_used": [s["id"] for s in srcs], "llm": "none (demo)"}
    save(os.path.join(a.out, "script.json"), script)
    with open(os.path.join(a.out, "sources.md"), "w") as f:
        f.write("# Sources (demo)\n\n" + "\n".join(f"- [{s['id']}] {s['publisher']}: {s['title']} - {s['url']}" for s in srcs) + "\n")
    with open(os.path.join(a.out, "factcheck.md"), "w") as f:
        f.write("# Fact check (demo)\n\nThis demo script was written by hand to test the video pipeline. "
                "It was not produced or checked by the automatic fact pipeline.\n\n"
                + "\n".join(f"- {i} [{s}] {t}" for i, s, t in FACTS) + "\n")
    print("demo:", script["words"], "words")


if __name__ == "__main__":
    main()
