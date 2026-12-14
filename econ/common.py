"""Shared helpers for the econ-history video pipeline: web fetches, JSON files, text clean-up."""
import datetime as dt
import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "Mozilla/5.0 (X11; Linux x86_64) econ-history-video-bot/1.0 (+https://github.com/fiendca-dotcom/kids-videos)"


def today():
    return dt.datetime.now(dt.timezone.utc).date()


def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def fetch(url, params=None, timeout=30, tries=3, headers=None, binary=False):
    """GET a URL and return text (or bytes). Retries on network errors and 429/5xx. Returns None on failure."""
    if params:
        url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
    h = {"User-Agent": UA, "Accept-Language": "en-US,en;q=0.8"}
    h.update(headers or {})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                data = r.read()
                if binary:
                    return data
                cs = r.headers.get_content_charset() or "utf-8"
                return data.decode(cs, errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(3 * (attempt + 1))
                continue
            print(f"fetch failed {e.code}: {url[:120]}", flush=True)
            return None
        except Exception as e:  # timeouts, DNS, TLS
            if attempt < tries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            print(f"fetch failed {type(e).__name__}: {url[:120]}", flush=True)
            return None


def fetch_json(url, params=None, **kw):
    t = fetch(url, params, **kw)
    if t is None:
        return None
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return None


def load(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


def strip_html(s):
    s = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", s or "")
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def paragraphs(page_html, min_len=60):
    """Readable paragraphs from an article page (the <p> elements), best effort."""
    out = []
    for m in re.finditer(r"(?is)<p[^>]*>(.*?)</p>", page_html or ""):
        t = strip_html(m.group(1))
        if len(t) >= min_len and not re.search(r"(?i)cookie|subscribe|sign up|newsletter|all rights reserved", t):
            out.append(t)
    return out


def norm(s):
    """Lower-case, unify quotes and dashes, collapse spaces: for 'does this quote appear in that text' checks."""
    s = (s or "").lower()
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-").replace(" ", " ")
    s = re.sub(r"[^\w%$.,'\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def words(s):
    return re.findall(r"[a-z0-9]+", (s or "").lower())
