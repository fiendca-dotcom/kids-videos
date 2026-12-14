"""The language model that picks topics and writes scripts.

Providers, chosen in this order:
  anthropic (paid, opt-in) Claude through the official Anthropic SDK. Used only when the repository has an
                            ANTHROPIC_API_KEY secret AND the variable ECON_LLM is set to "anthropic".
  gemini   (free key)       Google's Gemini API free tier, used when the repository has a GEMINI_API_KEY secret.
                            Free limits are per Google project: Flash models about 5 requests a minute and
                            20 a day, Flash-Lite about 15 a minute and 500 a day (late 2026). Writing calls
                            ("best") use Flash first; checking and extraction calls ("fast") use Flash-Lite, so a
                            video stays inside one day's free quota. Google may use free-tier prompts to improve
                            its products; the prompts here are public news and data, nothing private.
  github   (fallback)       GitHub Models with the workflow's own token. In December 2026 it answered every
                            request on this account with a bare "OK", so it is only a last resort.

Every call asks for JSON and returns the parsed object.
"""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

GITHUB_URL = "https://models.github.ai/inference/chat/completions"
GITHUB_MODELS = [m for m in os.environ.get("ECON_GITHUB_MODELS", "openai/gpt-4.1,openai/gpt-4.1-mini").split(",") if m]
ANTHROPIC_MODEL = os.environ.get("ECON_ANTHROPIC_MODEL", "claude-opus-5-5")

CALLS = {"n": 0, "provider": None, "model": None}


class LLMError(RuntimeError):
    pass


def provider():
    want = os.environ.get("ECON_LLM", "").strip().lower()
    if want == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if want != "github" and os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    return "github"


# ---------- Gemini (free key) ----------
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_GEM = {"models": None, "spent": set(), "last": 0.0}
GEMINI_GAP = float(os.environ.get("ECON_GEMINI_GAP", "13"))  # seconds between calls: Flash allows ~5 a minute


def _ver(name):
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else 0.0


def _gemini_models():
    """(best, fast): ordered model ids that this key can call, newest first."""
    if _GEM["models"]:
        return _GEM["models"]
    key = os.environ["GEMINI_API_KEY"]
    names = []
    url = GEMINI_BASE + "/models?pageSize=200"
    try:
        req = urllib.request.Request(url, headers={"x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=60) as r:
            for m in json.load(r).get("models", []):
                if "generateContent" in m.get("supportedGenerationMethods", []):
                    names.append(m["name"].split("/", 1)[-1])
    except urllib.error.HTTPError as e:
        raise LLMError(f"Gemini key rejected when listing models: HTTP {e.code} {e.read()[:300]!r}")
    skip = ("image", "tts", "live", "audio", "embed", "vision", "thinking", "exp", "learnlm", "computer", "robotics",
            "native", "latest")
    plain = [n for n in names if n.startswith("gemini-") and not any(w in n for w in skip)]
    stable = [n for n in plain if "preview" not in n] or plain
    flash = sorted([n for n in stable if "flash" in n and "lite" not in n], key=_ver, reverse=True)
    lite = sorted([n for n in stable if "flash-lite" in n or "flash_lite" in n], key=_ver, reverse=True)
    env_best = [m for m in os.environ.get("ECON_GEMINI_BEST", "").split(",") if m]
    env_fast = [m for m in os.environ.get("ECON_GEMINI_FAST", "").split(",") if m]
    best = env_best or (flash[:2] + lite[:2])
    fast = env_fast or (lite[:2] + flash[:2])
    if not best:
        raise LLMError("this Gemini key can't call any Flash model; models seen: " + ", ".join(names[:30]))
    print("Gemini models - writing:", best, "| checking:", fast, flush=True)
    _GEM["models"] = (best, fast)
    return _GEM["models"]


def _gemini(system, user, temperature, max_tokens, tier):
    key = os.environ["GEMINI_API_KEY"]
    best, fast = _gemini_models()
    last = None
    for model in (best if tier == "best" else fast):
        if model in _GEM["spent"]:
            continue
        body = {"systemInstruction": {"parts": [{"text": system + "\nReply with one JSON object and nothing else."}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens + 12000,
                                     "responseMimeType": "application/json"}}
        for attempt in range(6):
            wait = _GEM["last"] + GEMINI_GAP - time.time()
            if wait > 0:
                time.sleep(wait)
            _GEM["last"] = time.time()
            req = urllib.request.Request(f"{GEMINI_BASE}/models/{model}:generateContent", method="POST",
                                         data=json.dumps(body).encode(),
                                         headers={"x-goog-api-key": key, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = json.load(r)
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:1500]
                last = f"{model}: HTTP {e.code} {msg[:300]}"
                print("LLM", last, flush=True)
                if e.code == 429:
                    if "PerDay" in msg or "per day" in msg.lower():
                        _GEM["spent"].add(model)  # today's free quota for this model is used up
                        break
                    m = re.search(r'"retryDelay":\s*"(\d+)', msg)
                    time.sleep(min(int(m.group(1)) + 2 if m else 30 * (attempt + 1), 120))
                    continue
                if e.code in (500, 502, 503, 504):
                    time.sleep(15 * (attempt + 1))
                    continue
                if e.code in (401, 403):
                    raise LLMError("the Gemini key was refused: " + msg[:300])
                break  # 400/404: try the next model
            except (urllib.error.URLError, TimeoutError) as e:
                last = f"{model}: {e!r}"
                time.sleep(15 * (attempt + 1))
                continue
            cands = data.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            if not text.strip():
                why = cands[0].get("finishReason") if cands else (data.get("promptFeedback") or {}).get("blockReason")
                last = f"{model}: empty reply ({why})"
                print("LLM", last, flush=True)
                if why in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST"):
                    break
                continue
            CALLS["model"] = model
            return text
    raise LLMError("Gemini failed: " + str(last))


def parse_json(text):
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # first balanced {...} block
    start = text.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start: i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise LLMError("model did not return JSON: " + text[:300])


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib turns a redirected POST into a GET without the body; follow redirects ourselves instead."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _post(url, payload, headers, timeout=240):
    for _ in range(5):
        req = urllib.request.Request(url, data=payload, method="POST", headers=headers)
        try:
            with _OPENER.open(req, timeout=timeout) as r:
                return r.status, r.headers.get("content-type", ""), r.read()
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("location"):
                url = urllib.parse.urljoin(url, e.headers["location"])
                print("LLM endpoint redirected to", url.split("?")[0], flush=True)
                continue
            raise
    raise LLMError("too many redirects")


def _github(system, user, temperature, max_tokens):
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_MODELS_TOKEN")
    if not token:
        raise LLMError("GITHUB_TOKEN is not set (the workflow needs `permissions: models: read`)")
    last = None
    for model in GITHUB_MODELS:
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        for attempt in range(6):
            headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                       "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
            try:
                status, ctype, raw = _post(GITHUB_URL, json.dumps(body).encode(), headers)
                try:
                    data = json.loads(raw)
                    content = data["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError, TypeError):
                    last = f"{model}: HTTP {status} ({ctype}) unexpected body: {raw[:300]!r} sent {len(json.dumps(body))} bytes"
                    print("LLM", last, flush=True)
                    time.sleep(8 * (attempt + 1))
                    if attempt >= 2:
                        break  # try the next model
                    continue
                if not content:
                    last = f"{model}: empty reply (finish_reason {data['choices'][0].get('finish_reason')})"
                    print("LLM", last, flush=True)
                    continue
                CALLS["model"] = model
                return content
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:400]
                last = f"{model}: HTTP {e.code} {msg}"
                print("LLM", last, flush=True)
                if e.code == 429:
                    wait = int(e.headers.get("retry-after") or 0)
                    if wait > 180 or "per day" in msg.lower() or "daily" in msg.lower():
                        break  # daily cap: try the next model
                    time.sleep(max(wait, 20 * (attempt + 1)))
                    continue
                if e.code in (500, 502, 503, 504):
                    time.sleep(10 * (attempt + 1))
                    continue
                if e.code == 413 or "too large" in msg.lower() or "tokens_limit" in msg.lower():
                    raise LLMError("prompt too large for GitHub Models: " + msg)
                break
            except (urllib.error.URLError, TimeoutError) as e:
                last = f"{model}: {e!r}"
                time.sleep(10 * (attempt + 1))
    raise LLMError("GitHub Models failed: " + str(last))


def _anthropic(system, user, max_tokens):
    import anthropic  # pip install anthropic (only needed for this paid, opt-in provider)

    client = anthropic.Anthropic()
    resp = client.beta.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=max(max_tokens, 16000),
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=system + "\nReply with one JSON object and nothing else.",
        messages=[{"role": "user", "content": user}],
    )
    if resp.stop_reason == "refusal":
        raise LLMError("Claude declined this request")
    CALLS["model"] = ANTHROPIC_MODEL
    return "".join(b.text for b in resp.content if b.type == "text")


def ask_json(system, user, temperature=0.4, max_tokens=3500, tier="best", key=None):
    """One model call that must return a JSON object. tier "best" for writing, "fast" for checking/extraction.
    Models sometimes return the bare list instead of {key: [...]}; with key set, that list is wrapped."""
    prov = provider()
    CALLS["provider"] = prov
    for attempt in range(3):
        CALLS["n"] += 1
        if prov == "anthropic":
            text = _anthropic(system, user, max_tokens)
        elif prov == "gemini":
            text = _gemini(system, user, temperature, max_tokens, tier)
        else:
            text = _github(system, user, temperature, max_tokens)
        try:
            out = parse_json(text)
            if isinstance(out, list) and key:
                return {key: out}
            if isinstance(out, dict):
                return out
            raise LLMError(f"expected a JSON object, got {type(out).__name__}")
        except LLMError as e:
            print("retrying after bad JSON:", e, flush=True)
            user = user + "\n\nYour last reply was not valid JSON. Reply with exactly one JSON object."
    raise LLMError("no valid JSON after 3 tries")
