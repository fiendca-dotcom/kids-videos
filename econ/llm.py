"""The language model that picks topics and writes scripts.

Two providers:
  github  (default, free)  GitHub Models, called with the workflow's own GITHUB_TOKEN (needs `permissions: models: read`).
                            Free tier limits per request: about 8,000 tokens in and 4,000 out, and a daily request cap,
                            so the pipeline keeps every prompt small and splits the script into sections.
  anthropic (paid, opt-in) Claude through the official Anthropic SDK. Used only when the repository has an
                            ANTHROPIC_API_KEY secret AND the variable ECON_LLM is set to "anthropic".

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
    want = os.environ.get("ECON_LLM", "github").strip().lower()
    if want == "anthropic" and os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "github"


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


def ask_json(system, user, temperature=0.4, max_tokens=3500):
    """One model call that must return a JSON object."""
    prov = provider()
    CALLS["provider"] = prov
    for attempt in range(3):
        CALLS["n"] += 1
        text = _anthropic(system, user, max_tokens) if prov == "anthropic" else _github(system, user, temperature,
                                                                                         max_tokens)
        try:
            return parse_json(text)
        except LLMError as e:
            print("retrying after bad JSON:", e, flush=True)
            user = user + "\n\nYour last reply was not valid JSON. Reply with exactly one JSON object."
    raise LLMError("no valid JSON after 3 tries")
