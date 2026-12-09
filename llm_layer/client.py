"""
llm_layer/client.py - Member 3: the one place that talks to the LLM provider (Groq).

The key is read, in this order, from: the GROQ_API_KEY environment variable, a .env file,
or the line GROQ_API_KEY=... in config.txt (repository root, ignored by git).
It is never written in the code.
"""
import os
import re
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key.strip()
    for name in (".env", "config.txt"):
        path = os.path.join(ROOT, name)
        if os.path.isfile(path):
            with open(path, encoding="utf-8-sig") as fh:
                for line in fh:
                    line = line.strip()
                    if line.upper().startswith("GROQ_API_KEY") and "=" in line:
                        value = line.split("=", 1)[1].strip().strip('"').strip("'")
                        if value and not value.startswith("...") and "paste_your" not in value:
                            return value
    return None


_client = None


def get_client():
    global _client
    if _client is None:
        from groq import Groq
        key = _read_key()
        if not key:
            raise RuntimeError("GROQ_API_KEY is missing (config.txt, .env or environment)")
        _client = Groq(api_key=key)
    return _client


def _extra_params(model):
    """Reasoning models: think briefly / hide the thinking (fewer tokens, faster)."""
    if model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": "low"}
    if model.startswith("qwen/"):
        return {"reasoning_format": "hidden"}
    return {}


def _create(client, params, extra, retries):
    """On 'too many requests' (free-tier rate limit) wait and retry."""
    for attempt in range(retries + 1):
        try:
            return client.chat.completions.create(**params, **extra)
        except Exception as e:
            msg = str(e)
            if "429" in msg and attempt < retries:
                wait = 15 * (attempt + 1)
                m = re.search(r"try again in ([0-9.]+)(ms|s|m)", msg)
                if m:
                    wait = float(m.group(1)) * {"ms": 0.001, "s": 1, "m": 60}[m.group(2)] + 1
                print(f"   [rate limit on {params['model']}: waiting {min(wait, 120):.0f}s]")
                time.sleep(min(wait, 120))
                continue
            raise


def clean(text):
    """Removes hidden 'thinking' some models print as <think>...</think>."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def chat(model, messages, temperature=0, max_tokens=1024, retries=1):
    """One call. Returns (text, tokens_in, tokens_out). Raises on failure."""
    client = get_client()
    params = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    try:
        resp = _create(client, params, _extra_params(model), retries)
    except Exception as e:
        if _extra_params(model) and "400" in str(e):      # model refused the reasoning setting
            resp = _create(client, params, {}, retries)
        else:
            raise
    u = resp.usage
    return clean(resp.choices[0].message.content), u.prompt_tokens, u.completion_tokens
