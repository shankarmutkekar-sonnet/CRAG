"""Thin Claude wrapper: plain text, JSON, and streaming."""
import json
import re
import time
from functools import lru_cache

import anthropic

from . import config

CALLS = {"n": 0}  # simple LLM-call counter used by the evaluation harness


@lru_cache(maxsize=1)
def client() -> anthropic.Anthropic:
    return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY


def complete(prompt: str, *, system: str = "", model: str | None = None, max_tokens: int = 1024) -> str:
    model = model or config.FAST_MODEL
    CALLS["n"] += 1
    for attempt in range(3):
        try:
            resp = client().messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system or anthropic.NOT_GIVEN,
                messages=[{"role": "user", "content": prompt}],
            )
            return "".join(b.text for b in resp.content if b.type == "text").strip()
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError):
            time.sleep(2 ** attempt)
    raise RuntimeError("Claude API unavailable after retries")


def complete_json(prompt: str, *, system: str = "", model: str | None = None, max_tokens: int = 1500):
    text = complete(prompt, system=system, model=model, max_tokens=max_tokens)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
    if start == -1:
        raise ValueError(f"No JSON in model output: {text[:200]}")
    end = max(text.rfind("}"), text.rfind("]"))
    return json.loads(text[start:end + 1])


def stream(prompt: str, *, system: str = "", model: str | None = None, max_tokens: int = 1500):
    CALLS["n"] += 1
    with client().messages.stream(
        model=model or config.MAIN_MODEL,
        max_tokens=max_tokens,
        system=system or anthropic.NOT_GIVEN,
        messages=[{"role": "user", "content": prompt}],
    ) as s:
        for t in s.text_stream:
            yield t
