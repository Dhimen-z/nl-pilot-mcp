"""LLM clients. Any OpenAI-compatible endpoint works (Ollama, vLLM, OpenAI, Groq...).

Every interpretation module also has a deterministic rule-based fallback, so the agent, the tests
and the evaluation run fully offline when no LLM is configured.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


class LLM:
    model: str = "none"

    def complete(self, system: str, user: str, json_mode: bool = False) -> tuple[str, Usage]:
        raise NotImplementedError


class OpenAICompatLLM(LLM):
    """POST {base_url}/chat/completions. For Ollama: base_url=http://localhost:11434/v1."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 temperature: float = 0.0, timeout: float = 120) -> None:
        self.model = model
        self.base_url = (base_url or os.getenv("NLPILOT_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("NLPILOT_API_KEY", "ollama")
        self.temperature = temperature
        self.timeout = timeout

    def complete(self, system: str, user: str, json_mode: bool = False) -> tuple[str, Usage]:
        body = {"model": self.model, "temperature": self.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        u = data.get("usage", {})
        return data["choices"][0]["message"]["content"], Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0), time.perf_counter() - t0)


def parse_json(text: str):
    """Extract the first JSON object/array from an LLM answer (handles ```json fences)."""
    t = text.strip()
    if "```" in t:
        t = t.split("```")[1].removeprefix("json").strip()
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON in LLM output")
    depth, end, opener = 0, None, t[start]
    closer = "}" if opener == "{" else "]"
    in_str = esc = False
    for i, ch in enumerate(t[start:], start):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return json.loads(t[start:end])


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)
