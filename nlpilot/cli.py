"""Interactive console.

    python -m nlpilot.cli --workdir examples                     # offline, rule-based
    python -m nlpilot.cli --workdir examples --model qwen2.5:7b  # LLM via Ollama (OpenAI-compatible API)
    python -m nlpilot.cli --workdir examples --mcp               # tools called through the MCP server
"""
from __future__ import annotations

import argparse
import json

from .agent import Agent
from .llm import OpenAICompatLLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="examples")
    ap.add_argument("--model")
    ap.add_argument("--base-url")
    ap.add_argument("--mcp", action="store_true")
    ap.add_argument("--trace", default="traces.jsonl")
    a = ap.parse_args()
    llm = OpenAICompatLLM(a.model, a.base_url) if a.model else None
    mediator = None
    if a.mcp:
        from .mediator import MCPMediator
        mediator = MCPMediator(a.workdir)
    agent = Agent(a.workdir, llm=llm, mediator=mediator, trace_path=a.trace)
    print("nl-pilot — tapez votre demande (':metrics', ':trace', ':quit')")
    while True:
        try:
            msg = input("> ").strip()
        except EOFError:
            break
        if msg in (":quit", ":q"):
            break
        if msg == ":metrics":
            print(json.dumps(agent.tracer.metrics(), indent=2, ensure_ascii=False))
            continue
        if msg == ":trace":
            print(agent.tracer.timeline(agent.tracer.trace_id))
            continue
        if msg:
            r = agent.handle(msg)
            print(f"[{r.status}] {r.text}")
    if mediator:
        mediator.close()


if __name__ == "__main__":
    main()
