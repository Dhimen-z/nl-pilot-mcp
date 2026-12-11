"""AgentOps instrumentation: end-to-end traces (user message -> plan -> every tool call),
token cost, latency, per-tool failure rate, and JSONL export for session replay."""
from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent: str | None
    kind: str  # turn | intent | select | plan | tool | compensate | answer
    name: str
    start: float
    end: float = 0.0
    status: str = "ok"
    attrs: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return (self.end - self.start) * 1000


class Tracer:
    def __init__(self, session_id: str | None = None, path: str | None = None) -> None:
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self.spans: list[Span] = []
        self.path = Path(path) if path else None
        self._stack: list[Span] = []
        self.trace_id = ""

    def new_trace(self) -> str:
        self.trace_id = uuid.uuid4().hex[:12]
        return self.trace_id

    @contextmanager
    def span(self, kind: str, name: str, **attrs):
        s = Span(self.trace_id, uuid.uuid4().hex[:8], self._stack[-1].span_id if self._stack else None,
                 kind, name, time.perf_counter(), attrs=dict(attrs))
        self._stack.append(s)
        try:
            yield s
        except Exception as e:
            s.status = "error"
            s.attrs["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            s.end = time.perf_counter()
            self._stack.pop()
            self.spans.append(s)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"session": self.session_id, **asdict(s), "latency_ms": s.latency_ms},
                                        ensure_ascii=False, default=str) + "\n")

    def metrics(self) -> dict:
        tools = defaultdict(lambda: {"calls": 0, "errors": 0, "latency_ms": 0.0})
        tokens = 0
        for s in self.spans:
            tokens += s.attrs.get("prompt_tokens", 0) + s.attrs.get("completion_tokens", 0)
            if s.kind == "tool":
                t = tools[s.name]
                t["calls"] += 1
                t["errors"] += s.status == "error"
                t["latency_ms"] += s.latency_ms
        for t in tools.values():
            t["failure_rate"] = t["errors"] / t["calls"]
            t["avg_latency_ms"] = t.pop("latency_ms") / t["calls"]
        turns = [s for s in self.spans if s.kind == "turn"]
        return {"session": self.session_id, "turns": len(turns), "tokens": tokens,
                "avg_turn_latency_ms": sum(s.latency_ms for s in turns) / max(1, len(turns)), "tools": dict(tools)}

    def timeline(self, trace_id: str) -> str:
        """Human-readable tree of one trace (debugging)."""
        spans = sorted([s for s in self.spans if s.trace_id == trace_id], key=lambda s: s.start)
        depth = {}
        lines = []
        for s in spans:
            d = depth.get(s.parent, -1) + 1
            depth[s.span_id] = d
            lines.append(f"{'  ' * d}{s.kind}:{s.name} [{s.status}] {s.latency_ms:.1f} ms {s.attrs.get('args', '')}")
        return "\n".join(lines)


def load_session(path: str, session: str | None = None) -> list[str]:
    """User messages of a recorded session, in order -> input of `Agent.replay`."""
    msgs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d["kind"] == "turn" and (session is None or d["session"] == session):
            msgs.append((d["start"], d["attrs"]["user"]))
    return [m for _, m in sorted(msgs)]
