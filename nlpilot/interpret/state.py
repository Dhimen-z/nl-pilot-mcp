"""Multi-turn dialogue state: slots, history, pending plan and undo stack."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Turn:
    user: str
    answer: str
    plan: list[dict] | None = None


@dataclass
class DialogueState:
    slots: dict[str, Any] = field(default_factory=dict)  # last_file, last_people, last_draft...
    history: list[Turn] = field(default_factory=list)
    pending: Any = None  # plan waiting for user confirmation
    undo_stack: list[list[dict]] = field(default_factory=list)  # compensations of executed plans

    def update_from_results(self, results: dict[str, Any], plan) -> None:
        for step in plan.steps:
            if "file" in step.args and isinstance(step.args["file"], str):
                self.slots["last_file"] = step.args["file"]
            r = results.get(step.id)
            if isinstance(r, dict):
                if "results" in r:
                    self.slots["last_people"] = r["results"]
                if "draft_id" in r:
                    self.slots["last_draft"] = r["draft_id"]

    def context(self, n: int = 3) -> str:
        last = self.history[-n:]
        lines = [f"U: {t.user}\nA: {t.answer}" for t in last]
        if self.slots:
            lines.append(f"Etat: { {k: v for k, v in self.slots.items() if k != 'last_people'} }")
        return "\n".join(lines)
