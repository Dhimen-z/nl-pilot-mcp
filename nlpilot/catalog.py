"""Tool catalog: specs, parameter schemas and the relation graph used for retrieval."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Param:
    name: str
    type: str  # "str" | "int" | "float" | "bool" | "list"
    description: str = ""
    required: bool = True
    choices: list[Any] | None = None


@dataclass
class ToolSpec:
    name: str
    description: str
    params: list[Param]
    fn: Callable[..., Any]
    family: str  # "excel" | "linkedin" | ...
    side_effect: bool = False  # True -> needs user confirmation before execution
    compensate: str | None = None  # name of the tool that undoes this one (saga)
    tags: list[str] = field(default_factory=list)
    related: list[str] = field(default_factory=list)  # edges for graph expansion

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "side_effect": self.side_effect,
            "parameters": {
                p.name: {"type": p.type, "description": p.description, "required": p.required,
                         **({"choices": p.choices} if p.choices else {})}
                for p in self.params
            },
        }

    def text(self) -> str:
        """Text used for semantic retrieval."""
        return " ".join([self.name.replace("_", " "), self.description, " ".join(self.tags),
                         " ".join(p.description for p in self.params)])


class Catalog:
    def __init__(self) -> None:
        self.tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self.tools:
            raise ValueError(f"duplicate tool {spec.name}")
        self.tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self.tools:
            raise KeyError(f"unknown tool {name}")
        return self.tools[name]

    def __iter__(self):
        return iter(self.tools.values())

    def __len__(self) -> int:
        return len(self.tools)


def build_default_catalog(workdir: str = ".") -> Catalog:
    from .tools import excel, linkedin_sim

    cat = Catalog()
    for spec in excel.specs(workdir) + linkedin_sim.specs():
        cat.register(spec)
    return cat
