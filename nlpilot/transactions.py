"""Transactional execution of a plan: parameter validation, idempotency, confirmation of
side-effect actions and saga-style compensation when a step fails mid-plan."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .catalog import Catalog, ToolSpec
from .interpret.planner import Plan, resolve

TYPES = {"str": str, "int": int, "float": (int, float), "bool": bool, "list": list}


class ValidationError(ValueError):
    pass


def validate(spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
    known = {p.name: p for p in spec.params}
    extra = set(args) - set(known)
    if extra:
        raise ValidationError(f"{spec.name}: unknown parameters {sorted(extra)}")
    out = {}
    for p in spec.params:
        if p.name not in args or args[p.name] in (None, ""):
            if p.required:
                raise ValidationError(f"{spec.name}: missing parameter '{p.name}' ({p.description})")
            continue
        v = args[p.name]
        if p.type == "int" and isinstance(v, str) and v.isdigit():
            v = int(v)
        if p.type == "bool" and isinstance(v, str):
            v = v.lower() in {"true", "oui", "1", "yes"}
        if not isinstance(v, TYPES[p.type]):
            raise ValidationError(f"{spec.name}: '{p.name}' must be {p.type}, got {type(v).__name__}")
        if p.choices and v not in p.choices:
            raise ValidationError(f"{spec.name}: '{p.name}' must be one of {p.choices}")
        out[p.name] = v
    return out


def idem_key(session: str, tool: str, args: dict) -> str:
    return hashlib.sha256(f"{session}|{tool}|{json.dumps(args, sort_keys=True, default=str)}".encode()).hexdigest()[:16]


@dataclass
class ExecResult:
    ok: bool
    results: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    failed_step: str | None = None
    compensated: list[str] = field(default_factory=list)
    compensations: list[dict] = field(default_factory=list)  # kept for a later "annule"


class Executor:
    def __init__(self, catalog: Catalog, mediator, tracer, session: str) -> None:
        self.catalog = catalog
        self.mediator = mediator
        self.tracer = tracer
        self.session = session
        self.cache: dict[str, Any] = {}  # idempotency store

    def needs_confirmation(self, plan: Plan) -> list[str]:
        return [s.tool for s in plan.steps if self.catalog.get(s.tool).side_effect]

    def dry_validate(self, plan: Plan) -> None:
        """Validate tools and literal parameters before anything runs."""
        for s in plan.steps:
            spec = self.catalog.get(s.tool)
            literal = {k: v for k, v in s.args.items() if not (isinstance(v, str) and v.startswith("#E"))}
            refs = {k: "ref" for k in s.args if k not in literal}
            validate(spec, {**literal, **{k: _placeholder(spec, k) for k in refs}})

    def run(self, plan: Plan) -> ExecResult:
        res = ExecResult(ok=True)
        done: list[tuple[ToolSpec, dict, Any]] = []
        for step in plan.steps:
            spec = self.catalog.get(step.tool)
            try:
                args = validate(spec, {k: resolve(v, res.results) for k, v in step.args.items()})
                key = idem_key(self.session, spec.name, args)
                with self.tracer.span("tool", spec.name, args=args, step=step.id, idempotency_key=key) as sp:
                    if spec.side_effect and key in self.cache:
                        out = self.cache[key]
                        sp.attrs["idempotent_hit"] = True
                    else:
                        out = self.mediator.call(spec.name, args)
                        if spec.side_effect:
                            self.cache[key] = out
                res.results[step.id] = out
                done.append((spec, args, out))
            except Exception as e:
                res.ok, res.error, res.failed_step = False, f"{type(e).__name__}: {e}", step.id
                res.compensated = self._compensate(done)
                return res
        res.compensations = [c for c in (self._compensation(s, a, o) for s, a, o in reversed(done)) if c]
        return res

    def _compensation(self, spec: ToolSpec, args: dict, out: Any) -> dict | None:
        if not spec.compensate:
            return None
        if spec.compensate == "excel_restore_snapshot":
            snap = isinstance(out, dict) and out.get("snapshot")
            return {"tool": spec.compensate, "args": {"file": args["file"], "snapshot": snap}} if snap else None
        if spec.compensate == "excel_delete_workbook":
            return {"tool": spec.compensate, "args": {"file": args["file"]}}
        if spec.compensate == "li_delete_draft":
            return {"tool": spec.compensate, "args": {"draft_id": out["draft_id"]}}
        return None

    def _compensate(self, done) -> list[str]:
        undone = []
        for spec, args, out in reversed(done):
            c = self._compensation(spec, args, out)
            if not c:
                continue
            with self.tracer.span("compensate", c["tool"], args=c["args"]):
                self.mediator.call(c["tool"], c["args"])
            undone.append(spec.name)
        return undone

    def undo(self, compensations: list[dict]) -> list[str]:
        names = []
        for c in compensations:
            with self.tracer.span("compensate", c["tool"], args=c["args"]):
                self.mediator.call(c["tool"], c["args"])
            names.append(c["tool"])
        return names


def _placeholder(spec: ToolSpec, name: str):
    p = next(p for p in spec.params if p.name == name)
    return {"str": "x", "int": 0, "float": 0.0, "bool": False, "list": []}[p.type]
