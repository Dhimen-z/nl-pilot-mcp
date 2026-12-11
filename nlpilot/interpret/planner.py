"""ReWOO planning: the planner writes the whole plan up front (steps with #E references),
the worker executes it without calling the LLM again, the solver writes the answer.
This keeps the LLM out of the tool loop (fewer tokens, deterministic execution)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..llm import LLM, parse_json
from ..selection import ToolSelector, norm
from .state import DialogueState


@dataclass
class Step:
    id: str
    tool: str
    args: dict[str, Any]
    reason: str = ""


@dataclass
class Plan:
    steps: list[Step] = field(default_factory=list)
    source: str = "rules"

    def to_json(self) -> list[dict]:
        return [s.__dict__ for s in self.steps]


REF = re.compile(r"^#(E\d+)((?:\.[\w-]+)*)$")


def resolve(value: Any, results: dict[str, Any]) -> Any:
    """'#E1.results.0.id' -> results['E1']['results'][0]['id']"""
    if isinstance(value, list):
        return [resolve(v, results) for v in value]
    if not isinstance(value, str) or not value.startswith("#E"):
        return value
    m = REF.match(value)
    if not m or m.group(1) not in results:
        raise KeyError(f"unresolved reference {value}")
    cur = results[m.group(1)]
    for part in filter(None, m.group(2).split(".")):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


class Planner:
    def __init__(self, selector: ToolSelector, llm: LLM | None = None) -> None:
        self.selector = selector
        self.llm = llm

    def plan(self, text: str, state: DialogueState) -> Plan:
        if self.llm:
            try:
                return self._llm_plan(text, state)
            except Exception:
                pass
        return RulePlanner(state).plan(text)

    def _llm_plan(self, text: str, state: DialogueState) -> Plan:
        tools = [self.selector.catalog.get(n).schema() for n, _ in self.selector.select(text, k=6)]
        sys = ("Tu es le planificateur (ReWOO) d'un agent. Écris TOUT le plan avant exécution. "
               "Chaque étape: {\"id\":\"E1\",\"tool\":nom,\"args\":{...},\"reason\":...}. "
               "Pour réutiliser un résultat: \"#E1.champ\" ou \"#E1.results.0.id\". "
               "Si aucun outil ne convient, réponds {\"steps\":[]}. Réponds en JSON {\"steps\":[...]}.")
        user = f"Contexte:\n{state.context()}\n\nOutils:\n{json.dumps(tools, ensure_ascii=False)}\n\nDemande: {text}"
        out, _ = self.llm.complete(sys, user, json_mode=True)
        steps = [Step(s["id"], s["tool"], s.get("args", {}), s.get("reason", "")) for s in parse_json(out)["steps"]]
        return Plan(steps, "llm")


class RulePlanner:
    """Deterministic French-language planner used offline and as a fallback."""

    def __init__(self, state: DialogueState) -> None:
        self.state = state
        self.steps: list[Step] = []

    def add(self, tool: str, **args) -> str:
        sid = f"E{len(self.steps) + 1}"
        self.steps.append(Step(sid, tool, args))
        return sid

    def _file(self, t: str) -> str | None:
        m = re.search(r"([\w\-]+\.xlsx)", t)
        if m:
            return m.group(1)
        return self.state.slots.get("last_file")  # anaphora: "ce fichier", "dedans"...

    def plan(self, text: str) -> Plan:
        t = text.strip()
        n = norm(t)
        f = self._file(t)
        col = _quoted(t) or _after(n, r"colonne")

        if re.search(r"\b(cree|creer|nouveau)\b.*\b(classeur|fichier)", n) and f:
            cols = _list_after(t, r"colonnes?")
            self.add("excel_create_workbook", file=f, columns=cols)
        elif re.search(r"\bajoute(r)? une colonne\b", n) and f:
            m = re.search(r"colonne\s+([\wÀ-ſ]+)\s*=\s*(.+?)(?:\s+(?:dans|a|au)\s+[\w\-]+\.xlsx|$)", t, re.I)
            if m:
                self.add("excel_add_formula_column", file=f, name=m.group(1), expression=m.group(2).strip())
        elif re.search(r"\bajoute(r)? (une )?ligne\b", n) and f:
            self.add("excel_append_row", file=f, values=_list_after(t, r"ligne"))
        elif re.search(r"\b(somme|total|moyenne|max(imum)?|min(imum)?|combien de)\b", n) and f and col:
            op = ("mean" if "moyenne" in n else "max" if re.search(r"\bmax", n) else "min" if re.search(r"\bmin", n)
                  else "count" if "combien" in n else "sum")
            m = re.search(r"\b(?:pour|ou|avec)\s+([\wÀ-ſ]+)\s*=\s*([\wÀ-ſ\- ]+?)(?:\s|$|\?)", t, re.I)
            if m:  # filtered aggregate
                self.add("excel_aggregate", file=f, column=col, op=op, where_column=m.group(1), where_value=m.group(2).strip())
            else:
                self.add("excel_aggregate", file=f, column=col, op=op)
        elif re.search(r"\b(filtre|lignes? ou|ou la colonne)\b", n) and f:
            m = re.search(r"([\wÀ-ſ]+)\s*(?:=|vaut|est)\s*([\wÀ-ſ\-]+)", t)
            if m:
                self.add("excel_filter_rows", file=f, column=m.group(1), value=m.group(2))
        elif re.search(r"\b(trie|classe|ordonne)\b", n) and f and (col or _after(n, r"par")):
            self.add("excel_sort_rows", file=f, column=col or _after(n, r"par"),
                     descending=bool(re.search(r"decroissant|du plus grand|desc", n)))
        elif re.search(r"\b(feuilles|onglets)\b", n) and f:
            self.add("excel_list_sheets", file=f)
        elif re.search(r"\b(affiche|montre|lis|ouvre|contenu|voir)\b", n) and f:
            self.add("excel_read_rows", file=f, limit=20)
        elif re.search(r"\b(cherche|trouve|recherche|liste)\b.*\b(personnes?|profils?|data|ml|recruteu|talent|responsable|ingenieur|engineer|scientist)", n):
            title = _title(n)
            city = _after(n, r"(?:a|sur)") if re.search(r"\ba [A-Za-z]", n) else ""
            company = _after(n, r"chez") or ""
            e1 = self.add("li_search_people", title=title, city=_cap(city), company=_cap(company))
            msg = _message(t)
            if msg is not None and re.search(r"\b(ecris|envoie|message|contacte)\b", n):
                e2 = self.add("li_draft_message", person_id=f"#{e1}.results.0.id", text=msg)
                if re.search(r"\benvoie\b", n):
                    self.add("li_send_message", draft_id=f"#{e2}.draft_id")
            elif re.search(r"\b(connecte|invite|ajoute)\b", n):
                self.add("li_connect", person_id=f"#{e1}.results.0.id")
        elif re.search(r"\b(envoie|envoyer)\b.*\b(brouillon|message)\b", n) and self.state.slots.get("last_draft"):
            self.add("li_send_message", draft_id=self.state.slots["last_draft"])
        elif re.search(r"\b(ecris|message|contacte)\b", n) and self.state.slots.get("last_people"):
            idx = 1 if re.search(r"\b(deuxieme|second)\b", n) else 0
            people = self.state.slots["last_people"]
            if idx < len(people):
                self.add("li_draft_message", person_id=people[idx]["id"], text=_message(t) or "Bonjour, ravi d'échanger avec vous.")
        elif re.search(r"\bmessages? envoyes\b|\bhistorique\b", n):
            self.add("li_list_sent")
        return Plan(self.steps, "rules")


def _quoted(t: str) -> str | None:
    m = re.search(r"[\"«“']\s*([^\"»”']+?)\s*[\"»”']", t)
    return m.group(1) if m else None


def _after(n: str, kw: str) -> str | None:
    m = re.search(rf"\b{kw}\s+([a-z0-9_\-]+)", n)
    return m.group(1) if m and m.group(1) not in {"de", "la", "le", "des", "du"} else None


def _list_after(t: str, kw: str) -> list[str]:
    m = re.search(rf"{kw}\s*:?\s*(.+)$", t, re.I)
    if not m:
        return []
    raw = re.split(r"\s+(?:dans|au|a)\s+[\w\-]+\.xlsx", m.group(1))[0]
    items = [x.strip(" .") for x in re.split(r",|\bet\b", raw) if x.strip(" .")]
    return [int(x) if x.isdigit() else float(x) if re.fullmatch(r"\d+\.\d+", x) else x for x in items]


TITLES = ["data scientist", "ml engineer", "talent acquisition", "responsable ia", "recruteur", "recruteuse"]


def _title(n: str) -> str:
    for ti in TITLES:
        if ti in n:
            return "Talent Acquisition" if ti.startswith("recrut") else ti.title().replace("Ia", "IA").replace("Ml", "ML")
    return ""


def _cap(s: str | None) -> str:
    return s.capitalize() if s else ""


def _message(t: str) -> str | None:
    m = re.search(r"[:«\"]\s*(.+?)\s*[»\"]?$", t)
    return m.group(1) if m and len(m.group(1)) > 8 else None
