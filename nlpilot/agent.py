"""Conversational agent: interpretation layer -> MCP mediation -> tool environment."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .agentops import Tracer
from .catalog import Catalog, build_default_catalog
from .interpret.intent import IntentDetector
from .interpret.planner import Plan, Planner
from .interpret.state import DialogueState, Turn
from .llm import LLM
from .mediator import InProcessMediator
from .selection import ToolSelector
from .transactions import Executor, ValidationError

HELP = ("Je pilote des classeurs Excel (lire, filtrer, trier, sommes et moyennes, colonnes calculées, ajout de lignes) "
        "et un réseau professionnel simulé (rechercher des profils, rédiger et envoyer des messages, inviter).")


@dataclass
class Reply:
    text: str
    status: str  # done | needs_confirmation | rejected | failed | info
    plan: list[dict] | None = None
    results: dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""


class Agent:
    def __init__(self, workdir: str = ".", llm: LLM | None = None, catalog: Catalog | None = None,
                 mediator=None, trace_path: str | None = None, auto_confirm: bool = False) -> None:
        self.catalog = catalog or build_default_catalog(workdir)
        self.llm = llm
        self.selector = ToolSelector(self.catalog, llm)
        self.intent = IntentDetector(self.selector, llm)
        self.planner = Planner(self.selector, llm)
        self.state = DialogueState()
        self.tracer = Tracer(path=trace_path)
        self.mediator = mediator or InProcessMediator(self.catalog)
        self.executor = Executor(self.catalog, self.mediator, self.tracer, self.tracer.session_id)
        self.auto_confirm = auto_confirm

    # ------------------------------------------------------------------ public
    def handle(self, text: str) -> Reply:
        self.tracer.new_trace()
        with self.tracer.span("turn", "handle", user=text):
            reply = self._handle(text)
        reply.trace_id = self.tracer.trace_id
        self.state.history.append(Turn(text, reply.text, reply.plan))
        return reply

    def replay(self, messages: list[str]) -> list[Reply]:
        return [self.handle(m) for m in messages]

    # ----------------------------------------------------------------- private
    def _handle(self, text: str) -> Reply:
        with self.tracer.span("intent", "detect") as sp:
            intent = self.intent.detect(text)
            sp.attrs.update(label=intent.label, confidence=round(intent.confidence, 3))

        if intent.label == "help":
            return Reply(HELP, "info")
        if intent.label == "confirm":
            if not self.state.pending:
                return Reply("Il n'y a aucune action en attente de confirmation.", "info")
            plan, self.state.pending = self.state.pending, None
            return self._execute(plan)
        if intent.label == "cancel":
            had = self.state.pending is not None
            self.state.pending = None
            return Reply("Action annulée, rien n'a été exécuté." if had else "D'accord.", "info")
        if intent.label == "undo":
            if not self.state.undo_stack:
                return Reply("Il n'y a rien à annuler (les messages déjà envoyés ne peuvent pas être annulés).", "info")
            names = self.executor.undo(self.state.undo_stack.pop())
            return Reply(f"J'ai annulé la dernière action ({', '.join(names)}).", "done")
        if intent.label == "out_of_scope":
            return Reply("Cette demande sort de mon périmètre : je préfère ne rien faire plutôt qu'une action erronée. " + HELP,
                         "rejected")

        with self.tracer.span("plan", "rewoo") as sp:
            plan = self.planner.plan(text, self.state)
            sp.attrs.update(source=plan.source, steps=plan.to_json())
        if not plan.steps:
            return Reply("Je n'ai pas trouvé d'action correspondant à cette demande. Pouvez-vous préciser le fichier, la colonne ou la personne ?",
                         "rejected", [])
        try:
            self.executor.dry_validate(plan)
        except (ValidationError, KeyError) as e:
            return Reply(f"Paramètres incomplets ou invalides : {e}", "failed", plan.to_json())

        side = self.executor.needs_confirmation(plan)
        if side and not self.auto_confirm:
            self.state.pending = plan
            return Reply(f"Ce plan modifie des données ({', '.join(side)}) :\n{self._describe(plan)}\nConfirmez-vous ? (oui / non)",
                         "needs_confirmation", plan.to_json())
        return self._execute(plan)

    def _execute(self, plan: Plan) -> Reply:
        res = self.executor.run(plan)
        if not res.ok:
            undone = f" J'ai annulé les étapes déjà faites ({', '.join(res.compensated)})." if res.compensated else ""
            return Reply(f"Échec à l'étape {res.failed_step} : {res.error}.{undone}", "failed", plan.to_json(), res.results)
        if res.compensations:
            self.state.undo_stack.append(res.compensations)
        self.state.update_from_results(res.results, plan)
        with self.tracer.span("answer", "solve"):
            text = self._solve(plan, res.results)
        return Reply(text, "done", plan.to_json(), res.results)

    def _describe(self, plan: Plan) -> str:
        return "\n".join(f"  {s.id}. {s.tool}({json.dumps(s.args, ensure_ascii=False)})" for s in plan.steps)

    def _solve(self, plan: Plan, results: dict[str, Any]) -> str:
        """ReWOO solver: natural-language answer from the plan evidence."""
        if self.llm:
            try:
                ev = json.dumps({s.id: {"tool": s.tool, "result": results[s.id]} for s in plan.steps}, ensure_ascii=False, default=str)
                out, u = self.llm.complete("Réponds en français, en 1 à 3 phrases, à partir des résultats d'outils fournis.",
                                           f"Historique:\n{self.state.context()}\nRésultats:\n{ev[:6000]}")
                return out.strip()
            except Exception:
                pass
        parts = [_render(s.tool, results[s.id]) for s in plan.steps]
        return " ".join(p for p in parts if p)


def _render(tool: str, r: dict) -> str:
    if tool == "excel_aggregate":
        names = {"sum": "La somme", "mean": "La moyenne", "min": "Le minimum", "max": "Le maximum", "count": "Le nombre de valeurs"}
        v = round(r["value"], 2) if isinstance(r["value"], float) else r["value"]
        where = f" (lignes où {r['where']})" if r.get("where") else ""
        return f"{names[r['op']]} de la colonne {r['column']}{where} vaut {v}."
    if tool == "excel_filter_rows":
        return f"{r['count']} ligne(s) correspondent."
    if tool == "excel_read_rows":
        return f"Le classeur contient {r['total_rows']} ligne(s), colonnes : {', '.join(r['columns'])}."
    if tool == "excel_add_formula_column":
        return f"Colonne {r['column']} ajoutée (colonne {r['letter']})."
    if tool == "excel_append_row":
        return f"Ligne ajoutée (ligne {r['row']})."
    if tool == "excel_sort_rows":
        return f"Lignes triées par {r['sorted_by']}{' (décroissant)' if r['descending'] else ''}."
    if tool == "excel_create_workbook":
        return f"Classeur {r['created']} créé avec les colonnes {', '.join(map(str, r['columns']))}."
    if tool == "excel_list_sheets":
        return f"Feuilles : {', '.join(r['sheets'])}."
    if tool == "li_search_people":
        who = ", ".join(f"{p['name']} ({p['title']}, {p['company']})" for p in r["results"][:5])
        return f"{r['count']} profil(s) trouvé(s) : {who}." if r["count"] else "Aucun profil trouvé."
    if tool == "li_draft_message":
        return f"Brouillon {r['draft_id']} prêt pour {r['to']}."
    if tool == "li_send_message":
        return f"Message envoyé à {r['sent_to']}."
    if tool == "li_connect":
        return f"Invitation envoyée à {r['connected']}."
    if tool == "li_list_sent":
        return f"{len(r['sent'])} message(s) envoyé(s)."
    return json.dumps(r, ensure_ascii=False, default=str)[:200]
