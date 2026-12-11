"""Intent detection and out-of-scope rejection."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..llm import LLM, parse_json
from ..selection import ToolSelector, norm

META = {
    "confirm": r"^(oui|ok|d'accord|vas-y|confirme|go|valide)\b",
    "cancel": r"^(non|stop|laisse tomber|abandonne)\b",
    "undo": r"\b(annule|reviens en arriere|undo|defais)\b",
    "help": r"\b(aide|que sais-tu faire|tu peux faire quoi)\b",
}
DOMAIN = {
    "excel": r"\.xlsx|classeur|excel|tableur|colonne|ligne|feuille|somme|moyenne|trie|filtre",
    "linkedin": r"linkedin|profil|recruteu|message|connexion|connecte|reseau|contact|cherche des|trouve des",
}


@dataclass
class Intent:
    label: str  # excel | linkedin | mixed | confirm | cancel | undo | help | out_of_scope
    confidence: float
    reason: str = ""


class IntentDetector:
    def __init__(self, selector: ToolSelector, llm: LLM | None = None, reject_threshold: float = 0.25) -> None:
        self.selector = selector
        self.llm = llm
        self.th = reject_threshold

    def detect(self, text: str) -> Intent:
        t = norm(text.strip())
        for label, pat in META.items():
            if re.search(pat, t):
                return Intent(label, 1.0, "meta pattern")
        if self.llm:
            try:
                return self._llm(text)
            except Exception:
                pass
        hits = [d for d, pat in DOMAIN.items() if re.search(pat, t)]
        best = max(self.selector.semantic(text).values())
        if not hits and best < self.th:
            return Intent("out_of_scope", 1 - best, f"no domain cue, best tool similarity {best:.2f}")
        if not hits:
            hits = [self.selector.catalog.get(self.selector.select(text, 1)[0][0]).family]
        return Intent("mixed" if len(hits) > 1 else hits[0], min(1.0, 0.5 + best), "rules")

    def _llm(self, text: str) -> Intent:
        sys = ("Tu détectes l'intention d'une demande adressée à un agent qui pilote Excel et un réseau professionnel. "
               "Labels: excel, linkedin, mixed, out_of_scope. Réponds en JSON {\"label\":..., \"confidence\":0-1, \"reason\":...}.")
        out, _ = self.llm.complete(sys, text, json_mode=True)
        d = parse_json(out)
        return Intent(d["label"], float(d.get("confidence", 0.5)), d.get("reason", "llm"))
