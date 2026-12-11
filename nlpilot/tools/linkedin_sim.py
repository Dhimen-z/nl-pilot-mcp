"""Simulated professional-network environment ("LinkedIn-like").

No real LinkedIn account is touched: the agent acts on an in-memory sandbox, which makes the
side effects (sending a message, connecting) observable and testable.
"""
from __future__ import annotations

import itertools

from ..catalog import Param, ToolSpec

PEOPLE = [
    {"id": "p1", "name": "Claire Martin", "title": "Data Scientist", "company": "Michelin", "city": "Clermont-Ferrand", "skills": ["python", "ml"]},
    {"id": "p2", "name": "Yassine Benali", "title": "ML Engineer", "company": "Capgemini", "city": "Lyon", "skills": ["llm", "mlops"]},
    {"id": "p3", "name": "Julie Bernard", "title": "Talent Acquisition", "company": "Sopra Steria", "city": "Paris", "skills": ["recrutement"]},
    {"id": "p4", "name": "Thomas Petit", "title": "Data Scientist", "company": "EDF", "city": "Lyon", "skills": ["python", "séries temporelles"]},
    {"id": "p5", "name": "Sarah Haddad", "title": "Responsable IA", "company": "Atos", "city": "Lyon", "skills": ["llm", "agents"]},
    {"id": "p6", "name": "Lucas Moreau", "title": "Talent Acquisition", "company": "Capgemini", "city": "Lyon", "skills": ["recrutement"]},
]


class Network:
    def __init__(self) -> None:
        self.drafts: dict[str, dict] = {}
        self.sent: list[dict] = []
        self.connections: set[str] = set()
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self.__init__()


NET = Network()


def specs() -> list[ToolSpec]:
    def search_people(title: str = "", city: str = "", company: str = "") -> dict:
        res = [p for p in PEOPLE
               if title.lower() in p["title"].lower() and city.lower() in p["city"].lower()
               and company.lower() in p["company"].lower()]
        return {"results": res, "count": len(res)}

    def get_profile(person_id: str) -> dict:
        for p in PEOPLE:
            if p["id"] == person_id:
                return p
        raise KeyError(f"unknown person {person_id}")

    def draft_message(person_id: str, text: str) -> dict:
        get_profile(person_id)
        did = f"d{next(NET._ids)}"
        NET.drafts[did] = {"to": person_id, "text": text}
        return {"draft_id": did, "to": person_id}

    def delete_draft(draft_id: str) -> dict:
        NET.drafts.pop(draft_id, None)
        return {"deleted": draft_id}

    def send_message(draft_id: str) -> dict:
        if draft_id not in NET.drafts:
            raise KeyError(f"unknown draft {draft_id}")
        msg = NET.drafts.pop(draft_id)
        NET.sent.append(msg)
        return {"sent_to": msg["to"]}

    def connect(person_id: str) -> dict:
        get_profile(person_id)
        NET.connections.add(person_id)
        return {"connected": person_id}

    def list_sent() -> dict:
        return {"sent": NET.sent}

    F = "linkedin"
    pid = Param("person_id", "str", "identifiant du profil")
    return [
        ToolSpec("li_search_people", "Rechercher des personnes sur le réseau professionnel par poste, ville ou entreprise",
                 [Param("title", "str", "intitulé de poste", required=False), Param("city", "str", "ville", required=False), Param("company", "str", "entreprise", required=False)],
                 search_people, F, tags=["chercher", "trouver", "profils", "recruteurs", "contacts", "linkedin"], related=["li_get_profile", "li_draft_message"]),
        ToolSpec("li_get_profile", "Afficher le profil détaillé d'une personne", [pid], get_profile, F, tags=["profil", "détails", "linkedin"], related=["li_draft_message"]),
        ToolSpec("li_draft_message", "Rédiger un brouillon de message privé à une personne", [pid, Param("text", "str", "contenu du message")],
                 draft_message, F, side_effect=False, compensate="li_delete_draft", tags=["écrire", "message", "brouillon", "linkedin"], related=["li_send_message"]),
        ToolSpec("li_delete_draft", "Supprimer un brouillon de message", [Param("draft_id", "str", "identifiant du brouillon")], delete_draft, F, tags=["supprimer", "brouillon"]),
        ToolSpec("li_send_message", "Envoyer un brouillon de message privé", [Param("draft_id", "str", "identifiant du brouillon")],
                 send_message, F, side_effect=True, tags=["envoyer", "message", "linkedin"]),
        ToolSpec("li_connect", "Envoyer une demande de connexion à une personne", [pid], connect, F, side_effect=True, tags=["inviter", "connexion", "réseau", "linkedin"]),
        ToolSpec("li_list_sent", "Lister les messages envoyés", [], list_sent, F, tags=["messages", "historique", "envoyés"]),
    ]
