import pytest
from openpyxl import Workbook, load_workbook

from nlpilot import Agent
from nlpilot.catalog import build_default_catalog
from nlpilot.interpret.planner import resolve
from nlpilot.selection import ToolSelector
from nlpilot.tools.linkedin_sim import NET
from nlpilot.transactions import ValidationError, validate


@pytest.fixture
def wd(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.append(["Produit", "Region", "Prix", "Quantite"])
    for r in [["A", "Nord", 10, 3], ["B", "Sud", 20, 1], ["C", "Nord", 5, 10]]:
        ws.append(r)
    wb.save(tmp_path / "ventes.xlsx")
    NET.reset()
    return tmp_path


def test_aggregate_with_filter(wd):
    r = Agent(str(wd)).handle("Quelle est la moyenne de la colonne Prix dans ventes.xlsx pour Region = Nord ?")
    assert r.status == "done" and "7.5" in r.text


def test_side_effect_requires_confirmation_then_runs(wd):
    a = Agent(str(wd))
    assert a.handle("Ajoute une colonne Total = Prix * Quantite dans ventes.xlsx").status == "needs_confirmation"
    assert load_workbook(wd / "ventes.xlsx").active.max_column == 4  # nothing executed yet
    assert a.handle("oui").status == "done"
    assert load_workbook(wd / "ventes.xlsx").active["E2"].value == "=C2 * D2"


def test_undo_restores_snapshot(wd):
    a = Agent(str(wd), auto_confirm=True)
    a.handle("Trie ventes.xlsx par Prix décroissant")
    assert load_workbook(wd / "ventes.xlsx").active["A2"].value == "B"
    a.handle("annule")
    assert load_workbook(wd / "ventes.xlsx").active["A2"].value == "A"


def test_saga_compensation_on_failure(wd):
    """create workbook succeeds, the next step fails -> the created file is removed."""
    a = Agent(str(wd), auto_confirm=True)
    from nlpilot.interpret.planner import Plan, Step
    plan = Plan([Step("E1", "excel_create_workbook", {"file": "x.xlsx", "columns": ["A"]}),
                 Step("E2", "excel_aggregate", {"file": "x.xlsx", "column": "Inconnue"})])
    res = a.executor.run(plan)
    assert not res.ok and res.compensated == ["excel_create_workbook"]
    assert not (wd / "x.xlsx").exists()


def test_idempotency_no_double_send(wd):
    a = Agent(str(wd), auto_confirm=True)
    from nlpilot.interpret.planner import Plan, Step
    plan = Plan([Step("E1", "li_connect", {"person_id": "p1"})])
    a.executor.run(plan)
    a.executor.run(plan)
    calls = [s for s in a.tracer.spans if s.kind == "tool" and s.name == "li_connect"]
    assert calls[1].attrs.get("idempotent_hit")


def test_rejection_out_of_scope(wd):
    assert Agent(str(wd)).handle("Quelle est la météo à Paris demain ?").status == "rejected"


def test_validation():
    spec = build_default_catalog(".").get("excel_aggregate")
    with pytest.raises(ValidationError):
        validate(spec, {"file": "a.xlsx"})
    with pytest.raises(ValidationError):
        validate(spec, {"file": "a.xlsx", "column": "x", "op": "median"})


def test_reference_resolution():
    assert resolve("#E1.results.0.id", {"E1": {"results": [{"id": "p4"}]}}) == "p4"


def test_hybrid_selection_ranks_relevant_tool():
    sel = ToolSelector(build_default_catalog("."))
    assert sel.select("envoie un message privé à ce recruteur", k=3)[0][0] in {"li_send_message", "li_draft_message"}
    assert "excel_aggregate" in [n for n, _ in sel.select("calcule la moyenne des prix", k=3)]


def test_multi_turn_people_reference(wd):
    a = Agent(str(wd))
    a.handle("Cherche des recruteurs à Lyon")
    r = a.handle("écris un message au premier : Bonjour, je recherche un stage de fin d'études en IA.")
    assert r.status == "done" and r.plan[0]["args"]["person_id"] == "p6"


def test_tracing_metrics(wd):
    a = Agent(str(wd))
    a.handle("Affiche ventes.xlsx")
    m = a.tracer.metrics()
    assert m["turns"] == 1 and m["tools"]["excel_read_rows"]["calls"] == 1
