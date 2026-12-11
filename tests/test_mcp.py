"""End-to-end through a real MCP stdio server process."""
from openpyxl import Workbook

from nlpilot import Agent
from nlpilot.mediator import MCPMediator


def test_agent_over_mcp(tmp_path):
    wb = Workbook()
    wb.active.append(["Prix"])
    for v in (1, 2, 3):
        wb.active.append([v])
    wb.save(tmp_path / "t.xlsx")
    med = MCPMediator(str(tmp_path))
    try:
        assert "excel_aggregate" in med.list_tools()
        r = Agent(str(tmp_path), mediator=med).handle("Quelle est la somme de la colonne Prix dans t.xlsx ?")
        assert r.status == "done" and "6" in r.text
    finally:
        med.close()
