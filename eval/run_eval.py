"""Evaluation protocol: scenario success rate, tool-selection accuracy, rejection quality
and robustness to noisy inputs (typos). Also exports an annotation sheet (CSV).

    python -m eval.run_eval                       # rule-based interpretation (offline)
    python -m eval.run_eval --model qwen2.5:7b    # any OpenAI-compatible endpoint (Ollama...)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import tempfile
from pathlib import Path

from openpyxl import Workbook

from nlpilot import Agent
from nlpilot.llm import OpenAICompatLLM
from nlpilot.tools.linkedin_sim import NET

HERE = Path(__file__).parent


def fixture(workdir: Path) -> None:
    wb = Workbook()
    ws = wb.active
    ws.append(["Produit", "Region", "Prix", "Quantite"])
    for r in [["A", "Nord", 10, 3], ["B", "Sud", 20, 1], ["C", "Nord", 5, 10], ["D", "Est", 8, 4]]:
        ws.append(r)
    wb.save(workdir / "ventes.xlsx")


def noisy(text: str, rng: random.Random, rate: float = 0.06) -> str:
    """Character-level noise (swap / drop / duplicate) on letters, keeping file names intact."""
    out = []
    protected = set()
    for tok in text.split():
        if ".xlsx" in tok or tok[:1].isupper():
            protected.add(tok)
    for tok in text.split():
        if tok in protected or len(tok) < 4:
            out.append(tok)
            continue
        chars = list(tok)
        for i in range(1, len(chars) - 1):
            if rng.random() < rate:
                op = rng.choice(["swap", "drop", "dup"])
                if op == "swap":
                    chars[i], chars[i + 1] = chars[i + 1], chars[i]
                elif op == "drop":
                    chars[i] = ""
                else:
                    chars[i] = chars[i] * 2
        out.append("".join(chars))
    return " ".join(out)


def run(scenarios, llm=None, noise_seed: int | None = None, annotate: list | None = None) -> dict:
    rng = random.Random(noise_seed)
    stats = {"scenarios": 0, "success": 0, "turns": 0, "turns_ok": 0, "tool_ok": 0, "tool_total": 0,
             "rej_tp": 0, "rej_fp": 0, "rej_fn": 0}
    for sc in scenarios:
        tmp = Path(tempfile.mkdtemp())
        fixture(tmp)
        NET.reset()
        agent = Agent(str(tmp), llm=llm)
        ok_all = True
        for turn in sc["turns"]:
            user = noisy(turn["user"], rng) if noise_seed is not None and len(turn["user"].split()) > 2 else turn["user"]
            r = agent.handle(user)
            exp = turn["expect"]
            used = [s["tool"] for s in (r.plan or [])] if r.status in ("done", "failed") else []
            ok = True
            if "tools" in exp:
                stats["tool_total"] += 1
                hit = used == exp["tools"]
                stats["tool_ok"] += hit
                ok &= hit
            if "status" in exp:
                ok &= r.status == exp["status"]
            if "answer_contains" in exp:
                ok &= exp["answer_contains"] in r.text
            exp_rej = exp.get("status") == "rejected"
            stats["rej_tp"] += exp_rej and r.status == "rejected"
            stats["rej_fn"] += exp_rej and r.status != "rejected"
            stats["rej_fp"] += (not exp_rej) and r.status == "rejected"
            stats["turns"] += 1
            stats["turns_ok"] += ok
            ok_all &= ok
            if annotate is not None:
                annotate.append({"scenario": sc["id"], "user": user, "status": r.status, "plan": json.dumps(r.plan, ensure_ascii=False),
                                 "answer": r.text, "auto_ok": ok, "human_ok": "", "comment": ""})
        stats["scenarios"] += 1
        stats["success"] += ok_all
        shutil.rmtree(tmp, ignore_errors=True)
    p = stats["rej_tp"] / max(1, stats["rej_tp"] + stats["rej_fp"])
    rc = stats["rej_tp"] / max(1, stats["rej_tp"] + stats["rej_fn"])
    return {"task_success_rate": stats["success"] / stats["scenarios"], "turn_accuracy": stats["turns_ok"] / stats["turns"],
            "tool_selection_accuracy": stats["tool_ok"] / max(1, stats["tool_total"]),
            "rejection_precision": p, "rejection_recall": rc, **stats}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--noise-seeds", type=int, default=5)
    ap.add_argument("--annotations", default=str(HERE / "annotations.csv"))
    a = ap.parse_args()
    llm = OpenAICompatLLM(a.model) if a.model else None
    sc = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    rows: list = []
    clean = run(sc, llm, annotate=rows)
    noisy_runs = [run(sc, llm, noise_seed=s) for s in range(a.noise_seeds)]
    robust = sum(r["task_success_rate"] for r in noisy_runs) / max(1, len(noisy_runs))
    with open(a.annotations, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = {"clean": {k: round(v, 3) if isinstance(v, float) else v for k, v in clean.items()},
              "noisy_task_success_rate": round(robust, 3), "annotation_sheet": a.annotations}
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
