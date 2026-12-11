"""Build a supervised fine-tuning dataset (instruction -> ReWOO plan) from validated sessions.

Each successful evaluation turn becomes one chat example; the target is the JSON plan. The file can
feed `lora_train.py` (LoRA on a small instruct model) to specialise the planner on the tool catalog.

    python -m finetune.export_sft --out finetune/sft.jsonl
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from eval.run_eval import HERE as EVAL_DIR, fixture
from nlpilot import Agent
from nlpilot.tools.linkedin_sim import NET

SYSTEM = "Tu es le planificateur ReWOO d'un agent qui pilote Excel et un réseau professionnel. Réponds avec le plan JSON."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="finetune/sft.jsonl")
    a = ap.parse_args()
    scenarios = json.loads((EVAL_DIR / "scenarios.json").read_text(encoding="utf-8"))
    n = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        for sc in scenarios:
            tmp = Path(tempfile.mkdtemp())
            fixture(tmp)
            NET.reset()
            agent = Agent(str(tmp), auto_confirm=True)
            for t in sc["turns"]:
                r = agent.handle(t["user"])
                if r.status == "done" and r.plan:
                    plan = [{k: s[k] for k in ("id", "tool", "args")} for s in r.plan]
                    fh.write(json.dumps({"messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": t["user"]},
                        {"role": "assistant", "content": json.dumps({"steps": plan}, ensure_ascii=False)}]},
                        ensure_ascii=False) + "\n")
                    n += 1
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"{n} examples -> {a.out}")


if __name__ == "__main__":
    main()
