"""Light LoRA fine-tuning of a small instruct model on the planner dataset (exploration).

Requires a GPU and: pip install torch transformers peft datasets trl
    python -m finetune.lora_train --data finetune/sft.jsonl --model Qwen/Qwen2.5-0.5B-Instruct
The adapter is saved in finetune/lora-planner; serve it (e.g. vLLM) behind an OpenAI-compatible
endpoint and pass --model to the CLI / evaluation to compare it with the base model.
"""
from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="finetune/sft.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="finetune/lora-planner")
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()

    from datasets import load_dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    ds = load_dataset("json", data_files=a.data, split="train")
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    cfg = SFTConfig(output_dir=a.out, num_train_epochs=a.epochs, per_device_train_batch_size=4,
                    learning_rate=2e-4, logging_steps=5, save_strategy="epoch")
    trainer = SFTTrainer(model=a.model, train_dataset=ds, peft_config=lora, args=cfg)
    trainer.train()
    trainer.save_model(a.out)


if __name__ == "__main__":
    main()
