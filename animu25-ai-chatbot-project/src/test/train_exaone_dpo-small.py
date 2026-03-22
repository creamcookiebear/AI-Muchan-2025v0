import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from peft import PeftModel, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

MODEL_ID = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"

DATA_DIR = "/workspace/data"
DPO_JSONL = os.path.join(DATA_DIR, "dpo_pairs.jsonl")
ANCHOR_PATH = os.path.join(DATA_DIR, "anchor.txt")
LORE_PATH = os.path.join(DATA_DIR, "lore.txt")

SFT_ADAPTER_DIR = "/workspace/out/exaone_sft_qlora-small"

OUTPUT_DIR = "/workspace/out/exaone_dpo_qlora-small"

LORE_PROB = 0.35

MAX_PROMPT_LEN = 1024
MAX_LEN = 2048

PER_DEVICE_TRAIN_BATCH = 8
GRAD_ACCUM = 1
LR = 5e-6
EPOCHS = 1

SAVE_STEPS = 30
LOG_STEPS = 5
SAVE_TOTAL_LIMIT = 3

BETA = 0.1

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


ANCHOR_SPEC = read_text(ANCHOR_PATH)
LORE_SPEC = read_text(LORE_PATH)


def build_system_text(include_lore: bool) -> str:
    if include_lore:
        return f"[ANCHOR]\n{ANCHOR_SPEC}\n\n[LORE]\n{LORE_SPEC}"
    return f"[ANCHOR]\n{ANCHOR_SPEC}"


def make_dpo_row(example: Dict[str, Any], tokenizer: AutoTokenizer) -> Dict[str, str]:
    """
    input: {
      "messages":[{"role":"user","content":...}, ...],
      "chosen": "...",      # assistant content only
      "rejected": "..."     # assistant content only
    }

    output for TRL DPOTrainer:
      {
        "prompt": <string>,
        "chosen": <string>,
        "rejected": <string>
      }
    """
    msgs = example["messages"]
    include_lore = random.random() < LORE_PROB

    system_msg = {"role": "system", "content": build_system_text(include_lore)}
    prompt_msgs = [system_msg] + msgs

    prompt_str = tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=True,
    )

    return {
        "prompt": prompt_str,
        "chosen": example["chosen"],
        "rejected": example["rejected"],
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = load_dataset("json", data_files={"train": DPO_JSONL})
    train_ds = ds["train"].map(
        lambda ex: make_dpo_row(ex, tokenizer),
        remove_columns=ds["train"].column_names,
        desc="Formatting DPO rows (prompt/chosen/rejected) with anchor/lore in system",
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=bnb_config,
    )

    base_model = prepare_model_for_kbit_training(base_model)

    model = PeftModel.from_pretrained(
        base_model,
        SFT_ADAPTER_DIR,
        is_trainable=True,
    )

    base_ref = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=bnb_config,
    )
    base_ref = prepare_model_for_kbit_training(base_ref)
    ref_model = PeftModel.from_pretrained(
        base_ref,
        SFT_ADAPTER_DIR,
        is_trainable=False,
    )
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    args = DPOConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        fp16=False,
        logging_steps=LOG_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        report_to="none",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        remove_unused_columns=False,
        seed=SEED,
        beta=BETA,
        max_prompt_length=MAX_PROMPT_LEN,
        max_length=MAX_LEN,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=args,
        train_dataset=train_ds,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Done. Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
