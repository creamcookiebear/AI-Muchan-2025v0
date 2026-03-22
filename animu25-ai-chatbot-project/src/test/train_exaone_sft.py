import os
import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_ID = "LGAI-EXAONE/EXAONE-3.5-32B-Instruct"

DATA_DIR = "/workspace/data"
SFT_JSONL = os.path.join(DATA_DIR, "sft.jsonl")
ANCHOR_PATH = os.path.join(DATA_DIR, "anchor.txt")
LORE_PATH = os.path.join(DATA_DIR, "lore.txt")

OUTPUT_DIR = "/workspace/out/exaone_sft_qlora"

LORE_PROB = 0.35

MAX_SEQ_LEN = 2048
PER_DEVICE_TRAIN_BATCH = 6
GRAD_ACCUM = 1
LR = 2e-4
EPOCHS = 1
SAVE_STEPS = 100
LOG_STEPS = 10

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


def _encode_chat_and_mask_labels(
    tokenizer: AutoTokenizer,
    messages: List[Dict[str, str]],
    max_length: int,
) -> Dict[str, torch.Tensor]:
    enc = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_tensors="pt",
    )
    input_ids = enc[0]

    labels = torch.full_like(input_ids, fill_value=-100)

    prefix_msgs: List[Dict[str, str]] = []
    for m in messages:
        prefix_msgs.append(m)
        if m["role"] != "assistant":
            continue

        prev_msgs = prefix_msgs[:-1]
        prev_ids = tokenizer.apply_chat_template(
            prev_msgs,
            tokenize=True,
            add_generation_prompt=False,
            return_tensors="pt",
        )[0]

        cur_ids = tokenizer.apply_chat_template(
            prefix_msgs,
            tokenize=True,
            add_generation_prompt=False,
            return_tensors="pt",
        )[0]

        start = prev_ids.numel()
        end = cur_ids.numel()

        labels[start:end] = input_ids[start:end]

    if input_ids.numel() > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    attn_mask = torch.ones_like(input_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": attn_mask,
        "labels": labels,
    }


@dataclass
class DataCollatorForCausalLM:
    tokenizer: AutoTokenizer
    pad_to_multiple_of: Optional[int] = 8

    def __call__(
        self, features: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:

        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        labels = [f["labels"] for f in features]

        batch = self.tokenizer.pad(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            padding=True,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )

        max_len = batch["input_ids"].shape[1]
        padded_labels = torch.full(
            (len(labels), max_len),
            fill_value=-100,
            dtype=torch.long,
        )

        for i, lab in enumerate(labels):

            if isinstance(lab, list):
                lab = torch.tensor(lab, dtype=torch.long)
            elif not torch.is_tensor(lab):
                lab = torch.tensor(lab, dtype=torch.long)

            seq_len = min(lab.numel(), max_len)
            padded_labels[i, :seq_len] = lab[:seq_len]

        batch["labels"] = padded_labels
        return batch


def make_features(example: Dict[str, Any], tokenizer: AutoTokenizer) -> Dict[str, Any]:
    """
    example은 sft.jsonl의 한 줄.
    기대 포맷:
      {"messages":[{"role":"user","content":...}, {"role":"assistant","content":...}, ...], ...}
    """
    msgs = example["messages"]
    include_lore = random.random() < LORE_PROB

    system_msg = {"role": "system", "content": build_system_text(include_lore)}
    full_msgs = [system_msg] + msgs

    return _encode_chat_and_mask_labels(
        tokenizer=tokenizer,
        messages=full_msgs,
        max_length=MAX_SEQ_LEN,
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = load_dataset("json", data_files={"train": SFT_JSONL})
    train_ds = ds["train"]

    train_ds = train_ds.map(
        lambda ex: make_features(ex, tokenizer),
        remove_columns=train_ds.column_names,
        desc="Tokenizing with anchor/lore in system",
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=bnb_config,
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        bf16=True,
        fp16=False,
        logging_steps=LOG_STEPS,
        save_steps=SAVE_STEPS,
        save_strategy="steps",
        save_total_limit=3,
        save_safetensors=True,
        report_to="none",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        seed=SEED,
    )

    collator = DataCollatorForCausalLM(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Done. Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
