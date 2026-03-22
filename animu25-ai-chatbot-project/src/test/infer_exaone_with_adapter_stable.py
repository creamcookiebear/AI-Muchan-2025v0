import re
import argparse
import random
from dataclasses import dataclass
from typing import List, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

adapter_dir = "./checkpoints/exaone_dpo_qlora"
anchor_path = "./prompts/anchor.txt"
lore_path = "./prompts/lore.txt"
model_id = "LGAI-EXAONE/EXAONE-3.5-32B-Instruct"
max_new_tokens = 512
temperature = 0.7
top_p = 0.9
repetition_penalty = 1.05
use_lore_prob = 0.35
lore_prob = 0.20

deterministic_lore = False
seed = 42


def read_text(path: str) -> str:
    if not path:
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def sanitize_text(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8")


def build_eos_token_ids(tok: AutoTokenizer) -> List[int]:
    eos_ids = []
    if tok.eos_token_id is not None:
        eos_ids.append(int(tok.eos_token_id))

    for s in ["[|endofturn|]", "<|endofturn|>", "<|eot_id|>"]:
        tid = tok.convert_tokens_to_ids(s)
        if tid is None:
            continue
        if tok.unk_token_id is not None and tid == tok.unk_token_id:
            continue
        eos_ids.append(int(tid))

    return list(dict.fromkeys(eos_ids))


def extract_assistant_span(raw_decoded: str) -> str:
    text = raw_decoded.strip()
    text = text.replace("[|assistant|]", "", 1).strip()
    text = text.replace("<|assistant|>", "", 1).strip()
    text = re.sub(
        r"(\[\|endofturn\|\]|\<\|endofturn\|\>|\<\|eot_id\|\>|\<\|eos\|\>)\s*$",
        "",
        text,
    ).strip()
    return text


def postprocess_for_display(text: str) -> str:
    t = text
    t = re.sub(r"\[\|.*?\|\]", "", t)
    t = re.sub(r"<\|.*?\|>", "", t)

    t = t.replace("{{user}}", "당신")
    t = t.replace("{{assistant}}", "")
    t = re.sub(r"\{\{+|\}\}+", "", t)

    t = re.sub(
        r"```status\s*(.*?)```",
        lambda m: "\n\n[상태]\n" + m.group(1).strip() + "\n",
        t,
        flags=re.S,
    )
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


@dataclass
class InjectSpec:
    anchor: str
    lore: str
    lore_prob: float = 0.10
    seed: int = 42

    def __post_init__(self):
        random.seed(self.seed)

    def build_injection_block(self, turn_key: Optional[str] = None) -> str:
        """
        매 턴마다 user 입력 앞에 prepend될 block.
        anchor는 항상 포함.
        lore는 lore_prob 확률로 포함.
        """
        chunks = []
        if self.anchor:
            chunks.append(f"[ANCHOR]\n{self.anchor}")

        use_lore = False
        if self.lore and self.lore_prob > 0:

            use_lore = random.random() < self.lore_prob

        if use_lore:
            chunks.append(f"[LORE]\n{self.lore}")

        return "\n\n".join(chunks).strip()


@torch.inference_mode()
def main():
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="LGAI-EXAONE/EXAONE-3.5-32B-Instruct")
    parser.add_argument("--adapter_dir", required=True)
    parser.add_argument("--anchor_path", required=True)
    parser.add_argument("--lore_path", default="")
    parser.add_argument("--lore_prob", type=float, default=0.10)  # 낮은 확률
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    """
    random.seed(seed)
    torch.manual_seed(seed)

    anchor = read_text(anchor_path)
    lore = read_text(lore_path)
    injector = InjectSpec(anchor=anchor, lore=lore, lore_prob=lore_prob, seed=seed)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    eos_ids = build_eos_token_ids(tok)
    pad_id = tok.pad_token_id

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=bnb_config,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()

    print("\n=== Ready. Type your message. (/reset, /exit) ===\n")
    history: List[Dict[str, str]] = []

    while True:
        user = input("당신: ").strip()
        user = sanitize_text(user)
        if not user:
            continue
        cmd = user.lower()
        if cmd in ("/exit", "/quit"):
            break
        if cmd == "/reset":
            history = []
            print("(history cleared)\n")
            continue

        inject_block = injector.build_injection_block()
        user_with_inject = f"{inject_block}\n\n[USER]\n{user}".strip()

        system_msg = {
            "role": "system",
            "content": "You are EXAONE model from LG AI Research, a helpful assistant.",
        }

        messages = (
            [system_msg] + history + [{"role": "user", "content": user_with_inject}]
        )

        prompt_text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tok(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(model.device)
        attention_mask = enc["attention_mask"].to(model.device)

        do_sample = temperature is not None and temperature > 0.0
        gen = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=(temperature if do_sample else None),
            top_p=(top_p if do_sample else None),
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
            use_cache=True,
        )

        prompt_len = input_ids.shape[1]
        gen_only = gen[0, prompt_len:]
        raw = tok.decode(
            gen_only, skip_special_tokens=False, clean_up_tokenization_spaces=True
        )
        raw = extract_assistant_span(raw)

        shown = postprocess_for_display(raw)
        print(f"\n뮤쨩: {shown}\n")

        history.append({"role": "user", "content": user_with_inject})
        history.append({"role": "assistant", "content": raw})


if __name__ == "__main__":
    main()
