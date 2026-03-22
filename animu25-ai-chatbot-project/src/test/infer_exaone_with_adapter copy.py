import os
import argparse
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


def read_text(path: str) -> str:
    if not path:
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


adapter_dir = "./checkpoints/exaone_dpo_qlora"
anchor_path = "./prompts/anchor.txt"
lore_path = "./prompts/lore.txt"
model_id = "LGAI-EXAONE/EXAONE-3.5-32B-Instruct"
max_new_tokens = 512
temperature = 0.7
top_p = 0.9
repetition_penalty = 1.05
use_lore_prob = 0.35


def sanitize_text(text: str) -> str:
    return text.encode("utf-8", errors="replace").decode("utf-8")


import re


def postprocess_output(text: str) -> str:

    text = re.sub(r"\[\|.*?\|\]", "", text)
    text = re.sub(r"<\|.*?\|>", "", text)

    text = text.replace("{{user}}", "당신")
    text = text.replace("{{assistant}}", "")

    text = re.sub(r"\{\{+|\}\}+", "", text)

    text = re.sub(
        r"```status\s*(.*?)```",
        lambda m: "\n\n[상태]\n" + m.group(1).strip() + "\n",
        text,
        flags=re.S,
    )

    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


@torch.inference_mode()
def main():

    anchor = read_text(anchor_path)
    lore = read_text(lore_path)

    def build_system_text(use_lore: bool) -> str:
        chunks = []
        if anchor:
            chunks.append(f"[ANCHOR]\n{anchor}")
        if use_lore and lore:
            chunks.append(f"[LORE]\n{lore}")
        if not chunks:

            return "You are EXAONE model from LG AI Research."
        return "\n\n".join(chunks)

    tok = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        use_fast=True,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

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

    history = []
    while True:
        user = input("당신: ").strip()
        user = sanitize_text(user)
        if not user:
            continue
        if user.lower() in ("/exit", "/quit"):
            break
        if user.lower() == "/reset":
            history = []
            print("(history cleared)\n")
            continue

        use_lore = torch.rand(1).item() < use_lore_prob
        system_msg = {"role": "system", "content": build_system_text(use_lore)}
        messages = [system_msg] + history + [{"role": "user", "content": user}]

        input_ids = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)

        gen = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )

        out = tok.decode(gen[0], skip_special_tokens=False)

        if "[|assistant|]" in out:
            answer = out.split("[|assistant|]", 1)[1].strip()
        else:

            answer = out[-2000:].strip()
        answer = postprocess_output(answer)
        print(f"\n뮤쨩: {answer}\n")

        history.append({"role": "user", "content": user})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
