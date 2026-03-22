import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    device_map="auto",
)

messages = [
    {
        "role": "system",
        "content": "You are EXAONE model from LG AI Research, a helpful assistant.",
    },
    {"role": "user", "content": "스스로를 자랑해 봐"},
]

prompt_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)

input_ids = enc["input_ids"].to(model.device)
attention_mask = enc["attention_mask"].to(model.device)

out = model.generate(
    input_ids=input_ids,
    attention_mask=attention_mask,
    max_new_tokens=128,
    do_sample=False,
    eos_token_id=tokenizer.eos_token_id,
)

print(tokenizer.decode(out[0], skip_special_tokens=False))
