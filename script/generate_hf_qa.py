import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Finetuned checkpoint (unzip into checkpoints/gpt2_france_qa):
# https://drive.google.com/file/d/18HsnTG3FyOeONuSEcAmVL5WGq9dnEWv_/view?usp=sharing
MODEL_ID = "checkpoints/gpt2_france_qa"
PROMPT = "Question: What is the capital of France?\nAnswer:"
MAX_NEW_TOKENS = 15
TEMPERATURE = 0.1
TOP_K = 40

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model.eval()

inputs = tokenizer(PROMPT, return_tensors="pt")

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_k=TOP_K,
        pad_token_id=tokenizer.eos_token_id,
    )

print(tokenizer.decode(out[0], skip_special_tokens=True))
