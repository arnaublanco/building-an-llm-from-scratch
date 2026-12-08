import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Finetuned checkpoint (unzip into checkpoints/gpt2_france_qa_lora):
# https://drive.google.com/file/d/1TOX35_z3xIqyasfCl_5tUz66bXSpPvkb/view?usp=sharing
MODEL_ID = "openai-community/gpt2"
ADAPTER_ID = "checkpoints/gpt2_france_qa_lora"
PROMPT = "Question: What is the capital of France?\nAnswer:"
MAX_NEW_TOKENS = 15
TEMPERATURE = 0.1
TOP_K = 40

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = PeftModel.from_pretrained(base, ADAPTER_ID)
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
