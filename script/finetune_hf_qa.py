import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "france_qa.txt"
OUT_DIR = ROOT / "checkpoints" / "gpt2_france_qa"

MODEL_ID = "openai-community/gpt2"
BLOCK_SIZE = 128
BATCH_SIZE = 2
NUM_STEPS = 1500
LR = 1e-5
EVAL_EVERY = 50
GRAD_CLIP = 1.0

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

print(f"Loading {MODEL_ID} on {device}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID).to(device)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(f"Reading {DATA_PATH}...")
text = DATA_PATH.read_text(encoding="utf-8")

# Encode in chunks so HF doesn't warn about sequences > 1024
tokens: list[int] = []
chunk_size = 50_000
for i in range(0, len(text), chunk_size):
    tokens.extend(
        tokenizer.encode(text[i : i + chunk_size], add_special_tokens=False)
    )
data = torch.tensor(tokens, dtype=torch.long)
print(f"Tokens: {len(data):,}")

split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]


def get_batch(split_data: torch.Tensor):
    ix = torch.randint(0, len(split_data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([split_data[i : i + BLOCK_SIZE] for i in ix]).to(device)
    return x


optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
best_val = float("inf")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=== Finetuning GPT-2 on france.txt ===")
print(f"Best checkpoint -> {OUT_DIR}")

for step in range(NUM_STEPS):
    model.train()
    x = get_batch(train_data)
    loss = model(x, labels=x).loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()

    if step % EVAL_EVERY == 0 or step == NUM_STEPS - 1:
        model.eval()
        with torch.no_grad():
            x_val = get_batch(val_data)
            val_loss = model(x_val, labels=x_val).loss.item()

        marker = ""
        if val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(OUT_DIR)
            tokenizer.save_pretrained(OUT_DIR)
            marker = " <- saved (best val)"

        print(
            f"step {step:5d}/{NUM_STEPS}  train {loss.item():.4f}  "
            f"val {val_loss:.4f}{marker}"
        )

print(f"Done. Best val {best_val:.4f} -> {OUT_DIR}")
