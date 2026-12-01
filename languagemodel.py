from pathlib import Path
import requests
import torch
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

base_dir = Path(__file__).resolve().parent
data_path = base_dir / "data"
file_path = data_path / "input.txt"

data_path.mkdir(parents=True, exist_ok=True)

# If a folder named input.txt was accidentally created earlier, remove it
if file_path.is_dir():
  file_path.rmdir()

if file_path.is_file():
  print(f"{file_path} already exists... skipping download.")
else:
  print(f"Downloading data to {file_path}...")
  response = requests.get(url, timeout=30)
  response.raise_for_status()

  file_path.write_text(response.text, encoding="utf-8")
  print("Download complete.")

text = file_path.read_text(encoding="utf-8")
print(f"Loaded {len(text):,} characters.")


split_idx = int(0.9 *len(text))
train_text = text[:split_idx]
test_text = text[split_idx:]

len(train_text), len(test_text)


chars = sorted(list(set(text)))
vocab_size = len(chars)
print(f"vocan size{vocab_size}")
print("".join(chars))


stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: "".join([itos[i] for i in l])

print(encode('NAZISH ALI'))
print(decode(encode("nazish ali")))


train_data = torch.tensor(encode(train_text), dtype=torch.long)
test_data = torch.tensor(encode(test_text), dtype=torch.long)

print(train_data.shape, train_data.dtype)
print(test_data.shape, test_data.dtype)



BATCH_SIZE = 32
BLOCK_SIZE = 64


def get_batch(split):
  data = train_data if split == "train" else test_data
  ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
  x = torch.stack([data[i:i+BLOCK_SIZE] for i in ix])
  y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])

  return x,y

xb, yb = get_batch("train")
print("inputs (xb) shape:", xb.shape)
print("targets (yb) shape:", yb.shape)
print("sample xb[0]:", xb[0])
print("sample yb[0]", yb[0])


import torch
import torch.nn as nn
import torch.nn.functional as F

n_embd = 64  # embedding dimension (hidden size)
head_size = 64  # dimension of queries, keys, and values


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Lower-triangular mask prevents attending to future tokens
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)  # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)

        # Compute scaled dot-product attention scores -> (B, T, T)
        wei = q @ k.transpose(-2, -1) * (head_size**-0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)

        
        v = self.value(x)
        out = wei @ v
        return out


class AttentionLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, n_embd)
        self.sa_head = Head(head_size)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)  # (B, T, n_embd)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )  # (T, n_embd)
        x = tok_emb + pos_emb  # (B, T, n_embd)
        x = self.sa_head(x)  # (B, T, head_size)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))

        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # Crop context to the last BLOCK_SIZE tokens so pos_emb never overflows
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx



model = AttentionLanguageModel(vocab_size)

xb, yb = get_batch("train")
xb, yb = xb , yb 

logits, loss = model(xb, yb)
print(f"logits shape {logits.shape}")
print(f"initial loss {loss.item()}")


context = torch.zeros((1, 1), dtype=torch.long, device=None)
print(decode(model.generate(context, max_new_tokens=100)[0].tolist()))


model = AttentionLanguageModel(vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
max_iters = 5000
eval_interval = 500

for step in range(max_iters):
    xb, yb = get_batch("train")
    xb, yb = xb, yb

    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % eval_interval == 0 or step == max_iters - 1:
        print(f"step {step:4d} | Train loss: {loss.item():.4f}")

context = torch.zeros((1, 1), dtype=torch.long, device=None)
print("\n--- Generated Text ---")
print(decode(model.generate(context, max_new_tokens=300)[0].tolist()))