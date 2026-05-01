import torch
import torch.nn as nn
import torch.nn.functional as F

batch_size = 32
n_embed = 32
max_iter = 10000
eval_interval = 1000
seq_length = 8

device = "mps" if torch.backends.mps.is_available() else "cpu"

with open("/Users/swarup/Documents/workspace/gpt-mini/data/input.txt", "r") as f:
    data = f.read()

chars = sorted(list(set(data)))
vocab_size = len(chars)
ch_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_ch = {i: ch for i, ch in enumerate(chars)}

encode = lambda x: [ch_to_int[ch] for ch in x]
decode = lambda x: "".join([int_to_ch[i] for i in x])

data_ts = torch.tensor(encode(data), dtype=torch.long)
data_split = int(0.9 * len(data_ts))
train_data = data_ts[:data_split]
val_data = data_ts[data_split:]


def batch_data(split):
    data = train_data if split == "train" else val_data
    # num_batches = len(data) // (batch_size * seq_length)
    # data = data[:num_batches * batch_size * seq_length]  # Trim to fit batches
    # data = data.view(batch_size, -1)  # Reshape for batch processing
    indx = torch.randint(0, data.shape[0] - seq_length - 1, (batch_size,))
    x = torch.stack([data[i : i + seq_length] for i in indx])
    y = torch.stack([data[i + 1 : i + seq_length + 1] for i in indx])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(100)
        for k in range(100):
            xb, yb = batch_data(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        token_emb = self.token_embedding_table(idx)  # (B, T, C)
        logits = self.lm_head(token_emb)  # (B, T, vocab_size)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            # print(f"raw logits: {logits}, {idx}")
            logits = logits[:, -1, :]
            # print(f"filtered logits: {logits}")
            probs = F.softmax(logits, dim=-1)
            # print(f"probs: {probs}")
            idx_next = torch.multinomial(probs, num_samples=1)
            # print(f"idx_next: {idx_next}")
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


model = BigramLanguageModel()
m = model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for iter in range(max_iter):
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
        )

    xb, yb = batch_data("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

context = torch.zeros((1, 1), dtype=torch.long).to(device)
print(decode(model.generate(context, max_new_tokens=400)[0].tolist()))
