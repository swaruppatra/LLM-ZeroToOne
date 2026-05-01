import torch
import torch.nn as nn
import torch.nn.functional as F

batch_size = 32
n_embed = 32
max_iter = 5000
eval_interval = 500
seq_length = 8
learning_rate = 1e-3

device = "mps" if torch.backends.mps.is_available() else "cpu"

torch.manual_seed(12)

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


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(seq_length, seq_length)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)  # (B, T, head_size)
        q = self.query(x)  # (B, T, head_size)
        v = self.value(x)  # (B, T, head_size)

        wei = (
            q @ k.transpose(-2, -1) * C**-0.5
        )  # (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)  # (B, T, T)

        out = wei @ v  # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embed)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, n_embed):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, n_embed),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embed)
        self.position_embedding_table = nn.Embedding(seq_length, n_embed)
        self.sa_head = MultiHeadAttention(num_heads=4, head_size=n_embed // 4)
        self.ffwd = FeedForward(n_embed)
        self.lm_head = nn.Linear(n_embed, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        token_emb = self.token_embedding_table(idx)  # (B, T, C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=device)
        )  # (T, C)
        # print(f"pos_emb: {pos_emb}")
        x = token_emb + pos_emb  # (B, T, C)
        x = self.sa_head(x)  # (B, T, head_size)
        x = self.ffwd(x)  # (B, T, head_size)
        logits = self.lm_head(x)  # (B, T, vocab_size)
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
            idx_cond = idx[:, -seq_length:]  # (B, T)

            logits, _ = self(idx_cond)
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

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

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
