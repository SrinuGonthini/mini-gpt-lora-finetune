from pathlib import Path
from dataclasses import dataclass, replace
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
text = (ROOT / "data" / "input.txt").read_text(encoding="utf-8")


@dataclass
class Config:
    vocab_size: int = 65
    batch_size: int = 32
    block_size: int = 32
    n_embd: int = 64
    n_layer: int = 4
    n_head: int = 4
    dropout: float = 0.0
    max_iters: int = 5000
    lr: float = 1e-3
    eval_interval: int = 500
    eval_iters: int = 200
    seed: int = 1337


cfg = Config()


def prepare(text):

    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: "".join([itos[i] for i in l])

    n = int(0.9 * len(text))
    data = torch.tensor(encode(text), dtype=torch.long)
    train_data = data[:n]
    val_data = data[n:]
    return decode, encode, train_data, val_data, vocab_size


def get_batch(data, cfg, g):

    ix = torch.randint(
        len(data) - cfg.block_size,
        (cfg.batch_size,),
        generator=g,
    )
    x = torch.stack([data[i : i + cfg.block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + cfg.block_size + 1] for i in ix])
    return x, y


# xb, yb = get_batch(train_data, cfg, g)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, g):
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            X, Y = get_batch(data, cfg, g)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):
    def __init__(self, cfg, head_size):
        super().__init__()
        self.key = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.query = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.value = nn.Linear(cfg.n_embd, head_size, bias=False)
        self.head_size = head_size
        self.register_buffer(
            "tril", torch.tril(torch.ones(cfg.block_size, cfg.block_size))
        )
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(cfg, head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        head_size = cfg.n_embd // cfg.n_head
        self.sa_head = MultiHeadAttention(cfg, cfg.n_head, head_size)
        self.ffwd = FeedForward(cfg)

        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)

    def forward(self, x):
        x = x + self.sa_head(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class Mini_GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T))
        x = tok + pos
        x = self.ln_f(self.blocks(x))
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


def train(cfg, text):
    torch.manual_seed(cfg.seed)

    decode, encode, train_data, val_data, vocab_size = prepare(text)
    assert decode(encode("Hi there")) == "Hi there"

    cfg = replace(cfg, vocab_size=vocab_size)

    g = torch.Generator().manual_seed(cfg.seed)

    model = Mini_GPT(cfg)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    for step in range(cfg.max_iters):
        if step % cfg.eval_interval == 0 or step == cfg.max_iters - 1:
            losses = estimate_loss(model, train_data, val_data, cfg, g)
            print(
                f"step {step}: train_loss {losses['train']:.4f} val_loss {losses['val']:.4f}"
            )
        xb, yb = get_batch(train_data, cfg, g)
        assert tuple(xb.shape) == (cfg.batch_size, cfg.block_size)
        assert torch.allclose(xb[:, 1:], yb[:, :-1])
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, decode, val_data, train_data


def bigram_val_loss(train_data, val_data, vocab_size):
    V = vocab_size
    pairs = train_data[:-1] * V + train_data[1:]

    counts = torch.bincount(pairs, minlength=V * V).reshape(V, V)
    counts = counts.float() + 1
    probs = counts / counts.sum(1, keepdim=True)

    prev = val_data[:-1]
    nxt = val_data[1:]

    loss = -torch.log(probs[prev, nxt]).mean()

    return loss.item()


def sample(model, decode, n_chars, temperature):
    model.eval()

    context = torch.zeros((1, 1), dtype=torch.long)

    output = model.generate(context, max_new_tokens=n_chars, temperature=temperature)

    return decode(output[0, 1:].tolist())


model, decode, val_data, train_data = train(cfg, text)

bigram_loss = bigram_val_loss(train_data, val_data, model.cfg.vocab_size)
print(f"biagram_loss , {bigram_loss:.4f}")

for temperature in [0.3, 0.5, 0.8, 1.0, 1.5]:
    generated = sample(model, decode, 500, temperature=temperature)
    print(f"temperature :{temperature}")
    print(f"Generated Text: {generated}")
