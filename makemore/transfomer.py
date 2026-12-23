import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
(B, T) = 4, 8
n_embd, n_head, block_size = 32, 4, 8
head_size = n_embd // n_head


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.head_size = head_size
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * self.head_size**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, num_heads, head_size, block_size, dropout=0.0):
        super().__init__()
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return self.dropout(out)


class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


x = torch.randn(B, T, n_embd)
block = Block(n_embd, n_head, block_size).eval()
y = block(x)

assert tuple(y.shape) == (B, T, n_embd)
assert sum(p.numel() for p in block.parameters()) == 12608

x2 = x.clone()
x2[:, -1] = torch.randn(B, n_embd)
assert torch.allclose(block(x2)[:, :-1], y[:, :-1])

zero_block = Block(n_embd, n_head, block_size).eval()
with torch.no_grad():
    zero_block.sa.proj.weight.zero_()
    zero_block.sa.proj.bias.zero_()

    zero_block.ffwd.net[2].weight.zero_()
    zero_block.ffwd.net[2].bias.zero_()

assert torch.allclose(zero_block(x), x, atol=1e-6)

big = Head(n_embd=128, head_size=64, block_size=T)
assert big.head_size == 64 and abs(big.head_size**-0.5 - 0.125) < 1e-9

blocks = nn.Sequential(
    *[Block(n_embd, n_head, block_size) for _ in range(3)], nn.LayerNorm(n_embd)
)

output = blocks(x)
assert tuple(output.shape) == (B, T, n_embd)
assert sum(p.numel() for p in blocks.parameters()) == (3 * 12608 + 64)
