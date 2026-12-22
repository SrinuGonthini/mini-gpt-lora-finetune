import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
B, T, C = 4, 8, 32
x = torch.randn(B, T, C)

# PART A: Averaging the past

xbow = torch.zeros(B, T, C)
for b in range(B):
    for t in range(T):
        xprev = x[b, : t + 1]
        xbow[b, t] = torch.mean(xprev, 0)

wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)
xbow2 = wei @ x

tril = torch.tril(torch.ones(T, T))
wei = torch.zeros(T, T)
wei = wei.masked_fill(tril == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)
xbow3 = wei @ x


assert torch.allclose(xbow, xbow2)
assert torch.allclose(xbow, xbow3)

# PART B: one head of self attention

head_size = 16
key = nn.Linear(C, head_size, bias=False)
query = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)

k = key(x)
q = query(x)
wei = q @ k.transpose(-2, -1) * head_size**-0.5

tril = torch.tril(torch.ones(T, T))
wei = wei.masked_fill(tril == 0, float("-inf"))
wei = F.softmax(wei, dim=-1)
v = value(x)
out = wei @ v

assert tuple(wei.shape) == (B, T, T)
assert tuple(out.shape) == (B, T, head_size)
assert torch.allclose(wei.sum(-1), torch.ones(B, T))
assert wei.triu(1).abs().sum().item() == 0
assert torch.allclose(wei[:, 0, 0], torch.ones(B))

# PART C: The same thing as a module


class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.head_size = head_size

        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * head_size**-0.5

        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v
        return out


# PART D: Tests

head = Head(n_embd=C, head_size=head_size, block_size=T)
head.eval()
y = head(x)
assert tuple(y.shape) == (B, T, head_size)
assert not torch.isnan(y).any()
assert sum(p.numel() for p in head.parameters()) == 3 * C * head_size

x2 = x.clone()
x2[:, -1] = torch.randn(B, C)
y2 = head(x2)
assert torch.allclose(y[:, :-1], y2[:, :-1])
assert not torch.allclose(y[:, -1], y2[:, -1])
assert tuple(head(x[:, :5]).shape) == (B, 5, head_size)
