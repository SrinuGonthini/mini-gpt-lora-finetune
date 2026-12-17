import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
words = (ROOT / "data" / "names.txt").read_text().split()

BLOCK_SIZE = 3

chars = sorted(set("".join(words)))
N = torch.zeros([27, 27], dtype=torch.int32)
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
stoi

itos = {i: s for s, i in stoi.items()}

for w in words:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1


def build_blocks(words):
    block_size = BLOCK_SIZE
    X, Y = [], []

    for w in words:
        # print(w)

        context = [0] * block_size
        for ch in w + ".":
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            # print("".join(iots[i] for i in context), "---->", iots[ix])
            context = context[1:] + [ix]

    X = torch.tensor(X)
    Y = torch.tensor(Y)
    return X, Y


random.seed(42)
random.shuffle(words)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))

Xtr, Ytr = build_blocks(words[:n1])
Xdev, Ydev = build_blocks(words[n1:n2])
Xte, Yte = build_blocks(words[n2:])


C = torch.randn(27, 10)

# F.one_hot(torch.tensor(X), num_classes=27).float() @ C)
g = torch.Generator().manual_seed(2147483647)
w1 = torch.randn(30, 200, generator=g)
b1 = torch.randn(200, generator=g)
w2 = torch.randn(200, 27, generator=g)
b2 = torch.randn(27, generator=g)
parameters = [C, w1, b1, w2, b2]
sum(p.nelement() for p in parameters)
for p in parameters:
    p.requires_grad = True

lre = torch.linspace(-3, 0, 1000)
lrs = 10**lre

lri = []
lossi = []
stepi = []

for i in range(200000):
    ix = torch.randint(0, Xtr.shape[0], (32,))
    emb = C[Xtr[ix]]
    h = torch.tanh(emb.view(-1, 30) @ w1 + b1)

    # torch.cat([emb[:,0,:], emb[:,1,:], emb[:,2,:]], 1).shape
    # torch.cat(torch.unbind(emb ,1),1).shape

    logits = h @ w2 + b2

    # counts = logits.exp()
    # probs = counts / counts.sum(1, keepdim=True)
    # loss = -probs[torch.arange(len(C[X])), Y].log().mean()

    loss = F.cross_entropy(logits, Ytr[ix])
    # print(loss.item())
    for p in parameters:
        p.grad = None

    loss.backward()
    # lr =lrs[i]
    lr = 0.01
    for p in parameters:
        p.data += -lr * p.grad

    # track stats
    stepi.append(i)
    lossi.append(loss.log10().item())

plt.plot(stepi, lossi)
print(loss.item())

emb = C[Xtr]
h = torch.tanh(emb.view(-1, 30) @ w1 + b1)
logits = h @ w2 + b2
loss = F.cross_entropy(logits, Ytr)
print(loss.item())

emb = C[Xdev]
h = torch.tanh(emb.view(-1, 30) @ w1 + b1)
logits = h @ w2 + b2
loss = F.cross_entropy(logits, Ydev)
print(loss.item())

plt.figure(figsize=(8, 8))
plt.scatter(C[:, 0].data, C[:, 1].data, s=200)
for i in range(C.shape[0]):
    plt.text(
        C[i, 0].item(), C[i, 1].item(), itos[i], ha="center", va="center", color="white"
    )
plt.grid("minor")

g = torch.Generator().manual_seed(2147483647 + 10)

for _ in range(20):
    out = []
    context = [0] * BLOCK_SIZE
    while True:
        emb = C[torch.tensor([context])]
        h = torch.tanh(emb.view(1, -1) @ w1 + b1)
        logits = h @ w2 + b2
        probs = F.softmax(logits, dim=1)
        ix = torch.multinomial(probs, num_samples=1, generator=g).item()
        context = context[1:] + [ix]
        out.append(ix)
        if ix == 0:
            break
    print(''.join(itos[i] for i in out))