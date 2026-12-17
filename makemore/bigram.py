from pathlib import Path
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
words = (ROOT / "data" / "names.txt").read_text().split()

# PART A: Bigram counts
chars = sorted(set("".join(words)))
N = torch.zeros([27, 27], dtype=torch.int32)
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0

iots = {i: s for s, i in stoi.items()}

for w in words:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] += 1

# PART B: Probabilities, Sampling
P = (N + 1).float()
P /= P.sum(1, keepdim=True)
g = torch.Generator().manual_seed(2147483647)

for i in range(5):
    ix = 0
    out = []
    while True:
        p = P[ix]
        ix = torch.multinomial(p, num_samples=1, replacement=True, generator=g).item()
        out.append(iots[ix])
        if ix == 0:
            break
    print("".join(out))

# PART C: Quality: negative log likelihood

likelihood = 0.0
n = 0
for w in words:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        probs = P[ix1, ix2]
        logprobs = torch.log(probs)
        likelihood += logprobs
        n += 1
        print(f"{ch1}{ch2}: {probs:.4f} : {logprobs:.4f}")
print(f"{likelihood=}")
nll = -likelihood
print(f"{nll=}")
print(nll / n)

# PART D: Same model as Neural Networks

xs, ys = [], []

for w in words:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        xs.append(ix1)
        ys.append(ix2)

xs = torch.tensor(xs)
ys = torch.tensor(ys)


W = torch.randn(27, 27, generator=g, requires_grad=True)
for i in range(50):
    xenc = F.one_hot(xs, num_classes=27).float()
    logits = xenc @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdim=True)
    loss = -probs[torch.arange(len(xs)), ys].log().mean() + 0.01 * (W**2).mean()
    print(loss)
    W.grad = None
    loss.backward()
    W.data += -50 * W.grad
