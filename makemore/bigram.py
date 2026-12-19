from pathlib import Path
import torch
import math
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
words = (ROOT / "data" / "names.txt").read_text().split()

# PART A: Bigram counts
chars = sorted(set("".join(words)))
N = torch.zeros([27, 27], dtype=torch.int32)
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
itos = {i: s for s, i in stoi.items()}

assert len(stoi) == len(itos) == 27

xs, ys = [], []

for w in words:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        xs.append(stoi[ch1])
        ys.append(stoi[ch2])


xs = torch.tensor(xs)
ys = torch.tensor(ys)

N = torch.bincount(xs * 27 + ys, minlength=(27 * 27)).view(27, 27)

assert N.sum().item() == len(xs)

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
        out.append(itos[ix])
        if ix == 0:
            break
    print("".join(out))

# PART C: Quality: negative log likelihood

log_likelihood = 0.0
n = 0
for w in words[:3]:
    chs = ["."] + list(w) + ["."]
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        probs = P[ix1, ix2]
        logprobs = torch.log(probs)
        log_likelihood += logprobs
        n += 1
        print(f"{ch1}{ch2}: {probs:.4f} : {logprobs:.4f}")
print(f"{log_likelihood=}")
nll = -log_likelihood.item()
uniform_nll = math.log(27)
nll_counting = nll / n
assert nll_counting < uniform_nll

# PART D: Same model as Neural Networks

xenc = F.one_hot(xs, num_classes=27).float()
W = torch.randn(27, 27, generator=g, requires_grad=True)

for i in range(200):
    logits = xenc @ W
    counts = logits.exp()
    probs = counts / counts.sum(1, keepdim=True)
    data_loss = -probs[torch.arange(len(xs)), ys].log().mean()
    loss = data_loss + 0.01 * (W**2).mean()
    print(loss.item())
    W.grad = None
    loss.backward()
    W.data += -50 * W.grad

nll_counts = -P[xs,ys].log().mean().item()
print(f"neural NLL : {data_loss.item():.4f} vs nll_counting: {nll_counts:.4f}")

assert abs(data_loss.item() - nll_counts) < 0.1
