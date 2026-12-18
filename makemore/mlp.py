import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F
import random
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
words = (ROOT / "data" / "names.txt").read_text().split()

FIG = ROOT / "reports" / "figures"
FIG.mkdir(exist_ok=True, parents=True)

STEPS = 100_000
BLOCK_SIZE = 3

chars = sorted(set("".join(words)))
N = torch.zeros([27, 27], dtype=torch.int32)
stoi = {s: i + 1 for i, s in enumerate(chars)}
stoi["."] = 0
stoi

itos = {i: s for s, i in stoi.items()}
g = torch.Generator().manual_seed(2147483647)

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
shuffled = words[:]
random.shuffle(shuffled)
n1 = int(0.8 * len(words))
n2 = int(0.9 * len(words))

Xtr, Ytr = build_blocks(shuffled[:n1])
Xdev, Ydev = build_blocks(shuffled[n1:n2])
Xte, Yte = build_blocks(shuffled[n2:])


def init_params():

    C = torch.randn(27, 10, generator=g)
    # F.one_hot(torch.tensor(X), num_classes=27).float() @ C)
    w1 = torch.randn(30, 200, generator=g)
    b1 = torch.randn(200, generator=g)
    w2 = torch.randn(200, 27, generator=g)
    b2 = torch.randn(27, generator=g)
    params = [C, w1, b1, w2, b2]
    for p in params:
        p.requires_grad = True
    return params


def forward(params, X):
    C, w1, b1, w2, b2 = params
    emb = C[X]
    h = torch.tanh(emb.view(-1, 30) @ w1 + b1)
    return h @ w2 + b2


@torch.no_grad()
def spilt_loss(params, X, Y):
    return F.cross_entropy(forward(params, X), Y).item()


params = init_params()
n_params = sum(p.nelement() for p in params)
print("parameters: ", n_params)

ix0 = torch.randint(0, Xtr.shape[0], (32,), generator=g)
print(
    f"intial mini_batch losses {spilt_loss(params, Xtr[ix0], Ytr[ix0]):.2f}  | ln(27) {math.log(27):.2f}"
)


def lr_search(steps=1000):

    ps = init_params()
    lre = torch.linspace(-3, 0, steps)

    lri, lossi = [], []
    for i in range(steps):
        ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
        loss = F.cross_entropy(forward(ps, Xtr[ix]), Ytr[ix])
        for p in ps:
            p.grad = None
        loss.backward()
        lr = 10 ** lre[i].item()
        for p in ps:
            p.data += -lr * p.grad
        lri.append(lre[i].item())
        lossi.append(loss.item())
    return lri, lossi


lri, lossi = lr_search()

plt.figure()
plt.plot(lri, lossi)
plt.title("learning_rate_search")
plt.xlabel("log10(learning_rate)")
plt.ylabel("minibatch_loss")
plt.savefig(FIG / "03_lr_search.png", dpi=150)
plt.close()

w = 20
smooth = [sum(lossi[i : i + w]) / w for i in range(len(lossi) - w)]
best = min(range(len(smooth)), key=smooth.__getitem__)
print(
    f"lowest smoothed loss near log10(lr) = {lri[best + w // 2]:.2f}, using LR = {0.1}"
)

params = init_params()

eval_steps, train_curve, dev_curve = [], [], []
for step in range(STEPS):
    ix = torch.randint(0, Xtr.shape[0], (32,), generator=g)
    loss = F.cross_entropy(forward(params, Xtr[ix]), Ytr[ix])
    for p in params:
        p.grad = None
    loss.backward()
    lr = 0.1 if step < 0.6 * STEPS else 0.1 / 10
    for p in params:
        p.data += -lr * p.grad
    if step % 1000 == 0 or step == STEPS - 1:
        eval_steps.append(step)
        train_curve.append(spilt_loss(params, Xtr, Ytr))
        dev_curve.append(spilt_loss(params, Xdev, Ydev))
        if step % 10000 == 0 or step == STEPS - 1:
            print(
                f"step: {step:6d}, train {train_curve[-1]:.4f}, dev {dev_curve[-1]:.4f}"
            )

train_loss, dev_loss = spilt_loss(params, Xtr, Ytr), spilt_loss(params, Xdev, Ydev)

prev_tr, prev_dev = Xtr[:, -1], Xdev[:, -1]

Nb = torch.bincount(prev_tr * 27 + Ytr, minlength=27 * 27).view(27, 27).float() + 1
pb = Nb / Nb.sum(1, keepdim=True)
bigram_d = -pb[prev_dev, Ydev].log().mean().item()

print(
    f"uniform: {math.log(27):.4f} | biagram_d: {bigram_d:.4f} | train: {train_loss:.4f} | dev: {dev_loss:.4f}"
)
test_loss = spilt_loss(params, Xte, Yte)
print(f"test: {test_loss:.4f}")

plt.figure()
plt.plot(eval_steps, train_curve, label="train_loss")
plt.plot(eval_steps, dev_curve, linestyle="dashed", label="dev_loss")
plt.title("MLP character model")
plt.xlabel("step")
plt.ylabel("cross-entropy loss")
plt.legend()
plt.savefig(FIG / "04_mlp_loss.png", dpi=150)
plt.close()

C = params[0].detach()

plt.figure(figsize=(8, 8))
plt.scatter(C[:, 0].data, C[:, 1].data, s=200)
for i in range(C.shape[0]):
    plt.text(
        C[i, 0].item(), C[i, 1].item(), itos[i], ha="center", va="center", color="white"
    )
plt.grid(True)
plt.title("Character embeddings")
plt.savefig(FIG / "05_embeddings.png", dpi=150)
plt.show()

@torch.no_grad()
def sample():
    g = torch.Generator().manual_seed(2147483647 + 10)

    for _ in range(20):
        out = []
        context = [0] * BLOCK_SIZE
        while True:
            probs = F.softmax(forward(params, torch.tensor([context])), dim=1)
            ix = torch.multinomial(probs, num_samples=1, generator=g).item()
            context = context[1:] + [ix]
            out.append(ix)
            if ix == 0:
                break
        print("".join(itos[i] for i in out))

sample()