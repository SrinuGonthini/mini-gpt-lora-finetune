import torch
import sys
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "micrograd"))

from tests import test_training_reduces_loss

FIG = ROOT / "reports/figures"
FIG.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)

xs = torch.tensor(
    [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
)
ys = torch.tensor([[1.0], [-1.0], [-1.0], [1.0]])


# PART A : Build the model
def make_model():
    mod = nn.Sequential(
        nn.Linear(3, 4),
        nn.Tanh(),
        nn.Linear(4, 4),
        nn.Tanh(),
        nn.Linear(4, 1),
        nn.Tanh(),
    )
    return mod


model_1 = make_model()

assert sum(p.numel() for p in model_1.parameters()) == 41

# PART B: Full batch training loop

loss_fn = nn.MSELoss(reduction="sum")
optimizer = torch.optim.SGD(model_1.parameters(), lr=0.05)

dataset = TensorDataset(xs, ys)
loader_1 = DataLoader(dataset, batch_size=4, shuffle=False)

full_batch_losses = []


for epoch in range(20):
    epoch_loss = 0.0
    for xb, yb in loader_1:
        y_pred = model_1(xb)
        loss = loss_fn(y_pred, yb)
        epoch_loss += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    full_batch_losses.append(epoch_loss)

print(f"first loss: {full_batch_losses[0]}, last loss: {full_batch_losses[-1]}")
assert full_batch_losses[-1] < full_batch_losses[0]

# PART C: Mini batches loop

model_2 = make_model()

optimizer = torch.optim.SGD(model_2.parameters(), lr=0.05)

loader_2 = DataLoader(dataset, batch_size=2, shuffle=True)

mini_batch_losses = []

for epoch in range(20):
    epoch_loss = 0.0
    for xb, yb in loader_2:
        y_pred = model_2(xb)
        loss = loss_fn(y_pred, yb)
        epoch_loss += loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    mini_batch_losses.append(epoch_loss)

print(f"first loss: {mini_batch_losses[0]}, last loss: {mini_batch_losses[-1]}")
assert mini_batch_losses[-1] < mini_batch_losses[0]

plt.plot(full_batch_losses, linestyle="solid", label="PyTorch_full_batch")
plt.plot(mini_batch_losses, linestyle="dashdot", label="PyTorch_mini_batch")
plt.plot(test_training_reduces_loss(), linestyle="dashed", label="Micrograd")
plt.title("Training Loss: micrograd vs PyTorch")
plt.xlabel("Epoch")
plt.ylabel("Loss (sum of squared errors)")
plt.legend()
plt.savefig(FIG / "01_loss_comparison.png", dpi=150)
plt.show()

# PART D: Evaluation mode

with torch.no_grad():
    y_pred_1 = model_1(xs)
    y_pred_2 = model_2(xs)


for pred_1, pred_2, target in zip(y_pred_1, y_pred_2, ys):
    print(
        f"pred_full: {pred_1.item():.4f}, pred_mini: {pred_2.item():.4f} target: {target.item()}"
    )
