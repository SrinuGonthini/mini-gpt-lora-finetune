from pathlib import Path
import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    recall_score,
    precision_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/figures"
FIG.mkdir(parents=True, exist_ok=True)

CSV_PATH = ROOT / "data/loans_clean.csv"  # cleaned file from the loan-default project

SEED = 42
TARGET = "Default"
EPOCHS = 20
torch.manual_seed(SEED)

df = pd.read_csv(CSV_PATH)
# Row-wise features use only information known when the loan is issued, and each row is
# computed from itself alone, so creating them before the split does not leak anything.
df["LoanToIncome"] = df["LoanAmount"] / df["Income"]
df["AnnualInterestCost"] = df["LoanAmount"] * df["InterestRate"] / 100 / df["Income"]

base_rate = df[TARGET].mean()
print(df.shape)
print(df["Default"].value_counts(normalize=True))
print(
    f"Default rate: {base_rate:.3f} | accuracy of always predicting 'no default': {1 - base_rate:.3f}"
)

X = pd.get_dummies(df.drop(columns=[TARGET]), drop_first=True).astype("float32")
y = df[TARGET].astype("float32")


X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
)

# Fit the scaler on TRAIN only, then apply it to val and test. Fitting on all rows would let
# validation/test statistics (their mean and std) influence the training features: that is data
# leakage, and it makes the final evaluation look better than real-world performance.
# (Leakage is not the same thing as overfitting, which is a model memorising its training data.)

scaler = StandardScaler()
scaler.fit(X_train)

X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

assert abs(X_train_s.mean()) < 1e-4, "train features should be centred"
assert not abs(X_val_s.mean()) < 1e-12, (
    "value must not be exactly centred: scaler saw only train"
)
assert not pd.DataFrame(X_train).isna().any().any()


def to_loader(features, labels, batch_size, shuffle):
    xt = torch.tensor(features, dtype=torch.float32)
    yt = torch.tensor(labels.to_numpy(), dtype=torch.float32).reshape(-1, 1)

    return DataLoader(TensorDataset(xt, yt), batch_size=batch_size, shuffle=shuffle)


train_loader = to_loader(X_train_s, y_train, 64, True)
val_loader = to_loader(X_val_s, y_val, 256, False)
test_loader = to_loader(X_test_s, y_test, 256, False)

n_features = X_train.shape[1]


class Classifier(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    # No sigmoid on the last layer: BCEWithLogitsLoss applies the sigmoid internally (in a numerically stable way).
    # Adding our own would apply the sigmoid twice and distort the loss and the gradients.

    def forward(self, x):
        return self.net(x)


model = Classifier(n_features)
loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


def run_epoch(model, loader, optimizer=None):

    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            batch_size = xb.size(0)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            preds = (torch.sigmoid(logits) > 0.5).float()
            total_loss += loss.item() * batch_size
            correct += (preds == yb).sum().item()
            n += batch_size
    return total_loss / n, correct / n


history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

for epoch in range(EPOCHS):
    tr_loss, tr_acc = run_epoch(model, train_loader, optimizer)
    va_loss, va_acc = run_epoch(model, val_loader)

    history["train_loss"].append(tr_loss)
    history["train_acc"].append(tr_acc)
    history["val_loss"].append(va_loss)
    history["val_acc"].append(va_acc)

    print(
        f"Epoch: {(epoch + 1):2d}, train_loss:{tr_loss:.4f}, train_acc:{tr_acc:.4f}, val_loss:{va_loss:.4f}, val_acc:{va_acc:.4f}"
    )

plt.plot(history["train_loss"], linestyle="solid", label="train_loss")
plt.plot(history["val_loss"], linestyle="dashed", label="validation_loss")
plt.title("Tabular classification: train vs validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig(FIG / "02_tabular_results.png", dpi=150)
plt.show()

# A constant gap between train and validation loss is normal. Overfitting shows up as a gap that
# keeps GROWING, with validation loss turning upward while train loss still falls.


def predict_proba(model, features):
    model.eval()
    with torch.no_grad():
        x = torch.tensor(features, dtype=torch.float32)
        logits = model(x)
    return torch.sigmoid(logits).cpu().numpy().ravel()


def best_f1_threshold(y_true, probs):
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    f1 = (
        2
        * precision[:-1]
        * recall[:-1]
        / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    )
    return float(thresholds[np.argmax(f1)])


def report(name, y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    return {
        "model": name,
        "threshold": round(threshold, 4),
        "Precision": round(precision_score(y_true, preds, zero_division=0), 4),
        "Recall": round(recall_score(y_true, preds), 4),
        "F1": round(f1_score(y_true, preds, zero_division=0), 4),
        "ROC_AUC": round(roc_auc_score(y_true, probs), 4),
        "PR_AUC": round(average_precision_score(y_true, probs), 4),
    }


y_val_np = y_val.to_numpy().astype(int)
y_test_np = y_test.to_numpy().astype(int)

# PyTorch model: threshold chosen on validation, then applied to test once.

nn_thr = best_f1_threshold(y_val_np, predict_proba(model, X_val_s))
nn_row = report("PyTorch MLP", y_test_np, predict_proba(model, X_test_s), nn_thr)

# scikit-learn baseline: same split, same engineered features, same scaler, same threshold rule.

logres = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
lr_thr = best_f1_threshold(y_val_np, logres.predict_proba(X_val_s)[:, 1])
lr_row = report(
    "Logistic Regression", y_test_np, logres.predict_proba(X_test_s)[:, 1], lr_thr
)

results = pd.DataFrame([nn_row, lr_row]).set_index("model").round(4)
print(results)
print(
    f"Reference points: default rate {base_rate:.3f} (PR-AUC of random guessing), ROC-AUC of random guessing 0.5"
)
results.to_csv(ROOT / "reports" / "01_tabular_results.csv")
