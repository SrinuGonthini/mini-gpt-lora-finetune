import torch
import copy
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

import pandas as pd
import numpy as np
from pathlib import Path
from data import load_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
torch.manual_seed(SEED)

X_train_s, X_test_s, X_val_s, y_train, y_val, y_test = load_split()

n_features = X_train_s.shape[1]


class Classifier(nn.Module):
    def __init__(self, n_features, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x)


def make_loader(X, y, batch_size, shuffle):
    xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y.to_numpy(), dtype=torch.float32).reshape(-1, 1)
    return DataLoader(TensorDataset(xt, yt), batch_size, shuffle)


train_loader = make_loader(X_train_s, y_train, 64, True)
val_loader = make_loader(X_val_s, y_val, 256, False)
test_loader = make_loader(X_test_s, y_test, 256, False)

n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        x = torch.tensor(X, dtype=torch.float32)
        logits = model(x)
    return torch.sigmoid(logits).cpu().numpy().ravel()


def train(
    model,
    train_loader,
    val_loader,
    loss_fn,
    optimizer,
    max_epochs=50,
    patience=5,
    min_delta=1e-4,
):
    history = {"train_loss": [], "val_loss": []}
    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0

    for epoch in range(max_epochs):
        model.train()
        total_train_loss = 0.0
        for xb, yb in train_loader:
            batch_size = xb.size(0)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * batch_size
        train_loss = total_train_loss / len(train_loader.dataset)
        history["train_loss"].append(train_loss)
        model.eval()
        with torch.no_grad():
            total_val_loss = 0.0
            for xb, yb in val_loader:
                batch_size = xb.size(0)
                logits = model(xb)
                loss = loss_fn(logits, yb)
                total_val_loss += loss.item() * batch_size
        val_loss = total_val_loss / len(val_loader.dataset)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - min_delta:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"I'm stopped at this epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history, best_epoch


CONFIGS = [
    {"name": "baseline", "dropout": 0.0, "weight_decay": 0.0, "pos_weight": False},
    {"name": "dropout 0.3", "dropout": 0.3, "weight_decay": 0.0, "pos_weight": False},
    {
        "name": "weight_decay 1e-4",
        "dropout": 0.0,
        "weight_decay": 1e-4,
        "pos_weight": False,
    },
    {"name": "pos_weight", "dropout": 0.0, "weight_decay": 0.0, "pos_weight": True},
]

rows = []
trained = {}

for cfg in CONFIGS:
    torch.manual_seed(SEED)
    model = Classifier(n_features, cfg["dropout"])
    if cfg["pos_weight"]:
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3, weight_decay=cfg["weight_decay"]
    )
    history, best_epoch = train(model, train_loader, val_loader, loss_fn, optimizer)
    val_probs = predict_proba(model, X_val_s)
    rows.append(
        {
            "name": cfg["name"],
            "best_epoch": best_epoch,
            "val_roc_auc": roc_auc_score(y_val, val_probs),
            "val_pr_auc": average_precision_score(y_val, val_probs),
        }
    )
    trained[cfg["name"]] = model

df_results = pd.DataFrame(rows)
df_results.to_csv(ROOT / "reports" / "02_dropout_results.csv", index=False)
print(df_results.to_string(index=False))

best_row = df_results.loc[df_results["val_pr_auc"].idxmax()]
best_cfg_name = best_row["name"]
best_model = trained[best_cfg_name]


def bootstrap_ci(y_true, proba_a, proba_b, metric, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    n = len(y_true)
    diffs = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(metric(y_true[idx], proba_a[idx])-metric(y_true[idx], proba_b[idx]))

    return np.percentile(diffs, [2.5, 97.5])

p_mlp = predict_proba(best_model, X_test_s)
logres = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
p_lr =logres.predict_proba(X_test_s)[:,1]

ci_roc = bootstrap_ci(y_test, p_mlp ,p_lr, roc_auc_score)
ci_pr = bootstrap_ci(y_test, p_mlp, p_lr,average_precision_score)

print(f"ROC_AUC diff (MLP-LR) 95% CI:[{ci_roc[0]:.4f},{ci_roc[1]:.4f}]") 
print(f"PR_AUC diff (MLP-LR) 95% CI:[{ci_pr[0]:.4f},{ci_pr[1]:.4f}]") 

# from yestersday curves we get flat from epoch 3 and there is no overfitting 
# pos_weight model is won with difference of 