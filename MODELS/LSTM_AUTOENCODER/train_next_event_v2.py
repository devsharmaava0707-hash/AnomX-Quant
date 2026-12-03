import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

# ============================================================
# 1. CONFIGURATION
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
SEQUENCE_PATH = ARTIFACT_DIR / "sequences.npz"
MODEL_DIR = ARTIFACT_DIR / "next_event_v2"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [42, 52, 62, 72, 82]
SEQ_LEN = 10                  # 9 context events + 1 target event
BATCH_SIZE = 256
MAX_EPOCHS = 60
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.2
PATIENCE = 8
MIN_DELTA = 1e-4
GRAD_CLIP = 1.0

# Scoring
SIGMA_FLOOR = 0.10            # features are standardized, so this is in std units
Z2_CLIP = 100.0               # stops one feature from dominating the score
TOP_K = 5                     # for the "topk" score
SCORE_MODE = "mean"           # "mean" or "topk"; both are printed every epoch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. LOAD DATA
# ============================================================
print("=" * 65)
print("ANOMX - NEXT EVENT LSTM v2")
print("=" * 65)
print("Device:", DEVICE)

data = np.load(SEQUENCE_PATH)
X_train_full = data["X_train"].astype(np.float32)
X_val_full = data["X_val"].astype(np.float32)
y_val = data["y_val"].astype(np.int64)

assert X_train_full.shape[1] == SEQ_LEN, "Unexpected sequence length"
assert X_train_full.shape[2] == X_val_full.shape[2], "Feature count mismatch"
assert len(X_val_full) == len(y_val), "Labels do not match validation sequences"
assert len(np.unique(y_val)) == 2, "Validation needs both classes"

X_train, Y_train = X_train_full[:, :-1], X_train_full[:, -1]
X_val, Y_val = X_val_full[:, :-1], X_val_full[:, -1]
INPUT_SIZE = X_train.shape[2]

print(f"Train {X_train.shape} | Val {X_val.shape} | Features {INPUT_SIZE}")
print(f"Val anomalies: {int(y_val.sum())} ({y_val.mean():.3%}) "
      f"<- random-guess PR-AUC")

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)),
    batch_size=BATCH_SIZE, shuffle=True,
    pin_memory=(DEVICE.type == "cuda"),
)
X_val_t = torch.from_numpy(X_val).to(DEVICE)
Y_val_t = torch.from_numpy(Y_val).to(DEVICE)


# ============================================================
# 3. MODEL: predicts the CHANGE from the last context event
# ============================================================
class NextEventLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, input_size),
        )

    def forward(self, x):
        _, (h, _) = self.lstm(self.input_norm(x))
        delta = self.head(self.norm(h[-1]))
        return x[:, -1, :] + delta   # start from "same as previous event"


# ============================================================
# 4. RESIDUALS AND SCORING
# ============================================================
@torch.no_grad()
def get_residuals(model, X, Y):
    model.eval()
    out = []
    for i in range(0, len(X), BATCH_SIZE):
        out.append((model(X[i:i + BATCH_SIZE]) - Y[i:i + BATCH_SIZE]).cpu().numpy())
    return np.concatenate(out)


def fit_scale(residuals_normal):
    mu = residuals_normal.mean(axis=0)
    sigma = np.maximum(residuals_normal.std(axis=0), SIGMA_FLOOR)
    return mu, sigma


def score_residuals(residuals, mu, sigma, mode):
    z2 = np.minimum(((residuals - mu) / sigma) ** 2, Z2_CLIP)
    if mode == "topk":
        return np.sort(z2, axis=1)[:, -TOP_K:].mean(axis=1)
    return z2.mean(axis=1)


def evaluate(model):
    res = get_residuals(model, X_val_t, Y_val_t)
    mu, sigma = fit_scale(res[y_val == 0])
    return {m: average_precision_score(y_val, score_residuals(res, mu, sigma, m))
            for m in ("mean", "topk")}


# ============================================================
# 5. TRAIN ONE MODEL
# ============================================================
def train_one_model(seed):
    print("\n" + "=" * 65)
    print(f"TRAINING SEED {seed}")
    print("=" * 65)
    set_seed(seed)

    model = NextEventLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5)
    loss_fn = nn.SmoothL1Loss()   # robust to noisy normal targets

    ckpt = MODEL_DIR / f"model_seed_{seed}.pt"
    best, best_epoch, bad = -np.inf, 0, 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            total += loss.item() * len(bx)
        train_loss = total / len(train_loader.dataset)

        aucs = evaluate(model)
        monitor = aucs[SCORE_MODE]
        scheduler.step(monitor)
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_pr_auc_mean": aucs["mean"],
                        "val_pr_auc_topk": aucs["topk"], "lr": lr})
        print(f"Epoch {epoch:02d} | loss {train_loss:.5f} | "
              f"PR-AUC mean {aucs['mean']:.4f} topk {aucs['topk']:.4f} | lr {lr:.6f}")

        if monitor > best + MIN_DELTA:
            best, best_epoch, bad = monitor, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= PATIENCE:
                print("Early stopping.")
                break

    pd.DataFrame(history).to_csv(MODEL_DIR / f"history_seed_{seed}.csv", index=False)
    print(f"Best epoch {best_epoch} | best val PR-AUC ({SCORE_MODE}) {best:.4f}")
    return {"seed": seed, "best_epoch": best_epoch, "best_pr_auc": float(best)}


training_results = [train_one_model(s) for s in SEEDS]

# ============================================================
# 6. ENSEMBLE (each model scored on its own scale, then averaged)
# ============================================================
print("\n" + "=" * 65)
print("ENSEMBLE")
print("=" * 65)

scores_by_mode = {"mean": [], "topk": []}
scale_store = {}

for seed in SEEDS:
    model = NextEventLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_DIR / f"model_seed_{seed}.pt",
                                     map_location=DEVICE, weights_only=True))
    res = get_residuals(model, X_val_t, Y_val_t)
    mu, sigma = fit_scale(res[y_val == 0])
    scale_store[f"mu_{seed}"], scale_store[f"sigma_{seed}"] = mu, sigma
    for mode in scores_by_mode:
        scores_by_mode[mode].append(score_residuals(res, mu, sigma, mode))

ensemble = {m: np.mean(v, axis=0) for m, v in scores_by_mode.items()}
np.savez(MODEL_DIR / "scales.npz", **scale_store)

for mode, sc in ensemble.items():
    print(f"Ensemble val PR-AUC ({mode}): {average_precision_score(y_val, sc):.4f}")
print(f"Random baseline:               {y_val.mean():.4f}")

final_scores = ensemble[SCORE_MODE]
ensemble_pr_auc = average_precision_score(y_val, final_scores)

# ============================================================
# 7. THRESHOLD (best F1 on validation) AND REPORT
# ============================================================
precision, recall, thresholds = precision_recall_curve(y_val, final_scores)
f1_vals = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
threshold = float(thresholds[int(np.argmax(f1_vals))])
pred = (final_scores >= threshold).astype(int)

val_p = precision_score(y_val, pred, zero_division=0)
val_r = recall_score(y_val, pred, zero_division=0)
val_f1 = f1_score(y_val, pred, zero_division=0)

print(f"\nThreshold {threshold:.4f} | P {val_p:.3f} | R {val_r:.3f} | F1 {val_f1:.3f}")
print(confusion_matrix(y_val, pred))

config = {
    "model": "Next-event LSTM v2 (residual head, z-scored per-feature scoring)",
    "input_size": INPUT_SIZE, "hidden_size": HIDDEN_SIZE, "num_layers": NUM_LAYERS,
    "dropout": DROPOUT, "seeds": SEEDS, "score_mode": SCORE_MODE, "top_k": TOP_K,
    "sigma_floor": SIGMA_FLOOR, "z2_clip": Z2_CLIP,
    "ensemble_val_pr_auc": float(ensemble_pr_auc),
    "val_threshold": threshold, "val_precision": float(val_p),
    "val_recall": float(val_r), "val_f1": float(val_f1),
    "training_results": training_results,
}
with open(MODEL_DIR / "config.json", "w") as f:
    json.dump(config, f, indent=4)

pd.DataFrame({"actual_label": y_val, "score_mean": ensemble["mean"],
              "score_topk": ensemble["topk"], "predicted": pred}
             ).to_csv(MODEL_DIR / "validation_predictions.csv", index=False)

print("\nDone. Test set not used. Validation numbers are optimistic "
      "(epoch, scale and threshold were all chosen on validation).")