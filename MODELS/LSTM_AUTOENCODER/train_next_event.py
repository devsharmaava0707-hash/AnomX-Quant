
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
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

SEQUENCE_PATH = ARTIFACT_DIR / "sequences.npz"
MODEL_DIR = ARTIFACT_DIR / "next_event"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEEDS = [42, 52, 62]

BATCH_SIZE = 256
MAX_EPOCHS = 60

LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001

HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.25

PATIENCE = 9
MIN_DELTA = 0.0005

GRADIENT_CLIP = 1.0

NUM_WORKERS = 0


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. LOAD SEQUENCES
# ============================================================

print("=" * 65)
print("ANOMX - NEXT EVENT LSTM")
print("=" * 65)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

if not SEQUENCE_PATH.exists():
    raise FileNotFoundError(SEQUENCE_PATH)

data = np.load(SEQUENCE_PATH)

X_train_full = data["X_train"].astype(np.float32)
X_val_full = data["X_val"].astype(np.float32)

y_val = data["y_val"].astype(np.int64)

if X_train_full.ndim != 3:
    raise ValueError("Training sequences must be 3-dimensional.")

if X_val_full.ndim != 3:
    raise ValueError("Validation sequences must be 3-dimensional.")

if X_train_full.shape[1] != 10:
    raise ValueError("Expected sequence length of 10.")

if X_train_full.shape[2] != X_val_full.shape[2]:
    raise ValueError("Training and validation feature counts differ.")

if len(X_val_full) != len(y_val):
    raise ValueError("Validation labels do not match sequences.")

if len(np.unique(y_val)) != 2:
    raise ValueError("Validation must contain both classes.")


# Previous 9 events are input.
# The 10th event is the prediction target.

X_train = X_train_full[:, :9, :]
Y_train = X_train_full[:, 9, :]

X_val = X_val_full[:, :9, :]
Y_val = X_val_full[:, 9, :]

INPUT_SIZE = X_train.shape[2]

print("\nDataset information")
print("Training input:", X_train.shape)
print("Training target:", Y_train.shape)
print("Validation input:", X_val.shape)
print("Validation target:", Y_val.shape)
print("Features:", INPUT_SIZE)
print("Validation anomalies:", int(y_val.sum()))


# ============================================================
# 4. CONVERT TO TENSORS
# ============================================================

X_train_tensor = torch.from_numpy(X_train)
Y_train_tensor = torch.from_numpy(Y_train)

X_val_tensor = torch.from_numpy(X_val)
Y_val_tensor = torch.from_numpy(Y_val)

train_dataset = TensorDataset(
    X_train_tensor,
    Y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(DEVICE.type == "cuda")
)

X_val_tensor = X_val_tensor.to(DEVICE)
Y_val_tensor = Y_val_tensor.to(DEVICE)


# ============================================================
# 5. NEXT EVENT LSTM MODEL
# ============================================================

class NextEventLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.25
    ):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.normalization = nn.LayerNorm(hidden_size)

        self.dropout = nn.Dropout(dropout)

        self.prediction_head = nn.Sequential(

            nn.Linear(hidden_size, hidden_size),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_size, hidden_size // 2),

            nn.GELU(),

            nn.Linear(hidden_size // 2, input_size)

        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        # Last layer's final hidden state.
        representation = hidden[-1]

        representation = self.normalization(
            representation
        )

        representation = self.dropout(
            representation
        )

        prediction = self.prediction_head(
            representation
        )

        return prediction


# ============================================================
# 6. LOSS FUNCTION
# ============================================================

def calculate_loss(prediction, actual):

    return torch.mean(
        (prediction - actual) ** 2
    )


# ============================================================
# 7. CALCULATE EVENT ERRORS
# ============================================================

def calculate_errors(model, inputs, targets):

    model.eval()

    all_errors = []

    with torch.no_grad():

        for start in range(0, len(inputs), BATCH_SIZE):

            end = start + BATCH_SIZE

            batch_x = inputs[start:end]
            batch_y = targets[start:end]

            predicted = model(batch_x)

            errors = torch.mean(
                (predicted - batch_y) ** 2,
                dim=1
            )

            all_errors.append(
                errors.cpu().numpy()
            )

    return np.concatenate(all_errors)


# ============================================================
# 8. TRAIN ONE MODEL
# ============================================================

def train_one_model(seed):

    print("\n" + "=" * 65)
    print(f"TRAINING MODEL - SEED {seed}")
    print("=" * 65)

    set_seed(seed)

    model = NextEventLSTM(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-5
    )

    best_pr_auc = -np.inf
    best_epoch = 0
    epochs_without_improvement = 0

    checkpoint_path = (
        MODEL_DIR / f"model_seed_{seed}.pt"
    )

    history = []

    for epoch in range(MAX_EPOCHS):

        model.train()

        total_train_loss = 0.0

        for batch_x, batch_y in train_loader:

            batch_x = batch_x.to(DEVICE, non_blocking=True)
            batch_y = batch_y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            prediction = model(batch_x)

            loss = calculate_loss(
                prediction,
                batch_y
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                GRADIENT_CLIP
            )

            optimizer.step()

            total_train_loss += (
                loss.item() * len(batch_x)
            )

        train_loss = (
            total_train_loss / len(train_dataset)
        )

        # Validation prediction errors.
        val_errors = calculate_errors(
            model,
            X_val_tensor,
            Y_val_tensor
        )

        val_pr_auc = average_precision_score(
            y_val,
            val_errors
        )

        scheduler.step(val_pr_auc)

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_pr_auc": val_pr_auc,
            "learning_rate": current_lr
        })

        print(
            f"Epoch [{epoch + 1:02d}/{MAX_EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Val PR-AUC: {val_pr_auc:.6f} | "
            f"LR: {current_lr:.7f}"
        )

        if val_pr_auc > best_pr_auc + MIN_DELTA:

            best_pr_auc = val_pr_auc
            best_epoch = epoch + 1

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print("  Best checkpoint saved.")

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping.")
            break

    history_path = (
        MODEL_DIR / f"history_seed_{seed}.csv"
    )

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    print(f"\nBest epoch: {best_epoch}")
    print(f"Best validation PR-AUC: {best_pr_auc:.6f}")

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_pr_auc": best_pr_auc,
        "checkpoint": str(checkpoint_path)
    }


# ============================================================
# 9. TRAIN THE ENSEMBLE
# ============================================================

training_results = []

for seed in SEEDS:

    result = train_one_model(seed)

    training_results.append(result)


# ============================================================
# 10. LOAD BEST MODELS
# ============================================================

print("\n" + "=" * 65)
print("BUILDING ENSEMBLE")
print("=" * 65)

ensemble_models = []

for seed in SEEDS:

    checkpoint_path = (
        MODEL_DIR / f"model_seed_{seed}.pt"
    )

    model = NextEventLSTM(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(DEVICE)

    state = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)

    model.eval()

    ensemble_models.append(model)


# ============================================================
# 11. NORMALIZE AND COMBINE MODEL SCORES
# ============================================================

individual_scores = []

for model in ensemble_models:

    errors = calculate_errors(
        model,
        X_val_tensor,
        Y_val_tensor
    )

    # Use normal validation events to establish
    # each model's score scale.

    normal_errors = errors[y_val == 0]

    median_error = np.median(normal_errors)

    q25, q75 = np.percentile(
        normal_errors,
        [25, 75]
    )

    scale = max(
        q75 - q25,
        1e-8
    )

    normalized_errors = (
        errors - median_error
    ) / scale

    individual_scores.append(
        normalized_errors
    )


ensemble_scores = np.mean(
    np.stack(individual_scores),
    axis=0
)

ensemble_pr_auc = average_precision_score(
    y_val,
    ensemble_scores
)

print(
    f"\nEnsemble validation PR-AUC: "
    f"{ensemble_pr_auc:.6f}"
)


# ============================================================
# 12. SELECT VALIDATION THRESHOLD
# ============================================================

precision, recall, thresholds = precision_recall_curve(
    y_val,
    ensemble_scores
)

if len(thresholds) == 0:
    raise RuntimeError("Could not calculate thresholds.")

f1_values = (
    2 * precision[:-1] * recall[:-1]
    / np.maximum(
        precision[:-1] + recall[:-1],
        1e-12
    )
)

best_threshold_index = int(
    np.argmax(f1_values)
)

best_threshold = float(
    thresholds[best_threshold_index]
)

val_predictions = (
    ensemble_scores >= best_threshold
).astype(int)

val_precision = precision_score(
    y_val,
    val_predictions,
    zero_division=0
)

val_recall = recall_score(
    y_val,
    val_predictions,
    zero_division=0
)

val_f1 = f1_score(
    y_val,
    val_predictions,
    zero_division=0
)

val_confusion = confusion_matrix(
    y_val,
    val_predictions
)

print("\nValidation results")
print("------------------")
print("PR-AUC:", round(ensemble_pr_auc, 6))
print("Threshold:", round(best_threshold, 6))
print("Precision:", round(val_precision, 4))
print("Recall:", round(val_recall, 4))
print("F1:", round(val_f1, 4))
print("Confusion matrix:")
print(val_confusion)


# ============================================================
# 13. SAVE CONFIGURATION
# ============================================================

config = {

    "model": "Next Event Prediction LSTM Ensemble",

    "input_size": INPUT_SIZE,

    "input_sequence_length": 9,

    "prediction_target": "10th event",

    "hidden_size": HIDDEN_SIZE,

    "num_layers": NUM_LAYERS,

    "dropout": DROPOUT,

    "batch_size": BATCH_SIZE,

    "learning_rate": LEARNING_RATE,

    "weight_decay": WEIGHT_DECAY,

    "seeds": SEEDS,

    "ensemble_size": len(SEEDS),

    "training_policy": "Normal-only training sequences",

    "checkpoint_metric": "Validation PR-AUC",

    "ensemble_validation_pr_auc": float(
        ensemble_pr_auc
    ),

    "validation_threshold": best_threshold,

    "validation_precision": float(val_precision),

    "validation_recall": float(val_recall),

    "validation_f1": float(val_f1),

    "training_results": training_results,

    "device": str(DEVICE),

    "score_definition": (
        "Mean squared error between predicted and actual "
        "next-event feature vectors, normalized per model "
        "using normal validation score distribution"
    )
}

config_path = (
    MODEL_DIR / "next_event_config.json"
)

with open(config_path, "w") as file:

    json.dump(
        config,
        file,
        indent=4
    )


# ============================================================
# 14. SAVE VALIDATION SCORES
# ============================================================

validation_output = pd.DataFrame({

    "actual_label": y_val,

    "anomaly_score": ensemble_scores,

    "predicted_label": val_predictions

})

validation_output.to_csv(
    MODEL_DIR / "validation_predictions.csv",
    index=False
)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("NEXT EVENT LSTM TRAINING COMPLETE")
print("=" * 65)

print("Ensemble size:", len(ensemble_models))

print(
    "Validation PR-AUC:",
    round(ensemble_pr_auc, 6)
)

print("Validation F1:", round(val_f1, 4))

print("\nSaved artifacts:")
print(MODEL_DIR)

print("\nTest data has NOT been used.")
print("Use the test set only after selecting the final model.")
