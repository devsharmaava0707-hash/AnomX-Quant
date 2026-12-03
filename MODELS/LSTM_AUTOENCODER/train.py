
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_DIR = (
    PROJECT_ROOT
    / "MODELS"
    / "LSTM_AUTOENCODER"
    / "artifacts"
)

SEQUENCE_PATH = ARTIFACT_DIR / "sequences.npz"
PREPROCESSOR_PATH = ARTIFACT_DIR / "preprocessor.joblib"

MODEL_PATH = ARTIFACT_DIR / "lstm_autoencoder.pt"
CONFIG_PATH = ARTIFACT_DIR / "model_config.json"
HISTORY_PATH = ARTIFACT_DIR / "training_history.csv"

MAX_EPOCHS = 30
BATCH_SIZE = 256

LEARNING_RATE = 0.001
PATIENCE = 5
MIN_DELTA = 0.0001

HIDDEN_SIZE = 64
LATENT_SIZE = 32
POSITION_SIZE = 8

DROPOUT = 0.2
GRADIENT_CLIP = 1.0

HISTORY_LOSS_WEIGHT = 0.30
FINAL_LOSS_WEIGHT = 0.70

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# 2. REPRODUCIBILITY
# ==================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 55)
print("LSTM AUTOENCODER TRAINING")
print("=" * 55)

print(f"Device: {DEVICE}")
print(f"Maximum epochs: {MAX_EPOCHS}")
print(f"Batch size: {BATCH_SIZE}")


# ==================================================
# 3. LOAD PREPARED SEQUENCES
# ==================================================

print("\nLoading prepared sequences...")

if not SEQUENCE_PATH.exists():
    raise FileNotFoundError(SEQUENCE_PATH)

data = np.load(SEQUENCE_PATH, allow_pickle=False)

X_train = data["X_train"].astype(np.float32)
X_val = data["X_val"].astype(np.float32)

y_val = data["y_val"].astype(np.int64)

SEQUENCE_LENGTH = X_train.shape[1]
INPUT_SIZE = X_train.shape[2]

print(f"Training shape: {X_train.shape}")
print(f"Validation shape: {X_val.shape}")
print(f"Input features: {INPUT_SIZE}")
print(f"Sequence length: {SEQUENCE_LENGTH}")

if X_train.ndim != 3 or X_val.ndim != 3:
    raise ValueError("Expected 3-dimensional sequence arrays.")

if X_train.shape[1:] != X_val.shape[1:]:
    raise ValueError("Training and validation shapes do not match.")

if SEQUENCE_LENGTH != 10:
    raise ValueError("Expected sequence length of 10.")

if len(y_val) != len(X_val):
    raise ValueError("Validation labels do not match validation sequences.")

if not np.isin(y_val, [0, 1]).all():
    raise ValueError("Validation labels must contain only 0 and 1.")

if not np.isfinite(X_train).all():
    raise ValueError("Training data contains NaN or infinite values.")

if not np.isfinite(X_val).all():
    raise ValueError("Validation data contains NaN or infinite values.")

if len(np.unique(y_val)) != 2:
    raise ValueError("Validation must contain both normal and anomalous events.")

print("\nDataset checks passed.")

print(f"Validation normal events: {(y_val == 0).sum()}")
print(f"Validation anomalies: {(y_val == 1).sum()}")


# ==================================================
# 4. CREATE DATA LOADERS
# ==================================================

print("\nPreparing data loaders...")

train_tensor = torch.from_numpy(X_train)
val_tensor = torch.from_numpy(X_val)

# Training contains only normal sequences.
train_dataset = TensorDataset(train_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# Normal-final-event validation sequences are used
# for reconstruction-loss monitoring.
normal_val_indices = np.where(y_val == 0)[0]

normal_val_tensor = val_tensor[normal_val_indices]

val_dataset = TensorDataset(normal_val_tensor)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(f"Training sequences: {len(train_dataset)}")
print(f"Normal validation sequences: {len(val_dataset)}")


# ==================================================
# 5. DEFINE LSTM AUTOENCODER
# ==================================================

class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        latent_size,
        sequence_length,
        position_size,
        dropout
    ):
        super().__init__()

        self.sequence_length = sequence_length

        # Encoder processes the input chronologically.
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        # Compress encoder output.
        self.to_latent = nn.Linear(
            hidden_size,
            latent_size
        )

        self.latent_dropout = nn.Dropout(dropout)

        # Give every decoder position its own embedding.
        self.position_embedding = nn.Embedding(
            sequence_length,
            position_size
        )

        # Decoder receives latent representation
        # combined with positional information.
        self.decoder = nn.LSTM(
            input_size=latent_size + position_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        # Reconstruct original input features.
        self.output_layer = nn.Linear(
            hidden_size,
            input_size
        )

    def forward(self, x):

        batch_size = x.size(0)

        # Encode complete sequence.
        _, (hidden, _) = self.encoder(x)

        # Create compressed representation.
        latent = self.to_latent(hidden[-1])

        latent = self.latent_dropout(latent)

        # Repeat latent vector across time.
        latent_sequence = latent.unsqueeze(1).expand(
            -1,
            self.sequence_length,
            -1
        )

        # Positional embeddings: 0 to sequence_length - 1.
        positions = torch.arange(
            self.sequence_length,
            device=x.device
        )

        position_features = self.position_embedding(positions)

        position_features = position_features.unsqueeze(0).expand(
            batch_size,
            -1,
            -1
        )

        # Combine latent representation and position.
        decoder_input = torch.cat(
            [latent_sequence, position_features],
            dim=2
        )

        # Reconstruct sequence.
        decoded, _ = self.decoder(decoder_input)

        reconstruction = self.output_layer(decoded)

        return reconstruction


# ==================================================
# 6. LOSS FUNCTION
# ==================================================

def weighted_reconstruction_loss(original, reconstructed):

    # Calculate squared error for each feature.
    squared_error = (original - reconstructed) ** 2

    # Average over features.
    # Result shape: (batch_size, sequence_length)
    timestep_error = squared_error.mean(dim=2)

    # Average errors over first 9 events.
    history_loss = timestep_error[:, :-1].mean()

    # Calculate error of final event.
    final_loss = timestep_error[:, -1].mean()

    # Give greater importance to final event.
    total_loss = (
        HISTORY_LOSS_WEIGHT * history_loss
        + FINAL_LOSS_WEIGHT * final_loss
    )

    return total_loss


# ==================================================
# 7. FINAL-EVENT ANOMALY SCORING
# ==================================================

def calculate_last_step_errors(model, tensor):

    model.eval()

    errors = []

    with torch.no_grad():

        for start in range(0, len(tensor), BATCH_SIZE):

            batch = tensor[start:start + BATCH_SIZE].to(DEVICE)

            reconstructed = model(batch)

            # Only score the final event.
            batch_errors = (
                (reconstructed[:, -1, :] - batch[:, -1, :]) ** 2
            ).mean(dim=1)

            errors.append(batch_errors.cpu().numpy())

    return np.concatenate(errors)


# ==================================================
# 8. INITIALIZE MODEL
# ==================================================

print("\nInitializing LSTM Autoencoder...")

model = LSTMAutoencoder(
    input_size=INPUT_SIZE,
    hidden_size=HIDDEN_SIZE,
    latent_size=LATENT_SIZE,
    sequence_length=SEQUENCE_LENGTH,
    position_size=POSITION_SIZE,
    dropout=DROPOUT
).to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

parameter_count = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print(f"Trainable parameters: {parameter_count:,}")


# ==================================================
# 9. TRAINING LOOP
# ==================================================

print("\nStarting training...")

best_val_pr_auc = -1.0
best_epoch = 0
epochs_without_improvement = 0

history = []

for epoch in range(MAX_EPOCHS):

    # ------------------------------
    # Training
    # ------------------------------

    model.train()

    train_loss_total = 0.0

    for (batch,) in train_loader:

        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        reconstructed = model(batch)

        loss = weighted_reconstruction_loss(
            batch,
            reconstructed
        )

        loss.backward()

        # Prevent excessively large gradients.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP
        )

        optimizer.step()

        train_loss_total += loss.item() * batch.size(0)

    train_loss = train_loss_total / len(train_dataset)

    # ------------------------------
    # Validation reconstruction loss
    # ------------------------------

    model.eval()

    val_loss_total = 0.0

    with torch.no_grad():

        for (batch,) in val_loader:

            batch = batch.to(DEVICE)

            reconstructed = model(batch)

            loss = weighted_reconstruction_loss(
                batch,
                reconstructed
            )

            val_loss_total += loss.item() * batch.size(0)

    val_loss = val_loss_total / len(val_dataset)

    # ------------------------------
    # Validation PR-AUC
    # ------------------------------

    # Score every validation sequence,
    # including anomalous and normal events.
    val_errors = calculate_last_step_errors(
        model,
        val_tensor
    )

    val_pr_auc = average_precision_score(
        y_val,
        val_errors
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_pr_auc": val_pr_auc
    })

    print(
        f"Epoch [{epoch + 1:02d}/{MAX_EPOCHS}] "
        f"Train Loss: {train_loss:.6f} | "
        f"Val Loss: {val_loss:.6f} | "
        f"Val PR-AUC: {val_pr_auc:.6f}"
    )

    # ------------------------------
    # Save best model using PR-AUC
    # ------------------------------

    if val_pr_auc > best_val_pr_auc + MIN_DELTA:

        best_val_pr_auc = val_pr_auc
        best_epoch = epoch + 1

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("  Best model checkpoint saved.")

    else:

        epochs_without_improvement += 1

    # ------------------------------
    # Early stopping
    # ------------------------------

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


# ==================================================
# 10. SAVE TRAINING HISTORY
# ==================================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)


# ==================================================
# 11. SAVE FEATURE NAMES AND CONFIGURATION
# ==================================================

print("\nSaving model configuration...")

if not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(
        f"Preprocessor not found: {PREPROCESSOR_PATH}"
    )

preprocessor = joblib.load(PREPROCESSOR_PATH)

feature_names = preprocessor.get_feature_names_out().tolist()

if len(feature_names) != INPUT_SIZE:
    raise ValueError(
        "Preprocessor feature names do not match model input size."
    )

model_config = {
    "model": "LSTM Autoencoder",

    "input_size": INPUT_SIZE,
    "sequence_length": SEQUENCE_LENGTH,

    "hidden_size": HIDDEN_SIZE,
    "latent_size": LATENT_SIZE,
    "position_size": POSITION_SIZE,
    "dropout": DROPOUT,

    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,

    "max_epochs": MAX_EPOCHS,
    "epochs_trained": len(history),
    "best_epoch": best_epoch,

    "patience": PATIENCE,
    "min_delta": MIN_DELTA,

    "history_loss_weight": HISTORY_LOSS_WEIGHT,
    "final_loss_weight": FINAL_LOSS_WEIGHT,

    "gradient_clip": GRADIENT_CLIP,

    "best_validation_pr_auc": best_val_pr_auc,

    "seed": SEED,
    "device": str(DEVICE),

    "training_policy": "Normal-only sequences",
    "checkpoint_metric": "Validation final-event PR-AUC",

    "feature_names": feature_names,

    "preprocessor_file": "preprocessor.joblib",
    "model_file": "lstm_autoencoder.pt"
}

with open(CONFIG_PATH, "w") as file:

    json.dump(
        model_config,
        file,
        indent=4
    )


# ==================================================
# 12. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("TRAINING COMPLETE")
print("=" * 55)

print(f"Device: {DEVICE}")
print(f"Epochs completed: {len(history)}")
print(f"Best epoch: {best_epoch}")
print(f"Best validation PR-AUC: {best_val_pr_auc:.6f}")

print("\nSaved artifacts:")

print(f"Model: {MODEL_PATH}")
print(f"History: {HISTORY_PATH}")
print(f"Configuration: {CONFIG_PATH}")

print("\nTraining finished successfully.")
