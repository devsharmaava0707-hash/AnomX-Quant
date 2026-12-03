import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from collections import defaultdict, deque

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "events_features.csv"
)

ARTIFACT_DIR = (
    PROJECT_ROOT
    / "MODELS"
    / "LSTM_AUTOENCODER"
    / "artifacts"
)

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCE_LENGTH = 10
HISTORY_LENGTH = SEQUENCE_LENGTH - 1

TARGET_COLUMN = "is_anomalous"

# Chronological split boundaries
TRAIN_RATIO = 0.70
VAL_RATIO = 0.85


# ============================================================
# 2. LOAD AND SORT DATA
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(
    DATA_PATH,
    dtype={"anomaly_group_id": "string"}
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="raise"
)

# Stable sorting preserves original order for tied timestamps.
df = df.sort_values(
    "timestamp",
    kind="stable"
).reset_index(drop=True)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# 3. SEPARATE FEATURES AND METADATA
# ============================================================

excluded_columns = [
    "is_anomalous",
    "anomaly_type",
    "anomaly_severity",
    "user_is_anomalous",
    "anomaly_group_id",
    "event_id",
    "user_id",
    "timestamp",
    "event_type",
    "ip_address"
]

required_columns = [
    "is_anomalous",
    "user_id",
    "timestamp",
    "anomaly_group_id",
    "anomaly_type"
]

missing_required = [
    col for col in required_columns
    if col not in df.columns
]

if missing_required:
    raise ValueError(
        f"Missing required columns: {missing_required}"
    )

y = df[TARGET_COLUMN].astype(int).to_numpy()

user_ids = df["user_id"].to_numpy()

anomaly_group_ids = (
    df["anomaly_group_id"]
    .fillna("")
    .astype(str)
    .to_numpy()
)

anomaly_types = (
    df["anomaly_type"]
    .fillna("normal")
    .astype(str)
    .to_numpy()
)

X = df.drop(
    columns=excluded_columns,
    errors="ignore"
)

numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = [
    "country",
    "device",
    "instrument",
    "method",
    "kyc_change_type"
]

missing_categorical = [
    col for col in categorical_columns
    if col not in X.columns
]

if missing_categorical:
    raise ValueError(
        f"Missing categorical columns: {missing_categorical}"
    )

print("\nFeature separation completed!")
print("Numerical features:", len(numerical_columns))
print("Categorical features:", len(categorical_columns))
print("Total input features:", X.shape[1])


# ============================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

n = len(df)

train_end = int(n * TRAIN_RATIO)
val_end = int(n * VAL_RATIO)

# The split of each event is determined by its position.
# A sequence belongs to the split of its final event.

print("\n========== CHRONOLOGICAL SPLIT ==========")

print("Training rows:", train_end)
print("Validation rows:", val_end - train_end)
print("Testing rows:", n - val_end)

print("\nAnomaly distribution:")

print(
    "Training:",
    int(y[:train_end].sum()),
    "/",
    train_end
)

print(
    "Validation:",
    int(y[train_end:val_end].sum()),
    "/",
    val_end - train_end
)

print(
    "Testing:",
    int(y[val_end:].sum()),
    "/",
    n - val_end
)


# ============================================================
# 5. FIT PREPROCESSOR ON NORMAL TRAINING ROWS ONLY
# ============================================================

print("\nCreating preprocessing pipelines...")

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    (
        "numerical",
        numerical_pipeline,
        numerical_columns
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_columns
    )
])

normal_train_mask = (
    y[:train_end] == 0
)

X_normal_train = X.iloc[:train_end].loc[
    normal_train_mask
]

if len(X_normal_train) == 0:
    raise ValueError(
        "No normal training events available."
    )

print(
    "Normal training rows used for preprocessing:",
    len(X_normal_train)
)

print("\nFitting preprocessor...")

preprocessor.fit(X_normal_train)

# Transform all events using the same fitted preprocessor.
# Validation and test data do not influence fitted parameters.

X_processed = preprocessor.transform(X)

if hasattr(X_processed, "toarray"):
    X_processed = X_processed.toarray()

X_processed = np.asarray(
    X_processed,
    dtype=np.float32
)

print("Preprocessing completed!")

print(
    "Processed feature shape:",
    X_processed.shape
)


# ============================================================
# 6. GENERATE USER-WISE CHRONOLOGICAL SEQUENCES
# ============================================================

print("\nGenerating chronological user sequences...")

train_sequences = []

val_sequences = []
test_sequences = []

train_positions = []

val_labels = []
test_labels = []

val_positions = []
test_positions = []

# Retain anomaly metadata for evaluation.
val_group_ids = []
test_group_ids = []

val_anomaly_types = []
test_anomaly_types = []

# Each user has a separate history of previous event positions.
user_history = defaultdict(
    lambda: deque(maxlen=HISTORY_LENGTH)
)

# Track event coverage.
scored_event_positions = set()

insufficient_history = {
    "train": 0,
    "validation": 0,
    "test": 0
}

discarded_anomalous_train_windows = 0

for position in range(n):

    user_id = user_ids[position]

    history = user_history[user_id]

    # Generate a sequence only after 9 previous events
    # from the same user are available.

    if len(history) == HISTORY_LENGTH:

        sequence_positions = (
            list(history) + [position]
        )

        sequence = X_processed[
            sequence_positions
        ]

        # Determine split using the final event.
        if position < train_end:

            # Training sequences must contain only normal events.
            sequence_labels = y[sequence_positions]

            if np.all(sequence_labels == 0):

                train_sequences.append(sequence)

                train_positions.append(
                    position
                )

            else:

                discarded_anomalous_train_windows += 1

        elif position < val_end:

            # Validation sequences can contain earlier anomalies.
            val_sequences.append(sequence)

            val_labels.append(
                y[position]
            )

            val_positions.append(
                position
            )

            val_group_ids.append(
                anomaly_group_ids[position]
            )

            val_anomaly_types.append(
                anomaly_types[position]
            )

            scored_event_positions.add(position)

        else:

            # Test sequences can contain earlier anomalies.
            test_sequences.append(sequence)

            test_labels.append(
                y[position]
            )

            test_positions.append(
                position
            )

            test_group_ids.append(
                anomaly_group_ids[position]
            )

            test_anomaly_types.append(
                anomaly_types[position]
            )

            scored_event_positions.add(position)

    else:

        # Count events that cannot yet form a complete sequence.
        if position < train_end:
            insufficient_history["train"] += 1

        elif position < val_end:
            insufficient_history["validation"] += 1

        else:
            insufficient_history["test"] += 1

    # Add current event after generating its sequence.
    # This prevents an event from appearing in its own history.
    history.append(position)


# ============================================================
# 7. CONVERT SEQUENCES INTO NUMPY ARRAYS
# ============================================================

print("\nConverting sequences into NumPy arrays...")

if not train_sequences:
    raise ValueError(
        "No normal training sequences were generated."
    )

if not val_sequences:
    raise ValueError(
        "No validation sequences were generated."
    )

if not test_sequences:
    raise ValueError(
        "No test sequences were generated."
    )

X_train = np.asarray(
    train_sequences,
    dtype=np.float32
)

X_val = np.asarray(
    val_sequences,
    dtype=np.float32
)

X_test = np.asarray(
    test_sequences,
    dtype=np.float32
)

train_positions = np.asarray(
    train_positions,
    dtype=np.int64
)

val_positions = np.asarray(
    val_positions,
    dtype=np.int64
)

test_positions = np.asarray(
    test_positions,
    dtype=np.int64
)

y_val = np.asarray(
    val_labels,
    dtype=np.int64
)

y_test = np.asarray(
    test_labels,
    dtype=np.int64
)

val_group_ids = np.asarray(
    val_group_ids,
    dtype=str
)

test_group_ids = np.asarray(
    test_group_ids,
    dtype=str
)

val_anomaly_types = np.asarray(
    val_anomaly_types,
    dtype=str
)

test_anomaly_types = np.asarray(
    test_anomaly_types,
    dtype=str
)


# ============================================================
# 8. REPORT EVENT COVERAGE
# ============================================================

print("\n========== EVENT COVERAGE ==========")

split_information = [
    (
        "Training",
        0,
        train_end,
        len(train_positions)
    ),
    (
        "Validation",
        train_end,
        val_end,
        len(val_positions)
    ),
    (
        "Testing",
        val_end,
        n,
        len(test_positions)
    )
]

for name, start, end, scored_count in split_information:

    total_events = end - start

    coverage = (
        scored_count / total_events * 100
        if total_events else 0
    )

    print(f"\n{name}:")
    print("Total events:", total_events)
    print("Scored events:", scored_count)
    print(
        "Excluded due to insufficient history:",
        insufficient_history[
            {"Training": "train", "Validation": "validation", "Testing": "test"}[name]
        ]
    )
    print("Coverage:", round(coverage, 2), "%")

print(
    "\nTraining windows discarded because they contained anomalies:",
    discarded_anomalous_train_windows
)


# ============================================================
# 9. REPORT ANOMALY DISTRIBUTION
# ============================================================

print("\n========== SEQUENCE DISTRIBUTION ==========")

print("Training sequences:", X_train.shape)
print("Validation sequences:", X_val.shape)
print("Testing sequences:", X_test.shape)

print(
    "\nValidation anomalies:",
    int(y_val.sum())
)

print(
    "Validation normal:",
    int((y_val == 0).sum())
)

print(
    "\nTest anomalies:",
    int(y_test.sum())
)

print(
    "Test normal:",
    int((y_test == 0).sum())
)

print("\nValidation anomaly types:")

print(
    pd.Series(val_anomaly_types).value_counts()
)

print("\nTest anomaly types:")

print(
    pd.Series(test_anomaly_types).value_counts()
)


# ============================================================
# 10. SAVE SEQUENCES AND METADATA
# ============================================================

print("\nSaving sequence artifacts...")

np.savez_compressed(
    ARTIFACT_DIR / "sequences.npz",

    X_train=X_train,
    X_val=X_val,
    X_test=X_test,

    y_val=y_val,
    y_test=y_test,

    train_positions=train_positions,
    val_positions=val_positions,
    test_positions=test_positions,

    val_group_ids=val_group_ids,
    test_group_ids=test_group_ids,

    val_anomaly_types=val_anomaly_types,
    test_anomaly_types=test_anomaly_types
)

joblib.dump(
    preprocessor,
    ARTIFACT_DIR / "preprocessor.joblib"
)

metadata = {
    "sequence_length": SEQUENCE_LENGTH,
    "history_length": HISTORY_LENGTH,

    "numerical_features": numerical_columns,
    "categorical_features": categorical_columns,

    "input_feature_count": int(X.shape[1]),
    "processed_feature_count": int(X_processed.shape[1]),

    "training_sequences": int(len(X_train)),
    "validation_sequences": int(len(X_val)),
    "test_sequences": int(len(X_test)),

    "normal_training_sequences_only": True,

    "preprocessor_fitted_on": (
        "Normal training events only"
    ),

    "sequence_policy": (
        "Nine previous events and current event "
        "from the same user, ordered chronologically"
    ),

    "split_policy": (
        "Split determined by final event position; "
        "earlier events may come from previous splits"
    ),

    "evaluation_policy": (
        "Labels and anomaly metadata belong to "
        "the final event in each sequence"
    ),

    "insufficient_history": {
        key: int(value)
        for key, value in insufficient_history.items()
    },

    "discarded_anomalous_training_windows": int(
        discarded_anomalous_train_windows
    ),

    "split": {
        "training": TRAIN_RATIO,
        "validation": VAL_RATIO - TRAIN_RATIO,
        "testing": 1.0 - VAL_RATIO
    }
}

with open(
    ARTIFACT_DIR / "sequence_config.json",
    "w"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )


# ============================================================
# 11. COMPLETION
# ============================================================

print("\n========== SEQUENCE PREPARATION COMPLETE ==========")

print("Saved files:")

print(
    ARTIFACT_DIR / "sequences.npz"
)

print(
    ARTIFACT_DIR / "preprocessor.joblib"
)

print(
    ARTIFACT_DIR / "sequence_config.json"
)

print("\nReady for LSTM Autoencoder development!")
