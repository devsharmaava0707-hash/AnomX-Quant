
import json
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from datetime import datetime, timezone

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score,
    precision_recall_curve
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "events_features.csv"

MODEL_DIR = PROJECT_ROOT / "MODELS" / "ISOLATION_FOREST" / "artifacts"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMN = "is_anomalous"

MODEL_CONFIG = {
    "n_estimators": 500,
    "max_samples": 1.0,
    "max_features": 0.5,
    "bootstrap": False,
    "contamination": "auto",
    "random_seeds": list(range(20, 30)),
    "target_recall": 0.60
}


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(
    DATA_PATH,
    dtype={"anomaly_group_id": "string"}
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = df.sort_values("timestamp").reset_index(drop=True)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ============================================================
# 3. SEPARATE FEATURES AND TARGET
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

y = df[TARGET_COLUMN].astype(int)

X = df.drop(columns=excluded_columns, errors="ignore")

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
    col for col in categorical_columns if col not in X.columns
]

if missing_categorical:
    raise ValueError(
        f"Missing categorical columns: {missing_categorical}"
    )

print("\nFeature separation completed!")
print("Numerical features:", len(numerical_columns))
print("Categorical features:", len(categorical_columns))
print("Total features:", X.shape[1])


# ============================================================
# 4. CHRONOLOGICAL TRAIN / VALIDATION / TEST SPLIT
# ============================================================

n = len(df)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

print("\nChronological split completed!")

print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test.shape)

print("\nAnomaly distribution:")
print("Training:", y_train.sum(), "/", len(y_train))
print("Validation:", y_val.sum(), "/", len(y_val))
print("Testing:", y_test.sum(), "/", len(y_test))


# ============================================================
# 5. PREPROCESSING
# ============================================================

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

print("\nFitting preprocessing pipeline...")

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("Preprocessing completed!")
print("Processed training shape:", X_train_processed.shape)


# ============================================================
# 6. TRAIN ISOLATION FOREST ENSEMBLE
# ============================================================

models = []

print("\nTraining Isolation Forest ensemble...")

for seed in MODEL_CONFIG["random_seeds"]:

    print(f"Training model with seed {seed}...")

    model = IsolationForest(
        n_estimators=MODEL_CONFIG["n_estimators"],
        max_samples=MODEL_CONFIG["max_samples"],
        max_features=MODEL_CONFIG["max_features"],
        bootstrap=MODEL_CONFIG["bootstrap"],
        contamination=MODEL_CONFIG["contamination"],
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X_train_processed)

    models.append(model)

print("\nEnsemble training completed!")


# ============================================================
# 7. GENERATE ENSEMBLE ANOMALY SCORES
# ============================================================

print("\nGenerating anomaly scores...")

val_anomaly_scores = np.mean(
    [
        -model.decision_function(X_val_processed)
        for model in models
    ],
    axis=0
)

test_anomaly_scores = np.mean(
    [
        -model.decision_function(X_test_processed)
        for model in models
    ],
    axis=0
)


# ============================================================
# 8. SELECT THRESHOLD USING VALIDATION DATA
# ============================================================

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_anomaly_scores
)

target_recall = MODEL_CONFIG["target_recall"]

valid_indices = np.where(
    recall[:-1] >= target_recall
)[0]

if len(valid_indices) == 0:
    raise ValueError(
        "Could not find a threshold for the target recall."
    )

best_index = valid_indices[-1]
best_threshold = float(thresholds[best_index])

print("\n========== VALIDATION RESULTS ==========")

print("Selected threshold:", best_threshold)
print("Validation precision:", precision[best_index])
print("Validation recall:", recall[best_index])
print(
    "Validation PR-AUC:",
    average_precision_score(y_val, val_anomaly_scores)
)


# ============================================================
# 9. FINAL TEST EVALUATION
# ============================================================

test_predictions = (
    test_anomaly_scores >= best_threshold
).astype(int)

print("\n========== FINAL TEST RESULTS ==========")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

test_pr_auc = average_precision_score(
    y_test,
    test_anomaly_scores
)

print("\nTest PR-AUC:", test_pr_auc)

true_positives = int(
    ((y_test == 1) & (test_predictions == 1)).sum()
)

false_positives = int(
    ((y_test == 0) & (test_predictions == 1)).sum()
)

false_negatives = int(
    ((y_test == 1) & (test_predictions == 0)).sum()
)

print("\nTrue positives:", true_positives)
print("False positives:", false_positives)
print("False negatives:", false_negatives)


# ============================================================
# 10. SAVE MODEL ARTIFACTS
# ============================================================

print("\nSaving model artifacts...")

joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.joblib"
)

joblib.dump(
    models,
    MODEL_DIR / "isolation_forest_ensemble.joblib"
)

model_metadata = {
    "model": "Isolation Forest Ensemble",
    "configuration": MODEL_CONFIG,
    "threshold": best_threshold,
    "features": {
        "numerical": numerical_columns,
        "categorical": categorical_columns,
        "total_input_features": X.shape[1]
    },
    "processed_feature_count": int(X_train_processed.shape[1]),
    "split": {
        "train": 0.70,
        "validation": 0.15,
        "test": 0.15,
        "method": "chronological"
    },
    "validation": {
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "pr_auc": float(
            average_precision_score(y_val, val_anomaly_scores)
        )
    },
    "test": {
        "pr_auc": float(test_pr_auc),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives
    },
    "trained_at_utc": datetime.now(timezone.utc).isoformat()
}

with open(MODEL_DIR / "model_config.json", "w") as file:
    json.dump(model_metadata, file, indent=4)

print("\nAll artifacts saved successfully!")

print("\nSaved files:")
print(MODEL_DIR / "preprocessor.joblib")
print(MODEL_DIR / "isolation_forest_ensemble.joblib")
print(MODEL_DIR / "model_config.json")

print("\nIsolation Forest training pipeline completed!")
