
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve
)


# ==========================================
# 1. LOAD DATA
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "events_features.csv"

df = pd.read_csv(
    DATA_PATH,
    dtype={"anomaly_group_id": "string"}
)

print("Dataset loaded:", df.shape)


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

y = df["is_anomalous"]

X = df.drop(columns=[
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
], errors="ignore")

numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()

categorical_columns = [
    "country",
    "device",
    "instrument",
    "method",
    "kyc_change_type"
]


# ==========================================
# 3. PREPROCESSING
# ==========================================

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


# ==========================================
# 4. TRAIN / VALIDATION SPLIT
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)


# ==========================================
# 5. EXPERIMENT CONFIGURATIONS
# ==========================================

experiments = [
    {"n_estimators": 100, "max_samples": "auto", "max_features": 1.0},
    {"n_estimators": 200, "max_samples": "auto", "max_features": 1.0},
    {"n_estimators": 300, "max_samples": "auto", "max_features": 1.0},
    {"n_estimators": 200, "max_samples": 0.5, "max_features": 1.0},
    {"n_estimators": 200, "max_samples": 0.75, "max_features": 1.0},
    {"n_estimators": 200, "max_samples": "auto", "max_features": 0.8},
]


# ==========================================
# 6. TRAIN AND EVALUATE EXPERIMENTS
# ==========================================

results = []

for i, config in enumerate(experiments, start=1):

    print(f"\nRunning experiment {i}/{len(experiments)}")
    print("Configuration:", config)

    model = IsolationForest(
        n_estimators=config["n_estimators"],
        max_samples=config["max_samples"],
        max_features=config["max_features"],
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_processed)

    val_scores = -model.decision_function(X_val_processed)

    val_pr_auc = average_precision_score(y_val, val_scores)

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        val_scores
    )

    target_recall = 0.60
    valid_indices = np.where(recall[:-1] >= target_recall)[0]

    if len(valid_indices) > 0:
        best_index = valid_indices[-1]
        threshold = thresholds[best_index]

        val_precision = precision[best_index]
        val_recall = recall[best_index]
    else:
        threshold = np.inf
        val_precision = 0.0
        val_recall = 0.0

    results.append({
        "experiment": i,
        "n_estimators": config["n_estimators"],
        "max_samples": config["max_samples"],
        "max_features": config["max_features"],
        "validation_PR_AUC": val_pr_auc,
        "validation_precision": val_precision,
        "validation_recall": val_recall,
        "threshold": threshold
    })


# ==========================================
# 7. COMPARE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="validation_PR_AUC",
    ascending=False
)

print("\n========== EXPERIMENT RESULTS ==========")
print(results_df.to_string(index=False))

OUTPUT_PATH = (
    PROJECT_ROOT / "reports" / "isolation_forest_experiments.csv"
)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(OUTPUT_PATH, index=False)

print("\nResults saved to:", OUTPUT_PATH)
