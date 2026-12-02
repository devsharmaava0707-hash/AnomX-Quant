
import pandas as pd
import numpy as np

from pathlib import Path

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


# ==========================================
# 1. LOAD DATA
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "events_features.csv"

df = pd.read_csv(
    DATA_PATH,
    dtype={"anomaly_group_id": "string"}
)

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

if df["timestamp"].isna().any():
    raise ValueError("Invalid timestamps found in dataset.")

print("Dataset loaded:", df.shape)


# ==========================================
# 2. CHRONOLOGICAL SORTING
# ==========================================

df = df.sort_values("timestamp").reset_index(drop=True)

print("Earliest event:", df["timestamp"].min())
print("Latest event:", df["timestamp"].max())


# ==========================================
# 3. SEPARATE FEATURES AND TARGET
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


# ==========================================
# 4. IDENTIFY COLUMN TYPES
# ==========================================

numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()

categorical_columns = [
    "country",
    "device",
    "instrument",
    "method",
    "kyc_change_type"
]


# ==========================================
# 5. PREPROCESSING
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
# 6. CHRONOLOGICAL SPLIT
# ==========================================

total_rows = len(df)

train_end = int(total_rows * 0.70)
val_end = int(total_rows * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

print("\nChronological split completed!")

print("Training:", X_train.shape, y_train.sum(), "anomalies")
print("Validation:", X_val.shape, y_val.sum(), "anomalies")
print("Testing:", X_test.shape, y_test.sum(), "anomalies")

print("\n========== SPLIT DATE RANGES ==========")

for name, start, end in [
    ("Training", 0, train_end),
    ("Validation", train_end, val_end),
    ("Testing", val_end, total_rows)
]:
    section = df.iloc[start:end]

    print(
        f"{name}: "
        f"{section['timestamp'].min()} "
        f"to {section['timestamp'].max()}"
    )


print("\n========== SIMULTANEOUS EVENT CHECK ==========")

duplicate_events = df.duplicated(
    subset=["user_id", "timestamp"],
    keep=False
)

print("Events sharing user and timestamp:", duplicate_events.sum())
# ==========================================
# 7. PREPROCESSING
# ==========================================

print("\nApplying preprocessing...")

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print("Preprocessing completed!")


# ==========================================
# 8. TRAIN ISOLATION FOREST
# ==========================================

model = IsolationForest(
    n_estimators=300,
    max_samples=0.75,
    max_features=1.0,
    contamination="auto",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Isolation Forest...")

model.fit(X_train_processed)

print("Training completed!")


# ==========================================
# 9. VALIDATION AND THRESHOLD SELECTION
# ==========================================

val_scores = -model.decision_function(X_val_processed)

precision, recall, thresholds = precision_recall_curve(
    y_val,
    val_scores
)

TARGET_RECALL = 0.60

valid_indices = np.where(recall[:-1] >= TARGET_RECALL)[0]

if len(valid_indices) == 0:
    raise ValueError("Target recall cannot be achieved on validation data.")

best_index = valid_indices[-1]
best_threshold = thresholds[best_index]

print("\n========== VALIDATION RESULTS ==========")

print("Threshold:", best_threshold)
print("Precision:", precision[best_index])
print("Recall:", recall[best_index])


# ==========================================
# 10. FINAL TEST EVALUATION
# ==========================================

test_scores = -model.decision_function(X_test_processed)

test_predictions = (test_scores >= best_threshold).astype(int)

print("\n========== CHRONOLOGICAL TEST RESULTS ==========")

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

print(
    "\nTest PR-AUC:",
    average_precision_score(y_test, test_scores)
)
