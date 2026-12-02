import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    average_precision_score
)
from sklearn.metrics import precision_recall_curve
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from pathlib import Path
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "events_features.csv"

df = pd.read_csv(
    DATA_PATH,
    dtype={"anomaly_group_id": "string"}
)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
# print(df.head())
# Separate target from input features

TARGET_COLUMN = "is_anomalous"

y = df[TARGET_COLUMN]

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

print("\nFeature and target separation completed!")
# print("X shape:", X.shape)
# print("y shape:", y.shape)

print("\nTarget distribution:")
# print(y.value_counts())
# Identify numerical and categorical columns

numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()
categorical_columns = [
    "country",
    "device",
    "instrument",
    "method",
    "kyc_change_type"
] 

categorical_columns = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# print("\nNumerical features:", len(numerical_columns))
# print("Categorical features:", len(categorical_columns))

print("\nCategorical columns:")
# print(categorical_columns)
# Numerical preprocessing

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Categorical preprocessing

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine both preprocessing pipelines

preprocessor = ColumnTransformer(transformers=[
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


print("\nPreprocessing pipeline created successfully!")
# Split dataset into training and testing sets

# First split: 70% training, 30% temporary
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Second split: 15% validation, 15% testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)
print("Training set:", X_train.shape)
print("Validation set:", X_val.shape)
print("Testing set:", X_test.shape)
print("\nDataset split completed!")


# print("\nTraining target distribution:")
# print(y_train.value_counts())

# print("\nTesting target distribution:")
# print(y_test.value_counts())
# Apply preprocessing

print("\nApplying preprocessing...")

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Preprocessing completed!")
print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)
# Initialize Isolation Forest

model = IsolationForest(
    n_estimators=200,
    contamination="auto",
    max_samples="auto",
    random_state=42,
    n_jobs=-1
)

print("\nIsolation Forest model initialized!")
# Train Isolation Forest

print("\nTraining Isolation Forest...")

model.fit(X_train_processed)

print("Model training completed!")
# Generate anomaly scores

print("\nGenerating anomaly scores...")

anomaly_scores = model.decision_function(X_test_processed)

# Generate predictions
predictions = model.predict(X_test_processed)

# Convert predictions:
# -1 = Anomaly
#  1 = Normal

predictions = np.where(predictions == -1, 1, 0)

print("\nPrediction completed!")

print("Normal events predicted:", np.sum(predictions == 0))
print("Anomalous events predicted:", np.sum(predictions == 1))

print("\nFirst 10 anomaly scores:")
print(anomaly_scores[:10])

print("\nFirst 10 predictions:")
print(predictions[:10])
# Evaluate model

print("\n========== MODEL EVALUATION ==========")

cm = confusion_matrix(y_test, predictions)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

print(
    "\nPR-AUC:",
    average_precision_score(y_test, -anomaly_scores)
)
# Threshold analysis

precision, recall, thresholds = precision_recall_curve(
    y_test,
    -anomaly_scores
)

print("\n========== THRESHOLD ANALYSIS ==========")

for target_recall in [0.50, 0.60, 0.70, 0.80, 0.90]:

    valid_indices = np.where(recall[:-1] >= target_recall)[0]

    if len(valid_indices) > 0:
        index = valid_indices[-1]

        print(
            f"Recall target: {target_recall:.0%} | "
            f"Threshold: {thresholds[index]:.5f} | "
            f"Precision: {precision[index]:.3f} | "
            f"Recall: {recall[index]:.3f}"
        )