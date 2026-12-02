
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "events_features.csv"

REPORT_DIR = PROJECT_ROOT / "reports"

SEARCH_OUTPUT = REPORT_DIR / "iforest_search_results.csv"
CONFIRM_OUTPUT = REPORT_DIR / "iforest_confirmation_results.csv"
FINAL_OUTPUT = REPORT_DIR / "iforest_final_results.csv"
COMPARISON_OUTPUT = REPORT_DIR / "iforest_training_comparison.csv"

N_CONFIGS = 40
TOP_K = 5

SEARCH_SEEDS = [0, 1, 2]
CONFIRM_SEEDS = list(range(3, 13))
FINAL_SEEDS = list(range(20, 30))

TARGET_RECALL = 0.60
RANDOM_SEED = 42

TRAIN_FRAC = 0.70
VAL_FRAC = 0.85

CATEGORICAL_COLUMNS = [
    "country",
    "device",
    "instrument",
    "method",
    "kyc_change_type",
]

DROP_COLUMNS = [
    "is_anomalous",
    "anomaly_type",
    "anomaly_severity",
    "user_is_anomalous",
    "anomaly_group_id",
    "event_id",
    "user_id",
    "timestamp",
    "event_type",
    "ip_address",
]


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 65)
print("ISOLATION FOREST EXPERIMENTATION")
print("=" * 65)

start_time = time.time()

print("\nLoading dataset...")

df = pd.read_csv(
    DATA_PATH,
    dtype={"anomaly_group_id": "string"},
)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce",
)

if df["timestamp"].isna().any():
    raise ValueError("Invalid timestamps found in dataset.")

if "is_anomalous" not in df.columns:
    raise ValueError("Target column 'is_anomalous' is missing.")

df = df.sort_values("timestamp").reset_index(drop=True)

y = df["is_anomalous"].astype(int)
X = df.drop(columns=DROP_COLUMNS, errors="ignore")

if not set(y.unique()).issubset({0, 1}):
    raise ValueError("Target must contain only 0 and 1.")

if y.nunique() != 2:
    raise ValueError("Dataset must contain both normal and anomalous rows.")

print(f"Total rows: {len(df):,}")
print(f"Total features before preprocessing: {X.shape[1]}")
print(f"Total anomalies: {int(y.sum()):,}")
print(f"Overall anomaly rate: {y.mean():.4%}")


# ============================================================
# 3. CHRONOLOGICAL SPLIT
# ============================================================

print("\nCreating chronological split...")

n = len(df)

train_end = int(n * TRAIN_FRAC)
val_end = int(n * VAL_FRAC)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:val_end]
y_val = y.iloc[train_end:val_end]

X_test = X.iloc[val_end:]
y_test = y.iloc[val_end:]

for name, yy in [
    ("Train", y_train),
    ("Validation", y_val),
    ("Test", y_test),
]:
    print(
        f"{name:12s} "
        f"Rows: {len(yy):8,d} "
        f"Anomalies: {int(yy.sum()):5,d} "
        f"Rate: {yy.mean():.4%}"
    )

if y_val.sum() < 20 or y_test.sum() < 20:
    print("WARNING: Very few anomalies in validation/test. Metrics may be noisy.")

test_start = df["timestamp"].iloc[val_end]
test_end = df["timestamp"].iloc[-1]

test_days = max(
    (test_end - test_start).total_seconds() / 86400,
    1 / 86400,
)

print(f"\nTest period: {test_start} to {test_end}")
print(f"Test duration: {test_days:.2f} days")


# ============================================================
# 4. PREPROCESSING
# ============================================================

print("\nPreparing preprocessing pipelines...")

cat_cols = [
    c for c in CATEGORICAL_COLUMNS
    if c in X.columns
]

num_cols = [
    c for c in X.select_dtypes(include=["number"]).columns
    if c not in cat_cols
]

if not num_cols and not cat_cols:
    raise ValueError("No usable numerical or categorical features found.")

# Full preprocessing: numerical + categorical

full_preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        ),
        (
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]),
            cat_cols,
        ),
    ],
    remainder="drop",
)

Xtr = full_preprocessor.fit_transform(X_train)
Xva = full_preprocessor.transform(X_val)
Xte = full_preprocessor.transform(X_test)

print(f"Full features: train={Xtr.shape}, val={Xva.shape}, test={Xte.shape}")

# Numerical-only preprocessing

if num_cols:
    numeric_preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
        ],
        remainder="drop",
    )

    Xtr_num = numeric_preprocessor.fit_transform(X_train)
    Xva_num = numeric_preprocessor.transform(X_val)
    Xte_num = numeric_preprocessor.transform(X_test)

    print(
        f"Numerical features: "
        f"train={Xtr_num.shape}, val={Xva_num.shape}, test={Xte_num.shape}"
    )
else:
    Xtr_num = None
    Xva_num = None
    Xte_num = None

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def fit_scores(config, seed, X_fit, *X_eval):
    """
    Fit Isolation Forest and return anomaly scores.
    Higher scores indicate more anomalous observations.
    """

    model = IsolationForest(
        **config,
        contamination="auto",
        random_state=seed,
        n_jobs=-1,
    )

    model.fit(X_fit)

    return [
        -model.decision_function(Xe)
        for Xe in X_eval
    ]


def pick_threshold(y_true, scores, target_recall):
    """
    Choose the threshold with maximum precision
    among thresholds satisfying target recall.
    """

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        scores,
    )

    valid = np.where(recall[:-1] >= target_recall)[0]

    if len(valid) == 0:
        return np.nan

    best_index = valid[
        np.argmax(precision[:-1][valid])
    ]

    return float(thresholds[best_index])


def precision_recall_at(y_true, scores, threshold):
    """Calculate precision and recall at a threshold."""

    if not np.isfinite(threshold):
        return 0.0, 0.0

    predictions = scores >= threshold
    actual = y_true.to_numpy() == 1

    tp = int(np.sum(predictions & actual))

    precision = tp / max(int(predictions.sum()), 1)
    recall = tp / max(int(actual.sum()), 1)

    return precision, recall


def calculate_metrics(y_true, scores, threshold, duration_days):
    """Calculate classification and operational metrics."""

    predictions = scores >= threshold
    actual = y_true.to_numpy() == 1

    tp = int(np.sum(predictions & actual))
    fp = int(np.sum(predictions & ~actual))
    fn = int(np.sum(~predictions & actual))
    tn = int(np.sum(~predictions & ~actual))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "false_positives_per_day": fp / max(duration_days, 1 / 86400),
        "pr_auc": average_precision_score(y_true, scores),
    }


# ============================================================
# 6. RANDOM CONFIGURATION GENERATION
# ============================================================

print("\nGenerating random configurations...")

rng = np.random.default_rng(RANDOM_SEED)

search_space = {
    "n_estimators": [100, 200, 300, 500],
    "max_samples": [0.05, 0.10, 0.25, 0.50, 0.75, 1.0],
    "max_features": [0.50, 0.70, 0.85, 1.0],
    "bootstrap": [False, True],
}

total_combinations = int(
    np.prod([len(v) for v in search_space.values()])
)

n_configs = min(N_CONFIGS, total_combinations)

configs = []
seen = set()

while len(configs) < n_configs:

    config = {
        "n_estimators": int(rng.choice(search_space["n_estimators"])),
        "max_samples": float(rng.choice(search_space["max_samples"])),
        "max_features": float(rng.choice(search_space["max_features"])),
        "bootstrap": bool(rng.choice(search_space["bootstrap"])),
    }

    key = tuple(config.values())

    if key not in seen:
        seen.add(key)
        configs.append(config)

print(
    f"Generated {len(configs)} unique configurations "
    f"from {total_combinations} possible combinations."
)


# ============================================================
# 7. STAGE 1: RANDOM SEARCH
# ============================================================

print("\n" + "=" * 65)
print("STAGE 1: RANDOM SEARCH")
print("=" * 65)

search_rows = []

for i, config in enumerate(configs, 1):

    seed_aucs = []

    for seed in SEARCH_SEEDS:

        val_scores = fit_scores(
            config,
            seed,
            Xtr,
            Xva,
        )[0]

        seed_aucs.append(
            average_precision_score(y_val, val_scores)
        )

    mean_auc = float(np.mean(seed_aucs))
    std_auc = float(np.std(seed_aucs))

    search_rows.append({
        "experiment": i,
        **config,
        "val_pr_auc_mean": mean_auc,
        "val_pr_auc_std": std_auc,
    })

    current_df = pd.DataFrame(search_rows).sort_values(
        "val_pr_auc_mean",
        ascending=False,
    )

    current_df.to_csv(SEARCH_OUTPUT, index=False)

    print(
        f"[{i}/{len(configs)}] "
        f"PR-AUC: {mean_auc:.4f} ± {std_auc:.4f} "
        f"| {config} "
        f"| Elapsed: {time.time() - start_time:.0f}s"
    )

search_df = pd.DataFrame(search_rows).sort_values(
    "val_pr_auc_mean",
    ascending=False,
)

print("\nTop 10 configurations:")
print(search_df.head(10).to_string(index=False))


# ============================================================
# 8. STAGE 2: CONFIRMATION
# ============================================================

print("\n" + "=" * 65)
print("STAGE 2: TOP CONFIGURATION CONFIRMATION")
print("=" * 65)

confirmation_rows = []

for rank, (_, row) in enumerate(
    search_df.head(TOP_K).iterrows(),
    1,
):

    config = {
        "n_estimators": int(row["n_estimators"]),
        "max_samples": float(row["max_samples"]),
        "max_features": float(row["max_features"]),
        "bootstrap": bool(row["bootstrap"]),
    }

    seed_aucs = []

    for seed in CONFIRM_SEEDS:

        val_scores = fit_scores(
            config,
            seed,
            Xtr,
            Xva,
        )[0]

        seed_aucs.append(
            average_precision_score(y_val, val_scores)
        )

    mean_auc = float(np.mean(seed_aucs))
    std_auc = float(np.std(seed_aucs))

    confirmation_rows.append({
        "rank": rank,
        **config,
        "val_pr_auc_mean": mean_auc,
        "val_pr_auc_std": std_auc,
    })

    print(
        f"Rank {rank}: "
        f"PR-AUC {mean_auc:.4f} ± {std_auc:.4f} "
        f"| {config}"
    )

confirmation_df = pd.DataFrame(
    confirmation_rows
).sort_values(
    "val_pr_auc_mean",
    ascending=False,
)

confirmation_df.to_csv(
    CONFIRM_OUTPUT,
    index=False,
)

print("\nConfirmation results:")
print(confirmation_df.to_string(index=False))


# ============================================================
# 9. SELECT BEST CONFIGURATION
# ============================================================

best = confirmation_df.iloc[0]

best_config = {
    "n_estimators": int(best["n_estimators"]),
    "max_samples": float(best["max_samples"]),
    "max_features": float(best["max_features"]),
    "bootstrap": bool(best["bootstrap"]),
}

print("\nSelected configuration:")
print(best_config)


# ============================================================
# 10. FINAL ENSEMBLE
# ============================================================

print("\n" + "=" * 65)
print("FINAL ENSEMBLE")
print("=" * 65)

val_runs = []
test_runs = []

for i, seed in enumerate(FINAL_SEEDS, 1):

    val_scores, test_scores = fit_scores(
        best_config,
        seed,
        Xtr,
        Xva,
        Xte,
    )

    val_runs.append(val_scores)
    test_runs.append(test_scores)

    print(
        f"Completed final model {i}/{len(FINAL_SEEDS)} "
        f"(seed={seed})"
    )

val_scores = np.mean(val_runs, axis=0)
test_scores = np.mean(test_runs, axis=0)

threshold = pick_threshold(
    y_val,
    val_scores,
    TARGET_RECALL,
)

if not np.isfinite(threshold):
    raise ValueError(
        "No validation threshold achieved the requested recall."
    )

val_metrics = calculate_metrics(
    y_val,
    val_scores,
    threshold,
    1.0,
)

test_metrics = calculate_metrics(
    y_test,
    test_scores,
    threshold,
    test_days,
)

single_seed_test_aucs = [
    average_precision_score(y_test, scores)
    for scores in test_runs
]

final_results = {
    **best_config,
    "target_recall": TARGET_RECALL,
    "final_ensemble_seeds": len(FINAL_SEEDS),
    "val_pr_auc_ensemble": average_precision_score(
        y_val,
        val_scores,
    ),
    "test_pr_auc_ensemble": test_metrics["pr_auc"],
    "test_pr_auc_single_seed_mean": float(
        np.mean(single_seed_test_aucs)
    ),
    "test_pr_auc_single_seed_std": float(
        np.std(single_seed_test_aucs)
    ),
    "test_baseline_pr_auc": float(y_test.mean()),
    "threshold_from_validation": threshold,
    "val_precision": val_metrics["precision"],
    "val_recall": val_metrics["recall"],
    "test_precision": test_metrics["precision"],
    "test_recall": test_metrics["recall"],
    "test_f1": test_metrics["f1"],
    "true_positives": test_metrics["true_positives"],
    "false_positives": test_metrics["false_positives"],
    "false_negatives": test_metrics["false_negatives"],
    "true_negatives": test_metrics["true_negatives"],
    "test_days": test_days,
    "false_positives_per_day": test_metrics["false_positives_per_day"],
}

pd.DataFrame([final_results]).to_csv(
    FINAL_OUTPUT,
    index=False,
)


# ============================================================
# 11. TRAINING STRATEGY AND FEATURE ABLATION
# ============================================================

print("\n" + "=" * 65)
print("TRAINING STRATEGY AND FEATURE ABLATION")
print("=" * 65)

experiments = [
    {
        "name": "All data + categorical",
        "X_train": Xtr,
        "X_val": Xva,
        "X_test": Xte,
        "train_mask": np.ones(len(y_train), dtype=bool),
    },
    {
        "name": "Normal only + categorical",
        "X_train": Xtr,
        "X_val": Xva,
        "X_test": Xte,
        "train_mask": (y_train.to_numpy() == 0),
    },
]

if Xtr_num is not None:

    experiments.extend([
        {
            "name": "All data + numerical only",
            "X_train": Xtr_num,
            "X_val": Xva_num,
            "X_test": Xte_num,
            "train_mask": np.ones(len(y_train), dtype=bool),
        },
        {
            "name": "Normal only + numerical only",
            "X_train": Xtr_num,
            "X_val": Xva_num,
            "X_test": Xte_num,
            "train_mask": (y_train.to_numpy() == 0),
        },
    ])

comparison_rows = []

for experiment in experiments:

    print(f"\nRunning: {experiment['name']}")

    X_fit = experiment["X_train"][
        experiment["train_mask"]
    ]

    val_runs = []
    test_runs = []

    for seed in FINAL_SEEDS:

        val_scores, test_scores = fit_scores(
            best_config,
            seed,
            X_fit,
            experiment["X_val"],
            experiment["X_test"],
        )

        val_runs.append(val_scores)
        test_runs.append(test_scores)

    val_scores = np.mean(val_runs, axis=0)
    test_scores = np.mean(test_runs, axis=0)

    # Threshold is selected using validation data only.
    experiment_threshold = pick_threshold(
        y_val,
        val_scores,
        TARGET_RECALL,
    )

    if not np.isfinite(experiment_threshold):
        print("No threshold achieved target recall. Skipping metrics.")
        continue

    val_result = calculate_metrics(
        y_val,
        val_scores,
        experiment_threshold,
        1.0,
    )

    test_result = calculate_metrics(
        y_test,
        test_scores,
        experiment_threshold,
        test_days,
    )

    result = {
        "experiment": experiment["name"],
        "training_rows": len(X_fit),
        "threshold_from_validation": experiment_threshold,
        "val_pr_auc": val_result["pr_auc"],
        "test_pr_auc": test_result["pr_auc"],
        "val_precision": val_result["precision"],
        "val_recall": val_result["recall"],
        "test_precision": test_result["precision"],
        "test_recall": test_result["recall"],
        "test_f1": test_result["f1"],
        "true_positives": test_result["true_positives"],
        "false_positives": test_result["false_positives"],
        "false_negatives": test_result["false_negatives"],
        "true_negatives": test_result["true_negatives"],
        "false_positives_per_day": test_result["false_positives_per_day"],
    }

    comparison_rows.append(result)

    print(f"Validation PR-AUC: {val_result['pr_auc']:.4f}")
    print(f"Test PR-AUC: {test_result['pr_auc']:.4f}")
    print(f"Test precision: {test_result['precision']:.4f}")
    print(f"Test recall: {test_result['recall']:.4f}")
    print(f"False positives: {test_result['false_positives']}")
    print(
        f"False positives per day: "
        f"{test_result['false_positives_per_day']:.2f}"
    )

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    COMPARISON_OUTPUT,
    index=False,
)

print("\nComparison results:")
print(
    comparison_df.sort_values(
        "val_pr_auc",
        ascending=False,
    ).to_string(index=False)
)


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("FINAL ISOLATION FOREST RESULTS")
print("=" * 65)

print(f"\nBest configuration: {best_config}")

print(
    f"Validation PR-AUC: "
    f"{final_results['val_pr_auc_ensemble']:.4f}"
)

print(
    f"Test PR-AUC (ensemble): "
    f"{final_results['test_pr_auc_ensemble']:.4f}"
)

print(
    f"Test PR-AUC (single seed): "
    f"{final_results['test_pr_auc_single_seed_mean']:.4f} "
    f"± {final_results['test_pr_auc_single_seed_std']:.4f}"
)

print(
    f"Random baseline PR-AUC: "
    f"{final_results['test_baseline_pr_auc']:.4f}"
)

print(f"\nThreshold from validation: {threshold:.6f}")

print(
    f"Validation precision/recall: "
    f"{val_metrics['precision']:.4f} / "
    f"{val_metrics['recall']:.4f}"
)

print(
    f"Test precision/recall: "
    f"{test_metrics['precision']:.4f} / "
    f"{test_metrics['recall']:.4f}"
)

print(f"Test F1: {test_metrics['f1']:.4f}")

print("\nConfusion matrix:")
print(f"True Positives:  {test_metrics['true_positives']}")
print(f"False Positives: {test_metrics['false_positives']}")
print(f"False Negatives: {test_metrics['false_negatives']}")
print(f"True Negatives:  {test_metrics['true_negatives']}")

print(
    f"\nFalse positives per day: "
    f"{test_metrics['false_positives_per_day']:.2f}"
)

print("\nSaved reports:")
print(f"Search:       {SEARCH_OUTPUT}")
print(f"Confirmation: {CONFIRM_OUTPUT}")
print(f"Final:        {FINAL_OUTPUT}")
print(f"Comparison:   {COMPARISON_OUTPUT}")

print(
    f"\nTotal execution time: "
    f"{time.time() - start_time:.0f} seconds"
)

print("\nIMPORTANT LIMITATIONS:")
print("- Upstream feature leakage must be audited separately.")
print("- Earlier experiments have already examined this chronological test set.")
print("- Comparison test results are exploratory, not independent model selection.")
print("- Synthetic-data performance does not establish real-world fraud detection.")

print("\nExperiment completed.")
