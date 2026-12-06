"""Train a first, leakage-aware Logistic Regression baseline.

Run from the repository root:
    python -m src.models.train_baseline --input data/raw/application_train.csv

This is a research baseline, not a production lending decision model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.preprocessing import add_days_employed_anomaly_flag

TARGET_COLUMN = "TARGET"
ID_COLUMN = "SK_ID_CURR"


def build_model(numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    """Build a preprocessing + class-weighted Logistic Regression pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )
    classifier = LogisticRegression(
        class_weight="balanced",
        max_iter=500,
        solver="saga",
        tol=1e-3,
        random_state=42,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the BankWise AI baseline model.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/application_train.csv"),
        help="Path to application_train.csv",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraction reserved for the stratified test set",
    )
    parser.add_argument("--threshold", type=float, default=0.50)
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {args.input}. Place application_train.csv in data/raw/."
        )
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")
    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be between 0 and 1.")

    data = pd.read_csv(args.input, low_memory=False)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' was not found.")

    data = data.dropna(subset=[TARGET_COLUMN]).copy()
    y = data[TARGET_COLUMN].astype("int8")
    unexpected_targets = set(y.unique()) - {0, 1}
    if unexpected_targets:
        raise ValueError(f"Expected binary TARGET values 0/1, got {unexpected_targets}.")

    excluded = [column for column in (TARGET_COLUMN, ID_COLUMN) if column in data.columns]
    X = data.drop(columns=excluded)
    X = add_days_employed_anomaly_flag(X)

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    numeric_columns = [column for column in X.columns if column not in categorical_columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=42,
        stratify=y,
    )

    model = build_model(numeric_columns, categorical_columns)
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= args.threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    metrics = {
        "model": "LogisticRegression(class_weight='balanced')",
        "target": TARGET_COLUMN,
        "positive_class_meaning": "Recorded payment difficulties",
        "rows_total": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_test_percent": round(float(y_test.mean() * 100), 4),
        "threshold": args.threshold,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, predictions)), 6),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 6),
        "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 6),
        "average_precision": round(float(average_precision_score(y_test, probabilities)), 6),
        "brier_score": round(float(brier_score_loss(y_test, probabilities)), 6),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "numeric_feature_count": len(numeric_columns),
        "categorical_feature_count": len(categorical_columns),
        "notes": [
            "The test set is stratified and held out from model fitting.",
            "The 0.50 threshold is a baseline only and is not an approved lending cutoff.",
            "The probability outputs have not yet been calibrated.",
            "This model predicts the dataset's payment-difficulty target, not bank approval.",
        ],
    }

    model_dir = Path("models")
    report_dir = Path("reports")
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "baseline_logistic_regression.joblib")
    (report_dir / "baseline_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print(json.dumps(metrics, indent=2))
    print("\nSaved model: models/baseline_logistic_regression.joblib")
    print("Saved metrics: reports/baseline_metrics.json")


if __name__ == "__main__":
    main()
