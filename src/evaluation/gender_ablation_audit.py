"""Compare the enriched calibrated model with a retrained version
that excludes CODE_GENDER.

Uses the same stratified 80/20 split, random seed, preprocessing,
Logistic Regression settings, and 5-fold sigmoid calibration as
src/evaluation/calibrate_models.py.

This is a feature-ablation diagnostic, not a causal or legal fairness test.
It evaluates the gender-excluded model on the same validation cohort and
reports subgroup calibration / error-rate differences. It does not replace
the current dashboard model.
"""

from pathlib import Path
import gc
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "application_train_enriched.csv"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"
SENSITIVE_COLUMN = "CODE_GENDER"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
CV_FOLDS = 5
MIN_GROUP_SIZE = 200
THRESHOLDS = [0.05, 0.10, 0.15, 0.20]

GROUP_ATTRIBUTES = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "AGE_GROUP",
]


def load_data():
    print("\nLoading enriched training dataset...")
    df = pd.read_csv(DATA_FILE, low_memory=False)

    required = [ID_COLUMN, TARGET_COLUMN, SENSITIVE_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate applicant IDs found.")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target values found.")

    y = df[TARGET_COLUMN].astype(np.int8)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("TARGET must contain only 0 and 1.")

    return df, y


def add_age_group(frame):
    result = frame.copy()
    days_birth = pd.to_numeric(result["DAYS_BIRTH"], errors="coerce")
    age = (-days_birth / 365.25).where(lambda values: values.between(18, 120))
    result["AGE_GROUP"] = pd.cut(
        age,
        bins=[18, 25, 35, 45, 55, 65, 120],
        labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
        right=False,
    )
    return result


def build_model(X):
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", dtype=np.float32, sparse_output=True)),
    ])

    transformers = []
    if numeric_columns:
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )
    classifier = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=250,
        tol=0.001,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    base = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    return CalibratedClassifierCV(
        estimator=base,
        method="sigmoid",
        cv=cv,
        ensemble=True,
        n_jobs=1,
    )


def classification_metrics(y_true, probabilities, threshold):
    y_true = np.asarray(y_true, dtype=int)
    predicted = (np.asarray(probabilities) >= threshold).astype(int)

    tp = int(((y_true == 1) & (predicted == 1)).sum())
    tn = int(((y_true == 0) & (predicted == 0)).sum())
    fp = int(((y_true == 0) & (predicted == 1)).sum())
    fn = int(((y_true == 1) & (predicted == 0)).sum())

    positives = tp + fn
    negatives = tn + fp
    predicted_positives = tp + fp

    return {
        "risk_flag_rate": float(predicted.mean()),
        "recall_tpr": tp / positives if positives else np.nan,
        "false_positive_rate": fp / negatives if negatives else np.nan,
        "precision": tp / predicted_positives if predicted_positives else np.nan,
        # Balanced accuracy is undefined when a subgroup contains only
        # one actual class. Return NaN explicitly instead of triggering
        # sklearn single-class warnings or implying a valid score.
        "balanced_accuracy": (
            ((tp / positives) + (tn / negatives)) / 2
            if positives and negatives else np.nan
        ),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
    }


def overall_metrics(y_true, probabilities, model_name):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    observed = float(y_true.mean())
    row = {
        "model": model_name,
        "applicants": int(len(y_true)),
        "observed_event_rate": observed,
        "mean_predicted_probability": float(probabilities.mean()),
        "calibration_gap": float(probabilities.mean() - observed),
        "brier_score": brier_score_loss(y_true, probabilities),
        "log_loss": log_loss(y_true, probabilities, labels=[0, 1]),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
    }
    return row


def subgroup_metrics(y_true, probabilities, groups, model_name):
    rows = []
    data = pd.DataFrame({
        "actual": np.asarray(y_true, dtype=int),
        "probability": np.asarray(probabilities, dtype=float),
    })

    for attribute in GROUP_ATTRIBUTES:
        data[attribute] = groups[attribute].astype("object").fillna("Unknown").astype(str)

        for group_name, group in data.groupby(attribute, observed=True, dropna=False):
            actual = group["actual"].to_numpy(dtype=int)
            probability = group["probability"].to_numpy(dtype=float)
            positives = int(actual.sum())
            negatives = int((actual == 0).sum())

            row = {
                "model": model_name,
                "attribute": attribute,
                "group": str(group_name),
                "applicants": int(len(group)),
                "positive_cases": positives,
                "negative_cases": negatives,
                "actual_event_rate": float(actual.mean()),
                "mean_predicted_probability": float(probability.mean()),
                "calibration_gap": float(probability.mean() - actual.mean()),
                "brier_score": brier_score_loss(actual, probability),
                "small_group_warning": len(group) < MIN_GROUP_SIZE,
            }

            for threshold in THRESHOLDS:
                metrics = classification_metrics(actual, probability, threshold)
                for key, value in metrics.items():
                    row[f"{key}_at_{threshold:.2f}"] = value

            rows.append(row)

    return pd.DataFrame(rows)


def disparity_summary(subgroups):
    """Report metric ranges with all groups and with small groups excluded."""
    rows = []
    metric_names = ["risk_flag_rate", "recall_tpr", "false_positive_rate"]

    def metric_range(frame, column):
        values = frame[column].dropna()
        if len(values) < 2:
            return np.nan
        return float(values.max() - values.min())

    for (model_name, attribute), group in subgroups.groupby(["model", "attribute"]):
        adequate = group.loc[~group["small_group_warning"]]

        row = {
            "model": model_name,
            "attribute": attribute,
            "groups_compared_all": int(len(group)),
            "small_groups_excluded": int(group["small_group_warning"].sum()),
            "groups_compared_min_200": int(len(adequate)),
            "small_group_present": bool(group["small_group_warning"].any()),
            "max_minus_min_calibration_gap_all_groups": metric_range(
                group, "calibration_gap"
            ),
            "max_minus_min_calibration_gap_groups_ge_200": metric_range(
                adequate, "calibration_gap"
            ),
        }

        for threshold in THRESHOLDS:
            for metric in metric_names:
                column = f"{metric}_at_{threshold:.2f}"
                row[f"{metric}_gap_all_groups_at_{threshold:.2f}"] = (
                    metric_range(group, column)
                )
                row[f"{metric}_gap_groups_ge_200_at_{threshold:.2f}"] = (
                    metric_range(adequate, column)
                )

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    print("=" * 70)
    print("BANKWISE-AI: GENDER FEATURE ABLATION AND SUBGROUP AUDIT")
    print("=" * 70)

    df, y = load_data()
    indices = np.arange(len(df))
    train_indices, validation_indices = train_test_split(
        indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    expected_ids = df.iloc[validation_indices][ID_COLUMN].to_numpy()
    y_train = y.iloc[train_indices]
    y_validation = y.iloc[validation_indices]

    original_prediction_path = (
        REPORT_DIR / "enriched_logistic_calibrated_validation_predictions.csv"
    )
    if not original_prediction_path.exists():
        raise FileNotFoundError(original_prediction_path)

    original_predictions = pd.read_csv(original_prediction_path)
    if not np.array_equal(original_predictions[ID_COLUMN].to_numpy(), expected_ids):
        raise ValueError("Existing calibrated predictions do not match the expected validation split.")
    if not np.array_equal(original_predictions["actual_target"].to_numpy(), y_validation.to_numpy()):
        raise ValueError("Existing validation labels do not match the current dataset split.")

    original_probabilities = original_predictions["calibrated_probability"].to_numpy(dtype=float)

    # Subgroup attributes are retained only for evaluation, not model fitting.
    group_columns = ["CODE_GENDER", "NAME_EDUCATION_TYPE", "DAYS_BIRTH"]
    groups = add_age_group(df.iloc[validation_indices][group_columns].reset_index(drop=True))

    # Retrain the same enriched model without CODE_GENDER.
    all_features = [
        column for column in df.columns
        if column not in {ID_COLUMN, TARGET_COLUMN, SENSITIVE_COLUMN}
    ]
    X_train = df.iloc[train_indices][all_features]
    X_validation = df.iloc[validation_indices][all_features]

    print(f"Training rows: {len(X_train):,}")
    print(f"Validation rows: {len(X_validation):,}")
    print(f"Features after removing CODE_GENDER: {X_train.shape[1]}")
    print(f"Fitting {CV_FOLDS}-fold sigmoid-calibrated model...")

    model = build_model(X_train)
    start = time.time()
    model.fit(X_train, y_train)
    elapsed_minutes = (time.time() - start) / 60

    no_gender_probabilities = model.predict_proba(X_validation)[:, 1]

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "enriched_logistic_no_gender_calibrated.joblib"
    joblib.dump(model, model_path)

    comparison = pd.DataFrame([
        overall_metrics(y_validation, original_probabilities, "enriched_logistic_with_gender"),
        overall_metrics(y_validation, no_gender_probabilities, "enriched_logistic_without_gender"),
    ])
    comparison["gender_ablation_training_minutes"] = [np.nan, round(elapsed_minutes, 3)]

    subgroup_with = subgroup_metrics(
        y_validation,
        original_probabilities,
        groups,
        "enriched_logistic_with_gender",
    )
    subgroup_without = subgroup_metrics(
        y_validation,
        no_gender_probabilities,
        groups,
        "enriched_logistic_without_gender",
    )
    subgroup = pd.concat([subgroup_with, subgroup_without], ignore_index=True)
    disparity = disparity_summary(subgroup)

    comparison_path = REPORT_DIR / "gender_ablation_model_comparison.csv"
    subgroup_path = REPORT_DIR / "gender_ablation_subgroup_metrics.csv"
    disparity_path = REPORT_DIR / "gender_ablation_disparity_summary.csv"

    comparison.to_csv(comparison_path, index=False)
    subgroup.to_csv(subgroup_path, index=False)
    disparity.to_csv(disparity_path, index=False)

    print("\nOverall model comparison:")
    print(comparison.to_string(index=False))
    print("\nSubgroup disparity summary:")
    print(disparity.to_string(index=False))

    print(f"\nSaved gender-excluded model: {model_path}")
    print(f"Saved comparison: {comparison_path}")
    print(f"Saved subgroup metrics: {subgroup_path}")
    print(f"Saved disparity summary: {disparity_path}")

    print(
        "\nInterpretation: compare predictive performance and subgroup "
        "gaps together. Removing CODE_GENDER does not guarantee fairness; "
        "correlated features may retain proxy information. The saved "
        "gender-excluded model is experimental and does not replace the "
        "current app model."
    )

    del model, X_train, X_validation
    gc.collect()


if __name__ == "__main__":
    main()
