"""Leakage-aware benchmark for BankWise-AI.

Run from the repository root:
    python -m src.evaluation.model_benchmark

The script creates a reproducible 70/15/15 development/validation/final-test
split. Model selection uses stratified CV only on the development partition.
The validation partition selects an F2 operating threshold. The final test
partition is evaluated once after model selection and threshold selection.

This is a research workflow, not an automated lending decision system.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    fbeta_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "application_train_enriched.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"
RANDOM_STATE = 42
SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "neg_brier": "neg_brier_score",
    "neg_log_loss": "neg_log_loss",
}


def split_indices(y: pd.Series, seed: int = RANDOM_STATE):
    """Return stratified 70/15/15 row indices without touching feature values."""
    all_indices = np.arange(len(y))
    development_validation, test_indices = train_test_split(
        all_indices,
        test_size=0.15,
        random_state=seed,
        stratify=y,
    )
    development_indices, validation_indices = train_test_split(
        development_validation,
        test_size=(0.15 / 0.85),
        random_state=seed,
        stratify=y.iloc[development_validation],
    )
    return development_indices, validation_indices, test_indices


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    unsupported = [
        col for col in X.columns
        if col not in set(numeric_columns + categorical_columns)
    ]
    if unsupported:
        raise ValueError(f"Unsupported feature types in columns: {unsupported[:20]}")
    if not numeric_columns and not categorical_columns:
        raise ValueError("No supported feature columns were found.")

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler(with_mean=False)),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=100,
                        dtype=np.float32,
                        sparse_output=True,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=1.0,
    )


def build_candidates(X: pd.DataFrame, seed: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Return fixed candidate pipelines; all preprocessing stays inside CV folds."""
    classifier_candidates = {
        "logistic_regression": LogisticRegression(
            C=0.3,
            solver="saga",
            max_iter=2000,
            tol=1e-3,
            class_weight="balanced",
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=40,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=240,
            max_depth=18,
            min_samples_leaf=35,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=80,
            subsample=0.8,
            max_features=0.7,
            random_state=seed,
        ),
        "lightgbm": LGBMClassifier(
            objective="binary",
            n_estimators=350,
            learning_rate=0.035,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=80,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=2.0,
            max_bin=127,
            n_jobs=-1,
            random_state=seed,
            verbosity=-1,
            force_col_wise=True,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X)),
                ("classifier", classifier),
            ]
        )
        for name, classifier in classifier_candidates.items()
    }


def calibration_bins(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Build equal-frequency reliability bins with Wilson 95% intervals."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and probabilities must be non-empty aligned vectors.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only binary values.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be finite values between 0 and 1.")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    ordered_positions = np.argsort(p, kind="mergesort")
    groups = np.array_split(ordered_positions, min(n_bins, len(y)))
    rows = []
    z = 1.959963984540054
    for bin_number, positions in enumerate(groups, start=1):
        actual_rate = float(y[positions].mean())
        predicted_rate = float(p[positions].mean())
        count = int(len(positions))
        denominator = 1.0 + (z * z / count)
        centre = (actual_rate + z * z / (2.0 * count)) / denominator
        half_width = (
            z
            * np.sqrt(
                actual_rate * (1.0 - actual_rate) / count
                + z * z / (4.0 * count * count)
            )
            / denominator
        )
        rows.append(
            {
                "bin": bin_number,
                "sample_count": count,
                "mean_predicted_probability": predicted_rate,
                "observed_event_rate": actual_rate,
                "absolute_gap": abs(actual_rate - predicted_rate),
                "observed_rate_lower_95": max(0.0, centre - half_width),
                "observed_rate_upper_95": min(1.0, centre + half_width),
            }
        )
    return pd.DataFrame(rows)


def top_k_ranking_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    shares: tuple[float, ...] = (0.05, 0.10, 0.20),
) -> dict[str, float]:
    """Measure how many recorded positive cases appear near the top of the ranking."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and probabilities must be non-empty aligned vectors.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be finite values between 0 and 1.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only binary values.")
    total_positives = int(y.sum())
    if total_positives == 0:
        raise ValueError("At least one positive target is required.")
    ranked = np.argsort(-p, kind="mergesort")
    prevalence = float(y.mean())
    results: dict[str, float] = {}
    for share in shares:
        if not 0 < share <= 1:
            raise ValueError("Each top-k share must be greater than 0 and at most 1.")
        k = max(1, int(np.ceil(len(y) * share)))
        selected = y[ranked[:k]]
        precision_at_k = float(selected.mean())
        recall_capture = float(selected.sum() / total_positives)
        lift = precision_at_k / prevalence if prevalence > 0 else float("nan")
        suffix = f"{int(round(share * 100))}_pct"
        results[f"precision_at_top_{suffix}"] = precision_at_k
        results[f"recall_capture_at_top_{suffix}"] = recall_capture
        results[f"lift_at_top_{suffix}"] = float(lift)
    return results


def choose_f2_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> tuple[float, pd.DataFrame]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        raise ValueError("Validation predictions do not provide threshold candidates.")
    p = precision[:-1]
    r = recall[:-1]
    beta_squared = 4.0
    denominator = beta_squared * p + r
    f2_values = np.divide(
        (1.0 + beta_squared) * p * r,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    curve = pd.DataFrame(
        {"threshold": thresholds, "precision": p, "recall": r, "f2_score": f2_values}
    )
    best_index = int(np.nanargmax(f2_values))
    return float(thresholds[best_index]), curve


def classification_report(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 1e-7, 1 - 1e-7)
    predictions = (probabilities >= threshold).astype(int)
    reliability = calibration_bins(y_true, probabilities, n_bins=10)
    calibration_errors = reliability["absolute_gap"].to_numpy(dtype=float)
    bin_weights = reliability["sample_count"].to_numpy(dtype=float) / len(y_true)
    ranking_metrics = top_k_ranking_metrics(y_true, probabilities)
    return {
        "rows": int(len(y_true)),
        "event_rate": float(y_true.mean()),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "mean_predicted_probability": float(probabilities.mean()),
        "calibration_gap_signed": float(probabilities.mean() - y_true.mean()),
        "equal_frequency_ece_10_bin": float(np.sum(bin_weights * calibration_errors)),
        "max_calibration_gap_10_bin": float(np.max(calibration_errors)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f2_score": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "risk_flag_rate": float(predictions.mean()),
        "true_positive": int(((y_true == 1) & (predictions == 1)).sum()),
        "false_positive": int(((y_true == 0) & (predictions == 1)).sum()),
        "true_negative": int(((y_true == 0) & (predictions == 0)).sum()),
        "false_negative": int(((y_true == 1) & (predictions == 0)).sum()),
        **ranking_metrics,
    }


def make_fairness_reports(
    test_frame: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    min_group_size: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create group metrics and max-min disparity ranges on final test only."""
    frame = test_frame.copy()
    frame["actual_target"] = np.asarray(y_true, dtype=int)
    frame["predicted_probability"] = np.asarray(probabilities, dtype=float)
    frame["risk_flag"] = (frame["predicted_probability"] >= threshold).astype(int)

    if "DAYS_BIRTH" in frame.columns:
        age_years = pd.to_numeric(frame["DAYS_BIRTH"], errors="coerce").abs() / 365.25
        frame["AGE_GROUP"] = pd.cut(
            age_years,
            bins=[0, 18, 25, 35, 45, 55, 65, np.inf],
            labels=["under_18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
            right=False,
        ).astype("object")

    group_rows = []
    summary_rows = []
    for attribute in ["CODE_GENDER", "NAME_EDUCATION_TYPE", "AGE_GROUP"]:
        if attribute not in frame.columns:
            continue
        attribute_rows = []
        for group, subset in frame.groupby(attribute, dropna=False, observed=True):
            actual = subset["actual_target"].to_numpy(dtype=int)
            flags = subset["risk_flag"].to_numpy(dtype=int)
            positive_count = int((actual == 1).sum())
            negative_count = int((actual == 0).sum())
            count = int(len(subset))
            row = {
                "attribute": attribute,
                "group": "Missing" if pd.isna(group) else str(group),
                "applicants": count,
                "positive_cases": positive_count,
                "negative_cases": negative_count,
                "included_in_gap_min_200": count >= min_group_size,
                "actual_event_rate": float(actual.mean()) if count else np.nan,
                "mean_predicted_probability": float(subset["predicted_probability"].mean()),
                "calibration_gap_abs": float(
                    abs(subset["predicted_probability"].mean() - actual.mean())
                ) if count else np.nan,
                "risk_flag_rate": float(flags.mean()) if count else np.nan,
                "recall_tpr": float(((actual == 1) & (flags == 1)).sum() / positive_count)
                if positive_count else np.nan,
                "false_positive_rate": float(((actual == 0) & (flags == 1)).sum() / negative_count)
                if negative_count else np.nan,
            }
            group_rows.append(row)
            if count >= min_group_size:
                attribute_rows.append(row)

        for metric in [
            "calibration_gap_abs",
            "risk_flag_rate",
            "recall_tpr",
            "false_positive_rate",
        ]:
            values = [
                r[metric] for r in attribute_rows
                if pd.notna(r[metric])
            ]
            summary_rows.append(
                {
                    "attribute": attribute,
                    "metric": metric,
                    "groups_included_min_200": len(values),
                    "disparity_gap_max_minus_min": (
                        float(max(values) - min(values)) if len(values) >= 2 else np.nan
                    ),
                    "min_group_size": min_group_size,
                    "threshold": threshold if metric != "calibration_gap_abs" else np.nan,
                }
            )
    return pd.DataFrame(group_rows), pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-aware BankWise model benchmarking.")
    parser.add_argument("--input", type=Path, default=DATA_FILE)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--cv-sample-rows",
        type=int,
        default=100_000,
        help="Maximum stratified development rows for CV; use 0 for all development rows.",
    )
    parser.add_argument("--calibration-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--force-final-test",
        action="store_true",
        help="Overwrite prior final-test outputs; use only for exploratory reruns, not for preserving an untouched holdout.",
    )
    args = parser.parse_args()

    if args.cv_sample_rows < 0:
        raise ValueError("--cv-sample-rows must be zero (all development rows) or a positive integer.")
    if not args.input.is_file():
        raise FileNotFoundError(
            f"Enriched data not found: {args.input}. Run the local feature-engineering pipeline first."
        )
    if args.cv_folds < 3 or args.calibration_folds < 2:
        raise ValueError("Use at least 3 CV folds and 2 calibration folds.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    previous_final_result = REPORT_DIR / "final_benchmark_metrics.json"
    if previous_final_result.exists() and not args.force_final_test:
        raise FileExistsError(
            "Final benchmark results already exist. The final holdout should not be "
            "reused for repeated model selection. Preserve the existing report, or "
            "rerun exploratory work with --force-final-test and a new independent "
            "holdout before making a new final performance claim."
        )
    print("Loading enriched application data...")
    data = pd.read_csv(args.input, low_memory=False)
    required = {ID_COLUMN, TARGET_COLUMN}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Required columns are missing: {sorted(missing)}")
    dataset_fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(data[[ID_COLUMN, TARGET_COLUMN]], index=False)
        .to_numpy()
        .tobytes()
    ).hexdigest()
    if data[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate applicant IDs found.")
    if data[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target values found.")
    y = data[TARGET_COLUMN].astype("int8")
    if set(y.unique()) != {0, 1}:
        raise ValueError("TARGET must contain both binary classes 0 and 1.")
    X = data.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    ids = data[ID_COLUMN].to_numpy()

    development_idx, validation_idx, test_idx = split_indices(y, args.seed)
    X_dev, y_dev = X.iloc[development_idx], y.iloc[development_idx]
    X_validation, y_validation = X.iloc[validation_idx], y.iloc[validation_idx]
    X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
    print(
        f"Split sizes: development={len(development_idx):,}, "
        f"validation={len(validation_idx):,}, final_test={len(test_idx):,}"
    )

    cv_idx = development_idx
    if args.cv_sample_rows and len(cv_idx) > args.cv_sample_rows:
        cv_idx, _ = train_test_split(
            development_idx,
            train_size=args.cv_sample_rows,
            random_state=args.seed,
            stratify=y.iloc[development_idx],
        )
    X_cv = X.iloc[cv_idx]
    y_cv = y.iloc[cv_idx]
    print(f"Running {args.cv_folds}-fold CV on {len(cv_idx):,} development rows.")

    candidates = build_candidates(X_cv, seed=args.seed)
    splitter = StratifiedKFold(
        n_splits=args.cv_folds, shuffle=True, random_state=args.seed
    )
    leaderboard = []
    candidate_start = time.time()
    for name, estimator in candidates.items():
        print(f"\nCross-validating {name}...")
        started = time.time()
        scores = cross_validate(
            estimator,
            X_cv,
            y_cv,
            scoring=SCORING,
            cv=splitter,
            n_jobs=1,
            pre_dispatch=1,
            return_train_score=False,
            error_score="raise",
        )
        row = {
            "model": name,
            "cv_folds": args.cv_folds,
            "cv_rows": len(X_cv),
            "roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
            "roc_auc_std": float(np.std(scores["test_roc_auc"], ddof=1)),
            "average_precision_mean": float(np.mean(scores["test_average_precision"])),
            "average_precision_std": float(np.std(scores["test_average_precision"], ddof=1)),
            "uncalibrated_brier_score_mean": float(-np.mean(scores["test_neg_brier"])),
            "uncalibrated_log_loss_mean": float(-np.mean(scores["test_neg_log_loss"])),
            "uncalibrated_log_loss_std": float(np.std(-scores["test_neg_log_loss"], ddof=1)),
            "fit_seconds": float(time.time() - started),
        }
        leaderboard.append(row)
        print(json.dumps(row, indent=2))
    leaderboard_df = pd.DataFrame(leaderboard).sort_values(
        ["average_precision_mean", "roc_auc_mean"], ascending=False
    )
    selected_name = str(leaderboard_df.iloc[0]["model"])
    leaderboard_df.to_csv(REPORT_DIR / "benchmark_cv_leaderboard.csv", index=False)
    print(f"\nSelected candidate by mean CV Average Precision: {selected_name}")

    selected_estimator = build_candidates(X_dev, seed=args.seed)[selected_name]
    calibration_cv = StratifiedKFold(
        n_splits=args.calibration_folds,
        shuffle=True,
        random_state=args.seed,
    )
    calibrated = CalibratedClassifierCV(
        estimator=selected_estimator,
        method="sigmoid",
        cv=calibration_cv,
        ensemble=True,
        n_jobs=1,
    )
    print("Fitting calibrated selected model on development data...")
    fit_started = time.time()
    calibrated.fit(X_dev, y_dev)
    calibration_fit_seconds = time.time() - fit_started

    validation_probabilities = calibrated.predict_proba(X_validation)[:, 1]
    selected_threshold, threshold_curve = choose_f2_threshold(
        y_validation.to_numpy(), validation_probabilities
    )
    threshold_curve.to_csv(REPORT_DIR / "benchmark_validation_threshold_curve.csv", index=False)
    validation_predictions = pd.DataFrame(
        {
            ID_COLUMN: ids[validation_idx],
            "actual_target": y_validation.to_numpy(),
            "predicted_probability": validation_probabilities,
            "risk_flag_at_validation_selected_threshold": (
                validation_probabilities >= selected_threshold
            ).astype("int8"),
        }
    )
    validation_predictions.to_csv(
        REPORT_DIR / "benchmark_validation_predictions.csv", index=False
    )
    validation_metrics = classification_report(
        y_validation.to_numpy(), validation_probabilities, selected_threshold
    )
    validation_calibration = calibration_bins(
        y_validation.to_numpy(), validation_probabilities, n_bins=10
    )
    validation_calibration.to_csv(
        REPORT_DIR / "benchmark_validation_calibration_bins.csv", index=False
    )
    test_probabilities = calibrated.predict_proba(X_test)[:, 1]
    test_metrics = classification_report(
        y_test.to_numpy(), test_probabilities, selected_threshold
    )
    test_calibration = calibration_bins(y_test.to_numpy(), test_probabilities, n_bins=10)
    test_calibration.to_csv(
        REPORT_DIR / "final_benchmark_calibration_bins.csv", index=False
    )

    fairness_groups, fairness_summary = make_fairness_reports(
        data.iloc[test_idx].copy(),
        y_test.to_numpy(),
        test_probabilities,
        selected_threshold,
    )
    fairness_groups.to_csv(REPORT_DIR / "final_benchmark_group_metrics.csv", index=False)
    fairness_summary.to_csv(REPORT_DIR / "final_benchmark_fairness_summary.csv", index=False)

    predictions = pd.DataFrame(
        {
            ID_COLUMN: ids[test_idx],
            "actual_target": y_test.to_numpy(),
            "predicted_probability": test_probabilities,
            "risk_flag_at_validation_selected_threshold": (
                test_probabilities >= selected_threshold
            ).astype("int8"),
        }
    )
    predictions.to_csv(REPORT_DIR / "final_benchmark_test_predictions.csv", index=False)

    joblib.dump(calibrated, MODEL_DIR / "final_benchmark_calibrated.joblib")
    feature_columns = list(X.columns)
    (REPORT_DIR / "final_benchmark_metadata.json").write_text(
        json.dumps(
            {
                "selected_model": selected_name,
                "candidate_models": list(candidates),
                "selection_metric": "5-fold development CV mean Average Precision; ROC-AUC as tie-breaker",
                "threshold_selection": "F2 maximization on validation partition only",
                "split_proportions": {"development": 0.70, "validation": 0.15, "final_test": 0.15},
                "split_seed": args.seed,
                "dataset_fingerprint_sha256": dataset_fingerprint,
                "development_rows": len(development_idx),
                "validation_rows": len(validation_idx),
                "final_test_rows": len(test_idx),
                "cv_rows": len(cv_idx),
                "cv_folds": args.cv_folds,
                "calibration_folds": args.calibration_folds,
                "calibration_method": "sigmoid",
                "calibration_fit_seconds": calibration_fit_seconds,
                "selected_threshold": selected_threshold,
                "feature_count": len(feature_columns),
                "feature_columns": feature_columns,
                "final_test_evaluated_once_after_selection": True,
                "notes": [
                    "The final test partition is not used for cross-validation, model selection, calibration fitting or threshold selection.",
                    "The benchmark is conditional on this dataset and split; external validation is still required.",
                    "The final model is trained on the development partition; validation is reserved for threshold selection.",
                    "Fairness group metrics are diagnostic and do not certify fairness or legal compliance.",
                    "The TARGET is recorded payment difficulties, not bank loan approval.",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    results = {
        "selected_model": selected_name,
        "selected_by": "5-fold CV Average Precision",
        "selected_threshold_from_validation": selected_threshold,
        "validation_metrics": validation_metrics,
        "final_test_metrics": test_metrics,
        "total_candidate_cv_seconds": time.time() - candidate_start,
        "calibration_fit_seconds": calibration_fit_seconds,
        "reports": [
            "reports/benchmark_cv_leaderboard.csv",
            "reports/benchmark_validation_threshold_curve.csv",
            "reports/benchmark_validation_calibration_bins.csv",
            "reports/final_benchmark_calibration_bins.csv",
            "reports/benchmark_validation_predictions.csv",
            "reports/final_benchmark_group_metrics.csv",
            "reports/final_benchmark_fairness_summary.csv",
            "reports/final_benchmark_test_predictions.csv",
            "reports/final_benchmark_metadata.json",
        ],
        "model_artifact": "models/final_benchmark_calibrated.joblib",
    }
    (REPORT_DIR / "final_benchmark_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print("\nFINAL BENCHMARK RESULTS")
    print(json.dumps(results, indent=2))
    print("\nSaved calibrated model: models/final_benchmark_calibrated.joblib")
    print("All generated reports and models remain local and are git-ignored.")


if __name__ == "__main__":
    main()
