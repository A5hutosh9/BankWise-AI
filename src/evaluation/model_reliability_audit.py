"""Bootstrap uncertainty for the current advanced benchmark holdout.

Reads only local, aggregate-safe benchmark predictions plus the matching
enriched training table. The final-test predictions were already produced by
the benchmark; this script does not retrain a model or change its threshold.
Bootstrap intervals describe sampling uncertainty conditional on this one
internal holdout and are not external validation or fairness certification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "application_train_enriched.csv"
PREDICTIONS_FILE = ROOT / "reports" / "final_benchmark_test_predictions.csv"
METADATA_FILE = ROOT / "reports" / "final_benchmark_metadata.json"
REPORT_DIR = ROOT / "reports"
ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"
PREDICTION_COLUMNS = [
    ID_COLUMN,
    "actual_target",
    "predicted_probability",
    "risk_flag_at_validation_selected_threshold",
]
GROUP_ATTRIBUTES = ["CODE_GENDER", "NAME_EDUCATION_TYPE", "AGE_GROUP"]


def _stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    parts = []
    for label in (0, 1):
        positions = np.flatnonzero(y == label)
        if len(positions) == 0:
            raise ValueError(f"Final-test predictions have no TARGET={label} cases.")
        parts.append(rng.choice(positions, size=len(positions), replace=True))
    result = np.concatenate(parts)
    rng.shuffle(result)
    return result


def calculate_overall_metrics(
    y: np.ndarray,
    probabilities: np.ndarray,
    risk_flags: np.ndarray,
) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    risk_flags = np.asarray(risk_flags, dtype=int)
    if len(y) == 0 or len(y) != len(probabilities) or len(y) != len(risk_flags):
        raise ValueError("Labels, probabilities and risk flags must be non-empty and aligned.")
    if not np.isin(y, [0, 1]).all() or not np.isin(risk_flags, [0, 1]).all():
        raise ValueError("Labels and risk flags must be binary.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Predicted probabilities must be finite and in [0, 1].")
    clipped = np.clip(probabilities, 1e-7, 1 - 1e-7)
    return {
        "roc_auc": float(roc_auc_score(y, clipped)),
        "average_precision": float(average_precision_score(y, clipped)),
        "brier_score": float(brier_score_loss(y, clipped)),
        "log_loss": float(log_loss(y, clipped, labels=[0, 1])),
        "calibration_gap_signed": float(clipped.mean() - y.mean()),
        "accuracy_at_validation_threshold": float(accuracy_score(y, risk_flags)),
        "balanced_accuracy_at_validation_threshold": float(balanced_accuracy_score(y, risk_flags)),
        "precision_at_validation_threshold": float(precision_score(y, risk_flags, zero_division=0)),
        "recall_at_validation_threshold": float(recall_score(y, risk_flags, zero_division=0)),
        "f2_at_validation_threshold": float(fbeta_score(y, risk_flags, beta=2, zero_division=0)),
        "risk_flag_rate": float(risk_flags.mean()),
    }


def bootstrap_overall_intervals(
    y: np.ndarray,
    probabilities: np.ndarray,
    risk_flags: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates.")
    rng = np.random.default_rng(seed)
    point = calculate_overall_metrics(y, probabilities, risk_flags)
    samples = {name: [] for name in point}
    for _ in range(n_bootstrap):
        indices = _stratified_indices(y, rng)
        metrics = calculate_overall_metrics(
            y[indices], probabilities[indices], risk_flags[indices]
        )
        for name, value in metrics.items():
            samples[name].append(value)

    rows = []
    for metric, point_value in point.items():
        values = np.asarray(samples[metric], dtype=float)
        rows.append({
            "metric": metric,
            "point_estimate": float(point_value),
            "ci_lower_95": float(np.quantile(values, 0.025)),
            "ci_median": float(np.quantile(values, 0.50)),
            "ci_upper_95": float(np.quantile(values, 0.975)),
            "bootstrap_std": float(np.std(values, ddof=1)),
            "bootstrap_replicates": int(n_bootstrap),
            "confidence_level": 0.95,
            "resampling": "stratified by actual target",
        })
    return pd.DataFrame(rows)


def _group_metric_values(
    y: np.ndarray,
    probabilities: np.ndarray,
    flags: np.ndarray,
) -> dict[str, float]:
    positives = y == 1
    negatives = y == 0
    return {
        "absolute_calibration_gap": float(abs(probabilities.mean() - y.mean())),
        "risk_flag_rate": float(flags.mean()),
        "recall_tpr": float(flags[positives].mean()) if positives.any() else np.nan,
        "false_positive_rate": float(flags[negatives].mean()) if negatives.any() else np.nan,
    }


def bootstrap_subgroup_disparity_intervals(
    frame: pd.DataFrame,
    *,
    n_bootstrap: int,
    seed: int,
    min_group_size: int = 200,
) -> pd.DataFrame:
    """Bootstrap max-minus-min subgroup gaps, stratified within group x target."""
    if min_group_size < 1:
        raise ValueError("min_group_size must be positive.")
    rng = np.random.default_rng(seed)
    y = frame["actual_target"].to_numpy(dtype=int)
    probabilities = frame["predicted_probability"].to_numpy(dtype=float)
    flags = frame["risk_flag"].to_numpy(dtype=int)
    result_rows = []

    for attribute in GROUP_ATTRIBUTES:
        if attribute not in frame.columns:
            continue
        group_series = frame[attribute].astype("string").fillna("Unknown").astype(str)
        groups = group_series.to_numpy()
        group_names = sorted(
            name for name, count in group_series.value_counts().items()
            if count >= min_group_size
            and np.any((groups == name) & (y == 0))
            and np.any((groups == name) & (y == 1))
        )
        excluded_names = sorted(set(group_series.unique()) - set(group_names))
        if len(group_names) < 2:
            result_rows.append({
                "attribute": attribute,
                "metric": "ALL",
                "status": "INSUFFICIENT_ELIGIBLE_GROUPS",
                "eligible_groups": len(group_names),
                "excluded_groups": len(excluded_names),
                "min_group_size": min_group_size,
                "included_group_names": "; ".join(group_names),
                "excluded_group_names": "; ".join(excluded_names),
            })
            continue

        cells: dict[str, dict[int, np.ndarray]] = {}
        group_counts = {}
        for name in group_names:
            mask = groups == name
            cells[name] = {
                label: np.flatnonzero(mask & (y == label))
                for label in (0, 1)
            }
            group_counts[name] = {
                "applicants": int(mask.sum()),
                "positive_cases": int(np.sum(mask & (y == 1))),
                "negative_cases": int(np.sum(mask & (y == 0))),
            }

        metric_names = [
            "absolute_calibration_gap",
            "risk_flag_rate",
            "recall_tpr",
            "false_positive_rate",
        ]

        def point_gaps() -> dict[str, float]:
            values = {metric: [] for metric in metric_names}
            for name in group_names:
                idx = np.flatnonzero(groups == name)
                metrics = _group_metric_values(y[idx], probabilities[idx], flags[idx])
                for metric in metric_names:
                    if np.isfinite(metrics[metric]):
                        values[metric].append(metrics[metric])
            return {
                metric: float(max(metric_values) - min(metric_values))
                for metric, metric_values in values.items()
            }

        points = point_gaps()
        samples = {metric: [] for metric in metric_names}
        for _ in range(n_bootstrap):
            sampled_by_group: dict[str, np.ndarray] = {}
            for name in group_names:
                sampled_parts = [
                    rng.choice(cells[name][label], size=len(cells[name][label]), replace=True)
                    for label in (0, 1)
                ]
                sampled_by_group[name] = np.concatenate(sampled_parts)

            for metric in metric_names:
                group_values = []
                for name in group_names:
                    idx = sampled_by_group[name]
                    metric_value = _group_metric_values(
                        y[idx], probabilities[idx], flags[idx]
                    )[metric]
                    if np.isfinite(metric_value):
                        group_values.append(metric_value)
                if len(group_values) >= 2:
                    samples[metric].append(float(max(group_values) - min(group_values)))

        for metric in metric_names:
            values = np.asarray(samples[metric], dtype=float)
            if len(values) < max(100, int(0.95 * n_bootstrap)):
                result_rows.append({
                    "attribute": attribute,
                    "metric": metric,
                    "status": "INSUFFICIENT_VALID_BOOTSTRAPS",
                    "eligible_groups": len(group_names),
                    "excluded_groups": len(excluded_names),
                    "min_group_size": min_group_size,
                })
                continue
            result_rows.append({
                "attribute": attribute,
                "metric": metric,
                "status": "OK",
                "disparity_gap_point_estimate": float(points[metric]),
                "ci_lower_95": float(np.quantile(values, 0.025)),
                "ci_median": float(np.quantile(values, 0.50)),
                "ci_upper_95": float(np.quantile(values, 0.975)),
                "bootstrap_std": float(np.std(values, ddof=1)),
                "bootstrap_replicates": int(len(values)),
                "eligible_groups": len(group_names),
                "excluded_groups": len(excluded_names),
                "min_group_size": min_group_size,
                "included_group_names": "; ".join(group_names),
                "excluded_group_names": "; ".join(excluded_names),
                "group_sample_counts": json.dumps(group_counts, sort_keys=True),
                "resampling": "stratified within each eligible subgroup x target cell",
            })

    return pd.DataFrame(result_rows)


def load_holdout_frames(
    predictions_path: Path,
    data_path: Path,
) -> tuple[pd.DataFrame, dict]:
    predictions = pd.read_csv(predictions_path, low_memory=False)
    missing_predictions = [column for column in PREDICTION_COLUMNS if column not in predictions.columns]
    if missing_predictions:
        raise ValueError(f"Saved predictions are missing columns: {missing_predictions}")
    data = pd.read_csv(data_path, low_memory=False)

    if ID_COLUMN not in data.columns or TARGET_COLUMN not in data.columns:
        raise ValueError(f"Enriched dataset must contain {ID_COLUMN} and {TARGET_COLUMN}.")
    for frame, label in ((predictions, "predictions"), (data, "enriched dataset")):
        frame[ID_COLUMN] = pd.to_numeric(frame[ID_COLUMN], errors="raise").astype("int64")
        if frame[ID_COLUMN].duplicated().any():
            raise ValueError(f"{label} contains duplicate applicant IDs.")

    predictions["actual_target"] = pd.to_numeric(
        predictions["actual_target"], errors="raise"
    ).astype("int8")
    predictions["predicted_probability"] = pd.to_numeric(
        predictions["predicted_probability"], errors="raise"
    ).astype(float)
    predictions["risk_flag"] = pd.to_numeric(
        predictions["risk_flag_at_validation_selected_threshold"], errors="raise"
    ).astype("int8")

    if not np.isin(predictions["actual_target"], [0, 1]).all():
        raise ValueError("Saved actual_target values must be binary.")
    if not np.isin(predictions["risk_flag"], [0, 1]).all():
        raise ValueError("Saved risk flags must be binary.")
    if not np.isfinite(predictions["predicted_probability"]).all() or not predictions[
        "predicted_probability"
    ].between(0, 1).all():
        raise ValueError("Saved probabilities must be finite and in [0, 1].")

    columns = [ID_COLUMN, TARGET_COLUMN] + [
        name for name in ["CODE_GENDER", "NAME_EDUCATION_TYPE", "DAYS_BIRTH"] if name in data.columns
    ]
    joined = predictions.merge(
        data[columns],
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = int((joined["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(
            f"{unmatched} holdout prediction IDs were not found in the enriched source data."
        )
    if not np.array_equal(
        joined["actual_target"].to_numpy(dtype=int),
        joined[TARGET_COLUMN].to_numpy(dtype=int),
    ):
        raise ValueError("Saved holdout labels do not match the enriched source dataset.")
    joined = joined.drop(columns=["_merge"])

    if "DAYS_BIRTH" in joined.columns:
        age_years = pd.to_numeric(joined["DAYS_BIRTH"], errors="coerce").abs() / 365.25
        joined["AGE_GROUP"] = pd.cut(
            age_years,
            bins=[0, 18, 25, 35, 45, 55, 65, np.inf],
            labels=["under_18", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
            right=False,
        ).astype("object")

    metadata = {}
    if METADATA_FILE.is_file():
        metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
        fingerprint = hashlib.sha256(
            pd.util.hash_pandas_object(data[[ID_COLUMN, TARGET_COLUMN]], index=False)
            .to_numpy()
            .tobytes()
        ).hexdigest()
        expected_fingerprint = metadata.get("dataset_fingerprint_sha256")
        if expected_fingerprint and fingerprint != expected_fingerprint:
            raise ValueError(
                "Enriched dataset fingerprint does not match the benchmark run. "
                "Use the exact original dataset and row order."
            )
        saved_rows = metadata.get("final_test_rows")
        if saved_rows is not None and int(saved_rows) != len(joined):
            raise ValueError("Prediction row count does not match benchmark metadata.")
        selected_threshold = metadata.get("selected_threshold")
        if selected_threshold is not None:
            threshold = float(selected_threshold)
            if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
                raise ValueError("Benchmark metadata selected_threshold must be in [0, 1].")
            expected_flags = (
                predictions["predicted_probability"].to_numpy(dtype=float) >= threshold
            ).astype("int8")
            if not np.array_equal(expected_flags, predictions["risk_flag"].to_numpy(dtype="int8")):
                raise ValueError(
                    "Saved risk flags do not match the selected threshold in benchmark metadata. "
                    "Use predictions and metadata from the same benchmark run."
                )
    return joined, metadata


def run_audit(
    predictions_path: Path = PREDICTIONS_FILE,
    data_path: Path = DATA_FILE,
    *,
    n_bootstrap: int = 1000,
    seed: int = 20261208,
    min_group_size: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates.")
    for path in (predictions_path, data_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    frame, benchmark_metadata = load_holdout_frames(predictions_path, data_path)
    y = frame["actual_target"].to_numpy(dtype=int)
    p = frame["predicted_probability"].to_numpy(dtype=float)
    flags = frame["risk_flag"].to_numpy(dtype=int)

    overall = bootstrap_overall_intervals(
        y, p, flags, n_bootstrap=n_bootstrap, seed=seed
    )
    fairness = bootstrap_subgroup_disparity_intervals(
        frame, n_bootstrap=n_bootstrap, seed=seed + 1, min_group_size=min_group_size
    )
    details = {
        "rows": int(len(frame)),
        "event_rate": float(y.mean()),
        "bootstrap_replicates": int(n_bootstrap),
        "bootstrap_seed": int(seed),
        "min_group_size": int(min_group_size),
        "selected_model": benchmark_metadata.get("selected_model"),
        "selected_threshold": benchmark_metadata.get("selected_threshold"),
        "prediction_source": str(predictions_path),
        "source_dataset": str(data_path),
        "notes": [
            "The final-test split has already been used for the single benchmark evaluation; this script only quantifies uncertainty around its saved predictions.",
            "The threshold is not reselected. Threshold-based metrics use the saved validation-selected risk flags.",
            "Subgroup intervals describe max-minus-min gaps among groups meeting the minimum sample size and containing both target classes.",
            "Intervals are conditional on this internal Home Credit holdout and do not establish external validity, causal fairness, or regulatory compliance.",
        ],
        "reports": [
            "reports/final_benchmark_metric_confidence_intervals.csv",
            "reports/final_benchmark_fairness_confidence_intervals.csv",
            "reports/final_benchmark_reliability_audit_metadata.json",
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    overall.to_csv(REPORT_DIR / "final_benchmark_metric_confidence_intervals.csv", index=False)
    fairness.to_csv(REPORT_DIR / "final_benchmark_fairness_confidence_intervals.csv", index=False)
    (REPORT_DIR / "final_benchmark_reliability_audit_metadata.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )
    return overall, fairness, details


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap uncertainty for saved advanced benchmark holdout predictions."
    )
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS_FILE)
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--min-group-size", type=int, default=200)
    args = parser.parse_args()

    overall, fairness, details = run_audit(
        args.predictions,
        args.data,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        min_group_size=args.min_group_size,
    )
    print("OVERALL FINAL-TEST METRIC INTERVALS")
    print(overall.to_string(index=False))
    print("\nADVANCED-MODEL SUBGROUP DISPARITY INTERVALS")
    print(fairness.to_string(index=False))
    print("\n" + " ".join(details["notes"]))


if __name__ == "__main__":
    main()
