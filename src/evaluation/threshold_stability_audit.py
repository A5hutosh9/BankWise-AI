"""Bootstrap validation-threshold stability without touching the final test set.

The script reconstructs only the benchmark validation partition, loads the
already-fitted development model and measures how sensitive the F2-selected
threshold is to validation-sample resampling. It never reads or scores the
final-test partition and never retrains or replaces the active model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score, precision_score, recall_score

from src.evaluation.model_benchmark import choose_f2_threshold, split_indices

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "application_train_enriched.csv"
MODEL_FILE = ROOT / "models" / "final_benchmark_calibrated.joblib"
METADATA_FILE = ROOT / "reports" / "final_benchmark_metadata.json"
REPORT_DIR = ROOT / "reports"
ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"


def _stratified_sample(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample with replacement inside each class, preserving class counts."""
    pieces = []
    for label in (0, 1):
        positions = np.flatnonzero(y == label)
        if len(positions) == 0:
            raise ValueError(f"Validation data has no examples for TARGET={label}.")
        pieces.append(rng.choice(positions, size=len(positions), replace=True))
    indices = np.concatenate(pieces)
    rng.shuffle(indices)
    return indices


def _fixed_threshold_metrics(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    flags = (probabilities >= threshold).astype(int)
    return {
        "precision": float(precision_score(y, flags, zero_division=0)),
        "recall": float(recall_score(y, flags, zero_division=0)),
        "f2_score": float(fbeta_score(y, flags, beta=2, zero_division=0)),
        "risk_flag_rate": float(flags.mean()),
    }


def run_audit(
    data_path: Path = DATA_FILE,
    model_path: Path = MODEL_FILE,
    metadata_path: Path = METADATA_FILE,
    *,
    n_bootstrap: int = 1000,
    seed: int = 20261208,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    if n_bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates.")
    for path in (data_path, model_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    data = pd.read_csv(data_path, low_memory=False)
    required = {ID_COLUMN, TARGET_COLUMN}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Enriched dataset is missing required columns: {sorted(missing)}")
    if data[ID_COLUMN].duplicated().any() or data[TARGET_COLUMN].isna().any():
        raise ValueError("Applicant IDs must be unique and TARGET must be complete.")

    y_all = data[TARGET_COLUMN].astype("int8")
    dataset_fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(data[[ID_COLUMN, TARGET_COLUMN]], index=False)
        .to_numpy()
        .tobytes()
    ).hexdigest()
    expected_fingerprint = metadata.get("dataset_fingerprint_sha256")
    if expected_fingerprint and dataset_fingerprint != expected_fingerprint:
        raise ValueError(
            "Dataset fingerprint does not match the benchmark run. "
            "Use the exact original enriched dataset and row order."
        )
    if set(y_all.unique()) != {0, 1}:
        raise ValueError("TARGET must contain both binary classes 0 and 1.")

    split_seed = int(metadata["split_seed"])
    development_idx, validation_idx, test_idx = split_indices(y_all, seed=split_seed)
    expected_rows = (
        int(metadata["development_rows"])
        + int(metadata["validation_rows"])
        + int(metadata["final_test_rows"])
    )
    if len(data) != expected_rows:
        raise ValueError(
            "Enriched dataset row count differs from the dataset used for the benchmark. "
            "Do not compute threshold stability against a changed or reordered cohort."
        )
    if len(validation_idx) != int(metadata["validation_rows"]):
        raise ValueError("Reconstructed validation partition does not match benchmark metadata.")

    features = data.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    saved_columns = metadata.get("feature_columns")
    if saved_columns:
        if set(saved_columns) != set(features.columns):
            raise ValueError("Current feature schema does not match benchmark metadata.")
        features = features.loc[:, saved_columns]

    validation_features = features.iloc[validation_idx]
    y_validation = y_all.iloc[validation_idx].to_numpy(dtype=int)
    model = joblib.load(model_path)
    probabilities = np.asarray(model.predict_proba(validation_features)[:, 1], dtype=float)
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Model returned invalid validation probabilities.")

    selected_threshold, _ = choose_f2_threshold(y_validation, probabilities)
    metadata_threshold = metadata.get("selected_threshold")
    if metadata_threshold is not None and not np.isclose(
        selected_threshold, float(metadata_threshold), atol=1e-10, rtol=1e-8
    ):
        raise ValueError(
            "Reconstructed validation threshold does not match benchmark metadata. "
            "Check the source data, split seed, model artifact and package versions."
        )

    fixed_point = _fixed_threshold_metrics(y_validation, probabilities, selected_threshold)
    rng = np.random.default_rng(seed)
    threshold_rows = []
    fixed_metric_samples = {key: [] for key in fixed_point}

    for replicate in range(n_bootstrap):
        indices = _stratified_sample(y_validation, rng)
        sampled_y = y_validation[indices]
        sampled_p = probabilities[indices]
        sampled_threshold, _ = choose_f2_threshold(sampled_y, sampled_p)
        threshold_rows.append({
            "replicate": replicate + 1,
            "selected_threshold": float(sampled_threshold),
        })
        metrics = _fixed_threshold_metrics(sampled_y, sampled_p, selected_threshold)
        for metric_name, value in metrics.items():
            fixed_metric_samples[metric_name].append(value)

    bootstrap = pd.DataFrame(threshold_rows)
    threshold_values = bootstrap["selected_threshold"].to_numpy(dtype=float)
    threshold_summary = {
        "selected_threshold_original_validation": float(selected_threshold),
        "bootstrap_replicates": int(n_bootstrap),
        "bootstrap_seed": int(seed),
        "threshold_bootstrap_mean": float(np.mean(threshold_values)),
        "threshold_bootstrap_std": float(np.std(threshold_values, ddof=1)),
        "threshold_bootstrap_p2_5": float(np.quantile(threshold_values, 0.025)),
        "threshold_bootstrap_median": float(np.quantile(threshold_values, 0.50)),
        "threshold_bootstrap_p97_5": float(np.quantile(threshold_values, 0.975)),
        "threshold_bootstrap_p10": float(np.quantile(threshold_values, 0.10)),
        "threshold_bootstrap_p90": float(np.quantile(threshold_values, 0.90)),
        "threshold_within_10_percent_of_original_share": float(
            np.mean(np.abs(threshold_values - selected_threshold) <= max(abs(selected_threshold) * 0.10, 1e-8))
        ),
        "validation_rows": int(len(y_validation)),
        "validation_event_rate": float(y_validation.mean()),
        "fixed_threshold_metrics_on_original_validation": fixed_point,
        "fixed_threshold_metric_intervals": {},
        "interpretation": (
            "Bootstrap variation within the same validation cohort only. "
            "This is not external or temporal threshold validation and must not be "
            "used to select a new threshold on the final-test partition."
        ),
    }

    for metric_name, values in fixed_metric_samples.items():
        values_array = np.asarray(values, dtype=float)
        threshold_summary["fixed_threshold_metric_intervals"][metric_name] = {
            "point_estimate": float(fixed_point[metric_name]),
            "ci_lower_95": float(np.quantile(values_array, 0.025)),
            "ci_upper_95": float(np.quantile(values_array, 0.975)),
        }

    summary_frame = pd.DataFrame([threshold_summary])
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    summary_frame.to_csv(REPORT_DIR / "validation_threshold_stability_summary.csv", index=False)
    bootstrap.to_csv(REPORT_DIR / "validation_threshold_stability_bootstrap.csv", index=False)
    (REPORT_DIR / "validation_threshold_stability_metadata.json").write_text(
        json.dumps(threshold_summary, indent=2),
        encoding="utf-8",
    )
    return summary_frame, bootstrap, threshold_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap validation threshold stability; final-test rows are never read or scored."
    )
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--metadata", type=Path, default=METADATA_FILE)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    summary, _, details = run_audit(
        args.data, args.model, args.metadata,
        n_bootstrap=args.n_bootstrap, seed=args.seed,
    )
    print(summary.T.to_string(header=False))
    print("\nValidation-only threshold stability report saved.")
    print(details["interpretation"])


if __name__ == "__main__":
    main()
