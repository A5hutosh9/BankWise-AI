"""Development-only LightGBM hyperparameter search for research comparison.

This script samples and cross-validates LightGBM configurations on the
benchmark development partition only. It does not inspect validation/test
labels, does not choose a new operating threshold, and does not save or
replace the active model. The tuning result must be evaluated on a genuinely
independent dataset or a newly reserved future cohort before promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src.evaluation.model_benchmark import build_preprocessor, split_indices

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "application_train_enriched.csv"
METADATA_FILE = ROOT / "reports" / "final_benchmark_metadata.json"
REPORT_DIR = ROOT / "reports"
ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"

PARAM_DISTRIBUTIONS = {
    "classifier__n_estimators": [250, 350, 500, 650, 800],
    "classifier__learning_rate": [0.015, 0.02, 0.03, 0.04, 0.055],
    "classifier__num_leaves": [15, 23, 31, 47, 63],
    "classifier__min_child_samples": [40, 60, 80, 120, 160],
    "classifier__subsample": [0.70, 0.80, 0.90, 1.0],
    "classifier__colsample_bytree": [0.70, 0.80, 0.90, 1.0],
    "classifier__reg_alpha": [0.0, 0.05, 0.1, 0.3, 0.7],
    "classifier__reg_lambda": [0.5, 1.0, 2.0, 4.0, 8.0],
    "classifier__max_bin": [63, 127, 191, 255],
}


def run_tuning(
    data_path: Path = DATA_FILE,
    metadata_path: Path = METADATA_FILE,
    *,
    n_iter: int = 12,
    cv_folds: int = 3,
    max_cv_rows: int = 100_000,
    seed: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    if n_iter < 1 or cv_folds < 3 or max_cv_rows < 0:
        raise ValueError("Use n_iter>=1, cv_folds>=3 and max_cv_rows>=0.")
    if not data_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            f"Required local dataset or benchmark metadata is missing: {data_path}, {metadata_path}"
        )

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    split_seed = int(metadata["split_seed"] if seed is None else seed)
    data = pd.read_csv(data_path, low_memory=False)
    required = {ID_COLUMN, TARGET_COLUMN}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Enriched dataset is missing required columns: {sorted(missing)}")
    if data[ID_COLUMN].duplicated().any() or data[TARGET_COLUMN].isna().any():
        raise ValueError("Applicant IDs must be unique and target values complete.")
    y = data[TARGET_COLUMN].astype("int8")
    if set(y.unique()) != {0, 1}:
        raise ValueError("TARGET must contain both binary classes.")

    dataset_fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(data[[ID_COLUMN, TARGET_COLUMN]], index=False)
        .to_numpy()
        .tobytes()
    ).hexdigest()
    expected_fingerprint = metadata.get("dataset_fingerprint_sha256")
    if expected_fingerprint and dataset_fingerprint != expected_fingerprint:
        raise ValueError(
            "Enriched dataset fingerprint does not match the benchmark run. "
            "Use the exact source dataset and row order from that benchmark."
        )

    development_idx, _, _ = split_indices(y, seed=split_seed)
    if max_cv_rows and len(development_idx) > max_cv_rows:
        development_idx, _ = train_test_split(
            development_idx,
            train_size=max_cv_rows,
            random_state=split_seed,
            stratify=y.iloc[development_idx],
        )

    X = data.drop(columns=[ID_COLUMN, TARGET_COLUMN]).iloc[development_idx]
    y_dev = y.iloc[development_idx]
    estimator = Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("classifier", LGBMClassifier(
            objective="binary",
            n_jobs=-1,
            random_state=split_seed,
            verbosity=-1,
            force_col_wise=True,
            subsample_freq=1,
        )),
    ])
    splitter = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=split_seed,
    )
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring="average_precision",
        cv=splitter,
        n_jobs=1,
        pre_dispatch=1,
        refit=False,
        random_state=split_seed,
        return_train_score=False,
        error_score="raise",
        verbose=1,
    )

    started = time.time()
    search.fit(X, y_dev)
    elapsed = time.time() - started

    results = pd.DataFrame(search.cv_results_).sort_values(
        ["rank_test_score", "mean_test_score"],
        ascending=[True, False],
    ).reset_index(drop=True)
    compact_columns = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "mean_fit_time",
        "std_fit_time",
        *[column for column in results.columns if column.startswith("param_classifier__")],
    ]
    leaderboard = results[compact_columns].rename(columns={
        "rank_test_score": "rank",
        "mean_test_score": "cv_average_precision_mean",
        "std_test_score": "cv_average_precision_std",
        "mean_fit_time": "mean_fit_seconds",
        "std_fit_time": "std_fit_seconds",
    })

    best_params = {
        key.replace("classifier__", ""): value
        for key, value in search.best_params_.items()
    }
    details = {
        "best_cv_average_precision": float(search.best_score_),
        "best_parameters": best_params,
        "n_iter": int(n_iter),
        "cv_folds": int(cv_folds),
        "development_rows_used": int(len(X)),
        "max_cv_rows": int(max_cv_rows),
        "split_seed": int(split_seed),
        "dataset_fingerprint_sha256": dataset_fingerprint,
        "benchmark_fingerprint_present": bool(expected_fingerprint),
        "selection_metric": "Development-only stratified CV Average Precision",
        "validation_partition_used": False,
        "final_test_partition_used": False,
        "active_model_replaced": False,
        "runtime_seconds": round(elapsed, 2),
        "notes": [
            "This is exploratory development-only tuning, not a new final benchmark.",
            "Do not compare these development CV scores directly with final-test metrics.",
            "Do not promote the best parameter set without independent validation and a newly reserved untouched test cohort.",
            "No fitted model is written and the active model artifact is not modified.",
        ],
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(REPORT_DIR / "lightgbm_tuning_cv_leaderboard.csv", index=False)
    (REPORT_DIR / "lightgbm_tuning_metadata.json").write_text(
        json.dumps(details, indent=2),
        encoding="utf-8",
    )
    return leaderboard, details


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Development-only randomized LightGBM hyperparameter search."
    )
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--metadata", type=Path, default=METADATA_FILE)
    parser.add_argument("--n-iter", type=int, default=12)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--max-cv-rows", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    leaderboard, details = run_tuning(
        args.data,
        args.metadata,
        n_iter=args.n_iter,
        cv_folds=args.cv_folds,
        max_cv_rows=args.max_cv_rows,
        seed=args.seed,
    )
    print(leaderboard.to_string(index=False))
    print("\nBest development-CV parameters:")
    print(json.dumps(details["best_parameters"], indent=2))
    print("\n" + "\n".join(details["notes"]))


if __name__ == "__main__":
    main()
