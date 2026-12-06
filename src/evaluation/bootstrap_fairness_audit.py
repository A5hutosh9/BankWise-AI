"""Paired bootstrap confidence intervals for BankWise-AI model and subgroup audits.

This script reuses the exact stratified 80/20 validation split (random_state=42),
the saved with-gender calibrated validation predictions, and the saved
gender-excluded calibrated model. It does not retrain either model.

Overall metrics use a paired, outcome-stratified bootstrap. Subgroup disparity
gaps use a paired bootstrap stratified within each subgroup x target cell,
preserving each cell's size and event count. Primary subgroup comparisons
exclude groups with fewer than MIN_GROUP_SIZE validation applicants.

The reported percentile intervals are uncertainty summaries for this one
held-out validation sample. They do not establish legal fairness, causality,
or generalisation to a different population.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "processed" / "application_train_enriched.csv"
ORIGINAL_PREDICTIONS_FILE = (
    ROOT / "reports" / "enriched_logistic_calibrated_validation_predictions.csv"
)
NO_GENDER_MODEL_FILE = (
    ROOT / "models" / "enriched_logistic_no_gender_calibrated.joblib"
)
REPORT_DIR = ROOT / "reports"

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"
SENSITIVE_COLUMN = "CODE_GENDER"

RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
MIN_GROUP_SIZE = 200
THRESHOLDS = [0.05, 0.10, 0.15, 0.20]
GROUP_ATTRIBUTES = [
    "CODE_GENDER",
    "NAME_EDUCATION_TYPE",
    "AGE_GROUP",
]
CONFIDENCE_LEVEL = 0.95


def parse_args():
    parser = argparse.ArgumentParser(
        description="Paired bootstrap confidence intervals for BankWise-AI."
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=2000,
        help="Number of paired bootstrap replicates (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261207,
        help="Bootstrap random seed.",
    )
    args = parser.parse_args()
    if args.n_bootstrap < 100:
        raise ValueError("--n-bootstrap must be at least 100.")
    return args


def load_validation_data():
    print("Loading validation data and saved models...")
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)
    if not ORIGINAL_PREDICTIONS_FILE.exists():
        raise FileNotFoundError(ORIGINAL_PREDICTIONS_FILE)
    if not NO_GENDER_MODEL_FILE.exists():
        raise FileNotFoundError(NO_GENDER_MODEL_FILE)

    df = pd.read_csv(DATA_FILE, low_memory=False)

    required = [ID_COLUMN, TARGET_COLUMN, SENSITIVE_COLUMN]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required dataset columns: {missing}")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate applicant IDs found.")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Missing target values found.")

    y = df[TARGET_COLUMN].astype(np.int8).to_numpy()
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("TARGET must contain only binary values 0 and 1.")

    all_indices = np.arange(len(df))
    _, validation_indices = train_test_split(
        all_indices,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    validation = df.iloc[validation_indices].reset_index(drop=True)
    y_validation = y[validation_indices]
    expected_ids = validation[ID_COLUMN].to_numpy()

    original = pd.read_csv(ORIGINAL_PREDICTIONS_FILE)
    required_prediction_columns = [
        ID_COLUMN,
        "actual_target",
        "calibrated_probability",
    ]
    missing_predictions = [
        column for column in required_prediction_columns
        if column not in original.columns
    ]
    if missing_predictions:
        raise ValueError(
            f"Missing columns in saved original predictions: {missing_predictions}"
        )

    if not np.array_equal(original[ID_COLUMN].to_numpy(), expected_ids):
        raise ValueError(
            "Saved original validation predictions do not match the expected "
            "80/20 validation split and row order."
        )
    if not np.array_equal(
        original["actual_target"].to_numpy(dtype=int),
        y_validation,
    ):
        raise ValueError("Saved validation labels do not match the source dataset.")

    with_gender = original["calibrated_probability"].to_numpy(dtype=float)
    if not np.isfinite(with_gender).all() or not np.logical_and(
        with_gender >= 0, with_gender <= 1
    ).all():
        raise ValueError("Original calibrated probabilities are invalid.")

    feature_columns = [
        column for column in df.columns
        if column not in {ID_COLUMN, TARGET_COLUMN, SENSITIVE_COLUMN}
    ]
    X_no_gender = validation[feature_columns].copy()

    print("Loading gender-excluded calibrated model...")
    no_gender_model = joblib.load(NO_GENDER_MODEL_FILE)
    without_gender = no_gender_model.predict_proba(X_no_gender)[:, 1]

    if not np.isfinite(without_gender).all() or not np.logical_and(
        without_gender >= 0, without_gender <= 1
    ).all():
        raise ValueError("Gender-excluded calibrated probabilities are invalid.")

    # Build the same age categories used by the prior subgroup audit.
    days_birth = pd.to_numeric(validation["DAYS_BIRTH"], errors="coerce")
    age = (-days_birth / 365.25).where(lambda values: values.between(18, 120))
    validation["AGE_GROUP"] = pd.cut(
        age,
        bins=[18, 25, 35, 45, 55, 65, 120],
        labels=["18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
        right=False,
    )

    groups = pd.DataFrame(index=np.arange(len(validation)))
    for attribute in GROUP_ATTRIBUTES:
        groups[attribute] = (
            validation[attribute]
            .astype("object")
            .fillna("Unknown")
            .astype(str)
        )

    return y_validation, with_gender, without_gender, groups


def centered_bootstrap_pvalue(bootstrap_estimates, observed_estimate):
    """Approximate a two-sided bootstrap p-value from centered paired errors.

    The bootstrap estimates are centered by subtracting the observed estimate
    to approximate the null distribution of estimation error. This is an
    empirical bootstrap test, not an exact randomization test.
    """
    estimates = np.asarray(bootstrap_estimates, dtype=float)
    estimates = estimates[np.isfinite(estimates)]
    if len(estimates) == 0:
        return np.nan

    centered_errors = estimates - float(observed_estimate)
    exceedances = np.sum(
        np.abs(centered_errors) >= abs(float(observed_estimate))
    )
    return float((exceedances + 1) / (len(centered_errors) + 1))


def holm_adjust(p_values):
    """Return Holm-Bonferroni adjusted p-values in the original order."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    if len(valid) == 0:
        return adjusted

    order = valid[np.argsort(values[valid])]
    count = len(order)
    running_max = 0.0

    for rank, original_index in enumerate(order):
        candidate = min(
            1.0,
            (count - rank) * float(values[original_index]),
        )
        running_max = max(running_max, candidate)
        adjusted[original_index] = running_max

    return adjusted


def calculate_overall_metrics(y, probabilities):
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    return {
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "brier_score": brier_score_loss(y, probabilities),
        "log_loss": log_loss(y, probabilities, labels=[0, 1]),
        "calibration_gap": float(probabilities.mean() - y.mean()),
    }


def outcome_stratified_indices(y, rng):
    """Paired bootstrap sample preserving the observed class counts."""
    samples = []
    for label in (0, 1):
        label_indices = np.flatnonzero(y == label)
        if len(label_indices) == 0:
            raise ValueError(f"Validation sample has no records for target={label}.")
        samples.append(
            rng.choice(label_indices, size=len(label_indices), replace=True)
        )
    return np.concatenate(samples)


def bootstrap_overall(
    y,
    with_gender,
    without_gender,
    n_bootstrap,
    rng,
):
    metric_names = [
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
        "calibration_gap",
    ]

    point_with = calculate_overall_metrics(y, with_gender)
    point_without = calculate_overall_metrics(y, without_gender)

    deltas = {metric: [] for metric in metric_names}

    print(f"Running {n_bootstrap:,} paired overall bootstrap replicates...")
    for _ in range(n_bootstrap):
        indices = outcome_stratified_indices(y, rng)
        metrics_with = calculate_overall_metrics(y[indices], with_gender[indices])
        metrics_without = calculate_overall_metrics(
            y[indices], without_gender[indices]
        )
        for metric in metric_names:
            deltas[metric].append(
                metrics_without[metric] - metrics_with[metric]
            )

    alpha = 1.0 - CONFIDENCE_LEVEL
    rows = []
    for metric in metric_names:
        values = np.asarray(deltas[metric], dtype=float)
        lower, upper = np.quantile(values, [alpha / 2, 1 - alpha / 2])
        difference = point_without[metric] - point_with[metric]
        rows.append({
            "metric": metric,
            "with_gender_point_estimate": point_with[metric],
            "without_gender_point_estimate": point_without[metric],
            "difference_without_minus_with": difference,
            "ci_lower_95": float(lower),
            "ci_upper_95": float(upper),
            "ci_excludes_zero": bool(lower > 0 or upper < 0),
            "bootstrap_p_value": centered_bootstrap_pvalue(values, difference),
            "bootstrap_replicates": n_bootstrap,
            "bootstrap_method": "paired outcome-stratified percentile",
        })

    results = pd.DataFrame(rows)
    results["holm_adjusted_p_value"] = holm_adjust(
        results["bootstrap_p_value"].to_numpy()
    )
    results["holm_significant_0_05"] = (
        results["holm_adjusted_p_value"] < 0.05
    )
    return results


def subgroup_metric_values(y, probabilities, threshold):
    y = np.asarray(y, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    # Calibration-gap calculations do not depend on a threshold.
    # Use a harmless default only to keep the shared metric helper safe.
    prediction_threshold = 0.5 if threshold is None else threshold
    predicted = probabilities >= prediction_threshold

    positives = y == 1
    negatives = y == 0

    return {
        "calibration_gap": float(probabilities.mean() - y.mean()),
        "risk_flag_rate": float(predicted.mean()),
        "recall_tpr": (
            float(np.sum(predicted & positives) / np.sum(positives))
            if np.any(positives) else np.nan
        ),
        "false_positive_rate": (
            float(np.sum(predicted & negatives) / np.sum(negatives))
            if np.any(negatives) else np.nan
        ),
    }


def range_of_group_metric(
    sample_indices,
    group_codes,
    y,
    probabilities,
    metric,
    threshold,
    eligible_group_codes,
):
    values = []
    sampled_group_codes = group_codes[sample_indices]

    for code in eligible_group_codes:
        mask = sampled_group_codes == code
        if not np.any(mask):
            continue
        group_values = subgroup_metric_values(
            y[sample_indices][mask],
            probabilities[sample_indices][mask],
            threshold,
        )
        value = group_values[metric]
        if np.isfinite(value):
            values.append(value)

    if len(values) < 2:
        return np.nan
    return float(max(values) - min(values))


def build_attribute_bootstrap_plan(attribute_values, y):
    """Create group x target cells, excluding groups below minimum size."""
    series = pd.Series(attribute_values).astype(str)
    group_sizes = series.value_counts()
    eligible_names = sorted(
        name for name, size in group_sizes.items()
        if size >= MIN_GROUP_SIZE
    )

    if len(eligible_names) < 2:
        raise ValueError(
            "Fewer than two subgroups meet MIN_GROUP_SIZE for this attribute."
        )

    eligible_mask = series.isin(eligible_names).to_numpy()
    eligible_codes = {
        name: index for index, name in enumerate(eligible_names)
    }
    group_codes = np.full(len(series), -1, dtype=int)

    for name, code in eligible_codes.items():
        group_codes[series.to_numpy() == name] = code

    cells = []
    for name, code in eligible_codes.items():
        for label in (0, 1):
            cell_indices = np.flatnonzero(
                (group_codes == code) & (y == label)
            )
            if len(cell_indices) == 0:
                raise ValueError(
                    f"Subgroup {name} has no validation examples for target={label}."
                )
            cells.append(cell_indices)

    plan = {
        "attribute": None,
        "group_names": eligible_names,
        "group_codes": group_codes,
        "eligible_group_codes": list(eligible_codes.values()),
        "cells": cells,
        "excluded_groups": sorted(
            name for name, size in group_sizes.items()
            if size < MIN_GROUP_SIZE
        ),
        "group_sample_counts": {
            str(name): {
                "applicants": int(np.sum(series.to_numpy() == name)),
                "positive_cases": int(np.sum((series.to_numpy() == name) & (y == 1))),
                "negative_cases": int(np.sum((series.to_numpy() == name) & (y == 0))),
                "included_in_primary_gap": bool(name in eligible_names),
            }
            for name in group_sizes.index
        },
    }
    return plan


def bootstrap_subgroup_disparities(
    y,
    with_gender,
    without_gender,
    groups,
    n_bootstrap,
    rng,
):
    metric_specs = [
        ("calibration_gap", None),
    ]
    for threshold in THRESHOLDS:
        metric_specs.extend([
            ("risk_flag_rate", threshold),
            ("recall_tpr", threshold),
            ("false_positive_rate", threshold),
        ])

    rows = []
    print("Running paired subgroup disparity bootstraps...")

    for attribute in GROUP_ATTRIBUTES:
        plan = build_attribute_bootstrap_plan(groups[attribute].to_numpy(), y)
        group_codes = plan["group_codes"]
        eligible_codes = plan["eligible_group_codes"]

        def point_gap(probabilities, metric, threshold):
            values = []
            for code in eligible_codes:
                indices = np.flatnonzero(group_codes == code)
                metric_values = subgroup_metric_values(
                    y[indices], probabilities[indices], threshold
                )
                value = metric_values[metric]
                if np.isfinite(value):
                    values.append(value)
            return float(max(values) - min(values)) if len(values) >= 2 else np.nan

        for metric, threshold in metric_specs:
            point_with = point_gap(with_gender, metric, threshold)
            point_without = point_gap(without_gender, metric, threshold)
            bootstrap_differences = []

            for _ in range(n_bootstrap):
                sampled_parts = [
                    rng.choice(cell, size=len(cell), replace=True)
                    for cell in plan["cells"]
                ]
                sample_indices = np.concatenate(sampled_parts)

                gap_with = range_of_group_metric(
                    sample_indices,
                    group_codes,
                    y,
                    with_gender,
                    metric,
                    threshold,
                    eligible_codes,
                )
                gap_without = range_of_group_metric(
                    sample_indices,
                    group_codes,
                    y,
                    without_gender,
                    metric,
                    threshold,
                    eligible_codes,
                )
                bootstrap_differences.append(gap_without - gap_with)

            values = np.asarray(bootstrap_differences, dtype=float)
            values = values[np.isfinite(values)]
            if len(values) < int(0.95 * n_bootstrap):
                raise RuntimeError(
                    f"Too many invalid bootstrap replicates for {attribute}/{metric}."
                )

            alpha = 1.0 - CONFIDENCE_LEVEL
            lower, upper = np.quantile(
                values,
                [alpha / 2, 1 - alpha / 2],
            )
            difference = point_without - point_with

            rows.append({
                "attribute": attribute,
                "metric": metric,
                "threshold": threshold if threshold is not None else np.nan,
                "with_gender_disparity_gap": point_with,
                "without_gender_disparity_gap": point_without,
                "difference_without_minus_with": difference,
                "ci_lower_95": float(lower),
                "ci_upper_95": float(upper),
                "ci_excludes_zero": bool(lower > 0 or upper < 0),
                "bootstrap_p_value": centered_bootstrap_pvalue(values, difference),
                "direction": (
                    "Gap smaller without gender"
                    if difference < 0 else
                    "Gap larger without gender"
                    if difference > 0 else
                    "No point-estimate change"
                ),
                "groups_included_min_200": len(eligible_codes),
                "groups_excluded_below_200": len(plan["excluded_groups"]),
                "included_group_names": "; ".join(plan["group_names"]),
                "excluded_group_names": "; ".join(plan["excluded_groups"]),
                "group_sample_counts": json.dumps(plan["group_sample_counts"], sort_keys=True),
                "bootstrap_replicates": len(values),
                "bootstrap_method": (
                    "paired subgroup x target-stratified percentile; "
                    "groups under 200 excluded"
                ),
            })

        print(
            f"  {attribute}: included {len(eligible_codes)} groups; "
            f"excluded {len(plan['excluded_groups'])} small groups."
        )

    results = pd.DataFrame(rows)
    results["holm_adjusted_p_value"] = holm_adjust(
        results["bootstrap_p_value"].to_numpy()
    )
    results["holm_significant_0_05"] = (
        results["holm_adjusted_p_value"] < 0.05
    )
    return results


def main():
    args = parse_args()
    start = time.time()
    rng = np.random.default_rng(args.seed)

    print("=" * 72)
    print("BANKWISE-AI: PAIRED BOOTSTRAP CONFIDENCE INTERVAL AUDIT")
    print("=" * 72)
    print(f"Bootstrap replicates: {args.n_bootstrap:,}")
    print(f"Bootstrap seed: {args.seed}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")

    y, with_gender, without_gender, groups = load_validation_data()

    print(f"Validation applicants: {len(y):,}")
    print(f"Observed event rate: {y.mean():.4%}")
    print("Model predictions loaded/recomputed without retraining.")

    performance = bootstrap_overall(
        y,
        with_gender,
        without_gender,
        args.n_bootstrap,
        rng,
    )

    subgroup = bootstrap_subgroup_disparities(
        y,
        with_gender,
        without_gender,
        groups,
        args.n_bootstrap,
        rng,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    performance_path = REPORT_DIR / "bootstrap_model_performance_ci.csv"
    subgroup_path = REPORT_DIR / "bootstrap_subgroup_disparity_ci.csv"
    metadata_path = REPORT_DIR / "bootstrap_audit_metadata.json"

    performance.to_csv(performance_path, index=False)
    subgroup.to_csv(subgroup_path, index=False)

    metadata = {
        "validation_applicants": int(len(y)),
        "observed_event_rate": float(y.mean()),
        "validation_split": "stratified 80/20, random_state=42",
        "bootstrap_replicates": int(args.n_bootstrap),
        "multiple_comparison_correction": "Holm-Bonferroni; overall and subgroup result families corrected separately",
        "bootstrap_seed": int(args.seed),
        "confidence_level": CONFIDENCE_LEVEL,
        "interval_method": "paired percentile bootstrap; nominal unadjusted 95% intervals",
        "p_value_method": "two-sided empirical p-value from centered paired-bootstrap errors; approximate",
        "overall_resampling": "stratified by target label",
        "subgroup_resampling": (
            "stratified within each subgroup x target cell; "
            f"groups below {MIN_GROUP_SIZE} applicants excluded from primary gap estimates"
        ),
        "difference_convention": "gender-excluded model minus model with gender",
        "thresholds": THRESHOLDS,
        "group_attributes": GROUP_ATTRIBUTES,
        "notes": [
            "Confidence intervals quantify resampling uncertainty conditional on this validation sample and evaluation design.",
            "They do not establish causality, legal compliance, or fairness in a different population.",
            "A confidence interval containing zero means the observed difference is not clearly distinguished from zero by this bootstrap analysis.",
            "The subgroup gap is max(group metric) minus min(group metric) among groups meeting the minimum group size.",
            "Holm-adjusted p-values are corrected separately for the five overall metrics and the complete subgroup metric family.",
            "Confidence intervals are nominal 95% percentile intervals and are not simultaneous multiplicity-adjusted intervals.",
            "Subgroup outputs include applicant, positive-case and negative-case counts for included and excluded groups.",
        ],
        "runtime_seconds": round(time.time() - start, 2),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nOVERALL PERFORMANCE DIFFERENCES (WITHOUT GENDER - WITH GENDER; HOLM-ADJUSTED)")
    print(performance.to_string(index=False))
    print("\nSUBGROUP DISPARITY DIFFERENCES (WITHOUT GENDER - WITH GENDER; HOLM-ADJUSTED)")
    print(subgroup.to_string(index=False))

    print("\nSaved reports:")
    print(performance_path)
    print(subgroup_path)
    print(metadata_path)
    print(f"\nCompleted in {(time.time() - start) / 60:.2f} minutes.")
    print(
        "\nInterpret intervals cautiously. These results describe uncertainty "
        "on one held-out validation sample; they do not certify fairness."
    )


if __name__ == "__main__":
    main()
