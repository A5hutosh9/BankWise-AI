"""Offline feature-drift diagnostics for the local enriched Home Credit tables.

This is a data-quality / population-shift monitor. It does not prove model
performance decay, causal change, or suitability for production decisions.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILE = ROOT / "data" / "processed" / "application_train_enriched.csv"
CURRENT_FILE = ROOT / "data" / "processed" / "application_test_enriched.csv"
REPORT_FILE = ROOT / "reports" / "feature_drift_summary.csv"
EXCLUDED_COLUMNS = {"SK_ID_CURR", "TARGET"}
EPSILON = 1e-6


def _psi_from_counts(reference_counts, current_counts, epsilon: float = EPSILON) -> float:
    reference = np.asarray(reference_counts, dtype=float)
    current = np.asarray(current_counts, dtype=float)
    if reference.shape != current.shape or reference.size == 0:
        raise ValueError("Reference and current counts must have matching non-empty shapes.")
    if (reference < 0).any() or (current < 0).any():
        raise ValueError("Distribution counts cannot be negative.")
    reference_distribution = (reference + epsilon) / (reference.sum() + epsilon * len(reference))
    current_distribution = (current + epsilon) / (current.sum() + epsilon * len(current))
    return float(
        np.sum(
            (current_distribution - reference_distribution)
            * np.log(current_distribution / reference_distribution)
        )
    )


def _numeric_psi(
    reference: pd.Series,
    current: pd.Series,
    n_bins: int,
) -> tuple[float, float, float]:
    ref = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").to_numpy(dtype=float)
    ref_valid = ref[np.isfinite(ref)]
    cur_valid = cur[np.isfinite(cur)]

    missing_psi = _psi_from_counts(
        [len(ref_valid), len(ref) - len(ref_valid)],
        [len(cur_valid), len(cur) - len(cur_valid)],
    )
    if len(ref_valid) == 0:
        return missing_psi, float("nan"), missing_psi

    quantiles = np.unique(
        np.quantile(ref_valid, np.linspace(0.0, 1.0, max(2, n_bins) + 1))
    )
    internal_edges = quantiles[1:-1]
    if len(quantiles) == 1:
        internal_edges = quantiles

    ref_bins = np.digitize(ref_valid, internal_edges, right=True)
    cur_bins = np.digitize(cur_valid, internal_edges, right=True)
    non_missing_bins = len(internal_edges) + 1
    ref_counts = np.bincount(ref_bins, minlength=non_missing_bins)
    cur_counts = np.bincount(cur_bins, minlength=non_missing_bins)
    value_psi = _psi_from_counts(ref_counts, cur_counts)

    total_ref = np.append(ref_counts, len(ref) - len(ref_valid))
    total_cur = np.append(cur_counts, len(cur) - len(cur_valid))
    total_psi = _psi_from_counts(total_ref, total_cur)
    return total_psi, value_psi, missing_psi


def _categorical_psi(
    reference: pd.Series,
    current: pd.Series,
    top_categories: int,
) -> tuple[float, float, float]:
    missing_token = "__BANKWISE_MISSING__"
    other_token = "__BANKWISE_OTHER__"
    ref = reference.astype("string").fillna(missing_token).astype(str)
    cur = current.astype("string").fillna(missing_token).astype(str)
    ref_observed = ref[ref != missing_token]
    cur_observed = cur[cur != missing_token]
    missing_psi = _psi_from_counts(
        [len(ref_observed), len(ref) - len(ref_observed)],
        [len(cur_observed), len(cur) - len(cur_observed)],
    )
    if ref_observed.empty:
        return missing_psi, float("nan"), missing_psi

    common_categories = (
        ref_observed.value_counts()
        .head(max(1, top_categories))
        .index.tolist()
    )
    categories = common_categories + [other_token]
    category_to_index = {value: index for index, value in enumerate(categories)}

    def counts(values: pd.Series) -> np.ndarray:
        mapped = values.where(values.isin(common_categories), other_token)
        positions = mapped.map(category_to_index).to_numpy(dtype=int)
        return np.bincount(positions, minlength=len(categories))

    ref_counts = counts(ref_observed)
    cur_counts = counts(cur_observed)
    value_psi = _psi_from_counts(ref_counts, cur_counts)
    total_psi = _psi_from_counts(
        np.append(ref_counts, len(ref) - len(ref_observed)),
        np.append(cur_counts, len(cur) - len(cur_observed)),
    )
    return total_psi, value_psi, missing_psi


def calculate_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    n_bins: int = 10,
    top_categories: int = 20,
) -> pd.DataFrame:
    """Compare two feature frames and return PSI / missing-rate movement per feature."""
    if reference.empty or current.empty:
        raise ValueError("Reference and current datasets must both contain rows.")
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    if top_categories < 1:
        raise ValueError("top_categories must be at least 1.")

    common_columns = [
        column for column in reference.columns
        if column in current.columns and column not in EXCLUDED_COLUMNS
    ]
    if not common_columns:
        raise ValueError("No shared feature columns remain after excluding ID and target.")

    rows = []
    for column in common_columns:
        ref_series = reference[column]
        cur_series = current[column]
        numeric = is_numeric_dtype(ref_series) and is_numeric_dtype(cur_series)
        if numeric:
            psi, value_psi, missingness_psi = _numeric_psi(
                ref_series, cur_series, n_bins
            )
            feature_type = "numeric"
        else:
            psi, value_psi, missingness_psi = _categorical_psi(
                ref_series, cur_series, top_categories
            )
            feature_type = "categorical"

        row = {
            "feature": str(column),
            "feature_type": feature_type,
            "psi": float(psi),
            "psi_value_distribution": float(value_psi),
            "psi_missingness": float(missingness_psi),
            "reference_missing_rate": float(ref_series.isna().mean()),
            "current_missing_rate": float(cur_series.isna().mean()),
            "missing_rate_change_pp": float(
                (cur_series.isna().mean() - ref_series.isna().mean()) * 100.0
            ),
            "reference_rows": int(len(reference)),
            "current_rows": int(len(current)),
        }
        row["monitoring_band"] = (
            "LOW" if psi < 0.10 else "MODERATE" if psi < 0.25 else "HIGH"
        )
        rows.append(row)

    return pd.DataFrame(rows).sort_values(
        "psi", ascending=False, kind="mergesort"
    ).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare local enriched train/test feature distributions using PSI."
    )
    parser.add_argument("--reference", type=Path, default=TRAIN_FILE)
    parser.add_argument("--current", type=Path, default=CURRENT_FILE)
    parser.add_argument("--output", type=Path, default=REPORT_FILE)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--top-categories", type=int, default=20)
    args = parser.parse_args()

    for path in (args.reference, args.current):
        if not path.is_file():
            raise FileNotFoundError(
                f"Enriched data not found: {path}. Run the local feature-engineering workflow first."
            )

    reference = pd.read_csv(args.reference, low_memory=False)
    current = pd.read_csv(args.current, low_memory=False)
    result = calculate_feature_drift(
        reference.drop(columns=[column for column in EXCLUDED_COLUMNS if column in reference], errors="ignore"),
        current.drop(columns=[column for column in EXCLUDED_COLUMNS if column in current], errors="ignore"),
        n_bins=args.bins,
        top_categories=args.top_categories,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Feature drift report saved: {args.output}")
    print(result.head(20).to_string(index=False))
    print(
        "PSI bands are screening heuristics only; investigate source, "
        "data quality and model performance before interpreting drift."
    )


if __name__ == "__main__":
    main()
