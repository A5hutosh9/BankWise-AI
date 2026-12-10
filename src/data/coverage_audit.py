"""Audit enriched-feature coverage and Home Credit source-table joins.

The audit is intentionally read-only: it never changes source data or model
artifacts. It helps distinguish population coverage differences from broken
or inconsistent joins. Applicant-level identifiers are used only in memory;
reports contain aggregate counts and feature names only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.evaluation.feature_drift import calculate_feature_drift

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
REFERENCE_FILE = ROOT / "data" / "processed" / "application_train_enriched.csv"
CURRENT_FILE = ROOT / "data" / "processed" / "application_test_enriched.csv"
REPORT_DIR = ROOT / "reports"
ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"

# source file -> applicant ID mapping. Transaction tables are mapped through
# their parent application table before applicant-level coverage is measured.
SOURCE_SPECS = [
    {"table": "bureau.csv", "key": "SK_ID_CURR", "mapping_table": None, "mapping_key": None},
    {"table": "previous_application.csv", "key": "SK_ID_CURR", "mapping_table": None, "mapping_key": None},
    {"table": "bureau_balance.csv", "key": "SK_ID_BUREAU", "mapping_table": "bureau.csv", "mapping_key": "SK_ID_BUREAU"},
    {"table": "installments_payments.csv", "key": "SK_ID_PREV", "mapping_table": "previous_application.csv", "mapping_key": "SK_ID_PREV"},
    {"table": "POS_CASH_balance.csv", "key": "SK_ID_PREV", "mapping_table": "previous_application.csv", "mapping_key": "SK_ID_PREV"},
    {"table": "credit_card_balance.csv", "key": "SK_ID_PREV", "mapping_table": "previous_application.csv", "mapping_key": "SK_ID_PREV"},
]


def _validate_ids(frame: pd.DataFrame, label: str) -> pd.Series:
    if ID_COLUMN not in frame.columns:
        raise ValueError(f"{label} is missing required column {ID_COLUMN}.")
    ids = pd.to_numeric(frame[ID_COLUMN], errors="coerce")
    if ids.isna().any():
        raise ValueError(f"{label} contains missing or non-numeric applicant IDs.")
    if ids.duplicated().any():
        raise ValueError(f"{label} contains duplicate applicant IDs.")
    return ids.astype("int64")


def compare_feature_frames(reference: pd.DataFrame, current: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare schema, missingness and descriptive coverage for shared features."""
    if reference.empty or current.empty:
        raise ValueError("Reference and current enriched datasets must both contain rows.")

    ref = reference.drop(columns=[ID_COLUMN, TARGET_COLUMN], errors="ignore")
    cur = current.drop(columns=[ID_COLUMN, TARGET_COLUMN], errors="ignore")
    ref_columns = list(ref.columns)
    cur_columns = list(cur.columns)
    common = [column for column in ref_columns if column in cur.columns]

    if not common:
        raise ValueError("No shared feature columns were found between enriched datasets.")

    rows: list[dict[str, Any]] = []
    for column in common:
        left = ref[column]
        right = cur[column]
        left_missing = float(left.isna().mean())
        right_missing = float(right.isna().mean())
        type_match = str(left.dtype) == str(right.dtype)
        row: dict[str, Any] = {
            "feature": str(column),
            "reference_dtype": str(left.dtype),
            "current_dtype": str(right.dtype),
            "dtype_match": bool(type_match),
            "reference_missing_rate": left_missing,
            "current_missing_rate": right_missing,
            "missing_rate_change_pp": (right_missing - left_missing) * 100.0,
            "absolute_missing_rate_change_pp": abs(right_missing - left_missing) * 100.0,
            "reference_unique_values": int(left.nunique(dropna=True)),
            "current_unique_values": int(right.nunique(dropna=True)),
            "reference_all_missing": bool(left.isna().all()),
            "current_all_missing": bool(right.isna().all()),
        }
        if is_numeric_dtype(left) and is_numeric_dtype(right):
            left_numeric = pd.to_numeric(left, errors="coerce")
            right_numeric = pd.to_numeric(right, errors="coerce")
            row["reference_median"] = float(left_numeric.median()) if left_numeric.notna().any() else np.nan
            row["current_median"] = float(right_numeric.median()) if right_numeric.notna().any() else np.nan
            row["reference_p95"] = float(left_numeric.quantile(0.95)) if left_numeric.notna().any() else np.nan
            row["current_p95"] = float(right_numeric.quantile(0.95)) if right_numeric.notna().any() else np.nan
        else:
            row["reference_median"] = np.nan
            row["current_median"] = np.nan
            row["reference_p95"] = np.nan
            row["current_p95"] = np.nan

        gap = row["absolute_missing_rate_change_pp"]
        row["missingness_severity"] = (
            "CRITICAL" if gap >= 50 else "HIGH" if gap >= 20 else "MODERATE" if gap >= 10 else "LOW"
        )
        rows.append(row)

    comparison = pd.DataFrame(rows)
    try:
        drift = calculate_feature_drift(ref[common], cur[common])
        comparison = comparison.merge(
            drift[["feature", "psi", "psi_value_distribution", "psi_missingness", "monitoring_band"]],
            on="feature",
            how="left",
            validate="one_to_one",
        )
    except ValueError:
        comparison["psi"] = np.nan
        comparison["psi_value_distribution"] = np.nan
        comparison["psi_missingness"] = np.nan
        comparison["monitoring_band"] = "UNAVAILABLE"

    comparison = comparison.sort_values(
        ["absolute_missing_rate_change_pp", "psi"],
        ascending=[False, False],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    summary = {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "reference_feature_count": int(len(ref_columns)),
        "current_feature_count": int(len(cur_columns)),
        "shared_feature_count": int(len(common)),
        "missing_from_current": sorted(set(ref_columns) - set(cur_columns)),
        "unexpected_in_current": sorted(set(cur_columns) - set(ref_columns)),
        "dtype_mismatch_features": comparison.loc[~comparison["dtype_match"], "feature"].tolist(),
        "critical_missingness_features": comparison.loc[
            comparison["missingness_severity"] == "CRITICAL", "feature"
        ].tolist(),
        "high_missingness_features": comparison.loc[
            comparison["missingness_severity"] == "HIGH", "feature"
        ].tolist(),
        "important_note": (
            "A train/test missingness difference is a diagnostic, not proof of a bad join. "
            "Use source-table coverage below to distinguish source availability from "
            "feature aggregation or preprocessing differences."
        ),
    }
    return comparison, summary


def audit_source_joins(
    raw_dir: Path,
    reference_ids: pd.Series,
    current_ids: pd.Series,
) -> pd.DataFrame:
    """Measure source-table applicant coverage and parent-key join integrity."""
    mapping_cache: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []

    for spec in SOURCE_SPECS:
        table_path = raw_dir / spec["table"]
        base = {
            "source_table": spec["table"],
            "join_key": spec["key"],
            "mapping_table": spec["mapping_table"] or "direct SK_ID_CURR",
            "reference_applicants": int(len(reference_ids)),
            "current_applicants": int(len(current_ids)),
        }
        if not table_path.is_file():
            rows.append({**base, "status": "MISSING_SOURCE_FILE"})
            continue

        mapping = None
        mapping_duplicates = 0
        if spec["mapping_table"]:
            mapping_name = str(spec["mapping_table"])
            mapping_path = raw_dir / mapping_name
            if not mapping_path.is_file():
                rows.append({**base, "status": "MISSING_MAPPING_FILE"})
                continue
            if mapping_name not in mapping_cache:
                mapping_cache[mapping_name] = pd.read_csv(
                    mapping_path,
                    usecols=[spec["mapping_key"], ID_COLUMN],
                    low_memory=False,
                )
            mapping = mapping_cache[mapping_name]
            mapping_duplicates = int(mapping[spec["mapping_key"]].duplicated().sum())
            mapping = mapping.dropna(subset=[spec["mapping_key"], ID_COLUMN])
            mapping = mapping.drop_duplicates(subset=[spec["mapping_key"]], keep="first")
            key_to_applicant = mapping.set_index(spec["mapping_key"])[ID_COLUMN]

        source = pd.read_csv(
            table_path,
            usecols=[spec["key"]],
            low_memory=False,
        )
        source_key = source[spec["key"]]
        null_keys = int(source_key.isna().sum())

        if mapping is None:
            mapped_applicants = pd.to_numeric(source_key, errors="coerce")
            orphan_rows = int(mapped_applicants.isna().sum())
        else:
            mapped_applicants = source_key.map(key_to_applicant)
            orphan_rows = int((source_key.notna() & mapped_applicants.isna()).sum())

        counts = mapped_applicants.dropna().value_counts()
        covered_ids = set(counts.index.tolist())
        ref_id_set = set(reference_ids.tolist())
        cur_id_set = set(current_ids.tolist())
        ref_covered = int(len(ref_id_set & covered_ids))
        cur_covered = int(len(cur_id_set & covered_ids))
        ref_counts = counts.reindex(list(ref_id_set & covered_ids)).to_numpy(dtype=float)
        cur_counts = counts.reindex(list(cur_id_set & covered_ids)).to_numpy(dtype=float)

        rows.append({
            **base,
            "status": "OK",
            "source_rows": int(len(source)),
            "source_rows_with_null_join_key": null_keys,
            "source_rows_without_parent_mapping": orphan_rows,
            "mapping_duplicate_parent_keys": mapping_duplicates,
            "reference_covered_applicants": ref_covered,
            "reference_coverage_rate": ref_covered / len(ref_id_set) if ref_id_set else np.nan,
            "reference_mean_rows_when_covered": float(ref_counts.mean()) if len(ref_counts) else np.nan,
            "reference_median_rows_when_covered": float(np.median(ref_counts)) if len(ref_counts) else np.nan,
            "current_covered_applicants": cur_covered,
            "current_coverage_rate": cur_covered / len(cur_id_set) if cur_id_set else np.nan,
            "current_mean_rows_when_covered": float(cur_counts.mean()) if len(cur_counts) else np.nan,
            "current_median_rows_when_covered": float(np.median(cur_counts)) if len(cur_counts) else np.nan,
            "coverage_change_pp": (
                (cur_covered / len(cur_id_set) - ref_covered / len(ref_id_set)) * 100.0
                if ref_id_set and cur_id_set else np.nan
            ),
        })

    return pd.DataFrame(rows)


def run_audit(
    reference_path: Path,
    current_path: Path,
    raw_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:
    if not reference_path.is_file():
        raise FileNotFoundError(f"Reference enriched dataset not found: {reference_path}")
    if not current_path.is_file():
        raise FileNotFoundError(f"Current enriched dataset not found: {current_path}")

    reference = pd.read_csv(reference_path, low_memory=False)
    current = pd.read_csv(current_path, low_memory=False)
    reference_ids = _validate_ids(reference, "Reference enriched dataset")
    current_ids = _validate_ids(current, "Current enriched dataset")

    feature_report, feature_summary = compare_feature_frames(reference, current)
    source_report = audit_source_joins(raw_dir, reference_ids, current_ids)

    report_dir.mkdir(parents=True, exist_ok=True)
    feature_report.to_csv(report_dir / "data_coverage_feature_comparison.csv", index=False)
    source_report.to_csv(report_dir / "data_coverage_source_joins.csv", index=False)

    source_records = (
        source_report.astype(object)
        .where(pd.notna(source_report), None)
        .to_dict(orient="records")
    )
    summary = {
        **feature_summary,
        "reference_file": str(reference_path),
        "current_file": str(current_path),
        "raw_data_directory": str(raw_dir),
        "source_tables_available": int((source_report.get("status", pd.Series(dtype=str)) == "OK").sum()),
        "source_tables_missing_or_unavailable": int((source_report.get("status", pd.Series(dtype=str)) != "OK").sum()),
        "source_tables": source_records,
        "reports": [
            "reports/data_coverage_feature_comparison.csv",
            "reports/data_coverage_source_joins.csv",
            "reports/data_coverage_audit.json",
        ],
    }
    (report_dir / "data_coverage_audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit Home Credit source joins and enriched train/test feature coverage."
    )
    parser.add_argument("--reference", type=Path, default=REFERENCE_FILE)
    parser.add_argument("--current", type=Path, default=CURRENT_FILE)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()

    summary = run_audit(args.reference, args.current, args.raw_dir, args.report_dir)
    print(json.dumps(summary, indent=2, allow_nan=True))
    print(
        "\nInterpretation: compare source-table coverage with enriched-feature missingness. "
        "If source coverage is similar but a feature has a large gap, inspect the aggregation "
        "and preprocessing code. If source coverage itself differs, inspect cohort composition "
        "and source-table availability before changing joins."
    )


if __name__ == "__main__":
    main()
