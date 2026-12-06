"""Audit the Home Credit application training CSV before model training.

Run from the repository root:
    python -m src.data.audit_dataset --input data/raw/application_train.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TARGET_COLUMN = "TARGET"
ID_COLUMN = "SK_ID_CURR"


def build_profile(data: pd.DataFrame) -> dict:
    """Return a compact, JSON-serialisable data-quality profile."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Required target column '{TARGET_COLUMN}' was not found.")

    target = data[TARGET_COLUMN]
    target_counts = target.value_counts(dropna=False).to_dict()
    missing = data.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0].head(25)

    numeric_columns = data.select_dtypes(include="number").columns.tolist()
    categorical_columns = data.select_dtypes(exclude="number").columns.tolist()

    profile = {
        "rows": int(len(data)),
        "columns": int(data.shape[1]),
        "target_column": TARGET_COLUMN,
        "target_counts": {str(key): int(value) for key, value in target_counts.items()},
        "target_percentages": {
            str(key): round(float(value / len(data) * 100), 3)
            for key, value in target_counts.items()
        },
        "duplicate_ids": (
            int(data[ID_COLUMN].duplicated().sum()) if ID_COLUMN in data.columns else None
        ),
        "numeric_feature_count": len(numeric_columns),
        "categorical_feature_count": len(categorical_columns),
        "columns_with_missing_values": int(data.isna().any().sum()),
        "columns_without_missing_values": int((~data.isna().any()).sum()),
        "top_missing_columns": [
            {
                "column": str(column),
                "missing_count": int(count),
                "missing_percent": round(float(count / len(data) * 100), 3),
            }
            for column, count in missing.items()
        ],
    }

    if "DAYS_EMPLOYED" in data.columns:
        employed = pd.to_numeric(data["DAYS_EMPLOYED"], errors="coerce")
        profile["days_employed_sentinel_count"] = int((employed == 365243).sum())

    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a data-quality profile.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/application_train.csv"),
        help="Path to application_train.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/data_profile.json"),
        help="Where to save the JSON profile",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {args.input}. Place application_train.csv in data/raw/."
        )

    data = pd.read_csv(args.input, low_memory=False)
    profile = build_profile(data)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2), encoding="utf-8")

    print(json.dumps(profile, indent=2))
    print(f"\nProfile saved to: {args.output}")


if __name__ == "__main__":
    main()
