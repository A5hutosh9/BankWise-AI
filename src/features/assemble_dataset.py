
from pathlib import Path
import gc
import pandas as pd


# ============================================================
# BANKWISE-AI: ASSEMBLE THE ENRICHED APPLICANT DATASETS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

ID_COLUMN = "SK_ID_CURR"
TARGET_COLUMN = "TARGET"

HISTORY_FILE = PROCESSED_DIR / "historical_credit_features.csv"


# ============================================================
# VALIDATION
# ============================================================

def validate_unique_ids(df, dataset_name):

    if ID_COLUMN not in df.columns:
        raise ValueError(
            f"{ID_COLUMN} is missing from {dataset_name}"
        )

    duplicates = df[ID_COLUMN].duplicated().sum()

    if duplicates:
        raise ValueError(
            f"{dataset_name} contains {duplicates:,} duplicate applicant IDs."
        )

    print(f"{dataset_name}: unique applicant IDs PASS")


# ============================================================
# JOIN APPLICATION DATA WITH HISTORICAL FEATURES
# ============================================================

def assemble_dataset(
    application_file,
    output_file,
    historical_features
):

    input_path = RAW_DIR / application_file
    output_path = PROCESSED_DIR / output_file

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    print("\n" + "=" * 65)
    print(f"ASSEMBLING: {application_file}")
    print("=" * 65)

    # Keep applicant ID compact in memory.
    dtypes = {ID_COLUMN: "int32"}

    if application_file == "application_train.csv":
        dtypes[TARGET_COLUMN] = "int8"

    application = pd.read_csv(
        input_path,
        dtype=dtypes
    )

    print(f"Application dataset shape: {application.shape}")

    validate_unique_ids(application, application_file)

    # Ensure historical features have not duplicated any IDs.
    validate_unique_ids(
        historical_features,
        "Historical credit features"
    )

    # Prevent accidental overwriting of application columns.
    overlapping_columns = (
        set(application.columns)
        & set(historical_features.columns)
    ) - {ID_COLUMN}

    if overlapping_columns:
        raise ValueError(
            "Overlapping feature columns found: "
            f"{sorted(overlapping_columns)}"
        )

    # One-to-one left join preserves every application record.
    enriched = application.merge(
        historical_features,
        on=ID_COLUMN,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    matched = int((enriched["_merge"] == "both").sum())
    unmatched = int((enriched["_merge"] == "left_only").sum())

    total = len(enriched)

    match_percentage = (
        matched / total * 100
        if total else 0
    )

    enriched.drop(columns=["_merge"], inplace=True)

    print("\nJoin validation:")
    print(f"Total applicants: {total:,}")
    print(f"Matched applicants: {matched:,}")
    print(f"Unmatched applicants: {unmatched:,}")
    print(f"Historical feature match: {match_percentage:.2f}%")

    # Confirm that the left join preserved every applicant.
    if len(enriched) != len(application):
        raise RuntimeError(
            "Join changed the number of application records."
        )

    if enriched[ID_COLUMN].duplicated().any():
        raise RuntimeError(
            "Duplicate applicant IDs found after joining."
        )

    enriched.to_csv(
        output_path,
        index=False
    )

    print("\nOutput saved successfully:")
    print(output_path)
    print(f"Final shape: {enriched.shape}")
    print(f"Total columns: {len(enriched.columns)}")

    report = {
        "application_file": application_file,
        "output_file": output_file,
        "applicants": total,
        "matched_applicants": matched,
        "unmatched_applicants": unmatched,
        "historical_match_percentage": round(
            match_percentage, 2
        ),
        "final_rows": len(enriched),
        "final_columns": len(enriched.columns),
    }

    del application, enriched
    gc.collect()

    return report


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BANKWISE-AI")
    print("APPLICANT DATASET ASSEMBLY")
    print("=" * 65)

    if not HISTORY_FILE.exists():
        raise FileNotFoundError(
            f"Historical feature file not found: {HISTORY_FILE}"
        )

    print("\nLoading historical credit features...")

    historical_features = pd.read_csv(
        HISTORY_FILE,
        dtype={ID_COLUMN: "int32"}
    )

    print(
        f"Historical features shape: "
        f"{historical_features.shape}"
    )

    validate_unique_ids(
        historical_features,
        "Historical credit features"
    )

    reports = []

    # Assemble training data.
    reports.append(
        assemble_dataset(
            application_file="application_train.csv",
            output_file="application_train_enriched.csv",
            historical_features=historical_features
        )
    )

    # Assemble competition/test data.
    reports.append(
        assemble_dataset(
            application_file="application_test.csv",
            output_file="application_test_enriched.csv",
            historical_features=historical_features
        )
    )

    # Save join validation report.
    report_path = REPORT_DIR / "feature_join_report.csv"

    pd.DataFrame(reports).to_csv(
        report_path,
        index=False
    )

    del historical_features
    gc.collect()

    print("\n" + "=" * 65)
    print("DATASET ASSEMBLY COMPLETED")
    print("=" * 65)

    print(f"Join report: {report_path}")

    print("\nGenerated datasets:")
    print(
        PROCESSED_DIR / "application_train_enriched.csv"
    )
    print(
        PROCESSED_DIR / "application_test_enriched.csv"
    )


if __name__ == "__main__":
    main()
