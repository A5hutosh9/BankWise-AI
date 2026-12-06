
from pathlib import Path
import gc
import pandas as pd


# ============================================================
# BANKWISE-AI: HISTORICAL CREDIT FEATURE ENGINEERING
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 250_000
CUSTOMER_ID = "SK_ID_CURR"


# ============================================================
# DATASET CONFIGURATION
# Only selected numerical columns are processed.
# This reduces memory usage and processing time.
# ============================================================

DATASETS = {
    "bureau": {
        "file": "bureau.csv",
        "columns": [
            "DAYS_CREDIT",
            "CREDIT_DAY_OVERDUE",
            "DAYS_CREDIT_ENDDATE",
            "DAYS_ENDDATE_FACT",
            "AMT_CREDIT_MAX_OVERDUE",
            "CNT_CREDIT_PROLONG",
            "AMT_CREDIT_SUM",
            "AMT_CREDIT_SUM_DEBT",
            "AMT_CREDIT_SUM_LIMIT",
            "AMT_CREDIT_SUM_OVERDUE",
            "DAYS_CREDIT_UPDATE",
            "AMT_ANNUITY",
        ],
    },

    "previous_application": {
        "file": "previous_application.csv",
        "columns": [
            "AMT_ANNUITY",
            "AMT_APPLICATION",
            "AMT_CREDIT",
            "AMT_DOWN_PAYMENT",
            "AMT_GOODS_PRICE",
            "RATE_DOWN_PAYMENT",
            "RATE_INTEREST_PRIMARY",
            "RATE_INTEREST_PRIVILEGED",
            "DAYS_DECISION",
            "CNT_PAYMENT",
        ],
    },

    "POS_CASH_balance": {
        "file": "POS_CASH_balance.csv",
        "columns": [
            "MONTHS_BALANCE",
            "CNT_INSTALMENT",
            "CNT_INSTALMENT_FUTURE",
            "SK_DPD",
            "SK_DPD_DEF",
        ],
    },

    "installments_payments": {
        "file": "installments_payments.csv",
        "columns": [
            "NUM_INSTALMENT_VERSION",
            "NUM_INSTALMENT_NUMBER",
            "DAYS_INSTALMENT",
            "DAYS_ENTRY_PAYMENT",
            "AMT_INSTALMENT",
            "AMT_PAYMENT",
        ],
    },

    "credit_card_balance": {
        "file": "credit_card_balance.csv",
        "columns": [
            "MONTHS_BALANCE",
            "AMT_BALANCE",
            "AMT_CREDIT_LIMIT_ACTUAL",
            "AMT_DRAWINGS_ATM_CURRENT",
            "AMT_DRAWINGS_CURRENT",
            "AMT_DRAWINGS_OTHER_CURRENT",
            "AMT_DRAWINGS_POS_CURRENT",
            "AMT_INST_MIN_REGULARITY",
            "AMT_PAYMENT_CURRENT",
            "AMT_PAYMENT_TOTAL_CURRENT",
            "AMT_RECEIVABLE_PRINCIPAL",
            "AMT_RECIVABLE",
            "AMT_TOTAL_RECEIVABLE",
            "CNT_DRAWINGS_ATM_CURRENT",
            "CNT_DRAWINGS_CURRENT",
            "CNT_DRAWINGS_OTHER_CURRENT",
            "CNT_DRAWINGS_POS_CURRENT",
            "CNT_INSTALMENT_MATURE_CUM",
            "SK_DPD",
            "SK_DPD_DEF",
        ],
    },

    "bureau_balance": {
        "file": "bureau_balance.csv",
        "columns": [
            "MONTHS_BALANCE",
        ],
    },
}


# ============================================================
# INCREMENTAL AGGREGATION
# Combines chunk-level statistics without storing all rows.
# ============================================================

def aggregate_chunk(df, numeric_columns):

    df = df.copy()

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    grouped = df.groupby(CUSTOMER_ID)[numeric_columns].agg(
        ["sum", "count", "min", "max"]
    )

    grouped.columns = [
        f"{column}__{stat}"
        for column, stat in grouped.columns
    ]

    return grouped.reset_index()


def combine_aggregates(current, new):

    if current is None:
        return new

    combined = pd.concat(
        [current, new],
        ignore_index=True
    )

    aggregation_rules = {}

    for column in combined.columns:

        if column == CUSTOMER_ID:
            continue

        if column.endswith("__sum"):
            aggregation_rules[column] = "sum"

        elif column.endswith("__count"):
            aggregation_rules[column] = "sum"

        elif column.endswith("__min"):
            aggregation_rules[column] = "min"

        elif column.endswith("__max"):
            aggregation_rules[column] = "max"

    result = combined.groupby(
        CUSTOMER_ID,
        as_index=False
    ).agg(aggregation_rules)

    return result


# ============================================================
# PROCESS ONE DATASET
# ============================================================

def process_dataset(dataset_name, config):

    file_path = RAW_DIR / config["file"]

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    print("\n" + "=" * 65)
    print(f"PROCESSING: {dataset_name}")
    print("=" * 65)

    # Read only the CSV header first.
    header = pd.read_csv(file_path, nrows=0)

    available_columns = set(header.columns)

    if CUSTOMER_ID not in available_columns:
        raise ValueError(
            f"{CUSTOMER_ID} missing from {config['file']}"
        )

    numeric_columns = [
        column
        for column in config["columns"]
        if column in available_columns
    ]

    if not numeric_columns:
        raise ValueError(
            f"No selected numerical columns found in {config['file']}"
        )

    use_columns = [CUSTOMER_ID] + numeric_columns

    print(f"Selected features: {len(numeric_columns)}")
    print(f"Chunk size: {CHUNK_SIZE:,}")

    aggregate_result = None
    chunk_number = 0

    reader = pd.read_csv(
        file_path,
        usecols=use_columns,
        chunksize=CHUNK_SIZE,
        low_memory=True
    )

    for chunk in reader:

        chunk_number += 1

        chunk = chunk.dropna(subset=[CUSTOMER_ID])

        if chunk.empty:
            continue

        # Remove invalid customer IDs.
        chunk[CUSTOMER_ID] = pd.to_numeric(
            chunk[CUSTOMER_ID],
            errors="coerce"
        )

        chunk = chunk.dropna(subset=[CUSTOMER_ID])

        if chunk.empty:
            continue

        partial = aggregate_chunk(
            chunk,
            numeric_columns
        )

        aggregate_result = combine_aggregates(
            aggregate_result,
            partial
        )

        print(
            f"Processed chunk {chunk_number} | "
            f"Applicants aggregated: {len(aggregate_result):,}"
        )

        del chunk, partial
        gc.collect()

    if aggregate_result is None:
        raise RuntimeError(
            f"No usable records found in {dataset_name}"
        )

    # Convert sum/count into mean.
    for column in numeric_columns:

        sum_column = f"{column}__sum"
        count_column = f"{column}__count"
        mean_column = f"{column}__mean"

        aggregate_result[mean_column] = (
            aggregate_result[sum_column]
            / aggregate_result[count_column].replace(0, pd.NA)
        )

    # Prefix all features to avoid column-name collisions.
    rename_columns = {
        column: f"{dataset_name}__{column}"
        for column in aggregate_result.columns
        if column != CUSTOMER_ID
    }

    aggregate_result = aggregate_result.rename(
        columns=rename_columns
    )

    output_path = (
        PROCESSED_DIR / f"{dataset_name}_features.csv"
    )

    aggregate_result.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")
    print(f"Applicant records: {len(aggregate_result):,}")
    print(f"Generated features: {len(aggregate_result.columns) - 1}")

    del aggregate_result
    gc.collect()


# ============================================================
# SPECIAL PROCESSING FOR BUREAU BALANCE
# bureau_balance has SK_ID_BUREAU instead of SK_ID_CURR.
# We map each bureau record to its customer using bureau.csv.
# ============================================================

def process_bureau_balance():

    print("\n" + "=" * 65)
    print("PROCESSING: bureau_balance")
    print("=" * 65)

    balance_path = RAW_DIR / "bureau_balance.csv"
    bureau_path = RAW_DIR / "bureau.csv"

    if not balance_path.exists() or not bureau_path.exists():
        raise FileNotFoundError(
            "bureau.csv or bureau_balance.csv is missing."
        )

    # Load only the two mapping columns.
    bureau_mapping = pd.read_csv(
        bureau_path,
        usecols=["SK_ID_BUREAU", "SK_ID_CURR"]
    )

    bureau_mapping = bureau_mapping.drop_duplicates(
        subset=["SK_ID_BUREAU"]
    )

    print(
        f"Bureau-to-customer mapping loaded: "
        f"{len(bureau_mapping):,} records"
    )

    aggregate_result = None
    chunk_number = 0

    reader = pd.read_csv(
        balance_path,
        usecols=["SK_ID_BUREAU", "MONTHS_BALANCE"],
        chunksize=CHUNK_SIZE,
        low_memory=True
    )

    for chunk in reader:

        chunk_number += 1

        # Attach customer IDs to bureau balance records.
        chunk = chunk.merge(
            bureau_mapping,
            on="SK_ID_BUREAU",
            how="inner"
        )

        if chunk.empty:
            continue

        partial = aggregate_chunk(
            chunk,
            ["MONTHS_BALANCE"]
        )

        aggregate_result = combine_aggregates(
            aggregate_result,
            partial
        )

        print(
            f"Processed chunk {chunk_number} | "
            f"Applicants aggregated: {len(aggregate_result):,}"
        )

        del chunk, partial
        gc.collect()

    del bureau_mapping
    gc.collect()

    if aggregate_result is None:
        raise RuntimeError(
            "No usable bureau_balance records found."
        )

    sum_column = "MONTHS_BALANCE__sum"
    count_column = "MONTHS_BALANCE__count"

    aggregate_result["MONTHS_BALANCE__mean"] = (
        aggregate_result[sum_column]
        / aggregate_result[count_column].replace(0, pd.NA)
    )

    aggregate_result = aggregate_result.rename(
        columns={
            column: f"bureau_balance__{column}"
            for column in aggregate_result.columns
            if column != CUSTOMER_ID
        }
    )

    output_path = (
        PROCESSED_DIR / "bureau_balance_features.csv"
    )

    aggregate_result.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")
    print(f"Applicant records: {len(aggregate_result):,}")

    del aggregate_result
    gc.collect()


# ============================================================
# COMBINE ALL FEATURE TABLES
# ============================================================

def combine_all_features():

    print("\n" + "=" * 65)
    print("COMBINING ALL HISTORICAL FEATURES")
    print("=" * 65)

    feature_files = sorted(
        PROCESSED_DIR.glob("*_features.csv")
    )

    if not feature_files:
        raise FileNotFoundError(
            "No feature files found. Run feature processing first."
        )

    combined = None

    for file_path in feature_files:

        print(f"Loading: {file_path.name}")

        features = pd.read_csv(file_path)

        if CUSTOMER_ID not in features.columns:
            raise ValueError(
                f"Missing {CUSTOMER_ID} in {file_path.name}"
            )

        if features[CUSTOMER_ID].duplicated().any():
            raise ValueError(
                f"Duplicate customer IDs in {file_path.name}"
            )

        if combined is None:
            combined = features
        else:
            combined = combined.merge(
                features,
                on=CUSTOMER_ID,
                how="outer",
                validate="one_to_one"
            )

        del features
        gc.collect()

    output_path = (
        PROCESSED_DIR / "historical_credit_features.csv"
    )

    combined.to_csv(
        output_path,
        index=False
    )

    print("\nFEATURE ENGINEERING COMPLETED")
    print(f"Final shape: {combined.shape}")
    print(f"Saved: {output_path}")

    print("\nSample feature columns:")
    for column in combined.columns[:20]:
        print(f"  {column}")

    del combined
    gc.collect()


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("BANKWISE-AI")
    print("HISTORICAL CREDIT FEATURE ENGINEERING")
    print("=" * 65)

    # Process bureau and previous loan information.
    for dataset_name in [
        "bureau",
        "previous_application",
        "POS_CASH_balance",
        "installments_payments",
        "credit_card_balance",
    ]:

        process_dataset(
            dataset_name,
            DATASETS[dataset_name]
        )

    # Process bureau monthly balance separately.
    process_bureau_balance()

    # Combine the resulting feature tables.
    combine_all_features()

    print("\nALL TASKS FINISHED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
