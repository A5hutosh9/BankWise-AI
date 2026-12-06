
from pathlib import Path
import pandas as pd


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# DATASET CONFIGURATION
# --------------------------------------------------

DATASETS = {
    "application_train": {
        "file": "application_train.csv",
        "required_columns": ["SK_ID_CURR", "TARGET"],
        "join_key": "SK_ID_CURR",
    },
    "application_test": {
        "file": "application_test.csv",
        "required_columns": ["SK_ID_CURR"],
        "join_key": "SK_ID_CURR",
    },
    "bureau": {
        "file": "bureau.csv",
        "required_columns": ["SK_ID_CURR", "SK_ID_BUREAU"],
        "join_key": "SK_ID_CURR",
    },
    "bureau_balance": {
        "file": "bureau_balance.csv",
        "required_columns": ["SK_ID_BUREAU"],
        "join_key": "SK_ID_BUREAU",
    },
    "previous_application": {
        "file": "previous_application.csv",
        "required_columns": ["SK_ID_CURR", "SK_ID_PREV"],
        "join_key": "SK_ID_CURR",
    },
    "POS_CASH_balance": {
        "file": "POS_CASH_balance.csv",
        "required_columns": ["SK_ID_CURR", "SK_ID_PREV"],
        "join_key": "SK_ID_CURR",
    },
    "installments_payments": {
        "file": "installments_payments.csv",
        "required_columns": ["SK_ID_CURR", "SK_ID_PREV"],
        "join_key": "SK_ID_CURR",
    },
    "credit_card_balance": {
        "file": "credit_card_balance.csv",
        "required_columns": ["SK_ID_CURR", "SK_ID_PREV"],
        "join_key": "SK_ID_CURR",
    },
    "sample_submission": {
        "file": "sample_submission.csv",
        "required_columns": ["SK_ID_CURR", "TARGET"],
        "join_key": "SK_ID_CURR",
    },
}


# --------------------------------------------------
# INSPECT DATASET SCHEMAS
# --------------------------------------------------

def inspect_datasets():

    schema_records = []

    print("\n" + "=" * 70)
    print("BANKWISE-AI: DATASET SCHEMA INSPECTION")
    print("=" * 70)

    for dataset_name, config in DATASETS.items():

        file_path = RAW_DIR / config["file"]

        print(f"\n{'-' * 70}")
        print(f"Dataset: {dataset_name}")
        print(f"File: {config['file']}")

        if not file_path.exists():
            print("STATUS: FILE NOT FOUND")
            continue

        try:
            # Read only the header to avoid loading large datasets.
            df = pd.read_csv(file_path, nrows=5)

            columns = list(df.columns)
            required_columns = config["required_columns"]

            missing_columns = [
                col for col in required_columns
                if col not in columns
            ]

            join_key = config["join_key"]
            join_key_status = (
                "PASS" if join_key in columns else "FAIL"
            )

            print(f"Number of columns: {len(columns)}")
            print(f"Join key: {join_key}")
            print(f"Join key validation: {join_key_status}")

            if missing_columns:
                print(f"Missing required columns: {missing_columns}")
                overall_status = "FAIL"
            else:
                print("Required column validation: PASS")
                overall_status = "PASS"

            print("\nColumns:")
            for column in columns:
                print(f"  - {column}")

            schema_records.append({
                "dataset": dataset_name,
                "file": config["file"],
                "number_of_columns": len(columns),
                "join_key": join_key,
                "join_key_status": join_key_status,
                "required_columns_status": overall_status,
                "columns": ", ".join(columns),
            })

        except Exception as error:
            print(f"ERROR: {error}")

            schema_records.append({
                "dataset": dataset_name,
                "file": config["file"],
                "number_of_columns": None,
                "join_key": config["join_key"],
                "join_key_status": "ERROR",
                "required_columns_status": "ERROR",
                "columns": str(error),
            })

    # Save schema inventory.
    schema_df = pd.DataFrame(schema_records)

    schema_path = REPORT_DIR / "schema_inventory.csv"
    schema_df.to_csv(schema_path, index=False)

    print("\n" + "=" * 70)
    print("SCHEMA INSPECTION COMPLETED")
    print("=" * 70)
    print(f"Schema report saved to: {schema_path}")

    return schema_df


# --------------------------------------------------
# INSPECT HOME CREDIT COLUMN DESCRIPTION
# --------------------------------------------------

def inspect_dictionary():

    dictionary_path = RAW_DIR / "HomeCredit_columns_description.csv"

    print("\n" + "=" * 70)
    print("HOME CREDIT COLUMN DESCRIPTION")
    print("=" * 70)

    if not dictionary_path.exists():
        print("Dictionary file not found.")
        return

    try:
        # Home Credit dictionary uses semicolon separation
        # and may contain Windows-1252 characters.
        dictionary = pd.read_csv(
            dictionary_path,
            sep=";",
            encoding="cp1252"
        )

    except UnicodeDecodeError:
        # Fallback encoding if cp1252 fails.
        dictionary = pd.read_csv(
            dictionary_path,
            sep=";",
            encoding="latin1"
        )

    print("\nDictionary shape:")
    print(dictionary.shape)

    print("\nDictionary columns:")
    print(dictionary.columns.tolist())

    print("\nFirst 10 dictionary records:")
    print(dictionary.head(10).to_string(index=False))

    output_path = REPORT_DIR / "column_dictionary.csv"

    dictionary.to_csv(output_path, index=False)

    print(f"\nDictionary report saved to: {output_path}")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    inspect_datasets()
    inspect_dictionary()

    print("\n" + "=" * 70)
    print("ALL SCHEMA INSPECTION TASKS FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
