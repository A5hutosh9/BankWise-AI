
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")

DATASETS = [
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "installments_payments.csv",
    "credit_card_balance.csv",
    "sample_submission.csv",
]

def inspect_dataset(filename):
    path = RAW_DIR / filename

    if not path.exists():
        return {
            "Dataset": filename,
            "Status": "MISSING"
        }

    # Read only the headers first
    columns = pd.read_csv(path, nrows=0).columns.tolist()

    # Count rows in chunks without loading entire file
    row_count = 0

    for chunk in pd.read_csv(
        path,
        usecols=[columns[0]],
        chunksize=200_000
    ):
        row_count += len(chunk)

    return {
        "Dataset": filename,
        "Rows": row_count,
        "Columns": len(columns),
        "Size_MB": round(path.stat().st_size / (1024 ** 2), 2),
        "Status": "OK"
    }

def main():
    print("=" * 65)
    print("BANKWISE AI — COMPLETE DATASET INVENTORY")
    print("=" * 65)

    results = []

    for filename in DATASETS:
        print(f"\nInspecting {filename}...")
        results.append(inspect_dataset(filename))

    report = pd.DataFrame(results)

    print("\nFINAL DATASET INVENTORY")
    print(report.to_string(index=False))

    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    report.to_csv(
        output_dir / "dataset_inventory.csv",
        index=False
    )

    print("\nInventory saved to reports/dataset_inventory.csv")
    print("\nAUDIT COMPLETED")

if __name__ == "__main__":
    main()
