# Raw dataset location

Place the downloaded Home Credit file here:

```text
data/raw/application_train.csv
```

The raw CSV is intentionally excluded from Git. Do not commit downloaded
datasets, applicant-level records, or private financial information. Check
the dataset provider's terms before redistributing any source data.

Run the initial audit from the repository root:

```bash
python -m src.data.audit_dataset --input data/raw/application_train.csv
```
