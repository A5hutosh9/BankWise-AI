# Local Run and Deployment Readiness

## Current recommended run mode

BankWise-AI currently depends on local Home Credit data, locally generated enriched feature tables, calibrated model files, SHAP outputs and evaluation reports. Those items are deliberately excluded from the public Git repository. Therefore, the supported run mode is local development on the machine that holds the data and model artifacts.

## Windows PowerShell setup

From the repository root:

\`\`\`powershell
git pull origin main
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
\`\`\`

If PowerShell blocks activation for the current terminal only:

\`\`\`powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
\`\`\`

## Required local artifacts

Before running the dashboard or advanced benchmark, generate the enriched data, calibrated baseline model and associated validation artifacts using the project's existing data-processing and evaluation workflow. Keep all raw data, enriched applicant-level rows, generated reports and model files on the local machine.

The advanced benchmark expects:

\`\`\`text
data/processed/application_train_enriched.csv
\`\`\`

## Run advanced benchmark

\`\`\`powershell
python -m src.evaluation.model_benchmark --cv-folds 5 --cv-sample-rows 100000
\`\`\`

For a larger cross-validation sample, use \`--cv-sample-rows 0\` to use all development rows. This can substantially increase runtime and memory use.

## Run Streamlit

\`\`\`powershell
python -m streamlit run app.py
\`\`\`

## Deployment readiness

Public hosting is not yet recommended as a one-click deployment because the dashboard expects local data and model artifacts that are not included in the repository. Before deploying publicly:

1. Decide which model artifacts are safe and necessary to host.
2. Keep raw applicant-level datasets and predictions private.
3. Add authentication and authorization if any applicant data or model inference is exposed.
4. Pin and test package versions and validate the target hosting environment.
5. Add monitoring, model-version tracking, rollback and operational controls.
6. Conduct external validation, privacy review, security review and appropriate legal/compliance review.

Do not upload the Home Credit raw tables, enriched applicant files, applicant-level prediction outputs, model binaries or secrets to the public repository. This prototype must not be used for autonomous lending decisions.
