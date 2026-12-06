# Local Run and Deployment Readiness

## Current run modes

**Portfolio Demo:** the Portfolio Demo page runs without Home Credit data, enriched applicant files, model binaries or local reports. It uses fictional inputs for affordability calculations and a clearly labelled illustrative stress test. It does not perform ML inference.

**Full local assessment:** the Applicant Assessment page requires local Home Credit enriched applicant data and a compatible model artifact. The dashboard prefers models/final_benchmark_calibrated.joblib and falls back to models/enriched_logistic_calibrated.joblib only when the advanced artifact is absent. When the advanced model is active, its local final_benchmark_metadata.json is used to align features in the recorded model order.

Private datasets, models, generated predictions and reports remain excluded from the public Git repository.

## Windows PowerShell setup

From the repository root:

~~~powershell
git pull origin main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
~~~

If PowerShell blocks activation for the current terminal only:

~~~powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
~~~

## Required local artifacts for full applicant assessment

The Portfolio Demo does not require these files. To use the full local applicant assessment, generate the enriched data and model artifacts using the project's data-processing and evaluation workflow. Keep raw data, enriched applicant-level rows, reports and model files on the local machine.

The advanced benchmark expects:

~~~text
data/processed/application_train_enriched.csv
~~~

## Run automated checks

~~~powershell
python -m compileall -q app.py src tests
python -m pytest -q
~~~

## Run advanced benchmark

~~~powershell
python -m src.evaluation.model_benchmark --cv-folds 5 --cv-sample-rows 100000
~~~

The default workflow creates development, validation and final-test partitions of approximately 70%, 15% and 15%. Cross-validation and model selection use development data only; the validation partition selects the F2 threshold; the final test partition is evaluated after selection.

For a larger cross-validation sample, use the command option --cv-sample-rows 0 to use all development rows. This can substantially increase runtime and memory use. The script refuses to overwrite existing final-test results unless --force-final-test is provided. Do not use that flag to repeatedly tune against the same final test set; reserve a new independent holdout for a new final performance claim.

## Run Streamlit

The Portfolio Demo can be opened immediately after installing dependencies. The local Applicant Assessment page requires the private artifacts described above.

~~~powershell
python -m streamlit run app.py
~~~

## Deployment readiness

Public hosting is not yet recommended as a one-click deployment because the dashboard expects local data and model artifacts that are not included in the repository. Before deploying publicly:

1. Decide which model artifacts are safe and necessary to host.
2. Keep raw applicant-level datasets and predictions private.
3. Add authentication and authorization if any applicant data or model inference is exposed.
4. Pin and test package versions and validate the target hosting environment.
5. Add monitoring, model-version tracking, rollback and operational controls.
6. Conduct external validation, privacy review, security review and appropriate legal/compliance review.

Do not upload the Home Credit raw tables, enriched applicant files, applicant-level prediction outputs, model binaries or secrets to the public repository. This prototype must not be used for autonomous lending decisions.
