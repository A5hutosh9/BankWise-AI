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
python -m src.evaluation.model_benchmark --cv-folds 5 --cv-sample-rows 100000 --seed 20261207 --force-final-test
~~~

The default workflow creates development, validation and final-test partitions of approximately 70%, 15% and 15%. Cross-validation and model selection use development data only; the validation partition selects the F2 threshold; the final test partition is evaluated after selection.

For a larger cross-validation sample, use the command option --cv-sample-rows 0 to use all development rows. This can substantially increase runtime and memory use. The command above uses a new split seed because the previous seed-42 holdout has already been inspected. The --force-final-test flag overwrites local benchmark reports and the calibrated model artifact; preserve copies first when you need the prior run. Do not tune against the newly produced final-test results. External or temporal validation is still required before making broader performance claims.

The expanded benchmark compares Logistic Regression, Random Forest, Extra Trees, classic Gradient Boosting and LightGBM. Average Precision is the primary selection metric; ROC-AUC is a secondary metric and tie-breaker. It also writes calibration-bin reports, expected calibration error, maximum calibration gap and ranking precision/recall-capture/lift at the top 5%, 10% and 20%.

Install the added dependencies through requirements.txt. For your local Python 3.13 environment, the project includes LightGBM and SHAP compatibility constraints and CI now tests Python 3.13 as well as 3.11 and 3.12.

## Run offline feature drift monitoring

~~~powershell
python -m src.evaluation.feature_drift
~~~

The script compares local enriched training and test feature distributions, excludes ID and target columns, and writes reports/feature_drift_summary.csv. It reports total PSI as well as separate value-distribution PSI and missingness PSI, plus missing-rate movement. This separation matters: a large total PSI can be driven mainly by changes in missingness rather than movement in the observed feature values. The report contains only aggregate feature statistics and stays local. PSI bands are screening heuristics, not evidence of model degradation or an automatic retraining trigger.

The first seed-20261207 drift run showed several bureau-derived features with large missingness differences between the enriched training and test tables (some over 50 percentage points). Treat these as a data-coverage or feature-pipeline investigation item first. Confirm that the same source tables, join keys, aggregation rules, row coverage and column definitions were applied to both train and test before interpreting them as population drift.

## Run Phase 1–2 data and model reliability audits

See [Phase 1–2: Data Quality and Model Reliability](PHASE_1_2_RELIABILITY.md) for the full interpretation guidance. From the repository root:

~~~powershell
python -m src.data.coverage_audit
python -m src.evaluation.feature_drift
python -m src.evaluation.threshold_stability_audit --n-bootstrap 1000
python -m src.evaluation.model_reliability_audit --n-bootstrap 1000
python -m src.evaluation.lightgbm_tuning_audit --n-iter 12 --cv-folds 3
~~~

The threshold audit needs the local advanced model artifact plus the exact enriched dataset used for the benchmark. The holdout reliability audit needs the saved final-test predictions and matching enriched source rows. The tuning audit uses development data only and never promotes or overwrites the active model. These tools create aggregate reports locally under `reports/`.

## Run Streamlit

The Portfolio Demo can be opened immediately after installing dependencies. The local Applicant Assessment page requires the private artifacts described above.

~~~powershell
python -m streamlit run app.py
~~~

## Deployment readiness

The public Portfolio Demo, aggregate benchmark summary and aggregate fairness table are data-independent and can be hosted as a portfolio showcase. The Applicant Assessment and live SHAP workflows remain local-only unless a compatible model artifact, enriched applicant data and a privacy/security design are supplied.

Before exposing live inference publicly:

1. Decide which model artifacts are safe and necessary to host; do not assume a serialized model is automatically safe to expose.
2. Keep raw applicant-level datasets and individual predictions private.
3. Add authentication, authorization, rate limiting and input validation for any live applicant-data workflow.
4. Pin and test package versions and validate the target hosting environment.
5. Add monitoring, model-version tracking, rollback and operational controls.
6. Conduct external validation, privacy review, security review and appropriate legal/compliance review.

Do not upload the Home Credit raw tables, enriched applicant files, applicant-level prediction outputs, private model artifacts or secrets to the public repository. This prototype must not be used for autonomous lending decisions.
