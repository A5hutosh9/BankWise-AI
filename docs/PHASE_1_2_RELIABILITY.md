# Phase 1–2: Data Quality and Model Reliability

This work adds reproducible diagnostics for the current advanced LightGBM benchmark. The scripts are read-only with respect to raw datasets and trained model artifacts. Generated reports remain in the locally ignored \`reports/\` directory.

## Phase 1 — Data quality and feature coverage

### 1. Source-table and enrichment coverage audit

Run:

~~~powershell
python -m src.data.coverage_audit
~~~

The audit compares \`application_train_enriched.csv\` and \`application_test_enriched.csv\` and reports:

- shared, missing and unexpected feature columns;
- dtype mismatches and all-missing features;
- feature-level missingness changes and separated value/missingness PSI;
- applicant coverage through \`bureau\`, \`bureau_balance\`, \`previous_application\`, \`installments_payments\`, \`POS_CASH_balance\` and \`credit_card_balance\`;
- null join keys, unmatched parent keys and duplicate parent mapping keys.

It writes:

- \`reports/data_coverage_feature_comparison.csv\`
- \`reports/data_coverage_source_joins.csv\`
- \`reports/data_coverage_audit.json\`

A large feature missingness gap is not by itself proof of a faulty join. Compare it with the source-table coverage rows. Similar source coverage but dissimilar enriched feature missingness points toward aggregation or preprocessing differences. Dissimilar source coverage may reflect cohort composition or table availability and needs investigation before changing the pipeline.

### 2. Separate PSI diagnostics

Run:

~~~powershell
python -m src.evaluation.feature_drift
~~~

This produces \`reports/feature_drift_summary.csv\`, separating value-distribution PSI from missingness PSI. PSI bands are screening heuristics only; they are not evidence of model degradation or an automatic retraining trigger.

## Phase 2 — Model reliability and fairness

### 1. Validation threshold stability

Run:

~~~powershell
python -m src.evaluation.threshold_stability_audit --n-bootstrap 1000
~~~

This reconstructs the benchmark validation partition from the saved split seed, checks the source dataset fingerprint when available, loads the already-fitted development model, and bootstraps the F2-selected validation threshold. It does not score final-test rows, retrain the model, or change the active artifact.

Outputs:

- \`reports/validation_threshold_stability_summary.csv\`
- \`reports/validation_threshold_stability_bootstrap.csv\`
- \`reports/validation_threshold_stability_metadata.json\`

If the enriched data was changed or reordered, the fingerprint check stops the audit. Use the exact dataset used for the benchmark.

### 2. Final-holdout metric and subgroup uncertainty

Run:

~~~powershell
python -m src.evaluation.model_reliability_audit --n-bootstrap 1000
~~~

This reuses the saved final-test predictions and joins them back to the matching enriched source rows by applicant ID. It does not retrain, rescore applicants or reselect the threshold. It reports stratified bootstrap confidence intervals for ranking, probability-quality and fixed-threshold metrics, plus confidence intervals for subgroup max-minus-min calibration-gap, risk-flag-rate, recall and false-positive-rate differences.

Outputs:

- \`reports/final_benchmark_metric_confidence_intervals.csv\`
- \`reports/final_benchmark_fairness_confidence_intervals.csv\`
- \`reports/final_benchmark_reliability_audit_metadata.json\`

Intervals are conditional on the existing internal holdout. They do not establish external validity, causality, legal compliance or fairness in another population.

### 3. Development-only LightGBM tuning

Run:

~~~powershell
python -m src.evaluation.lightgbm_tuning_audit --n-iter 12 --cv-folds 3
~~~

This searches additional LightGBM parameter configurations using cross-validation on the development partition only. When the benchmark metadata contains a dataset fingerprint, the script verifies the exact ID/target row order before tuning and records the fingerprint in its output. It does not use the validation or final-test partitions, save a fitted model, replace the active model, or claim a new final benchmark.

Outputs:

- \`reports/lightgbm_tuning_cv_leaderboard.csv\`
- \`reports/lightgbm_tuning_metadata.json\`

Do not promote the best configuration based only on this development-CV result. It requires independent or temporal validation and a newly reserved untouched test cohort.

### 4. SHAP validation

The live SHAP builder now handles both linear and tree explainers without assuming that every model has a linear masker. TreeSHAP remains explicitly described as explaining the underlying tree estimator's pre-calibration positive-class probability—not the calibrated ensemble probability. SHAP values are model attributions, not causal explanations.

## Recommended local verification

Run:

~~~powershell
python -m compileall -q app.py src tests
python -m pytest -q
~~~

Then run the four audits above against your local Home Credit files and share the aggregate reports if you want the numerical findings reviewed. Do not upload raw Home Credit tables, enriched applicant-level records, model binaries, applicant-level predictions or secrets to GitHub.

## Completion boundary

The repository now contains the diagnostic workflows, reproducibility guards and tests. The numerical source-coverage findings, bootstrap intervals and tuning leaderboard can only be generated on the machine holding the private dataset and model artifact. Phase 1's underlying data issue should not be marked resolved until the source coverage report explains the bureau-feature gap. Phase 2 should not be marked externally validated until an independent or temporal cohort is evaluated.
