# Paired Bootstrap Fairness Audit

## Purpose

The bootstrap audit compares the calibrated enriched Logistic Regression model
that includes CODE_GENDER with the experimental calibrated model retrained
without that feature.

It estimates uncertainty around:

- Differences in ROC-AUC, Average Precision, Brier score, Log Loss and overall
  calibration gap.
- Between-group disparity ranges for calibration gap, risk-flag rate, recall
  (true-positive rate) and false-positive rate.
- Gender, education and age groups.

This is a research diagnostic. It does not establish causality, legal compliance,
or fairness in a different population.

## Requirements

The following local files must already exist:

- data/processed/application_train_enriched.csv
- reports/enriched_logistic_calibrated_validation_predictions.csv
- models/enriched_logistic_no_gender_calibrated.joblib

The script recreates the same stratified 80/20 split using random state 42 and
checks that the original prediction IDs and labels match before proceeding.
The gender-excluded model is loaded and used for prediction; neither model is
retrained by this bootstrap script.

## Run

From the repository root with the project virtual environment active:

    python -m src.evaluation.bootstrap_fairness_audit

The default is 500 bootstrap replicates. For a more stable exploratory interval:

    python -m src.evaluation.bootstrap_fairness_audit --n-bootstrap 1000

An optional deterministic seed can be supplied:

    python -m src.evaluation.bootstrap_fairness_audit --n-bootstrap 1000 --seed 20261207

## Resampling design

Overall model metrics use a paired bootstrap stratified by the observed target
label. The same resampled applicants are used for both models, preserving the
paired comparison and the class counts.

Subgroup disparity metrics use paired resampling within each demographic-group
and target-label cell. This preserves each cell's sample size and observed
event count. The primary disparity ranges exclude groups with fewer than 200
validation applicants. Excluded groups are listed in the output for transparency.

Intervals are 95% percentile bootstrap intervals. Differences are calculated as:

    gender-excluded model - model including CODE_GENDER

For ROC-AUC and Average Precision, a positive difference favours the
gender-excluded model. For Brier score and Log Loss, a negative difference
favours it. For disparity gaps, a negative difference means the measured
between-group gap is smaller without CODE_GENDER.

A 95% interval containing zero means the bootstrap does not clearly distinguish
the difference from zero under this resampling design. It is not proof that the
models are equivalent.

## Output files

- reports/bootstrap_model_performance_ci.csv — paired confidence intervals
  for overall model-performance differences.
- reports/bootstrap_subgroup_disparity_ci.csv — paired confidence intervals
  for subgroup disparity-gap differences.
- reports/bootstrap_audit_metadata.json — split, seed, replicate count,
  resampling design and interpretation notes.

Generated applicant-level predictions are not written to these reports.

## Limitations

The intervals quantify resampling uncertainty conditional on one held-out
validation sample and the chosen model-training procedure. They do not account
for dataset shift, alternate samples, model-selection uncertainty, omitted
variables, proxy features, or all relevant fairness definitions. The result
must be interpreted alongside subgroup sample sizes and predictive performance.
