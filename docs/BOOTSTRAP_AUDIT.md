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
- Subgroup applicant counts and positive/negative outcome counts.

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

The default is 2,000 paired bootstrap replicates. A smaller quick check can be
run with:

    python -m src.evaluation.bootstrap_fairness_audit --n-bootstrap 500

An optional deterministic seed can be supplied:

    python -m src.evaluation.bootstrap_fairness_audit --n-bootstrap 2000 --seed 20261207

At least 100 replicates are required by the command-line validation; larger
replicate counts improve Monte Carlo stability but do not fix dataset or design
limitations.

## Resampling design

Overall model metrics use a paired bootstrap stratified by the observed target
label. The same resampled applicants are used for both models, preserving the
paired comparison and the class counts.

Subgroup disparity metrics use paired resampling within each demographic-group
and target-label cell. This preserves each cell's sample size and observed
event count. The primary disparity ranges exclude groups with fewer than 200
validation applicants. Excluded groups remain visible in the counts metadata.
The CSV includes applicant, positive-case, negative-case and inclusion counts
for every subgroup.

Differences are calculated as:

    gender-excluded model - model including CODE_GENDER

For ROC-AUC and Average Precision, a positive difference favours the
gender-excluded model. For Brier score and Log Loss, a negative difference
favours it. For disparity gaps, a negative difference means the measured
between-group gap is smaller without CODE_GENDER.

## Multiple comparisons

The audit calculates a two-sided empirical bootstrap p-value from centered
paired-bootstrap errors. This is an approximate bootstrap test, not an exact
randomization test.

Holm-Bonferroni adjusted p-values are then calculated separately for:

1. The family of five overall model-performance metrics.
2. The complete family of subgroup disparity comparisons across attributes,
   metrics and thresholds.

The output includes the raw bootstrap p-value, Holm-adjusted p-value and a
Holm significance flag at 0.05.

The 95% percentile confidence intervals are nominal and unadjusted for multiple
comparisons. They should not be interpreted as simultaneous family-wise
confidence intervals. Interpret the adjusted p-values alongside the interval,
effect size, subgroup counts and evaluation design.

A 95% interval containing zero means the paired bootstrap interval does not
clearly distinguish the observed difference from zero. It is not proof that
the models are equivalent.

## Output files

- reports/bootstrap_model_performance_ci.csv — paired confidence intervals,
  empirical bootstrap p-values and Holm-adjusted results for overall metrics.
- reports/bootstrap_subgroup_disparity_ci.csv — paired confidence intervals,
  empirical bootstrap p-values, Holm-adjusted results and subgroup counts.
- reports/bootstrap_audit_metadata.json — split, seed, replicate count,
  correction families, resampling design and interpretation notes.

Generated applicant-level predictions are not written to these reports.

## Limitations

The intervals quantify resampling uncertainty conditional on one held-out
validation sample and the chosen model-training procedure. They do not account
for dataset shift, alternate samples, model-selection uncertainty, omitted
variables, proxy features, or all relevant fairness definitions. The result
must be interpreted alongside subgroup sample sizes and predictive performance.
