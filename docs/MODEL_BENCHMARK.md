# Advanced Model Benchmark

## Objective

Compare Logistic Regression, Random Forest, Extra Trees, classic Gradient Boosting and LightGBM using a consistent preprocessing pipeline and an explicit separation between model selection, threshold selection and final evaluation.

This is an educational credit-risk experiment. The target is the Home Credit dataset's recorded payment-difficulty outcome, not bank loan approval.

## Data split

The script src/evaluation/model_benchmark.py creates a stratified split:

- 70% development partition.
- 15% validation partition.
- 15% final test partition.

The development partition is used for candidate cross-validation and fitting the selected calibrated model. The validation partition selects a threshold by maximizing F2. The final test partition is evaluated only after the model and threshold have been selected.

The script stores the fixed random seed and row counts in reports/final_benchmark_metadata.json. It refuses to overwrite existing final-test results unless --force-final-test is explicitly passed. Reusing a holdout for repeated model tuning invalidates its role as an untouched final evaluation.

## Candidate models

All candidates use training-fold-fitted imputation and one-hot encoding:

- Logistic Regression: scaled numeric features and one-hot categorical features.
- Random Forest: class-weighted ensemble of bounded-depth trees.
- Extra Trees: randomized tree ensemble with bounded depth and minimum leaf size.
- Gradient Boosting: shallow boosted trees with subsampling.
- LightGBM: regularized leaf-wise gradient-boosted trees with row and feature subsampling.

Candidate configurations are fixed in the script. The benchmark is not an exhaustive hyperparameter search. Average Precision is the primary ranking metric because the recorded positive outcome is relatively uncommon; ROC-AUC is a secondary ranking diagnostic and tie-breaker. Cross-validation also records uncalibrated Brier score and log loss; neither is a comparison of final calibrated probability quality. The selected candidate is calibrated separately before validation threshold selection and final-test evaluation.

The Logistic Regression SAGA solver uses max_iter=2000. Check the terminal output for convergence warnings; if they remain, do not treat the candidate ranking as final without further solver investigation. LightGBM is an additional candidate, not a guaranteed improvement; the selected estimator remains data-dependent.

For runtime control, the default five-fold CV uses a stratified sample of up to 100,000 development rows. Set --cv-sample-rows 0 to use all development rows, with higher memory and runtime requirements. After selecting a candidate, the script trains the calibrated selected pipeline on the full development partition.

## Calibration and operating threshold

The selected candidate is wrapped in sigmoid probability calibration using stratified folds within the development partition. The validation partition is used to select an F2-maximizing threshold. That threshold is then fixed for the final-test classification metrics.

This threshold is an experimental operating point, not an approved lending cutoff. F2 weights recall more than precision; other operating objectives may lead to a different threshold and should be defined before a new evaluation.

## Final-test metrics

The final test report includes:

- ROC-AUC and Average Precision.
- Brier Score and Log Loss for the calibrated selected model.
- Mean predicted probability and calibration gap.
- Accuracy, balanced accuracy, precision, recall, F2 and risk-flag rate at the selected threshold.
- Confusion-matrix counts.
- Equal-frequency 10-bin calibration diagnostics, expected calibration error (ECE), maximum bin gap and Wilson intervals for observed bin rates.
- Precision, recall capture and lift at the top 5%, 10% and 20% of the ranked population.
- Gender, education and age subgroup metrics and max-minus-min disparity summaries, with groups under 200 applicants excluded from primary disparity ranges but retained in the detailed group report.

The final holdout reports are diagnostic and do not certify fairness or generalization to another population.

## Run

From the repository root with the virtual environment active:

~~~powershell
python -m src.evaluation.model_benchmark --cv-folds 5 --cv-sample-rows 100000 --seed 20261207 --force-final-test
~~~

Use --cv-sample-rows 0 to use all development rows. The command above intentionally uses a new split seed because the previous seed-42 holdout has already been inspected. --force-final-test overwrites the local final benchmark reports and model artifact; preserve copies first if you need the previous run. Do not tune further against the newly reported final holdout. A genuinely external or temporal dataset is still required for external validation.

## Outputs

Local outputs (excluded from Git):

- reports/benchmark_cv_leaderboard.csv
- reports/benchmark_validation_threshold_curve.csv
- reports/benchmark_validation_predictions.csv (local validation labels, probabilities and selected-threshold flags; git-ignored)
- reports/benchmark_validation_calibration_bins.csv
- reports/final_benchmark_calibration_bins.csv
- reports/final_benchmark_metrics.json
- reports/final_benchmark_metadata.json
- reports/final_benchmark_group_metrics.csv
- reports/final_benchmark_fairness_summary.csv
- reports/final_benchmark_test_predictions.csv
- models/final_benchmark_calibrated.joblib

## Limitations

- The benchmark evaluates one historical dataset and one fixed split.
- CV is performed on a stratified development sample by default, not on the final holdout.
- The selected model is not guaranteed to be best under different metrics, populations or time periods.
- The final model is trained on the development partition; the validation partition is reserved for threshold selection. The run metadata includes an ordered ID/target fingerprint so later local audits can reject a changed or reordered source dataset.
- The benchmark saves validation predictions locally to enable threshold-stability resampling without touching final-test rows.
- Fairness measures can conflict. Report calibration and classification disparities separately.
- External or temporal validation is required before any real-world use.
