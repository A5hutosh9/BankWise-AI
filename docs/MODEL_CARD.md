# BankWise-AI Model Card

**Model:** Calibrated LightGBM (expanded five-candidate benchmark)  
**Version:** Local benchmark run, seed 20261207  
**Project type:** Educational and portfolio decision-support prototype  
**Status:** Research use only; not approved for lending decisions

## Intended use

BankWise estimates the Home Credit dataset's recorded payment-difficulty outcome for model evaluation and educational exploration. It demonstrates how risk estimates can be paired with model explanations, affordability calculations, subgroup diagnostics and a human-review workflow.

It is not a credit bureau score, loan-approval predictor, production underwriting service or substitute for a lender's validated policies and checks.

## Data and target

- Dataset: Home Credit Default Risk, a historical multi-table lending dataset.
- Training target: TARGET, the recorded payment-difficulty outcome.
- The target is **not** a historical loan-approval label.
- Advanced benchmark feature count: 390.
- The latest expanded benchmark records a stratified 70% development / 15% validation / 15% final-test split with seed 20261207. The repository also provides validation-only threshold-stability bootstrap, final-holdout metric/subgroup uncertainty and development-only LightGBM tuning audits; their local outputs must be generated on the machine holding the private data and model artifact.
- Five-fold candidate cross-validation uses up to 100,000 development rows.
- Applicant-level datasets, model artifacts and generated prediction reports remain local and are excluded from the public repository.

The data reflects a historical lending context and should not be assumed representative of current Indian applicants or other populations.

## Model selection and evaluation

Five candidates were compared using 5-fold stratified cross-validation on 100,000 development rows. LightGBM ranked first by mean Average Precision (0.2590) and ROC-AUC (0.7716), ahead of Logistic Regression, Random Forest, Gradient Boosting and Extra Trees. The selected LightGBM model was calibrated with sigmoid calibration fitted within the development partition. The validation partition selected the F2-maximizing threshold. The final partition was evaluated after those choices. This is a single-seed comparison, not proof that LightGBM will generalize better to other datasets or time periods.

Latest locally reported final-test results (seed 20261207):

| Metric | Result |
|---|---:|
| Rows | 46,127 |
| Event rate | 8.07% |
| ROC-AUC | 0.7746 |
| Average Precision | 0.2688 |
| Brier score | 0.06663 |
| Log loss | 0.24096 |
| 10-bin ECE | 0.00392 |
| Maximum 10-bin calibration gap | 0.00853 |
| Selected threshold | 0.08835 |
| Precision at threshold | 18.76% |
| Recall at threshold | 65.60% |
| F2 | 0.4376 |
| Risk-flag rate | 28.22% |

At the top 10% of the ranking, precision was 28.85%, recall capture was 35.74%, and lift was 3.57×. These are ranking diagnostics, not operational lending policy.

These results are conditional on one dataset and one fixed split. The new seed provides a different holdout from the earlier seed-42 experiment, but it is not external or temporal validation.

## Operating-point interpretation

The validation threshold maximizes F2, which weights recall more heavily than precision. At the final-test threshold, the model flags approximately 28.2% of cases, while precision is approximately 18.8%. Many flagged cases are therefore false positives. This threshold is a research operating point, not an approval or rejection cutoff.

## Fairness and subgroup evaluation

The project reports subgroup calibration, risk-flag, recall and false-positive-rate differences across gender, education and age groups. It also contains a separate gender-included versus gender-excluded ablation with paired bootstrap uncertainty estimates and Holm correction.

The earlier fairness ablation demonstrates trade-offs: removing CODE_GENDER reduced some classification disparity gaps but worsened gender calibration disparity and slightly reduced overall predictive performance. These audits do not certify legal or statistical fairness, rule out proxy effects, or justify demographic-specific thresholds.

## Explainability

The live applicant SHAP workflow supports linear and tree-based benchmark candidates. Linear SHAP contributions are additive in raw decision-score space; TreeSHAP contributions are calculated in the underlying tree estimator's pre-calibration positive-class probability space. They do not explain the post-calibration probability directly. The tree explainer construction path keeps the linear masker optional so LightGBM explanations do not fail during cleanup. Background rows are sampled only from the development partition, using the benchmark seed recorded in local metadata. Saved global SHAP plots and precomputed example explanations belong to the earlier enriched Logistic Regression workflow unless regenerated. Explanations are model attributions, not causal explanations or proof that a feature caused an outcome.

## Limitations and risks

- Historical data may not represent current populations, products or economic conditions.
- Dataset labels and collection practices may contain historical and selection biases.
- A sensitive feature's removal does not remove proxy information.
- Aggregate calibration does not guarantee calibration for every subgroup or probability range.
- The selected threshold reflects an F2 objective, not lender costs or policy.
- The expanded five-candidate benchmark was run on one new seed-20261207 split; it remains an internal same-dataset evaluation, not independent external validation.
- The affordability calculator excludes living costs, fees, insurance, taxes, variable rates and income volatility.
- Synthetic portfolio-demo outputs are heuristic scenario indicators; no trained model is run in demo mode.
- No live credit-bureau, identity-verification, fraud, income-verification or banking integrations are provided.

## Human oversight and prohibited use

The system must not automatically approve or reject applicants. All policy examples route to human review. Do not use this prototype to make real credit, employment, insurance, housing or other high-impact eligibility decisions.

## Reproducibility and artifacts

The code and evaluation scripts are in this repository. Private raw data, enriched applicant-level rows, prediction files, reports and serialized models are intentionally excluded from Git. To reproduce the benchmark, follow docs/MODEL_BENCHMARK.md and docs/LOCAL_DEPLOYMENT.md.
