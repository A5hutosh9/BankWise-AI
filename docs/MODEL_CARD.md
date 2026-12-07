# BankWise-AI Model Card

**Model:** Calibrated Logistic Regression (advanced benchmark)  
**Version:** Local benchmark run, seed 42  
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
- The benchmark metadata records a stratified 70% development / 15% validation / 15% final-test split with seed 42.
- Five-fold candidate cross-validation uses up to 100,000 development rows.
- Applicant-level datasets, model artifacts and generated prediction reports remain local and are excluded from the public repository.

The data reflects a historical lending context and should not be assumed representative of current Indian applicants or other populations.

## Model selection and evaluation

The original published seed-42 benchmark compared Logistic Regression, Random Forest and Gradient Boosting and selected Logistic Regression by development-only five-fold mean Average Precision. The expanded benchmark code now compares Logistic Regression, Random Forest, Extra Trees, classic Gradient Boosting and LightGBM, with Average Precision primary and ROC-AUC as a tie-breaker. The expanded candidate set has not yet been run against the private enriched dataset in this revision, so the published metrics below remain the earlier three-candidate benchmark and must not be attributed to LightGBM or Extra Trees. The selected candidate is calibrated with sigmoid calibration fitted within the development partition. The validation partition selects the F2-maximizing threshold. The final partition is reserved for evaluation after those choices.

Latest locally reported final-test results:

| Metric | Result |
|---|---:|
| Rows | 46,127 |
| Event rate | 8.07% |
| ROC-AUC | 0.7712 |
| Average Precision | 0.2535 |
| Brier score | 0.06725 |
| Log loss | 0.24282 |
| Selected threshold | 0.08085 |
| Precision at threshold | 17.10% |
| Recall at threshold | 70.68% |
| Risk-flag rate | 33.36% |

These results are conditional on one dataset and one fixed split. Reusing the same seed-42 holdout for additional tuning does not create a new independent test. External or temporal validation is still required.

## Operating-point interpretation

The validation threshold maximizes F2, which weights recall more heavily than precision. At the final-test threshold, the model flags approximately one-third of cases, while precision is approximately 17.1%. Many flagged cases are therefore false positives. This threshold is a research operating point, not an approval or rejection cutoff.

## Fairness and subgroup evaluation

The project reports subgroup calibration, risk-flag, recall and false-positive-rate differences across gender, education and age groups. It also contains a separate gender-included versus gender-excluded ablation with paired bootstrap uncertainty estimates and Holm correction.

The earlier fairness ablation demonstrates trade-offs: removing CODE_GENDER reduced some classification disparity gaps but worsened gender calibration disparity and slightly reduced overall predictive performance. These audits do not certify legal or statistical fairness, rule out proxy effects, or justify demographic-specific thresholds.

## Explainability

The live applicant SHAP workflow supports linear and tree-based benchmark candidates. Linear SHAP contributions are additive in raw decision-score space; TreeSHAP contributions are calculated in the underlying tree estimator's pre-calibration positive-class probability space. They do not explain the post-calibration probability directly. Background rows are sampled only from the development partition, using the benchmark seed recorded in local metadata. Saved global SHAP plots and precomputed example explanations belong to the earlier enriched Logistic Regression workflow unless regenerated. Explanations are model attributions, not causal explanations or proof that a feature caused an outcome.

## Limitations and risks

- Historical data may not represent current populations, products or economic conditions.
- Dataset labels and collection practices may contain historical and selection biases.
- A sensitive feature's removal does not remove proxy information.
- Aggregate calibration does not guarantee calibration for every subgroup or probability range.
- The selected threshold reflects an F2 objective, not lender costs or policy.
- The expanded five-candidate benchmark has not been independently rerun in this revision; candidate additions are methodological changes, not evidence of improved test performance.
- The affordability calculator excludes living costs, fees, insurance, taxes, variable rates and income volatility.
- Synthetic portfolio-demo outputs are heuristic scenario indicators; no trained model is run in demo mode.
- No live credit-bureau, identity-verification, fraud, income-verification or banking integrations are provided.

## Human oversight and prohibited use

The system must not automatically approve or reject applicants. All policy examples route to human review. Do not use this prototype to make real credit, employment, insurance, housing or other high-impact eligibility decisions.

## Reproducibility and artifacts

The code and evaluation scripts are in this repository. Private raw data, enriched applicant-level rows, prediction files, reports and serialized models are intentionally excluded from Git. To reproduce the benchmark, follow docs/MODEL_BENCHMARK.md and docs/LOCAL_DEPLOYMENT.md.
