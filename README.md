# BankWise AI

**Intelligent Credit Risk Assessment & Loan Underwriting Decision Support**

BankWise AI is an educational, portfolio-grade prototype for exploring credit-risk modelling and transparent loan underwriting workflows. It is designed to estimate repayment risk, assess affordability, explain model outputs, and support human review.

> **Important:** This project is not a bank, credit bureau, or production lending system. Predictions are experimental and must not be used to make real lending decisions.

## Project goals

- Estimate the Home Credit dataset's recorded payment-difficulty outcome using a documented, reproducible ML pipeline; this is not a loan-approval prediction.
- Evaluate models with metrics suited to imbalanced credit-risk data.
- Calibrate predicted probabilities and assess their reliability.
- Calculate loan affordability metrics such as EMI, debt-to-income ratio (DTI), and disposable income when the required inputs are available.
- Explain model outputs using SHAP or another validated explainability method.
- Evaluate subgroup performance and potential fairness concerns.
- Provide a transparent policy layer that can return **Refer for human review** for uncertain or incomplete cases.
- Track model versions, evaluation results, and decision rationale.

## Key design principles

1. **Separate risk prediction from policy.** A model estimates risk; a documented policy layer translates available evidence into a review recommendation.
2. **No approval-label shortcut.** Default prediction and historical loan approval are different targets and must not be presented as interchangeable.
3. **Leakage-aware evaluation.** Split data before preprocessing; fit transformations on training data only; use a final untouched test set.
4. **Probability quality matters.** Evaluate calibration, precision-recall performance, confusion matrices, and threshold sensitivity—not accuracy alone.
5. **Human oversight.** Borderline, missing, or out-of-distribution cases should be referred for review rather than treated as automatic decisions.
6. **Privacy by design.** Use public or synthetic data only. Never commit real applicant data, credentials, API keys, or personally identifiable information.

## Current implementation

- A self-contained **Portfolio Demo** page with fictional applicant profiles, editable affordability assumptions, an adverse what-if stress test and downloadable synthetic scenario report. It runs without the private dataset or trained model and clearly does not claim to make ML predictions.
- A single active-model resolver: local applicant inference prefers the advanced benchmark artifact, falls back to the earlier baseline only when necessary, aligns applicant features to benchmark metadata and labels which model is active.
- A model card and explicit separation between current advanced-benchmark diagnostics and earlier baseline fairness experiments.

- Home Credit multi-table feature engineering and applicant-level train/test enrichment.
- Application-only and enriched Logistic Regression baselines with probability calibration.
- SHAP global feature-importance and local applicant explanation workflows.
- Subgroup calibration, threshold fairness analysis, gender sensitivity, and gender-excluded model ablation.
- Paired 2,000-replicate bootstrap comparison with empirical p-values, Holm correction and subgroup sample-count reporting.
- A leakage-aware five-candidate benchmark for Logistic Regression, Random Forest, Extra Trees, classic Gradient Boosting and LightGBM. Candidate selection uses development-only stratified cross-validation; a separate validation partition selects an F2 threshold; a final holdout is evaluated once.
- Probability reliability diagnostics (equal-frequency calibration bins, ECE and Wilson intervals), top-5/10/20% precision/recall-capture/lift metrics, and an offline Population Stability Index (PSI) feature-drift audit.
- A source-table join and feature-coverage audit for bureau and previous-credit data, including train/test schema parity, missingness gaps, null keys, orphan parent keys and applicant coverage.
- Validation-only threshold-stability bootstrap, advanced-model final-holdout metric/subgroup confidence intervals, and a development-only randomized LightGBM tuning audit. These diagnostics do not change the active model.
- An affordability calculator for EMI, total interest, DTI and disposable income.
- A transparent human-review-only policy layer. It never automatically approves or rejects an application.
- Streamlit pages for applicant assessment with a probability gauge, model evaluation, calibration reliability, fairness monitoring, feature drift, explainability, and affordability / human review.
- Unit tests and GitHub Actions checks on Python 3.11 and 3.12.
- A model card, architecture diagrams, and a local model registry that prefers the advanced benchmark artifact and aligns its feature schema from metadata.
- A portfolio demo that works without private data or model artifacts, with fictional affordability profiles, stress testing and downloadable synthetic reports.
- A polished Overview and Model Performance dashboard with a model-selection leaderboard, final-test confusion matrix, validation threshold analysis and subgroup disparity visualisation.
- Raw datasets, enriched applicant-level rows, trained models, predictions and generated reports are kept local and excluded from Git.

## Repository structure

```text
BankWise-AI/
├── app.py
├── assets/
│   └── public_benchmark_summary.json  # Aggregate metrics only; safe for demo
├── data/                    # Raw and enriched data stay local
├── docs/
│   ├── ARCHITECTURE.md
│   ├── MODEL_CARD.md
│   ├── PORTFOLIO_DEMO.md
│   └── evaluation and deployment reports
├── models/                  # Local model artifacts; not committed
├── reports/                 # Local generated reports; not committed
├── src/
│   ├── data/                # Auditing and feature engineering
│   ├── decision/            # Affordability and human-review policy
│   ├── demo/                # Synthetic portfolio demo scenarios
│   ├── evaluation/          # Benchmark, fairness and SHAP workflows
│   ├── inference/           # Active model registry and feature alignment
│   └── models/
├── tests/
├── requirements.txt
└── README.md
```

## Setup

Use Python 3.11, 3.12 or 3.13. GitHub Actions tests all three versions.

```bash
git clone https://github.com/A5hutosh9/BankWise-AI.git
cd BankWise-AI
python -m venv .venv
```

### Try the Portfolio Demo without private data

The public demo does not need Home Credit downloads, local model files or applicant records.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open **Portfolio Demo** in the sidebar to try fictional scenarios, adjust affordability assumptions, run a repayment stress test and download a synthetic JSON report. The page does not run ML inference or claim to predict loan default.

Activate the environment, then install dependencies:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

## Add the dataset locally

Download `application_train.csv` from the Home Credit Default Risk competition and place it at:

```text
data/raw/application_train.csv
```

The raw dataset is deliberately excluded from Git to avoid committing a large source file. Do not commit applicant-level personal or financial data.

## Run the data audit

From the repository root:

```bash
python -m src.data.audit_dataset --input data/raw/application_train.csv
```

This prints a data-quality profile and saves `reports/data_profile.json`.

## Train the first baseline

```bash
python -m src.models.train_baseline --input data/raw/application_train.csv
```

The script uses a stratified 80/20 train/test split and fits imputers and encoders inside the training pipeline. It saves the model to `models/baseline_logistic_regression.joblib` and metrics to `reports/baseline_metrics.json`.

The default 0.50 classification threshold is for baseline evaluation only. The probabilities are not yet calibrated, and this model predicts the dataset's recorded payment-difficulty target—not bank approval.

## Run tests

```bash
pytest -q
```

## Fairness and uncertainty audit

The evaluation workflow includes subgroup performance analysis, gender-feature
sensitivity testing, a gender-feature ablation experiment, and paired bootstrap
confidence intervals. These are research diagnostics rather than fairness
certifications.

After the enriched data, calibrated model and validation prediction files have
been generated locally, run these commands from the repository root:

```powershell
python -m src.evaluation.gender_sensitivity_audit
python -m src.evaluation.gender_ablation_audit
python -m src.evaluation.bootstrap_fairness_audit
```

The bootstrap audit reuses the saved validation split, original calibrated
validation predictions and locally saved gender-excluded model. It does not
retrain either model. It generates:

- reports/bootstrap_model_performance_ci.csv
- reports/bootstrap_subgroup_disparity_ci.csv
- reports/bootstrap_audit_metadata.json

The default is 2,000 paired bootstrap replicates. The audit also calculates
empirical bootstrap p-values and applies Holm-Bonferroni correction separately
to the overall-metric family and the subgroup-disparity family. It exports
subgroup applicant, positive-case and negative-case counts. The displayed
95% percentile intervals remain nominal and unadjusted for multiple testing.
Use `--n-bootstrap 500` for a quicker check or a larger value for greater
Monte Carlo stability. See
[docs/BOOTSTRAP_AUDIT.md](docs/BOOTSTRAP_AUDIT.md) for the resampling design,
interpretation and limitations. See the
[Fairness Evaluation Report](docs/FAIRNESS_EVALUATION_REPORT.md) for the
completed 2,000-replicate results and research conclusion. See
[Affordability and Human Review](docs/AFFORDABILITY_AND_HUMAN_REVIEW.md) for
the calculator and policy assumptions, and
[Advanced Model Benchmark](docs/MODEL_BENCHMARK.md) for the split, candidate
models, metrics and holdout safeguards. Also see
[Local Deployment](docs/LOCAL_DEPLOYMENT.md) for local setup and deployment
readiness. Also read the
[Model Card](docs/MODEL_CARD.md),
[Portfolio Demo Guide](docs/PORTFOLIO_DEMO.md), and
[Architecture Overview](docs/ARCHITECTURE.md).

## Latest expanded benchmark results (seed 20261207)

The five-candidate development cross-validation selected **LightGBM** by mean
Average Precision. The final 46,127-row holdout reported ROC-AUC **0.7746**,
Average Precision **0.2688**, Brier score **0.06663**, Log Loss **0.24096**,
and 10-bin Expected Calibration Error **0.00392**.

At the validation-selected F2 threshold of **0.08835**, final-test precision
was **18.76%**, recall **65.60%**, F2 **0.4376**, and the risk-flag rate
**28.22%**. Precision at the top 10% of the ranking was **28.85%**, capturing
**35.74%** of recorded positive cases (3.57× lift over prevalence).

These are results from one internal Home Credit split (seed 20261207), not
external or temporal validation. Most flagged examples remain false positives;
a risk flag is not a rejection. The previous seed-42 three-model benchmark is
superseded as the latest run but remains in Git history.

Current seed-20261207 fairness group reports remain local. The published
aggregate summary deliberately does not reuse seed-42 subgroup gaps as if they
described the new model. See the Model Card and Model Benchmark guide.

## Phase 1–2 reliability workflows

The latest reliability workflows and local execution instructions are documented in [Phase 1–2: Data Quality and Model Reliability](docs/PHASE_1_2_RELIABILITY.md). The source-coverage investigation and all uncertainty/tuning reports must be run locally against the private dataset and model artifacts; their outputs are intentionally excluded from Git.

## Development roadmap

- [x] Select and document a public credit-risk dataset.
- [x] Add data-quality audit, preprocessing and multi-table feature engineering.
- [x] Train and evaluate application-only and enriched Logistic Regression baselines.
- [x] Add probability calibration and threshold-based evaluation.
- [x] Add SHAP explainability and subgroup fairness evaluation.
- [x] Add gender sensitivity, gender ablation and paired-bootstrap robustness analysis.
- [x] Add final paired-bootstrap fairness report and responsible-use documentation.
- [x] Add a leakage-aware advanced model benchmark workflow and holdout evaluation script.
- [x] Add affordability calculations and a human-review-only policy layer.
- [x] Extend the Streamlit dashboard and add unit tests.
- [x] Add a data-independent portfolio demo with adjustable repayment stress testing and downloadable synthetic reports.
- [x] Add active-model artifact precedence, metadata-based feature alignment and explicit report provenance.
- [x] Add model card and architecture documentation.
- [x] Run the advanced benchmark locally on the private enriched dataset and review final-test results.
- [x] Run the expanded five-candidate benchmark locally and publish aggregate LightGBM results for seed 20261207.
- [x] Add source-table join coverage, enriched-feature missingness and schema-parity diagnostics.
- [x] Add validation-only threshold stability and current-model holdout uncertainty audits.
- [x] Add development-only LightGBM hyperparameter search without replacing the active model.
- [ ] Review local source-coverage outputs and resolve any confirmed bureau feature-pipeline defect.
- [ ] Validate results on an external or temporally separate dataset.
- [x] Add an offline PSI feature-drift diagnostic and reliability/top-k evaluation outputs.
- [ ] Add authentication, live monitoring, model-version controls and deployment security before any public hosting.

## Data limitations and responsible use

The selected dataset represents a historical lending context and is not automatically representative of Indian borrowers or current lending markets. Its target records payment difficulties, not whether a loan was approved. Dataset documentation will identify the target, population, collection period, known limitations, and permitted use.

Any displayed risk band or policy recommendation is a demonstration based on explicit assumptions—not a credit score, regulatory decision, or guarantee of repayment.

## License

Released under the MIT License. See [LICENSE](LICENSE).
