# BankWise AI

**Intelligent Credit Risk Assessment & Loan Underwriting Decision Support**

BankWise AI is an educational, portfolio-grade prototype for exploring credit-risk modelling and transparent loan underwriting workflows. It is designed to estimate repayment risk, assess affordability, explain model outputs, and support human review.

> **Important:** This project is not a bank, credit bureau, or production lending system. Predictions are experimental and must not be used to make real lending decisions.

## Project goals

- Estimate probability of default (PD) using a documented, reproducible ML pipeline.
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

## Planned architecture

```text
BankWise-AI/
├── app/                 # User-facing dashboard
├── api/                 # Optional FastAPI service
├── configs/             # Reproducible experiment settings
├── data/
│   ├── raw/             # Downloaded data (not committed)
│   ├── interim/
│   └── processed/
├── docs/                # Methodology, model card, and data card
├── models/              # Local model artifacts (not committed)
├── notebooks/           # Exploratory analysis
├── src/
│   ├── data/             # Data loading and validation
│   ├── features/         # Feature engineering
│   ├── models/           # Training and inference
│   ├── evaluation/       # Metrics and calibration
│   ├── explainability/   # Model explanations
│   ├── fairness/         # Subgroup evaluation
│   └── underwriting/     # Transparent policy and affordability rules
└── tests/                # Automated tests
```

## Planned development stages

- [ ] Select and document a suitable public credit-risk dataset.
- [ ] Build data validation, exploratory analysis, and leakage checks.
- [ ] Create reproducible preprocessing and baseline models.
- [ ] Compare stronger models using cross-validation and a held-out test set.
- [ ] Add probability calibration and threshold analysis.
- [ ] Implement affordability calculations with clearly stated assumptions.
- [ ] Add explainability and subgroup fairness evaluation.
- [ ] Build a human-review workflow and audit-friendly outputs.
- [ ] Deliver the dashboard, tests, documentation, and deployment guide.

## Initial setup

Use Python 3.11 or 3.12.

```bash
git clone https://github.com/A5hutosh9/BankWise-AI.git
cd BankWise-AI
python -m venv .venv
```

Activate the environment, then install dependencies once the project requirements are added.

## Data and responsible use

The project will use public, appropriately licensed datasets or synthetic examples. Dataset documentation will identify the target, population, collection period, known limitations, and permitted use. Sensitive attributes, where present in a dataset, will be handled only for documented fairness auditing and not silently used as predictive shortcuts.

Any displayed risk band or policy recommendation is a demonstration based on explicit assumptions—not a credit score, regulatory decision, or guarantee of repayment.

## License

Released under the MIT License. See [LICENSE](LICENSE).
