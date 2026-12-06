# BankWise-AI Architecture

BankWise has two deliberately separate execution paths.

## Full local research workflow

```mermaid
flowchart TD
    A[Home Credit raw tables<br/>local and private] --> B[Data audit and feature engineering]
    B --> C[Enriched applicant features]
    C --> D[70 / 15 / 15 split]
    D --> E[Development CV and candidate selection]
    D --> F[Validation calibration threshold selection]
    D --> G[Final test evaluation]
    E --> H[Calibrated Logistic Regression]
    F --> H
    H --> I[Local model artifact]
    I --> J[Model registry]
    C --> K[Local applicant lookup]
    J --> L[Applicant inference]
    K --> L
    L --> M[Risk estimate and SHAP explanation]
    M --> N[Human-review workflow]
    G --> O[Evaluation and subgroup reports]
    O --> P[Streamlit model and fairness pages]
```

The registry prefers the advanced benchmark artifact and uses the earlier calibrated baseline only as a labelled fallback. When benchmark metadata is present, inference columns are reordered using the exact stored feature list.

## Public portfolio demo path

```mermaid
flowchart TD
    A[Fictional sample profile or visitor inputs] --> B[Affordability calculator]
    B --> C[EMI, DTI and disposable income]
    C --> D[Illustrative financial-pressure indicator]
    C --> E[Stress scenario<br/>income -10%, rate +2pp]
    D --> F[Downloadable synthetic report]
    E --> F
```

This path does not load private records or a trained model. It does not output probability of default or a credit score. Its purpose is to let a reviewer explore the workflow safely and immediately.

## Privacy boundary

- Raw, enriched and applicant-level data remain local and ignored by Git.
- Model artifacts and applicant prediction exports remain local.
- The public demo accepts only fictional inputs and calculates the values in memory.
- The demo export contains only the synthetic inputs and calculated scenario outputs.
