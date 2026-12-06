# BankWise-AI Portfolio Demo

## Purpose

The Portfolio Demo page lets a reviewer explore an affordability workflow without downloading the private Home Credit data or possessing a locally trained model artifact.

It uses fictional financial scenarios and the public affordability calculation code. It does **not** run the calibrated Logistic Regression model, predict payment-difficulty probability, or simulate a bank approval decision.

## Features

- Three fictional starting profiles that can be edited.
- EMI, total interest, total repayment, debt-to-income ratio and disposable-income calculations.
- A transparent, illustrative financial-pressure indicator based only on scenario DTI and remaining income.
- A configurable what-if stress test in which the visitor selects the income reduction (0–30%) and interest-rate increase (0–10 percentage points). The starting values are 10% and 2 percentage points.
- Downloadable JSON scenario summary that contains only the visitor's synthetic inputs and calculated values.

## Interpretation

The lower / moderate / higher pressure labels are arithmetic demonstration bands, not default-risk classes, credit scores, validated underwriting rules or regulatory thresholds. The stress assumptions are examples and can be modified in the source code.

The actual applicant-assessment page remains a separate local workflow. It requires the enriched applicant test file and a compatible local model artifact. The app identifies which local artifact is active and prefers the advanced benchmark model when available.

## Run

~~~powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
~~~

Open the **Portfolio Demo** navigation item. No raw dataset, enriched applicant file or serialized model is required for that page.
