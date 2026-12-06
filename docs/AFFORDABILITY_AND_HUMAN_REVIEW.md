# Affordability Calculator and Human-Review Policy

## Purpose

The BankWise dashboard includes an illustrative loan affordability calculator and a transparent policy layer. The calculator reports estimated EMI, total repayment, total interest, debt-to-income (DTI) ratio and remaining monthly income from user-entered assumptions.

## Calculation

For principal \(P\), monthly interest rate \(r\), and number of monthly instalments \(n\):

- If \(r = 0\), EMI = \(P / n\).
- Otherwise, EMI = \(P \times r \times (1+r)^n / ((1+r)^n - 1)\).

The monthly rate is the annual nominal interest rate divided by 12. Total monthly debt is existing monthly debt plus proposed EMI. DTI is total monthly debt divided by monthly income. Disposable monthly income is income minus total monthly debt.

The calculator excludes fees, insurance, variable rates, taxes, living expenses, income volatility and lender-specific underwriting rules.

## Human-review policy

The policy layer always returns **REFER FOR HUMAN REVIEW**. It may mark a case routine, standard or high priority based on the configured illustrative payment-difficulty probability, DTI limit and estimated disposable income.

It never returns automatic approval or rejection. The defaults (5% and 15% risk-review thresholds and 40% DTI limit) are demonstration settings, not regulatory limits, lender standards or validated decision thresholds. They must not be presented as universal rules.

Missing model probability, a DTI above the user-defined limit or non-positive estimated disposable income escalates review priority. Reviewers must independently assess the complete application and source information.

## Responsible-use limitations

- Model probability refers to the dataset's recorded payment-difficulty target, not loan approval probability.
- Affordability results depend on user-entered assumptions.
- A low model probability or apparently affordable EMI does not imply approval or low real-world risk.
- The interface is an educational prototype, not a live lending decision system.
