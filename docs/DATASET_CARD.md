# Dataset Card — Home Credit Default Risk

## Intended use

This dataset is used in BankWise AI as a research and educational resource for
modelling the dataset's historical payment-difficulty outcome. It is not a
representative sample of every bank, country, borrower population, or modern
lending market.

## Main file

- File: `application_train.csv`
- Rows observed in the supplied file: 307,511
- Columns observed: 122, including the target
- Identifier: `SK_ID_CURR`
- Target: `TARGET`

## Target meaning

- `TARGET = 0`: no recorded payment difficulty in the dataset target.
- `TARGET = 1`: recorded payment difficulty in the dataset target.

This target is not a historical approval label. A model trained on it estimates
the target outcome represented by this dataset; it does not directly predict
whether a bank would approve a new application.

## Initial profile of the supplied file

- Target 0: 282,686 rows (91.93%).
- Target 1: 24,825 rows (8.07%).
- 67 columns contain missing values.
- 55 columns contain no missing values.
- No duplicate `SK_ID_CURR` values were found in this file.
- `DAYS_EMPLOYED = 365243` appears in 55,374 rows and is treated as a special
  sentinel during the initial baseline preprocessing.

## Known modelling concerns

- The target is imbalanced; accuracy alone is insufficient.
- Missingness is substantial in a number of columns. Missing-value handling
  must be fitted on training data only.
- Very sparse columns need a documented retention or exclusion decision.
- Historical selection and population bias may affect model behaviour.
- Probability calibration, threshold selection, subgroup evaluation, and
  temporal or external validation remain future work.
- Dataset licence and competition terms must be reviewed before redistribution.

## Privacy and responsible use

Use only the permitted public dataset or synthetic examples. Do not use real
applicant records in this repository. Outputs are experimental and must not be
used to make real lending decisions.
