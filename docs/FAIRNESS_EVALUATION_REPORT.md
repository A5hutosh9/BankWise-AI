# Fairness Evaluation Report

**Project:** BankWise-AI  
**Evaluation:** Gender-included vs gender-excluded calibrated Logistic Regression  
**Validation sample:** 61,503 applicants  
**Observed event rate:** 8.0728%  
**Bootstrap replicates:** 2,000  
**Bootstrap seed:** 20261207  
**Confidence level:** 95%

## 1. Executive summary

This study compares the calibrated enriched Logistic Regression model that includes `CODE_GENDER` with an otherwise equivalent calibrated model retrained without that feature. Both models are evaluated on the same held-out validation applicants.

The gender-excluded model has slightly weaker overall predictive performance. It also shows lower measured gender-group risk-flag, recall and false-positive-rate disparity gaps at all four evaluated thresholds (0.05, 0.10, 0.15 and 0.20). However, its gender-group calibration disparity is significantly larger.

The education-group comparisons do not remain statistically significant after multiple-comparison correction. For age groups, calibration disparity is lower without gender, but the evaluated age-group classification disparity comparisons do not remain significant after correction.

**Conclusion:** Removing `CODE_GENDER` does not uniformly improve fairness. The results show a trade-off between predictive performance, calibration parity and classification-rate parity. Neither model should be described as universally fairer or automatically selected as the production choice.

## 2. Evaluation design

- The validation set contains 61,503 applicants, with a recorded payment-difficulty event rate of 8.0728%.
- Overall model differences use paired outcome-stratified bootstrap resampling: the same resampled applicants are evaluated by both models while preserving the observed target-class counts.
- Subgroup disparity differences use paired resampling within demographic-group and target-label cells.
- The primary subgroup disparity analysis excludes demographic groups with fewer than 200 validation applicants. Excluded groups and their counts remain documented.
- Differences are calculated as **gender-excluded model minus gender-included model**.
- The audit uses 2,000 replicates with seed 20261207.
- Empirical two-sided bootstrap p-values are calculated from centered paired-bootstrap errors. They are approximate bootstrap tests, not exact randomization tests.
- Holm-Bonferroni correction is applied separately to the five overall performance metrics and to the full family of subgroup disparity comparisons.
- The reported 95% percentile confidence intervals are nominal and unadjusted for multiple comparisons. They are not simultaneous family-wise confidence intervals.

The bootstrap script reuses the saved validation split, the original calibrated validation predictions and the locally saved gender-excluded model. It does not retrain either model during the bootstrap procedure.

## 3. Overall predictive performance

| Metric | With gender | Without gender | Difference (without − with) | Nominal 95% CI | Holm-adjusted p |
|---|---:|---:|---:|---:|---:|
| ROC-AUC | 0.769700 | 0.767222 | -0.002479 | [-0.003535, -0.001416] | 0.002499 |
| Average Precision | 0.251802 | 0.248504 | -0.003299 | [-0.004955, -0.001559] | 0.002499 |
| Brier Score | 0.067316 | 0.067478 | +0.000162 | [+0.000088, +0.000232] | 0.002499 |
| Log Loss | 0.243274 | 0.244017 | +0.000743 | [+0.000456, +0.001025] | 0.002499 |
| Overall calibration gap | -0.000463 | -0.000439 | +0.000024 | [-0.000067, +0.000115] | 0.620190 |

The four predictive-performance metrics show statistically significant differences after Holm correction. The direction of each difference favours the model that includes `CODE_GENDER`: it has higher ROC-AUC and Average Precision, and lower Brier Score and Log Loss. The difference in overall calibration gap is not statistically significant in this audit.

The absolute performance changes are modest. Statistical significance should not be confused with practical importance.

## 4. Gender-group results

The validation sample contains:

| Group | Applicants | Positive cases | Negative cases | Included in primary gap? |
|---|---:|---:|---:|---|
| F | 40,561 | 2,836 | 37,725 | Yes |
| M | 20,940 | 2,129 | 18,811 | Yes |
| XNA | 2 | 0 | 2 | No; below 200 |

### 4.1 Calibration disparity

| With gender | Without gender | Difference | Nominal 95% CI | Holm-adjusted p |
|---:|---:|---:|---:|---:|
| 0.001187 | 0.016316 | +0.015128 | [+0.014821, +0.015287] | 0.01949 |

The calibration disparity is significantly larger in the gender-excluded model.

### 4.2 Classification disparity gaps

A negative difference means the measured between-group disparity gap is smaller in the gender-excluded model.

| Threshold | Metric | With gender | Without gender | Difference |
|---:|---|---:|---:|---:|
| 0.05 | Risk-flag rate | 0.173209 | 0.086902 | -0.086307 |
| 0.05 | Recall / TPR | 0.100222 | 0.044776 | -0.055446 |
| 0.05 | False-positive rate | 0.168406 | 0.079031 | -0.089374 |
| 0.10 | Risk-flag rate | 0.146265 | 0.077229 | -0.069036 |
| 0.10 | Recall / TPR | 0.141687 | 0.051002 | -0.090685 |
| 0.10 | False-positive rate | 0.133713 | 0.066711 | -0.067001 |
| 0.15 | Risk-flag rate | 0.100667 | 0.052338 | -0.048330 |
| 0.15 | Recall / TPR | 0.130340 | 0.047410 | -0.082930 |
| 0.15 | False-positive rate | 0.086822 | 0.041916 | -0.044906 |
| 0.20 | Risk-flag rate | 0.065402 | 0.034069 | -0.031333 |
| 0.20 | Recall / TPR | 0.117669 | 0.043311 | -0.074358 |
| 0.20 | False-positive rate | 0.052423 | 0.025228 | -0.027195 |

All 12 classification disparity comparisons and the gender calibration disparity comparison remain significant after Holm correction (adjusted p = 0.01949 for the gender comparison family). The measured classification gaps are consistently smaller without gender, while the calibration gap is larger.

## 5. Education-group results

The education groups included in the primary analysis were Higher education (15,061 applicants), Incomplete higher (1,988), Lower secondary (791) and Secondary / secondary special (43,623). Academic degree had 40 applicants, including one positive case, and was excluded from the primary gap calculation because its sample was below 200.

None of the 13 education-group disparity comparisons remains statistically significant after Holm correction. The results do not provide sufficient evidence that removing `CODE_GENDER` improves or worsens the measured education-group disparities in this validation sample.

## 6. Age-group results

All six age groups were included:

| Age group | Applicants | Positive cases |
|---|---:|---:|
| 18–24 | 2,392 | 280 |
| 25–34 | 14,368 | 1,513 |
| 35–44 | 16,889 | 1,399 |
| 45–54 | 14,039 | 1,030 |
| 55–64 | 12,165 | 684 |
| 65+ | 1,650 | 59 |

Age-group calibration disparity decreases from 0.028698 with gender to 0.026129 without gender (difference -0.002569; nominal 95% CI [-0.003336, -0.001830]; Holm-adjusted p = 0.01949).

Some age-group risk-flag and false-positive disparity comparisons have nominal intervals excluding zero or unadjusted p-values near 0.05. They do not remain significant after Holm correction. No age-group classification disparity comparison is significant after correction.

## 7. Interpretation and model-selection recommendation

The evidence supports retaining both models as research comparators:

- **Gender-included model:** modestly better overall predictive performance and substantially lower gender-group calibration disparity in this evaluation.
- **Gender-excluded model:** lower measured gender-group classification disparity across the four tested thresholds, but worse overall predictive performance and worse gender-group calibration disparity.

Do not automatically replace the current model with the gender-excluded model. Instead, present both versions, explain the competing metrics, and define the intended fairness criteria and practical trade-offs before making a model-selection decision.

The results do not justify demographic-specific thresholds. This evaluation is a diagnostic exercise, not a lending policy or a fairness certification.

## 8. Limitations

1. The bootstrap intervals quantify resampling uncertainty conditional on one held-out validation sample. They do not include uncertainty from retraining on different samples, model selection, or a different training procedure.
2. The validation data comes from one historical dataset. Results may not generalize to other populations, lending contexts, time periods or current Indian borrowers.
3. Removing one sensitive feature does not remove proxy information in other variables.
4. Counterfactual gender swapping is a sensitivity diagnostic, not a causal intervention and may produce unrealistic applicant records.
5. Fairness is multidimensional. Calibration, recall, false-positive rates and risk-flag rates can move in different directions.
6. The nominal percentile confidence intervals are not adjusted for multiple comparisons, even though the empirical p-values are Holm-adjusted.
7. Statistical significance does not by itself establish practical significance, legal compliance or operational suitability.

The prediction target is the dataset's recorded payment-difficulty outcome. It must not be described as a bank loan-approval probability.

## 9. Reproducibility

Run from the repository root after generating the required local enriched data, calibrated predictions and gender-excluded calibrated model:

```powershell
python -m src.evaluation.bootstrap_fairness_audit --n-bootstrap 2000 --seed 20261207
```

The script writes:

- `reports/bootstrap_model_performance_ci.csv`
- `reports/bootstrap_subgroup_disparity_ci.csv`
- `reports/bootstrap_audit_metadata.json`

The data, predictions, trained models and generated reports remain local and should not be committed to the public repository.

## 10. Final conclusion

The 2,000-replicate paired bootstrap demonstrates that excluding `CODE_GENDER` reduces the measured gender-group risk-flag, recall and false-positive disparity gaps at the evaluated thresholds, but worsens gender-group calibration disparity and slightly weakens overall predictive performance. Education-group comparisons are not statistically significant after correction. Age-group calibration disparity improves, while age-group classification disparity findings do not remain significant after correction.

These findings demonstrate why fairness should be evaluated using multiple measures rather than a single metric or the simple removal of a sensitive feature. The current model should remain a research prototype with human oversight and transparent reporting, not an automated lending decision system.
