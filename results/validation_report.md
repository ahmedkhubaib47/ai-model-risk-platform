# Model Validation Report: Synthetic credit-risk champion (logistic regression)

- **Model version:** demo-0.1.0
- **Owner:** Model development (demonstration)
- **Validator:** Independent validation (demonstration)
- **Validation date:** 2026-12-27
- **Framework:** SR 11-7 (Federal Reserve / OCC, 2011) structure; numeric thresholds are conventional heuristics, not regulatory limits.

## 1. Purpose and scope

Demonstrate an SR 11-7-structured validation workflow end to end on synthetic data with a known data-generating process, including a deliberately drifted scoring window.

**Intended use:** Methods demonstration only. The synthetic model must not be used for any real credit, fraud, or eligibility decision.

**Development data:** 12,000 synthetic records (seed 20261227).

**Validation data:** 6,000 synthetic held-out records from the development distribution, plus a 6,000-record drifted window with higher utilization, debt-to-income, delinquencies, and inquiries.

## 2. Conceptual soundness

| Item | Status | Comment |
|---|---|---|
| Outcome definition and horizon documented | pass | Binary default-style outcome from a stated logistic DGP. |
| Feature rationale and expected signs recorded | pass | Signs checked by monotonicity diagnostics. |
| Protected attributes excluded from features | pass | Synthetic segment used only for fairness testing. |
| Known nonlinearities addressed | warn | Champion is linear; the DGP contains a utilization nonlinearity and an interaction. Benchmarking (Section 4) tests whether the challenger gains from them. |
| Data lineage and reproducibility | pass | Seeded generator; one-command reproduction. |

## 3. Outcomes analysis

### 3.1 Discrimination

| Model | AUC |
|---|---|
| champion (logistic regression) | 0.7748 |
| challenger (gradient boosting) | 0.7655 |

### 3.2 Population and characteristic drift

Reference window versus current window. PSI bands: < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 large shift (conventional).

| Variable | PSI | Band | KS statistic | KS p-value | JS (normalized) |
|---|---|---|---|---|---|
| champion_score | 0.7480 | large shift | 0.3577 | 0.00e+00 | 0.1263 |
| utilization | 0.4200 | large shift | 0.2620 | 9.24e-243 | 0.0729 |
| debt_to_income | 0.3002 | large shift | 0.2223 | 3.65e-174 | 0.0525 |
| inquiries_6m | 0.1583 | moderate shift | 0.1758 | 1.22e-108 | 0.0283 |
| delinquencies_2y | 0.0970 | stable | 0.1359 | 6.55e-65 | 0.0173 |
| log_income | 0.0388 | stable | 0.0807 | 4.35e-23 | 0.0070 |
| age | 0.0019 | stable | 0.0133 | 0.4716 | 0.0003 |
| log_loan_amount | 0.0018 | stable | 0.0093 | 0.8735 | 0.0003 |
| credit_history_years | 0.0013 | stable | 0.0087 | 0.9221 | 0.0002 |

### 3.3 Calibration

- Expected calibration error: 0.0119
- Maximum calibration error: 0.0272
- Brier score: 0.1081 (reliability 0.0002, resolution 0.0201, uncertainty 0.1299; binned Brier = reliability - resolution + uncertainty)
- Calibration intercept: -0.037 (SE 0.066); slope: 1.015 (SE 0.039); ideal values 0 and 1.

| Bin | Count | Mean forecast | Observed frequency |
|---|---|---|---|
| 0 | 600 | 0.021 | 0.022 |
| 1 | 600 | 0.040 | 0.047 |
| 2 | 600 | 0.056 | 0.065 |
| 3 | 600 | 0.075 | 0.073 |
| 4 | 600 | 0.099 | 0.083 |
| 5 | 600 | 0.127 | 0.100 |
| 6 | 600 | 0.163 | 0.152 |
| 7 | 600 | 0.214 | 0.202 |
| 8 | 600 | 0.297 | 0.273 |
| 9 | 600 | 0.507 | 0.518 |

### 3.4 Group fairness

| Group | n | Base rate | Selection rate | TPR | FPR | PPV |
|---|---|---|---|---|---|---|
| segment_A | 3342 | 0.137 | 0.126 | 0.407 | 0.082 | 0.441 |
| segment_B | 2658 | 0.175 | 0.165 | 0.444 | 0.106 | 0.469 |

| Disparity | Estimate | 95% bootstrap CI |
|---|---|---|
| demographic parity difference | 0.0389 | [0.0208, 0.0574] |
| demographic parity ratio | 0.7645 | [0.6744, 0.8638] |
| equal opportunity difference | 0.0370 | [0.0019, 0.1060] |
| equalized odds difference | 0.0370 | [0.0149, 0.1060] |
| predictive parity difference | 0.0285 | [0.0020, 0.0933] |

Fairness criteria generally cannot all hold simultaneously when base rates differ across groups; disparities should be read together with the base rates above.

### 3.5 Stability and sensitivity

- Perturbation robustness: mean decision flip rate 0.0090 at 5% feature noise (threshold 0.30); mean absolute probability change 0.0050; mean rank correlation 0.9986.
- Monotonicity (utilization, expected increasing): satisfied (0 violating grid steps).
- Monotonicity (debt_to_income, expected increasing): satisfied (0 violating grid steps).
- Monotonicity (log_income, expected decreasing): satisfied (0 violating grid steps).

| Feature | Partial-dependence range | Direction |
|---|---|---|
| utilization | 0.2312 | increasing |
| delinquencies_2y | 0.2128 | increasing |
| log_income | 0.1492 | decreasing |
| debt_to_income | 0.1364 | increasing |
| credit_history_years | 0.1143 | decreasing |
| inquiries_6m | 0.1049 | increasing |
| log_loan_amount | 0.0961 | increasing |
| age | 0.0280 | decreasing |

| Scenario | Score PSI | Band | Mean score change |
|---|---|---|---|
| mild_adverse_shift | 0.0829 | stable | 0.0386 |
| severe_adverse_shift | 0.9848 | large shift | 0.1635 |

## 4. Benchmarking: champion versus challenger

- Champion AUC 0.7748; challenger AUC 0.7655; difference 0.0092 (SE 0.0025, z = 3.661, DeLong p = 0.0003; 95% CI [0.0043, 0.0142]).
- Paired bootstrap AUC difference 0.0092, 95% CI [0.0042, 0.0148] (500 replicates).
- McNemar: champion-only correct 125, challenger-only correct 143; exact p = 0.2991.

## 5. Findings

| Metric | Value | Status | Severity | Detail |
|---|---|---|---|---|
| PSI: champion_score | 0.7480 | fail | high | band: large shift; KS statistic 0.3577 |
| PSI: utilization | 0.4200 | fail | high | band: large shift; KS statistic 0.2620 |
| PSI: debt_to_income | 0.3002 | fail | high | band: large shift; KS statistic 0.2223 |
| PSI: inquiries_6m | 0.1583 | warn | moderate | band: moderate shift; KS statistic 0.1758 |
| PSI: delinquencies_2y | 0.0970 | pass | none | band: stable; KS statistic 0.1359 |
| PSI: log_income | 0.0388 | pass | none | band: stable; KS statistic 0.0807 |
| PSI: age | 0.0019 | pass | none | band: stable; KS statistic 0.0133 |
| PSI: log_loan_amount | 0.0018 | pass | none | band: stable; KS statistic 0.0093 |
| PSI: credit_history_years | 0.0013 | pass | none | band: stable; KS statistic 0.0087 |
| Expected calibration error | 0.0119 | pass | none | count-weighted mean calibration gap |
| Maximum calibration error | 0.0272 | pass | none | largest per-bin calibration gap |
| Calibration slope deviation from 1 | 0.0151 | pass | none | slope 1.015, intercept -0.037 |
| Demographic parity difference | 0.0389 | pass | none | 95% CI [0.0208, 0.0574] (bootstrap) |
| Equal opportunity difference | 0.0370 | pass | none | 95% CI [0.0019, 0.1060] (bootstrap) |
| Equalized odds difference | 0.0370 | pass | none | 95% CI [0.0149, 0.1060] (bootstrap) |
| Predictive parity difference | 0.0285 | pass | none | 95% CI [0.0020, 0.0933] (bootstrap) |
| Demographic parity ratio | 0.7645 | fail | high | min/max selection-rate ratio; 0.80 is the four-fifths reference for favorable selections, so interpretation depends on outcome coding |
| Perturbation decision flip rate | 0.0090 | pass | none | feature noise at 5% of feature standard deviation |
| Challenger benchmarking (AUC difference, champion - challenger) | 0.0092 | pass | none | champion AUC at least challenger AUC (DeLong); p = 0.0003 |

## 6. Limitations

- All data are synthetic; results demonstrate the workflow and do not describe any real portfolio or population.
- Pass/warn/fail thresholds are conventional heuristics; SR 11-7 prescribes no numeric limits.
- Fairness is assessed on one synthetic segment variable; real validation requires legally appropriate group definitions and review.
- Fairness criteria conflict when base rates differ; no single disparity number settles the assessment.
- The positive class is an adverse high-risk flag, so the selection-rate ratio is a flag-rate ratio; the four-fifths reference applies to favorable selections and is shown for scale, not as a legal test.
- Drift diagnostics compare distributions, not causes; a large PSI requires investigation, not automatic rejection.

## 7. Recommendation

Do not approve for use without remediation: one or more high-severity findings require resolution and revalidation.
