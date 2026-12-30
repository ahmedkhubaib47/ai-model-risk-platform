# AI Model Risk Platform

**Ahmed Khubaib — MS in Quantitative Risk Analysis and Management, Georgia State University (expected May 2027); BSc (Hons) Management Science, LUMS.**

Model validation toolkit in the spirit of SR 11-7: population drift,
calibration, group fairness, stability and sensitivity, and
champion–challenger benchmarking, assembled into a generated Markdown
validation report with pass/warn/fail findings.

## Abstract

This repository implements the quantitative core of an independent
model validation: Population Stability Index (PSI) and characteristic
stability with conventional bands, Kolmogorov–Smirnov and
Jensen–Shannon drift measures, calibration diagnostics (expected and
maximum calibration error, Brier score with Murphy's
reliability–resolution–uncertainty decomposition, logistic
recalibration slope and intercept), group fairness disparities with
bootstrap confidence intervals, perturbation and monotonicity
stability checks, partial-dependence sensitivity, covariate-shift
score stability, and champion–challenger benchmarking via the DeLong
test, a paired bootstrap, and McNemar's test. A report generator
organizes these diagnostics into an SR 11-7-structured validation
report (purpose and scope, conceptual soundness, outcomes analysis,
benchmarking, findings with severity, limitations, recommendation).
An end-to-end demo on seeded synthetic credit-risk-style data — a
logistic-regression champion, a gradient-boosting challenger, and a
deliberately drifted scoring window — exercises the full battery.
Every statistic is validated against an analytic or hand-computable
case in the test suite (41 tests).

## Contribution

- **Validation, not just evaluation.** Where a typical evaluation
  framework reports discrimination on one test set, this toolkit asks
  the validator's questions: Has the population moved? Are the
  probabilities calibrated? Do outcomes differ across groups, and
  with what uncertainty? How fragile are decisions to input noise and
  covariate shift? Does a challenger actually beat the champion, with
  a significance test rather than a leaderboard gap?
- **Statistics implemented from first principles** (DeLong structural
  components, Murphy decomposition, PSI/CSI, Jensen–Shannon) and
  checked against known values: PSI = 0 and JS = 0 for identical
  distributions, JS = ln 2 for disjoint support, the Brier
  decomposition identity to numerical precision, DeLong difference 0
  with p = 1 for identical models, ECE = 0 on a constructed perfectly
  calibrated forecast, and fairness disparities on a hand-computed
  two-group case.
- **A report generator, not a dashboard.** Diagnostics feed an
  SR 11-7-structured Markdown report with explicit thresholds,
  finding severities, and a recommendation rule, so the output is a
  reviewable validation artifact.
- **Honest uncertainty throughout.** Fairness disparities and the
  challenger AUC difference carry bootstrap intervals; calibration
  slope and intercept carry standard errors.

## Provenance

New work, December 2026 (v0.1.0, 2026-12-27). All demo data are
synthetic, generated in `src/ai_model_risk/demo.py` from a stated
logistic data-generating process with seed 20261227; no real
portfolio, employer, or customer data are used. Results below are
from running `scripts/run_validation.py` and are stored in
`results/metrics.json` and `results/validation_report.md`.

## Methods

### Drift (`drift.py`)

For reference proportions $e_k$ and current proportions $a_k$ in
reference-quantile bins,

$$\text{PSI} = \sum_k (a_k - e_k)\,\ln\frac{a_k}{e_k},$$

with proportions floored at $10^{-4}$. Applied to the score this is
the PSI; applied to one input characteristic it is the characteristic
stability index (CSI). Conventional bands: PSI < 0.10 stable,
0.10–0.25 moderate shift, > 0.25 large shift. The module also reports
the two-sample Kolmogorov–Smirnov statistic with p-value and the
Jensen–Shannon divergence
$\text{JS}(P,Q) = \tfrac12 \text{KL}(P\|M) + \tfrac12 \text{KL}(Q\|M)$,
$M = (P+Q)/2$, which lies in $[0, \ln 2]$ (reported normalized to
$[0,1]$ as well).

### Calibration (`calibration.py`)

ECE is the count-weighted mean per-bin gap
$|\bar p_k - \bar y_k|$; MCE is the largest such gap. The Brier score
is decomposed following Murphy (1973): for the binned forecast
(each forecast replaced by its bin mean),

$$\text{Brier} = \text{reliability} - \text{resolution} + \text{uncertainty},$$

with reliability $= \sum_k \frac{n_k}{N}(\bar p_k - \bar y_k)^2$,
resolution $= \sum_k \frac{n_k}{N}(\bar y_k - \bar y)^2$, and
uncertainty $= \bar y(1-\bar y)$. The identity is exact for the
binned forecast and is verified numerically in the tests; the raw
Brier score is reported alongside. Logistic recalibration fits
$\text{logit}\,P(y=1) = a + b\,\text{logit}(p)$ by Newton–Raphson;
a calibrated model has $a = 0$, $b = 1$.

### Fairness (`fairness.py`)

Per-group base rate, selection (flag) rate, true/false positive
rates, and positive predictive value, plus demographic parity
difference and ratio, equal opportunity difference, equalized odds
difference, and predictive parity difference (each a max-minus-min
spread across groups; the ratio is min/max selection rate).
Disparities carry nonparametric bootstrap percentile intervals
(500 replicates in the demo). These criteria generally cannot all
hold at once when base rates differ (Kleinberg, Mullainathan, and
Raghavan 2017; Chouldechova 2017), so they are reported together
with the base rates rather than collapsed into one score.

### Stability and sensitivity (`stability.py`)

Perturbation robustness adds Gaussian noise at a stated fraction of
each feature's standard deviation and measures the decision flip
rate, mean absolute probability change, and rank correlation.
Monotonicity checks sweep one feature over a grid (partial
dependence) and count steps against the expected direction.
Sensitivity ranks features by partial-dependence range between the
5th and 95th percentiles. Score stability under covariate shift
reports score PSI/KS and mean score change for named scenarios.

### Champion–challenger benchmarking (`challenger.py`)

The DeLong, DeLong, and Clarke-Pearson (1988) test compares two
correlated AUCs using structural components: with
$\psi(a,b) = 1, \tfrac12, 0$ for $a > b$, $a = b$, $a < b$, each
model's AUC is the mean of $\psi$ over positive–negative pairs, and
the covariance of the AUC estimators is $S_{10}/m + S_{01}/n$ from
the per-positive and per-negative component means. A stratified
paired bootstrap and McNemar's test (exact binomial and
continuity-corrected chi-square) provide complementary evidence:
ranking quality versus thresholded decision agreement.

### Report generation (`report.py`)

`generate_validation_report(metadata, diagnostics)` emits the
SR 11-7-structured report. `evaluate_findings` applies documented
default thresholds (for example PSI warn 0.10 / fail 0.25, ECE warn
0.05 / fail 0.10, selection-rate ratio warn below 0.90 / fail below
0.80, perturbation flip rate warn 0.02 / fail 0.05) and assigns
severities; any fail yields a "do not approve without remediation"
recommendation, warns yield "approve with conditions." These
thresholds are conventional heuristics — SR 11-7 prescribes no
numeric limits.

### Demo design (`demo.py`)

Synthetic credit-risk-style data: 12,000 training, 6,000 held-out,
and 6,000 drifted-window records; eight features (log income,
debt-to-income, utilization, delinquencies, credit history, age,
log loan amount, inquiries). The outcome follows a logistic process
with a utilization nonlinearity and a delinquency×utilization
interaction that the linear champion cannot represent exactly. A
synthetic segment shifts income, debt-to-income, and utilization
slightly (a proxy channel) but does not enter the outcome equation
and is not a model feature; it is used only for fairness testing.
The drifted window raises utilization (+0.14), debt-to-income
(+0.06), delinquencies, and inquiries, and lowers income. Champion:
logistic regression on standardized features. Challenger: histogram
gradient boosting. Operating threshold 0.30 for flag-rate, fairness,
and McNemar calculations; calibration uses 10 equal-count bins.

## Results

From `results/metrics.json` (seed 20261227). Base rates: training
0.162, held-out 0.154, drifted window 0.322.

**Benchmarking.** Champion AUC 0.7748 versus challenger 0.7655;
difference +0.0092 (DeLong SE 0.0025, z = 3.66, p = 0.00025, 95% CI
[0.0043, 0.0142]; paired bootstrap 95% CI [0.0042, 0.0148]).
Benchmarking therefore supports retaining the champion: the
challenger does not gain from the nonlinearity in this DGP at this
sample size. At the 0.30 threshold the models' correct/incorrect
split is not significantly different (McNemar discordant pairs 125
versus 143, exact p = 0.299) — ranking and thresholded accuracy are
different questions, and the report keeps both.

**Calibration (held-out).** ECE 0.0119, MCE 0.0272, Brier score
0.1081 with reliability 0.0002, resolution 0.0201, and uncertainty
0.1299 (binned Brier 0.1101 = 0.0002 − 0.0201 + 0.1299).
Recalibration intercept −0.037 (SE 0.066) and slope 1.015
(SE 0.039), both consistent with a calibrated model.

**Drift (training reference versus drifted window).** Score PSI
0.748, utilization PSI 0.420, and debt-to-income PSI 0.300 — all in
the large-shift band, as designed — with inquiries at 0.158
(moderate) and the remaining characteristics stable (PSI ≤ 0.097;
age, loan amount, and credit history below 0.002, KS p > 0.47). The
diagnostics separate the shifted characteristics from the stable
ones rather than alarming uniformly.

**Fairness (threshold 0.30).** Segment base rates 0.137 (A, n =
3,342) and 0.175 (B, n = 2,658); flag rates 0.126 and 0.165.
Demographic parity difference 0.0389 (95% CI [0.0208, 0.0574]),
flag-rate ratio 0.765 (CI [0.674, 0.864]), equal opportunity and
equalized odds differences 0.0370 (CI [0.0019, 0.1060]), predictive
parity difference 0.0285 (CI [0.0020, 0.0933]). Only the ratio
breaches its fail threshold; note the positive class is an adverse
high-risk flag, so this is a flag-rate ratio, and the four-fifths
reference (which concerns favorable selections) is shown for scale,
not as a legal test. The disparity is consistent with the proxy
channel built into the DGP plus differing base rates.

**Stability.** At 5% feature noise the mean decision flip rate is
0.0090, mean absolute probability change 0.0050, and mean rank
correlation 0.9986. Monotonicity holds for utilization and
debt-to-income (increasing) and log income (decreasing), with zero
violating grid steps. Partial-dependence ranges rank utilization
(0.231) and delinquencies (0.213) as the most influential features
and age (0.028) as the least. Under a mild adverse shift the score
PSI is 0.083 (stable band) with mean score +0.039; under a severe
shift score PSI is 0.985 with mean score +0.164.

**Report outcome.** 19 findings: 14 pass, 1 warn (inquiries PSI),
4 fail (score, utilization, and debt-to-income PSI in the drifted
window, and the flag-rate ratio). The generated recommendation is
therefore "do not approve without remediation" for the drifted
population — the intended demonstration that the workflow detects a
population the model was not developed on, even while calibration
and benchmarking on the in-distribution window are clean. The full
report is in `results/validation_report.md`.

## Reproducibility

```bash
pip install -r requirements.txt
python scripts/run_validation.py   # writes results/metrics.json and results/validation_report.md
python -m pytest                   # 41 tests
```

Python 3.10+; dependencies are NumPy, SciPy, and scikit-learn only.
No paid APIs or services. The demo is seeded (20261227) and runs in
well under a minute.

## Limitations

- **Synthetic demo.** The data-generating process is known and
  benign; results demonstrate the workflow and its detection
  behavior, not performance on any real portfolio. Real validation
  additionally requires data-lineage review, outcome-definition and
  reject-inference scrutiny, and legally appropriate group
  definitions for fairness testing.
- **Thresholds are conventions.** PSI bands, the 0.80 ratio
  reference, and the ECE/flip-rate cutoffs are heuristics with a
  history in credit scoring and fairness practice; SR 11-7 requires
  effective challenge, not these numbers. Thresholds should be set
  per model, materiality, and use.
- **Fairness trade-offs are real.** With unequal base rates,
  demographic parity, equalized odds, and predictive parity cannot
  generally hold simultaneously; choosing which criterion governs is
  a policy and legal decision the metrics inform but do not make.
- **Drift measures describe, they do not explain.** A large PSI
  signals that the current population differs from the development
  population; whether that invalidates the model depends on the
  cause, the affected segments, and outcomes analysis on the new
  population.
- **Scope.** Binary probabilistic classifiers only; no multiclass,
  regression, or time-to-event validation, and no causal or
  counterfactual fairness analysis. The DeLong implementation is
  O(m·n) in positives × negatives, adequate for validation samples
  up to tens of thousands but not for streaming-scale scoring.

## References

- Board of Governors of the Federal Reserve System and Office of the
  Comptroller of the Currency. 2011. *Supervisory Guidance on Model
  Risk Management.* SR 11-7 / OCC Bulletin 2011-12.
- DeLong, E. R., DeLong, D. M., and Clarke-Pearson, D. L. 1988.
  "Comparing the Areas under Two or More Correlated Receiver
  Operating Characteristic Curves: A Nonparametric Approach."
  *Biometrics* 44(3): 837–845.
- Murphy, A. H. 1973. "A New Vector Partition of the Probability
  Score." *Journal of Applied Meteorology* 12(4): 595–600.
- Brier, G. W. 1950. "Verification of Forecasts Expressed in Terms
  of Probability." *Monthly Weather Review* 78(1): 1–3.
- Siddiqi, N. 2006. *Credit Risk Scorecards: Developing and
  Implementing Intelligent Credit Scoring.* Wiley. (PSI/CSI bands.)
- Lin, J. 1991. "Divergence Measures Based on the Shannon Entropy."
  *IEEE Transactions on Information Theory* 37(1): 145–151.
- McNemar, Q. 1947. "Note on the Sampling Error of the Difference
  between Correlated Proportions or Percentages." *Psychometrika*
  12(2): 153–157.
- Kleinberg, J., Mullainathan, S., and Raghavan, M. 2017.
  "Inherent Trade-Offs in the Fair Determination of Risk Scores."
  *Proceedings of Innovations in Theoretical Computer Science.*
- Chouldechova, A. 2017. "Fair Prediction with Disparate Impact: A
  Study of Bias in Recidivism Prediction Instruments." *Big Data*
  5(2): 153–163.
- Hardt, M., Price, E., and Srebro, N. 2016. "Equality of
  Opportunity in Supervised Learning." *Advances in Neural
  Information Processing Systems* 29.
- Steyerberg, E. W., et al. 2010. "Assessing the Performance of
  Prediction Models: A Framework for Traditional and Novel
  Measures." *Epidemiology* 21(1): 128–138. (Calibration slope.)

## Citation

```bibtex
@software{khubaib_ai_model_risk_platform_2026,
  author  = {Khubaib, Ahmed},
  title   = {AI Model Risk Platform: Drift, Calibration, Fairness,
             Stability, and Champion--Challenger Validation},
  version = {0.1.0},
  year    = {2026},
  note    = {SR 11-7-style model validation toolkit with synthetic-data demo}
}
```

See `CITATION.cff` for machine-readable citation metadata.

## License

Code: MIT — see `LICENSE`.
