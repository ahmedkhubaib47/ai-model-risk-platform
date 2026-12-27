# Changelog

## v0.1.0 — 2026-12-27

Initial release.

- Drift diagnostics: Population Stability Index with conventional
  bands, characteristic stability index, Kolmogorov-Smirnov test,
  Jensen-Shannon divergence.
- Calibration: ECE/MCE, Brier score with Murphy
  reliability-resolution-uncertainty decomposition, logistic
  recalibration slope and intercept, reliability table.
- Fairness: demographic parity difference/ratio, equal opportunity,
  equalized odds, and predictive parity differences with bootstrap
  confidence intervals.
- Stability: perturbation robustness, monotonicity checks,
  partial-dependence sensitivity summary, score stability under
  covariate-shift scenarios.
- Champion-challenger benchmarking: DeLong AUC test, paired bootstrap
  AUC difference, McNemar test.
- SR 11-7-style Markdown validation report generator with
  pass/warn/fail findings and severity.
- End-to-end demo on seeded synthetic credit-risk-style data with a
  drifted scoring window; results written to `results/`.
