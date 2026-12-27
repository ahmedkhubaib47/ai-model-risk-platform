"""Model risk validation toolkit: drift, calibration, fairness,
stability, champion-challenger benchmarking, and SR 11-7-style
validation report generation."""

from .calibration import (
    brier_decomposition,
    brier_score,
    calibration_report,
    calibration_slope_intercept,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_table,
)
from .challenger import (
    auc_score,
    delong_test,
    mcnemar_test,
    paired_bootstrap_auc_diff,
)
from .drift import (
    characteristic_stability_index,
    drift_report,
    jensen_shannon_divergence,
    jensen_shannon_from_samples,
    kolmogorov_smirnov,
    population_stability_index,
    psi_band,
)
from .fairness import disparity_metrics, fairness_report, group_metrics
from .report import (
    DEFAULT_THRESHOLDS,
    evaluate_findings,
    generate_validation_report,
)
from .stability import (
    monotonicity_check,
    partial_dependence,
    perturbation_robustness,
    score_stability_under_shift,
    sensitivity_summary,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_THRESHOLDS",
    "auc_score",
    "brier_decomposition",
    "brier_score",
    "calibration_report",
    "calibration_slope_intercept",
    "characteristic_stability_index",
    "delong_test",
    "disparity_metrics",
    "drift_report",
    "evaluate_findings",
    "expected_calibration_error",
    "fairness_report",
    "generate_validation_report",
    "group_metrics",
    "jensen_shannon_divergence",
    "jensen_shannon_from_samples",
    "kolmogorov_smirnov",
    "maximum_calibration_error",
    "mcnemar_test",
    "monotonicity_check",
    "paired_bootstrap_auc_diff",
    "partial_dependence",
    "perturbation_robustness",
    "population_stability_index",
    "psi_band",
    "reliability_table",
    "score_stability_under_shift",
    "sensitivity_summary",
]
