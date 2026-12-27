"""Stability and sensitivity diagnostics.

Covers perturbation robustness (how often small input noise flips the
decision), monotonicity checks against expected directional effects,
partial-dependence-style sensitivity summaries, and score-distribution
stability under covariate-shift scenarios.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from .drift import kolmogorov_smirnov, population_stability_index, psi_band


def _validate_X(X):
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("X must be a nonempty 2-D array")
    return arr


def perturbation_robustness(predict_fn, X, noise_fraction=0.05, n_repeats=20,
                            threshold=0.5, seed=20261227):
    """Decision flip rate under Gaussian feature noise.

    Each feature is perturbed with noise of standard deviation
    ``noise_fraction`` times that feature's sample standard deviation.
    Reports the mean fraction of decisions that flip at ``threshold``,
    the mean absolute probability change, and the Spearman rank
    correlation between baseline and perturbed scores.
    """
    X = _validate_X(X)
    rng = np.random.default_rng(seed)
    baseline = np.asarray(predict_fn(X), dtype=float)
    baseline_decision = baseline >= threshold
    scales = X.std(axis=0, ddof=1)
    scales = np.where(scales > 0, scales, 1.0)
    flip_rates, prob_changes, rank_corrs = [], [], []
    for _ in range(n_repeats):
        noise = rng.normal(0.0, 1.0, size=X.shape) * (noise_fraction * scales)
        perturbed = np.asarray(predict_fn(X + noise), dtype=float)
        flip_rates.append(float(np.mean((perturbed >= threshold) != baseline_decision)))
        prob_changes.append(float(np.mean(np.abs(perturbed - baseline))))
        rank_corrs.append(float(stats.spearmanr(baseline, perturbed).statistic))
    return {
        "noise_fraction": float(noise_fraction),
        "n_repeats": int(n_repeats),
        "threshold": float(threshold),
        "mean_flip_rate": float(np.mean(flip_rates)),
        "max_flip_rate": float(np.max(flip_rates)),
        "mean_abs_probability_change": float(np.mean(prob_changes)),
        "mean_rank_correlation": float(np.mean(rank_corrs)),
    }


def partial_dependence(predict_fn, X, feature_index, grid):
    """Partial dependence of the mean prediction on one feature:
    PD(v) = mean_i f(x_i with feature set to v)."""
    X = _validate_X(X)
    grid = np.asarray(grid, dtype=float).ravel()
    values = []
    for v in grid:
        X_mod = X.copy()
        X_mod[:, feature_index] = v
        values.append(float(np.mean(predict_fn(X_mod))))
    return {"grid": grid.tolist(), "partial_dependence": values}


def monotonicity_check(predict_fn, X, feature_index, grid, direction="increasing"):
    """Check whether the partial dependence moves in the expected
    direction. Returns the fraction of adjacent grid steps consistent
    with ``direction`` and the number of violations."""
    if direction not in ("increasing", "decreasing"):
        raise ValueError("direction must be 'increasing' or 'decreasing'")
    pd_result = partial_dependence(predict_fn, X, feature_index, grid)
    values = np.array(pd_result["partial_dependence"])
    steps = np.diff(values)
    tol = 1e-12
    if direction == "increasing":
        consistent = steps >= -tol
    else:
        consistent = steps <= tol
    return {
        "feature_index": int(feature_index),
        "direction": direction,
        "grid": pd_result["grid"],
        "partial_dependence": pd_result["partial_dependence"],
        "consistent_fraction": float(np.mean(consistent)) if len(steps) else 1.0,
        "n_violations": int(np.sum(~consistent)),
        "is_monotonic": bool(np.all(consistent)),
    }


def sensitivity_summary(predict_fn, X, feature_names, n_grid=10):
    """Partial-dependence range per feature as a sensitivity ranking.

    For each feature, the partial dependence is evaluated on a quantile
    grid between the 5th and 95th percentiles; the range (max - min) of
    the mean prediction summarizes that feature's influence.
    """
    X = _validate_X(X)
    if len(feature_names) != X.shape[1]:
        raise ValueError("feature_names must match the columns of X")
    rows = []
    for j, name in enumerate(feature_names):
        grid = np.unique(np.quantile(X[:, j], np.linspace(0.05, 0.95, n_grid)))
        pd_result = partial_dependence(predict_fn, X, j, grid)
        values = np.array(pd_result["partial_dependence"])
        rows.append(
            {
                "feature": name,
                "pd_range": float(values.max() - values.min()),
                "pd_at_low": float(values[0]),
                "pd_at_high": float(values[-1]),
                "direction": "increasing" if values[-1] >= values[0] else "decreasing",
            }
        )
    rows.sort(key=lambda r: r["pd_range"], reverse=True)
    return rows


def score_stability_under_shift(predict_fn, X_baseline, scenarios):
    """Score-distribution stability under covariate-shift scenarios.

    ``scenarios`` maps a scenario name to a shifted feature matrix.
    For each scenario the score PSI and KS statistic against the
    baseline scores are reported, together with the mean score change.
    """
    X_baseline = _validate_X(X_baseline)
    baseline_scores = np.asarray(predict_fn(X_baseline), dtype=float)
    rows = []
    for name, X_shifted in scenarios.items():
        shifted_scores = np.asarray(predict_fn(_validate_X(X_shifted)), dtype=float)
        psi = population_stability_index(baseline_scores, shifted_scores)
        ks = kolmogorov_smirnov(baseline_scores, shifted_scores)
        rows.append(
            {
                "scenario": name,
                "score_psi": psi,
                "score_psi_band": psi_band(psi),
                "ks_statistic": ks["statistic"],
                "ks_p_value": ks["p_value"],
                "baseline_mean_score": float(baseline_scores.mean()),
                "scenario_mean_score": float(shifted_scores.mean()),
                "mean_score_change": float(shifted_scores.mean() - baseline_scores.mean()),
            }
        )
    return rows
