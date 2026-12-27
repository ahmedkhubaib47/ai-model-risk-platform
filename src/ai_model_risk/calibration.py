"""Calibration diagnostics for probabilistic classifiers.

Includes the expected and maximum calibration error (ECE/MCE), the
Brier score with Murphy's (1973) reliability-resolution-uncertainty
decomposition, logistic recalibration slope and intercept, and a
reliability table.
"""

from __future__ import annotations

import numpy as np


def _validate(y_true, y_prob):
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    if y.shape != p.shape or y.size == 0:
        raise ValueError("y_true and y_prob must be nonempty and equally sized")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("y_true must be binary (0/1)")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("y_prob must lie in [0, 1]")
    return y, p


def _bin_assignments(p, n_bins, strategy):
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1)))
        if edges.size < 3:
            edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    edges[0] = -np.inf
    edges[-1] = np.inf
    idx = np.digitize(p, edges[1:-1], right=False)
    return idx, edges


def reliability_table(y_true, y_prob, n_bins=10, strategy="uniform"):
    """Per-bin mean forecast, observed frequency, and count."""
    y, p = _validate(y_true, y_prob)
    idx, edges = _bin_assignments(p, n_bins, strategy)
    rows = []
    for k in range(len(edges) - 1):
        mask = idx == k
        count = int(mask.sum())
        rows.append(
            {
                "bin": k,
                "count": count,
                "mean_forecast": float(p[mask].mean()) if count else None,
                "observed_frequency": float(y[mask].mean()) if count else None,
                "gap": float(abs(p[mask].mean() - y[mask].mean())) if count else None,
            }
        )
    return rows


def expected_calibration_error(y_true, y_prob, n_bins=10, strategy="uniform"):
    """ECE: count-weighted mean |mean forecast - observed frequency|."""
    y, p = _validate(y_true, y_prob)
    table = reliability_table(y, p, n_bins=n_bins, strategy=strategy)
    n = len(y)
    return float(
        sum(row["count"] / n * row["gap"] for row in table if row["count"] > 0)
    )


def maximum_calibration_error(y_true, y_prob, n_bins=10, strategy="uniform"):
    """MCE: largest per-bin calibration gap among nonempty bins."""
    table = reliability_table(y_true, y_prob, n_bins=n_bins, strategy=strategy)
    gaps = [row["gap"] for row in table if row["count"] > 0]
    return float(max(gaps)) if gaps else 0.0


def brier_score(y_true, y_prob):
    """Mean squared error of the probabilistic forecast."""
    y, p = _validate(y_true, y_prob)
    return float(np.mean((p - y) ** 2))


def brier_decomposition(y_true, y_prob, n_bins=10, strategy="uniform"):
    """Murphy (1973) decomposition of the binned Brier score.

    Forecasts are grouped into bins and each forecast is replaced by its
    bin mean p_k. For that binned forecast the identity

        Brier = reliability - resolution + uncertainty

    holds exactly, where, with n_k observations in bin k, observed
    frequency o_k, and overall base rate o_bar:

        reliability = sum_k (n_k/N) (p_k - o_k)^2
        resolution  = sum_k (n_k/N) (o_k - o_bar)^2
        uncertainty = o_bar (1 - o_bar)

    The raw (unbinned) Brier score is reported alongside; it differs
    from the binned value by within-bin forecast variance.
    """
    y, p = _validate(y_true, y_prob)
    idx, edges = _bin_assignments(p, n_bins, strategy)
    n = len(y)
    base_rate = float(y.mean())
    reliability = 0.0
    resolution = 0.0
    binned = np.empty_like(p)
    for k in range(len(edges) - 1):
        mask = idx == k
        count = int(mask.sum())
        if count == 0:
            continue
        p_k = float(p[mask].mean())
        o_k = float(y[mask].mean())
        binned[mask] = p_k
        reliability += (count / n) * (p_k - o_k) ** 2
        resolution += (count / n) * (o_k - base_rate) ** 2
    uncertainty = base_rate * (1.0 - base_rate)
    return {
        "brier_score": float(np.mean((p - y) ** 2)),
        "brier_binned": float(np.mean((binned - y) ** 2)),
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "base_rate": base_rate,
        "n_bins": int(len(edges) - 1),
    }


def calibration_slope_intercept(y_true, y_prob, eps=1e-6):
    """Logistic recalibration: logit(P(y=1)) = a + b * logit(p).

    A well-calibrated model has intercept a = 0 and slope b = 1.
    Fitted by Newton-Raphson (IRLS) without regularization.
    """
    y, p = _validate(y_true, y_prob)
    p_clip = np.clip(p, eps, 1.0 - eps)
    x = np.log(p_clip / (1.0 - p_clip))
    design = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(100):
        eta = design @ beta
        mu = 1.0 / (1.0 + np.exp(-eta))
        weights = np.maximum(mu * (1.0 - mu), 1e-12)
        grad = design.T @ (y - mu)
        hess = (design * weights[:, None]).T @ design
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    eta = design @ beta
    mu = 1.0 / (1.0 + np.exp(-eta))
    weights = np.maximum(mu * (1.0 - mu), 1e-12)
    hess = (design * weights[:, None]).T @ design
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.diag(cov))
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "intercept_se": float(se[0]),
        "slope_se": float(se[1]),
    }


def calibration_report(y_true, y_prob, n_bins=10, strategy="uniform"):
    """Bundle of calibration diagnostics for reporting."""
    y, p = _validate(y_true, y_prob)
    decomp = brier_decomposition(y, p, n_bins=n_bins, strategy=strategy)
    slope = calibration_slope_intercept(y, p)
    return {
        "ece": expected_calibration_error(y, p, n_bins=n_bins, strategy=strategy),
        "mce": maximum_calibration_error(y, p, n_bins=n_bins, strategy=strategy),
        **decomp,
        **{f"calibration_{k}": v for k, v in slope.items()},
        "reliability_table": reliability_table(
            y, p, n_bins=n_bins, strategy=strategy
        ),
    }
