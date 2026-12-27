"""Population drift diagnostics.

Implements the Population Stability Index (PSI), the characteristic
stability index (CSI, the same statistic applied feature by feature),
the two-sample Kolmogorov-Smirnov test, and the Jensen-Shannon
divergence. PSI bands used here (< 0.10 stable, 0.10-0.25 moderate
shift, > 0.25 large shift) are the conventional credit-scoring
heuristics; they are not regulatory thresholds.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _as_1d(x, name):
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _bin_proportions(expected, actual, bins):
    """Proportions of expected/actual in quantile bins of ``expected``."""
    if bins < 2:
        raise ValueError("bins must be at least 2")
    edges = np.quantile(expected, np.linspace(0.0, 1.0, bins + 1))
    edges = np.unique(edges)
    if edges.size < 3:
        # Degenerate reference (nearly constant): fall back to a single
        # split at the median so the statistic remains defined.
        med = np.median(expected)
        edges = np.array([-np.inf, med, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    return exp_counts / exp_counts.sum(), act_counts / act_counts.sum(), edges


def population_stability_index(expected, actual, bins=10, epsilon=1e-4):
    """Population Stability Index between a reference and a new sample.

    PSI = sum_k (a_k - e_k) * ln(a_k / e_k), where e_k and a_k are the
    reference and actual proportions in bin k. Bins are quantiles of the
    reference sample. Proportions are floored at ``epsilon`` to keep the
    logarithm finite for empty bins.
    """
    exp = _as_1d(expected, "expected")
    act = _as_1d(actual, "actual")
    e_prop, a_prop, _ = _bin_proportions(exp, act, bins)
    e_prop = np.maximum(e_prop, epsilon)
    a_prop = np.maximum(a_prop, epsilon)
    return float(np.sum((a_prop - e_prop) * np.log(a_prop / e_prop)))


def psi_band(psi):
    """Conventional interpretation band for a PSI value."""
    if psi < 0.10:
        return "stable"
    if psi < 0.25:
        return "moderate shift"
    return "large shift"


def characteristic_stability_index(expected, actual, bins=10, epsilon=1e-4):
    """Characteristic stability index for a single model characteristic.

    CSI applies the PSI formula to one input characteristic rather than
    to the model score; the computation is identical.
    """
    return population_stability_index(expected, actual, bins=bins, epsilon=epsilon)


def kolmogorov_smirnov(expected, actual):
    """Two-sample Kolmogorov-Smirnov statistic and p-value."""
    exp = _as_1d(expected, "expected")
    act = _as_1d(actual, "actual")
    result = stats.ks_2samp(exp, act)
    return {"statistic": float(result.statistic), "p_value": float(result.pvalue)}


def jensen_shannon_divergence(p, q):
    """Jensen-Shannon divergence between two discrete distributions.

    JS(P, Q) = 0.5 * KL(P || M) + 0.5 * KL(Q || M), M = (P + Q) / 2,
    with natural logarithms. The value lies in [0, ln 2]; it is 0 if and
    only if P = Q and ln 2 for distributions with disjoint support.
    Inputs are normalized to sum to one.
    """
    p = _as_1d(p, "p")
    q = _as_1d(q, "q")
    if p.shape != q.shape:
        raise ValueError("p and q must have the same length")
    if np.any(p < 0) or np.any(q < 0):
        raise ValueError("probabilities must be nonnegative")
    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("probabilities must have positive total mass")
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def jensen_shannon_from_samples(expected, actual, bins=10):
    """Jensen-Shannon divergence between two samples, binned on the
    reference quantiles. Also returns the value normalized by ln 2,
    which lies in [0, 1]."""
    exp = _as_1d(expected, "expected")
    act = _as_1d(actual, "actual")
    e_prop, a_prop, _ = _bin_proportions(exp, act, bins)
    js = jensen_shannon_divergence(e_prop, a_prop)
    return {"js_divergence": float(js), "js_normalized": float(js / np.log(2.0))}


def drift_report(reference, current, bins=10):
    """Per-variable drift table.

    ``reference`` and ``current`` are mappings of variable name to a
    one-dimensional array. Returns a list of dicts, one per variable,
    sorted by PSI descending.
    """
    rows = []
    for name in reference:
        if name not in current:
            raise ValueError(f"{name!r} missing from current sample")
        psi = population_stability_index(reference[name], current[name], bins=bins)
        ks = kolmogorov_smirnov(reference[name], current[name])
        js = jensen_shannon_from_samples(reference[name], current[name], bins=bins)
        rows.append(
            {
                "variable": name,
                "psi": psi,
                "psi_band": psi_band(psi),
                "ks_statistic": ks["statistic"],
                "ks_p_value": ks["p_value"],
                "js_divergence": js["js_divergence"],
                "js_normalized": js["js_normalized"],
                "reference_mean": float(np.mean(reference[name])),
                "current_mean": float(np.mean(current[name])),
            }
        )
    rows.sort(key=lambda r: r["psi"], reverse=True)
    return rows
