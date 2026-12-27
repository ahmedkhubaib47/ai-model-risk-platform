"""Group fairness diagnostics with bootstrap uncertainty.

Metrics: demographic (statistical) parity difference and ratio, equal
opportunity difference, equalized odds difference, and predictive
parity difference. These criteria generally cannot all hold at once
when base rates differ across groups (Kleinberg, Mullainathan, and
Raghavan 2017; Chouldechova 2017); the report therefore presents them
side by side rather than as a single pass/fail score.
"""

from __future__ import annotations

import numpy as np


def _validate(y_true, y_pred, groups):
    y = np.asarray(y_true).ravel()
    pred = np.asarray(y_pred).ravel()
    g = np.asarray(groups).ravel()
    if not (len(y) == len(pred) == len(g)) or len(y) == 0:
        raise ValueError("y_true, y_pred, and groups must be nonempty and aligned")
    if not np.all(np.isin(y, [0, 1])) or not np.all(np.isin(pred, [0, 1])):
        raise ValueError("y_true and y_pred must be binary (0/1)")
    return y.astype(int), pred.astype(int), g


def group_metrics(y_true, y_pred, groups):
    """Per-group confusion-matrix rates. Rates with a zero denominator
    are reported as None rather than silently set to zero."""
    y, pred, g = _validate(y_true, y_pred, groups)
    out = {}
    for label in sorted(np.unique(g), key=str):
        mask = g == label
        yg, pg = y[mask], pred[mask]
        tp = int(np.sum((yg == 1) & (pg == 1)))
        fp = int(np.sum((yg == 0) & (pg == 1)))
        tn = int(np.sum((yg == 0) & (pg == 0)))
        fn = int(np.sum((yg == 1) & (pg == 0)))

        def rate(num, den):
            return float(num / den) if den > 0 else None

        out[str(label)] = {
            "n": int(mask.sum()),
            "base_rate": float(yg.mean()),
            "selection_rate": float(pg.mean()),
            "true_positive_rate": rate(tp, tp + fn),
            "false_positive_rate": rate(fp, fp + tn),
            "positive_predictive_value": rate(tp, tp + fp),
            "accuracy": float(np.mean(yg == pg)),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
        }
    return out


def _spread(values):
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return None
    return float(max(vals) - min(vals))


def disparity_metrics(y_true, y_pred, groups):
    """Headline disparity measures across groups (max minus min, and
    min/max ratio for selection rates)."""
    gm = group_metrics(y_true, y_pred, groups)
    selection = [v["selection_rate"] for v in gm.values()]
    tpr = [v["true_positive_rate"] for v in gm.values()]
    fpr = [v["false_positive_rate"] for v in gm.values()]
    ppv = [v["positive_predictive_value"] for v in gm.values()]
    tpr_diff = _spread(tpr)
    fpr_diff = _spread(fpr)
    odds = None
    if tpr_diff is not None and fpr_diff is not None:
        odds = float(max(tpr_diff, fpr_diff))
    ratio = None
    if selection and max(selection) > 0:
        ratio = float(min(selection) / max(selection))
    return {
        "demographic_parity_difference": _spread(selection),
        "demographic_parity_ratio": ratio,
        "equal_opportunity_difference": tpr_diff,
        "equalized_odds_difference": odds,
        "predictive_parity_difference": _spread(ppv),
    }


def fairness_report(y_true, y_pred, groups, n_bootstrap=1000, seed=20261227,
                    confidence=0.95):
    """Per-group metrics and disparities with nonparametric bootstrap
    percentile confidence intervals (rows resampled with replacement)."""
    y, pred, g = _validate(y_true, y_pred, groups)
    point = disparity_metrics(y, pred, g)
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = {key: [] for key in point}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        # Skip resamples that drop a group entirely.
        if len(np.unique(g[idx])) < len(np.unique(g)):
            continue
        rep = disparity_metrics(y[idx], pred[idx], g[idx])
        for key, value in rep.items():
            if value is not None:
                boot[key].append(value)
    alpha = 1.0 - confidence
    intervals = {}
    for key, values in boot.items():
        if len(values) >= 20:
            lo, hi = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
            intervals[key] = {
                "estimate": point[key],
                "ci_lower": float(lo),
                "ci_upper": float(hi),
                "n_bootstrap_used": len(values),
            }
        else:
            intervals[key] = {
                "estimate": point[key],
                "ci_lower": None,
                "ci_upper": None,
                "n_bootstrap_used": len(values),
            }
    return {
        "groups": group_metrics(y, pred, g),
        "disparities": intervals,
        "confidence_level": confidence,
    }
