"""Champion-challenger benchmarking statistics.

Implements the DeLong, DeLong, and Clarke-Pearson (1988) test for the
difference between two correlated AUCs via structural components, a
paired (stratified) bootstrap for the AUC difference, and McNemar's
test for paired classification disagreement.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _validate(y_true, *score_arrays, require_both_classes=True):
    y = np.asarray(y_true).ravel()
    if y.size == 0 or not np.all(np.isin(y, [0, 1])):
        raise ValueError("y_true must be nonempty and binary (0/1)")
    if require_both_classes and len(np.unique(y)) < 2:
        raise ValueError("y_true must contain both classes")
    scores = []
    for s in score_arrays:
        arr = np.asarray(s, dtype=float).ravel()
        if arr.shape != y.shape:
            raise ValueError("score arrays must align with y_true")
        scores.append(arr)
    return y.astype(int), scores


def auc_score(y_true, y_score):
    """Area under the ROC curve via the Mann-Whitney rank statistic,
    with average ranks for ties."""
    y, (s,) = _validate(y_true, y_score)
    ranks = stats.rankdata(s)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _structural_components(y, scores_list):
    """DeLong structural components V10 (per positive) and V01 (per
    negative) for each model, plus the AUC vector.

    For positive i and negative j, psi(a, b) = 1 if a > b, 0.5 if
    a = b, else 0. V10_i is the mean of psi over negatives; V01_j is
    the mean of psi over positives.
    """
    pos_idx = y == 1
    neg_idx = y == 0
    v10_list, v01_list, aucs = [], [], []
    for s in scores_list:
        pos = s[pos_idx][:, None]          # m x 1
        neg = s[neg_idx][None, :]          # 1 x n
        psi = (pos > neg).astype(float) + 0.5 * (pos == neg)
        v10_list.append(psi.mean(axis=1))
        v01_list.append(psi.mean(axis=0))
        aucs.append(float(psi.mean()))
    return np.array(aucs), np.array(v10_list), np.array(v01_list)


def delong_test(y_true, scores_a, scores_b, confidence=0.95):
    """DeLong test of H0: AUC_a = AUC_b for paired scores.

    Returns both AUCs, the difference (a - b), its standard error, the
    z statistic, the two-sided p-value, and a Wald confidence interval
    for the difference. Identical score vectors give difference 0 and
    p-value 1 by construction.
    """
    y, scores = _validate(y_true, scores_a, scores_b)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    aucs, v10, v01 = _structural_components(y, scores)
    # Covariance of the AUC estimators: S10/m + S01/n (DeLong et al.).
    s10 = np.cov(v10, ddof=1) if n_pos > 1 else np.zeros((2, 2))
    s01 = np.cov(v01, ddof=1) if n_neg > 1 else np.zeros((2, 2))
    cov = s10 / n_pos + s01 / n_neg
    contrast = np.array([1.0, -1.0])
    diff = float(aucs[0] - aucs[1])
    var = float(contrast @ cov @ contrast)
    if var <= 0.0:
        # Degenerate case (e.g. identical models): no sampling
        # variability in the difference.
        return {
            "auc_a": float(aucs[0]),
            "auc_b": float(aucs[1]),
            "difference": diff,
            "std_error": 0.0,
            "z_statistic": 0.0,
            "p_value": 1.0 if diff == 0.0 else 0.0,
            "ci_lower": diff,
            "ci_upper": diff,
            "n_positive": n_pos,
            "n_negative": n_neg,
        }
    se = float(np.sqrt(var))
    z = diff / se
    p_value = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    crit = float(stats.norm.ppf(0.5 + confidence / 2.0))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "difference": diff,
        "std_error": se,
        "z_statistic": float(z),
        "p_value": p_value,
        "ci_lower": float(diff - crit * se),
        "ci_upper": float(diff + crit * se),
        "n_positive": n_pos,
        "n_negative": n_neg,
    }


def paired_bootstrap_auc_diff(y_true, scores_a, scores_b, n_bootstrap=1000,
                              seed=20261227, confidence=0.95):
    """Paired bootstrap CI for AUC_a - AUC_b.

    Resampling is stratified by class so every replicate retains both
    classes; the same resampled rows are scored by both models, which
    preserves the pairing.
    """
    y, (a, b) = _validate(y_true, scores_a, scores_b)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    diffs = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        diffs[i] = auc_score(y[idx], a[idx]) - auc_score(y[idx], b[idx])
    alpha = 1.0 - confidence
    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    observed = auc_score(y, a) - auc_score(y, b)
    # Two-sided bootstrap p-value against a zero difference.
    p_value = float(2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return {
        "difference": float(observed),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "bootstrap_std_error": float(diffs.std(ddof=1)),
        "p_value": min(p_value, 1.0),
        "n_bootstrap": int(n_bootstrap),
    }


def mcnemar_test(y_true, pred_a, pred_b):
    """McNemar's test on paired binary predictions.

    b counts cases model A gets right and B gets wrong; c the reverse.
    Reports the exact two-sided binomial p-value and the chi-square
    statistic with continuity correction.
    """
    y, (a, b_pred) = _validate(y_true, pred_a, pred_b, require_both_classes=False)
    a_correct = (a == y)
    b_correct = (b_pred == y)
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    discordant = b + c
    if discordant == 0:
        return {
            "b_a_right_b_wrong": b,
            "c_a_wrong_b_right": c,
            "chi_square_cc": 0.0,
            "p_value_chi_square": 1.0,
            "p_value_exact": 1.0,
        }
    chi2 = (abs(b - c) - 1.0) ** 2 / discordant
    exact = stats.binomtest(min(b, c), discordant, 0.5, alternative="two-sided")
    return {
        "b_a_right_b_wrong": b,
        "c_a_wrong_b_right": c,
        "chi_square_cc": float(chi2),
        "p_value_chi_square": float(1.0 - stats.chi2.cdf(chi2, df=1)),
        "p_value_exact": float(exact.pvalue),
    }
