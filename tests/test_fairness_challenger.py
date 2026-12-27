import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ai_model_risk.challenger import (
    auc_score,
    delong_test,
    mcnemar_test,
    paired_bootstrap_auc_diff,
)
from ai_model_risk.fairness import disparity_metrics, fairness_report, group_metrics


def constructed_fairness_case():
    """Two groups with hand-computable rates.

    Group A (n=100): 50 positives, predictions select 40 (30 TP, 10 FP).
      selection 0.40, TPR 0.60, FPR 0.20, PPV 0.75.
    Group B (n=100): 50 positives, predictions select 20 (15 TP, 5 FP).
      selection 0.20, TPR 0.30, FPR 0.10, PPV 0.75.
    """
    y_a = np.array([1] * 50 + [0] * 50)
    pred_a = np.array([1] * 30 + [0] * 20 + [1] * 10 + [0] * 40)
    y_b = np.array([1] * 50 + [0] * 50)
    pred_b = np.array([1] * 15 + [0] * 35 + [1] * 5 + [0] * 45)
    y = np.concatenate([y_a, y_b])
    pred = np.concatenate([pred_a, pred_b])
    groups = np.array(["A"] * 100 + ["B"] * 100)
    return y, pred, groups


def test_group_metrics_known_values():
    y, pred, groups = constructed_fairness_case()
    gm = group_metrics(y, pred, groups)
    assert gm["A"]["selection_rate"] == pytest.approx(0.40)
    assert gm["A"]["true_positive_rate"] == pytest.approx(0.60)
    assert gm["A"]["false_positive_rate"] == pytest.approx(0.20)
    assert gm["A"]["positive_predictive_value"] == pytest.approx(0.75)
    assert gm["B"]["selection_rate"] == pytest.approx(0.20)
    assert gm["B"]["true_positive_rate"] == pytest.approx(0.30)


def test_disparity_metrics_known_values():
    y, pred, groups = constructed_fairness_case()
    d = disparity_metrics(y, pred, groups)
    assert d["demographic_parity_difference"] == pytest.approx(0.20)
    assert d["demographic_parity_ratio"] == pytest.approx(0.50)
    assert d["equal_opportunity_difference"] == pytest.approx(0.30)
    assert d["equalized_odds_difference"] == pytest.approx(0.30)
    assert d["predictive_parity_difference"] == pytest.approx(0.0)


def test_fairness_report_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(19)
    y, pred, groups = constructed_fairness_case()
    # Replicate to a larger sample so intervals are informative.
    y = np.tile(y, 20)
    pred = np.tile(pred, 20)
    groups = np.tile(groups, 20)
    report = fairness_report(y, pred, groups, n_bootstrap=300, seed=1)
    entry = report["disparities"]["demographic_parity_difference"]
    assert entry["estimate"] == pytest.approx(0.20)
    assert entry["ci_lower"] < 0.20 < entry["ci_upper"]
    assert entry["ci_lower"] > 0.0  # disparity is clearly nonzero here
    _ = rng  # seed documented; deterministic construction above


def test_auc_matches_sklearn():
    rng = np.random.default_rng(23)
    y = rng.binomial(1, 0.3, size=3000)
    s = rng.normal(size=3000) + y
    assert auc_score(y, s) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_auc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert auc_score(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auc_score(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_delong_identical_models():
    rng = np.random.default_rng(29)
    y = rng.binomial(1, 0.3, size=2000)
    s = rng.normal(size=2000) + y
    out = delong_test(y, s, s.copy())
    assert out["difference"] == 0.0
    assert out["p_value"] == pytest.approx(1.0)
    assert out["auc_a"] == pytest.approx(out["auc_b"])


def test_delong_clearly_better_model():
    rng = np.random.default_rng(31)
    y = rng.binomial(1, 0.3, size=4000)
    strong = rng.normal(0.0, 1.0, size=4000) + 1.6 * y
    weak = rng.normal(0.0, 1.0, size=4000) + 0.4 * y
    out = delong_test(y, strong, weak)
    assert out["difference"] > 0.1
    assert out["p_value"] < 1e-6
    assert out["ci_lower"] > 0.0


def test_delong_auc_agrees_with_rank_auc():
    rng = np.random.default_rng(37)
    y = rng.binomial(1, 0.25, size=2500)
    a = rng.normal(size=2500) + y
    b = rng.normal(size=2500) + 0.8 * y
    out = delong_test(y, a, b)
    assert out["auc_a"] == pytest.approx(auc_score(y, a), abs=1e-12)
    assert out["auc_b"] == pytest.approx(auc_score(y, b), abs=1e-12)


def test_paired_bootstrap_identical_models():
    rng = np.random.default_rng(41)
    y = rng.binomial(1, 0.3, size=1500)
    s = rng.normal(size=1500) + y
    out = paired_bootstrap_auc_diff(y, s, s.copy(), n_bootstrap=100, seed=2)
    assert out["difference"] == 0.0
    assert out["ci_lower"] == 0.0
    assert out["ci_upper"] == 0.0


def test_paired_bootstrap_better_model_ci_excludes_zero():
    rng = np.random.default_rng(43)
    y = rng.binomial(1, 0.3, size=3000)
    strong = rng.normal(size=3000) + 1.5 * y
    weak = rng.normal(size=3000) + 0.3 * y
    out = paired_bootstrap_auc_diff(y, strong, weak, n_bootstrap=300, seed=3)
    assert out["ci_lower"] > 0.0
    assert out["difference"] == pytest.approx(
        auc_score(y, strong) - auc_score(y, weak), abs=1e-12
    )


def test_mcnemar_identical_predictions():
    y = np.array([0, 1, 1, 0, 1])
    pred = np.array([0, 1, 0, 0, 1])
    out = mcnemar_test(y, pred, pred.copy())
    assert out["b_a_right_b_wrong"] == 0
    assert out["c_a_wrong_b_right"] == 0
    assert out["p_value_exact"] == 1.0


def test_mcnemar_known_discordance():
    # A correct on 90, B correct on 10 of the discordant pairs.
    y = np.ones(100, dtype=int)
    pred_a = np.array([1] * 90 + [0] * 10)
    pred_b = np.array([0] * 90 + [1] * 10)
    out = mcnemar_test(y, pred_a, pred_b)
    assert out["b_a_right_b_wrong"] == 90
    assert out["c_a_wrong_b_right"] == 10
    assert out["p_value_exact"] < 1e-10
    assert out["chi_square_cc"] == pytest.approx((80 - 1) ** 2 / 100)
