import numpy as np
import pytest

from ai_model_risk.calibration import (
    brier_decomposition,
    brier_score,
    calibration_slope_intercept,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_table,
)
from ai_model_risk.drift import (
    characteristic_stability_index,
    drift_report,
    jensen_shannon_divergence,
    jensen_shannon_from_samples,
    kolmogorov_smirnov,
    population_stability_index,
    psi_band,
)

RNG = np.random.default_rng(7)


def test_psi_identical_distributions_is_zero():
    x = RNG.normal(size=5000)
    assert population_stability_index(x, x.copy()) == pytest.approx(0.0, abs=1e-12)


def test_psi_same_distribution_small():
    a = RNG.normal(size=20000)
    b = RNG.normal(size=20000)
    assert population_stability_index(a, b) < 0.01


def test_psi_increases_with_mean_shift():
    a = RNG.normal(0.0, 1.0, size=20000)
    small = population_stability_index(a, RNG.normal(0.25, 1.0, size=20000))
    large = population_stability_index(a, RNG.normal(1.0, 1.0, size=20000))
    assert 0.0 < small < large
    assert large > 0.25  # a full-SD shift is a "large shift" by convention


def test_psi_bands():
    assert psi_band(0.05) == "stable"
    assert psi_band(0.15) == "moderate shift"
    assert psi_band(0.40) == "large shift"


def test_csi_matches_psi():
    a = RNG.normal(size=3000)
    b = RNG.normal(0.4, 1.0, size=3000)
    assert characteristic_stability_index(a, b) == pytest.approx(
        population_stability_index(a, b)
    )


def test_ks_identical_and_shifted():
    a = RNG.normal(size=4000)
    same = kolmogorov_smirnov(a, a.copy())
    assert same["statistic"] == 0.0
    assert same["p_value"] == pytest.approx(1.0)
    shifted = kolmogorov_smirnov(a, RNG.normal(1.0, 1.0, size=4000))
    # KS distance between N(0,1) and N(1,1) is 2*Phi(0.5)-1 = 0.3829.
    assert shifted["statistic"] == pytest.approx(0.3829, abs=0.03)
    assert shifted["p_value"] < 1e-10


def test_js_identical_is_zero():
    p = np.array([0.2, 0.3, 0.5])
    assert jensen_shannon_divergence(p, p) == pytest.approx(0.0, abs=1e-12)


def test_js_disjoint_support_is_ln2():
    p = np.array([1.0, 0.0])
    q = np.array([0.0, 1.0])
    assert jensen_shannon_divergence(p, q) == pytest.approx(np.log(2.0), abs=1e-12)


def test_js_bounds_and_symmetry():
    for _ in range(20):
        p = RNG.dirichlet(np.ones(6))
        q = RNG.dirichlet(np.ones(6))
        js = jensen_shannon_divergence(p, q)
        assert 0.0 <= js <= np.log(2.0) + 1e-12
        assert js == pytest.approx(jensen_shannon_divergence(q, p), abs=1e-12)


def test_js_from_samples_normalized_bounds():
    a = RNG.normal(size=5000)
    out = jensen_shannon_from_samples(a, RNG.normal(2.0, 1.0, size=5000))
    assert 0.0 <= out["js_normalized"] <= 1.0
    assert out["js_normalized"] > 0.3


def test_drift_report_sorted_by_psi():
    ref = {"stable": RNG.normal(size=4000), "shifted": RNG.normal(size=4000)}
    cur = {"stable": RNG.normal(size=4000), "shifted": RNG.normal(1.5, 1.0, size=4000)}
    rows = drift_report(ref, cur)
    assert rows[0]["variable"] == "shifted"
    assert rows[0]["psi"] > rows[1]["psi"]


def test_brier_perfect_and_base_rate():
    y = np.array([0, 1, 1, 0])
    assert brier_score(y, y.astype(float)) == 0.0
    # Constant forecast at the base rate: Brier = base*(1-base) = 0.25.
    assert brier_score(y, np.full(4, 0.5)) == pytest.approx(0.25)


def test_brier_decomposition_identity():
    rng = np.random.default_rng(11)
    p = rng.beta(2.0, 5.0, size=8000)
    y = rng.binomial(1, p)
    for strategy in ("uniform", "quantile"):
        d = brier_decomposition(y, p, n_bins=10, strategy=strategy)
        identity = d["reliability"] - d["resolution"] + d["uncertainty"]
        assert identity == pytest.approx(d["brier_binned"], abs=1e-12)
        assert d["uncertainty"] == pytest.approx(
            d["base_rate"] * (1.0 - d["base_rate"]), abs=1e-12
        )
        assert d["reliability"] >= 0.0
        assert d["resolution"] >= 0.0


def test_ece_perfect_calibration_constructed():
    # In each bin the observed frequency equals the forecast exactly.
    y, p = [], []
    for forecast in (0.1, 0.3, 0.5, 0.9):
        n = 1000
        positives = int(forecast * n)
        y.extend([1] * positives + [0] * (n - positives))
        p.extend([forecast] * n)
    y, p = np.array(y), np.array(p)
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(0.0, abs=1e-12)
    assert maximum_calibration_error(y, p, n_bins=10) == pytest.approx(0.0, abs=1e-12)


def test_ece_detects_miscalibration():
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.5, size=20000)   # true rate 0.5 ...
    p = np.full(20000, 0.9)                # ... forecast 0.9
    assert expected_calibration_error(y, p) == pytest.approx(0.4, abs=0.02)


def test_reliability_table_counts_sum():
    rng = np.random.default_rng(5)
    p = rng.uniform(size=3000)
    y = rng.binomial(1, p)
    table = reliability_table(y, p, n_bins=10)
    assert sum(row["count"] for row in table) == 3000


def test_calibration_slope_intercept_well_calibrated():
    rng = np.random.default_rng(13)
    logit = rng.normal(-1.0, 1.2, size=40000)
    p = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, p)
    out = calibration_slope_intercept(y, p)
    assert out["intercept"] == pytest.approx(0.0, abs=0.08)
    assert out["slope"] == pytest.approx(1.0, abs=0.08)


def test_calibration_slope_detects_overconfidence():
    rng = np.random.default_rng(17)
    logit = rng.normal(-1.0, 1.0, size=40000)
    p_true = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, p_true)
    p_over = 1.0 / (1.0 + np.exp(-2.0 * logit))  # doubled logits
    out = calibration_slope_intercept(y, p_over)
    assert out["slope"] == pytest.approx(0.5, abs=0.06)
