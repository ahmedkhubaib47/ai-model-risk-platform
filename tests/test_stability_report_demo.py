import numpy as np
import pytest

from ai_model_risk.demo import run_demo
from ai_model_risk.report import (
    evaluate_findings,
    generate_validation_report,
    recommendation_from_findings,
)
from ai_model_risk.stability import (
    monotonicity_check,
    partial_dependence,
    perturbation_robustness,
    score_stability_under_shift,
    sensitivity_summary,
)

RNG = np.random.default_rng(53)


def logistic_model(weights):
    def predict(X):
        return 1.0 / (1.0 + np.exp(-(X @ weights)))
    return predict


def test_perturbation_zero_noise_no_flips():
    X = RNG.normal(size=(500, 3))
    out = perturbation_robustness(
        logistic_model(np.array([1.0, -0.5, 0.25])), X,
        noise_fraction=0.0, n_repeats=5,
    )
    assert out["mean_flip_rate"] == 0.0
    assert out["mean_abs_probability_change"] == pytest.approx(0.0, abs=1e-12)
    assert out["mean_rank_correlation"] == pytest.approx(1.0)


def test_perturbation_flip_rate_grows_with_noise():
    X = RNG.normal(size=(2000, 3))
    model = logistic_model(np.array([1.5, -1.0, 0.5]))
    small = perturbation_robustness(model, X, noise_fraction=0.02, n_repeats=10, seed=4)
    large = perturbation_robustness(model, X, noise_fraction=0.50, n_repeats=10, seed=4)
    assert large["mean_flip_rate"] > small["mean_flip_rate"]


def test_partial_dependence_linear_model():
    # f(x) = x0 exactly: PD over x0 grid equals the grid value.
    X = RNG.normal(size=(200, 2))
    out = partial_dependence(lambda X_: X_[:, 0], X, 0, grid=[-1.0, 0.0, 2.0])
    assert out["partial_dependence"] == pytest.approx([-1.0, 0.0, 2.0])


def test_monotonicity_increasing_and_violation():
    X = RNG.normal(size=(500, 2))
    grid = np.linspace(-2, 2, 9)
    ok = monotonicity_check(
        logistic_model(np.array([1.0, 0.0])), X, 0, grid, direction="increasing"
    )
    assert ok["is_monotonic"] and ok["n_violations"] == 0
    bad = monotonicity_check(
        logistic_model(np.array([-1.0, 0.0])), X, 0, grid, direction="increasing"
    )
    assert not bad["is_monotonic"]
    assert bad["consistent_fraction"] == 0.0


def test_sensitivity_summary_ranks_dominant_feature():
    X = RNG.normal(size=(3000, 3))
    model = logistic_model(np.array([2.0, 0.1, 0.0]))
    rows = sensitivity_summary(model, X, ["strong", "weak", "unused"])
    assert rows[0]["feature"] == "strong"
    assert rows[-1]["feature"] == "unused"
    assert rows[-1]["pd_range"] == pytest.approx(0.0, abs=1e-12)


def test_score_stability_no_shift_zero_psi():
    X = RNG.normal(size=(3000, 2))
    model = logistic_model(np.array([1.0, -1.0]))
    rows = score_stability_under_shift(model, X, {"identity": X.copy()})
    assert rows[0]["score_psi"] == pytest.approx(0.0, abs=1e-12)
    assert rows[0]["mean_score_change"] == pytest.approx(0.0, abs=1e-12)


def test_score_stability_shift_detected():
    X = RNG.normal(size=(3000, 2))
    model = logistic_model(np.array([1.0, -1.0]))
    shifted = X.copy()
    shifted[:, 0] += 1.0
    rows = score_stability_under_shift(model, X, {"shifted": shifted})
    assert rows[0]["score_psi"] > 0.10
    assert rows[0]["mean_score_change"] > 0.0


def test_evaluate_findings_thresholds():
    diagnostics = {
        "drift": [
            {"variable": "a", "psi": 0.03, "psi_band": "stable",
             "ks_statistic": 0.02, "ks_p_value": 0.5,
             "js_divergence": 0.001, "js_normalized": 0.001},
            {"variable": "b", "psi": 0.40, "psi_band": "large shift",
             "ks_statistic": 0.30, "ks_p_value": 0.0,
             "js_divergence": 0.05, "js_normalized": 0.07},
        ]
    }
    findings = evaluate_findings(diagnostics)
    statuses = {f["metric"]: f["status"] for f in findings}
    assert statuses["PSI: a"] == "pass"
    assert statuses["PSI: b"] == "fail"
    assert "Do not approve" in recommendation_from_findings(findings)


def test_recommendation_levels():
    assert "Approve for use" in recommendation_from_findings(
        [{"status": "pass"}]
    )
    assert "Approve with conditions" in recommendation_from_findings(
        [{"status": "pass"}, {"status": "warn"}]
    )


def test_report_contains_required_sections():
    metadata = {
        "model_name": "Test model",
        "model_version": "1.0",
        "owner": "Owner",
        "validator": "Validator",
        "date": "2026-12-27",
        "purpose": "Purpose text.",
        "intended_use": "Use text.",
        "development_data": "Dev data.",
        "validation_data": "Val data.",
        "conceptual_soundness": [
            {"item": "Item one", "status": "pass", "comment": "ok"}
        ],
        "limitations": ["A limitation."],
    }
    diagnostics = {
        "performance": {"champion": 0.80, "challenger": 0.79},
        "drift": [
            {"variable": "x", "psi": 0.02, "psi_band": "stable",
             "ks_statistic": 0.01, "ks_p_value": 0.9,
             "js_divergence": 0.0, "js_normalized": 0.0}
        ],
    }
    report = generate_validation_report(metadata, diagnostics)
    for heading in (
        "## 1. Purpose and scope",
        "## 2. Conceptual soundness",
        "## 3. Outcomes analysis",
        "## 5. Findings",
        "## 6. Limitations",
        "## 7. Recommendation",
        "SR 11-7",
    ):
        assert heading in report


def test_demo_end_to_end_small_bootstrap():
    metrics, report = run_demo(results_dir=None, n_bootstrap=50)
    diag = metrics["diagnostics"]
    assert metrics["n_train"] == 12000
    assert 0.5 < diag["challenger"]["delong"]["auc_a"] < 1.0
    # The drifted window must show large shift on utilization.
    psi = {row["variable"]: row["psi"] for row in diag["drift"]}
    assert psi["utilization"] > 0.10
    assert "## 7. Recommendation" in report
    assert len(metrics["findings"]) >= 10
