"""End-to-end validation demo on synthetic credit-risk-style data.

All data in this module are synthetic, generated from a known logistic
data-generating process with a fixed seed. The demo trains a champion
(logistic regression) and a challenger (histogram gradient boosting),
scores a held-out window and a drifted window, and runs the full
validation battery: drift, calibration, fairness, stability, and
champion-challenger benchmarking. It is a methods demonstration, not
evidence about any real portfolio.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import calibration_report
from .challenger import delong_test, mcnemar_test, paired_bootstrap_auc_diff
from .drift import drift_report
from .fairness import fairness_report
from .report import evaluate_findings, generate_validation_report
from .stability import (
    monotonicity_check,
    perturbation_robustness,
    score_stability_under_shift,
    sensitivity_summary,
)

FEATURES = [
    "log_income",
    "debt_to_income",
    "utilization",
    "delinquencies_2y",
    "credit_history_years",
    "age",
    "log_loan_amount",
    "inquiries_6m",
]
SEED = 20261227
THRESHOLD = 0.30


def generate_window(n, rng, drift=False):
    """One synthetic scoring window. Returns (X, y, group).

    The group label is a synthetic segment indicator. It shifts two
    feature distributions slightly (a proxy channel) but does not enter
    the outcome equation directly.
    """
    group = rng.binomial(1, 0.45, size=n)
    log_income = rng.normal(10.9 - 0.11 * group, 0.55, size=n)
    debt_to_income = np.clip(
        rng.normal(0.32 + 0.018 * group + (0.06 if drift else 0.0), 0.11, size=n),
        0.02, 0.85,
    )
    utilization = np.clip(
        rng.normal(0.42 + 0.024 * group + (0.14 if drift else 0.0), 0.20, size=n),
        0.0, 1.0,
    )
    delinquencies = rng.poisson(0.55 + (0.25 if drift else 0.0), size=n).astype(float)
    credit_history = np.clip(rng.normal(11.0, 5.0, size=n), 0.5, 40.0)
    age = np.clip(rng.normal(44.0, 12.0, size=n), 21.0, 80.0)
    log_loan = rng.normal(9.6, 0.7, size=n)
    inquiries = rng.poisson(1.1 + (0.5 if drift else 0.0), size=n).astype(float)
    if drift:
        log_income = log_income - 0.12

    logit = (
        -4.30
        - 0.75 * (log_income - 10.9)
        + 3.4 * debt_to_income
        + 2.4 * utilization
        + 0.50 * delinquencies
        - 0.06 * credit_history
        - 0.010 * (age - 44.0)
        + 0.38 * (log_loan - 9.6)
        + 0.30 * inquiries
        # Nonlinearity and interaction the linear champion cannot
        # represent exactly; the challenger is given the chance to
        # capture them, and benchmarking decides whether it helps.
        + 9.0 * np.maximum(utilization - 0.65, 0.0) ** 2
        + 0.55 * delinquencies * utilization
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = rng.binomial(1, prob)
    X = np.column_stack(
        [log_income, debt_to_income, utilization, delinquencies,
         credit_history, age, log_loan, inquiries]
    )
    labels = np.where(group == 1, "segment_B", "segment_A")
    return X, y, labels


def run_demo(results_dir=None, n_bootstrap=500):
    rng = np.random.default_rng(SEED)
    X_train, y_train, _ = generate_window(12000, rng, drift=False)
    X_test, y_test, group_test = generate_window(6000, rng, drift=False)
    X_drift, y_drift, _ = generate_window(6000, rng, drift=True)

    champion = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    )
    challenger = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_depth=3, random_state=SEED
    )
    champion.fit(X_train, y_train)
    challenger.fit(X_train, y_train)

    def champ_prob(X):
        return champion.predict_proba(X)[:, 1]

    def chal_prob(X):
        return challenger.predict_proba(X)[:, 1]

    p_champ = champ_prob(X_test)
    p_chal = chal_prob(X_test)
    p_champ_drift = champ_prob(X_drift)

    reference = {name: X_train[:, j] for j, name in enumerate(FEATURES)}
    current = {name: X_drift[:, j] for j, name in enumerate(FEATURES)}
    reference["champion_score"] = champ_prob(X_train)
    current["champion_score"] = p_champ_drift
    drift_rows = drift_report(reference, current)

    # Equal-count (quantile) bins keep every reliability bin populated.
    calibration = calibration_report(y_test, p_champ, n_bins=10, strategy="quantile")
    fairness = fairness_report(
        y_test, (p_champ >= THRESHOLD).astype(int), group_test,
        n_bootstrap=n_bootstrap, seed=SEED,
    )

    # Covariate-shift scenarios applied to the test window.
    mild = X_test.copy()
    mild[:, FEATURES.index("utilization")] = np.clip(
        mild[:, FEATURES.index("utilization")] + 0.07, 0.0, 1.0)
    mild[:, FEATURES.index("debt_to_income")] += 0.03
    severe = X_test.copy()
    severe[:, FEATURES.index("utilization")] = np.clip(
        severe[:, FEATURES.index("utilization")] + 0.20, 0.0, 1.0)
    severe[:, FEATURES.index("debt_to_income")] += 0.10
    severe[:, FEATURES.index("log_income")] -= 0.25

    mono_specs = [
        ("utilization", np.linspace(0.0, 1.0, 11), "increasing"),
        ("debt_to_income", np.linspace(0.05, 0.75, 11), "increasing"),
        ("log_income", np.linspace(9.8, 12.0, 11), "decreasing"),
    ]
    monotonicity = []
    for name, grid, direction in mono_specs:
        check = monotonicity_check(
            champ_prob, X_test, FEATURES.index(name), grid, direction=direction
        )
        check["feature"] = name
        monotonicity.append(check)

    stability = {
        "perturbation": perturbation_robustness(
            champ_prob, X_test, noise_fraction=0.05, n_repeats=20,
            threshold=THRESHOLD, seed=SEED,
        ),
        "monotonicity": monotonicity,
        "sensitivity": sensitivity_summary(champ_prob, X_test, FEATURES),
        "shift_scenarios": score_stability_under_shift(
            champ_prob, X_test,
            {"mild_adverse_shift": mild, "severe_adverse_shift": severe},
        ),
    }

    delong = delong_test(y_test, p_champ, p_chal)
    challenger_block = {
        "delong": delong,
        "bootstrap": paired_bootstrap_auc_diff(
            y_test, p_champ, p_chal, n_bootstrap=n_bootstrap, seed=SEED
        ),
        "mcnemar": mcnemar_test(
            y_test,
            (p_champ >= THRESHOLD).astype(int),
            (p_chal >= THRESHOLD).astype(int),
        ),
    }

    diagnostics = {
        "performance": {
            "champion (logistic regression)": delong["auc_a"],
            "challenger (gradient boosting)": delong["auc_b"],
        },
        "drift": drift_rows,
        "calibration": calibration,
        "fairness": fairness,
        "stability": stability,
        "challenger": challenger_block,
    }
    metadata = {
        "model_name": "Synthetic credit-risk champion (logistic regression)",
        "model_version": "demo-0.1.0",
        "owner": "Model development (demonstration)",
        "validator": "Independent validation (demonstration)",
        "date": "2026-12-27",
        "purpose": (
            "Demonstrate an SR 11-7-structured validation workflow end to "
            "end on synthetic data with a known data-generating process, "
            "including a deliberately drifted scoring window."
        ),
        "intended_use": (
            "Methods demonstration only. The synthetic model must not be "
            "used for any real credit, fraud, or eligibility decision."
        ),
        "development_data": "12,000 synthetic records (seed 20261227).",
        "validation_data": (
            "6,000 synthetic held-out records from the development "
            "distribution, plus a 6,000-record drifted window with higher "
            "utilization, debt-to-income, delinquencies, and inquiries."
        ),
        "conceptual_soundness": [
            {"item": "Outcome definition and horizon documented",
             "status": "pass",
             "comment": "Binary default-style outcome from a stated logistic DGP."},
            {"item": "Feature rationale and expected signs recorded",
             "status": "pass",
             "comment": "Signs checked by monotonicity diagnostics."},
            {"item": "Protected attributes excluded from features",
             "status": "pass",
             "comment": "Synthetic segment used only for fairness testing."},
            {"item": "Known nonlinearities addressed",
             "status": "warn",
             "comment": "Champion is linear; the DGP contains a utilization "
                        "nonlinearity and an interaction. Benchmarking "
                        "(Section 4) tests whether the challenger gains "
                        "from them."},
            {"item": "Data lineage and reproducibility",
             "status": "pass",
             "comment": "Seeded generator; one-command reproduction."},
        ],
        "limitations": [
            "All data are synthetic; results demonstrate the workflow and "
            "do not describe any real portfolio or population.",
            "Pass/warn/fail thresholds are conventional heuristics; SR 11-7 "
            "prescribes no numeric limits.",
            "Fairness is assessed on one synthetic segment variable; real "
            "validation requires legally appropriate group definitions "
            "and review.",
            "Fairness criteria conflict when base rates differ; no single "
            "disparity number settles the assessment.",
            "The positive class is an adverse high-risk flag, so the "
            "selection-rate ratio is a flag-rate ratio; the four-fifths "
            "reference applies to favorable selections and is shown for "
            "scale, not as a legal test.",
            "Drift diagnostics compare distributions, not causes; a large "
            "PSI requires investigation, not automatic rejection.",
        ],
    }

    findings = evaluate_findings(diagnostics)
    report_md = generate_validation_report(metadata, diagnostics)

    metrics = {
        "seed": SEED,
        "threshold": THRESHOLD,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "n_drift": int(len(y_drift)),
        "train_base_rate": float(y_train.mean()),
        "test_base_rate": float(y_test.mean()),
        "drift_base_rate": float(y_drift.mean()),
        "diagnostics": diagnostics,
        "findings": findings,
    }

    if results_dir is not None:
        out = Path(results_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(
            json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8"
        )
        (out / "validation_report.md").write_text(report_md, encoding="utf-8")
    return metrics, report_md
