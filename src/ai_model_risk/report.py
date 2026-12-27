"""SR 11-7-style validation report generator.

Takes model metadata plus computed diagnostics (drift, calibration,
fairness, stability, challenger benchmarking) and emits a Markdown
validation report organized along the lines of the Federal Reserve /
OCC Supervisory Guidance on Model Risk Management (SR 11-7, 2011):
purpose and scope, conceptual soundness, outcomes analysis,
benchmarking, findings with severity, limitations, and a
recommendation.

Pass/warn/fail thresholds are conventional heuristics documented in
``DEFAULT_THRESHOLDS``; SR 11-7 does not prescribe numeric thresholds,
and none of the defaults here should be read as regulatory limits.
"""

from __future__ import annotations

DEFAULT_THRESHOLDS = {
    # (warn, fail) for statistics where larger is worse.
    "psi": (0.10, 0.25),
    "ece": (0.05, 0.10),
    "mce": (0.10, 0.20),
    "demographic_parity_difference": (0.05, 0.10),
    "equal_opportunity_difference": (0.05, 0.10),
    "equalized_odds_difference": (0.05, 0.10),
    "predictive_parity_difference": (0.05, 0.10),
    "perturbation_flip_rate": (0.02, 0.05),
    # Four-fifths rule of thumb: warn below 0.90, fail below 0.80.
    "demographic_parity_ratio": (0.90, 0.80),
    # Calibration slope distance from 1.
    "calibration_slope_deviation": (0.15, 0.30),
}

_SEVERITY = {"pass": "none", "warn": "moderate", "fail": "high"}


def _status_larger_worse(value, warn, fail):
    if value is None:
        return "not assessed"
    if value >= fail:
        return "fail"
    if value >= warn:
        return "warn"
    return "pass"


def _status_smaller_worse(value, warn, fail):
    if value is None:
        return "not assessed"
    if value < fail:
        return "fail"
    if value < warn:
        return "warn"
    return "pass"


def _fmt_p(value):
    if value is None:
        return "n/a"
    if value < 0.0001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def evaluate_findings(diagnostics, thresholds=None):
    """Apply thresholds to computed diagnostics; return finding dicts
    with metric, value, status, and severity."""
    thr = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)
    findings = []

    def add(metric, value, status, detail):
        findings.append(
            {
                "metric": metric,
                "value": value,
                "status": status,
                "severity": _SEVERITY.get(status, "not assessed"),
                "detail": detail,
            }
        )

    for row in diagnostics.get("drift", []):
        warn, fail = thr["psi"]
        add(
            f"PSI: {row['variable']}",
            row["psi"],
            _status_larger_worse(row["psi"], warn, fail),
            f"band: {row['psi_band']}; KS statistic {_fmt(row['ks_statistic'])}",
        )

    cal = diagnostics.get("calibration")
    if cal:
        warn, fail = thr["ece"]
        add("Expected calibration error", cal["ece"],
            _status_larger_worse(cal["ece"], warn, fail),
            "count-weighted mean calibration gap")
        warn, fail = thr["mce"]
        add("Maximum calibration error", cal["mce"],
            _status_larger_worse(cal["mce"], warn, fail),
            "largest per-bin calibration gap")
        deviation = abs(cal["calibration_slope"] - 1.0)
        warn, fail = thr["calibration_slope_deviation"]
        add("Calibration slope deviation from 1", deviation,
            _status_larger_worse(deviation, warn, fail),
            f"slope {_fmt(cal['calibration_slope'], 3)}, "
            f"intercept {_fmt(cal['calibration_intercept'], 3)}")

    fair = diagnostics.get("fairness")
    if fair:
        disp = fair["disparities"]
        for key in (
            "demographic_parity_difference",
            "equal_opportunity_difference",
            "equalized_odds_difference",
            "predictive_parity_difference",
        ):
            entry = disp.get(key, {})
            warn, fail = thr[key]
            add(key.replace("_", " ").capitalize(), entry.get("estimate"),
                _status_larger_worse(entry.get("estimate"), warn, fail),
                f"95% CI [{_fmt(entry.get('ci_lower'))}, "
                f"{_fmt(entry.get('ci_upper'))}] (bootstrap)")
        entry = disp.get("demographic_parity_ratio", {})
        warn, fail = thr["demographic_parity_ratio"]
        add("Demographic parity ratio", entry.get("estimate"),
            _status_smaller_worse(entry.get("estimate"), warn, fail),
            "min/max selection-rate ratio; 0.80 is the four-fifths "
            "reference for favorable selections, so interpretation "
            "depends on outcome coding")

    stab = diagnostics.get("stability")
    if stab and "perturbation" in stab:
        flip = stab["perturbation"]["mean_flip_rate"]
        warn, fail = thr["perturbation_flip_rate"]
        add("Perturbation decision flip rate", flip,
            _status_larger_worse(flip, warn, fail),
            f"feature noise at {stab['perturbation']['noise_fraction']:.0%} "
            "of feature standard deviation")

    chal = diagnostics.get("challenger")
    if chal and "delong" in chal:
        d = chal["delong"]
        # A challenger that significantly beats the champion is a
        # benchmarking finding against the champion.
        if d["difference"] < 0 and d["p_value"] < 0.05:
            status = "fail"
            detail = "challenger AUC significantly exceeds champion (DeLong)"
        elif d["difference"] < 0:
            status = "warn"
            detail = "challenger AUC exceeds champion, not significant (DeLong)"
        else:
            status = "pass"
            detail = "champion AUC at least challenger AUC (DeLong)"
        add("Challenger benchmarking (AUC difference, champion - challenger)",
            d["difference"], status,
            f"{detail}; p = {_fmt_p(d['p_value'])}")

    return findings


def recommendation_from_findings(findings):
    statuses = [f["status"] for f in findings]
    if "fail" in statuses:
        return (
            "Do not approve for use without remediation: one or more "
            "high-severity findings require resolution and revalidation."
        )
    if "warn" in statuses:
        return (
            "Approve with conditions: moderate-severity findings should "
            "be tracked with owners and dates, and monitoring thresholds "
            "tightened until the next validation cycle."
        )
    return (
        "Approve for use within the stated scope, subject to routine "
        "ongoing monitoring and periodic revalidation."
    )


def generate_validation_report(metadata, diagnostics, thresholds=None):
    """Build the Markdown validation report.

    ``metadata`` keys: model_name, model_version, owner, purpose,
    intended_use, development_data, validation_data, date, validator,
    conceptual_soundness (list of {item, status, comment}), limitations
    (list of strings). ``diagnostics`` keys: drift, calibration,
    fairness, stability, challenger, performance.
    """
    findings = evaluate_findings(diagnostics, thresholds)
    lines = []
    add = lines.append

    add(f"# Model Validation Report: {metadata.get('model_name', 'Unnamed model')}")
    add("")
    add(f"- **Model version:** {metadata.get('model_version', 'n/a')}")
    add(f"- **Owner:** {metadata.get('owner', 'n/a')}")
    add(f"- **Validator:** {metadata.get('validator', 'n/a')}")
    add(f"- **Validation date:** {metadata.get('date', 'n/a')}")
    add("- **Framework:** SR 11-7 (Federal Reserve / OCC, 2011) structure; "
        "numeric thresholds are conventional heuristics, not regulatory limits.")
    add("")

    add("## 1. Purpose and scope")
    add("")
    add(metadata.get("purpose", "Purpose not documented."))
    add("")
    add(f"**Intended use:** {metadata.get('intended_use', 'Not documented.')}")
    add("")
    add(f"**Development data:** {metadata.get('development_data', 'Not documented.')}")
    add("")
    add(f"**Validation data:** {metadata.get('validation_data', 'Not documented.')}")
    add("")

    add("## 2. Conceptual soundness")
    add("")
    checklist = metadata.get("conceptual_soundness", [])
    if checklist:
        add("| Item | Status | Comment |")
        add("|---|---|---|")
        for item in checklist:
            add(f"| {item['item']} | {item['status']} | {item.get('comment', '')} |")
    else:
        add("No conceptual-soundness checklist was supplied; this section "
            "must be completed by the validator before approval.")
    add("")

    add("## 3. Outcomes analysis")
    add("")
    perf = diagnostics.get("performance")
    if perf:
        add("### 3.1 Discrimination")
        add("")
        add("| Model | AUC |")
        add("|---|---|")
        for name, auc in perf.items():
            add(f"| {name} | {_fmt(auc)} |")
        add("")

    drift = diagnostics.get("drift", [])
    if drift:
        add("### 3.2 Population and characteristic drift")
        add("")
        add("Reference window versus current window. PSI bands: < 0.10 stable, "
            "0.10-0.25 moderate shift, > 0.25 large shift (conventional).")
        add("")
        add("| Variable | PSI | Band | KS statistic | KS p-value | JS (normalized) |")
        add("|---|---|---|---|---|---|")
        for row in drift:
            add(f"| {row['variable']} | {_fmt(row['psi'])} | {row['psi_band']} | "
                f"{_fmt(row['ks_statistic'])} | {_fmt_p(row['ks_p_value'])} | "
                f"{_fmt(row['js_normalized'])} |")
        add("")

    cal = diagnostics.get("calibration")
    if cal:
        add("### 3.3 Calibration")
        add("")
        add(f"- Expected calibration error: {_fmt(cal['ece'])}")
        add(f"- Maximum calibration error: {_fmt(cal['mce'])}")
        add(f"- Brier score: {_fmt(cal['brier_score'])} "
            f"(reliability {_fmt(cal['reliability'])}, "
            f"resolution {_fmt(cal['resolution'])}, "
            f"uncertainty {_fmt(cal['uncertainty'])}; "
            "binned Brier = reliability - resolution + uncertainty)")
        add(f"- Calibration intercept: {_fmt(cal['calibration_intercept'], 3)} "
            f"(SE {_fmt(cal['calibration_intercept_se'], 3)}); "
            f"slope: {_fmt(cal['calibration_slope'], 3)} "
            f"(SE {_fmt(cal['calibration_slope_se'], 3)}); "
            "ideal values 0 and 1.")
        add("")
        add("| Bin | Count | Mean forecast | Observed frequency |")
        add("|---|---|---|---|")
        for row in cal["reliability_table"]:
            add(f"| {row['bin']} | {row['count']} | "
                f"{_fmt(row['mean_forecast'], 3)} | "
                f"{_fmt(row['observed_frequency'], 3)} |")
        add("")

    fair = diagnostics.get("fairness")
    if fair:
        add("### 3.4 Group fairness")
        add("")
        add("| Group | n | Base rate | Selection rate | TPR | FPR | PPV |")
        add("|---|---|---|---|---|---|---|")
        for label, gm in fair["groups"].items():
            add(f"| {label} | {gm['n']} | {_fmt(gm['base_rate'], 3)} | "
                f"{_fmt(gm['selection_rate'], 3)} | "
                f"{_fmt(gm['true_positive_rate'], 3)} | "
                f"{_fmt(gm['false_positive_rate'], 3)} | "
                f"{_fmt(gm['positive_predictive_value'], 3)} |")
        add("")
        add("| Disparity | Estimate | 95% bootstrap CI |")
        add("|---|---|---|")
        for key, entry in fair["disparities"].items():
            add(f"| {key.replace('_', ' ')} | {_fmt(entry['estimate'])} | "
                f"[{_fmt(entry['ci_lower'])}, {_fmt(entry['ci_upper'])}] |")
        add("")
        add("Fairness criteria generally cannot all hold simultaneously when "
            "base rates differ across groups; disparities should be read "
            "together with the base rates above.")
        add("")

    stab = diagnostics.get("stability")
    if stab:
        add("### 3.5 Stability and sensitivity")
        add("")
        if "perturbation" in stab:
            p = stab["perturbation"]
            add(f"- Perturbation robustness: mean decision flip rate "
                f"{_fmt(p['mean_flip_rate'])} at {p['noise_fraction']:.0%} "
                f"feature noise (threshold {_fmt(p['threshold'], 2)}); "
                f"mean absolute probability change "
                f"{_fmt(p['mean_abs_probability_change'])}; mean rank "
                f"correlation {_fmt(p['mean_rank_correlation'])}.")
        for check in stab.get("monotonicity", []):
            add(f"- Monotonicity ({check['feature']}, expected "
                f"{check['direction']}): "
                f"{'satisfied' if check['is_monotonic'] else 'violated'} "
                f"({check['n_violations']} violating grid steps).")
        if "sensitivity" in stab:
            add("")
            add("| Feature | Partial-dependence range | Direction |")
            add("|---|---|---|")
            for row in stab["sensitivity"]:
                add(f"| {row['feature']} | {_fmt(row['pd_range'])} | "
                    f"{row['direction']} |")
        if "shift_scenarios" in stab:
            add("")
            add("| Scenario | Score PSI | Band | Mean score change |")
            add("|---|---|---|---|")
            for row in stab["shift_scenarios"]:
                add(f"| {row['scenario']} | {_fmt(row['score_psi'])} | "
                    f"{row['score_psi_band']} | "
                    f"{_fmt(row['mean_score_change'])} |")
        add("")

    chal = diagnostics.get("challenger")
    if chal:
        add("## 4. Benchmarking: champion versus challenger")
        add("")
        if "delong" in chal:
            d = chal["delong"]
            add(f"- Champion AUC {_fmt(d['auc_a'])}; challenger AUC "
                f"{_fmt(d['auc_b'])}; difference {_fmt(d['difference'])} "
                f"(SE {_fmt(d['std_error'])}, z = {_fmt(d['z_statistic'], 3)}, "
                f"DeLong p = {_fmt_p(d['p_value'])}; 95% CI "
                f"[{_fmt(d['ci_lower'])}, {_fmt(d['ci_upper'])}]).")
        if "bootstrap" in chal:
            b = chal["bootstrap"]
            add(f"- Paired bootstrap AUC difference {_fmt(b['difference'])}, "
                f"95% CI [{_fmt(b['ci_lower'])}, {_fmt(b['ci_upper'])}] "
                f"({b['n_bootstrap']} replicates).")
        if "mcnemar" in chal:
            m = chal["mcnemar"]
            add(f"- McNemar: champion-only correct {m['b_a_right_b_wrong']}, "
                f"challenger-only correct {m['c_a_wrong_b_right']}; "
                f"exact p = {_fmt_p(m['p_value_exact'])}.")
        add("")

    add("## 5. Findings")
    add("")
    add("| Metric | Value | Status | Severity | Detail |")
    add("|---|---|---|---|---|")
    for f in findings:
        add(f"| {f['metric']} | {_fmt(f['value'])} | {f['status']} | "
            f"{f['severity']} | {f['detail']} |")
    add("")

    add("## 6. Limitations")
    add("")
    limitations = metadata.get("limitations", [])
    if limitations:
        for item in limitations:
            add(f"- {item}")
    else:
        add("- No limitations were documented by the model owner; the "
            "validator should record scope restrictions before approval.")
    add("")

    add("## 7. Recommendation")
    add("")
    add(recommendation_from_findings(findings))
    add("")
    return "\n".join(lines)
