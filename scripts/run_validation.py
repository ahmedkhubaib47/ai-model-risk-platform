#!/usr/bin/env python3
"""Run the synthetic end-to-end validation demo.

Writes results/metrics.json and results/validation_report.md and
prints the headline numbers. Usage, from the repository root:

    python scripts/run_validation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ai_model_risk.demo import run_demo  # noqa: E402


def main():
    root = Path(__file__).resolve().parents[1]
    metrics, _ = run_demo(results_dir=root / "results")
    diag = metrics["diagnostics"]
    delong = diag["challenger"]["delong"]
    cal = diag["calibration"]
    print(f"Champion AUC:   {delong['auc_a']:.4f}")
    print(f"Challenger AUC: {delong['auc_b']:.4f}")
    print(f"AUC difference (champion - challenger): {delong['difference']:.4f} "
          f"(DeLong p = {delong['p_value']:.4g})")
    print(f"ECE: {cal['ece']:.4f}  Brier: {cal['brier_score']:.4f}  "
          f"calibration slope: {cal['calibration_slope']:.3f}")
    worst = max(diag["drift"], key=lambda r: r["psi"])
    print(f"Largest drift PSI: {worst['variable']} = {worst['psi']:.4f} "
          f"({worst['psi_band']})")
    statuses = [f["status"] for f in metrics["findings"]]
    print(f"Findings: {statuses.count('pass')} pass, "
          f"{statuses.count('warn')} warn, {statuses.count('fail')} fail")
    print(f"Wrote {root / 'results' / 'metrics.json'}")
    print(f"Wrote {root / 'results' / 'validation_report.md'}")


if __name__ == "__main__":
    main()
