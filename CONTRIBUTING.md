# Contributing

Contributions are welcome. Please keep the following standards:

1. **Tests first for statistics.** Any new diagnostic needs a test
   against a known analytic value or a constructed case with a
   hand-computable answer, not only a smoke test.
2. **Honest labels.** Synthetic data must be labeled synthetic, with
   the seed and data-generating process documented. Results in the
   README must come from an actual run and match `results/`.
3. **No paid services.** The toolkit must run locally with open-source
   dependencies only.
4. **Thresholds are heuristics.** Document the source of any
   pass/warn/fail threshold; do not present conventions as regulatory
   requirements.
5. Run `python -m pytest` and `python scripts/run_validation.py`
   before submitting a change, and update the changelog.
