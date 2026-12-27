# Changelog

## 0.1.0 — 2026-12-27

- Reference profiling for CSV/JSONL: kind inference with overrides, quantile
  bins, bounded deterministic reservoir sample, categorical frequencies,
  missing rates, duplicate-row detection.
- Drift checks: PSI, Kolmogorov–Smirnov (statistic + asymptotic p-value with
  Bonferroni-adjusted alpha reported), mean shift in reference sigma,
  Jensen–Shannon divergence, unseen-category rate, missing-rate delta,
  duplicate rate, schema changes.
- TOML policy: global and per-feature [warn, fail] thresholds, `fail_on`,
  expiring waivers with mandatory reasons.
- CLI (`profile` / `check`) with exit codes 0/1/2, Markdown and JSON reports.
- Zero runtime dependencies; 31 tests; CI on Python 3.11–3.13.
