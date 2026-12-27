# Architecture

```text
src/feature_drift_guard/
  io.py       streaming CSV/JSONL readers; one missing-value representation
  stats.py    PSI, KS + p-value, JS divergence, quantiles, reservoir sampling
  profile.py  one-pass reference profile builder (kind inference, binning)
  models.py   profile / finding / report dataclasses, profile format version
  policy.py   TOML thresholds, per-feature overrides, expiring waivers
  drift.py    comparison engine: schema, numeric, categorical, duplicates
  report.py   JSON + Markdown rendering, exit-code mapping
  cli.py      profile / check subcommands; exit codes 0 / 1 / 2
```

## Data flow

1. `profile` streams the reference dataset once. Per column it accumulates
   parsed numbers, label counts and missing counts; duplicate rows are
   detected by SHA-256 fingerprint over the row's columns. Numeric columns
   keep a bounded reservoir sample (default 5,000 values) so the profile
   file does not grow with the dataset.
2. The profile is versioned JSON (`format_version`), meant to be committed
   next to the pipeline or stored as a build artifact. Loading an unknown
   version is an input error, not a silent best-effort.
3. `check` streams the current dataset once, accumulating only what the
   metrics need (numeric values per reference feature, label counters,
   missing counts, row fingerprints), then applies policy.

Memory is proportional to the numeric values of the current extract (needed
for binning/KS) plus the bounded profile — fine for batch extracts; a
truly unbounded stream would want online histograms instead, which is a
documented non-goal.

## Why these metrics

- **PSI** on reference quantile bins is the industry-standard "how much did
  the shape move" score and is insensitive to scale. Equal-mass reference
  bins make each bin's expected share ~1/bins, so a PSI move is attributable
  to specific ranges.
- **KS D** catches shape changes PSI bins can hide (e.g. mass moving within
  a bin) and comes with a p-value; the report includes the Bonferroni-adjusted
  alpha because checking 50 features at α=0.01 manufactures false alarms.
  The gate thresholds D itself, not the p-value — with large n, trivially
  small shifts are "significant" but operationally irrelevant.
- **Mean shift in reference σ** is the number an on-call engineer can act on
  without a statistics refresher.
- **JS divergence** is bounded [0, 1] and symmetric, unlike KL, which makes
  thresholds portable across categorical features. Unseen-category rate is
  reported separately because a new label is usually a schema/rollout event,
  not gradual drift.
- **Missing-rate delta and duplicate rate** catch collector/pipeline breakage
  that distribution metrics miss when the surviving rows look normal.

## Determinism

Reservoir sampling uses a seeded LCG with an FNV-1a per-feature seed instead
of `random`/`hash`, so samples — and therefore KS results — are identical
across runs, machines and Python versions. Sums use `math.fsum`. Findings are
sorted by severity, feature, check.

## Failure model

- Input problems (missing file, bad JSON, duplicate CSV columns, unknown
  profile version, invalid policy) → `InputError` → exit 2.
- Drift beyond policy → findings → exit 1 (or warn-level when
  `gate.fail_on = "warn"`).
- Waivers suppress exactly one (feature, check) pair until their expiry;
  expired waivers emit a `waiver_expired` warning so suppression cannot
  become permanent by neglect.
