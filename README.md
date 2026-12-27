# Feature Drift Guard

A drift gate for tabular data: profile a trusted reference dataset once, then
check every new extract against that profile in CI or in a scheduled batch
job. If a feature distribution moves beyond policy, the gate fails with a
report that says *which* feature, *which* metric, and *by how much*.

Built for the gap between "the pipeline ran green" and "the data still looks
like what the model/pipeline was built for" — a bad deploy, a new region, a
collector silently dropping a field. Zero runtime dependencies (Python
standard library only), deterministic output, no network, no paid services.

## How it works

```text
reference.csv ──profile──▶ profile.json ──┐
                                          ├──check──▶ report (md/json) + exit code
current.csv ──────────────────────────────┘        0 pass · 1 gate fails · 2 input error
policy.toml ──────────────────────────────┘
```

**Reference profile** (one streaming pass over CSV/JSONL):

- Column kind inference: numeric when ≥90% of present values parse as finite
  numbers, categorical otherwise; `--kind column=numeric|categorical` overrides.
- Numeric: mean/std, min/max, quantile bin edges + proportions (equal-mass
  bins), and a bounded deterministic reservoir sample (default cap 5,000) for
  the KS test — profiles stay small on high-volume data.
- Categorical: top-category frequencies with the tail folded into `__other__`,
  plus the distinct count.
- Missing rate per feature and a duplicate-row count for the dataset.

**Checks** against new data:

| Check | Applies to | Default warn / fail |
|---|---|---|
| Population Stability Index (reference quantile bins) | numeric | 0.10 / 0.25 |
| Kolmogorov–Smirnov D (+ asymptotic p-value, Bonferroni-adjusted α reported) | numeric | 0.10 / 0.20 |
| Mean shift in reference standard deviations | numeric | 0.25 / 0.50 |
| Jensen–Shannon divergence (base 2) | categorical | 0.05 / 0.10 |
| Unseen-category rate | categorical | 0.01 / 0.05 |
| Missing-rate delta | all | 0.02 / 0.05 |
| Duplicate-row rate | dataset | 0.01 / 0.05 |
| Schema: feature missing / new feature | dataset | fail / warn |

Thresholds, per-feature overrides, `fail_on` and **expiring waivers** (one
check, one feature, mandatory reason, expiry date — an expired waiver becomes
a warning finding instead of rotting) live in a TOML policy file, so they are
reviewed in the same pull request as the pipeline change that motivates them.
See [`examples/policy.toml`](examples/policy.toml).

## Quick start

```bash
pip install .
python examples/generate_demo.py   # deterministic synthetic telemetry data

feature-drift-guard profile examples/reference.csv --out profile.json
feature-drift-guard check profile.json examples/current-stable.csv  --policy examples/policy.toml
echo $?   # 0 — same distribution, gate passes

feature-drift-guard check profile.json examples/current-drifted.csv --policy examples/policy.toml
echo $?   # 1 — CPU shifted +1.8σ, new region at 20%, memory missing-rate +17pp
```

The drifted demo fails with 6 findings, e.g. `cpu_pct psi=2.7134`,
`ks_statistic=0.6295`, `region unseen_category_rate=0.2052`,
`memory_pct missing_rate_delta=0.1687` — while untouched features stay quiet.
`--format json` emits the same report for machines; `--out` writes to a file
(ready to post as a PR comment or attach to a batch run).

Library use:

```python
from feature_drift_guard import build_profile, check_drift, load_policy
from feature_drift_guard.io import read_rows

reference = build_profile(read_rows("reference.csv"))
report = check_drift(reference, read_rows("current.csv"), load_policy("policy.toml"))
print(report.worst_severity, report.counts())
```

## Design decisions

- **Standard library only.** PSI, KS (statistic + Kolmogorov-series p-value),
  JS divergence, quantiles and reservoir sampling are implemented directly and
  unit-tested against known values. No numpy/pandas version drift in the gate
  that is supposed to catch drift.
- **Deterministic.** Seeded LCG reservoir sampling with a stable per-feature
  seed (FNV-1a, not the salted builtin `hash`), `math.fsum` accumulation,
  sorted output. Same input → same verdict on every machine.
- **Exit codes are the CI contract:** `0` pass, `1` gate fails, `2` input
  error. A broken file never looks like drift, and drift never looks like a
  broken file.
- **Honest approximations, documented:** PSI/JS proportions are floored at
  1e-4 (caps the maximum score); the KS p-value is asymptotic; categorical
  comparison folds rare/unseen labels into `__other__`; unparseable values in
  a numeric column count as missing and surface through the missing-rate check.

## Limitations

- Univariate checks only — no multivariate/covariate-joint drift, no concept
  drift (that needs labels), no time-series seasonality handling.
- CSV and JSON Lines input; Parquet/Arrow would need a dependency and is
  deliberately out of scope for the zero-dependency core.
- Profiles store a bounded sample of numeric values; treat `profile.json`
  with the same care as the data it summarises.
- Threshold defaults are conventional bands, not calibrated to your data.
  Tune them per feature in policy, with waivers for known transitions.

## Development

```bash
python -m venv .venv && .venv/bin/pip install pytest ruff
.venv/bin/python -m pytest -q        # 31 tests
.venv/bin/ruff check src tests examples
docker build -t feature-drift-guard .
```

Architecture and metric notes: [`docs/architecture.md`](docs/architecture.md).

## Status

Implemented and tested locally (31 tests: statistics against known values,
profile/drift/policy/CLI behaviour, exit codes) and in CI on Python
3.11–3.13. Demo data is synthetic and generated locally; nothing here talks
to a cloud account or a paid API.
