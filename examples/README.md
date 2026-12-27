# Examples

`generate_demo.py` writes three deterministic synthetic telemetry datasets
(reference, stable, drifted — git-ignored, regenerate any time) and
`policy.toml` is an annotated example gate policy.

```bash
python examples/generate_demo.py
feature-drift-guard profile examples/reference.csv --out profile.json
feature-drift-guard check profile.json examples/current-stable.csv --policy examples/policy.toml
feature-drift-guard check profile.json examples/current-drifted.csv --policy examples/policy.toml
```

The drifted extract simulates a bad deploy: CPU distribution shifted up,
a new region (`ap-south`) at ~20% of rows, and memory missing-rate jumping
from ~1% to ~18%. The stable extract passes the gate.
