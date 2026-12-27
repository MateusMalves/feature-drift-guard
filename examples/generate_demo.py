"""Generate the demo datasets deterministically (seeded, no downloads).

Scenario: fleet telemetry features feeding an autoscaling model. The
"current" extract simulates a bad deploy: CPU distribution shifts up, a new
region appears, and the missing-value rate spikes on memory.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

HERE = Path(__file__).parent


def write_dataset(
    path: Path, *, seed: int, cpu_mean: float, regions, weights, memory_missing: float
) -> None:
    rng = random.Random(seed)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cpu_pct", "memory_pct", "request_latency_ms", "region", "instance_type"])
        for _ in range(4000):
            memory = "" if rng.random() < memory_missing else f"{rng.gauss(60, 8):.2f}"
            writer.writerow(
                [
                    f"{rng.gauss(cpu_mean, 10):.2f}",
                    memory,
                    f"{max(1.0, rng.gauss(120, 30)):.1f}",
                    rng.choices(regions, weights=weights)[0],
                    rng.choices(["small", "large"], weights=(0.8, 0.2))[0],
                ]
            )


if __name__ == "__main__":
    write_dataset(
        HERE / "reference.csv",
        seed=11,
        cpu_mean=50.0,
        regions=["sa-east", "us-east", "eu-west"],
        weights=(0.6, 0.3, 0.1),
        memory_missing=0.01,
    )
    write_dataset(
        HERE / "current-drifted.csv",
        seed=12,
        cpu_mean=68.0,
        regions=["sa-east", "us-east", "eu-west", "ap-south"],
        weights=(0.45, 0.25, 0.1, 0.2),
        memory_missing=0.18,
    )
    write_dataset(
        HERE / "current-stable.csv",
        seed=13,
        cpu_mean=50.5,
        regions=["sa-east", "us-east", "eu-west"],
        weights=(0.59, 0.31, 0.10),
        memory_missing=0.012,
    )
    print("wrote reference.csv, current-stable.csv, current-drifted.csv")
