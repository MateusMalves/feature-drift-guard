"""Statistical primitives, implemented on the standard library only.

Every function here is deterministic and side-effect free so the gate gives
the same verdict on a laptop, in CI and in a scheduled batch job.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence

EPSILON = 1e-4  # proportion floor; keeps PSI/JS finite on empty bins


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile (the ``numpy.quantile`` default method)."""
    if not sorted_values:
        raise ValueError("quantile of an empty sample")
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"q must be in [0, 1], got {q}")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[int(position)])
    weight = position - lower
    return float(sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight)


def mean_and_std(values: Sequence[float]) -> tuple[float, float]:
    """Population mean/std via ``math.fsum`` (exact rounding, order-stable)."""
    if not values:
        raise ValueError("mean of an empty sample")
    mean = math.fsum(values) / len(values)
    variance = math.fsum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(variance)


def quantile_bin_edges(sorted_values: Sequence[float], bins: int) -> list[float]:
    """Interior edges splitting the reference sample into ~equal-mass bins.

    Duplicate edges (constant or near-constant features) are dropped, so the
    result may hold fewer than ``bins - 1`` edges. An empty result means the
    feature is constant and bin-based metrics are meaningless for it.
    """
    if bins < 2:
        raise ValueError("bins must be >= 2")
    edges: list[float] = []
    for i in range(1, bins):
        edge = quantile(sorted_values, i / bins)
        if not edges or edge > edges[-1]:
            edges.append(edge)
    # An edge equal to the max would create an always-empty top bin.
    return [e for e in edges if e < sorted_values[-1]]


def bin_proportions(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    """Share of ``values`` falling in each of the ``len(edges) + 1`` bins."""
    if not values:
        raise ValueError("bin proportions of an empty sample")
    counts = [0] * (len(edges) + 1)
    for value in values:
        counts[bisect_right(edges, value)] += 1
    total = len(values)
    return [c / total for c in counts]


def population_stability_index(
    expected: Sequence[float], actual: Sequence[float], epsilon: float = EPSILON
) -> float:
    """PSI between two binned distributions: sum((a-e) * ln(a/e)).

    Conventional reading: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major
    shift. Proportions are floored at ``epsilon`` so empty bins stay finite;
    the floor is documented because it caps how large PSI can get.
    """
    if len(expected) != len(actual) or not expected:
        raise ValueError("PSI needs two non-empty distributions of equal length")
    total = 0.0
    for e, a in zip(expected, actual, strict=True):
        e = max(e, epsilon)
        a = max(a, epsilon)
        total += (a - e) * math.log(a / e)
    return total


def ks_statistic(sample_a: Sequence[float], sample_b: Sequence[float]) -> float:
    """Two-sample Kolmogorov-Smirnov D: max |ECDF_a(x) - ECDF_b(x)|."""
    if not sample_a or not sample_b:
        raise ValueError("KS needs two non-empty samples")
    a = sorted(sample_a)
    b = sorted(sample_b)
    d = 0.0
    for value in sorted(set(a) | set(b)):
        diff = abs(bisect_right(a, value) / len(a) - bisect_right(b, value) / len(b))
        d = max(d, diff)
    return d


def ks_p_value(d: float, n_a: int, n_b: int) -> float:
    """Asymptotic two-sample KS p-value (Kolmogorov distribution series).

    Uses the standard effective-sample correction
    ``(sqrt(n_e) + 0.12 + 0.11/sqrt(n_e)) * D``. Accurate enough for a gate;
    it is not a substitute for an exact test in a publication.
    """
    if n_a <= 0 or n_b <= 0:
        raise ValueError("sample sizes must be positive")
    if d <= 0.0:
        return 1.0
    n_eff = (n_a * n_b) / (n_a + n_b)
    root = math.sqrt(n_eff)
    lam = (root + 0.12 + 0.11 / root) * d
    # P(K > lam) = 2 * sum_{k>=1} (-1)^(k-1) exp(-2 k^2 lam^2)
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * (k * lam) ** 2)
        total += term if k % 2 == 1 else -term
        if term < 1e-12:
            break
    return min(1.0, max(0.0, 2.0 * total))


def jensen_shannon_divergence(
    expected: Mapping[str, float], actual: Mapping[str, float], epsilon: float = EPSILON
) -> float:
    """JS divergence (base 2, so in [0, 1]) between categorical distributions."""
    keys = set(expected) | set(actual)
    if not keys:
        raise ValueError("JS divergence of empty distributions")

    def _kl(p: Mapping[str, float], m: Mapping[str, float]) -> float:
        return math.fsum(
            max(p.get(k, 0.0), epsilon) * math.log2(max(p.get(k, 0.0), epsilon) / m[k])
            for k in keys
        )

    midpoint = {
        k: (max(expected.get(k, 0.0), epsilon) + max(actual.get(k, 0.0), epsilon)) / 2.0
        for k in keys
    }
    return min(1.0, max(0.0, 0.5 * _kl(expected, midpoint) + 0.5 * _kl(actual, midpoint)))


def reservoir_sample(values: Sequence[float], cap: int, seed: int) -> list[float]:
    """Deterministic bounded sample (Algorithm R with a seeded LCG).

    Keeps profiles small on wide/high-volume data while staying reproducible:
    same input + same seed -> same sample, on every machine. A private LCG is
    used instead of ``random`` so the sequence cannot drift across Python
    versions.
    """
    if cap <= 0:
        raise ValueError("cap must be positive")
    if len(values) <= cap:
        return list(values)
    state = (seed & 0xFFFFFFFF) or 0x9E3779B9

    def next_int(bound: int) -> int:
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return state % bound

    sample = list(values[:cap])
    for index in range(cap, len(values)):
        slot = next_int(index + 1)
        if slot < cap:
            sample[slot] = values[index]
    return sample


def stable_seed(name: str) -> int:
    """FNV-1a hash: stable across runs, unlike the salted builtin ``hash``."""
    result = 0x811C9DC5
    for byte in name.encode("utf-8"):
        result = ((result ^ byte) * 0x01000193) & 0xFFFFFFFF
    return result


__all__ = [
    "EPSILON",
    "bin_proportions",
    "jensen_shannon_divergence",
    "ks_p_value",
    "ks_statistic",
    "mean_and_std",
    "population_stability_index",
    "quantile",
    "quantile_bin_edges",
    "reservoir_sample",
    "stable_seed",
]
