"""Build a reference profile from a dataset, in one streaming pass."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from . import stats
from .io import InputError, parse_number, row_fingerprint
from .models import CategoricalProfile, DatasetProfile, FeatureProfile, NumericProfile

OTHER_CATEGORY = "__other__"


@dataclass(frozen=True)
class ProfileConfig:
    bins: int = 10
    sample_cap: int = 5000
    max_categories: int = 50
    # A column is numeric when at least this share of non-missing values parse
    # as finite numbers. Below it, the column is categorical and the numbers
    # in it are just labels — guessing wrong here would poison every metric.
    numeric_threshold: float = 0.9
    kind_overrides: Mapping[str, str] | None = None


class _ColumnAccumulator:
    def __init__(self) -> None:
        self.missing = 0
        self.numbers: list[float] = []
        self.labels: Counter[str] = Counter()
        self.non_numeric = 0

    def add(self, value: str | None) -> None:
        if value is None:
            self.missing += 1
            return
        self.labels[value] += 1
        number = parse_number(value)
        if number is None:
            self.non_numeric += 1
        else:
            self.numbers.append(number)

    @property
    def present(self) -> int:
        return sum(self.labels.values())


def build_profile(
    rows: Iterable[dict[str, str | None]], config: ProfileConfig | None = None
) -> DatasetProfile:
    config = config or ProfileConfig()
    overrides = dict(config.kind_overrides or {})
    for name, kind in overrides.items():
        if kind not in {"numeric", "categorical"}:
            raise InputError(f"kind override for {name!r} must be numeric|categorical")

    columns: dict[str, _ColumnAccumulator] = {}
    fingerprints: set[str] = set()
    row_count = 0
    duplicate_rows = 0

    for row in rows:
        row_count += 1
        for name in row:
            columns.setdefault(name, _ColumnAccumulator())
        for name, accumulator in columns.items():
            accumulator.add(row.get(name))
        fingerprint = row_fingerprint(row, sorted(row))
        if fingerprint in fingerprints:
            duplicate_rows += 1
        else:
            fingerprints.add(fingerprint)

    if row_count == 0:
        raise InputError("dataset has no rows")
    unknown_overrides = set(overrides) - set(columns)
    if unknown_overrides:
        raise InputError(f"kind overrides for unknown columns: {sorted(unknown_overrides)}")

    features = {
        name: _finish_feature(name, acc, overrides.get(name), config)
        for name, acc in columns.items()
    }
    return DatasetProfile(rows=row_count, duplicate_rows=duplicate_rows, features=features)


def _finish_feature(
    name: str, acc: _ColumnAccumulator, override: str | None, config: ProfileConfig
) -> FeatureProfile:
    present = acc.present
    numeric_share = len(acc.numbers) / present if present else 0.0
    kind = override or ("numeric" if numeric_share >= config.numeric_threshold else "categorical")

    if kind == "numeric":
        if not acc.numbers:
            raise InputError(f"column {name!r} has no numeric values to profile")
        ordered = sorted(acc.numbers)
        mean, std = stats.mean_and_std(ordered)
        edges = stats.quantile_bin_edges(ordered, config.bins)
        proportions = stats.bin_proportions(ordered, edges) if edges else [1.0]
        sample = stats.reservoir_sample(acc.numbers, config.sample_cap, stats.stable_seed(name))
        return FeatureProfile(
            name=name,
            kind="numeric",
            numeric=NumericProfile(
                count=len(acc.numbers),
                missing=acc.missing + acc.non_numeric,
                mean=mean,
                std=std,
                minimum=ordered[0],
                maximum=ordered[-1],
                bin_edges=edges,
                bin_proportions=proportions,
                sample=sample,
            ),
        )

    if present == 0:
        raise InputError(f"column {name!r} is entirely missing")
    top = acc.labels.most_common(config.max_categories)
    frequencies = {label: count / present for label, count in top}
    covered = sum(frequencies.values())
    if covered < 1.0:
        frequencies[OTHER_CATEGORY] = 1.0 - covered
    return FeatureProfile(
        name=name,
        kind="categorical",
        categorical=CategoricalProfile(
            count=present,
            missing=acc.missing,
            frequencies=frequencies,
            distinct=len(acc.labels),
        ),
    )
