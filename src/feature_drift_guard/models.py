"""Data model: profiles, findings and the gate verdict."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import IntEnum
from typing import Any

PROFILE_FORMAT_VERSION = 1


class Severity(IntEnum):
    OK = 0
    WARN = 1
    FAIL = 2

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass
class NumericProfile:
    count: int
    missing: int
    mean: float
    std: float
    minimum: float
    maximum: float
    bin_edges: list[float]
    bin_proportions: list[float]
    sample: list[float]  # bounded reservoir sample, for the KS test


@dataclass
class CategoricalProfile:
    count: int
    missing: int
    frequencies: dict[str, float]  # top categories; the tail is folded into __other__
    distinct: int


@dataclass
class FeatureProfile:
    name: str
    kind: str  # "numeric" | "categorical"
    numeric: NumericProfile | None = None
    categorical: CategoricalProfile | None = None

    @property
    def count(self) -> int:
        profile = self.numeric or self.categorical
        assert profile is not None
        return profile.count

    @property
    def missing_rate(self) -> float:
        profile = self.numeric or self.categorical
        assert profile is not None
        total = profile.count + profile.missing
        return profile.missing / total if total else 0.0


@dataclass
class DatasetProfile:
    rows: int
    duplicate_rows: int
    features: dict[str, FeatureProfile]
    format_version: int = PROFILE_FORMAT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DatasetProfile:
        if data.get("format_version") != PROFILE_FORMAT_VERSION:
            raise ValueError(
                f"unsupported profile format_version {data.get('format_version')!r}; "
                f"expected {PROFILE_FORMAT_VERSION} — rebuild the profile"
            )
        features: dict[str, FeatureProfile] = {}
        for name, raw in data["features"].items():
            features[name] = FeatureProfile(
                name=raw["name"],
                kind=raw["kind"],
                numeric=NumericProfile(**raw["numeric"]) if raw.get("numeric") else None,
                categorical=(
                    CategoricalProfile(**raw["categorical"]) if raw.get("categorical") else None
                ),
            )
        return cls(
            rows=data["rows"],
            duplicate_rows=data["duplicate_rows"],
            features=features,
            format_version=data["format_version"],
        )


@dataclass
class Finding:
    feature: str
    check: str
    severity: Severity
    value: float | None
    threshold: float | None
    message: str
    waived: bool = False
    waiver_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.label
        return data


@dataclass
class DriftReport:
    reference_rows: int
    current_rows: int
    findings: list[Finding] = field(default_factory=list)
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def worst_severity(self) -> Severity:
        active = [f.severity for f in self.findings if not f.waived]
        return max(active, default=Severity.OK)

    def counts(self) -> dict[str, int]:
        result = {"ok": 0, "warn": 0, "fail": 0, "waived": 0}
        for finding in self.findings:
            if finding.waived:
                result["waived"] += 1
            else:
                result[finding.severity.label] += 1
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_rows": self.reference_rows,
            "current_rows": self.current_rows,
            "verdict": self.worst_severity.label,
            "counts": self.counts(),
            "metrics": self.metrics,
            "findings": [f.to_dict() for f in self.findings],
        }
