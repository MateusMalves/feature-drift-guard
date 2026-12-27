"""Gate policy: thresholds, per-feature overrides and expiring waivers.

Policy is a TOML file so it can be reviewed in the same pull request as the
pipeline change that motivates it. A waiver suppresses one check on one
feature until a date, with a mandatory reason — an expired waiver becomes a
finding of its own instead of silently rotting.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .io import InputError
from .models import Severity

# metric -> (warn, fail). PSI/JS conventions are the usual industry bands;
# they are defaults to argue with in review, not laws of nature.
DEFAULT_THRESHOLDS: dict[str, tuple[float, float]] = {
    "psi": (0.10, 0.25),
    "ks_statistic": (0.10, 0.20),
    "mean_shift_std": (0.25, 0.50),
    "js_divergence": (0.05, 0.10),
    "unseen_category_rate": (0.01, 0.05),
    "missing_rate_delta": (0.02, 0.05),
    "duplicate_rate": (0.01, 0.05),
}


@dataclass(frozen=True)
class Waiver:
    feature: str
    check: str
    expires: date
    reason: str


@dataclass
class Policy:
    thresholds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_THRESHOLDS)
    )
    feature_thresholds: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    waivers: list[Waiver] = field(default_factory=list)
    fail_on: Severity = Severity.FAIL
    ks_alpha: float = 0.01

    def threshold_for(self, feature: str, metric: str) -> tuple[float, float]:
        per_feature = self.feature_thresholds.get(feature, {})
        if metric in per_feature:
            return per_feature[metric]
        return self.thresholds[metric]

    def severity_for(self, feature: str, metric: str, value: float) -> Severity:
        warn, fail = self.threshold_for(feature, metric)
        if value >= fail:
            return Severity.FAIL
        if value >= warn:
            return Severity.WARN
        return Severity.OK


def _parse_thresholds(raw: dict, where: str) -> dict[str, tuple[float, float]]:
    parsed: dict[str, tuple[float, float]] = {}
    for metric, pair in raw.items():
        if metric not in DEFAULT_THRESHOLDS:
            raise InputError(f"{where}: unknown metric {metric!r}")
        if not (isinstance(pair, list) and len(pair) == 2):
            raise InputError(f"{where}: {metric} must be [warn, fail]")
        warn, fail = float(pair[0]), float(pair[1])
        if not 0 <= warn <= fail:
            raise InputError(f"{where}: {metric} needs 0 <= warn <= fail, got {pair}")
        parsed[metric] = (warn, fail)
    return parsed


def load_policy(path: str | Path | None) -> Policy:
    if path is None:
        return Policy()
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise InputError(f"cannot read policy {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise InputError(f"policy {path} is not valid TOML: {exc}") from exc

    policy = Policy()
    gate = raw.get("gate", {})
    fail_on = gate.get("fail_on", "fail")
    if fail_on not in {"warn", "fail"}:
        raise InputError("gate.fail_on must be 'warn' or 'fail'")
    policy.fail_on = Severity.WARN if fail_on == "warn" else Severity.FAIL
    if "ks_alpha" in gate:
        policy.ks_alpha = float(gate["ks_alpha"])
        if not 0 < policy.ks_alpha < 1:
            raise InputError("gate.ks_alpha must be in (0, 1)")

    policy.thresholds.update(_parse_thresholds(raw.get("thresholds", {}), "thresholds"))
    for feature, table in raw.get("features", {}).items():
        policy.feature_thresholds[feature] = _parse_thresholds(
            table.get("thresholds", {}), f"features.{feature}.thresholds"
        )

    for entry in raw.get("waivers", []):
        try:
            expires = date.fromisoformat(str(entry["expires"]))
            waiver = Waiver(
                feature=str(entry["feature"]),
                check=str(entry["check"]),
                expires=expires,
                reason=str(entry["reason"]).strip(),
            )
        except (KeyError, ValueError) as exc:
            raise InputError(f"invalid waiver {entry!r}: {exc}") from exc
        if not waiver.reason:
            raise InputError(f"waiver for {waiver.feature}/{waiver.check} needs a reason")
        policy.waivers.append(waiver)
    return policy
