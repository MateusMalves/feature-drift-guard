"""Compare a current dataset against a reference profile and apply policy."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from datetime import date

from . import stats
from .io import InputError, parse_number, row_fingerprint
from .models import DatasetProfile, DriftReport, Finding, Severity
from .policy import Policy
from .profile import OTHER_CATEGORY, ProfileConfig


def check_drift(
    reference: DatasetProfile,
    rows: Iterable[dict[str, str | None]],
    policy: Policy | None = None,
    *,
    today: date | None = None,
    sample_cap: int = 5000,
) -> DriftReport:
    policy = policy or Policy()
    today = today or date.today()

    numeric_values: dict[str, list[float]] = {}
    labels: dict[str, Counter[str]] = {}
    missing: Counter[str] = Counter()
    present_columns: set[str] = set()
    fingerprints: set[str] = set()
    row_count = 0
    duplicate_rows = 0

    for row in rows:
        row_count += 1
        present_columns.update(row)
        fingerprint = row_fingerprint(row, sorted(row))
        if fingerprint in fingerprints:
            duplicate_rows += 1
        else:
            fingerprints.add(fingerprint)
        for name, feature in reference.features.items():
            value = row.get(name)
            if value is None:
                missing[name] += 1
            elif feature.kind == "numeric":
                number = parse_number(value)
                if number is None:
                    missing[name] += 1  # unparseable counts as missing, and is reported so
                else:
                    numeric_values.setdefault(name, []).append(number)
            else:
                labels.setdefault(name, Counter())[value] += 1

    if row_count == 0:
        raise InputError("current dataset has no rows")

    report = DriftReport(reference_rows=reference.rows, current_rows=row_count)
    _schema_findings(reference, present_columns, report)
    _duplicate_finding(row_count, duplicate_rows, policy, report)

    numeric_features = [f for f in reference.features.values() if f.kind == "numeric"]
    # Bonferroni: with many features, some KS p-values dip below alpha by
    # chance alone. The gate uses the adjusted alpha and reports both.
    adjusted_alpha = policy.ks_alpha / max(1, len(numeric_features))

    for name in sorted(reference.features):
        if name not in present_columns:
            continue  # already a schema finding; metrics would be fiction
        feature = reference.features[name]
        metrics: dict[str, float] = {}
        report.metrics[name] = metrics

        current_missing_rate = missing[name] / row_count
        delta = abs(current_missing_rate - feature.missing_rate)
        metrics["missing_rate_delta"] = delta
        _metric_finding(
            report,
            policy,
            name,
            "missing_rate_delta",
            delta,
            f"missing rate {feature.missing_rate:.3f} -> {current_missing_rate:.3f}",
        )

        if feature.kind == "numeric":
            _numeric_findings(
                name,
                feature,
                numeric_values.get(name, []),
                policy,
                adjusted_alpha,
                sample_cap,
                metrics,
                report,
            )
        else:
            _categorical_findings(
                name, feature, labels.get(name, Counter()), policy, metrics, report
            )

    _apply_waivers(report, policy, today)
    report.findings.sort(key=lambda f: (-f.severity, f.feature, f.check))
    return report


def _metric_finding(report, policy, feature, metric, value, detail) -> None:
    severity = policy.severity_for(feature, metric, value)
    if severity is Severity.OK:
        return
    warn, fail = policy.threshold_for(feature, metric)
    report.findings.append(
        Finding(
            feature=feature,
            check=metric,
            severity=severity,
            value=value,
            threshold=fail if severity is Severity.FAIL else warn,
            message=f"{metric}={value:.4f} ({detail})",
        )
    )


def _schema_findings(reference, present_columns, report) -> None:
    for name in sorted(set(reference.features) - present_columns):
        report.findings.append(
            Finding(
                feature=name,
                check="schema_missing_feature",
                severity=Severity.FAIL,
                value=None,
                threshold=None,
                message="feature present in reference profile is absent from current data",
            )
        )
    for name in sorted(present_columns - set(reference.features)):
        report.findings.append(
            Finding(
                feature=name,
                check="schema_new_feature",
                severity=Severity.WARN,
                value=None,
                threshold=None,
                message="feature not in reference profile; rebuild the profile to cover it",
            )
        )


def _duplicate_finding(row_count, duplicate_rows, policy, report) -> None:
    rate = duplicate_rows / row_count
    report.metrics["__dataset__"] = {"duplicate_rate": rate}
    _metric_finding(
        report,
        policy,
        "__dataset__",
        "duplicate_rate",
        rate,
        f"{duplicate_rows} duplicate rows of {row_count}",
    )


def _numeric_findings(name, feature, values, policy, adjusted_alpha, sample_cap, metrics, report):
    ref = feature.numeric
    assert ref is not None
    if not values:
        report.findings.append(
            Finding(
                feature=name,
                check="no_numeric_values",
                severity=Severity.FAIL,
                value=None,
                threshold=None,
                message="no parseable numeric values in current data",
            )
        )
        return

    if ref.bin_edges:
        actual = stats.bin_proportions(values, ref.bin_edges)
        psi = stats.population_stability_index(ref.bin_proportions, actual)
        metrics["psi"] = psi
        _metric_finding(
            report,
            policy,
            name,
            "psi",
            psi,
            f"reference bins {len(ref.bin_edges) + 1}, n={len(values)}",
        )
    else:
        metrics["psi"] = 0.0  # constant reference feature: PSI is undefined, KS still works

    current_sample = stats.reservoir_sample(values, sample_cap, stats.stable_seed(name))
    d = stats.ks_statistic(ref.sample, current_sample)
    p_value = stats.ks_p_value(d, len(ref.sample), len(current_sample))
    metrics["ks_statistic"] = d
    metrics["ks_p_value"] = p_value
    metrics["ks_adjusted_alpha"] = adjusted_alpha
    _metric_finding(
        report,
        policy,
        name,
        "ks_statistic",
        d,
        f"p={p_value:.3g}, Bonferroni alpha={adjusted_alpha:.3g}",
    )

    mean, _ = stats.mean_and_std(values)
    # Constant reference (std=0): any mean change is an unbounded shift;
    # cap it so reports stay valid JSON and thresholds still trip.
    shift = abs(mean - ref.mean) / ref.std if ref.std > 0 else (0.0 if mean == ref.mean else 999.0)
    metrics["mean_shift_std"] = shift
    _metric_finding(
        report,
        policy,
        name,
        "mean_shift_std",
        shift,
        f"mean {ref.mean:.4g} -> {mean:.4g} (reference std {ref.std:.4g})",
    )


def _categorical_findings(name, feature, counter, policy, metrics, report):
    ref = feature.categorical
    assert ref is not None
    total = sum(counter.values())
    if total == 0:
        report.findings.append(
            Finding(
                feature=name,
                check="no_categorical_values",
                severity=Severity.FAIL,
                value=None,
                threshold=None,
                message="no values in current data",
            )
        )
        return
    known = set(ref.frequencies) - {OTHER_CATEGORY}
    unseen = sum(count for label, count in counter.items() if label not in known)
    unseen_rate = unseen / total
    metrics["unseen_category_rate"] = unseen_rate
    _metric_finding(
        report,
        policy,
        name,
        "unseen_category_rate",
        unseen_rate,
        f"{unseen} of {total} rows carry categories absent from the reference top set",
    )

    # Fold unseen/rare labels into __other__ so JS compares like with like.
    actual: dict[str, float] = {}
    for label, count in counter.items():
        key = label if label in known else OTHER_CATEGORY
        actual[key] = actual.get(key, 0.0) + count / total
    js = stats.jensen_shannon_divergence(ref.frequencies, actual)
    metrics["js_divergence"] = js
    _metric_finding(
        report,
        policy,
        name,
        "js_divergence",
        js,
        f"{ref.distinct} reference categories, {len(counter)} current",
    )


def _apply_waivers(report, policy, today) -> None:
    for waiver in policy.waivers:
        matched = [
            f
            for f in report.findings
            if f.feature == waiver.feature and f.check == waiver.check and not f.waived
        ]
        if waiver.expires < today:
            report.findings.append(
                Finding(
                    feature=waiver.feature,
                    check="waiver_expired",
                    severity=Severity.WARN,
                    value=None,
                    threshold=None,
                    message=(
                        f"waiver for {waiver.check} expired "
                        f"{waiver.expires.isoformat()}: {waiver.reason}"
                    ),
                )
            )
            continue
        for finding in matched:
            finding.waived = True
            finding.waiver_reason = waiver.reason


__all__ = ["ProfileConfig", "check_drift"]
