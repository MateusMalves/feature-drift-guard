import json
import random
from datetime import date

import pytest

from feature_drift_guard import Severity, build_profile, check_drift
from feature_drift_guard.io import InputError, read_rows
from feature_drift_guard.models import DatasetProfile
from feature_drift_guard.policy import Policy, Waiver
from feature_drift_guard.profile import ProfileConfig


def telemetry_rows(
    n=2000, *, cpu_mean=50.0, seed=7, region_weights=(0.6, 0.3, 0.1), missing_rate=0.0
):
    rng = random.Random(seed)
    regions = ["sa-east", "us-east", "eu-west"]
    rows = []
    for _ in range(n):
        cpu = None if rng.random() < missing_rate else f"{rng.gauss(cpu_mean, 10):.3f}"
        rows.append(
            {
                "cpu_pct": cpu,
                "memory_pct": f"{rng.gauss(60, 8):.3f}",
                "region": rng.choices(regions, weights=region_weights)[0],
                "instance_type": rng.choices(["small", "large"], weights=(0.8, 0.2))[0],
            }
        )
    return rows


def test_profile_infers_kinds_and_round_trips():
    profile = build_profile(telemetry_rows())
    assert profile.features["cpu_pct"].kind == "numeric"
    assert profile.features["region"].kind == "categorical"
    assert profile.rows == 2000
    restored = DatasetProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
    assert restored.features["cpu_pct"].numeric.mean == pytest.approx(
        profile.features["cpu_pct"].numeric.mean
    )
    with pytest.raises(ValueError, match="format_version"):
        DatasetProfile.from_dict(
            {"format_version": 99, "rows": 1, "duplicate_rows": 0, "features": {}}
        )


def test_profile_rejects_empty_and_all_missing():
    with pytest.raises(InputError):
        build_profile([])
    with pytest.raises(InputError, match="entirely missing"):
        build_profile([{"a": None}, {"a": None}])


def test_kind_override_and_unknown_column():
    rows = [{"code": str(i % 3)} for i in range(300)]
    profile = build_profile(rows, ProfileConfig(kind_overrides={"code": "categorical"}))
    assert profile.features["code"].kind == "categorical"
    with pytest.raises(InputError, match="unknown columns"):
        build_profile(rows, ProfileConfig(kind_overrides={"nope": "numeric"}))


def test_same_distribution_passes():
    reference = build_profile(telemetry_rows(seed=1))
    report = check_drift(reference, telemetry_rows(seed=2))
    assert report.worst_severity is Severity.OK, report.to_dict()["findings"]


def test_mean_shift_fails_gate():
    reference = build_profile(telemetry_rows(seed=1))
    report = check_drift(reference, telemetry_rows(seed=2, cpu_mean=75.0))
    assert report.worst_severity is Severity.FAIL
    checks = {f.check for f in report.findings if f.feature == "cpu_pct"}
    assert {"psi", "ks_statistic", "mean_shift_std"} <= checks
    assert report.metrics["cpu_pct"]["ks_p_value"] < report.metrics["cpu_pct"]["ks_adjusted_alpha"]


def test_categorical_shift_and_unseen_categories():
    reference = build_profile(telemetry_rows(seed=1))
    current = telemetry_rows(seed=2, region_weights=(0.1, 0.1, 0.8))
    for row in current[:200]:  # 10% brand-new region
        row["region"] = "ap-south"
    report = check_drift(reference, current)
    checks = {f.check: f for f in report.findings if f.feature == "region"}
    assert checks["js_divergence"].severity is Severity.FAIL
    assert checks["unseen_category_rate"].severity is Severity.FAIL


def test_missing_rate_spike_is_caught():
    reference = build_profile(telemetry_rows(seed=1))
    report = check_drift(reference, telemetry_rows(seed=2, missing_rate=0.30))
    finding = next(f for f in report.findings if f.check == "missing_rate_delta")
    assert finding.feature == "cpu_pct"
    assert finding.severity is Severity.FAIL


def test_schema_changes():
    reference = build_profile(telemetry_rows(seed=1))
    current = telemetry_rows(seed=2)
    for row in current:
        del row["memory_pct"]
        row["gpu_pct"] = "12.0"
    report = check_drift(reference, current)
    by_check = {f.check: f for f in report.findings}
    assert by_check["schema_missing_feature"].severity is Severity.FAIL
    assert by_check["schema_new_feature"].severity is Severity.WARN


def test_duplicate_rows_detected():
    reference = build_profile(telemetry_rows(seed=1))
    current = telemetry_rows(n=500, seed=2)
    current += [dict(current[0])] * 100
    report = check_drift(reference, current)
    assert report.metrics["__dataset__"]["duplicate_rate"] == pytest.approx(100 / 600)
    assert any(f.check == "duplicate_rate" for f in report.findings)


def test_constant_reference_feature():
    reference = build_profile([{"flag": "1.0", "x": str(i)} for i in range(500)])
    same = check_drift(reference, [{"flag": "1.0", "x": str(i)} for i in range(500)])
    assert same.metrics["flag"]["psi"] == 0.0
    changed = check_drift(reference, [{"flag": "2.0", "x": str(i)} for i in range(500)])
    assert changed.metrics["flag"]["mean_shift_std"] == 999.0
    assert changed.worst_severity is Severity.FAIL


def test_waiver_suppresses_until_expiry_then_warns():
    reference = build_profile(telemetry_rows(seed=1))
    current = telemetry_rows(seed=2, cpu_mean=75.0)
    policy = Policy(
        waivers=[
            Waiver("cpu_pct", "psi", date(2027, 1, 31), "known load-test window"),
            Waiver("cpu_pct", "ks_statistic", date(2027, 1, 31), "known load-test window"),
            Waiver("cpu_pct", "mean_shift_std", date(2027, 1, 31), "known load-test window"),
        ]
    )
    waived = check_drift(reference, current, policy, today=date(2027, 1, 15))
    assert waived.worst_severity is Severity.OK
    assert waived.counts()["waived"] == 3

    expired = check_drift(reference, current, policy, today=date(2027, 2, 1))
    assert expired.worst_severity is Severity.FAIL
    assert any(f.check == "waiver_expired" for f in expired.findings)


def test_readers_csv_jsonl_and_errors(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("cpu,region\n10,sa-east\nNA,us-east\n", encoding="utf-8")
    assert list(read_rows(csv_path)) == [
        {"cpu": "10", "region": "sa-east"},
        {"cpu": None, "region": "us-east"},
    ]

    jsonl_path = tmp_path / "data.jsonl"
    jsonl_path.write_text('{"cpu": 10, "region": null}\n\n{"cpu": 11}\n', encoding="utf-8")
    assert list(read_rows(jsonl_path)) == [{"cpu": "10", "region": None}, {"cpu": "11"}]

    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(InputError, match="not valid JSON"):
        list(read_rows(bad))
    with pytest.raises(InputError, match="unsupported file type"):
        list(read_rows(tmp_path / "data.parquet"))
