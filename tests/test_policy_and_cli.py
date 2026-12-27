import json
import random

import pytest

from feature_drift_guard import Severity, build_profile, check_drift
from feature_drift_guard.cli import main
from feature_drift_guard.io import InputError
from feature_drift_guard.policy import load_policy
from feature_drift_guard.report import render_json, render_markdown


def write_csv(path, n=1500, cpu_mean=50.0, seed=3):
    rng = random.Random(seed)
    lines = ["cpu_pct,region"]
    for _ in range(n):
        region = rng.choices(["sa-east", "us-east"], weights=(0.7, 0.3))[0]
        lines.append(f"{rng.gauss(cpu_mean, 10):.3f},{region}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_policy_defaults_and_overrides(tmp_path):
    policy_path = tmp_path / "policy.toml"
    policy_path.write_text(
        """
        [gate]
        fail_on = "warn"

        [thresholds]
        psi = [0.05, 0.15]

        [features.cpu_pct.thresholds]
        psi = [0.20, 0.40]

        [[waivers]]
        feature = "region"
        check = "js_divergence"
        expires = "2027-06-30"
        reason = "planned region migration"
        """,
        encoding="utf-8",
    )
    policy = load_policy(policy_path)
    assert policy.fail_on is Severity.WARN
    assert policy.threshold_for("cpu_pct", "psi") == (0.20, 0.40)
    assert policy.threshold_for("other", "psi") == (0.05, 0.15)
    assert policy.waivers[0].reason == "planned region migration"


@pytest.mark.parametrize(
    "body",
    [
        "[thresholds]\nunknown_metric = [0.1, 0.2]\n",
        "[thresholds]\npsi = [0.3, 0.2]\n",
        '[gate]\nfail_on = "never"\n',
        "[[waivers]]\nfeature='a'\ncheck='psi'\nexpires='2027-01-01'\nreason=''\n",
        "not [valid toml",
    ],
)
def test_policy_rejects_bad_files(tmp_path, body):
    path = tmp_path / "policy.toml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(InputError):
        load_policy(path)


def test_cli_profile_check_exit_codes(tmp_path, capsys):
    reference_csv = tmp_path / "reference.csv"
    same_csv = tmp_path / "same.csv"
    drifted_csv = tmp_path / "drifted.csv"
    profile_json = tmp_path / "profile.json"
    write_csv(reference_csv, seed=1)
    write_csv(same_csv, seed=2)
    write_csv(drifted_csv, cpu_mean=80.0, seed=2)

    assert main(["profile", str(reference_csv), "--out", str(profile_json)]) == 0
    assert main(["check", str(profile_json), str(same_csv)]) == 0
    assert main(["check", str(profile_json), str(drifted_csv)]) == 1
    output = capsys.readouterr().out
    assert "Verdict: **fail**" in output

    report_path = tmp_path / "report.json"
    assert (
        main(
            [
                "check",
                str(profile_json),
                str(drifted_csv),
                "--format",
                "json",
                "--out",
                str(report_path),
            ]
        )
        == 1
    )
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == "fail"
    assert payload["metrics"]["cpu_pct"]["psi"] > 0.25


def test_cli_input_errors_are_exit_2(tmp_path):
    assert main(["profile", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "p.json")]) == 2
    bad_profile = tmp_path / "profile.json"
    bad_profile.write_text("{broken", encoding="utf-8")
    data = tmp_path / "data.csv"
    write_csv(data)
    assert main(["check", str(bad_profile), str(data)]) == 2


def test_reports_render():
    rows = [{"x": str(float(i % 50)), "kind": "a" if i % 3 else "b"} for i in range(900)]
    reference = build_profile(rows)
    report = check_drift(reference, [{"x": "500.0", "kind": "z"}] * 900)
    markdown = render_markdown(report)
    assert "# Feature drift report" in markdown
    assert "cpu" not in markdown
    payload = json.loads(render_json(report))
    assert payload["counts"]["fail"] >= 1
