"""Render a DriftReport as JSON (machines) or Markdown (pull requests)."""

from __future__ import annotations

import json

from .models import DriftReport, Severity


def render_json(report: DriftReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n"


def render_markdown(report: DriftReport) -> str:
    counts = report.counts()
    lines = [
        "# Feature drift report",
        "",
        f"- Reference rows: {report.reference_rows}",
        f"- Current rows: {report.current_rows}",
        f"- Verdict: **{report.worst_severity.label}** "
        f"(fail {counts['fail']}, warn {counts['warn']}, waived {counts['waived']})",
        "",
    ]
    active = [f for f in report.findings if not f.waived]
    if active:
        lines += [
            "| Severity | Feature | Check | Value | Threshold | Detail |",
            "|---|---|---|---:|---:|---|",
        ]
        for finding in active:
            value = f"{finding.value:.4f}" if finding.value is not None else "—"
            threshold = f"{finding.threshold:.4f}" if finding.threshold is not None else "—"
            lines.append(
                f"| {finding.severity.label} | `{finding.feature}` | {finding.check} "
                f"| {value} | {threshold} | {finding.message} |"
            )
        lines.append("")
    else:
        lines += ["No active findings. Distributions match the reference within policy.", ""]

    waived = [f for f in report.findings if f.waived]
    if waived:
        lines += ["## Waived findings", ""]
        for finding in waived:
            lines.append(
                f"- `{finding.feature}` / {finding.check}: {finding.message} "
                f"— waived: {finding.waiver_reason}"
            )
        lines.append("")

    lines += [
        "## Metrics by feature",
        "",
        "| Feature | " + " | ".join(_metric_columns(report)) + " |",
        "|---|" + "---:|" * len(_metric_columns(report)),
    ]
    for feature in sorted(report.metrics):
        row = [f"`{feature}`"]
        for column in _metric_columns(report):
            value = report.metrics[feature].get(column)
            row.append(f"{value:.4f}" if value is not None else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def _metric_columns(report: DriftReport) -> list[str]:
    columns: list[str] = []
    for metrics in report.metrics.values():
        for name in metrics:
            if name not in columns:
                columns.append(name)
    return columns


def exit_code(report: DriftReport, fail_on: Severity) -> int:
    """0 = gate passes, 1 = gate fails. (2 is reserved for input errors.)"""
    return 1 if report.worst_severity >= fail_on else 0
