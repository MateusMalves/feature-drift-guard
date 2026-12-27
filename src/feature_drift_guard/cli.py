"""Command line interface.

Exit codes are the contract with CI: 0 gate passes, 1 gate fails,
2 input/usage error (a broken file must never look like drift, or vice versa).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .drift import check_drift
from .io import InputError, read_rows
from .models import DatasetProfile
from .policy import load_policy
from .profile import ProfileConfig, build_profile
from .report import exit_code, render_json, render_markdown


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="feature-drift-guard",
        description="Profile a reference dataset and gate new data against it for drift.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    profile = sub.add_parser("profile", help="build a reference profile from CSV/JSONL")
    profile.add_argument("dataset")
    profile.add_argument("--out", required=True, help="where to write the profile JSON")
    profile.add_argument("--bins", type=int, default=10)
    profile.add_argument("--sample-cap", type=int, default=5000)
    profile.add_argument(
        "--kind",
        action="append",
        default=[],
        metavar="COLUMN=numeric|categorical",
        help="force a column kind instead of inferring it (repeatable)",
    )

    check = sub.add_parser("check", help="gate a dataset against a reference profile")
    check.add_argument("profile", help="profile JSON built by the profile command")
    check.add_argument("dataset")
    check.add_argument("--policy", help="policy TOML (defaults apply when omitted)")
    check.add_argument("--format", choices=["markdown", "json"], default="markdown")
    check.add_argument("--out", help="write the report here instead of stdout")
    return parser


def _kind_overrides(entries: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for entry in entries:
        name, sep, kind = entry.partition("=")
        if not sep or kind not in {"numeric", "categorical"}:
            raise InputError(f"--kind expects COLUMN=numeric|categorical, got {entry!r}")
        overrides[name] = kind
    return overrides


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "profile":
            config = ProfileConfig(
                bins=args.bins,
                sample_cap=args.sample_cap,
                kind_overrides=_kind_overrides(args.kind),
            )
            profile = build_profile(read_rows(args.dataset), config)
            Path(args.out).write_text(
                json.dumps(profile.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            kinds = {}
            for feature in profile.features.values():
                kinds[feature.kind] = kinds.get(feature.kind, 0) + 1
            print(
                f"profiled {profile.rows} rows, {len(profile.features)} features "
                f"({kinds}) -> {args.out}"
            )
            return 0

        try:
            reference = DatasetProfile.from_dict(
                json.loads(Path(args.profile).read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise InputError(f"cannot load profile {args.profile}: {exc}") from exc
        policy = load_policy(args.policy)
        report = check_drift(reference, read_rows(args.dataset), policy)
        rendered = render_json(report) if args.format == "json" else render_markdown(report)
        if args.out:
            Path(args.out).write_text(rendered, encoding="utf-8")
        else:
            sys.stdout.write(rendered)
        return exit_code(report, policy.fail_on)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
