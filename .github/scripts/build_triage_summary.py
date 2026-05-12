#!/usr/bin/env python3
"""Aggregate scanner outputs into a markdown triage summary.

Used by ``.github/workflows/security-triage.yml`` to combine bandit and
pip-audit results into a single human-readable report and to signal whether
the workflow should open a triage issue.

This script intentionally has no third-party dependencies so it can run on a
freshly provisioned GitHub-hosted runner without any extra ``pip install``
steps.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any


def _load_json(path: pathlib.Path) -> dict[str, Any]:
    """Return parsed JSON from ``path``, or an empty dict if missing/empty."""
    if not path.exists():
        return {}
    text = path.read_text() or ""
    if not text.strip():
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    if isinstance(parsed, dict):
        return parsed
    return {}


def _format_bandit_section(bandit_path: pathlib.Path) -> tuple[str, int]:
    """Return (markdown, total_findings) for the bandit section."""
    data = _load_json(bandit_path)
    results = data.get("results", []) if isinstance(data, dict) else []
    if not results:
        return ("No bandit findings.\n", 0)

    severity_counts: dict[str, int] = {
        "HIGH": 0,
        "MEDIUM": 0,
        "LOW": 0,
        "UNDEFINED": 0,
    }
    for r in results:
        sev = str(r.get("issue_severity", "UNDEFINED")).upper()
        severity_counts[sev] = severity_counts.get(sev, 0) + 1

    lines: list[str] = []
    lines.append(
        "Severity counts: " + ", ".join(f"{k}={v}" for k, v in severity_counts.items())
    )
    lines.append("")
    lines.append("| Severity | Confidence | Rule | File:Line | Description |")
    lines.append("| --- | --- | --- | --- | --- |")
    for r in results[:50]:
        description = str(r.get("issue_text", "")).splitlines()
        first_line = description[0][:200] if description else ""
        lines.append(
            f"| {r.get('issue_severity', '')} "
            f"| {r.get('issue_confidence', '')} "
            f"| {r.get('test_id', '')} "
            f"| `{r.get('filename', '')}:{r.get('line_number', '')}` "
            f"| {first_line} |"
        )
    if len(results) > 50:
        lines.append("")
        lines.append(
            f"_… {len(results) - 50} additional findings truncated. "
            "See the bandit artifact._"
        )
    return ("\n".join(lines) + "\n", len(results))


def _format_pip_audit_section(pip_audit_dir: pathlib.Path) -> tuple[str, int]:
    """Return (markdown, total_vuln_count) for the pip-audit section."""
    if not pip_audit_dir.exists():
        return ("_pip-audit report artifact not available._\n", 0)

    reports = sorted(pip_audit_dir.glob("pip-audit-*.json"))
    if not reports:
        return ("_pip-audit report artifact not available._\n", 0)

    total_vulns = 0
    lines: list[str] = []
    for path in reports:
        data = _load_json(path)
        deps = data.get("dependencies", []) if isinstance(data, dict) else []
        flagged = [d for d in deps if d.get("vulns")]
        if not flagged:
            continue
        requirement_label = path.stem.replace("pip-audit-", "") + ".txt"
        lines.append(f"### `{requirement_label}`")
        lines.append("")
        lines.append("| Package | Installed | Vulnerability | Fix versions |")
        lines.append("| --- | --- | --- | --- |")
        for dep in flagged:
            for vuln in dep.get("vulns", []):
                fix_versions = vuln.get("fix_versions") or []
                fixes = ", ".join(fix_versions) if fix_versions else "—"
                lines.append(
                    f"| {dep.get('name', '')} "
                    f"| {dep.get('version', '')} "
                    f"| {vuln.get('id', '')} "
                    f"| {fixes} |"
                )
                total_vulns += 1
        lines.append("")

    if total_vulns == 0:
        return ("No pip-audit findings.\n", 0)
    return ("\n".join(lines), total_vulns)


def _env(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return value if value is not None else default


def main() -> int:
    """Build the triage summary and emit the gate file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bandit", required=True, help="Path to bandit JSON output")
    parser.add_argument(
        "--pip-audit-dir",
        required=True,
        help="Directory containing pip-audit JSON outputs",
    )
    parser.add_argument(
        "--output", required=True, help="Markdown file to write the summary to"
    )
    parser.add_argument(
        "--gate-output",
        required=True,
        help="File to write 'true' or 'false' indicating if a triage issue should open",
    )
    args = parser.parse_args()

    bandit_section, bandit_count = _format_bandit_section(pathlib.Path(args.bandit))
    pip_audit_section, pip_audit_count = _format_pip_audit_section(
        pathlib.Path(args.pip_audit_dir)
    )

    run_url = (
        f"{_env('GH_SERVER_URL')}/{_env('GH_REPOSITORY')}/actions/runs/"
        f"{_env('GH_RUN_ID')}"
    )
    security_url = f"{_env('GH_SERVER_URL')}/{_env('GH_REPOSITORY')}/security"
    sha = _env("GH_SHA")
    triage_doc = (
        f"../blob/{sha}/.github/SECURITY_TRIAGE.md"
        if sha
        else ".github/SECURITY_TRIAGE.md"
    )

    summary_lines = [
        "# Weekly Security Triage Report",
        "",
        f"Run: [{_env('GH_RUN_ID')}]({run_url})",
        f"Triggered by: `{_env('GH_EVENT_NAME')}` on `{_env('GH_REF_NAME')}`",
        "",
        "## Job results",
        "",
        "| Scan | Result |",
        "| --- | --- |",
        f"| CodeQL (Python) | {_env('RESULT_CODEQL', 'unknown')} |",
        f"| Bandit | {_env('RESULT_BANDIT', 'unknown')} |",
        f"| Dependency review (pip-audit) | {_env('RESULT_DEPREVIEW', 'unknown')} |",
        f"| Secret scan (TruffleHog) | {_env('RESULT_SECRETSCAN', 'unknown')} |",
        "",
        "## Bandit findings",
        "",
        bandit_section,
        "## pip-audit findings",
        "",
        pip_audit_section,
        "## Next steps",
        "",
        (
            "- Triage every finding above using "
            f"[`.github/SECURITY_TRIAGE.md`]({triage_doc})."
        ),
        (
            f"- Review the [Security tab]({security_url}) for CodeQL "
            "and bandit SARIF alerts."
        ),
        "- Confirm there are no new TruffleHog hits in the workflow logs.",
        "- Close this issue once all findings are dispositioned.",
        "",
    ]

    output_path = pathlib.Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(summary_lines))

    has_findings = bandit_count > 0 or pip_audit_count > 0
    pathlib.Path(args.gate_output).write_text("true" if has_findings else "false")

    return 0


if __name__ == "__main__":
    sys.exit(main())
