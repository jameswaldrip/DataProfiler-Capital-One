# Weekly Security Triage Process

This document describes how the DataProfiler maintainers run a weekly security
triage to keep the project free of known vulnerabilities, exposed secrets, and
risky code patterns. It is the operational companion to
[`SECURITY.md`](../SECURITY.md), which describes how external reporters submit
vulnerability reports.

## Schedule

- **Cadence:** every Monday.
- **Automated kickoff:** the
  [`Security Triage`](./workflows/security-triage.yml) GitHub Actions workflow
  runs every Monday at **09:00 UTC** (`cron: "0 9 * * 1"`) and on demand via
  `workflow_dispatch`.
- **Human review window:** maintainers complete triage by **end of day
  Wednesday** of the same week. Anything not closed out becomes a tracked
  follow-up item.

## Roles and responsibilities

| Role | Responsibility |
| --- | --- |
| **Security Triage Lead** (rotating) | Owns the weekly triage. Reviews the auto-generated issue, assigns findings, and confirms closure of the issue. |
| **Maintainers** | Action assigned findings within the SLA, propose fixes via PR, and update affected versions in [`SECURITY.md`](../SECURITY.md). |
| **Dependabot reviewer** (rotating) | Reviews and merges pip/GitHub Actions update PRs created by Dependabot during the prior week. |
| **Release manager** | Coordinates a patch release when a `Critical` or `High` severity issue requires it (see [supported versions](../SECURITY.md#supported-versions)). |
| **Reporter (external)** | Files vulnerabilities privately per [`SECURITY.md`](../SECURITY.md); they are not part of the triage rotation. |

The current triage lead is named in the issue title each week. The rotation is
maintained by the maintainers in their internal channel.

## Severity levels and response SLAs

Severity is assigned using the [CVSS v3.1](https://nvd.nist.gov/vuln-metrics/cvss/v3-calculator)
base score where available, otherwise via the table below. The SLA clock starts
when the finding is confirmed (false positives are closed immediately).

| Severity | CVSS score | Examples | Acknowledge | Fix / mitigation |
| --- | --- | --- | --- | --- |
| **Critical** | 9.0 – 10.0 | Remote code execution, leaked production credentials, supply-chain compromise. | 24 hours | 7 days, patch release. |
| **High** | 7.0 – 8.9 | Sandbox escape, deserialization of attacker-controlled data, exposed long-lived secrets. | 2 business days | 14 days. |
| **Medium** | 4.0 – 6.9 | DoS via crafted input, weak crypto defaults, info leak with limited blast radius. | 5 business days | 30 days. |
| **Low** | 0.1 – 3.9 | Hardening recommendations, defense-in-depth fixes, deprecation warnings. | 10 business days | Next scheduled release. |
| **Informational** | n/a | Bandit/CodeQL "Low" notes that are not exploitable. | Note in triage issue | Close with rationale. |

If a finding is exploited in the wild or has a public exploit, escalate one
severity tier and shorten the SLA accordingly.

## Tools and their outputs

Every Monday run produces the following inputs to triage:

| Tool | Purpose | Where to look |
| --- | --- | --- |
| **CodeQL** (`security-extended`, `security-and-quality`) | Static analysis for the Python codebase. | GitHub **Security → Code scanning** alerts, category `python`. |
| **Bandit** | Python-focused security linter (pickle usage, weak crypto, shell injection, etc.). | GitHub **Security → Code scanning** alerts, category `bandit`. Also attached as `bandit.sarif` / `bandit.json` artifacts. |
| **pip-audit** | Vulnerability scan of pinned/floating requirements. | Workflow artifact `pip-audit-report` and the triage summary issue. |
| **TruffleHog** | Secret scan of the git history. | Workflow logs of the `Secret scan (TruffleHog)` job. |
| **Dependabot** | Weekly dependency update PRs for pip and GitHub Actions. | Open PRs with the `dependencies` label. |

The same workflow generates a markdown summary
(`security-triage-summary` artifact) and, when findings exist, opens a
**`Weekly security triage — <run-id>`** issue labelled `security`, `triage`.

## Manual review checklist

Open the auto-generated issue each Monday and walk through this checklist.
Tick items off in the issue body as you go.

### 1. Workflow health

- [ ] The `Security Triage` workflow run for this week succeeded for every
      job (CodeQL, Bandit, pip-audit, TruffleHog, triage-report). Re-run any
      job that errored before triaging its outputs.
- [ ] Confirm the latest run of `Test Python Package` on `main` is green.

### 2. CodeQL

- [ ] Visit the **Security → Code scanning** tab and review every new alert
      since the previous Monday.
- [ ] Disposition each alert (Open, Dismiss as `false positive`, `won't fix`,
      `used in tests`, etc.) with a rationale in the comment.
- [ ] File a follow-up issue or PR for every alert that requires a code fix.

### 3. Bandit

- [ ] Cross-reference the bandit table in the triage issue with the
      `bandit` Code scanning category.
- [ ] For each `Medium`/`High` finding, decide whether to (a) fix in code,
      (b) suppress with a justified `# nosec` comment, or (c) add an
      exclusion to the bandit configuration with a code comment explaining
      why.
- [ ] Pay special attention to recurring rules in this codebase:
  - `B301`/`B403` — pickle deserialization paths in
    `dataprofiler/profilers/`. Confirm callers are documented as requiring
    trusted input and the docstrings warn against untrusted pickles.
  - `B404`/`B603`/`B607` — subprocess usage.
  - `B105`/`B106` — hard-coded credentials in tests/fixtures.

### 4. pip-audit / Dependabot

- [ ] Resolve every vulnerability in the pip-audit section by either
      merging a Dependabot PR, opening a manual bump, or pinning a safe
      version with a rationale.
- [ ] Merge the weekly Dependabot grouped PRs (`python-runtime`,
      `python-dev-and-test`, `actions-minor-and-patch`) after CI passes.
- [ ] Verify Dependabot is not silently disabled (Settings → Code security).

### 5. Secret scanning (TruffleHog)

- [ ] Inspect the TruffleHog job logs for any verified or unknown findings.
- [ ] If a real secret is found, **immediately**:
  1. Rotate / revoke the credential at its source.
  2. Open a private issue and follow the response playbook in
     [`SECURITY.md`](../SECURITY.md#reporting-a-vulnerability).
  3. Purge the secret from git history (`git filter-repo` / BFG) and
     coordinate a force push with the release manager.
- [ ] Confirm GitHub's [secret scanning](https://docs.github.com/en/code-security/secret-scanning)
      and push protection are enabled in repository settings.

### 6. Pre-commit and developer guardrails

- [ ] Run `pre-commit run --all-files bandit` locally on `main` and confirm
      the result matches CI.
- [ ] Confirm the pre-commit configuration referenced in
      [`.pre-commit-config.yaml`](../.pre-commit-config.yaml) is at the same
      bandit version as the workflow.
- [ ] If `pre-commit autoupdate` was run this week, eyeball the diff for
      unexpected version bumps before merging.

### 7. Documentation hygiene

- [ ] Update [`SECURITY.md`](../SECURITY.md) "Supported versions" table when
      a release falls out of support.
- [ ] Update this checklist if a new tool/process is added or a step is
      no longer relevant.

### 8. Close-out

- [ ] All findings are either fixed, tracked in a follow-up issue, or
      explicitly dismissed with rationale.
- [ ] Post a one-paragraph summary in the triage issue describing
      disposition counts (e.g. "3 fixed, 1 dismissed, 2 follow-ups").
- [ ] Close the triage issue. The next Monday run will open a fresh one.

## Out-of-band findings

If a vulnerability is discovered outside the weekly cadence (e.g. via an
external report to `SECURITY.md` contacts, a critical CVE published mid-week,
or an unexpected CI failure):

1. Triage immediately using the SLA matrix above — do **not** wait for
   Monday.
2. Manually trigger the `Security Triage` workflow
   (`Actions → Security Triage → Run workflow`) to refresh scan data.
3. Coordinate disclosure and patch release per
   [`SECURITY.md`](../SECURITY.md).
