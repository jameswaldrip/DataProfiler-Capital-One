# Security Policy

The DataProfiler maintainers take the security of this project and its users
seriously. This document explains how to report a suspected vulnerability,
which versions receive security fixes, and how we handle responsible
disclosure. The day-to-day process maintainers use to keep the project safe
is described in [`.github/SECURITY_TRIAGE.md`](.github/SECURITY_TRIAGE.md).

## Reporting a vulnerability

**Please do not file a public GitHub issue for security reports.** Public
issues make it easier for attackers to exploit problems before a fix is
available.

Instead, report suspected vulnerabilities through one of the channels below:

- **Preferred — GitHub Private Vulnerability Reporting:** open a private
  report via the repository's
  [Security advisories tab](https://github.com/jameswaldrip/DataProfiler-Capital-One/security/advisories/new).
  This routes the report directly to the maintainers and keeps all
  communication inside GitHub.
- **Email:** send details to **`opensource@capitalone.com`**. Encrypt the
  message if it contains exploit details by requesting our PGP key in the
  initial (unencrypted) email.
- **Backup contact:** if neither of the above is reachable within two
  business days, ping the maintainers listed in
  [`CODEOWNERS`](CODEOWNERS).

When reporting, please include as much of the following as possible:

1. A clear description of the issue and its impact.
2. The affected version(s), commit SHA, or release tag.
3. Reproduction steps, including a minimal proof-of-concept if available.
4. Any suggested remediation or known workarounds.
5. Whether the issue has been disclosed publicly elsewhere.

## What to expect after reporting

| Stage | Target |
| --- | --- |
| Acknowledgement of report | within **2 business days**. |
| Initial severity assessment | within **5 business days**. |
| Status updates while triage continues | at least every **7 days**. |
| Fix availability for a confirmed `Critical`/`High` issue | within the SLA matrix in [`SECURITY_TRIAGE.md`](.github/SECURITY_TRIAGE.md#severity-levels-and-response-slas). |

Once a fix is available we will coordinate disclosure with the reporter,
publish a [GitHub Security Advisory](https://docs.github.com/en/code-security/security-advisories),
and (when applicable) request a CVE.

## Supported versions

Security fixes are backported only to the versions listed below. Older
releases will not receive security updates; users on unsupported releases
should upgrade.

| Version line | Status | Receives security fixes |
| --- | --- | --- |
| `0.12.x` | Current stable release | Yes |
| `0.11.x` | Previous stable release | Yes — critical/high only |
| `< 0.11.0` | End of life | No — please upgrade |

The "current stable" line tracks the most recently published release on PyPI.
Update this table when a new minor release ships.

## Security update policy

- Patch releases for security fixes are published to PyPI as soon as a
  vetted fix is available and CI is green.
- Each security release ships with a [GitHub Security Advisory](https://github.com/jameswaldrip/DataProfiler-Capital-One/security/advisories)
  describing the impact, affected versions, and remediation.
- Dependency vulnerabilities surfaced via `pip-audit` or Dependabot are
  remediated as part of the weekly
  [security triage](.github/SECURITY_TRIAGE.md) — or sooner if the
  dependency CVE is `Critical`/`High`.
- Secret leaks (committed credentials, tokens, keys) are treated as
  `Critical` regardless of CVSS score. See
  [`SECURITY_TRIAGE.md`](.github/SECURITY_TRIAGE.md#5-secret-scanning-trufflehog)
  for the response playbook.

## Safe-harbor / disclosure

We support good-faith security research. If you follow this policy, comply
with applicable law, and avoid harming users or production systems, we will:

- Not pursue or support legal action related to your research.
- Work with you to understand and resolve the issue.
- Credit you in the published advisory if you wish.

Thank you for helping keep DataProfiler and its users safe.
