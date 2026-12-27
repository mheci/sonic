# Security Policy

Sonic is a local-first desktop agentic coding harness that executes tools, language servers, and models directly on developer workstations. We treat sandbox escapes, secret leaks, prompt-injection bypasses, and supply-chain vulnerabilities with the highest priority.

---

## Supported Versions

| Version | Security Support |
|---|---|
| `0.1.x` (current release series) | Supported |
| `main` branch | Supported |

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities in public GitHub issues, pull requests, or discussions.**

Instead, report vulnerabilities privately through **GitHub Security Advisories**:

1. Navigate to `https://github.com/mheci/sonic/security/advisories/new`.
2. Provide a clear description of the vulnerability, affected crate/component (`sonic-sandbox`, `sonic-agent`, `sonic-agentd`, `SonicStudio.WinUI`, `sonic-linux`, `engine/`, or packaging), reproduction steps or proof-of-concept, and any suggested mitigation.

### Response Timeline

- **Acknowledgement**: Within **48 hours** of receipt.
- **Triage & Severity Assessment**: Within **5 business days**, including CVE / GHSA coordination if applicable.
- **Fix & Coordinated Disclosure**: Target patch release within **14 days** for Critical/High issues (sandbox escapes, credential exfiltration, arbitrary code execution outside sandbox) and **30 days** for Medium/Low issues.

---

## High-Priority Vulnerability Classes

We are especially interested in reports involving:
- Sandbox escapes across Win32 AppContainer / Job Objects, Linux `bwrap` / namespaces / seccomp, or WSL 2 path bridging.
- Copy-on-Write (CoW) overlay bypasses allowing unapproved writes to the host workspace.
- Tampering or forgery passing `AuditLog::verify_chain()`.
- Cross-origin / DNS-rebinding attacks against `sonic-agentd` (`127.0.0.1:11436`) or `sonic-server` (`127.0.0.1:11435`).
- Secret redaction bypasses or plaintext vault leakage.
- `skills-lock.json` integrity bypasses or `wasmtime` / Rhai plugin confinement escapes.

For architectural context and trust boundaries, see [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) and [`docs/SIGNING.md`](docs/SIGNING.md).
