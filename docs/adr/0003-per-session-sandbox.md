# ADR-0003: Per-Session Native OS Sandbox, CoW Overlay & Hash-Chained Audit Log

- **Status**: Accepted
- **Date**: 2026-12-27
- **Deciders**: Sonic Core Team

## Context

An autonomous coding agent executes shell commands, runs language servers and linters, reads files, and applies code edits on a developer's workstation. A prompt-injected README, malicious MCP tool response, or buggy generated command could exfiltrate SSH keys/API tokens, mutate files outside the active repository, or spawn runaway fork-bombs.

Relying solely on string-matching blocklists or soft approval prompts is brittle. Conversely, forcing a heavyweight Docker daemon as a hard prerequisite breaks offline local-first ergonomics on Windows 11 and lightweight Linux workstations.

## Decision

Implement a defense-in-depth, **per-session native sandbox** in `crates/sonic-sandbox` with zero Docker requirement:

1. **Four Explicit Per-Session Profiles** (stored in `.sonic/sandbox.toml` / `.sonic/policy.toml`):
   - `Strict`: OS confinement active, zero outbound network (air-gapped), writes restricted exclusively to active workspace/overlay, secrets stripped.
   - `Standard` (default): OS confinement active, workspace-only writes, explicit domain network allowlist, automatic secret redaction.
   - `Relaxed`: Resource-bounded process confinement, network enabled, environment passthrough enabled, all actions still logged.
   - `Custom`: Fine-grained toggles per capability (filesystem paths, network hosts, env vars, CPU/RAM/wall-clock limits, overlay toggle).
   - Mid-session profile transitions issue a new session epoch token and re-instantiate the confinement handle. Every session exposes a live `CapabilitiesReport` ("What can this session do?").

2. **Native OS Confinement Backends**:
   - **Windows 11**: Win32 **Job Objects** (CPU quota, memory commit cap, kill-on-close process tree termination, peak memory telemetry) paired with **AppContainer** profiles/SIDs and per-container Windows Firewall rule specs, with optional **Windows Sandbox (`.wsb`) / Hyper-V lightweight VM** escalation for untrusted repositories. Secrets are stored via Windows **Credential Manager / DPAPI**.
   - **Linux**: User/mount/PID/IPC/network **namespaces**, **cgroups v2** resource ceilings, and **seccomp-bpf** syscall filters orchestrated via `bubblewrap` (`bwrap`). Secrets use Linux **Secret Service** (`libsecret` / KWallet).
   - **WSL 2 Bridge**: Explicit Windows↔WSL path translation (`C:\...` ↔ `/mnt/c/...`) so sandbox boundaries remain intact when invoking WSL toolchains.

3. **Copy-on-Write / Overlay Workspace**:
   - Untrusted or experimental agent runs write to a per-session overlay workspace. Users inspect `diff_overlay`, discard with zero workspace residue (`discard_overlay`), or atomically apply verified changes (`promote_overlay`).

4. **Guardrails & Tamper-Evident Audit Log**:
   - Prompt-injection screening on external files/web/tool output, HTML/ANSI output sanitization, and regex/entropy secret redaction (OpenAI, Anthropic, GitHub PATs, AWS, Google, Bearer/JWT, private keys) before UI rendering or logging.
   - Append-only JSONL **hash-chained audit log** where each record computes `entry_hash = SHA-256(prev_hash || canonical_payload)`. `verify_chain()` detects tampering, deletion, or reordering.

## Consequences

- **Positive**:
  - Strong OS-enforced isolation out of the box on Windows 11 and Linux without requiring Docker Desktop or root privileges.
  - Transparent capability inspection builds user trust and eliminates silent permission creep.
  - Cryptographic audit chain supports enterprise compliance and post-incident forensics.
- **Negative / Trade-offs**:
  - AppContainer / Windows Firewall rule creation may degrade gracefully to Job Object confinement when running unprivileged; `CapabilitiesReport` must always surface the exact active enforcement level truthfully.
