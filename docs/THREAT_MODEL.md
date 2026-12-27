# Sonic Threat Model (STRIDE)

**Scope**: Local-first native desktop agentic coding harness (`SonicStudio.WinUI`, `sonic-linux`, `sonic`, `sonic-agentd`, `sonic-sandbox`, `sonic-agent`, `sonic-lsp`, `sonic-checkers`, `sonic-ext`, and optional CUDA `sonic-server`).
**Last reviewed**: 2026-12-27

---

## 1. Security Objectives & Assets

### Primary Assets to Protect
1. **Host Filesystem outside Active Workspace**: SSH keys (`~/.ssh`), cloud credentials (`~/.aws`, `~/.kube`), browser cookies, OS system files, and unrelated repositories.
2. **Credentials & API Secrets**: Provider API keys (Anthropic, OpenAI, Gemini, etc.), GitHub tokens, MCP auth headers, and `.env` secrets.
3. **Repository & Supply-Chain Integrity**: Source code, git history, `skills-lock.json`, installed `SKILL.md` scripts, and Rhai/WASM UI extensions.
4. **Execution Budget & Host Availability**: CPU, RAM, GPU VRAM, disk space, and cloud API spend caps.
5. **Audit Trail Integrity**: Append-only record of every tool invocation, sandbox profile transition, approval decision, and file mutation.

### Trust Boundaries
- **TB-1 (Host OS ↔ Sandboxed Child Process)**: Enforced by Win32 AppContainer + Job Objects / optional Hyper-V `.wsb` on Windows, and `bwrap` namespaces + cgroups v2 + seccomp-bpf on Linux.
- **TB-2 (Active Workspace ↔ CoW Overlay Workspace)**: Untrusted edits stay isolated in per-session overlay until explicitly promoted by the user.
- **TB-3 (Untrusted External Content ↔ LLM Prompt Context)**: Repository files, git commit messages, web pages, LSP/checker outputs, and MCP tool responses are untrusted data susceptible to prompt injection.
- **TB-4 (Local Daemon `127.0.0.1:11435` / `:11436` ↔ Local Processes)**: Loopback HTTP/SSE and named-pipe/Unix-socket IPC must not be reachable from the LAN or cross-origin browser pages (DNS rebinding / CSRF).
- **TB-5 (Remote Skill Registry `skills.sh` / GitHub ↔ Local Execution)**: Third-party `SKILL.md` bundles and scripts are untrusted until reviewed and hash-pinned in `skills-lock.json`.

---

## 2. STRIDE Analysis & Concrete Mitigations

### S — Spoofing

| Threat | Attack Vector | Mitigation in Sonic |
|---|---|---|
| Local web page spoofing UI requests to `sonic-agentd` | Cross-origin fetch or DNS rebinding targeting `http://127.0.0.1:11436` | Bind strictly to `127.0.0.1`; enforce strict `Origin`/`Host` header allowlist + per-launch random bearer IPC token shared only with the spawned desktop shell; Windows Named Pipe / Unix domain socket restricted to current user SID/UID (`0600`). |
| Malicious skill impersonating a trusted publisher | Typosquatted `skills.sh` package mimicking `anthropics` or `vercel-labs` | Pre-install **Skill Trust Report** surfaces verified publisher reputation, GitHub stars, install count, audit status, and full `SKILL.md` + script diff before installation; manual-only consent toggle blocks automatic remote installs. |
| Forged binary update / installer | Tampered GitHub release mirror or MITM download | Windows Authenticode (Azure Trusted Signing / EV cert), Linux GPG signed `SHA256SUMS.txt`, CycloneDX SBOM, and GitHub SLSA Artifact Attestation (`gh attestation verify`). |

### T — Tampering

| Threat | Attack Vector | Mitigation in Sonic |
|---|---|---|
| Unauthorized host file mutation or symlink escape | Agent tool writes `../../.bashrc` or follows a symlink/junction pointing outside the workspace | Path canonicalization + jail enforcement in `sonic-sandbox`; symlink/junction escape detector; OS-level mount namespace (`bwrap`) / AppContainer ACLs; optional **CoW Overlay Workspace** requiring explicit `promote_overlay` after user diff review. |
| Supply-chain drift in installed skills | Upstream GitHub commit mutates a previously reviewed skill | `skills-lock.json` stores SHA-256 `computedHash` over skill contents; `--frozen-lockfile` fails closed on any hash mismatch. |
| Tampering with local security logs | Compromised tool deletes or rewrites audit history to hide exfiltration | Immutable JSONL **hash-chained audit log** (`entry_hash = SHA-256(prev_hash || canonical_payload)`) verified continuously via `AuditLog::verify_chain()`. |
| Prompt injection altering agent behavior | Malicious instructions embedded in a repo `README.md`, issue body, or MCP response | `guardrails::screen_prompt_injection` scores untrusted inputs and flags suspicious directives; high-impact tools (shell, write outside overlay, network) still require explicit user approval or sandbox enforcement regardless of prompt text. |

### R — Repudiation

| Threat | Attack Vector | Mitigation in Sonic |
|---|---|---|
| Disputed autonomous action or config change | User or security reviewer cannot tell which sub-agent, model, or sandbox profile ran a command | Every tool execution, file edit, approval click, and mid-session sandbox profile switch (with new session epoch token) is recorded with timestamp, `session_id`, sub-agent role, profile, and outcome in the hash-chained audit log. |
| Ambiguous sandbox permissions at execution time | User assumed session was `Strict` while network was enabled | Every thread card displays its live sandbox badge, and one click opens the structured `CapabilitiesReport` ("What can this session do?") reflecting actual OS enforcement. |

### I — Information Disclosure

| Threat | Attack Vector | Mitigation in Sonic |
|---|---|---|
| Secret leakage into chat UI, logs, or cloud LLM prompts | Tool reads `.env` or prints `OPENAI_API_KEY`, `ghp_*`, `AKIA*`, JWTs, or PEM private keys | `guardrails::redact_secrets` scrubs known secret patterns before logging, audit writing, or UI display; `Strict` and `Standard` profiles scrub inherited environment variables by default. |
| Plaintext API key storage on disk | Malicious local process reads config files for provider tokens | OS-native secret vault (`Windows Credential Manager / DPAPI` on Windows 11, `Secret Service` / `libsecret` on Linux) rather than plaintext TOML/JSON config files. |
| Unintended cloud exfiltration of proprietary code | Air-gapped or local-only project accidentally routes to a cloud provider | First-class **Local-Only / Air-Gapped mode** disables all non-loopback network egress in `ProviderRegistry` and `Strict` sandbox firewall/network namespace rules. |
| Malicious terminal escape sequences or XSS-like output | Tool output emits deceptive ANSI title/OSC-52 clipboard sequences or raw HTML/script | `guardrails::sanitize_tool_output` strips dangerous HTML/script payloads and unsafe ANSI/OSC sequences before rendering in WinUI 3 or Rune. |

### D — Denial of Service

| Threat | Attack Vector | Mitigation in Sonic |
|---|---|---|
| Runaway child process / fork bomb / memory exhaustion | Generated test or script allocates all RAM or spawns infinite processes | Win32 **Job Objects** (CPU rate, memory commit cap, active process limit, kill-on-close) and Linux **cgroups v2** + wall-clock timeouts; one-click process kill in Terminal and Inbox cards. |
| Unbounded API spend or infinite sub-agent loops | Stuck retry loop or recursive swarm delegation drains cloud quota | Per-thread USD budget caps (`budget_limit_usd`), per-sub-agent token/time/step budgets, hard swarm recursion depth limits, and heartbeat stall detection. |
| Language server or checker crash storm | Corrupt source file crashes `clangd` or `rust-analyzer` repeatedly | `LspManager` applies exponential-backoff auto-restart with max retry ceiling and degrades gracefully to the built-in zero-dependency fallback outline parser. |
| GPU inference starving UI responsiveness | Long prefill or NVMe weight streaming freezes desktop UI | CUDA `sonic-server` runs in a completely separate OS process; UI coalesces token streams at 60 Hz (`TokenStreamCoalescer`) and enforces `< 1000 ms` cold-start budgets in CI (`sonic bench --check-budgets`). |

### E — Elevation of Privilege

| Threat | Attack Vector | Mitigation in Sonic |
|---|---|---|
| Sandbox escape via WSL 2 path confusion | Command targets `/mnt/c/Windows/...` to bypass Windows workspace rules | `sonic-sandbox::wsl` translates and validates Windows↔WSL paths against the exact same canonical workspace jail before launching WSL commands. |
| Extension / plugin gaining arbitrary host access | Untrusted Rhai script or WASM plugin attempts filesystem or network I/O | `sonic-ext` runs WASM plugins inside capability-gated `wasmtime` sandboxes with explicit host-function allowlists and bounds Rhai script execution steps. |
| Mid-session silent privilege escalation | Agent attempts to switch itself from `Strict` to `Relaxed` | Sandbox profile elevation requires explicit human confirmation in the desktop UI and mints a fresh audited session epoch. |

---

## 3. Residual Risks & Operational Guidance

- **Unprivileged AppContainer fallback**: On Windows systems where AppContainer/Firewall policy creation is restricted by Group Policy, `sonic-sandbox` falls back to Win32 Job Objects + path jail and explicitly reports the reduced OS isolation status inside `CapabilitiesReport`. For untrusted third-party repositories, use the optional **Windows Sandbox (`.wsb`) / Hyper-V VM** mode.
- **Model hallucinated logic bugs**: Sandboxing prevents unauthorized host impact, not subtle application logic bugs inside the workspace. Always combine Sonic's `Reviewer`, `SecurityAuditor`, parallel `sonic-checkers` (`semgrep`, `gitleaks`, `clippy`, `ruff`), and split-diff review before merging PRs.
- **Vulnerability reporting**: See [`SECURITY.md`](../SECURITY.md) for responsible disclosure timelines and contact details.
