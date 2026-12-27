# Sonic Swarm State Blackboard

Shared coordination ledger for the 7-worker Sonic Desktop Harness buildout. Updated per milestone; each worker operates in an isolated git worktree and merges into `main` only after passing its verification gates.

## Active Swarm Roster

| Worker | Branch | Isolated Worktree | Owned Scope | Key Deliverables | Verification Gate | Status |
|---|---|---|---|---|---|---|
| `brand-docs` | `swarm/brand-docs` | `.worktrees/brand-docs` | `BRANDING.md`, `design/`, `assets/`, `docs/`, `skills.md`, governance files | Brand guide, WCAG tokens, SVG/PNG/ICO assets, 6 ADRs, 600-feature `ROADMAP.md`, `SWARM_STATE.md`, `SIGNING.md`, `NIXOS.md`, `THREAT_MODEL.md`, MIT `LICENSE`, GitHub templates | `design/tokens.json` valid JSON; 600/600 IDs in `ROADMAP.md`; valid PNG/ICO headers; YAML templates valid | Done |
| `core-agent` | `swarm/core-agent` | `.worktrees/core-agent` | `crates/sonic-agent/` | Full `SKILL.md` / `skills.sh` / `npx skills` CLI parity + `skills-lock.json`, 15 built-in named sub-agents + swarm topologies/debate/consensus, SQLite WAL `inbox.db` (Sidebar-V2), multi-provider router + pricing/fallback | `cargo fmt --check`, `cargo clippy -p sonic-agent --all-targets -- -D warnings`, `cargo test -p sonic-agent` | Active |
| `core-lsp-check` | `swarm/core-lsp-check` | `.worktrees/core-lsp-check` | `crates/sonic-lsp/`, `crates/sonic-checkers/` | Managed built-in LSP engine (18+ servers, JSON-RPC 2.0 stdio transport, crash auto-restart, fallback outline for 50+ exts), parallel checker/linter/formatter runner (30+ tools, SARIF 2.1.0, SHA-256 cache, delta mode, `BuildFixerLoop`) | `cargo fmt --check`, `cargo clippy -p sonic-lsp -p sonic-checkers --all-targets -- -D warnings`, `cargo test -p sonic-lsp -p sonic-checkers` | Active |
| `core-sandbox` | `swarm/core-sandbox` | `.worktrees/core-sandbox` | `crates/sonic-sandbox/` | 4 per-session profiles (`Strict`/`Standard`/`Relaxed`/`Custom`), `.sonic/sandbox.toml`, `CapabilitiesReport`, Win32 Job Objects + AppContainer + `.wsb`/Hyper-V + DPAPI vault, Linux `bwrap`/namespaces/seccomp, WSL 2 bridge, CoW overlay (`diff`/`discard`/`promote`), prompt-injection screener, secret redactor, SHA-256 hash-chained audit log | `cargo fmt --check`, `cargo clippy -p sonic-sandbox --all-targets -- -D warnings`, `cargo test -p sonic-sandbox` | Active |
| `winui-harness` | `swarm/winui-harness` | `.worktrees/winui-harness` | `gui/SonicStudio.WinUI/` | Inbox Sidebar V2 landing view, thread timeline + rich composer (`@`/`/`, capabilities popover, Sonic Speed Mode), Skills/Swarm/Diagnostics/Sandbox/Terminal/Settings views, Sonic brand tokens, EN (`en-US`) + AR (`ar-SA`) `.resw` RTL switching, `sonic://` activation, cold-start telemetry | `scripts/build-gui.ps1 -Configuration Release` (`TreatWarningsAsErrors=true`) + `dotnet test` 100% green | Active |
| `linux-rune` | `swarm/linux-rune` | `.worktrees/linux-rune` | `crates/sonic-linux/` | Native GPU-rendered Linux desktop shell powered by `anomalyco/rune`, matching `design/tokens.json`, Inbox Sidebar V2, all core harness views, `sonic-agentd`/`sonic-server` integration, `--version` & `--headless-check` container smoke mode | `cargo fmt --check`, `cargo clippy -p sonic-linux --all-targets -- -D warnings`, `cargo test -p sonic-linux` | Active |
| `packaging-ci` | `swarm/packaging-ci` | `.worktrees/packaging-ci` | `.github/workflows/`, `packaging/`, `flake.nix` | CI (`ci.yml`), Release (`release.yml`), CUDA Bench (`cuda-bench.yml`), Windows MSIX + WiX v4 MSI + Winget + Chocolatey, Debian `.deb` + `debian:stable` smoke test, Fedora `.rpm` + `fedora:latest` smoke test, NixOS flake + modules, CycloneDX SBOM + SLSA attestation | Strict YAML/XML validation across all workflows and manifests; path verification against workspace crates | Active |

## Cross-Worker Interface Contracts

1. **Design Tokens (`design/tokens.json`)**: Canonical source for colors (`#0B0F17`, `#0A1628`, `#00D4FF`), themes (`dark`, `light`, `highContrast`, `colorblindSafe`), typography, spacing, radii, and motion consumed by `winui-harness` and `linux-rune`.
2. **Local Daemon Endpoints**:
   - `sonic-server` (CUDA C++ engine): `http://127.0.0.1:11435` + binary IPC (`\\.\pipe\sonic-ipc` on Windows, `/tmp/sonic-ipc.sock` on Linux).
   - `sonic-agentd` (Rust harness daemon): `http://127.0.0.1:11436`.
3. **15 Built-in Named Sub-Agents**: `Scout`, `Planner`, `Implementer`, `Refactorer`, `Debugger`, `Tester`, `Reviewer`, `SecurityAuditor`, `BuildFixer`, `DocsWriter`, `GitHand`, `Profiler`, `Upgrader`, `UiAgent`, `Packager` — shared across `core-agent`, `winui-harness`, `linux-rune`, and `docs/ROADMAP.md`.
4. **Inbox Auto-Settle Semantics**: Configurable inactivity threshold (default 3 days) + immediate settle on PR `Merged`/`Closed`; instant automatic unsettle on any new thread activity.
5. **CLI Smoke Contract (Packaging CI)**:
   - `sonic --version`
   - `sonic doctor --json`
   - `sonic bench --json --check-budgets`
   - `sonic-agentd --version`
   - `sonic-linux --headless-check`

## Coordinator Merge Order

1. `swarm/brand-docs` (non-overlapping docs, assets, tokens, governance)
2. `swarm/core-sandbox`, `swarm/core-agent`, `swarm/core-lsp-check` (Rust core workspace crates + root `Cargo.toml` merge)
3. `swarm/linux-rune` & `swarm/winui-harness` (native desktop frontends)
4. `swarm/packaging-ci` (CI workflows, installers, flake) + full workspace verification & release tagging (`v0.1.0`).
