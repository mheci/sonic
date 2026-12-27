# Sonic Swarm State Blackboard

Shared coordination ledger for the Sonic Desktop Harness multi-agent swarm. Each worker operates in an isolated git worktree and merges into `main` only after passing all verification gates.

## Wave 1 — Merged into `main`

| Worker | Branch | Merged Scope | Verification Summary | Status |
|---|---|---|---|---|
| `packaging-ci` | `swarm/packaging-ci` | `.github/workflows/{ci,release,cuda-bench}.yml`, `packaging/{windows,debian,fedora,nix}/`, `flake.nix` | 8/8 YAML, 4/4 XML, 2/2 PS1, 3/3 Nix, 20 referenced paths verified | Merged |
| `packaging-ci` *(Wave 1b)* | `swarm/presets-config` | `.sonic/{sandbox,policy,lsp}.toml`, `.sonic/skills/sonic-harness-dev/SKILL.md`, 5 Sonic/OpenCode themes in `presets/themes/`, `presets/mcp/recipes.toml`, `skills-lock.json` | 12/12 TOML parsed, 4/4 SHA-256 lock hashes verified, `cargo test -p sonic-ext` 7/7 passed | Merged |
| `brand-docs` | `swarm/brand-docs` | `BRANDING.md`, `design/tokens.json`, `assets/{logo,icons}/`, `docs/adr/0001`–`0006`, 600-feature `docs/ROADMAP.md`, `docs/{SWARM_STATE,SIGNING,NIXOS,THREAT_MODEL,ARCHITECTURE}.md`, `AGENTS.md`, `CHANGELOG.md`, `skills.md`, `LICENSE`, GitHub templates & 15 repo labels | `tokens.json` & 18 WCAG pairs verified, 600/600 roadmap IDs, 7 SVGs, 10 PNGs, 6-frame `sonic.ico`, PyYAML issue templates, 15 `mheci/sonic` labels live | Merged |
| `winui-harness` | `swarm/winui-harness` | `gui/SonicStudio.WinUI/` (Inbox Sidebar V2, thread timeline & rich composer, Skills/Swarm/Diagnostics/Sandbox/Terminal/Settings views, Sonic themes, EN/AR RTL `.resw`, `sonic://` URI, cold-start telemetry) | `scripts/build-gui.ps1 -Configuration Release` 0 warnings / 0 errors (`TreatWarningsAsErrors=true`), `SonicStudio.Tests` 20/20 passed | Merged |
| `core-sandbox` | `swarm/core-sandbox` | `crates/sonic-sandbox/` (4 profiles, `.sonic/sandbox.toml`, `CapabilitiesReport`, Win32 Job Objects + AppContainer + `.wsb` + DPAPI, Linux `bwrap`/cgroups/seccomp + Secret Service, WSL 2 bridge, CoW overlay, guardrails, SHA-256 hash-chained audit log) | `cargo fmt --check`, `cargo clippy -p sonic-sandbox --all-targets -- -D warnings`, `cargo test -p sonic-sandbox` 19/19 passed | Merged |
| `core-lsp-check` | `swarm/core-lsp-check` | `crates/sonic-lsp/` (20 managed LSP servers, JSON-RPC 2.0 stdio transport, supervisor, fallback outline for 80+ exts) & `crates/sonic-checkers/` (32 parallel checkers, SARIF 2.1.0 + 15 JSON dialects, SHA-256 cache, delta mode, `BuildFixerLoop`) | `cargo fmt --check`, `cargo clippy -p sonic-lsp -p sonic-checkers --all-targets -- -D warnings`, `cargo test` 11/11 passed | Merged |
| `core-agent` | `swarm/core-agent` | `crates/sonic-agent/` (`SKILL.md`/`skills.sh` CLI parity + `skills-lock.json` + trust report, 15 built-in named sub-agents + swarm engine/debate/consensus/checkpoints, SQLite WAL + FTS5 `InboxStore`, 13+ provider `ProviderRegistry` + failover) | `cargo fmt --check`, `cargo clippy -p sonic-agent --all-targets -- -D warnings`, `cargo test -p sonic-agent` 15/15 passed | Merged |

## Wave 2 — Active Integration & Final Shells

| Worker | Branch | Isolated Worktree | Active Scope | Verification Gate | Status |
|---|---|---|---|---|---|
| `linux-rune` | `swarm/linux-rune` | `.worktrees/linux-rune` | `crates/sonic-linux/` — native GPU-rendered Linux desktop shell powered by `anomalyco/rune` replicating `opencode-desktop` obsidian aesthetic, strictly local-only, full Inbox Sidebar V2 + 3-pane drawer + `--headless-check` | `cargo fmt --check`, `cargo clippy -p sonic-linux --all-targets -- -D warnings`, `cargo test -p sonic-linux` | Active |
| `core-agent` | `swarm/core-agent` | `.worktrees/core-agent` | `crates/sonic-cli/` (`sonic` CLI binary: `--version`, `doctor --json`, `bench --json --check-budgets`, `skills`, `swarm`, `lsp`, `check`, `sandbox`, `sessions`, `run`) | `cargo fmt --check`, `cargo clippy -p sonic-cli --all-targets -- -D warnings`, `cargo test -p sonic-cli` | Active |
| `core-sandbox` | `swarm/core-sandbox` | `.worktrees/core-sandbox` | `crates/sonic-agentd/` (`--version`/`--help` + REST endpoints for Inbox, Skills/Lockfile, 15-Role Swarm, 20 LSPs, 32 Checkers, Sandbox/Capabilities/Audit, and Multi-Provider Router) | `cargo fmt --check`, `cargo clippy -p sonic-agentd --all-targets -- -D warnings`, `cargo test -p sonic-agentd` | Active |
| `brand-docs` | `swarm/brand-docs` | `.worktrees/brand-docs` | Flagship `README.md` (dark/light logo `<picture>`, badges, 4 pillars, 4-platform install/build, CLI quickstart, RTX 4060 benchmarks) & Wave 2 `docs/SWARM_STATE.md` | All relative links verified; git diff strictly scoped to `README.md` and `docs/SWARM_STATE.md` | Done |

## Cross-Worker Interface Contracts

1. **Design Tokens (`design/tokens.json` & `presets/themes/`)**: Canonical source for Sonic Dark (`#0B0F17`, `#0A1628`, `#00D4FF`), Light, High-Contrast, Colorblind-Safe, and OpenCode Obsidian (`#0E0E10`, `#131316`, `#18181C`, `#26262C`, `#00D4FF`) palettes.
2. **Local Daemon Endpoints (Strictly Loopback)**:
   - `sonic-server` (optional CUDA C++ engine): `http://127.0.0.1:11435` + binary IPC (`\\.\pipe\sonic-ipc` on Windows, `/tmp/sonic-ipc.sock` on Linux).
   - `sonic-agentd` (Rust harness daemon): `http://127.0.0.1:11436`.
3. **15 Built-in Named Sub-Agents**: `Scout`, `Planner`, `Implementer`, `Refactorer`, `Debugger`, `Tester`, `Reviewer`, `SecurityAuditor`, `BuildFixer`, `DocsWriter`, `GitHand`, `Profiler`, `Upgrader`, `UiAgent`, `Packager`.
4. **Inbox Auto-Settle Semantics**: Configurable inactivity threshold (default 3 days) + immediate settle on PR `Merged`/`Closed`; instant automatic unsettle on any new thread activity.
5. **CLI & Packaging Smoke Contract (CI Gate)**:
   - `sonic --version`
   - `sonic doctor --json` (exits 0 even when optional tools are absent)
   - `sonic bench --json --check-budgets`
   - `sonic-agentd --version`
   - `sonic-linux --headless-check`
