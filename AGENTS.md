# AGENTS.md — Sonic Engineering Instructions

This file defines repository-wide rules, architecture boundaries, build/test commands, and non-negotiable quality gates for AI coding agents and human contributors working on **Sonic**.

---

## 1. What Sonic Is

Sonic is a **local-first, native desktop agentic coding harness** paired with a zero-dependency **CUDA C++20/23 local inference engine**:

- **Shared Native Rust Core (`crates/`)**:
  - `crates/sonic-protocol` — Shared binary IPC frames, OpenAI/Anthropic HTTP types, telemetry, and UI control contracts.
  - `crates/sonic-sandbox` — Per-session native OS confinement (Win32 AppContainer + Job Objects + optional `.wsb`/Hyper-V on Windows; `bwrap` namespaces/cgroups/seccomp on Linux; WSL 2 path bridge), CoW overlay workspaces, OS secret vault, guardrails, and SHA-256 hash-chained audit logs.
  - `crates/sonic-agent` — `agentskills.io` `SKILL.md` & `skills.sh` CLI parity + `skills-lock.json`, 15 built-in named sub-agents & swarm engine, SQLite WAL Inbox Thread Store (`inbox.db`), Hermes layered memory (`MEMORY.md`/`USER.md` + FTS5/vector recall), context DAG, MCP client, git worktrees, cron scheduler, and multi-provider router.
  - `crates/sonic-lsp` — Managed built-in LSP JSON-RPC 2.0 client & supervisor (18+ language servers) plus zero-dependency fallback outline extractor.
  - `crates/sonic-checkers` — Parallel code checker, linter, formatter, and security scanner runner (30+ tools, SARIF 2.1.0, SHA-256 cache, delta mode, `BuildFixerLoop`).
  - `crates/sonic-ext` — Hot-reload TOML themes/skins (`presets/themes/`), 16-node UI DSL, embedded Rhai scripting, capability-gated `wasmtime` WASM plugins, and `ui.*` control tools.
  - `crates/sonic-agentd` — Local HTTP/SSE + IPC background harness daemon (`127.0.0.1:11436`).
  - `crates/sonic-cli` — Headless CLI (`sonic`) for automation, `sonic doctor --json`, and `sonic bench --json --check-budgets`.
- **Native Windows 11 Desktop Shell (`gui/SonicStudio.WinUI/`)**: `.NET 10` + `Microsoft.WindowsAppSDK 1.8` **WinUI 3** app (`MicaBackdrop`, Inbox Sidebar V2, 60 Hz `TokenStreamCoalescer`, DirectComposition sparklines, EN/AR RTL `.resw` localization).
- **Native Linux GPU Desktop Shell (`crates/sonic-linux/`)**: Hardware-accelerated Rust UI built on **`anomalyco/rune`** replicating the minimalist **`opencode-desktop`** workstation look & feel, strictly **local-only** (no cloud auth, no remote sync, no hosted dashboard), with `--headless-check` for container CI smoke tests.
- **Built-in Local CUDA Engine (`engine/`)**: Zero-dependency C++20/23 CUDA (`sm_89`, CUDA 13.5+) inference server (`sonic-server` on `127.0.0.1:11435` + binary IPC) treated cleanly as a built-in local provider.
- **Project Config, Packaging & Docs**: `.sonic/` (sandbox, policy, LSP, repo skills), `presets/` (themes, MCP recipes, starter skills), `packaging/` + `flake.nix` (MSIX, WiX v4 MSI, Debian `.deb`, Fedora `.rpm`, NixOS), `design/tokens.json`, `BRANDING.md`, `docs/adr/`, `docs/ROADMAP.md` (600 features), `docs/THREAT_MODEL.md`.

---

## 2. Non-Negotiable Engineering Standards

1. **Zero Diagnostic Silencing**:
   - **Rust**: Never add `#[allow(...)]`, `#![allow(...)]`, `#[ignore]` on failing tests, or unjustified `.unwrap()`/`unsafe`. Fix root causes so `cargo clippy --workspace --all-targets -- -D warnings` is spotless.
   - **C# / WinUI 3**: `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` is mandatory. Never add `#pragma warning disable`, `[SuppressMessage]`, `<NoWarn>`, `#nullable disable`, or unverified `!` operators.
   - **C++ / CUDA**: Never add `#pragma warning(disable: ...)`, `-Wno-*`, or suppress compiler warnings.
   - **Tests & Configs**: Never delete, weaken, skip, or mock out failing tests, and never loosen `Cargo.toml`, `.csproj`, or CI gates to manufacture green results.
2. **Fail Fast with Typed Errors**:
   - Use `thiserror` in Rust and typed exceptions/results in C#. Never swallow errors silently or invent fake fallback stub outputs.
3. **Isolation & Git Hygiene**:
   - Always work in an isolated git worktree (`.worktrees/<branch>`) on a descriptive branch.
   - Preserve unrelated dirty changes you did not author.
   - Never commit secrets, API keys, `.env` files, or `.pfx` certificates (`gitleaks` runs in CI).
   - Never run `git push` or deploy releases unless explicitly asked.
4. **Security & Local-First Invariants**:
   - Keep `sonic-agentd` (`127.0.0.1:11436`) and `sonic-server` (`127.0.0.1:11435`) strictly loopback-bound.
   - Preserve OS sandbox boundaries, secret redaction, prompt-injection screening, and SHA-256 hash-chained audit logging.
   - Keep `sonic-linux` and desktop shells strictly local-first (zero forced cloud login or telemetry).
5. **Design Tokens, WCAG & RTL**:
   - Consume tokens from [`design/tokens.json`](design/tokens.json) and follow [`BRANDING.md`](BRANDING.md).
   - Maintain WCAG 2.1 AA contrast (`>= 4.5:1`), pair status colors with icons/labels, and keep both English (`en-US`) and Arabic RTL (`ar-SA`) localization keys in sync (code/diffs/terminal always forced LTR).

---

## 3. Build, Lint & Test Commands

### Rust Workspace (Windows & Linux)
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### Linux Rune Desktop Shell (`crates/sonic-linux`)
```bash
cargo clippy -p sonic-linux --all-targets -- -D warnings
cargo test -p sonic-linux
cargo run -p sonic-linux -- --headless-check
```

### Windows 11 WinUI 3 Shell (`gui/SonicStudio.WinUI`)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-gui.ps1 -Configuration Release
dotnet test gui/SonicStudio.WinUI/SonicStudio.Tests/SonicStudio.Tests.csproj
```

### Built-in CUDA C++20/23 Engine (`engine/`, NVIDIA GPU Hosts)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-engine.ps1
.\build\sonic_tests.exe
```

### CLI Health & Performance Gate
```bash
sonic --version
sonic doctor --json
sonic bench --json --check-budgets
```

### NixOS Flake Verification
```bash
nix flake check
nix build .#sonic
./result/bin/sonic --version
```

---

## 4. Key Reference Documents

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System architecture, Gemma 4 E4B math spec, 3-tier memory, IPC & daemon protocols
- [`docs/adr/`](docs/adr/) — Architecture Decision Records (`0001`–`0006`)
- [`docs/ROADMAP.md`](docs/ROADMAP.md) — 600-feature desktop harness specification (`001`–`600`)
- [`docs/SWARM_STATE.md`](docs/SWARM_STATE.md) — Active multi-agent swarm ownership & contracts
- [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) — STRIDE security analysis & trust boundaries
- [`docs/SIGNING.md`](docs/SIGNING.md) & [`docs/NIXOS.md`](docs/NIXOS.md) — Code signing, provenance, and NixOS modules
- [`skills.md`](skills.md) & [`.sonic/skills/sonic-harness-dev/SKILL.md`](.sonic/skills/sonic-harness-dev/SKILL.md) — Repo skills index & contributor skill
