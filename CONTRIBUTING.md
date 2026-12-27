# Contributing to Sonic

Thanks for helping build Sonic! This guide covers our repository architecture, local setup, code quality gates, and pull request workflow.

---

## 1. Repository Layout

| Path | Language / Stack | Responsibility |
|---|---|---|
| `crates/sonic-protocol` | Rust 2024 | Shared IPC, OpenAI/Anthropic HTTP types, telemetry, UI control contracts |
| `crates/sonic-sandbox` | Rust 2024 | Per-session OS confinement (AppContainer/Job Objects, `bwrap`/seccomp), CoW overlay, secret vault, hash-chained audit log |
| `crates/sonic-agent` | Rust 2024 | `SKILL.md`/`skills.sh`, 15 sub-agents & swarm engine, SQLite WAL Inbox store, memory, MCP, worktrees, providers |
| `crates/sonic-lsp` | Rust 2024 | Managed built-in LSP client & supervisor (18+ servers) + fallback outline extractor |
| `crates/sonic-checkers` | Rust 2024 | Parallel linter/formatter/security checker runner (30+ tools, SARIF 2.1.0, SHA-256 cache) |
| `crates/sonic-ext` | Rust 2024 | TOML themes, UI DSL, Rhai scripting, capability-gated `wasmtime` plugins |
| `crates/sonic-agentd` | Rust 2024 | Local HTTP/SSE + IPC harness daemon (`127.0.0.1:11436`) |
| `crates/sonic-cli` | Rust 2024 | Headless CLI (`sonic`) for automation, `doctor`, and `bench` |
| `crates/sonic-linux` | Rust 2024 (`anomalyco/rune`) | Native GPU-rendered Linux desktop shell |
| `gui/SonicStudio.WinUI` | C# / .NET 10 / WinUI 3 | Native Windows 11 desktop shell (`MicaBackdrop`, EN/AR RTL) |
| `engine/` | C++20 / CUDA 13.5+ | Built-in local CUDA inference engine (`sonic-server`, `sm_89`) |
| `packaging/` & `flake.nix` | MSIX, WiX v4, `nfpm`, Nix | Windows, Debian, Fedora, and NixOS installers |
| `design/`, `assets/`, `docs/` | JSON, SVG/PNG/ICO, Markdown | Brand identity, WCAG tokens, ADRs, 600-feature roadmap, threat model |

---

## 2. Local Development & Quality Gates

Always develop inside a feature branch or isolated git worktree (`git worktree add .worktrees/<feature> -b <feature>`).

### Rust Workspace
```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### Windows 11 WinUI 3 Shell
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-gui.ps1 -Configuration Release
dotnet test gui/SonicStudio.WinUI/SonicStudio.Tests/SonicStudio.Tests.csproj
```

### Linux Rune Shell (Headless Smoke Check)
```bash
cargo run -p sonic-linux -- --headless-check
```

### Optional Local CUDA Engine (NVIDIA GPU Hosts)
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-engine.ps1
.\build\sonic_tests.exe
```

### NixOS / Nix Flake
```bash
nix develop
nix flake check
nix build .#sonic
```

---

## 3. Coding Standards & Non-Negotiables

- **Zero diagnostic silencing**: Do not add `#[allow(...)]`, `#pragma warning disable`, `<NoWarn>`, `@ts-ignore`, or skip failing tests. Fix diagnostics at their root cause.
- **Explicit errors**: Propagate typed errors (`thiserror` in Rust, typed exceptions/results in C#) instead of silent fallbacks or swallowed exceptions.
- **Tests for behavior changes**: Every new capability, bug fix, or regression fix must include targeted automated tests.
- **Design tokens & accessibility**: UI changes must consume tokens from [`design/tokens.json`](design/tokens.json), preserve WCAG AA contrast (>= 4.5:1), pair status colors with icons/labels, and maintain both English (`en-US`) and Arabic RTL (`ar-SA`) string parity.
- **Never commit secrets**: API keys, `.env` files, or `.pfx` certificates must never enter git history (`gitleaks` runs in CI).

---

## 4. Submitting a Pull Request

1. Open an issue or reference the corresponding roadmap feature ID (`001`–`600` in [`docs/ROADMAP.md`](docs/ROADMAP.md)) or ADR (`docs/adr/`).
2. Keep PRs focused and fill out `.github/PULL_REQUEST_TEMPLATE.md` completely.
3. Ensure all CI jobs (`rust-check`, `winui-build-test`, `benchmark-gate`, `security-scan`, `package-windows`, `package-debian`, `package-fedora`, `package-nix`) pass cleanly.
4. All contributions are licensed under the [MIT License](LICENSE).
