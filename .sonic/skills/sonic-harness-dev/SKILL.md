---
name: sonic-harness-dev
description: End-to-end engineering workflow for developing, testing, and packaging the Sonic desktop agentic coding harness across Rust core crates, Windows 11 WinUI 3, Linux Rune GPU shell, and cross-platform CI.
license: MIT
compatibility: Windows 11 (.NET 10 + Rust), Debian/Fedora Linux (Rust + Vulkan/Wayland), NixOS Flakes
metadata:
  author: Sonic Contributors
  version: "0.1.0"
  repository: https://github.com/mheci/sonic
allowed-tools:
  - cargo
  - dotnet
  - git
  - rg
  - fd
  - uv
tags:
  - sonic
  - rust
  - winui3
  - rune
  - packaging
triggers:
  - sonic harness
  - sonic desktop
  - sonic-ext
  - sonic-agentd
  - sonic-linux
---

# Sonic Harness Development Workflow

Use this skill whenever adding features, fixing bugs, or updating packaging in the Sonic desktop agentic coding harness repository.

## Architecture Map

- **Shared Rust Core (`crates/`)**:
  - `sonic-protocol`: Shared wire types, SSE event envelopes, and schema definitions.
  - `sonic-sandbox`: Per-session OS confinement (AppContainer/Job Objects on Windows, `bwrap`/namespaces/seccomp on Linux), CoW overlay, prompt-injection screener, secret redaction, and SHA-256 hash-chained audit logs.
  - `sonic-agent`: `SKILL.md`/`skills.sh` manager, 15 built-in named sub-agents, swarm orchestrator, Inbox Sidebar V2 SQLite store, multi-provider router, and MCP client.
  - `sonic-lsp` & `sonic-checkers`: Managed LSP client/catalog (18+ servers) and parallel linter/formatter/security checker runner.
  - `sonic-ext`: 3-layer extensibility (hot-reload TOML/JSON themes + DSL, Rhai scripting, capability-gated Wasmtime plugins).
  - `sonic-agentd`: Local HTTP/JSON + SSE background daemon (`127.0.0.1:11436`).
  - `sonic-cli`: `sonic` CLI (`doctor`, `bench`, `skills`, `sandbox`, `lsp`, `check`, `swarm`, `inbox`).
  - `sonic-linux`: Native Linux GPU desktop shell powered by `anomalyco/rune`.
- **Windows 11 Native GUI (`gui/SonicStudio.WinUI/`)**: `.NET 10` WinUI 3 application (`SonicStudio.WinUI.exe`) with Inbox Sidebar V2, EN/AR RTL localization, and xUnit test suite (`SonicStudio.Tests`).
- **Local CUDA Engine (`engine/`)**: Built-in local GPU provider (`sonic-server` on `127.0.0.1:11435`), verified on local/self-hosted CUDA hardware.
- **Presets & Packaging**: `.sonic/`, `presets/`, `packaging/{windows,debian,fedora,nix}/`, `flake.nix`, and `.github/workflows/`.

## Workflow

1. **Isolate work in a git worktree**: Never edit the primary checkout directly when working on a feature branch; use a dedicated worktree branch and keep tracked files clean.
2. **Respect strict zero-suppression standards**:
   - Rust: zero compiler warnings, zero `#[allow(...)]`, pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.
   - WinUI 3 / C#: `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` is enforced; zero `#pragma warning disable`; verify via `scripts/build-gui.ps1 -Configuration Release`.
   - Presets & Packaging: every theme in `presets/themes/` must validate through `sonic_ext::ThemeSheet::from_path` (`cargo test -p sonic-ext`), and all YAML/XML/TOML/JSON configs must parse strictly with zero duplicate keys.
3. **Keep desktop UI 100% local-only**: Bind daemons to `127.0.0.1`, redact secrets before logging or UI display, and never introduce cloud auth or remote telemetry dependencies.
4. **Update lockfiles and checksums**: Whenever adding or modifying any `SKILL.md`, regenerate its SHA-256 `computedHash` in root `skills-lock.json`.
