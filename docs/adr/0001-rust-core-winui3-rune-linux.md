# ADR-0001: Rust Shared Core + CUDA Engine + WinUI 3 on Windows & Rune GPU UI on Linux

- **Status**: Accepted
- **Date**: 2026-12-27
- **Deciders**: Sonic Core Team

## Context

Sonic must deliver a native, sub-second desktop agentic coding harness on both **Windows 11** and **Linux** (Debian Stable, Fedora Stable, NixOS), while preserving our zero-dependency CUDA C++20/23 local inference engine (`engine/`) as a first-class local provider alongside cloud and local LLM endpoints.

Electron / Tauri webview shells suffer from high baseline memory overhead, sluggish virtualized split-diff rendering, and non-native Windows 11 Mica/DirectComposition integration. Conversely, shipping a single cross-platform toolkit like Qt 6 on Windows degrades Windows 11 native look-and-feel, accessibility (UI Automation), MSIX integration, and Arabic RTL `FlowDirection` fidelity, while adding heavy C++ build/runtime dependencies on Linux.

## Decision

We split Sonic into four clean layers communicating over typed local protocols:

1. **Shared Native Rust Core (`crates/`)**:
   - `sonic-protocol`: Shared IPC, OpenAI/Anthropic HTTP types, telemetry, and UI control contracts.
   - `sonic-sandbox`: Per-session OS confinement (Win32 AppContainer/Job Objects, Linux `bwrap`/namespaces/cgroups/seccomp), CoW overlay workspaces, secret vault, and SHA-256 hash-chained audit logs.
   - `sonic-agent`: `SKILL.md` / `skills.sh` manager, 15 built-in sub-agent roster & swarm engine, SQLite WAL Inbox Thread Store, Hermes layered memory, context DAG, MCP client, git worktrees, cron scheduler, and multi-provider router.
   - `sonic-lsp`: Managed built-in LSP client & supervisor across 18+ language servers plus fallback outline extractor.
   - `sonic-checkers`: Parallel code checker, linter, and formatter runner (30+ tools, SARIF 2.1.0, content-hash cache, BuildFixer loop).
   - `sonic-ext`: Hot-reload TOML themes/layouts, declarative UI DSL, Rhai scripting, and `wasmtime` WASM plugins.
   - `sonic-agentd`: Local HTTP/SSE + IPC daemon (`127.0.0.1:11436`) exposing all core capabilities to any frontend.
   - `sonic-cli`: Headless CLI (`sonic`) for automation, doctor checks, benchmarks, and CI gates.

2. **Built-in CUDA C++20/23 Local Provider (`engine/`)**:
   - Remains completely intact as an isolated process (`sonic-server` on `127.0.0.1:11435` + binary named-pipe/Unix-socket IPC) so heavy GPU prefill, EAGLE-2 MTP speculation, or direct NVMe streaming never drops a frame in the desktop shell.
   - Treated cleanly as a built-in provider in `ProviderRegistry` alongside cloud/local endpoints; CPU-only machines and GitHub-hosted CI runners build and run the full Sonic harness without requiring CUDA.

3. **Windows 11 Native Desktop Shell (`gui/SonicStudio.WinUI`)**:
   - `.NET 10` + `Microsoft.WindowsAppSDK 1.8` **WinUI 3** unpackaged/MSIX desktop app with `MicaBackdrop`, 60 Hz `TokenStreamCoalescer`, DirectComposition telemetry, native Win32 UI Automation, and first-class English/Arabic `.resw` RTL localization.

4. **Linux Native GPU Desktop Shell (`crates/sonic-linux`)**:
   - Built directly in Rust using **`anomalyco/rune`** (pinned to commit `fe9b5cfd5409a32d66958d3ecad4645197ae2c75`), sharing `design/tokens.json` semantics, Inbox Sidebar V2, and direct Rust crate access while targeting Vulkan/Wayland/X11 natively with zero Qt or browser runtime overhead.
   - Provides `--headless-check` so Debian, Fedora, and NixOS CI containers can verify full shell initialization without a display server.

## Consequences

- **Positive**:
  - One authoritative Rust implementation of sandboxing, skills, sub-agents, LSP, checkers, inbox storage, and providers — zero business-logic divergence across CLI, Windows, and Linux.
  - True native 120 FPS UI craft on Windows 11 (WinUI 3 + Mica) and Linux (Rune GPU UI) with low idle RAM and fast cold starts (`< 1000 ms`).
  - CUDA inference stays isolated, blazing fast, and optional on non-NVIDIA hosts.
- **Negative / Trade-offs**:
  - UI views must be maintained in two shells (`SonicStudio.WinUI` in C#/XAML and `sonic-linux` in Rust/Rune). Mitigated by sharing `design/tokens.json`, `sonic-agentd` APIs, and common view-model contracts.
