# ADR 0007: Unified Native GPU Desktop Shell on `anomalyco/rune` (Replacing WinUI 3)

- **Status:** Accepted (Supersedes WinUI 3 shell in ADR 0001)
- **Date:** 2026-12-27

## Context

Maintaining two separate desktop UI stacks (`.NET 10` / WinUI 3 on Windows and Rust `anomalyco/rune` on Linux) duplicated view logic, increased CI surface area, introduced WinRT/XAML runtime parsing regressions (such as `CsWinRT1032` and runtime `Symbol` enum mismatches), and created visual divergence between Windows and Linux workstations.

## Decision

1. Remove `gui/SonicStudio.WinUI/` and all `.NET 10` / WinUI 3 build steps completely.
2. Promote the native GPU-rendered Rust UI built on **`anomalyco/rune`** into a single unified cross-platform crate: **`crates/sonic-desktop`** (binary `sonic-desktop` / `sonic-desktop.exe`).
3. Replicate the exact look and feel of **`opencode-desktop`** (layered obsidian surfaces `#0E0E10` / `#131316` / `#18181C`, 1px `#26262C` hairlines, canvas-native assistant replies, understated `2px` guide-rail tool/reasoning rows, non-blocking inline Approval Dock, floating rounded composer with removable `@` context pills, and toggleable right context pane) fused with **T3 Code's exact Inbox Sidebar V2** (Pinned/Active/Snoozed/Settled buckets, unread badges, bulk triage mode, auto-settle after 3 days / PR merge, reversible unsettle, snooze presets, and keyboard navigation `j`/`k`/`/`/`N`/`S`/`U`/`Ctrl+K`), strictly local-only.
4. Package `sonic-desktop` across all four desktop targets: Windows MSIX + WiX v5 MSI, Debian Stable `.deb`, Fedora Stable `.rpm`, and NixOS `flake.nix`, gated in CI via `sonic-desktop --headless-check` and `rune-headless` PNG verification.

## Consequences

- **Single source of truth:** One Rust codebase renders identically at 120 FPS on Windows 11, Debian, Fedora, and NixOS with zero Electron, zero CEF, zero WebView, and zero `.NET` runtime dependency.
- **Deterministic headless verification:** `sonic-desktop --headless-check` and `--screenshot <png>` allow CI and agents to validate every view, theme, RTL layout, and interaction without a display server.
