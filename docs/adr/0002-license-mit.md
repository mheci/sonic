# ADR-0002: MIT Open-Source License

- **Status**: Accepted
- **Date**: 2026-12-27
- **Deciders**: Sonic Core Team

## Context

Sonic spans a Rust workspace (`Cargo.toml` declaring `license = "MIT"`), a CUDA C++20/23 engine, a .NET 10 WinUI 3 Windows client, a Rune Linux client, and packaging manifests for MSIX, WiX MSI, Debian, Fedora, and NixOS. Contributors, enterprise adopters, and Linux distribution maintainers require a single unambiguous, OSI-approved license across the repository.

## Decision

Adopt the **MIT License** as the repository-wide license (`LICENSE`, copyright `2026 Sonic Contributors`), matching `[workspace.package].license = "MIT"` in `Cargo.toml`.

All packaging metadata (`packaging/debian/copyright`, `packaging/fedora/sonic.spec`, `packaging/windows/chocolatey/sonic.nuspec`, `packaging/windows/winget/`, and `flake.nix`) shall declare `MIT` consistently.

## Consequences

- **Positive**:
  - Maximum adoption compatibility for both open-source developers and commercial engineering teams.
  - Zero friction for inclusion in Debian, Fedora, Nixpkgs, Winget, and Chocolatey ecosystems.
  - Aligns cleanly with MIT/Apache-2.0 dual-licensed Rust and .NET dependencies.
- **Negative / Trade-offs**:
  - Does not include an explicit patent grant clause (unlike Apache-2.0) or reciprocal copyleft obligations (unlike GPL/AGPL). This is acceptable for a local-first developer tool where frictionless adoption and embedding are primary goals.
