# ADR-0006: Automated Cross-Platform Desktop Packaging, Signing & Provenance CI

- **Status**: Accepted
- **Date**: 2026-12-27
- **Deciders**: Sonic Core Team

## Context

Shipping a native desktop harness requires trustworthy, reproducible installers across Windows 11, Debian Stable, Fedora Stable, and NixOS. Manual local packaging causes drift, broken dependency metadata, and unverified binaries that trigger OS security warnings.

## Decision

Automate all four desktop packaging targets and supply-chain verification in GitHub Actions (`.github/workflows/ci.yml` and `.github/workflows/release.yml`), while keeping local GPU CUDA benchmarks on a dedicated manual/self-hosted workflow (`.github/workflows/cuda-bench.yml`):

1. **Windows 11 Artifacts (`packaging/windows/`)**:
   - **MSIX** (`makeappx`) with `Package.appxmanifest` registering the `sonic://` URI protocol, `.sonic` file association, and `AppInstaller.appinstaller` auto-update feed.
   - **WiX v4 MSI** (`Sonic.wxs`) for per-user installation with Start Menu/Desktop shortcuts, Explorer "Open in Sonic" context menu, and clean uninstall.
   - Manifests for **Winget** and **Chocolatey**.
   - Optional code signing hooks supporting **Azure Trusted Signing** (preferred for keyless OIDC CI) or **EV Code Signing PFX** with RFC 3161 timestamping; unsigned CI builds still succeed on PRs with clear SHA-256 checksums.

2. **Debian Stable (`.deb`) & Fedora Stable (`.rpm`)**:
   - Built reproducibly with `nfpm` (`packaging/debian/nfpm-deb.yaml`, `packaging/fedora/nfpm-rpm.yaml`) alongside native Debian control/rules/manpage and Fedora `.spec`/SELinux documentation.
   - Every CI run **installs and smoke-tests** the produced `.deb` inside a clean `debian:stable` container and the `.rpm` inside a clean `fedora:latest` container (`sonic --version`, `sonic doctor --json`, `sonic-agentd --version`, `sonic-linux --headless-check`).

3. **NixOS Flake (`flake.nix` + `packaging/nix/`)**:
   - Exposes `packages.sonic` (CLI + daemon), `packages.sonic-desktop` (full Rune GPU shell), `devShells.default`, `nixosModules.sonic` (`programs.sonic` and `services.sonic`), and `homeManagerModules.sonic`.
   - Verified in CI via `nix flake check` and `nix build .#sonic`.

4. **Supply-Chain Integrity**:
   - Every release generates unified `SHA256SUMS.txt`, a **CycloneDX SBOM** (`sonic-sbom.cdx.json`), optional GPG detached signatures, and **GitHub Artifact Attestation / SLSA build provenance** (`actions/attest-build-provenance`).
   - CI enforces `gitleaks` secret scanning and `sonic bench --json --check-budgets` performance gates.

## Consequences

- **Positive**:
  - Every pull request proves installability across Windows, Debian, Fedora, and NixOS before merge.
  - End users and enterprises can verify binary provenance cryptographically (Authenticode, GPG, SHA-256, SLSA attestations, CycloneDX SBOM).
- **Negative / Trade-offs**:
  - Container smoke tests and multi-OS builds increase CI runner minutes; mitigated by parallel job matrixes, `Swatinem/rust-cache@v2`, NuGet caching, and Magic Nix Cache.
