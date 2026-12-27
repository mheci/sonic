<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/sonic-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo/sonic-logo-light.svg" />
    <img alt="Sonic" src="assets/logo/sonic-logo-dark.svg" width="380" />
  </picture>

  <h3>Local-First Native Desktop Agentic Coding Harness & Zero-Dependency CUDA Inference Engine</h3>

  <p>
    <a href="https://github.com/mheci/sonic/actions/workflows/ci.yml"><img src="https://github.com/mheci/sonic/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="https://github.com/mheci/sonic/releases"><img src="https://img.shields.io/github/v/release/mheci/sonic?include_prereleases&color=00D4FF&label=release" alt="Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0A1628.svg" alt="MIT License" /></a>
    <img src="https://img.shields.io/badge/Windows%2011-WinUI%203-0078D4" alt="Windows 11 WinUI 3" />
    <img src="https://img.shields.io/badge/Debian-Stable%20.deb-A81D33" alt="Debian Stable" />
    <img src="https://img.shields.io/badge/Fedora-Stable%20.rpm-51A2DA" alt="Fedora Stable" />
    <img src="https://img.shields.io/badge/NixOS-Flake%20%2B%20Module-5277C3" alt="NixOS" />
  </p>
</div>

---

**Sonic** is a local-first, 120 FPS native desktop coding harness built for **speed**, **precision**, and **flow**. One shared Rust harness core powers a native **Windows 11 WinUI 3** desktop shell, a strictly **local-only Linux GPU shell** built on `anomalyco/rune`, a scriptable **`sonic` CLI**, and an optional zero-dependency **CUDA C++20/23 local LLM engine**.

No Electron bloat. No forced cloud login. No unsolicited telemetry.

---

## Four Architectural Pillars

### 1. Native Windows 11 Desktop Shell (`gui/SonicStudio.WinUI`)
- **`.NET 10` + `Microsoft.WindowsAppSDK 1.8` WinUI 3** with authentic `MicaBackdrop`, 60 Hz `TokenStreamCoalescer`, DirectComposition sparklines, and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>`.
- **Inbox Sidebar V2**: Flat active-first session triage (project chip, status/model/sandbox/PR badges, tabular token + USD cost meter, AI-suggested next action), reversible auto-settle (3 days inactivity or PR merge/close), snooze presets, `Ctrl+K` fuzzy command palette, and keyboard shortcuts (`j`/`k`, `/`, `N`, `S`, `U`).
- **Rich Workbench**: Interleaved timeline & composer (`@` mentions, `/` commands, **"What can this session do?"** effective-capabilities popover, Sonic Speed Mode), virtualized split diff, embedded terminal (PowerShell 7 / cmd / Bash / WSL 2), 4-source local model hub, live A/B Benchmark Arena, and Malleable UI Studio.
- **First-Class Accessibility & RTL**: Verified WCAG 2.1 AA/AAA Dark, Light, High-Contrast, and Colorblind-Safe palettes (`design/tokens.json`), plus complete **English (`en-US`)** and **Arabic RTL (`ar-SA`)** `.resw` localization with live `FlowDirection.RightToLeft` (keeping code, diffs, and terminals strictly LTR).

### 2. Native Local-Only Linux GPU Shell (`crates/sonic-linux`)
- Built directly in Rust with **`anomalyco/rune`** (Vulkan / Wayland / X11), replicating **`opencode-desktop`'s** calm layered obsidian workstation aesthetic (`#0E0E10` / `#131316` / `#18181C` + `#00D4FF` Sonic accent) and 3-pane spatial flow.
- **Strictly local-only**: Connects directly to loopback `sonic-agentd` (`127.0.0.1:11436`) and optional `sonic-server` (`127.0.0.1:11435`) with zero cloud auth, zero remote sync, and zero hosted dashboard.
- Ships with `--headless-check` for automated container smoke verification on Debian Stable, Fedora Stable, and NixOS.

### 3. Shared Rust Harness Core (`crates/`)
- **`SKILL.md` & `skills.sh` Native Parity (`crates/sonic-agent`)**: Full `agentskills.io` parser/validator, canonical `.sonic/skills/` + `~/.sonic/skills/` plus interop across `.agents`, `.claude`, `.cursor`, `.github`, `.gemini`, `copilot`, and `opencode`, SHA-256 `skills-lock.json` (`--frozen-lockfile`), Pre-Install Trust Report, and native `npx skills` CLI parity.
- **15 Built-in Named Sub-Agents & Swarm Engine (`crates/sonic-agent`)**: `Scout`, `Planner`, `Implementer`, `Refactorer`, `Debugger`, `Tester`, `Reviewer`, `SecurityAuditor`, `BuildFixer`, `DocsWriter`, `GitHand`, `Profiler`, `Upgrader`, `UiAgent`, and `Packager` with leader/worker & peer topologies, Debate Mode, Consensus voting, work-stealing queues, blackboard sync, and JSON checkpoints.
- **Managed Built-in LSP Engine (`crates/sonic-lsp`)**: JSON-RPC 2.0 stdio transport & auto-restarting supervisor across **20 language servers** (`clangd`, `rust-analyzer`, `gopls`, `pyright`, `typescript-language-server`, `csharp-ls`/OmniSharp, `jdtls`, `nixd`, `terraform-ls`, etc.) plus a zero-dependency fallback outline extractor covering 80+ extensions.
- **Parallel Code Checkers & Formatters (`crates/sonic-checkers`)**: **32 linters, formatters, and security scanners** (`clippy`, `rustfmt`, `clang-tidy`, `cppcheck`, `eslint`, `biome`, `ruff`, `mypy`, `go-vet`, `shellcheck`, `hadolint`, `semgrep`, `trivy`, `gitleaks`, etc.) with SARIF 2.1.0 parsing, SHA-256 content-hash caching, delta mode, baseline expiries, Fix-All preview, and `BuildFixerLoop`.
- **Per-Session Native Sandbox & Security (`crates/sonic-sandbox`)**: Four profiles (`Strict`, `Standard`, `Relaxed`, `Custom`), Win32 AppContainer + Job Objects + optional Windows Sandbox (`.wsb`)/Hyper-V + DPAPI vault on Windows 11, Linux `bwrap` namespaces + cgroups v2 + seccomp-bpf + Secret Service vault, WSL 2 path bridge, Copy-on-Write overlay workspace (`diff`/`discard`/`promote`), prompt-injection screening, secret redaction, and a **SHA-256 hash-chained audit log** (`verify_chain`).
- **Multi-Provider Router & Extensibility (`crates/sonic-agent`, `crates/sonic-ext`, `crates/sonic-agentd`, `crates/sonic-cli`)**: 13+ providers (Sonic Local CUDA, Anthropic, OpenAI, Gemini, xAI Grok, Mistral, DeepSeek, OpenRouter, GitHub Models, Ollama, LM Studio, `llama.cpp`, vLLM, custom OpenAI-compatible) with USD pricing, automatic failover, SQLite WAL `inbox.db`, Hermes layered memory (`MEMORY.md`/`USER.md` + FTS5/vector), MCP (`stdio` + Streamable HTTP/SSE), isolated git worktrees, TOML themes, Rhai scripting, and capability-gated `wasmtime` WASM plugins.

### 4. Built-in CUDA C++20/23 Local Inference Engine (`engine/`, Optional)
- Zero-dependency GGUF v2/v3 + Safetensors runtime targeting NVIDIA `sm_89` (CUDA 13.5+) with full **Gemma 4 E4B** support (`gemma4` PLE, 18 shared KV layers, proportional NeoX RoPE, `gemma4v` vision, `gemma4a` audio Conformer, `gemma4-assistant` 4-layer shared-KV MTP) alongside Llama, Qwen2/3, Mistral, and DeepSeek/MoE.
- Load-time repacked `SuperTileQ4K`/`SuperTileQ6K`, `sm_89` FP8 Tensor Core prefill, `16k10` EAGLE-2 + Hybrid Suffix+Tree lossless speculation, continuous batched multi-agent decode (`B=1..16`), and unified 3-tier `GPU_ONLY`/`GPU_RAM`/`GPU_NVME`/`GPU_RAM_NVME` direct NVMe streaming.

---

## Install & Build

### Windows 11 (x64)

**Prebuilt installers** (from [GitHub Releases](https://github.com/mheci/sonic/releases)):
- **MSIX (Recommended)**: Download `Sonic-<version>-x64.msix` (or `AppInstaller.appinstaller` for auto-updates) — registers `sonic://` URI activation and `.sonic` file association.
- **WiX v4 MSI**: Download `Sonic-<version>-x64.msi` — per-user install with Start Menu/Desktop shortcuts, `PATH`, and Explorer *"Open in Sonic"* context menu.
- **Winget / Chocolatey** (manifests in [`packaging/windows/`](packaging/windows/)):
  ```powershell
  winget install Sonic.Sonic
  # or
  choco install sonic
  ```

**Build from source (Windows 11)**:
```powershell
# 1. Build & test shared Rust core, CLI, and local daemon
cargo test --workspace
cargo build --release -p sonic-cli -p sonic-agentd

# 2. Build & test native Windows 11 WinUI 3 desktop harness (.NET 10)
powershell -ExecutionPolicy Bypass -File scripts/build-gui.ps1 -Configuration Release
dotnet test gui/SonicStudio.WinUI/SonicStudio.Tests/SonicStudio.Tests.csproj

# 3. Optional: Build local CUDA C++20/23 inference engine (NVIDIA GPU hosts)
powershell -ExecutionPolicy Bypass -File scripts/build-engine.ps1
.\build\sonic_tests.exe

# 4. Launch Sonic (sonic-server + sonic-agentd + SonicStudio.WinUI)
powershell -ExecutionPolicy Bypass -File scripts/launch-sonic.ps1
```

### Debian Stable (`.deb`)

```bash
curl -LO https://github.com/mheci/sonic/releases/latest/download/sonic_0.1.0_amd64.deb
sudo apt-get update
sudo apt-get install -y ./sonic_0.1.0_amd64.deb

sonic --version
sonic doctor --json
sonic-linux --headless-check
```

### Fedora Stable (`.rpm`)

```bash
curl -LO https://github.com/mheci/sonic/releases/latest/download/sonic-0.1.0-1.x86_64.rpm
sudo dnf install -y ./sonic-0.1.0-1.x86_64.rpm

sonic --version
sonic doctor --json
sonic-linux --headless-check
```

### NixOS & Nix Flakes

See [`docs/NIXOS.md`](docs/NIXOS.md) for complete `programs.sonic` / `services.sonic` NixOS and Home Manager modules.

```bash
# Run Sonic CLI directly
nix run github:mheci/sonic -- --version
nix run github:mheci/sonic -- doctor --json

# Build core CLI + daemon, or full native Linux Rune GPU desktop shell
nix build github:mheci/sonic#sonic
nix build github:mheci/sonic#sonic-desktop

# Enter reproducible contributor shell
nix develop github:mheci/sonic
```

---

## CLI Quickstart

```bash
sonic doctor --json                  # Probe OS, runtimes, 20 LSP servers, 32 checkers, sandbox backend
sonic bench --json --check-budgets   # Run harness micro-benchmarks & enforce latency budgets
sonic skills find rust               # Search skills.sh catalog (with offline cache fallback)
sonic skills list --json             # Inspect canonical .sonic/skills & cross-agent interop roots
sonic swarm roster                   # Inspect all 15 built-in specialist sub-agents
sonic lsp detect                     # Detect installed language servers & workspace roots
sonic check --delta                  # Run parallel code checkers on git-modified files
sonic sandbox capabilities           # Print "What can this session do?" capabilities snapshot
sonic sessions list                  # View active & settled Inbox Sidebar V2 threads
```

---

## Verified RTX 4060 8 GB Benchmarks (`Huihui-gemma-4-E4B-it-qat`)

Full methodology, 19-iteration engineering log (including negative experiments), and greedy parity checks live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md).

| Workload (`C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat`) | Sonic CUDA (`sm_89`) | `llama-cpp-cuda` (`b13723`) | Gain |
|---|---:|---:|---:|
| `pp512` Prefill | **6,461.7 tok/s** | 5,146.4 tok/s | +25.6% (+595% vs v0) |
| `pp2048` Prefill (`pp4096`: `7,554`) | **7,311.4 tok/s** | 5,811.1 tok/s | +25.8% |
| `tg128` (`F16` KV, lossless) | **67.43 tok/s** (`67.61` tg256) | 56.86 tok/s | +18.6% |
| `tg128` (`FP8_E4M3` vs `q8_0` KV) | **63.96 tok/s** | 48.59 tok/s | +31.6% |
| `tg@2048` / `tg@4096` Context | **63.70 / 61.18 tok/s** | 50.05 / 49.97 tok/s | +27.3% / +22.4% |
| Pure `MTP-Tree (16k10, M=16)` (`reasoning` / `coding`) | **283.89 / 237.1–244.9 tok/s** | 120.0 / 118.1 tok/s (`K=4`) | **2.37x** (100% exact) |
| Lossless `Hybrid Suffix+Tree` (`code-edit` / `json` / `long-summ`) | **433.1 / 332.2 / 521.5 tok/s** | — | **3.6x–4.3x** (100% exact) |
| Continuous Batched Multi-Agent (`B=4 / 8 / 16`) | **269.3 / 531.7 / 930.24 agg tok/s** | — | 13.7x scaling (`seq0` exact) |
| Vision Encode (`gemma4v`, 224px PNG) | **34.1 ms** | 298.0 ms | **8.74x faster** |
| Audio Encode (`gemma4a`, 2.0s WAV) | **15.0 ms** | 452.0 ms | **30.1x faster** |
| `GPU_NVME` / `GPU_RAM_NVME` (`0 MiB` RAM) | **61.95 / 61.52 tok/s** (`2.96 GB/s`) | — | Zero permanent RAM |

---

## Documentation & Governance

| Document | Purpose |
|---|---|
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | 4-layer architecture, Gemma 4 E4B math spec, 3-tier memory, IPC & daemon protocols |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Complete 600-feature desktop harness roadmap (`001`–`600`) across 20 subsystems |
| [`docs/adr/`](docs/adr/) | Architecture Decision Records (`0001`–`0006`) |
| [`BRANDING.md`](BRANDING.md) & [`design/tokens.json`](design/tokens.json) | Brand identity, WCAG AA/AAA palettes, typography ramp, SVG/PNG/ICO assets |
| [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) & [`SECURITY.md`](SECURITY.md) | STRIDE threat model, trust boundaries, and responsible disclosure policy |
| [`docs/SIGNING.md`](docs/SIGNING.md) | Windows Authenticode (Azure Trusted Signing / EV / dev), Linux GPG, SBOM & SLSA provenance |
| [`docs/NIXOS.md`](docs/NIXOS.md) | NixOS flake, `nixosModules.sonic`, and `homeManagerModules.sonic` guide |
| [`skills.md`](skills.md) & [`AGENTS.md`](AGENTS.md) | Canonical `.sonic/skills/` manifest, `skills.sh` interop, and contributor engineering standards |
| [`CHANGELOG.md`](CHANGELOG.md) & [`CONTRIBUTING.md`](CONTRIBUTING.md) | Release history and contribution workflow |

Licensed under the [MIT License](LICENSE).
