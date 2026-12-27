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
    <img src="https://img.shields.io/badge/Windows%2011-Rune%20GPU-0078D4" alt="Windows 11 Rune" />
    <img src="https://img.shields.io/badge/Debian-Stable%20.deb-A81D33" alt="Debian Stable" />
    <img src="https://img.shields.io/badge/Fedora-Stable%20.rpm-51A2DA" alt="Fedora Stable" />
    <img src="https://img.shields.io/badge/NixOS-Flake%20%2B%20Module-5277C3" alt="NixOS" />
  </p>
</div>

---

**Sonic** is a local-first, 120 FPS native desktop coding harness built for **speed**, **precision**, and **flow**. One shared Rust harness core powers a **unified native GPU desktop app** built on `anomalyco/rune` (Windows 11, Debian, Fedora, NixOS), a scriptable **`sonic` CLI**, and an optional zero-dependency **CUDA C++20/23 local LLM engine**.

No Electron bloat. No forced cloud login. No unsolicited telemetry.

---

## Three Architectural Pillars

### 1. Unified Native GPU Desktop App (`crates/sonic-desktop`)
- Built in Rust on **`anomalyco/rune`** (DirectX 12 / Vulkan / Wayland / X11) for **Windows 11, Debian Stable, Fedora Stable, and NixOS** — zero Electron, zero WebView, zero `.NET` runtime.
- **Exact `opencode-desktop` Aesthetic**: Calm layered obsidian workstation surfaces (`#0E0E10` / `#131316` / `#18181C` + `#26262C` 1px hairlines + restrained `#00D4FF` Sonic cyan), canvas-native assistant replies, understated `2px` guide-rail tool/reasoning rows, non-blocking inline Approval Dock, floating rounded composer with removable `@` context pills, effort/model/sub-agent/sandbox pickers, and a toggleable right context drawer.
- **Exact T3 Code Inbox Sidebar V2**: Flat task-oriented inbox with Pinned / Active / Snoozed / Settled buckets, unread cyan badge, multi-select bulk triage, reversible auto-settle (3 days inactivity or PR merge/close), snooze presets (`1h`, `Tomorrow 09:00`, `Next Mon 09:00`), `Ctrl+K` fuzzy command palette, and keyboard navigation (`j`/`k`, `/`, `N`, `S`, `U`).
- **Strictly Local-Only & Accessible**: Loopback-enforced `127.0.0.1` daemon bridge (`sonic-agentd :11436` + optional `sonic-server :11435`), WCAG AA/AAA Dark/Light/High-Contrast themes, EN/AR RTL layout mirroring, `--headless-check`, and `--screenshot <png>`.

### 2. Shared Rust Harness Core (`crates/`)
- **`SKILL.md` & `skills.sh` Native Parity (`crates/sonic-agent`)**: Full `agentskills.io` parser/validator, canonical `.sonic/skills/` + `~/.sonic/skills/` plus interop across `.agents`, `.claude`, `.cursor`, `.github`, `.gemini`, `copilot`, and `opencode`, SHA-256 `skills-lock.json` (`--frozen-lockfile`), Pre-Install Trust Report, and native `npx skills` CLI parity.
- **15 Built-in Named Sub-Agents & Swarm Engine (`crates/sonic-agent`)**: `Scout`, `Planner`, `Implementer`, `Refactorer`, `Debugger`, `Tester`, `Reviewer`, `SecurityAuditor`, `BuildFixer`, `DocsWriter`, `GitHand`, `Profiler`, `Upgrader`, `UiAgent`, and `Packager` with leader/worker & peer topologies, Debate Mode, Consensus voting, work-stealing queues, blackboard sync, and JSON checkpoints.
- **Managed Built-in LSP Engine (`crates/sonic-lsp`)**: JSON-RPC 2.0 stdio transport & auto-restarting supervisor across **20 language servers** (`clangd`, `rust-analyzer`, `gopls`, `pyright`, `typescript-language-server`, `csharp-ls`/OmniSharp, `jdtls`, `nixd`, `terraform-ls`, etc.) plus a zero-dependency fallback outline extractor covering 80+ extensions.
- **Parallel Code Checkers & Formatters (`crates/sonic-checkers`)**: **32 linters, formatters, and security scanners** (`clippy`, `rustfmt`, `clang-tidy`, `cppcheck`, `eslint`, `biome`, `ruff`, `mypy`, `go-vet`, `shellcheck`, `hadolint`, `semgrep`, `trivy`, `gitleaks`, etc.) with SARIF 2.1.0 parsing, SHA-256 content-hash caching, delta mode, baseline expiries, Fix-All preview, and `BuildFixerLoop`.
- **Per-Session Native Sandbox & Security (`crates/sonic-sandbox`)**: Four profiles (`Strict`, `Standard`, `Relaxed`, `Custom`), Win32 AppContainer + Job Objects + optional Windows Sandbox (`.wsb`)/Hyper-V + DPAPI vault on Windows 11, Linux `bwrap` namespaces + cgroups v2 + seccomp-bpf + Secret Service vault, WSL 2 path bridge, Copy-on-Write overlay workspace (`diff`/`discard`/`promote`), prompt-injection screening, secret redaction, and a **SHA-256 hash-chained audit log** (`verify_chain`).
- **Multi-Provider Router & Extensibility (`crates/sonic-agent`, `crates/sonic-ext`, `crates/sonic-agentd`, `crates/sonic-cli`)**: 13+ providers (Sonic Local CUDA, Anthropic, OpenAI, Gemini, xAI Grok, Mistral, DeepSeek, OpenRouter, GitHub Models, Ollama, LM Studio, `llama.cpp`, vLLM, custom OpenAI-compatible) with USD pricing, automatic failover, SQLite WAL `inbox.db`, Hermes layered memory (`MEMORY.md`/`USER.md` + FTS5/vector), MCP (`stdio` + Streamable HTTP/SSE), isolated git worktrees, TOML themes, Rhai scripting, and capability-gated `wasmtime` WASM plugins.

### 3. Built-in CUDA C++20/23 Local Inference Engine (`engine/`, Optional)
- Zero-dependency GGUF v2/v3 + Safetensors runtime targeting NVIDIA `sm_89` (CUDA 13.5+) with full **Gemma 4 E4B** support (`gemma4` PLE, 18 shared KV layers, proportional NeoX RoPE, `gemma4v` vision, `gemma4a` audio Conformer, `gemma4-assistant` 4-layer shared-KV MTP) alongside Llama, Qwen2/3, Mistral, and DeepSeek/MoE.
- Load-time repacked `SuperTileQ4K`/`SuperTileQ6K`, `105 TOPS` `sm_89` INT8 Tensor Core prefill + fused `sm_89` FlashAttention-2, `17.96 MiB` L2-resident MTP + `M=32` `SpecTrie` Hybrid lossless speculation, continuous batched multi-agent decode (`B=1..128`), pre-captured Vision/Audio CUDA Graphs, and unified 3-tier `GPU_ONLY`/`GPU_RAM`/`GPU_NVME`/`GPU_RAM_NVME` IOCP direct NVMe streaming.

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
# 1. Build & test Rust workspace including native Rune desktop app, CLI, and daemon
cargo test --workspace
cargo build --release -p sonic-desktop -p sonic-cli -p sonic-agentd

# 2. Optional: Build local CUDA C++20/23 inference engine (NVIDIA GPU hosts)
powershell -ExecutionPolicy Bypass -File scripts/build-engine.ps1
.\build\sonic_tests.exe

# 3. Launch Sonic (sonic-server + sonic-agentd + sonic-desktop)
powershell -ExecutionPolicy Bypass -File scripts/launch-sonic.ps1
```

### Debian Stable (`.deb`)

```bash
curl -LO https://github.com/mheci/sonic/releases/latest/download/sonic_0.1.0-1_amd64.deb
sudo apt-get update
sudo apt-get install -y ./sonic_0.1.0-1_amd64.deb

sonic --version
sonic doctor --json
sonic-desktop --headless-check
```

### Fedora Stable (`.rpm`)

```bash
curl -LO https://github.com/mheci/sonic/releases/latest/download/sonic-0.1.0-1.x86_64.rpm
sudo dnf install -y ./sonic-0.1.0-1.x86_64.rpm

sonic --version
sonic doctor --json
sonic-desktop --headless-check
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

Full methodology, 35-iteration engineering log (including negative experiments), and 14-case lossless greedy parity checks live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md).

| Workload (`C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat`) | Sonic CUDA (`sm_89` Round 3) | `llama-cpp-cuda` (`b13723`) | Gain |
|---|---:|---:|---:|
| `pp53` Short Prompt (`M=53`) | **2,215.2 tok/s** (`23.9 ms`) | — | **2.91x** vs Round 2 |
| `pp512` Prefill | **7,270.9 tok/s** | 5,146.4 tok/s | **+41.3%** (`7.82x` vs v0) |
| `pp2048` / `pp4096` Prefill | **8,073.1 / 8,007.0 tok/s** | 5,811.1 tok/s | **+38.9%** |
| `tg128` (`F16` KV, lossless) | **62.5–67.4 tok/s** | 56.86 tok/s | **+10–19%** |
| Pure `MTP-Tree` (`reasoning` / `coding`) | **286.2–300.5 / 259.2 tok/s** | 120.0 / 118.1 tok/s (`K=4`) | **2.50x** (100% exact) |
| Lossless `SpecTrie` Hybrid (`code-edit` / `long-summ`) | **491.5–561.8 / 561.4–570.6 tok/s** | — | **4.7x–10.0x** (100% exact) |
| Continuous Batched Multi-Agent (`B=32 / 64 / 128`) | **1,153 / 1,783 / 2,061.4 agg tok/s** | — | **35.5x** vs `llama.cpp` (`seq0` exact) |
| Vision Encode (`gemma4v`, 224px PNG) | **2.0–2.4 ms** | 298.0 ms | **124x–150x faster** |
| Audio Encode (`gemma4a`, 2.0s WAV) | **2.0–2.3 ms** | 452.0 ms | **196x–228x faster** |
| Cold Load (`GPU_NVME`) / KV Restore (`225 MiB`) | **819 ms / 40.6 ms** (`5.54 GB/s`) | — | **3.24x / 3.8x faster** |
| Rust Harness `sonic bench` (end-to-end) | **105.1 ms** | — | **5.01x** vs pre-Round 3 |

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
