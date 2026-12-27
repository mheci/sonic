# Sonic

From-scratch CUDA C++20/23 local LLM inference engine paired with a native GPU-rendered Rust desktop studio built on [`anomalyco/rune`](https://github.com/anomalyco/rune).

## Highlights

- **CUDA C++ Inference Engine (`engine/`)**: Zero-dependency GGUF v2/v3 + Safetensors runtime targeting NVIDIA `sm_89` (CUDA 13.5+) with full Gemma 4 E4B support (`gemma4` PLE, shared KV layers, proportional NeoX RoPE, `gemma4v` vision, `gemma4a` audio Conformer, `gemma4-assistant` 4-layer shared-KV MTP) alongside Llama, Qwen2/3, Mistral, and DeepSeek/MoE.
- **Unified 3-Tier Memory & PureLRU Paged KV**: Supports `AUTO`, `GPU_ONLY`, `GPU_RAM`, `GPU_NVME`, and `GPU_RAM_NVME` modes with `QD=8`/`QD=16` 4 KiB-aligned direct NVMe streaming (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` on Windows 11, `O_DIRECT`/`pread` on Linux), `F16` / `FP8_E4M3` / `Q8_0` paged KV cache, and NVMe prefix KV persistence.
- **Dedicated Daemon & APIs**: `sonic-server` exposes binary Named Pipe / Unix socket IPC (`\\.\pipe\sonic-ipc`) plus OpenAI (`/v1/chat/completions`, `/v1/models`, `/v1/embeddings`), Anthropic (`/v1/messages`), and `/sonic/v1/*` telemetry/control endpoints.
- **Native Rune Desktop Studio (`crates/sonic-app`)**: 10 workspace views (Chat & Local Coding Agent, Git Worktrees & Split Diff, Visual Context Manager, Hermes Layered Memory, `SKILL.md` Manager + Skill Distillation, MCP & OS Sandbox/Rules, Cron Automations, 60 Hz Engine Telemetry, A/B Benchmark Arena, and Plugins & Malleable UI Studio).
- **3-Layer Runtime Extensibility (`crates/sonic-ext`)**: Hot-reloading TOML themes/layouts + 16-node declarative Rune UI DSL + 11 `ui.*` agent control tools, sandboxed embedded Rhai scripting, and capability-gated `wasmtime` WASM plugins.
- **First-Party OS Sandbox (`crates/sonic-sandbox`)**: Windows 11 Win32 Job Object + Linux isolation, canonicalized path-jailed file operations, ripgrep/glob search, and TOML/Markdown rule sets.

## Verified RTX 4060 8 GB Benchmarks (`Huihui-gemma-4-E4B-it-qat`)

Full methodology, iteration history, and greedy reference parity live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`docs/OPTIMIZATION_LOG.md`](docs/OPTIMIZATION_LOG.md).

| Workload | Sonic CUDA (`sm_89`) | `llama-cpp-cuda` (`b13723`) | Delta |
|---|---:|---:|---:|
| `tg128` (`F16` KV) | **58.62 tok/s** | 56.86 tok/s | +3.1% |
| `tg128` (`FP8_E4M3` vs `q8_0` KV) | **59.46 tok/s** | 48.59 tok/s | +22.4% |
| `tg@2048` Context Scaling | **57.72 tok/s** | 50.05 tok/s | +15.3% |
| `pp2048` Prefill | **5,848.3 tok/s** | 5,811.1 (`4,959.2` PLE-CPU) | +0.6% / +17.9% |
| `MTP K=4` Mean / Peak (`reasoning`) | **134.0 / 141.57 tok/s** | 116.0 / 119.99 tok/s | +15.5% / +18.0% |
| Vision Encode (`gemma4v`, 224px PNG) | **38.6 ms** | 298.0 ms | 7.7x faster |
| Audio Encode (`gemma4a`, 2s WAV) | **20.1 ms** | 452.0 ms | 22.5x faster |
| `GPU_RAM_NVME` (`0 MiB` RAM) | **56.08 tok/s** (`2.96 GB/s` NVMe) | — | Zero RAM footprint |

## Build & Run

```powershell
# 1. Build CUDA C++ engine (sonic-server, sonic-cli, sonic-bench, sonic_tests)
powershell -ExecutionPolicy Bypass -File scripts/build-engine.ps1
.\build\sonic_tests.exe

# 2. Run headless Rust tests & launch Rune desktop app
cargo test --workspace
cargo run -p sonic-app

# 3. Run reproducible Sonic vs llama-cpp-cuda benchmarks
powershell -ExecutionPolicy Bypass -File scripts/run-benchmarks.ps1 -Target both
```
