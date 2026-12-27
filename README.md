# Sonic

From-scratch CUDA C++20/23 local LLM inference engine paired with a native 120 FPS Windows 11 **WinUI 3** desktop studio (`SonicStudio.WinUI`) and Rust local agent daemon (`sonic-agentd`).

## Highlights

- **CUDA C++20/23 Inference Engine (`engine/`)**: Zero-dependency GGUF v2/v3 + Safetensors runtime targeting NVIDIA `sm_89` (CUDA 13.5+) with full Gemma 4 E4B support (`gemma4` PLE, 18 shared KV layers, proportional NeoX RoPE, `gemma4v` vision, `gemma4a` audio Conformer, `gemma4-assistant` 4-layer shared-KV MTP) alongside Llama, Qwen2/3, Mistral, and DeepSeek/MoE.
- **Load-Time Repacked `SuperTileQ4K`/`SuperTileQ6K` + `sm_89` FP8 Tensor Cores + Deep EAGLE-2 Tree & Hybrid Speculation**: Single-stream 64B-aligned MMA super-tiles, `cublasLtMatmul` FP8 E4M3 prefill, fused zero-logits-write greedy argmax LM head, 10.9 MiB L2-pinned FP8 assistant, `16k10` confidence-allocated EAGLE-2 tree (`M=16`), O(1) lossless suffix+tree hybrid speculation, and continuous batched multi-agent decode (`B=1..16`).
- **Unified 3-Tier Memory & PureLRU Paged KV**: `AUTO`, `GPU_ONLY`, `GPU_RAM`, `GPU_NVME`, and `GPU_RAM_NVME` modes with `QD=8`/`QD=16` 4 KiB-aligned direct NVMe streaming (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` on Windows 11, `O_DIRECT`/`pread` on Linux), `F16` / `FP8_E4M3` / `Q8_0` paged KV cache, and NVMe prefix KV persistence.
- **Native Windows 11 WinUI 3 Studio (`gui/SonicStudio.WinUI`)**: `.NET 10` + `Microsoft.WindowsAppSDK 1.8` unpackaged self-contained app with `MicaBackdrop`, 60 Hz `TokenStreamCoalescer`, DirectComposition sparklines, and 11 studio views:
  - **4-Source Model Browser & Resumable Multi-Connection Downloader**: live search, quant/file picker, RTX 4060 8 GB VRAM fit estimator, SHA-256 verification, BitTorrent v2 magnets, and one-click load across **Hugging Face** (`huggingface.co`), **OpenFace** (`openface.co`), **PirateFace** (`pirateface.co`), **HuggingBay** (`huggingbay.xyz`), and local disk (`mmproj`/`mtp` auto-discovery).
  - **Full Agentic Workbench**: Streaming Chat & Coding Agent (vision + WAV audio), Git Worktrees & Virtualized Split Diff, 8-Bucket Visual Context Manager, Hermes Layered Memory (`MEMORY.md`/`USER.md` + SQLite FTS5/vector recall), `SKILL.md` Manager + Skill Distillation, MCP (`stdio` + Streamable HTTP/SSE) & Win11/Linux Sandbox Rules, Cron Automations, 60 Hz Engine Telemetry, Live A/B Benchmark Arena, and Malleable UI Studio (TOML themes, 16-node WinUI DSL renderer, Rhai, `wasmtime` WASM plugins, 11 `ui.*` agent control tools).
- **Local Rust Backend Daemon (`crates/sonic-agentd`)**: Powers worktrees, Hermes memory, context DAG, skills, MCP, Win32 Job Object / Linux sandbox, 3-layer extensibility, and 4-source catalog/downloads over `http://127.0.0.1:11436`.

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

## Build & Launch

```powershell
# 1. Build CUDA C++ engine & run GPU unit tests
powershell -ExecutionPolicy Bypass -File scripts/build-engine.ps1
.\build\sonic_tests.exe

# 2. Build & test Rust agent daemon + core crates
cargo test --workspace
cargo build --release -p sonic-agentd

# 3. Build & test native Windows 11 WinUI 3 Studio
powershell -ExecutionPolicy Bypass -File scripts/build-gui.ps1 -Configuration Release
dotnet test gui/SonicStudio.WinUI/SonicStudio.Tests/SonicStudio.Tests.csproj

# 4. Launch Sonic (sonic-server + sonic-agentd + WinUI 3 Sonic Studio)
powershell -ExecutionPolicy Bypass -File scripts/launch-sonic.ps1
```
