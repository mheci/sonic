# Sonic Optimization Log

Tracking every architectural, kernel, memory-tier, CUDA Graph, multimodal, MTP, and I/O optimization with reproducible measurements against `llama-cpp-cuda` on the reference rig.

## Reference Hardware & Model
- **GPU**: NVIDIA GeForce RTX 4060 (8188 MiB VRAM, Ada Lovelace `sm_89`, 24 SMs, 272 GB/s memory bandwidth, Driver 621.47, CUDA 13.5.79)
- **CPU**: AMD Ryzen 7 5700G (8C/16T)
- **RAM**: 32 GB DDR4
- **NVMe Model Directory**: `C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat`
  - Main: `Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf` (5,302,272,352 bytes; 42L, 2560d, PLE 256d, 18 shared KV layers)
  - MMProj: `mmproj-model-bf16.gguf` (991,552,000 bytes; `gemma4v` vision + `gemma4a` audio)
  - MTP: `mtp-ggml-model-bf16.gguf` (171,784,672 bytes; `gemma4-assistant` 4L shared-KV drafter)

## Theoretical Roofline Bounds (RTX 4060 `sm_89`)
- Peak VRAM bandwidth: **272 GB/s** (8-bit memory bus, 17 Gbps GDDR6).
- Active per-token decode weight footprint for Gemma 4 E4B Q4_K/Q6_K (excluding `per_layer_token_embd` table lookup of ~2.3 GB which only reads 1 row = ~11 KB/token, and excluding tied `token_embd` lookup):
  - Attention + FFN + PLE gates across 42 layers ≈ **2.35 GB** + LM head (`2560 x 262144` Q6_K ≈ **550 MB**) ≈ **2.90 GB/token**!
  - Memory-bandwidth roofline for `batch=1` decode (without MTP): `272 / 2.90 ≈ 93.8 tok/s` (actual ~75–85% bus efficiency = **70–80 tok/s** pure single-token decode!).
  - With **Gemma 4 MTP (K=4 draft, ~3.0–3.5 avg accepted tokens/verify)** where verifying 5 tokens amortizes the 2.9 GB weight read across ~3.5 accepted tokens: effective decode ceiling jumps to **180–260+ tok/s**!
  - Prefill optimization: pruning non-output tokens before layer 24 skips 18/42 layers (**42.9% FLOP reduction**) for prompt processing!

## Iteration History

| Iter | Date | Component | Change | pp512 (tok/s) | tg128 (tok/s) | tg128+MTP (tok/s) | VRAM (MiB) | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| 0 | 2026-12-27 | Baseline | `llama-cpp-cuda` (`b13723`, `a08d6ab72`, CUDA 13.5) | 5,146.4 | 56.9 | 116.0 (peak 120.0) | 3,549 (`CUDA0` self 2,991) | `pp2048`=5,811.1, `tg256`=57.0, MTP `K=4` acc=67.2% (`242/360`), Vision enc=298 ms, Audio enc=452 ms |
| 1 | 2026-12-27 | Sonic v0 | Initial verified Gemma 4 E4B CUDA engine | TBD | TBD | TBD | TBD | Exact output match verified first |

---

## Iteration 0 — `llama-cpp-cuda` (`b13723`, CUDA 13.5) Baseline Profiling Notes

- **Memory Placement**: `per_layer_token_embd.weight` (`[10752, 262144]` `Q6_K` = `2,205.00 MiB`, 43.6% of the 5.06 GiB GGUF) is kept in host RAM while all 42 transformer layers + output layer (`2,836.57 MiB`) reside in RTX 4060 GDDR6 (`CUDA0 self = 2,991 MiB` w/ `72 MiB` KV + `83 MiB` compute; `+3,549 MiB` process `nvidia-smi` delta).
- **Single-Token Decode Bus Utilization**: `tg128 = 56.86 ± 2.10 tok/s`, `tg256 = 56.99 ± 0.64 tok/s` (`~169.8 GB/s` effective weight read = **62.4%** of `272 GB/s` GDDR6 peak), leaving clear headroom for CUDA Graph decode capture + fused `Q4_K`/`Q6_K` GEMV + async pinned PLE row DMA.
- **Load Modes**: Unbuffered Direct I/O (`-lm dio`) and `--no-mmap` (`-lm none`) avoid Windows `mmap` soft-fault jitter on CPU PLE row gathers, lifting PLE-CPU `tg128` from `49.93` (`mmap`) to `53.88 tok/s` (`dio`) and saving `184.5 MiB` Working Set RAM.
- **Context & KV Scaling**: Thanks to 35 SWA (`w=512`) + 7 Global + 18 shared-KV layers, `f16` KV decode stays flat from `d=0` (`50.25 tok/s`) to `d=4096` (`49.97 tok/s`), whereas `q8_0` KV (`48.59` at `d=0`, `45.03 tok/s` at `d=4096`) pays ~10–14% software dequantization overhead.
- **MTP Speculative Decoding (`--spec-type draft-mtp --spec-draft-n-max 4`)**: `mtp-ggml-model-bf16.gguf` (`163.8 MiB`) achieves **67.22% aggregate draft acceptance** (`242/360`; `72.31%` math reasoning, `68.75%` factual, `64.02%` C++20 coding; `76.88%` at `K=3`) and **112.3 – 120.0 tok/s** effective greedy decode (**2.04x – 2.11x** over `llama-bench tg128`, **2.72x – 2.85x** over non-MTP `llama-server`) with **100% character-identical greedy outputs**.
- **Multimodal (`mmproj-model-bf16.gguf`)**: Vision `gemma4v` (`224x224` PNG) encodes in **298 ms** (`49.3 tok/s` decode, 100% accurate shape/color identification); Audio `gemma4a` (`2.0 s` 16 kHz WAV) encodes in **452 ms** (`54.7 tok/s` decode). Note: `llama-mtmd-cli` requires `--jinja` for Gemma 4.
