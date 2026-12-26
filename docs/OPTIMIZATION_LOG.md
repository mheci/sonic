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
| 0 | 2026-12-27 | Baseline | `llama-cpp-cuda` (`b13723`, CUDA 13.5) baseline | TBD | TBD | TBD | TBD | Populated by `bench` worker |
| 1 | 2026-12-27 | Sonic v0 | Initial verified Gemma 4 E4B CUDA engine | TBD | TBD | TBD | TBD | Exact output match verified first |

---
*(Detailed per-iteration profiling notes appended below as optimizations land.)*
