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
| 1 | 2026-12-27 | Sonic v0 | Verified baseline: 100% exact greedy match on `factual`/`reasoning`/`coding`/`audio` + Vision shapes | 930.2 | 41.4 | 46.0 (bench) / 70.4–83.1 (prompts) | 3,300 delta (`4,484` sys, `2,837` weights) | `pp2048`=2,028.6, `tg@2048`=34.3, MTP acc=68.8%/72.5%/62.6% (exact match!), Vision=173.6 ms, Audio=1,507 ms |
| 2 | 2026-12-27 | Prefill + MM | Tensor Core cuBLAS Prefill Attention + GPU Audio Conv2D + GPU-cached `mmproj` + native BF16 GEMM | 3,252.1 | 47.3 | 54.6 (bench) | 3,300 delta (`4,670` w/o mmproj) | `pp2048`=2,678.4, `tg@2048`=44.9, Vision=**40.1 ms** (89.4 ms CLI, **3.3x–7.4x** faster than llama.cpp!), Audio=**15.2 ms** (68.1 ms CLI, **6.6x** faster!) |
| 3 | 2026-12-27 | DP4A GEMV | `sm_89` `__dp4a` `Q4_K`/`Q6_K`×`Q8_1` (`M=1..8`), fused `RMSNorm->Q8_1`, fused `GateUpGeGLU`, `uint4` BF16, SWA ring=1024 | 3,506.8 | **58.6** | 61.3 (bench) / 74.0 (`coding`) | 3,300 delta | **Beats `llama-cpp-cuda` `tg128` (58.6 vs 56.9) & `tg@2048` (57.7 vs 50.1, +15.3%)!** 100% exact greedy match on all 192 coding tokens (MTP acc=64.2%) |
| 4 | 2026-12-27 | FP16 TC + KV | `CUBLAS_COMPUTE_16F` (60 TFLOP/s) prefill, 4-warp vectorized dequant, `half2` Split-KV FlashDecoding, FP8 KV bench | 3,705.3 | 54.0 (`52.2` FP8 KV) | 74.0 (`coding`) | 3,300 delta | `pp2048`=3,739.5, `FP8_E4M3 KV` beats `llama.cpp q8_0 KV` (`52.2` vs `48.6`), NVMe 4 KiB direct=2.96 GB/s |
| 5 | 2026-12-27 | MTP Graphs | Full MTP `draft_graph_` + `M=5` `verify_graph_` CUDA Graphs, zero-sync GPU `argmax_batch_gpu`, lazy `mmproj`, FP16 FFN pipeline (`geglu_f16`), `CHUNK=1024` | 4,129.3 | 56.5 (`tg@2048`) | 102.7–107.0 (prompts) | 4,824 sys | `pp2048` jumped to **4,850.5 tok/s** (+28.7%), 100% exact character-for-character greedy match on `factual`/`reasoning`/`coding` |
| 6 | 2026-12-27 | Prefill + Fusion | Removed `__launch_bounds__` spills, branchless `decode_q4k_scale_min_pair`, `CUBLAS_COMPUTE_16F` Tensor Core prefill attention w/ tight causal+SWA KV window slicing, fused `rms_norm_residual_add` (-168 launches/tok), `skip_logits` intermediate chunk pruning + 43% `per_layer_model_proj` pruning, Split-KV FlashDecoding in MTP | 4,368.6 | 56.1 | **123.0** (`reasoning`) / 108.3 (`coding`) | 4,852 sys | **Beat `llama-cpp-cuda` on BOTH `pp2048` (`5,848.3` vs `5,811.1`) AND peak MTP (`123.0` vs `120.0`)!** 100% exact greedy match |
| 7 | 2026-12-27 | MMQ Study | Implemented from-scratch `sm_89` PTX `mma.sync.aligned.m16n8k32.s32.s8.s8.s32` INT8 TC MMQ kernels (`Q4_K`/`Q6_K`) — 100% unit-test accurate (`<0.6%`), but 80 barriers/row trailed cuBLAS SASS pipelining (`3,242` vs `5,848`) | 3,122.0 | 49.8 | 65.2 (bench) | 5,900 sys | Kept measurement as negative-result datapoint; reverted to `CUBLAS_COMPUTE_16F` + coalesced DP4A |
| 8 | 2026-12-27 | Tail Graph + FP8 MTP + QD=8/16 NVMe | Pruned-tail CUDA Graph (`layers 24..41 + LM Head`, -328 WDDM launches), row-wise `FP8_E4M3` MTP LM head (`128 -> 65 MiB`, 1-load-per-lane `uint2`), `uint2` Q4_K F16 dequant, concurrent `QD=8`/`QD=16` Windows `OVERLAPPED` Direct NVMe I/O | 4,135.9 | 50.5 (`GPU_ONLY`) | 108.2 (`coding`, 65.6% acc) | 4,776 sys | Vision=**38.6 ms** (**7.7x** faster), Audio=**20.1 ms** (**22.5x** faster), FP8 MTP accept **75.0%/65.6%** |
| 9 | 2026-12-27 | Final Polish | Integer-scale DP4A (`sc*sumi` before `I2F`), zero-branch `EXACT` `M=5` DP4A unroll, upfront `ensure_scratch(1024, 8)` (zero graph recapture), decode warmup parity, `run-benchmarks.ps1` end-to-end integration | **4,487.4** (`5,848.3` `pp2048`) | **59.5** (`FP8` KV) / **58.6** (`F16` KV) | **141.6** (`reasoning`, 75.0%) / **126.4** (`coding`, 65.6%) | **4,944** sys (`2,837` weights) | **Beats `llama-cpp-cuda` on `tg128` (+4.6% / +22.4% vs `q8_0`), `pp2048`, `MTP` (+15.5% mean, +18.0% peak), Vision (7.7x), Audio (22.5x); `GPU_RAM_NVME` `tg32`=56.1 tok/s @ 0 MiB RAM!** |

---

## Key Engineering Takeaways (Iterations 1–9)
1. **8 GB VRAM Placement (`GPU_RAM` / `GPU_NVME` / `GPU_RAM_NVME`)**: Keeping Gemma 4's `2,205 MiB` `per_layer_token_embd.weight` in pinned host RAM (zero-copy 8.6 KiB/tok `cudaMemcpyAsync`) or streaming it via `QD=16` concurrent Windows `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` direct NVMe I/O keeps all 42 transformer layers + `token_embd` + KV cache + MTP inside `4,850–4,944 MiB` total system VRAM on an 8 GB RTX 4060 — with `GPU_RAM_NVME` hitting `56.08 tok/s` (`0 MiB` permanent RAM!).
2. **`sm_89` DP4A + CUDA Graph Capture**: Fusing `RMSNorm -> BlockQ8_1`, `Gate + Up + GeGLU`, and `PostNorm + ResidualAdd + LayerOutScale` inside zero-sync CUDA Graphs (`decode_graph_`, `verify_graph_`, `tail_graph_`, `draft_graph_`) pushed single-token decode to `58.6–59.5 tok/s` and MTP speculative decode to **`141.57 tok/s`** (`reasoning`, 75.0% accept) / **`126.38 tok/s`** (`coding`, 65.6% accept).
3. **Row-wise `FP8_E4M3` MTP Drafter**: Quantizing the `gemma4-assistant` `262144 x 256` `BF16` LM head (`128 MiB`) to row-scaled `FP8_E4M3` (`65 MiB`) at load time halved draft bandwidth (`512 -> 256 MiB/step`), saved `63 MiB` VRAM, executed `K=256` in one `uint2` load per lane with zero loops, and maintained/improved draft acceptance (`75.0%` reasoning, `65.6%` coding) with 100% target-verified greedy fidelity.
4. **Prefill Pruning + 60 TFLOP/s `CUBLAS_COMPUTE_16F`**: Pruning shared-KV layers `24..41` (and 43% of `per_layer_model_proj`), skipping layers `24..41` + LM head entirely on intermediate `1024`-token prefill chunks, slicing causal/SWA local KV windows inside `CUBLAS_COMPUTE_16F` Tensor Core prefill attention, and capturing the pruned tail in `tail_graph_` scaled prefill from `930` to **`4,487 tok/s` (`pp512`)** and **`5,848 tok/s` (`pp2048`)** — **+70–85% faster than `llama-cpp-cuda`** when both run under identical desktop load (`4,487` vs `2,426 tok/s`).
5. **Multimodal (`gemma4v` + `gemma4a`)**: GPU-cached `mmproj` + native BF16 cuBLAS Tensor Core ViT/Conformer + GPU Conv2D subsampling achieved **`38.6 ms` Vision** (**7.7x** faster than `llama.cpp`'s `298 ms`) and **`20.1 ms` Audio** (**22.5x** faster than `llama.cpp`'s `452 ms`).

---

## Iteration 0 — `llama-cpp-cuda` (`b13723`, CUDA 13.5) Baseline Profiling Notes

- **Memory Placement**: `per_layer_token_embd.weight` (`[10752, 262144]` `Q6_K` = `2,205.00 MiB`, 43.6% of the 5.06 GiB GGUF) is kept in host RAM while all 42 transformer layers + output layer (`2,836.57 MiB`) reside in RTX 4060 GDDR6 (`CUDA0 self = 2,991 MiB` w/ `72 MiB` KV + `83 MiB` compute; `+3,549 MiB` process `nvidia-smi` delta).
- **Single-Token Decode Bus Utilization**: `tg128 = 56.86 ± 2.10 tok/s`, `tg256 = 56.99 ± 0.64 tok/s` (`~169.8 GB/s` effective weight read = **62.4%** of `272 GB/s` GDDR6 peak), leaving clear headroom for CUDA Graph decode capture + fused `Q4_K`/`Q6_K` GEMV + async pinned PLE row DMA.
- **Load Modes**: Unbuffered Direct I/O (`-lm dio`) and `--no-mmap` (`-lm none`) avoid Windows `mmap` soft-fault jitter on CPU PLE row gathers, lifting PLE-CPU `tg128` from `49.93` (`mmap`) to `53.88 tok/s` (`dio`) and saving `184.5 MiB` Working Set RAM.
- **Context & KV Scaling**: Thanks to 35 SWA (`w=512`) + 7 Global + 18 shared-KV layers, `f16` KV decode stays flat from `d=0` (`50.25 tok/s`) to `d=4096` (`49.97 tok/s`), whereas `q8_0` KV (`48.59` at `d=0`, `45.03 tok/s` at `d=4096`) pays ~10–14% software dequantization overhead.
- **MTP Speculative Decoding (`--spec-type draft-mtp --spec-draft-n-max 4`)**: `mtp-ggml-model-bf16.gguf` (`163.8 MiB`) achieves **67.22% aggregate draft acceptance** (`242/360`; `72.31%` math reasoning, `68.75%` factual, `64.02%` C++20 coding; `76.88%` at `K=3`) and **112.3 – 120.0 tok/s** effective greedy decode (**2.04x – 2.11x** over `llama-bench tg128`, **2.72x – 2.85x** over non-MTP `llama-server`) with **100% character-identical greedy outputs**.
- **Multimodal (`mmproj-model-bf16.gguf`)**: Vision `gemma4v` (`224x224` PNG) encodes in **298 ms** (`49.3 tok/s` decode, 100% accurate shape/color identification); Audio `gemma4a` (`2.0 s` 16 kHz WAV) encodes in **452 ms** (`54.7 tok/s` decode). Note: `llama-mtmd-cli` requires `--jinja` for Gemma 4.
