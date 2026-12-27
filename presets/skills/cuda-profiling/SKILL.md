---
name: cuda-profiling
description: Profile and tune Sonic CUDA kernels, quantized GEMV/GEMM throughput, KV paging, and 3-tier VRAM/RAM/NVMe DMA overlap on Ada Lovelace GPUs.
version: 1.0.0
tags:
  - cuda
  - performance
  - benchmark
  - gemma4
---

# CUDA & 3-Tier Inference Profiling

Diagnose and optimize prefill (`pp`) and decode (`tg`) throughput on consumer NVIDIA GPUs (reference target: RTX 4060 8 GB `sm_89`).

## Workflow

1. Capture a clean baseline with `sonic-bench` across `pp512`, `pp2048`, and `tg128`, recording peak VRAM, effective memory bandwidth (GB/s), and CUDA Graph hit rate.
2. Determine whether the bottleneck is memory-bandwidth bound or compute/launch bound:
   - Compare decode GB/s against theoretical GDDR6 peak bandwidth (`272 GB/s` on RTX 4060).
   - Inspect kernel launch gaps and host synchronizations (`cudaStreamSynchronize` / `cudaMemcpy` on the default stream).
3. Check quantized kernel invariants (`Q4_K`, `Q6_K`, `Q8_0`, `FP8_E4M3`):
   - Verify 128-bit coalesced `uint4` loads across warp lanes and warp-level reductions (`__shfl_down_sync`).
   - Confirm CUDA Graph capture remains valid across decode steps with GPU-side PureLRU KV page tables.
4. Check 3-tier memory (`GPU_RAM`, `GPU_NVME`, `GPU_RAM_NVME`):
   - Ensure 4 KiB page-aligned direct NVMe reads (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` / `O_DIRECT`) land in pinned staging rings and copy asynchronously on `dma_stream` overlapped with `compute_stream`.
5. Re-run `sonic-bench` and greedy numerical equivalence checks after every kernel edit to prove zero accuracy regression.
