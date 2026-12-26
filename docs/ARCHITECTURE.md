# Sonic — Architecture & Specification

Sonic is a from-scratch CUDA C++20/23 LLM inference engine paired with a native GPU-rendered Rust desktop application built on `anomalyco/rune`, targeting zero-waste maximum throughput on consumer NVIDIA GPUs (reference rig: RTX 4060 8 GB `sm_89`, CUDA 13.5, Ryzen 7 5700G, 32 GB RAM, NVMe SSD) and full local agentic workflows inspired by Hermes Agent, Codex, and Antigravity.

## 1. Repository Layout

- `engine/` — Pure C++20/CUDA20 inference core (`libsonic`), server (`sonic-server`), CLI (`sonic-cli`), benchmark suite (`sonic-bench`), and CUDA unit tests (`sonic_tests`).
- `crates/sonic-protocol` — Shared Rust protocol types for binary IPC, OpenAI/Anthropic HTTP APIs, telemetry, and UI control commands.
- `crates/sonic-sandbox` — First-party OS-agnostic (Windows 11 + Linux) sandboxing, rule sets, path-jailed file operations, ripgrep/glob search, and PTY command execution.
- `crates/sonic-agent` — Agentic runtime: git worktree manager, Hermes-style layered memory (`MEMORY.md` / `USER.md` + SQLite FTS5 + semantic vector hybrid), visual context manager (token breakdown, pinning, branching, compaction, checkpoints), `SKILL.md` manager + skill distillation, full MCP client (stdio + Streamable HTTP/SSE), multi-agent parallel worktree orchestrator, and local cron scheduler.
- `crates/sonic-ext` — 3-layer runtime extensibility: hot-reload TOML themes/skins/layouts + declarative Rune UI DSL + first-class `ui.*` agent control tools, embedded Rhai scripting engine, and capability-gated `wasmtime` WASM plugin runtime.
- `crates/sonic-app` — Native GPU-rendered Rune desktop application (`anomalyco/rune` rev `fe9b5cfd5409a32d66958d3ecad4645197ae2c75`) with headless PNG rendering & element-tree inspection.
- `presets/` — Built-in themes, starter rule sets, starter skills, sample Rhai widgets, and sample WASM plugin.

## 2. Exact Gemma 4 E4B Mathematical Specification

Verified directly against the reference GGUFs in `C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat` and `llama.cpp` master as of 2026-12-27:

### 2.1 Main Backbone (`general.architecture = gemma4`)
- 42 layers, `n_embd = 2560`, `n_ff = 10240`, `n_head = 8`, `n_head_kv = 2`, `n_vocab = 262144`, `eps = 1e-6`.
- Hybrid Sliding Window / Global Attention (`sliding_window = 512`):
  - Layers `5, 11, 17, 23, 29, 35, 41` are Global (`is_swa = false`): `head_dim = 512`, `rope_dim = 512`, `freq_base = 1,000,000.0`, proportional RoPE divided by `rope_freqs.weight[0..255]` (`1.0` for indices `0..63`, `1e30` for `64..255`, i.e., NeoX half-split RoPE rotating first 128 dims).
  - All other 35 layers are SWA (`is_swa = true`): `head_dim = 256`, `rope_dim = 256`, `freq_base = 10,000.0`, NeoX half-split RoPE.
- Shared KV layers (`shared_kv_layers = 18`):
  - Layers `0..23` own their KV cache.
  - Layers `24..41` share KV cache with layer `22` (if SWA) or layer `23` (if Global) and have no `attn_k` / `attn_v` weights.
  - **Prefill Row Pruning Optimization**: Because layers `24..41` never write to KV cache, non-output prompt tokens are pruned before layer 24 (unless full-sequence hidden states are requested), cutting prefill FLOPs by ~40%.
- Input scaling: `inpL = tok_embd[tok] * sqrt(2560)` for text tokens; raw embeddings (vision/audio) are NOT scaled.
- Attention:
  - `scale = 1.0f` (NO `1/sqrt(d_head)`).
  - `Q = rope(rms_norm(Q, attn_q_norm))`
  - `K = rope(rms_norm(K, attn_k_norm))`
  - `V = rms_norm(V, weight=ones)` (parameter-free RMSNorm on V!).
  - `attn_out = inpL + rms_norm(wo(attn), attn_post_norm)`
- FFN (GeGLU):
  - `ffn_in = rms_norm(attn_out, ffn_norm)`
  - `ffn_mid = gelu_tanh(ffn_gate(ffn_in)) * ffn_up(ffn_in)`
  - `cur = attn_out + rms_norm(ffn_down(ffn_mid), ffn_post_norm)`
- Per-Layer Embeddings (PLE, `n_embd_per_layer = 256`):
  - Computed once from initial `inpL` + `per_layer_token_embd[tok]` (ID 0 for multimodal rows):
    - `ple_tok = per_layer_token_embd[tok] * (sqrt(256) / sqrt(2))`
    - `ple_proj = rms_norm(reshape(inpL @ per_layer_model_proj, [256, 42]), eps * 2560) * (per_layer_proj_norm / sqrt(2))`
    - `ple[il] = ple_proj[il] + ple_tok[il]`
  - Applied per layer: `pe_out = rms_norm(proj(gelu_tanh(inp_gate(cur)) * ple[il]), post_norm)` -> `cur = (cur + pe_out) * layer_output_scale[il]`.
- Final head:
  - `h_nextn = rms_norm(cur, output_norm)` (exposed to MTP assistant!)
  - `logits = 30.0f * tanhf((h_nextn @ token_embd^T) / 30.0f)` (tied output weights).

### 2.2 Multimodal Vision (`gemma4v`) & Audio (`gemma4a`) (`mmproj-model-bf16.gguf`)
- Vision: 16 ViT blocks (`d = 768`, `ffn = 3072`, `heads = 12`, `patch = 16`, `img = 224` or dynamic grid), input `2*x - 1`, 2D learned position lookup tables (`pos_x`, `pos_y`), 2D NeoX RoPE, QK-norm, `kq_scale = 1.0`, `Gemma4ClippableLinear` (optional `input_min/max` and `output_min/max`), 2D average pooler (`n_merge`), scale by `sqrt(768)`, RMSNorm + `mm.input_projection.weight` (`768 -> 2560`).
- Audio: 128-bin log-mel spectrogram -> 2x stride-2 Conv2D subsampling + LayerNorm + ReLU -> linear `a.pre_encode.out` (`1536 -> 1024`) -> 12 Conformer blocks (half-step FFN1 SiLU, chunked local self-attention with per-dim scale & sinusoidal RPE & softcap 50, depthwise conv GLU block, half-step FFN2 SiLU) -> `mm.a.input_projection.weight` (`1536/1024 -> 2560`).

### 2.3 Multi-Token Prediction (`gemma4-assistant`, `mtp-ggml-model-bf16.gguf`)
- 4 tiny layers (`d = 256`, `ffn = 2048`, `heads = 4`, pattern `[SWA, SWA, SWA, Global]`, `shared_kv_layers = 4`).
- Shares target model's KV cache from layer 22 (SWA) and layer 23 (Global).
- Input: `concat(target_tok_embd[tok] * sqrt(2560), h_nextn)` (`5120`) -> `nextn.pre_projection` (`5120 -> 256`).
- Output: `h_cur = rms_norm(cur, output_norm)` -> draft `logits = assistant.token_embd @ h_cur` AND recurrent `h_next = nextn.post_projection @ h_cur` (`256 -> 2560`) for next draft step `k+1`.
- Verification: Single batched forward pass of `[tok_0, draft_1, ..., draft_K]` through main model + speculative rejection sampling / greedy match, rewinding KV cache to accepted length.

### 2.4 Generic Transformer Support
- Unified model loader & execution graph for **GGUF v2/v3** and **Safetensors** (`config.json` + sharded `.safetensors`) supporting **Gemma 4**, **Llama 2/3**, **Qwen 2/2.5/3**, **Mistral**, and **DeepSeek / MoE** (SwiGLU/GeGLU, GQA, RoPE, RMSNorm, Top-K routed MoE with tiered expert streaming).

## 3. Unified 3-Tier Memory & KV Architecture (Surpassing Magnitude & MFlashKV)

Four explicit execution modes (plus `Auto` zero-waste planner):
1. `GPU_ONLY`: All weights + KV cache in VRAM.
2. `GPU_RAM`: Compute layers + active KV in VRAM; large sparse lookup tables (PLE `2.3 GB`) and warm experts/spilled KV in pinned host RAM (`cudaHostAlloc`) with overlapped async DMA on `dma_stream`.
3. `GPU_NVME`: Direct 4 KiB page-aligned NVMe streaming (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` on Windows 11; `O_DIRECT` + `pread`/`io_uring` on Linux) into pinned staging rings -> async GPU DMA, zero permanent RAM bloat.
4. `GPU_RAM_NVME`: Full 3-tier hierarchy (L1 VRAM -> L2 Pinned RAM LRU -> L3 4 KiB-aligned NVMe SSD) for both **model weights/experts** (lookahead `L+1`/`L+2` prefetch overlapped with compute) AND **4 KiB-aligned paged KV cache** (GPU-side PureLRU page table compatible with CUDA Graphs, FP16 / FP8-E4M3 / Q8_0 KV quantization, and cross-session NVMe prefix KV persistence).

## 4. IPC & Server Architecture

- `sonic-server` runs the CUDA engine in an isolated process so heavy GPU prefill or NVMe streaming never drops a frame in Rune's 120 FPS renderer.
- **Binary IPC Channel**: Windows Named Pipe (`\\.\pipe\sonic-ipc`) / Linux Unix socket (`/tmp/sonic-ipc.sock`) using length-prefixed binary frames (`magic = 0x534F4E43`, `u16 type`, `u32 len`, payload) for sub-millisecond token streaming and 60 Hz engine/GPU/KV/NVMe telemetry.
- **HTTP/SSE APIs** (default `127.0.0.1:11435`):
  - OpenAI-compatible: `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE, tool calls, vision/audio multimodal parts), `POST /v1/embeddings`.
  - Anthropic-compatible: `POST /v1/messages` (streaming SSE, tool use).
  - Native Sonic control: `GET /sonic/v1/telemetry`, `POST /sonic/v1/model/load`, `POST /sonic/v1/model/unload`, `POST /sonic/v1/bench`, `GET /sonic/v1/kv/stats`, `POST /sonic/v1/kv/save`, `POST /sonic/v1/kv/load`.
