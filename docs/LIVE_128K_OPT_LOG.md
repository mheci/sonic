# Sonic 128K Context Live Optimization Log (RTX 4060 `sm_89`)

- **Goal**: Maximize Gemma 4 E4B (`Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf` + `mtp-ggml-model-bf16.gguf`) throughput at **128K context (`--ctx 131072`)** toward **200 tok/s** with **zero functionality loss**, **thinking/reasoning OFF by default**, and **all 4 explicit offload tiers verified at 128K** on RTX 4060 (`sm_89`).
- **Start Time**: `2026-12-27 12:43 +02:00` | **Completed**: `2026-12-27 14:38 +02:00`
- **Hardware**: NVIDIA GeForce RTX 4060 (`8,188 MiB` VRAM, Ada Lovelace `sm_89`, 24 SMs, `272 GB/s` GDDR6), AMD Ryzen 7 5700G, 32 GB DDR4, PCIe Gen4 NVMe, CUDA 13.5, MSVC 19.44
- **Model Path**: `C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf`
- **MTP Drafter**: `C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\mtp-ggml-model-bf16.gguf`
- **Reasoning/Thinking**: **OFF by default** (`enable_thinking=false` across `tokenizer.cpp`, `server_http.cpp`, `sonic_server.cpp`, `sonic_cli.cpp`)

## Real-Time Pass Ledger (Pass 0 -> Pass 9b)

| Pass | Timestamp | Status | Optimization / Hypothesis | `ctx=128K` `d=0` (tok/s) | `ctx=128K` `d=32K` (tok/s) | `ctx=128K` `d=64K` (tok/s) | `ctx=128K` `d=120K` (tok/s) | Peak 128K Spec (tok/s) | VRAM (MiB) | Exact Parity / QA |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 0 (F16) | 12:54 | `DONE` | Baseline (`--ctx 131072`, F16 KV, `GPU_RAM`; WDDM spill at 8188 MiB, 16x unshared verify KV reads) | `tg 60.71` / `tree 279.96` | `tg 45.29` / `tree 39.64` (`37K`) | `tg 31.08` / `tree 22.23` (`79K`) | ~`tg 22` / `tree 14` | `22.23` (`@79K`) | `8188/8188` (`KV=2208`) | `sonic_tests` 100%, `exact=YES` |
| 0 (FP8) | 12:54 | `DONE` | Baseline (`--ctx 131072`, FP8 KV, `GPU_RAM`; scalar byte-by-byte prefill/decode fallback) | `tg 60.98` / `tree 208.41` | `>55s` scalar prefill | `>200s` scalar prefill | — | — | `7961/8188` (`KV=1242`) | `sonic_tests` 100%, thinking OFF |
| 1+2 (FP8) | 13:08 | `DONE` | Compact SWA ring (`2048` @ 128K) + **FP8 FA2 TC Prefill** + **Vectorized `uint4` 24-Split 4x-GQA M=1** + **24-Split MTP L2 Attn** | `tg 62.10` / `tree 240.68` | `tg 48.82` / `tree 35.76` (`pp 3067`) | `tg 40.82` / `tree 19.87` (`pp 1821`) | `tg 31.96` / `tree 12.27` (`pp 1084`) | `12.27` (`@120K`) | `7443/8188` (`KV=1197`) | `sonic_tests` 100%, `exact=YES` 16K..120K |
| 1+2 (Q4_0) | 13:08 | `DONE` | New **`KVCacheDType::Q4_0`** (`665 MiB` 128K KV) + Q4_0 FA2 TC Prefill + Vectorized `uint2` 24-Split GQA M=1 + MTP L2 | `tg 61.85` / `tree 239.13` | `tg 50.30` / `tree 35.24` (`pp 2996`) | `tg 44.39` / `tree 19.62` (`pp 1770`) | `tg 36.36` / `tree 12.39` (`pp 1053`) | `12.39` (`@120K`) | `5460/8188` (`KV=665`) | `sonic_tests` 100%, `exact=YES` 5/5 depths |
| 3 (FP8) | 13:20 | `DONE` | **Fused Shared-KV Multi-Query (`M=2..32`) GQA-4 Tensor Core Split-KV FlashDecoding** (`kernel_flash_verify_shared_kv_tc`, `SPLITS=24`, 0 extra VRAM) | `tg 66.95` / `hyb 226.01` | `tg 49.91` / `tree 116.88` (`+3.27x`) | `tg 42.26` / `tree 87.53` (`+4.41x`) | `tg 32.54` / `tree 64.97` (`+5.30x`) | `64.97` (`@120K`) | `7366/8188` (`KV=1197`) | `sonic_tests` 100%, `exact=YES` 32K..120K |
| 3 (Q4_0) | 13:16 | `DONE` | Shared-KV Multi-Query TC Split-KV Verify (`Q4_0`): 120K verify `~360 -> 56.4 ms` (`6.4x`); 64K NIAH `151.94 tok/s`, 120K NIAH `96.93 tok/s` | `tg 61.16` / `tree 223.06` | `tg 52.16` / `hyb 111.10` (`+3.15x`) | `tg 44.83` / `tree 151.94` | `tg 36.58` / `tree 96.93` | `96.93` (`@120K`) | `5460/8188` (`KV=665`) | `sonic_tests` 100%, `exact=YES`, `NIAH=PASS` @64K/120K |
| 4A (Q4_0) | 13:32 | `DONE` | **Zero-Spill 512T (`Q_ITERS=1`) D-Split `Q@K^T` (4x fewer MMAs) + Exact Sink-Bound V-Skip** (`REG:128 STACK:0` all 4 dtypes): verify `56.4 -> 40.0 ms` | — | — | `tg 46.53` / `tree 184.35` | `tg 37.69` / `tree 120.95` | `120.95` (`@120K`) | `5460/8188` (`KV=665`) | `sonic_tests` 100%, `exact=YES`, `NIAH=PASS` @64K/120K |
| 4B (ablation) | 13:36 | `REVERTED` | Sink(64)+Recent(2048) draft window cut draft `18.5 -> 1.91 ms` but dropped accept `7.50x -> 2.46x` (`57.71 tok/s`) -> reverted default to full-128K (`SONIC_MTP_DRAFT_CTX=0`) | — | — | — | `tree 57.71` (`2.46x`) | `57.71` (reverted) | `5460/8188` | Reverted for net tok/s regression |
| 5+6 (Q4_0) | 13:47 | `DONE` | **8-Warp `STACK:0` Full-128K MTP Draft w/ V-Skip (`18.5 -> 11.8 ms`)** + **Bank-Conflict-Free KV Loads** + **2-CTA/SM M=1** | — | — | `tg 46.52` / **`tree 201.81`** | `tg 38.13` / **`tree 138.09`** | **`201.81`** (`@64K`) / `138.09` (`@120K`) | `5460/8188` (`KV=665`) | `sonic_tests` 100%, `exact=YES`, `NIAH=PASS` @64K/120K |
| 7+8 (Q4_0) | 13:57 | `DONE` | **Marlin IEEE-FP16 Zero-`I2F` `Q4_0` Unpack** + **`K[next]` Register Prefetch `BC=16` `STACK:0` Verify** (`35.81 ms` @ 120K = **10.0x vs Pass 1+2**) + **36-Split FP32-Accum Marlin MTP Draft** (`11.1 ms`, `STACK:0`) | `tg 64.45` / `tree 263.53` | `tg 53.75` / `hyb 150.74` | `tg 46.45` / `tree 170.78` | `tg 38.35` / **`tree 188.27`** (`10.0x` accept) | **`188.27`** (`@120K`) | `5462/8188` (`KV=665`) | `sonic_tests` 100%, `NIAH=PASS` @64K/120K (FP16 `acc_o` caused Q4_0 drift on 5-depth -> fixed in Pass 9) |
| 7+8 (FP8) | 14:00 | `DONE` | Pass 7+8 5-depth `FP8_E4M3` sweep (`64 tok`): **+7.8x vs Pass 1+2 at 120K** (`12.27 -> 95.77 tok/s`) | `tg 64.69` / `tree 267.09` | `tg 53.80` / `tree 141.64` | `tg 45.76` / `tree 115.77` | `tg 37.23` / `tree 95.77` (`pp 1106.7`) | `95.77` (`@120K`) | `7364/8188` (`KV=1197`) | `sonic_tests` 100%, `exact=YES` 9/10 runs |
| 9+9b (Q4_0) | 14:24 | `DONE` | **Restored FULL FP32 `acc_o` (`REG:128 STACK:0`)** + **Exact FP32 Q4_0 scale multiply** + **Cached `ppage`/`slot` V-load** + **Bit-exact `STACK:0` M=1** + **128K Hybrid `M=16` cap (`45.6 -> 187.52 tok/s`, +4.1x!)** | `tg 64.79` / `tree 240.94` (`hyb 230.15`) | `tg 54.77` / `tree 108.02` (`pp 3272`) | `tg 47.66` / **`247.85`** (NIAH) | `tg 39.24` / **`tree 192.08`** (`hyb 187.52`, `pp 1138`) | **`290.59`** (`@16K`) / **`247.85`** (`@64K`) / **`192.08`** (`@120K`) | `5462/8188` (`KV=665`) | `sonic_tests` 100% (0 warnings, `STACK:0` everywhere), 4/4 tiers PASS, 8/8 thinking-OFF PASS |
| 9+9b (FP8) | 14:35 | `DONE` | Pass 9+9b `FP8_E4M3` (`STACK:0` FP32 `acc_o` + bit-exact `STACK:0` M=1 + 128K Hybrid `M=16` cap): **159.38 tok/s** @ 115K NIAH (`PASS`), **528.00 tok/s** code-edit | `tg 65.07` / `tree 244.65` (`hyb 528.00` edit) | `tg 54.18` / `tree 94.24` (`pp 3320`) | `tg 47.20` / `tree 76.20` (`pp 1992`) | `tg 38.38` / **`tree 159.38`** (`@115K` NIAH) | **`159.38`** (`@115K` NIAH PASS) | `7365/8188` (`KV=1197`) | `sonic_tests` 100% (0 warnings), 4/4 tiers PASS, 8/8 thinking-OFF PASS, 8/10 5-depth `exact=YES` |

## Task 1: Reasoning / Thinking OFF Verification (`scripts/bench_128k.py`)

Implemented across `engine/src/tokenizer.cpp`, `engine/src/server_http.cpp`, `engine/cli/sonic_server.cpp`, `engine/cli/sonic_cli.cpp`, and unit-tested in `engine/tests/test_engine.cu`. `enable_thinking` defaults `false` everywhere and supports explicit `"enable_thinking": false/true`, `"chat_template_kwargs.enable_thinking"`, Anthropic `"thinking": {"type": "disabled"|"enabled"}`, `"reasoning_effort"`, and CLI `--no-thinking`/`--thinking`.

| Surface | Case | Mode | Result | Leaked Tags | Decode (`Q4_0` / `FP8`, tok/s) |
|---|---|---|---|---|---:|
| `sonic-cli` | `math_algebra` | default-off | **PASS** | none | `64.11` / `64.15` |
| `sonic-cli` | `logic_deduction` | default-off | **PASS** | none | `63.48` / `62.90` |
| `sonic-cli` | `math_algebra` | `--no-thinking` | **PASS** | none | `64.32` / `64.32` |
| `sonic-cli` | `logic_deduction` | `--no-thinking` | **PASS** | none | `63.24` / `63.07` |
| `sonic-server` | `math_algebra` | default-off (omitted) | **PASS** | none | `64.56` / `64.45` |
| `sonic-server` | `logic_deduction` | default-off (omitted) | **PASS** | none | `64.42` / `64.68` |
| `sonic-server` | `math_algebra` | `enable_thinking=false` | **PASS** | none | `64.36` / `64.52` |
| `sonic-server` | `logic_deduction` | `enable_thinking=false` | **PASS** | none | `64.37` / `64.40` |

## Task 2: All 4 Explicit Offload Tiers at 128K Context (`--ctx 131072`)

All 4 tiers (`gpu_only`, `gpu_ram`, `gpu_nvme`, `gpu_ram_nvme`) load cleanly and decode at `--ctx 131072` on RTX 4060 (`8,188 MiB` VRAM) with BOTH `Q4_0` (`665 MiB` KV) and `FP8_E4M3` (`1,197 MiB` KV) — **8/8 PASS**!

| Tier | KV Dtype | Status | Load (ms) | Prefill (tok/s) | Decode (tok/s) | VRAM (MiB) | RAM (MiB) | NVMe Read (MiB) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `gpu_only` | `Q4_0` | **PASS** | 2,224 | 458.8 | 63.92 | 8,188 | 0 | 0 |
| `gpu_ram` | `Q4_0` | **PASS** | 2,167 | 520.4 | 64.47 | 5,386 | 2,205 | 0 |
| `gpu_nvme` | `Q4_0` | **PASS** | 1,532 | 492.4 | 63.85 | 5,386 | 0 | 0.84 |
| `gpu_ram_nvme` | `Q4_0` | **PASS** | 1,562 | 458.0 | 64.01 | 5,386 | 34 | 0.64 |
| `gpu_only` | `FP8_E4M3` | **PASS** | 2,406 | 507.3 | 64.26 | 8,188 | 0 | 0 |
| `gpu_ram` | `FP8_E4M3` | **PASS** | 2,213 | 496.3 | 64.30 | 7,303 | 2,205 | 0 |
| `gpu_nvme` | `FP8_E4M3` | **PASS** | 1,577 | 462.8 | 63.84 | 7,281 | 0 | 0.81 |
| `gpu_ram_nvme` | `FP8_E4M3` | **PASS** | 1,586 | 492.2 | 63.90 | 7,332 | 34 | 0.63 |

## Final QA Summary & Engineering Notes

- **Build & Unit Tests**: `scripts/build-engine.ps1` compiles with **0 compiler warnings** (zero warning suppressions); `cuobjdump` confirms **`STACK:0`** across every `kernel_flash_verify_shared_kv_tc` (`REG:128` at `hd=512`), `kernel_flash_decode_gqa_m1` (`REG<=128` 2 CTAs/SM), and `kernel_mtp_flash_decoding_l2` variant; `.\build\sonic_tests.exe` passes **100% (0 failures)** including new `Q4_0` / `FP8_E4M3` 128K unit tests and thinking-OFF tests.
- **128K Throughput Gain**:
  - `d=120K` MTP-Tree jumped from **`12.39 tok/s`** (Pass 1+2) to **`192.08 tok/s`** (**+15.5x**) on `Q4_0` KV (`5,462/8,188 MiB` VRAM, 0 WDDM spill) and **`12.27 -> 159.38 tok/s`** (**+13.0x**) on `FP8_E4M3` KV (`115K` NIAH `PASS`)!
  - `d=64K` NIAH hit **`247.85 tok/s`** (`spec-tree`, `PASS`) / **`214.03 tok/s`** (`spec-hybrid`, `PASS`); `d=16K` NIAH hit **`290.59 tok/s`** (`spec-tree`, `PASS`); `d=0` `code-edit` hit **`531.90 tok/s`** (`EXACT 100%`)!
  - `d=120K` Hybrid jumped from `45.64 -> 187.52 tok/s` (**+4.1x**) after capping `M=16` at `cur_pos >= 16384` and tightening long-context prompt suffix match length to `>= 10`.
- **Remaining Parity / NIAH Observation (Transparent QA Note)**:
  - At `65K–115K`, Gemma 4 E4B `Q4_K` passes random-hex NIAH at `50%` depth (`SONIC-65K-P50-605469` on `greedy` for both `Q4_0` & `FP8`, and `SONIC-115K-P50-8D271C` on `spec-tree` at `176.87 tok/s Q4_0` / `159.38 tok/s FP8`), while extreme `10%`/`90%` positions on 65K random-hex needles and occasional borderline logit ties between FP16-TC (`M=16`) and FP32 (`M=1`) `Q@K^T` can still flip a single token on long prompts (future follow-up: optional FP32 `Q@K^T` path or F16 KV on >12 GB GPUs).
