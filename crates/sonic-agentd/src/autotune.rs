//! Hardware-Aware CUDA Model Auto-Tuner & Official Recommended Defaults Engine.
//!
//! Provides:
//! - Pure-Rust GGUF v2/v3 header inspector (< 2 ms, zero weight loading, O(1) array skipping)
//! - Safetensors (`config.json`) metadata inspector fallback
//! - Official model-family recommended sampling & chat defaults registry
//! - Exact VRAM + Paged KV cache + tier/quant/context auto-tuner (`auto_tune_local_model`)

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::catalog::HardwareProfile;
use crate::error::{DaemonError, DaemonResult};

const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian
const SONIC_MAGIC: u32 = 0x4D43_4E53; // "SNCM" little-endian
const SONIC_HEADER_BYTES: usize = 4096;
const SONIC_TENSOR_DESC_BYTES: usize = 192;
const SONIC_TENSOR_FLAG_SPARSE_OFFLOAD: u32 = 1 << 0;
const SONIC_TENSOR_FLAG_OPTIONAL_LM_HEAD: u32 = 1 << 4;
const KV_PAGE_TOKENS: u64 = 16;
const KV_PAGE_ALIGN: u64 = 4096;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

const WINDOWS_WDDM_RESERVE_BYTES: u64 = 650 * MIB;
const LINUX_OS_RESERVE_BYTES: u64 = 350 * MIB;
const MUSE_WINDOWS_WDDM_RESERVE_BYTES: u64 = 260 * MIB;
const MUSE_LINUX_OS_RESERVE_BYTES: u64 = 150 * MIB;
const BASE_CUDA_SCRATCH_BYTES: u64 = 320 * MIB;
const MUSE_CUDA_SCRATCH_BYTES: u64 = 190 * MIB;
const MTP_SCRATCH_OVERHEAD_BYTES: u64 = 48 * MIB;
const EAGLE_SCRATCH_OVERHEAD_BYTES: u64 = 8 * MIB;
const LORA_SCRATCH_OVERHEAD_BYTES: u64 = 4 * MIB;
const MMPROJ_SCRATCH_OVERHEAD_BYTES: u64 = 64 * MIB;

/// GGUF or Safetensors architectural metadata inspected directly from disk without loading weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufModelInspection {
    /// Source format (`"gguf"` or `"safetensors"`).
    pub format: String,
    /// GGUF header version (`2` or `3`), or `0` for Safetensors.
    pub gguf_version: u32,
    /// Resolved path of the inspected model file or `config.json`.
    pub path: PathBuf,
    /// `general.architecture` (e.g. `"gemma4"`, `"qwen3"`, `"llama"`, `"deepseek2"`).
    pub architecture: String,
    /// `general.name` or inferred model directory/file name.
    pub name: String,
    /// Raw GGUF `general.file_type` enum code, if present.
    pub file_type: Option<u32>,
    /// Human-readable quantization/file type label (e.g. `"Q4_K_M"`, `"BF16"`).
    pub file_type_name: String,
    /// Number of transformer layers (`*.block_count`).
    pub block_count: u32,
    /// Hidden embedding dimension (`*.embedding_length`).
    pub embedding_length: u32,
    /// Query attention head count (`*.attention.head_count`).
    pub head_count: u32,
    /// Key/Value attention head count (`*.attention.head_count_kv`).
    pub head_count_kv: u32,
    /// Global attention head dimension (`*.attention.key_length`).
    pub key_length: u32,
    /// Sliding-window attention head dimension (`*.attention.key_length_swa`).
    pub key_length_swa: u32,
    /// Sliding window span in tokens (`*.attention.sliding_window`), `0` if none.
    pub sliding_window: u32,
    /// Per-layer sliding window flags (`*.attention.sliding_window_pattern`).
    pub is_swa_layer: Vec<bool>,
    /// Number of trailing layers that share KV caches (`*.attention.shared_kv_layers`, Gemma 4).
    pub shared_kv_layers: u32,
    /// Native maximum context length (`*.context_length`).
    pub context_length: u32,
    /// Feed-forward intermediate width (`*.feed_forward_length`).
    pub feed_forward_length: u32,
    /// Total MoE experts (`*.expert_count`), `0` for dense models.
    pub expert_count: u32,
    /// Active MoE experts per token (`*.expert_used_count`), `0` for dense models.
    pub expert_used_count: u32,
    /// Per-layer embedding width (`*.embedding_length_per_layer_input` / `*.embedding_length_per_layer`).
    pub embedding_length_per_layer: u32,
    /// Vocabulary size from metadata or `token_embd.weight`.
    pub vocab_size: u32,
    /// Total tensor count in header.
    pub tensor_count: u64,
    /// Sum of all tensor payload bytes.
    pub total_tensor_bytes: u64,
    /// Sparse per-layer token embedding table bytes (`per_layer_token_embd.weight` on Gemma 4).
    pub sparse_ple_bytes: u64,
    /// Token embedding (`token_embd.weight`) + output LM head bytes.
    pub embedding_bytes: u64,
    /// LM head weight bytes (`output.weight`, or tied `token_embd.weight`).
    pub lm_head_bytes: u64,
    /// Quantization dtype name of LM head (`"Q6_K"`, `"F16"`, `"Q4_K"`, etc.).
    pub lm_head_dtype: String,
    /// MoE expert weight bytes (`ffn_*_exps` tensors), `0` for dense models.
    pub moe_expert_bytes: u64,
    /// Active compute weight bytes kept in VRAM (`total_tensor_bytes - sparse_ple_bytes`).
    pub active_compute_bytes: u64,
    /// Total on-disk file size in bytes.
    pub file_size_bytes: u64,
    /// Wall-clock inspection duration in milliseconds.
    pub inspect_ms: f64,
}

/// Official model-family recommended sampling and chat generation defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSamplingDefaults {
    /// Canonical family identifier (`"gemma4"`, `"qwen3-coder"`, `"qwen3"`, `"qwen2.5"`,
    /// `"llama3"`, `"deepseek-r1"`, `"deepseek-v3"`, `"devstral"`, `"mistral"`, `"phi4"`, `"gpt-oss"`, `"generic"`).
    pub family: String,
    /// Recommended sampling temperature.
    pub temperature: f32,
    /// Recommended nucleus sampling `top_p`.
    pub top_p: f32,
    /// Recommended `top_k` (`0` disables top-k filtering).
    pub top_k: u32,
    /// Recommended `min_p` (`0.0` disables min-p filtering).
    pub min_p: f32,
    /// Recommended `repeat_penalty` (`1.0` disables penalty).
    pub repeat_penalty: f32,
    /// Whether this model family natively supports thinking/reasoning channels.
    pub supports_thinking: bool,
    /// Sonic's recommended default thinking state (always `false` by default in Sonic; users can opt in).
    pub recommended_thinking: bool,
    /// Recommended default max output tokens per completion.
    pub recommended_max_output_tokens: u32,
    /// Recommended default context window in multiples of 1024 tokens (e.g. `128` = 128K).
    pub recommended_ctx_k: u32,
    /// Short explanation and source guidance for these defaults.
    pub notes: String,
}

/// Exact KV cache memory footprint estimates across supported KV dtypes at a target context.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCacheBytesEstimate {
    pub ctx_tokens: u32,
    pub physical_kv_layers: u32,
    pub swa_kv_layers: u32,
    pub global_kv_layers: u32,
    pub f16_bytes: u64,
    pub fp8_bytes: u64,
    pub q8_bytes: u64,
    pub q4_bytes: u64,
    pub f16_bytes_per_token: u64,
    pub fp8_bytes_per_token: u64,
    pub q8_bytes_per_token: u64,
    pub q4_bytes_per_token: u64,
}

/// Detailed VRAM allocation breakdown in MiB for the selected auto-tune plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VramBreakdownMib {
    pub compute_weights_mib: f64,
    pub kv_cache_mib: f64,
    pub activation_scratch_mib: f64,
    pub vision_mmproj_mib: f64,
    pub mtp_drafter_mib: f64,
    pub os_safety_reserve_mib: f64,
    pub lm_head_q4_saved_mib: f64,
    pub total_estimated_vram_mib: f64,
    pub gpu_total_vram_mib: f64,
    pub remaining_headroom_mib: f64,
}

/// Inputs to [`auto_tune_local_model`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoTuneRequest {
    /// Path to a local `.gguf` file, `.safetensors` file, or model directory containing `config.json`.
    pub model_path: PathBuf,
    /// Detected or simulated GPU/RAM hardware profile.
    pub hardware: HardwareProfile,
    /// Optional explicit CUDA compute capability as `major * 10 + minor` (e.g. `89` for RTX 4060 Ada).
    /// When `None`, inferred from `hardware.gpu_name`.
    pub cuda_sm: Option<u32>,
    /// Optional target context window in multiples of 1024 tokens (e.g. `128` for 131,072 tokens).
    pub target_ctx_k: Option<u32>,
    /// Whether multimodal vision projector (`mmproj`) should be loaded into VRAM.
    pub load_vision: bool,
    /// Whether MTP speculative drafter should be enabled when present/supported (`None` = auto).
    pub want_mtp: Option<bool>,
    /// Optional explicit `mmproj` file size in bytes (auto-discovered from sibling dir when `None`).
    pub mmproj_size_bytes: Option<u64>,
    /// Optional explicit `mtp` file size in bytes (auto-discovered from sibling dir when `None`).
    pub mtp_size_bytes: Option<u64>,
    /// Optional OS override for WDDM vs Linux reserve calculation (`None` = current host OS).
    pub is_windows: Option<bool>,
}

impl AutoTuneRequest {
    /// Creates a standard auto-tune request for `model_path` on `hardware` with sensible defaults.
    #[must_use]
    pub fn new(model_path: impl Into<PathBuf>, hardware: HardwareProfile) -> Self {
        Self {
            model_path: model_path.into(),
            hardware,
            cuda_sm: None,
            target_ctx_k: None,
            load_vision: false,
            want_mtp: None,
            mmproj_size_bytes: None,
            mtp_size_bytes: None,
            is_windows: None,
        }
    }
}

/// Complete hardware-fitted CUDA configuration + official sampling defaults plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoTunePlan {
    /// Inspected model architecture and tensor footprint metadata.
    pub inspection: GgufModelInspection,
    /// Official recommended sampling and chat defaults for this model family.
    pub sampling: ModelSamplingDefaults,
    /// Exact KV cache memory table at the selected context length.
    pub kv_estimate: KvCacheBytesEstimate,
    /// Detailed VRAM breakdown in MiB.
    pub vram_breakdown: VramBreakdownMib,
    /// Resolved CUDA SM architecture (e.g. `89`).
    pub cuda_sm: u32,
    /// Optimal memory tier (`"gpu_only"`, `"gpu_ram"`, `"gpu_nvme"`, `"gpu_ram_nvme"`).
    pub tier: String,
    /// Optimal KV cache quantization (`"f16"`, `"fp8"`, `"q8"`, `"q4"`).
    pub kv_dtype: String,
    /// Optimal context window in tokens (e.g. `131072`).
    pub ctx_tokens: u32,
    /// Whether to enable MTP + Speculative Tree verification (`--spec-tree`).
    pub use_mtp_tree: bool,
    /// Whether full compute residency allows CUDA Graph decode capture.
    pub use_cuda_graphs: bool,
    /// Whether FlashAttention / Split-KV FlashDecoding is enabled.
    pub use_flash_attention: bool,
    /// Whether to quantize the LM head to group-32 Q4 (`--lm-head-q4`).
    pub lm_head_q4: bool,
    /// Whether companion vision projector (`mmproj`) is accounted for in VRAM.
    pub vision_enabled: bool,
    /// Estimated total VRAM usage in MiB (excluding OS reserve).
    pub estimated_vram_mib: f64,
    /// Estimated system RAM usage in MiB (for sparse PLE / offloaded layers).
    pub estimated_ram_mib: f64,
    /// Estimated decode throughput in tokens/sec (indicative bandwidth model).
    pub estimated_tok_per_sec: f64,
    /// Qualitative speed tier (`"ultra"`, `"fast"`, `"balanced"`, `"streaming"`).
    pub estimated_tok_s_tier: String,
    /// Ready-to-pass `sonic-server` CLI arguments reflecting this plan.
    pub server_args: Vec<String>,
    /// Plain-English rationale for every auto-tuning decision.
    pub reasons: Vec<String>,
}

// ============================================================================
// Pure-Rust GGUF v2/v3 + Safetensors Header Inspector
// ============================================================================

/// Inspects a local GGUF v2/v3 file (or Safetensors file/directory with `config.json`)
/// directly from disk in < 2 ms without loading tensor weights.
pub fn inspect_gguf_header(path: &Path) -> DaemonResult<GgufModelInspection> {
    if !path.exists() {
        return Err(DaemonError::NotFound(format!(
            "model path does not exist: {}",
            path.display()
        )));
    }

    if path.is_dir() {
        return inspect_safetensors_config(path);
    }

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if ext == "sonic" {
        return inspect_sonic_file(path);
    }

    if ext == "safetensors"
        || path
            .file_name()
            .and_then(|f| f.to_str())
            .is_some_and(|f| f.eq_ignore_ascii_case("config.json"))
    {
        return inspect_safetensors_config(path);
    }

    inspect_gguf_file(path)
}

fn sonic_profile_label(profile_id: u32) -> &'static str {
    match profile_id {
        0 => "SONIC-LOSSLESS",
        1 => "SONIC-BALANCED",
        2 => "SONIC-TURBO",
        3 => "MUSE-Q2",
        4 => "MUSE-HYPER",
        5 => "MUSE-VQ8",
        _ => "SONIC",
    }
}

/// Inspects a pre-packed zero-copy `.sonic` (`SNCM v1`) CUDA container directly from disk
/// without loading tensor weights.
pub fn inspect_sonic_file(path: &Path) -> DaemonResult<GgufModelInspection> {
    let t0 = Instant::now();
    let mut file = File::open(path).map_err(|e| {
        DaemonError::Internal(format!("failed to open .sonic {}: {e}", path.display()))
    })?;
    let file_size_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
    if file_size_bytes < SONIC_HEADER_BYTES as u64 {
        return Err(DaemonError::BadRequest(format!(
            "truncated .sonic header in {}",
            path.display()
        )));
    }

    let mut hdr = [0u8; SONIC_HEADER_BYTES];
    file.read_exact(&mut hdr)
        .map_err(|e| DaemonError::BadRequest(format!("failed to read .sonic header: {e}")))?;

    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes([hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]])
    };
    let u64_at = |off: usize| -> u64 {
        u64::from_le_bytes([
            hdr[off],
            hdr[off + 1],
            hdr[off + 2],
            hdr[off + 3],
            hdr[off + 4],
            hdr[off + 5],
            hdr[off + 6],
            hdr[off + 7],
        ])
    };

    let magic = u32_at(0);
    if magic != SONIC_MAGIC {
        return Err(DaemonError::BadRequest(format!(
            "invalid .sonic magic 0x{magic:08x} in {}",
            path.display()
        )));
    }
    let version = u32_at(4);
    let profile_id = u32_at(20);
    let arch_code = u32_at(24);
    let tensor_count = u64::from(u32_at(28));
    let config_json_offset = u64_at(40);
    let config_json_size = u64_at(48);
    let tensor_table_offset = u64_at(72);

    let cfg_val: Value = if config_json_size > 0 && config_json_size <= 8 * MIB {
        file.seek(SeekFrom::Start(config_json_offset))
            .map_err(|e| DaemonError::BadRequest(format!("seek .sonic config_json failed: {e}")))?;
        let mut raw = vec![0u8; config_json_size as usize];
        file.read_exact(&mut raw)
            .map_err(|e| DaemonError::BadRequest(format!("read .sonic config_json failed: {e}")))?;
        serde_json::from_slice(&raw)
            .map_err(|e| DaemonError::BadRequest(format!("invalid .sonic config_json: {e}")))?
    } else {
        Value::Object(serde_json::Map::new())
    };

    let arch_fallback = match arch_code {
        1 | 2 => "gemma4",
        3 => "llama",
        4 => "qwen2",
        5 => "qwen3",
        6 => "mistral",
        7 => "deepseek2",
        8 => "muse-glimmer",
        _ => "llama",
    };
    let architecture = cfg_val
        .get("arch_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(arch_fallback)
        .to_ascii_lowercase();
    let is_muse = architecture == "muse-glimmer" || architecture == "muse_glimmer";
    let name = cfg_val
        .get("model_name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&architecture)
                .to_owned()
        });

    let block_count = json_u32(&cfg_val, "n_layers").unwrap_or(32);
    let embedding_length = json_u32(&cfg_val, "n_embd").unwrap_or(4096);
    let head_count = json_u32(&cfg_val, "n_heads").unwrap_or(32).max(1);
    let head_count_kv = json_u32(&cfg_val, "n_kv_heads")
        .unwrap_or(head_count)
        .max(1);
    let key_length =
        json_u32(&cfg_val, "head_dim").unwrap_or_else(|| (embedding_length / head_count).max(64));
    let key_length_swa = json_u32(&cfg_val, "head_dim_swa").unwrap_or(key_length);
    let sliding_window = json_u32(&cfg_val, "swa_window").unwrap_or(0);
    let shared_kv_layers = json_u32(&cfg_val, "shared_kv_layers").unwrap_or(0);
    let context_length = json_u32(&cfg_val, "max_context").unwrap_or(32_768);
    let feed_forward_length = json_u32(&cfg_val, "n_ff").unwrap_or(embedding_length * 4);
    let expert_count = json_u32(&cfg_val, "n_experts").unwrap_or(0);
    let expert_used_count = json_u32(&cfg_val, "n_experts_used").unwrap_or(0);
    let embedding_length_per_layer = json_u32(&cfg_val, "n_embd_per_layer").unwrap_or(0);
    let vocab_size = json_u32(&cfg_val, "n_vocab").unwrap_or(32_000);

    let mut is_swa_layer: Vec<bool> = cfg_val
        .get("is_swa")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .map(|v| v.as_bool().unwrap_or(false))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if is_swa_layer.len() != block_count as usize {
        is_swa_layer = vec![false; block_count as usize];
    }

    let mut total_tensor_bytes: u64 = 0;
    let mut sparse_ple_bytes: u64 = 0;
    let mut embedding_bytes: u64 = 0;
    let mut lm_head_bytes: u64 = 0;
    let mut moe_expert_bytes: u64 = 0;

    let max_table_bytes = tensor_count.saturating_mul(SONIC_TENSOR_DESC_BYTES as u64);
    if tensor_count > 0 && tensor_table_offset.saturating_add(max_table_bytes) <= file_size_bytes {
        file.seek(SeekFrom::Start(tensor_table_offset))
            .map_err(|e| {
                DaemonError::BadRequest(format!("seek .sonic tensor table failed: {e}"))
            })?;
        let mut tbuf = vec![0u8; max_table_bytes as usize];
        file.read_exact(&mut tbuf).map_err(|e| {
            DaemonError::BadRequest(format!("read .sonic tensor table failed: {e}"))
        })?;

        for chunk in tbuf.as_chunks::<SONIC_TENSOR_DESC_BYTES>().0 {
            let nul_pos = chunk[..96].iter().position(|&b| b == 0).unwrap_or(96);
            let tname = String::from_utf8_lossy(&chunk[..nul_pos]);
            let flags = u32::from_le_bytes([chunk[108], chunk[109], chunk[110], chunk[111]]);
            if (flags & SONIC_TENSOR_FLAG_OPTIONAL_LM_HEAD) != 0 {
                continue;
            }
            let data_nbytes = u64::from_le_bytes([
                chunk[152], chunk[153], chunk[154], chunk[155], chunk[156], chunk[157], chunk[158],
                chunk[159],
            ]);
            let row_scales_nbytes = u64::from_le_bytes([
                chunk[168], chunk[169], chunk[170], chunk[171], chunk[172], chunk[173], chunk[174],
                chunk[175],
            ]);
            let tb = data_nbytes.saturating_add(row_scales_nbytes);
            total_tensor_bytes = total_tensor_bytes.saturating_add(tb);

            let is_sparse = (flags & SONIC_TENSOR_FLAG_SPARSE_OFFLOAD) != 0
                || tname == "per_layer_token_embd.weight"
                || (is_muse && tname == "token_embd.weight");
            if is_sparse {
                sparse_ple_bytes = sparse_ple_bytes.saturating_add(tb);
            }
            if tname == "token_embd.weight" || tname == "output.weight" {
                embedding_bytes = embedding_bytes.saturating_add(tb);
            }
            if tname == "output.weight"
                || (tname == "token_embd.weight" && !is_muse && lm_head_bytes == 0)
            {
                lm_head_bytes = tb;
            }
            if tname.contains("_exps.") || tname.contains(".experts.") {
                moe_expert_bytes = moe_expert_bytes.saturating_add(tb);
            }
        }
    }

    let effective_total = if total_tensor_bytes > 0 {
        total_tensor_bytes
    } else {
        file_size_bytes.saturating_sub(SONIC_HEADER_BYTES as u64)
    };
    let active_compute_bytes = effective_total.saturating_sub(sparse_ple_bytes);
    let file_type_name = sonic_profile_label(profile_id).to_owned();

    Ok(GgufModelInspection {
        format: "sonic".to_owned(),
        gguf_version: version,
        path: path.to_path_buf(),
        architecture,
        name,
        file_type: Some(profile_id),
        file_type_name: file_type_name.clone(),
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        key_length_swa,
        sliding_window,
        is_swa_layer,
        shared_kv_layers,
        context_length,
        feed_forward_length,
        expert_count,
        expert_used_count,
        embedding_length_per_layer,
        vocab_size,
        tensor_count,
        total_tensor_bytes: effective_total,
        sparse_ple_bytes,
        embedding_bytes,
        lm_head_bytes,
        lm_head_dtype: file_type_name,
        moe_expert_bytes,
        active_compute_bytes,
        file_size_bytes,
        inspect_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Inspects a Safetensors model directory, `.safetensors` file, or `config.json` path.
pub fn inspect_safetensors_config(path: &Path) -> DaemonResult<GgufModelInspection> {
    let t0 = Instant::now();
    let (dir, config_path) = if path.is_dir() {
        (path.to_path_buf(), path.join("config.json"))
    } else if path
        .file_name()
        .and_then(|f| f.to_str())
        .is_some_and(|f| f.eq_ignore_ascii_case("config.json"))
    {
        let parent = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        (parent, path.to_path_buf())
    } else {
        let parent = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        (parent.clone(), parent.join("config.json"))
    };

    if !config_path.exists() {
        // Fallback if a directory holds a single primary .gguf file
        if path.is_dir()
            && let Some(gguf_file) = find_primary_gguf_in_dir(path)
        {
            return inspect_gguf_file(&gguf_file);
        }
        return Err(DaemonError::NotFound(format!(
            "safetensors config.json not found at {}",
            config_path.display()
        )));
    }

    let raw = fs::read_to_string(&config_path).map_err(|e| {
        DaemonError::Internal(format!("failed to read {}: {e}", config_path.display()))
    })?;
    let root: Value = serde_json::from_str(&raw)
        .map_err(|e| DaemonError::BadRequest(format!("invalid config.json: {e}")))?;

    // Multimodal HF checkpoints (e.g. Gemma 4, Qwen2.5-VL) nest LLM params inside `text_config`
    let cfg = root.get("text_config").unwrap_or(&root);

    let model_type = cfg
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("llama")
        .to_ascii_lowercase();

    let arch_from_list = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str);

    let architecture = normalize_hf_arch(&model_type, arch_from_list);
    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(&architecture)
        .to_owned();

    let dtype_str = cfg
        .get("torch_dtype")
        .or_else(|| root.get("torch_dtype"))
        .or_else(|| cfg.get("dtype"))
        .and_then(Value::as_str)
        .unwrap_or("bfloat16");
    let dtype_bytes: u64 = match dtype_str.to_ascii_lowercase().as_str() {
        "float32" | "fp32" => 4,
        "float8_e4m3fn" | "fp8" | "int8" | "uint8" => 1,
        _ => 2, // bf16 / fp16
    };
    let file_type_name = match dtype_str.to_ascii_lowercase().as_str() {
        "float32" | "fp32" => "F32",
        "float16" | "fp16" => "F16",
        "float8_e4m3fn" | "fp8" => "FP8",
        _ => "BF16",
    }
    .to_owned();

    let block_count = json_u32(cfg, "num_hidden_layers").unwrap_or(32);
    let embedding_length = json_u32(cfg, "hidden_size").unwrap_or(4096);
    let head_count = json_u32(cfg, "num_attention_heads").unwrap_or(32);
    let head_count_kv = json_u32(cfg, "num_key_value_heads").unwrap_or(head_count);
    let key_length = json_u32(cfg, "head_dim")
        .or_else(|| json_u32(cfg, "global_head_dim"))
        .unwrap_or_else(|| embedding_length / head_count.max(1));
    let key_length_swa = json_u32(cfg, "head_dim").unwrap_or(key_length);
    let sliding_window = json_u32(cfg, "sliding_window").unwrap_or(0);
    let shared_kv_layers = json_u32(cfg, "num_kv_shared_layers").unwrap_or(0);
    let context_length = json_u32(cfg, "max_position_embeddings").unwrap_or(8192);
    let feed_forward_length = json_u32(cfg, "intermediate_size").unwrap_or(embedding_length * 4);
    let expert_count = json_u32(cfg, "num_local_experts")
        .or_else(|| json_u32(cfg, "n_routed_experts"))
        .or_else(|| json_u32(cfg, "num_experts"))
        .unwrap_or(0);
    let expert_used_count = json_u32(cfg, "num_experts_per_tok")
        .or_else(|| json_u32(cfg, "num_selected_experts"))
        .unwrap_or(0);
    let embedding_length_per_layer = json_u32(cfg, "hidden_size_per_layer_input").unwrap_or(0);
    let vocab_size = json_u32(cfg, "vocab_size").unwrap_or(32000);
    let ple_vocab = json_u32(cfg, "vocab_size_per_layer_input").unwrap_or(vocab_size);

    let mut is_swa_layer = Vec::new();
    if let Some(layer_types) = cfg.get("layer_types").and_then(Value::as_array) {
        is_swa_layer = layer_types
            .iter()
            .map(|v| v.as_str().is_some_and(|s| s.contains("sliding")))
            .collect();
    }
    if is_swa_layer.len() != block_count as usize {
        is_swa_layer = vec![false; block_count as usize];
    }

    // Sum all `.safetensors` files in directory (or single file)
    let mut total_bytes: u64 = 0;
    let mut shard_count: u64 = 0;
    if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        total_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        shard_count = 1;
    } else if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            {
                total_bytes =
                    total_bytes.saturating_add(entry.metadata().map(|m| m.len()).unwrap_or(0));
                shard_count += 1;
            }
        }
    }

    let sparse_ple_bytes = if embedding_length_per_layer > 0 {
        u64::from(ple_vocab)
            .saturating_mul(u64::from(block_count))
            .saturating_mul(u64::from(embedding_length_per_layer))
            .saturating_mul(dtype_bytes)
            .min(total_bytes)
    } else {
        0
    };

    let lm_head_bytes = u64::from(vocab_size)
        .saturating_mul(u64::from(embedding_length))
        .saturating_mul(dtype_bytes)
        .min(total_bytes);
    let tied = cfg
        .get("tie_word_embeddings")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let embedding_bytes = if tied {
        lm_head_bytes
    } else {
        lm_head_bytes.saturating_mul(2).min(total_bytes)
    };
    let active_compute_bytes = total_bytes.saturating_sub(sparse_ple_bytes);

    Ok(GgufModelInspection {
        format: "safetensors".to_owned(),
        gguf_version: 0,
        path: config_path,
        architecture,
        name,
        file_type: None,
        file_type_name: file_type_name.clone(),
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        key_length_swa,
        sliding_window,
        is_swa_layer,
        shared_kv_layers,
        context_length,
        feed_forward_length,
        expert_count,
        expert_used_count,
        embedding_length_per_layer,
        vocab_size,
        tensor_count: shard_count,
        total_tensor_bytes: total_bytes,
        sparse_ple_bytes,
        embedding_bytes,
        lm_head_bytes,
        lm_head_dtype: file_type_name,
        moe_expert_bytes: 0,
        active_compute_bytes,
        file_size_bytes: total_bytes,
        inspect_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn find_primary_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in fs::read_dir(dir).ok()?.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let is_gguf = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        if !is_gguf {
            continue;
        }
        let fname = p
            .file_name()
            .and_then(|f| f.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        if fname.contains("mmproj") || fname.contains("mtp") {
            continue;
        }
        let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if best.as_ref().is_none_or(|(b, _)| sz > *b) {
            best = Some((sz, p));
        }
    }
    best.map(|(_, p)| p)
}

fn json_u32(v: &Value, key: &str) -> Option<u32> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
}

fn normalize_hf_arch(model_type: &str, arch_class: Option<&str>) -> String {
    let lower = model_type.to_ascii_lowercase();
    if lower.contains("gemma4") || lower == "gemma4_text" {
        return "gemma4".to_owned();
    }
    if lower.contains("gemma3") {
        return "gemma3".to_owned();
    }
    if lower.contains("qwen3_moe") || lower == "qwen3moe" {
        return "qwen3moe".to_owned();
    }
    if lower.contains("qwen3") {
        return "qwen3".to_owned();
    }
    if lower.contains("qwen2") {
        return "qwen2".to_owned();
    }
    if lower.contains("deepseek") {
        return "deepseek2".to_owned();
    }
    if lower.contains("phi4") || lower.contains("phi3") {
        return "phi3".to_owned();
    }
    if lower.contains("gpt_oss") || lower.contains("gptoss") {
        return "gpt-oss".to_owned();
    }
    if lower.contains("mistral") || lower.contains("mixtral") {
        return "mistral".to_owned();
    }
    if lower.contains("llama") {
        return "llama".to_owned();
    }
    if let Some(cls) = arch_class {
        let cl = cls.to_ascii_lowercase();
        if cl.contains("gemma4") {
            return "gemma4".to_owned();
        }
        if cl.contains("qwen3") {
            return "qwen3".to_owned();
        }
        if cl.contains("qwen2") {
            return "qwen2".to_owned();
        }
        if cl.contains("deepseek") {
            return "deepseek2".to_owned();
        }
        if cl.contains("mistral") {
            return "mistral".to_owned();
        }
        if cl.contains("llama") {
            return "llama".to_owned();
        }
    }
    lower
}

// ---- Low-level GGUF v2/v3 Binary Header Parser ----

#[derive(Debug, Default)]
struct RawGgufKv {
    architecture: Option<String>,
    name: Option<String>,
    file_type: Option<u32>,
    block_count: Option<u32>,
    embedding_length: Option<u32>,
    head_count: Option<u32>,
    head_count_kv: Option<u32>,
    key_length: Option<u32>,
    key_length_swa: Option<u32>,
    sliding_window: Option<u32>,
    sliding_window_pattern: Vec<bool>,
    shared_kv_layers: Option<u32>,
    context_length: Option<u32>,
    feed_forward_length: Option<u32>,
    expert_count: Option<u32>,
    expert_used_count: Option<u32>,
    embedding_length_per_layer: Option<u32>,
    vocab_size: Option<u32>,
}

struct GgufReader {
    file: File,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl GgufReader {
    fn new(file: File) -> Self {
        Self {
            file,
            buf: Vec::with_capacity(4 * 1024 * 1024),
            pos: 0,
            eof: false,
        }
    }

    #[inline]
    fn ensure(&mut self, needed: usize) -> DaemonResult<()> {
        let avail = self.buf.len().saturating_sub(self.pos);
        if avail >= needed {
            return Ok(());
        }
        // Compact consumed prefix if buffer has grown large
        if self.pos > 0 && self.pos >= self.buf.len() / 2 {
            let remaining = self.buf.len() - self.pos;
            self.buf.copy_within(self.pos.., 0);
            self.buf.truncate(remaining);
            self.pos = 0;
        }
        while self.buf.len() - self.pos < needed {
            if self.eof {
                return Err(DaemonError::BadRequest(
                    "unexpected EOF while reading GGUF header".to_owned(),
                ));
            }
            let chunk_size =
                (needed.saturating_sub(self.buf.len() - self.pos)).max(4 * 1024 * 1024);
            let old_len = self.buf.len();
            self.buf.resize(old_len + chunk_size, 0);
            let n = self
                .file
                .read(&mut self.buf[old_len..])
                .map_err(|e| DaemonError::BadRequest(format!("GGUF read failed: {e}")))?;
            self.buf.truncate(old_len + n);
            if n == 0 {
                self.eof = true;
            }
        }
        Ok(())
    }

    #[inline]
    fn read_u8(&mut self) -> DaemonResult<u8> {
        self.ensure(1)?;
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    #[inline]
    fn read_u16(&mut self) -> DaemonResult<u16> {
        self.ensure(2)?;
        let b = [self.buf[self.pos], self.buf[self.pos + 1]];
        self.pos += 2;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    fn read_u32(&mut self) -> DaemonResult<u32> {
        self.ensure(4)?;
        let p = self.pos;
        let b = [
            self.buf[p],
            self.buf[p + 1],
            self.buf[p + 2],
            self.buf[p + 3],
        ];
        self.pos += 4;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    fn read_u64(&mut self) -> DaemonResult<u64> {
        self.ensure(8)?;
        let p = self.pos;
        let b = [
            self.buf[p],
            self.buf[p + 1],
            self.buf[p + 2],
            self.buf[p + 3],
            self.buf[p + 4],
            self.buf[p + 5],
            self.buf[p + 6],
            self.buf[p + 7],
        ];
        self.pos += 8;
        Ok(u64::from_le_bytes(b))
    }

    fn read_string(&mut self) -> DaemonResult<String> {
        let len = self.read_u64()?;
        if len > 16 * MIB {
            return Err(DaemonError::BadRequest(format!(
                "unreasonable GGUF string length: {len}"
            )));
        }
        let n = len as usize;
        self.ensure(n)?;
        let s = String::from_utf8_lossy(&self.buf[self.pos..self.pos + n]).into_owned();
        self.pos += n;
        Ok(s)
    }

    #[inline]
    fn skip(&mut self, n: u64) -> DaemonResult<()> {
        let mut remaining = n as usize;
        while remaining > 0 {
            let avail = self.buf.len().saturating_sub(self.pos);
            if avail >= remaining {
                self.pos += remaining;
                return Ok(());
            }
            remaining -= avail;
            self.pos = self.buf.len();
            self.ensure(remaining.min(4 * 1024 * 1024))?;
        }
        Ok(())
    }

    fn skip_string_array(&mut self, count: u64) -> DaemonResult<()> {
        let mut remaining = count;
        while remaining > 0 {
            let mut p = self.pos;
            let len_buf = self.buf.len();
            let slice = self.buf.as_slice();
            // Tight slice loop avoids per-string Result/method overhead on 262k+ vocab arrays
            while remaining > 0 && p + 8 <= len_buf {
                let s_len = u64::from_le_bytes([
                    slice[p],
                    slice[p + 1],
                    slice[p + 2],
                    slice[p + 3],
                    slice[p + 4],
                    slice[p + 5],
                    slice[p + 6],
                    slice[p + 7],
                ]) as usize;
                let next_p = p.saturating_add(8).saturating_add(s_len);
                if next_p <= len_buf {
                    p = next_p;
                    remaining -= 1;
                } else {
                    break;
                }
            }
            self.pos = p;
            if remaining > 0 {
                let s_len = self.read_u64()?;
                self.skip(s_len)?;
                remaining -= 1;
            }
        }
        Ok(())
    }
}

fn gguf_scalar_byte_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1), // UINT8, INT8, BOOL
        2 | 3 => Some(2),     // UINT16, INT16
        4..=6 => Some(4),     // UINT32, INT32, FLOAT32
        10..=12 => Some(8),   // UINT64, INT64, FLOAT64
        _ => None,
    }
}

fn read_scalar_as_u32(r: &mut GgufReader, vtype: u32) -> DaemonResult<u32> {
    match vtype {
        0 => Ok(u32::from(r.read_u8()?)),
        1 => Ok((r.read_u8()? as i8).max(0) as u32),
        2 => Ok(u32::from(r.read_u16()?)),
        3 => Ok((r.read_u16()? as i16).max(0) as u32),
        4 => r.read_u32(),
        5 => Ok((r.read_u32()? as i32).max(0) as u32),
        6 => Ok(f32::from_bits(r.read_u32()?).max(0.0) as u32),
        7 => Ok(u32::from(r.read_u8()? != 0)),
        10 => Ok(r.read_u64()?.min(u64::from(u32::MAX)) as u32),
        11 => Ok((r.read_u64()? as i64).clamp(0, i64::from(u32::MAX)) as u32),
        12 => Ok(f64::from_bits(r.read_u64()?).clamp(0.0, f64::from(u32::MAX)) as u32),
        other => Err(DaemonError::BadRequest(format!(
            "expected numeric GGUF scalar, got type {other}"
        ))),
    }
}

fn skip_gguf_value(r: &mut GgufReader, vtype: u32) -> DaemonResult<()> {
    if let Some(sz) = gguf_scalar_byte_size(vtype) {
        return r.skip(sz);
    }
    match vtype {
        8 => {
            // STRING
            let len = r.read_u64()?;
            r.skip(len)
        }
        9 => {
            // ARRAY
            let elem_type = r.read_u32()?;
            let count = r.read_u64()?;
            if let Some(elem_sz) = gguf_scalar_byte_size(elem_type) {
                let total = count.checked_mul(elem_sz).ok_or_else(|| {
                    DaemonError::BadRequest("GGUF array byte size overflow".to_owned())
                })?;
                r.skip(total)
            } else if elem_type == 8 {
                r.skip_string_array(count)
            } else {
                for _ in 0..count {
                    skip_gguf_value(r, elem_type)?;
                }
                Ok(())
            }
        }
        other => Err(DaemonError::BadRequest(format!(
            "unknown GGUF value type {other}"
        ))),
    }
}

fn read_max_u32_from_array(r: &mut GgufReader) -> DaemonResult<Option<u32>> {
    let elem_type = r.read_u32()?;
    let count = r.read_u64()?;
    if count == 0 {
        return Ok(None);
    }
    let mut best: u32 = 0;
    for _ in 0..count {
        let v = read_scalar_as_u32(r, elem_type)?;
        if v > best {
            best = v;
        }
    }
    Ok(Some(best))
}

fn ggml_dtype_info(raw_type: u32) -> (&'static str, u64, u64) {
    // Returns (name, block_elements, block_bytes) matching ggml.h
    match raw_type {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        34 => ("TQ1_0", 256, 54),
        35 => ("TQ2_0", 256, 66),
        39 => ("MXFP4", 32, 17),
        42 => ("Q2_0", 64, 18),
        100 => ("FP8_E4M3", 1, 1),
        _ => ("UNKNOWN", 1, 2),
    }
}

fn gguf_file_type_name(ft: u32) -> &'static str {
    match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4_MOE",
        _ => "GGUF",
    }
}

fn tensor_nbytes(raw_type: u32, nelements: u64) -> u64 {
    let (_, block_elems, block_bytes) = ggml_dtype_info(raw_type);
    let n_blocks = nelements.div_ceil(block_elems);
    n_blocks.saturating_mul(block_bytes)
}

fn inspect_gguf_file(path: &Path) -> DaemonResult<GgufModelInspection> {
    let t0 = Instant::now();
    let file = File::open(path).map_err(|e| {
        DaemonError::Internal(format!("failed to open GGUF {}: {e}", path.display()))
    })?;
    let file_size_bytes = file.metadata().map(|m| m.len()).unwrap_or(0);
    let mut reader = GgufReader::new(file);

    let magic = reader.read_u32()?;
    if magic != GGUF_MAGIC {
        return Err(DaemonError::BadRequest(format!(
            "invalid GGUF magic 0x{magic:08x} in {}",
            path.display()
        )));
    }
    let version = reader.read_u32()?;
    if version != 2 && version != 3 {
        return Err(DaemonError::BadRequest(format!(
            "unsupported GGUF version {version} in {}",
            path.display()
        )));
    }
    let n_tensors = reader.read_u64()?;
    let n_kv = reader.read_u64()?;

    let mut kv = RawGgufKv::default();
    for _ in 0..n_kv {
        let key = reader.read_string()?;
        let vtype = reader.read_u32()?;

        if key == "general.architecture" && vtype == 8 {
            kv.architecture = Some(reader.read_string()?);
            continue;
        }
        if key == "general.name" && vtype == 8 {
            kv.name = Some(reader.read_string()?);
            continue;
        }
        if key == "general.file_type" && gguf_scalar_byte_size(vtype).is_some() {
            kv.file_type = Some(read_scalar_as_u32(&mut reader, vtype)?);
            continue;
        }
        if key == "tokenizer.ggml.tokens" && vtype == 9 {
            let elem_type = reader.read_u32()?;
            let count = reader.read_u64()?;
            kv.vocab_size = Some(count.min(u64::from(u32::MAX)) as u32);
            if elem_type == 8 {
                reader.skip_string_array(count)?;
            } else if let Some(sz) = gguf_scalar_byte_size(elem_type) {
                reader.skip(count.saturating_mul(sz))?;
            } else {
                for _ in 0..count {
                    skip_gguf_value(&mut reader, elem_type)?;
                }
            }
            continue;
        }

        // Match `<arch>.<suffix>` keys regardless of ordering relative to `general.architecture`
        if let Some((_, suffix)) = key.split_once('.') {
            match suffix {
                "block_count" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.block_count = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "embedding_length" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.embedding_length = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "attention.head_count" => {
                    if gguf_scalar_byte_size(vtype).is_some() {
                        kv.head_count = Some(read_scalar_as_u32(&mut reader, vtype)?);
                        continue;
                    } else if vtype == 9 {
                        kv.head_count = read_max_u32_from_array(&mut reader)?;
                        continue;
                    }
                }
                "attention.head_count_kv" => {
                    if gguf_scalar_byte_size(vtype).is_some() {
                        kv.head_count_kv = Some(read_scalar_as_u32(&mut reader, vtype)?);
                        continue;
                    } else if vtype == 9 {
                        kv.head_count_kv = read_max_u32_from_array(&mut reader)?;
                        continue;
                    }
                }
                "attention.key_length" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.key_length = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "attention.key_length_swa" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.key_length_swa = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "attention.sliding_window" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.sliding_window = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "attention.sliding_window_pattern" if vtype == 9 => {
                    let elem_type = reader.read_u32()?;
                    let count = reader.read_u64()?;
                    if elem_type == 7 && count <= 1024 {
                        let mut flags = Vec::with_capacity(count as usize);
                        for _ in 0..count {
                            flags.push(reader.read_u8()? != 0);
                        }
                        kv.sliding_window_pattern = flags;
                        continue;
                    } else if let Some(sz) = gguf_scalar_byte_size(elem_type) {
                        reader.skip(count.saturating_mul(sz))?;
                        continue;
                    }
                }
                "attention.shared_kv_layers" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.shared_kv_layers = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "context_length" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.context_length = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "feed_forward_length" => {
                    if gguf_scalar_byte_size(vtype).is_some() {
                        kv.feed_forward_length = Some(read_scalar_as_u32(&mut reader, vtype)?);
                        continue;
                    } else if vtype == 9 {
                        kv.feed_forward_length = read_max_u32_from_array(&mut reader)?;
                        continue;
                    }
                }
                "expert_count" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.expert_count = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "expert_used_count" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.expert_used_count = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "embedding_length_per_layer_input" | "embedding_length_per_layer"
                    if gguf_scalar_byte_size(vtype).is_some() =>
                {
                    kv.embedding_length_per_layer = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                "vocab_size" if gguf_scalar_byte_size(vtype).is_some() => {
                    kv.vocab_size = Some(read_scalar_as_u32(&mut reader, vtype)?);
                    continue;
                }
                _ => {}
            }
        }

        skip_gguf_value(&mut reader, vtype)?;
    }

    // Parse tensor table headers (metadata only; never reads tensor payload data!)
    let mut total_tensor_bytes: u64 = 0;
    let mut sparse_ple_bytes: u64 = 0;
    let mut embedding_bytes: u64 = 0;
    let mut tok_embd_bytes: u64 = 0;
    let mut tok_embd_dtype = String::new();
    let mut output_bytes: u64 = 0;
    let mut output_dtype = String::new();
    let mut moe_expert_bytes: u64 = 0;
    let mut vocab_from_tensor: Option<u32> = None;

    for _ in 0..n_tensors {
        let tname = reader.read_string()?;
        let ndims = reader.read_u32()?;
        if ndims > 8 {
            return Err(DaemonError::BadRequest(format!(
                "corrupt GGUF tensor ndims={ndims} for {tname}"
            )));
        }
        let mut dims = [1u64; 8];
        let mut nelems: u64 = 1;
        for d in dims.iter_mut().take(ndims as usize) {
            let v = reader.read_u64()?;
            *d = v;
            nelems = nelems.saturating_mul(v);
        }
        let raw_dtype = reader.read_u32()?;
        let _rel_offset = reader.read_u64()?;
        let nbytes = tensor_nbytes(raw_dtype, nelems);
        let (dt_name, _, _) = ggml_dtype_info(raw_dtype);

        total_tensor_bytes = total_tensor_bytes.saturating_add(nbytes);

        if tname == "per_layer_token_embd.weight" {
            sparse_ple_bytes = sparse_ple_bytes.saturating_add(nbytes);
        } else if tname == "token_embd.weight" {
            tok_embd_bytes = nbytes;
            tok_embd_dtype = dt_name.to_owned();
            embedding_bytes = embedding_bytes.saturating_add(nbytes);
            if ndims >= 2 {
                vocab_from_tensor = Some(dims[1].min(u64::from(u32::MAX)) as u32);
            }
        } else if tname == "output.weight" {
            output_bytes = nbytes;
            output_dtype = dt_name.to_owned();
            embedding_bytes = embedding_bytes.saturating_add(nbytes);
        } else if tname.contains("_exps.") || tname.contains(".experts.") {
            moe_expert_bytes = moe_expert_bytes.saturating_add(nbytes);
        }
    }

    let architecture = kv
        .architecture
        .unwrap_or_else(|| "llama".to_owned())
        .to_ascii_lowercase();
    let is_muse = architecture == "muse-glimmer" || architecture == "muse_glimmer";
    if is_muse && tok_embd_bytes > 0 {
        sparse_ple_bytes = sparse_ple_bytes.saturating_add(tok_embd_bytes);
    }
    let name = kv.name.unwrap_or_else(|| {
        path.file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&architecture)
            .to_owned()
    });
    let file_type_name = kv
        .file_type
        .map(|ft| gguf_file_type_name(ft).to_owned())
        .unwrap_or_else(|| infer_quant_from_filename(&name));

    let block_count = kv.block_count.unwrap_or(32);
    let embedding_length = kv.embedding_length.unwrap_or(4096);
    let head_count = kv.head_count.unwrap_or(32).max(1);
    let head_count_kv = kv.head_count_kv.unwrap_or(head_count).max(1);
    let key_length = kv
        .key_length
        .unwrap_or_else(|| (embedding_length / head_count).max(64));
    let key_length_swa = kv.key_length_swa.unwrap_or(key_length);
    let sliding_window = kv.sliding_window.unwrap_or(0);
    let shared_kv_layers = kv.shared_kv_layers.unwrap_or(0);
    let context_length = kv.context_length.unwrap_or(8192);
    let feed_forward_length = kv.feed_forward_length.unwrap_or(embedding_length * 4);
    let expert_count = kv.expert_count.unwrap_or(0);
    let expert_used_count = kv.expert_used_count.unwrap_or(0);
    let embedding_length_per_layer = kv.embedding_length_per_layer.unwrap_or(0);
    let vocab_size = kv.vocab_size.or(vocab_from_tensor).unwrap_or(32000);

    let is_swa_layer = if kv.sliding_window_pattern.len() == block_count as usize {
        kv.sliding_window_pattern
    } else {
        vec![false; block_count as usize]
    };

    let (lm_head_bytes, lm_head_dtype) = if output_bytes > 0 {
        (output_bytes, output_dtype)
    } else if !is_muse {
        (tok_embd_bytes, tok_embd_dtype)
    } else {
        (0, String::new())
    };

    // Fallback: if file had 0 tensor bytes recorded (synthetic minimal header), estimate from file size
    let effective_total_bytes = if total_tensor_bytes > 0 {
        total_tensor_bytes
    } else {
        file_size_bytes.saturating_sub(reader.pos as u64)
    };
    let active_compute_bytes = effective_total_bytes.saturating_sub(sparse_ple_bytes);

    Ok(GgufModelInspection {
        format: "gguf".to_owned(),
        gguf_version: version,
        path: path.to_path_buf(),
        architecture,
        name,
        file_type: kv.file_type,
        file_type_name,
        block_count,
        embedding_length,
        head_count,
        head_count_kv,
        key_length,
        key_length_swa,
        sliding_window,
        is_swa_layer,
        shared_kv_layers,
        context_length,
        feed_forward_length,
        expert_count,
        expert_used_count,
        embedding_length_per_layer,
        vocab_size,
        tensor_count: n_tensors,
        total_tensor_bytes: effective_total_bytes,
        sparse_ple_bytes,
        embedding_bytes,
        lm_head_bytes,
        lm_head_dtype,
        moe_expert_bytes,
        active_compute_bytes,
        file_size_bytes,
        inspect_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn infer_quant_from_filename(name: &str) -> String {
    let upper = name.to_ascii_uppercase();
    for tag in [
        "MUSE-VQ8", "VQ8", "IQ3_XXS", "IQ3_S", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M",
        "TQ2_0", "TQ1_0", "Q4_K_M", "Q4_K_S", "Q4_K", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0",
        "IQ4_XS", "IQ4_NL", "Q3_K_M", "Q2_K", "Q2_0", "BF16", "F16", "FP8",
    ] {
        if upper.contains(tag) {
            return tag.to_owned();
        }
    }
    "GGUF".to_owned()
}

// ============================================================================
// Official Model-Family Recommended Defaults Registry
// ============================================================================

/// Returns official vendor-recommended sampling and chat defaults for a model architecture + name.
///
/// Respects Sonic's default `recommended_thinking = false` preference while accurately reporting
/// `supports_thinking` for reasoning-capable families (Gemma 4, Qwen3, DeepSeek-R1, gpt-oss, etc.).
#[must_use]
pub fn recommended_sampling_for_model(
    architecture: &str,
    model_name: &str,
) -> ModelSamplingDefaults {
    let arch = architecture.trim().to_ascii_lowercase();
    let name = model_name.trim().to_ascii_lowercase();

    // 0. Muse-Glimmer-1.5 (temp=1.0, top_p=0.95, top_k=64; 32K recommended ctx; thinking OFF by default)
    if arch == "muse-glimmer"
        || arch == "muse_glimmer"
        || name.contains("muse-glimmer")
        || name.contains("muse_glimmer")
        || name.contains("muse glimmer")
    {
        return ModelSamplingDefaults {
            family: "muse-glimmer".to_owned(),
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking: true,
            recommended_thinking: false,
            recommended_max_output_tokens: 8192,
            recommended_ctx_k: 32,
            notes: "Muse-Glimmer-1.5 official baseline (temp=1.0, top_p=0.95, top_k=64); thinking OFF by default in Sonic with 0-VRAM streaming Vision + LoRA + EAGLE-3 support.".to_owned(),
        };
    }

    // 1. Gemma 4 (Google official baseline: temp=1.0, top_p=0.95, top_k=64; 128K native ctx)
    if arch == "gemma4"
        || arch == "gemma4-assistant"
        || name.contains("gemma-4")
        || name.contains("gemma4")
    {
        return ModelSamplingDefaults {
            family: "gemma4".to_owned(),
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking: true,
            recommended_thinking: false,
            recommended_max_output_tokens: 8192,
            recommended_ctx_k: 128,
            notes: "Google Gemma 4 official baseline (temp=1.0, top_p=0.95, top_k=64); thinking channels supported (OFF by default in Sonic) with native 128K SWA+shared-KV context.".to_owned(),
        };
    }

    // 2. OpenAI gpt-oss (Harmony format: temp=1.0, top_p=1.0, top_k=0)
    if arch.contains("gpt-oss")
        || arch.contains("gpt_oss")
        || arch.contains("gptoss")
        || name.contains("gpt-oss")
        || name.contains("gpt_oss")
        || name.contains("gptoss")
    {
        return ModelSamplingDefaults {
            family: "gpt-oss".to_owned(),
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking: true,
            recommended_thinking: false,
            recommended_max_output_tokens: 16384,
            recommended_ctx_k: 64,
            notes: "OpenAI gpt-oss official Harmony defaults (temp=1.0, top_p=1.0, top_k=0); lowering temp aggressively degrades reasoning quality.".to_owned(),
        };
    }

    // 3. Qwen3-Coder (Alibaba official non-thinking agentic coding defaults)
    if (arch.contains("qwen3") || name.contains("qwen3") || name.contains("qwen-3"))
        && name.contains("coder")
    {
        return ModelSamplingDefaults {
            family: "qwen3-coder".to_owned(),
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            repeat_penalty: 1.05,
            supports_thinking: true,
            recommended_thinking: false,
            recommended_max_output_tokens: 16384,
            recommended_ctx_k: 64,
            notes: "Qwen3-Coder official defaults (temp=0.7, top_p=0.8, top_k=20, repeat_penalty=1.05); tuned for direct non-thinking tool-calling & code edits.".to_owned(),
        };
    }

    // 4. Qwen3 (Alibaba official non-thinking instruct defaults; thinking mode uses temp=0.6/top_p=0.95)
    if arch.contains("qwen3") || name.contains("qwen3") || name.contains("qwen-3") {
        return ModelSamplingDefaults {
            family: "qwen3".to_owned(),
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking: true,
            recommended_thinking: false,
            recommended_max_output_tokens: 8192,
            recommended_ctx_k: 32,
            notes: "Qwen3 official non-thinking defaults (temp=0.7, top_p=0.8, top_k=20); switch to temp=0.6 / top_p=0.95 when enabling thinking mode.".to_owned(),
        };
    }

    // 5. Qwen2.5 (Alibaba official defaults)
    if arch.contains("qwen2")
        || name.contains("qwen2.5")
        || name.contains("qwen-2.5")
        || name.contains("qwen25")
    {
        return ModelSamplingDefaults {
            family: "qwen2.5".to_owned(),
            temperature: 0.7,
            top_p: 0.8,
            top_k: 20,
            min_p: 0.0,
            repeat_penalty: 1.05,
            supports_thinking: false,
            recommended_thinking: false,
            recommended_max_output_tokens: 8192,
            recommended_ctx_k: 32,
            notes: "Qwen2.5 / Qwen2.5-Coder official defaults (temp=0.7, top_p=0.8, top_k=20, repeat_penalty=1.05).".to_owned(),
        };
    }

    // 6. DeepSeek-R1 (DeepSeek official reasoning model defaults: temp=0.6, top_p=0.95)
    if (arch.contains("deepseek") || name.contains("deepseek"))
        && (name.contains("-r1")
            || name.contains("_r1")
            || name.contains(" r1")
            || name.ends_with("r1"))
    {
        return ModelSamplingDefaults {
            family: "deepseek-r1".to_owned(),
            temperature: 0.6,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking: true,
            recommended_thinking: false,
            recommended_max_output_tokens: 16384,
            recommended_ctx_k: 32,
            notes: "DeepSeek-R1 official sampling (temp=0.6, top_p=0.95); prevents greedy repetition loops while preserving reasoning coherence.".to_owned(),
        };
    }

    // 7. DeepSeek-V3 / V2.5 / DeepSeek-Coder
    if arch.contains("deepseek") || name.contains("deepseek") {
        let supports_thinking =
            name.contains("v3.1") || name.contains("v3.2") || name.contains("reasoner");
        return ModelSamplingDefaults {
            family: "deepseek-v3".to_owned(),
            temperature: 0.3,
            top_p: 0.95,
            top_k: 40,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking,
            recommended_thinking: false,
            recommended_max_output_tokens: 8192,
            recommended_ctx_k: 32,
            notes: "DeepSeek-V3 coding-balanced defaults (temp=0.3, top_p=0.95; DeepSeek recommends 0.0 for strict math/code and 1.0 for general analysis).".to_owned(),
        };
    }

    // 8. Devstral (Mistral AI coding agent models: official generation_config.json temp=0.15, min_p=0.01)
    if name.contains("devstral") {
        return ModelSamplingDefaults {
            family: "devstral".to_owned(),
            temperature: 0.15,
            top_p: 0.95,
            top_k: 0,
            min_p: 0.01,
            repeat_penalty: 1.0,
            supports_thinking: false,
            recommended_thinking: false,
            recommended_max_output_tokens: 8192,
            recommended_ctx_k: 64,
            notes: "Mistral Devstral official generation_config defaults (temp=0.15, min_p=0.01) calibrated for deterministic agentic coding and tool calls.".to_owned(),
        };
    }

    // 9. Mistral / Codestral / Mixtral / Magistral
    if arch.contains("mistral")
        || name.contains("mistral")
        || name.contains("codestral")
        || name.contains("mixtral")
        || name.contains("ministral")
        || name.contains("magistral")
    {
        let is_coder = name.contains("codestral");
        let is_reasoning = name.contains("magistral");
        return ModelSamplingDefaults {
            family: "mistral".to_owned(),
            temperature: if is_coder { 0.2 } else { 0.3 },
            top_p: 0.95,
            top_k: 0,
            min_p: 0.05,
            repeat_penalty: 1.0,
            supports_thinking: is_reasoning,
            recommended_thinking: false,
            recommended_max_output_tokens: 8192,
            recommended_ctx_k: 32,
            notes: "Mistral AI official low-temperature instruct/coding defaults (temp=0.2–0.3, top_p=0.95, min_p=0.05).".to_owned(),
        };
    }

    // 10. Microsoft Phi-4 (official temp=0.1, top_p=0.7; reasoning variants support thinking)
    if arch.contains("phi")
        || name.contains("phi-4")
        || name.contains("phi4")
        || name.contains("phi-3")
    {
        let is_reasoning = name.contains("reasoning") || name.contains("reason");
        return ModelSamplingDefaults {
            family: "phi4".to_owned(),
            temperature: if is_reasoning { 0.8 } else { 0.1 },
            top_p: if is_reasoning { 0.95 } else { 0.7 },
            top_k: 40,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking: is_reasoning,
            recommended_thinking: false,
            recommended_max_output_tokens: if is_reasoning { 8192 } else { 4096 },
            recommended_ctx_k: 16,
            notes: "Microsoft Phi-4 official defaults (temp=0.1, top_p=0.7 for instruct; temp=0.8/top_p=0.95 for phi-4-reasoning).".to_owned(),
        };
    }

    // 11. Meta Llama 3.1 / 3.2 / 3.3 (official temp=0.6, top_p=0.9)
    if arch == "llama"
        || name.contains("llama-3")
        || name.contains("llama3")
        || name.contains("llama 3")
    {
        return ModelSamplingDefaults {
            family: "llama3".to_owned(),
            temperature: 0.6,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking: false,
            recommended_thinking: false,
            recommended_max_output_tokens: 8192,
            recommended_ctx_k: 32,
            notes: "Meta Llama 3.1/3.2/3.3 official instruction defaults (temp=0.6, top_p=0.9); lower to 0.0–0.2 for strict extraction.".to_owned(),
        };
    }

    // 12. Gemma 3 / Gemma 2
    if arch.contains("gemma") || name.contains("gemma") {
        return ModelSamplingDefaults {
            family: "gemma".to_owned(),
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            min_p: 0.0,
            repeat_penalty: 1.0,
            supports_thinking: false,
            recommended_thinking: false,
            recommended_max_output_tokens: 4096,
            recommended_ctx_k: 32,
            notes: "Google Gemma 2/3 official baseline (temp=1.0, top_p=0.95, top_k=64)."
                .to_owned(),
        };
    }

    // Generic safe fallback
    ModelSamplingDefaults {
        family: "generic".to_owned(),
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        min_p: 0.05,
        repeat_penalty: 1.05,
        supports_thinking: false,
        recommended_thinking: false,
        recommended_max_output_tokens: 4096,
        recommended_ctx_k: 16,
        notes: "Balanced general-purpose sampling defaults (temp=0.7, top_p=0.9, top_k=40, min_p=0.05).".to_owned(),
    }
}

// ============================================================================
// Exact Paged KV Cache Math (matching `engine/src/kv_cache.cu`)
// ============================================================================

fn align_up(v: u64, align: u64) -> u64 {
    if align == 0 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KvDtypeKind {
    F16,
    Fp8,
    Q8,
    Q4,
}

impl KvDtypeKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
}

fn compute_single_kv_layer_bytes(
    n_kv_heads: u64,
    head_dim: u64,
    max_tokens: u64,
    dtype: KvDtypeKind,
) -> u64 {
    let max_pages = max_tokens.div_ceil(KV_PAGE_TOKENS);
    let head_row_bytes = match dtype {
        KvDtypeKind::F16 => head_dim.saturating_mul(2),
        KvDtypeKind::Fp8 | KvDtypeKind::Q8 => head_dim,
        KvDtypeKind::Q4 => head_dim / 2,
    };
    let raw_page = KV_PAGE_TOKENS
        .saturating_mul(n_kv_heads)
        .saturating_mul(head_row_bytes);
    let page_bytes = align_up(raw_page, KV_PAGE_ALIGN);
    let kv_pool_bytes = max_pages.saturating_mul(page_bytes).saturating_mul(2);

    let scale_bytes = match dtype {
        KvDtypeKind::F16 => 0,
        KvDtypeKind::Fp8 | KvDtypeKind::Q8 | KvDtypeKind::Q4 => {
            let scale_elems_per_page = KV_PAGE_TOKENS
                .saturating_mul(n_kv_heads)
                .saturating_mul((head_dim / 32).max(1));
            max_pages
                .saturating_mul(scale_elems_per_page)
                .saturating_mul(4)
                .saturating_mul(2)
        }
    };

    // Include GPU page table + LRU timestamps (`max_pages * 8` bytes)
    let meta_bytes = max_pages.saturating_mul(8);
    kv_pool_bytes
        .saturating_add(scale_bytes)
        .saturating_add(meta_bytes)
}

/// Computes exact VRAM KV cache bytes across F16, FP8_E4M3, Q8_0, and Q4_0 for `inspection`
/// at `ctx_tokens`, faithfully accounting for SWA ring windows and Gemma 4 shared KV layers.
#[must_use]
pub fn estimate_kv_cache_bytes(
    inspection: &GgufModelInspection,
    ctx_tokens: u32,
) -> KvCacheBytesEstimate {
    let ctx = u64::from(ctx_tokens.max(16));
    let n_layers = inspection.block_count as usize;
    let shared = (inspection.shared_kv_layers as usize).min(n_layers);
    let physical_count = n_layers.saturating_sub(shared).max(1);
    let n_kv_heads = u64::from(inspection.head_count_kv.max(1));
    let head_dim_global = u64::from(inspection.key_length.max(64));
    let head_dim_swa = u64::from(inspection.key_length_swa.max(64));
    let swa_window = u64::from(inspection.sliding_window);

    let mut swa_kv_layers: u32 = 0;
    let mut global_kv_layers: u32 = 0;
    let mut f16_bytes: u64 = 0;
    let mut fp8_bytes: u64 = 0;
    let mut q8_bytes: u64 = 0;
    let mut q4_bytes: u64 = 0;

    for il in 0..physical_count {
        let is_swa = inspection.is_swa_layer.get(il).copied().unwrap_or(false);
        let head_dim = if is_swa {
            head_dim_swa
        } else {
            head_dim_global
        };
        let max_tokens = if is_swa && swa_window > 0 && swa_window < ctx {
            // Exact match to `engine/src/kv_cache.cu`: 2048 ring at >=32K, 4096 ring below 32K
            let swa_extra = if ctx >= 32768 { 1536 } else { 3584 };
            let ring = align_up(swa_window + swa_extra, KV_PAGE_TOKENS);
            ctx.min(ring)
        } else {
            align_up(ctx, KV_PAGE_TOKENS)
        };

        if is_swa {
            swa_kv_layers += 1;
        } else {
            global_kv_layers += 1;
        }

        f16_bytes = f16_bytes.saturating_add(compute_single_kv_layer_bytes(
            n_kv_heads,
            head_dim,
            max_tokens,
            KvDtypeKind::F16,
        ));
        fp8_bytes = fp8_bytes.saturating_add(compute_single_kv_layer_bytes(
            n_kv_heads,
            head_dim,
            max_tokens,
            KvDtypeKind::Fp8,
        ));
        q8_bytes = q8_bytes.saturating_add(compute_single_kv_layer_bytes(
            n_kv_heads,
            head_dim,
            max_tokens,
            KvDtypeKind::Q8,
        ));
        q4_bytes = q4_bytes.saturating_add(compute_single_kv_layer_bytes(
            n_kv_heads,
            head_dim,
            max_tokens,
            KvDtypeKind::Q4,
        ));
    }

    KvCacheBytesEstimate {
        ctx_tokens: ctx as u32,
        physical_kv_layers: physical_count as u32,
        swa_kv_layers,
        global_kv_layers,
        f16_bytes,
        fp8_bytes,
        q8_bytes,
        q4_bytes,
        f16_bytes_per_token: f16_bytes / ctx.max(1),
        fp8_bytes_per_token: fp8_bytes / ctx.max(1),
        q8_bytes_per_token: q8_bytes / ctx.max(1),
        q4_bytes_per_token: q4_bytes / ctx.max(1),
    }
}

// ============================================================================
// Hardware-Aware CUDA Performance Auto-Tuner
// ============================================================================

/// Infers NVIDIA CUDA compute capability (`major * 10 + minor`) from a GPU product name.
#[must_use]
pub fn infer_cuda_sm_from_gpu_name(gpu_name: &str) -> u32 {
    let lower = gpu_name.to_ascii_lowercase();
    if lower.contains("rtx 50")
        || lower.contains("b100")
        || lower.contains("b200")
        || lower.contains("blackwell")
    {
        return 120;
    }
    if lower.contains("h100") || lower.contains("h200") || lower.contains("hopper") {
        return 90;
    }
    if lower.contains("rtx 40")
        || lower.contains("l40")
        || lower.contains("l4")
        || lower.contains("ada")
        || lower.contains("rtx 6000 ada")
        || lower.contains("rtx 4000 ada")
    {
        return 89;
    }
    if lower.contains("rtx 30")
        || lower.contains("a10")
        || lower.contains("a40")
        || lower.contains("a6000")
    {
        return 86;
    }
    if lower.contains("a100") || lower.contains("a30") {
        return 80;
    }
    if lower.contains("rtx 20")
        || lower.contains("t4")
        || lower.contains("1660")
        || lower.contains("1650")
    {
        return 75;
    }
    89
}

fn estimate_gpu_bandwidth_gbps(gpu_name: &str, vram_bytes: u64) -> f64 {
    let lower = gpu_name.to_ascii_lowercase();
    if lower.contains("5090") {
        1792.0
    } else if lower.contains("4090") {
        1008.0
    } else if lower.contains("5080") {
        960.0
    } else if lower.contains("4080") {
        736.0
    } else if lower.contains("4070 ti") || lower.contains("4070 super") || lower.contains("4070") {
        504.0
    } else if lower.contains("4060 ti") {
        288.0
    } else if lower.contains("4060") {
        272.0
    } else if lower.contains("3090") {
        936.0
    } else if lower.contains("3080") {
        760.0
    } else if lower.contains("3060") {
        360.0
    } else if lower.contains("h100") || lower.contains("h200") {
        3350.0
    } else if lower.contains("a100") {
        2039.0
    } else if vram_bytes >= 24 * GIB {
        900.0
    } else if vram_bytes >= 16 * GIB {
        500.0
    } else {
        272.0
    }
}

#[derive(Debug, Default)]
struct DiscoveredCompanions {
    mmproj_bytes: Option<u64>,
    mtp_bytes: Option<u64>,
    lora_bytes: Option<u64>,
    lora_path: Option<PathBuf>,
    eagle_bytes: Option<u64>,
    eagle_path: Option<PathBuf>,
}

fn discover_companions(model_path: &Path) -> DiscoveredCompanions {
    let mut out = DiscoveredCompanions::default();
    let dir = if model_path.is_dir() {
        model_path
    } else {
        match model_path.parent() {
            Some(p) => p,
            None => return out,
        }
    };
    let canon_model = fs::canonicalize(model_path).ok();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if let Some(ref cm) = canon_model
                && fs::canonicalize(&p).ok().as_ref() == Some(cm)
            {
                continue;
            }
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            let fname = p
                .file_name()
                .and_then(|f| f.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
            if sz == 0 {
                continue;
            }
            if ext == "gguf" {
                if out.mmproj_bytes.is_none() && fname.contains("mmproj") {
                    out.mmproj_bytes = Some(sz);
                } else if out.mtp_bytes.is_none() && fname.contains("mtp") {
                    out.mtp_bytes = Some(sz);
                } else if out.lora_bytes.is_none() && fname.contains("lora") {
                    out.lora_bytes = Some(sz);
                    out.lora_path = Some(p);
                }
            } else if ext == "bin" && out.eagle_bytes.is_none() && fname.contains("eagle") {
                out.eagle_bytes = Some(sz);
                out.eagle_path = Some(p);
            }
        }
    }
    out
}

fn estimate_lm_head_q4_savings(inspection: &GgufModelInspection) -> u64 {
    if inspection.lm_head_bytes == 0 {
        return 0;
    }
    match inspection.lm_head_dtype.as_str() {
        "F32" => inspection.lm_head_bytes * 85 / 100,
        "F16" | "BF16" => inspection.lm_head_bytes * 72 / 100,
        "Q8_0" | "Q8_1" | "Q8_K" => inspection.lm_head_bytes * 47 / 100,
        "Q6_K" => inspection.lm_head_bytes * 315 / 1000,
        "Q5_K" | "Q5_0" | "Q5_1" => inspection.lm_head_bytes * 18 / 100,
        _ => 0,
    }
}

fn bytes_to_mib(bytes: u64) -> f64 {
    (bytes as f64) / (MIB as f64)
}

fn kv_bytes_for(est: &KvCacheBytesEstimate, kind: KvDtypeKind) -> u64 {
    match kind {
        KvDtypeKind::F16 => est.f16_bytes,
        KvDtypeKind::Fp8 => est.fp8_bytes,
        KvDtypeKind::Q8 => est.q8_bytes,
        KvDtypeKind::Q4 => est.q4_bytes,
    }
}

/// Computes the optimal hardware-fit CUDA configuration and official recommended sampling defaults
/// for a local GGUF or Safetensors model.
pub fn auto_tune_local_model(req: &AutoTuneRequest) -> DaemonResult<AutoTunePlan> {
    let inspection = inspect_gguf_header(&req.model_path)?;
    Ok(auto_tune_from_inspection(&inspection, req))
}

/// Pure computation core for [`auto_tune_local_model`], usable directly with an already-inspected
/// [`GgufModelInspection`] (e.g. unit tests or cached catalog entries).
#[must_use]
pub fn auto_tune_from_inspection(
    inspection: &GgufModelInspection,
    req: &AutoTuneRequest,
) -> AutoTunePlan {
    let sampling = recommended_sampling_for_model(&inspection.architecture, &inspection.name);
    let cuda_sm = req
        .cuda_sm
        .unwrap_or_else(|| infer_cuda_sm_from_gpu_name(&req.hardware.gpu_name));
    let is_windows = req.is_windows.unwrap_or(cfg!(target_os = "windows"));
    let is_muse =
        inspection.architecture == "muse-glimmer" || inspection.architecture == "muse_glimmer";
    let os_reserve = match (is_muse, is_windows) {
        (true, true) => MUSE_WINDOWS_WDDM_RESERVE_BYTES,
        (true, false) => MUSE_LINUX_OS_RESERVE_BYTES,
        (false, true) => WINDOWS_WDDM_RESERVE_BYTES,
        (false, false) => LINUX_OS_RESERVE_BYTES,
    };

    let gpu_vram = req.hardware.vram_bytes.max(1);
    let usable_vram = gpu_vram.saturating_sub(os_reserve);
    let ram_budget = req.hardware.ram_bytes.saturating_mul(65) / 100;

    let scratch_bytes = if is_muse {
        MUSE_CUDA_SCRATCH_BYTES
    } else if inspection.active_compute_bytes < GIB {
        192 * MIB
    } else if inspection.active_compute_bytes > 24 * GIB {
        512 * MIB
    } else {
        BASE_CUDA_SCRATCH_BYTES
    };

    // Auto-discover sibling companion sizes if caller did not supply them
    let disc = discover_companions(&req.model_path);
    let mmproj_file_bytes = req.mmproj_size_bytes.or(disc.mmproj_bytes).unwrap_or(0);
    let mtp_file_bytes = req.mtp_size_bytes.or(disc.mtp_bytes).unwrap_or(0);
    let lora_vram_bytes = disc
        .lora_bytes
        .map(|sz| {
            sz.saturating_mul(2)
                .saturating_add(LORA_SCRATCH_OVERHEAD_BYTES)
        })
        .unwrap_or(0);
    let eagle_vram_bytes = if is_muse {
        disc.eagle_bytes
            .map(|sz| sz.saturating_add(EAGLE_SCRATCH_OVERHEAD_BYTES))
            .unwrap_or(0)
    } else {
        0
    };

    let vision_enabled = req.load_vision && mmproj_file_bytes > 0;
    // Muse-Glimmer Vision uses zero-cuBLAS 0-VRAM ping-pong tensor-slice streaming (0 persistent MiB!)
    let vision_vram_bytes = if vision_enabled && !is_muse {
        mmproj_file_bytes.saturating_add(MMPROJ_SCRATCH_OVERHEAD_BYTES)
    } else {
        0
    };

    let is_gemma4 = inspection.architecture == "gemma4";
    let mtp_candidate = match req.want_mtp {
        Some(true) => is_gemma4 || mtp_file_bytes > 0 || (is_muse && eagle_vram_bytes > 0),
        Some(false) => false,
        None => (is_gemma4 && mtp_file_bytes > 0) || (is_muse && eagle_vram_bytes > 0),
    };
    let mtp_vram_bytes = if mtp_candidate {
        if is_muse && eagle_vram_bytes > 0 {
            eagle_vram_bytes
        } else {
            let base = if mtp_file_bytes > 0 {
                mtp_file_bytes
            } else {
                172 * MIB
            };
            base.saturating_add(MTP_SCRATCH_OVERHEAD_BYTES)
        }
    } else {
        0
    };

    let model_max_ctx = inspection.context_length.max(2048);
    let requested_ctx = req
        .target_ctx_k
        .map(|k| k.saturating_mul(1024))
        .unwrap_or_else(|| sampling.recommended_ctx_k.saturating_mul(1024))
        .clamp(2048, model_max_ctx);

    let lm_head_q4_savings = estimate_lm_head_q4_savings(inspection);
    let mut reasons = Vec::new();

    // Candidate contexts stepping down cleanly only if VRAM cannot hold the requested context
    let mut ctx_candidates = vec![requested_ctx];
    for step in [131_072u32, 65_536, 32_768, 16_384, 8_192, 4_096, 2_048] {
        if step < requested_ctx && step <= model_max_ctx {
            ctx_candidates.push(step);
        }
    }

    let overhead_with_mtp = scratch_bytes
        .saturating_add(vision_vram_bytes)
        .saturating_add(lora_vram_bytes)
        .saturating_add(mtp_vram_bytes);

    // Pick context + KV dtype + lm_head_q4 + tier
    let mut chosen_ctx = *ctx_candidates.last().unwrap_or(&4096);
    let mut chosen_kv_kind = KvDtypeKind::Q4;
    let mut chosen_kv_est = estimate_kv_cache_bytes(inspection, chosen_ctx);
    let mut chosen_lm_head_q4 = false;
    let mut chosen_mtp = mtp_candidate;
    let mut all_compute_in_vram = false;
    let mut all_weights_in_vram = false;

    for &cand_ctx in &ctx_candidates {
        let kv_est = estimate_kv_cache_bytes(inspection, cand_ctx);
        let base_compute_vram = inspection
            .active_compute_bytes
            .saturating_add(overhead_with_mtp);

        // Determine if all compute weights fit in VRAM with at least Q4 KV (with or without lm_head_q4)
        let fits_compute_no_q4 = base_compute_vram.saturating_add(kv_est.q4_bytes) <= usable_vram;
        let fits_compute_with_q4 = base_compute_vram
            .saturating_sub(lm_head_q4_savings)
            .saturating_add(kv_est.q4_bytes)
            <= usable_vram;

        if fits_compute_no_q4 || fits_compute_with_q4 {
            all_compute_in_vram = true;
            chosen_ctx = cand_ctx;
            chosen_kv_est = kv_est;

            // Check whether full weights (including sparse PLE) fit in VRAM
            let full_base = inspection
                .total_tensor_bytes
                .saturating_add(overhead_with_mtp);
            let kv_budget_compute = usable_vram.saturating_sub(base_compute_vram);

            // Pick fastest safe KV dtype for this context & GPU SM
            chosen_kv_kind = select_optimal_kv_dtype(
                cand_ctx,
                gpu_vram,
                cuda_sm,
                &chosen_kv_est,
                if fits_compute_no_q4 {
                    kv_budget_compute
                } else {
                    kv_budget_compute.saturating_add(lm_head_q4_savings)
                },
            );
            let kv_bytes = kv_bytes_for(&chosen_kv_est, chosen_kv_kind);

            // Enable `lm_head_q4` when needed to fit or when remaining VRAM headroom is tight (< 512 MiB)
            let used_no_q4 = base_compute_vram.saturating_add(kv_bytes);
            if lm_head_q4_savings >= 64 * MIB
                && (used_no_q4 > usable_vram || usable_vram.saturating_sub(used_no_q4) < 512 * MIB)
            {
                chosen_lm_head_q4 = true;
            }

            let effective_full = full_base
                .saturating_sub(if chosen_lm_head_q4 {
                    lm_head_q4_savings
                } else {
                    0
                })
                .saturating_add(kv_bytes);
            // For Gemma 4 massive sparse PLE tables (~1.5-2.3 GiB), keep PLE in pinned RAM via
            // `gpu_ram` on <= 12 GiB GPUs (or whenever keeping PLE in VRAM leaves < 2 GiB spare),
            // preserving 100% VRAM compute residency + CUDA Graphs with zero decode slowdown!
            let prefer_ple_ram_offload = inspection.sparse_ple_bytes >= 512 * MIB
                && inspection.sparse_ple_bytes <= ram_budget
                && (gpu_vram <= 12 * GIB || usable_vram.saturating_sub(effective_full) < 2 * GIB);
            all_weights_in_vram = effective_full <= usable_vram && !prefer_ple_ram_offload;
            break;
        }
    }

    // If active compute weights did not fit at all, compute layers will stream/offload via RAM or NVMe.
    // Still pick a sensible context + KV dtype fitting comfortably alongside resident hot layers.
    if !all_compute_in_vram {
        chosen_ctx = requested_ctx.min(32_768);
        chosen_kv_est = estimate_kv_cache_bytes(inspection, chosen_ctx);
        // Reserve at least 35% of usable VRAM for hot compute layers; cap KV to <= 30% of usable VRAM
        let max_kv_for_offload = usable_vram.saturating_mul(30) / 100;
        for &cand_ctx in &ctx_candidates {
            let est = estimate_kv_cache_bytes(inspection, cand_ctx);
            if est.q4_bytes <= max_kv_for_offload {
                chosen_ctx = cand_ctx;
                chosen_kv_est = est;
                break;
            }
        }
        chosen_kv_kind = select_optimal_kv_dtype(
            chosen_ctx,
            gpu_vram,
            cuda_sm,
            &chosen_kv_est,
            max_kv_for_offload,
        );
        chosen_lm_head_q4 = lm_head_q4_savings >= 64 * MIB;
        if mtp_vram_bytes > usable_vram / 8 {
            chosen_mtp = false;
        }
    }

    let chosen_kv_bytes = kv_bytes_for(&chosen_kv_est, chosen_kv_kind);
    let actual_lm_head_saved = if chosen_lm_head_q4 {
        lm_head_q4_savings
    } else {
        0
    };
    let effective_mtp_vram = if chosen_mtp { mtp_vram_bytes } else { 0 };
    let effective_overhead = scratch_bytes
        .saturating_add(vision_vram_bytes)
        .saturating_add(lora_vram_bytes)
        .saturating_add(effective_mtp_vram);

    // Select fastest safe memory tier: gpu_only > gpu_ram > gpu_ram_nvme / gpu_nvme
    let (tier, resident_weights_vram, estimated_ram_bytes) = if all_weights_in_vram {
        let w = inspection
            .total_tensor_bytes
            .saturating_sub(actual_lm_head_saved);
        ("gpu_only".to_owned(), w, 0u64)
    } else if all_compute_in_vram && inspection.sparse_ple_bytes <= ram_budget {
        let w = inspection
            .active_compute_bytes
            .saturating_sub(actual_lm_head_saved);
        ("gpu_ram".to_owned(), w, inspection.sparse_ple_bytes)
    } else if inspection.total_tensor_bytes <= usable_vram.saturating_add(ram_budget) {
        let avail_for_weights =
            usable_vram.saturating_sub(effective_overhead.saturating_add(chosen_kv_bytes));
        let in_vram = inspection.total_tensor_bytes.min(avail_for_weights);
        let in_ram = inspection.total_tensor_bytes.saturating_sub(in_vram);
        ("gpu_ram".to_owned(), in_vram, in_ram)
    } else if req.hardware.ram_bytes >= 16 * GIB {
        let avail_for_weights =
            usable_vram.saturating_sub(effective_overhead.saturating_add(chosen_kv_bytes));
        let in_vram = inspection.total_tensor_bytes.min(avail_for_weights);
        let in_ram = inspection
            .total_tensor_bytes
            .saturating_sub(in_vram)
            .min(ram_budget);
        ("gpu_ram_nvme".to_owned(), in_vram, in_ram)
    } else {
        let avail_for_weights =
            usable_vram.saturating_sub(effective_overhead.saturating_add(chosen_kv_bytes));
        let in_vram = inspection.total_tensor_bytes.min(avail_for_weights);
        ("gpu_nvme".to_owned(), in_vram, 512 * MIB)
    };

    let use_cuda_graphs = all_compute_in_vram && cuda_sm >= 75;
    let use_flash_attention = cuda_sm >= 75;
    let use_mtp_tree = chosen_mtp && all_compute_in_vram;

    let total_vram_used = resident_weights_vram
        .saturating_add(chosen_kv_bytes)
        .saturating_add(effective_overhead);
    let remaining_headroom = usable_vram.saturating_sub(total_vram_used);

    // Bandwidth-based indicative decode tok/s estimate
    let gpu_bw_gbps = estimate_gpu_bandwidth_gbps(&req.hardware.gpu_name, gpu_vram);
    let active_gb = if inspection.expert_count > 0 && inspection.expert_used_count > 0 {
        let active_frac =
            f64::from(inspection.expert_used_count) / f64::from(inspection.expert_count);
        let dense_bytes = inspection
            .active_compute_bytes
            .saturating_sub(inspection.moe_expert_bytes);
        let active_exp = (inspection.moe_expert_bytes as f64) * active_frac;
        ((dense_bytes as f64) + active_exp).max(256.0 * (MIB as f64)) / (GIB as f64)
    } else {
        (inspection.active_compute_bytes.max(256 * MIB) as f64) / (GIB as f64)
    };
    let mut est_tps = (gpu_bw_gbps * 0.72) / active_gb;
    if !all_compute_in_vram {
        est_tps *= match tier.as_str() {
            "gpu_ram" => 0.24,
            "gpu_ram_nvme" => 0.14,
            _ => 0.08,
        };
    }
    if use_mtp_tree {
        est_tps *= 1.9;
    }
    if chosen_ctx >= 65_536 {
        est_tps *= match chosen_kv_kind {
            KvDtypeKind::Q4 => 0.88,
            KvDtypeKind::Fp8 | KvDtypeKind::Q8 => 0.72,
            KvDtypeKind::F16 => 0.55,
        };
    }
    let estimated_tok_per_sec = (est_tps * 10.0).round() / 10.0;

    let estimated_tok_s_tier = if estimated_tok_per_sec >= 120.0 {
        "ultra"
    } else if estimated_tok_per_sec >= 55.0 {
        "fast"
    } else if estimated_tok_per_sec >= 20.0 {
        "balanced"
    } else {
        "streaming"
    }
    .to_owned();

    // Build concise plain-English reasons
    reasons.push(format!(
        "Inspected {} ({}, {} layers, {} KV heads, {}) in {:.2} ms.",
        inspection.name,
        inspection.architecture,
        inspection.block_count,
        inspection.head_count_kv,
        inspection.file_type_name,
        inspection.inspect_ms
    ));
    if inspection.sparse_ple_bytes > 0 && tier == "gpu_ram" {
        reasons.push(format!(
            "Selected tier=gpu_ram: offloads {:.0} MiB sparse PLE table to pinned RAM so all {:.0} MiB compute weights stay 100% VRAM-resident with CUDA Graphs.",
            bytes_to_mib(inspection.sparse_ple_bytes),
            bytes_to_mib(resident_weights_vram)
        ));
    } else if tier == "gpu_only" {
        reasons.push(format!(
            "Selected tier=gpu_only: full {:.0} MiB model + KV cache fits directly in {:.0} MiB usable VRAM on {} (sm_{}).",
            bytes_to_mib(resident_weights_vram),
            bytes_to_mib(usable_vram),
            req.hardware.gpu_name,
            cuda_sm
        ));
    } else {
        reasons.push(format!(
            "Selected tier={tier}: model ({:.0} MiB) exceeds {:.0} MiB usable VRAM; streaming overflow via {}.",
            bytes_to_mib(inspection.total_tensor_bytes),
            bytes_to_mib(usable_vram),
            if tier == "gpu_ram" { "system RAM" } else { "RAM + Direct NVMe" }
        ));
    }
    if chosen_ctx < requested_ctx {
        reasons.push(format!(
            "Stepped context down from {} to {} tokens to stay within safe VRAM reserve ({:.0} MiB {} OS reserve).",
            requested_ctx,
            chosen_ctx,
            bytes_to_mib(os_reserve),
            if is_windows { "Windows WDDM" } else { "Linux" }
        ));
    }
    reasons.push(format!(
        "Selected kv_dtype={} at {} ctx ({:.0} MiB across {} physical KV layers: {} SWA + {} global).",
        chosen_kv_kind.as_str(),
        chosen_ctx,
        bytes_to_mib(chosen_kv_bytes),
        chosen_kv_est.physical_kv_layers,
        chosen_kv_est.swa_kv_layers,
        chosen_kv_est.global_kv_layers
    ));
    if chosen_lm_head_q4 {
        reasons.push(format!(
            "Enabled --lm-head-q4 to save {:.0} MiB VRAM and accelerate M=1 LM head projection under tight VRAM headroom.",
            bytes_to_mib(actual_lm_head_saved)
        ));
    }
    if use_mtp_tree {
        reasons.push(
            "Enabled MTP + Speculative Tree verification for ~1.9x lossless decode acceleration."
                .to_owned(),
        );
    }
    reasons.push(format!(
        "Applied official {} sampling defaults (temp={}, top_p={}, top_k={}, thinking={}).",
        sampling.family,
        sampling.temperature,
        sampling.top_p,
        sampling.top_k,
        if sampling.recommended_thinking {
            "on"
        } else {
            "off"
        }
    ));

    // Construct ready-to-use `sonic-server` CLI args
    let mut server_args = vec![
        "--model".to_owned(),
        req.model_path.display().to_string(),
        "--tier".to_owned(),
        tier.clone(),
        "--kv-dtype".to_owned(),
        chosen_kv_kind.as_str().to_owned(),
        "--ctx".to_owned(),
        chosen_ctx.to_string(),
    ];
    if chosen_lm_head_q4 {
        server_args.push("--lm-head-q4".to_owned());
    }
    if !vision_enabled {
        server_args.push("--no-mmproj".to_owned());
    }
    if let Some(ref lora) = disc.lora_path {
        server_args.push("--lora".to_owned());
        server_args.push(lora.display().to_string());
    }
    if is_muse {
        if let Some(ref eagle) = disc.eagle_path
            && use_mtp_tree
        {
            server_args.push("--eagle".to_owned());
            server_args.push(eagle.display().to_string());
        } else if !use_mtp_tree {
            server_args.push("--no-eagle".to_owned());
            server_args.push("--no-spec".to_owned());
        }
    } else if !use_mtp_tree {
        server_args.push("--no-spec".to_owned());
    }
    if !sampling.recommended_thinking {
        server_args.push("--no-thinking".to_owned());
    }

    let vram_breakdown = VramBreakdownMib {
        compute_weights_mib: bytes_to_mib(resident_weights_vram),
        kv_cache_mib: bytes_to_mib(chosen_kv_bytes),
        activation_scratch_mib: bytes_to_mib(scratch_bytes),
        vision_mmproj_mib: bytes_to_mib(vision_vram_bytes),
        mtp_drafter_mib: bytes_to_mib(effective_mtp_vram),
        os_safety_reserve_mib: bytes_to_mib(os_reserve),
        lm_head_q4_saved_mib: bytes_to_mib(actual_lm_head_saved),
        total_estimated_vram_mib: bytes_to_mib(total_vram_used),
        gpu_total_vram_mib: bytes_to_mib(gpu_vram),
        remaining_headroom_mib: bytes_to_mib(remaining_headroom),
    };

    AutoTunePlan {
        inspection: inspection.clone(),
        sampling,
        kv_estimate: chosen_kv_est,
        vram_breakdown,
        cuda_sm,
        tier,
        kv_dtype: chosen_kv_kind.as_str().to_owned(),
        ctx_tokens: chosen_ctx,
        use_mtp_tree,
        use_cuda_graphs,
        use_flash_attention,
        lm_head_q4: chosen_lm_head_q4,
        vision_enabled,
        estimated_vram_mib: bytes_to_mib(total_vram_used),
        estimated_ram_mib: bytes_to_mib(estimated_ram_bytes),
        estimated_tok_per_sec,
        estimated_tok_s_tier,
        server_args,
        reasons,
    }
}

fn select_optimal_kv_dtype(
    ctx_tokens: u32,
    gpu_vram: u64,
    cuda_sm: u32,
    kv_est: &KvCacheBytesEstimate,
    kv_budget: u64,
) -> KvDtypeKind {
    // At 64K-128K on <= 12 GiB GPUs (e.g. RTX 4060 8 GiB), Q4_0 KV maximizes GDDR6 bandwidth & headroom
    if ctx_tokens >= 65_536 && (gpu_vram <= 12 * GIB || kv_est.fp8_bytes > kv_budget) {
        return KvDtypeKind::Q4;
    }

    if ctx_tokens >= 16_384 {
        if cuda_sm >= 89 && kv_est.fp8_bytes <= kv_budget {
            return KvDtypeKind::Fp8;
        }
        if kv_est.q8_bytes <= kv_budget {
            return KvDtypeKind::Q8;
        }
        return KvDtypeKind::Q4;
    }

    // Short context (< 16K): prefer lossless F16 when comfortable headroom exists
    if kv_est.f16_bytes <= kv_budget && kv_budget.saturating_sub(kv_est.f16_bytes) >= 512 * MIB {
        return KvDtypeKind::F16;
    }
    if cuda_sm >= 89 && kv_est.fp8_bytes <= kv_budget {
        return KvDtypeKind::Fp8;
    }
    if kv_est.q8_bytes <= kv_budget {
        return KvDtypeKind::Q8;
    }
    KvDtypeKind::Q4
}

// ============================================================================
// Unit & Real-GGUF Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn write_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_gguf_str(buf, v);
    }

    fn write_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn write_kv_bool_array(buf: &mut Vec<u8>, k: &str, vals: &[bool]) {
        write_gguf_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &b in vals {
            buf.push(u8::from(b));
        }
    }

    fn write_tensor_hdr(buf: &mut Vec<u8>, name: &str, dims: &[u64], raw_dtype: u32, offset: u64) {
        write_gguf_str(buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&raw_dtype.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
    }

    fn temp_test_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sonic_autotune_test_{label}_{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn build_synthetic_gemma4_gguf(path: &Path) {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
        buf.extend_from_slice(&14u64.to_le_bytes()); // 14 kv entries

        write_kv_str(&mut buf, "general.architecture", "gemma4");
        write_kv_str(&mut buf, "general.name", "Gemma-4-E4B-it-Synthetic");
        write_kv_u32(&mut buf, "general.file_type", 15); // Q4_K_M
        write_kv_u32(&mut buf, "gemma4.block_count", 42);
        write_kv_u32(&mut buf, "gemma4.embedding_length", 2560);
        write_kv_u32(&mut buf, "gemma4.attention.head_count", 8);
        write_kv_u32(&mut buf, "gemma4.attention.head_count_kv", 2);
        write_kv_u32(&mut buf, "gemma4.attention.key_length", 512);
        write_kv_u32(&mut buf, "gemma4.attention.key_length_swa", 256);
        write_kv_u32(&mut buf, "gemma4.attention.sliding_window", 512);
        write_kv_u32(&mut buf, "gemma4.attention.shared_kv_layers", 18);
        write_kv_u32(&mut buf, "gemma4.context_length", 131_072);
        write_kv_u32(&mut buf, "gemma4.feed_forward_length", 10240);
        write_kv_u32(&mut buf, "gemma4.embedding_length_per_layer_input", 256);

        // 1: token_embd.weight [2560, 262144] Q6_K (~550 MiB)
        write_tensor_hdr(&mut buf, "token_embd.weight", &[2560, 262_144], 14, 0);
        // 2: per_layer_token_embd.weight [10752, 262144] Q4_0 (~1.58 GiB)
        write_tensor_hdr(
            &mut buf,
            "per_layer_token_embd.weight",
            &[10_752, 262_144],
            2,
            1024,
        );
        // 3: synthetic aggregate compute block [2560, 1_572_864] Q4_K (~2.26 GiB)
        write_tensor_hdr(
            &mut buf,
            "blk.0.ffn_gate.weight",
            &[2560, 1_572_864],
            12,
            2048,
        );

        let mut f = File::create(path).expect("create synthetic gguf");
        f.write_all(&buf).expect("write synthetic gguf");
    }

    #[test]
    fn inspects_synthetic_gguf_v3_and_auto_tunes_gemma4_on_rtx4060_128k() {
        let dir = temp_test_dir("gemma4_synth");
        let model_path = dir.join("gemma4-e4b.gguf");
        build_synthetic_gemma4_gguf(&model_path);

        let insp = inspect_gguf_header(&model_path).expect("inspect synthetic gguf");
        assert_eq!(insp.format, "gguf");
        assert_eq!(insp.gguf_version, 3);
        assert_eq!(insp.architecture, "gemma4");
        assert_eq!(insp.block_count, 42);
        assert_eq!(insp.head_count_kv, 2);
        assert_eq!(insp.key_length, 512);
        assert_eq!(insp.key_length_swa, 256);
        assert_eq!(insp.sliding_window, 512);
        assert_eq!(insp.shared_kv_layers, 18);
        assert_eq!(insp.context_length, 131_072);
        assert_eq!(insp.embedding_length_per_layer, 256);
        assert!(insp.sparse_ple_bytes > 1_400 * MIB);
        assert!(insp.active_compute_bytes > 2_500 * MIB);
        assert!(insp.active_compute_bytes < insp.total_tensor_bytes);

        let mut req = AutoTuneRequest::new(&model_path, HardwareProfile::default());
        req.target_ctx_k = Some(128);
        req.want_mtp = Some(true);
        req.mtp_size_bytes = Some(171_784_672);
        req.is_windows = Some(true);

        // Give exact Gemma 4 SWA pattern (5 SWA + 1 Global repeating across 42 layers)
        let mut insp_swa = insp.clone();
        insp_swa.is_swa_layer = (0..42).map(|i| (i % 6) != 5).collect();

        let plan = auto_tune_from_inspection(&insp_swa, &req);
        assert_eq!(plan.tier, "gpu_ram");
        assert_eq!(plan.kv_dtype, "q4");
        assert_eq!(plan.ctx_tokens, 131_072);
        assert!(plan.use_mtp_tree);
        assert!(plan.use_cuda_graphs);
        assert!(plan.use_flash_attention);
        assert_eq!(plan.sampling.family, "gemma4");
        assert!((plan.sampling.temperature - 1.0).abs() < 1e-5);
        assert!((plan.sampling.top_p - 0.95).abs() < 1e-5);
        assert_eq!(plan.sampling.top_k, 64);
        assert!(plan.sampling.supports_thinking);
        assert!(!plan.sampling.recommended_thinking);
        // Exact Gemma 4 128K Q4 KV: 4 global * 160 MiB + 20 SWA * 1.25 MiB = 665 MiB (+ tiny metadata)
        assert!(plan.kv_estimate.q4_bytes >= 660 * MIB && plan.kv_estimate.q4_bytes <= 675 * MIB);
        assert!(
            plan.kv_estimate.fp8_bytes >= 1_190 * MIB && plan.kv_estimate.fp8_bytes <= 1_210 * MIB
        );
        assert!(
            plan.kv_estimate.f16_bytes >= 2_120 * MIB && plan.kv_estimate.f16_bytes <= 2_140 * MIB
        );
        assert!(!plan.reasons.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspects_safetensors_config_json_including_nested_text_config() {
        let dir = temp_test_dir("safetensors");
        let cfg_json = r#"{
            "model_type": "gemma4",
            "architectures": ["Gemma4ForConditionalGeneration"],
            "text_config": {
                "model_type": "gemma4_text",
                "num_hidden_layers": 42,
                "hidden_size": 2560,
                "intermediate_size": 10240,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "global_head_dim": 512,
                "sliding_window": 512,
                "num_kv_shared_layers": 18,
                "max_position_embeddings": 131072,
                "hidden_size_per_layer_input": 256,
                "vocab_size": 262144,
                "tie_word_embeddings": true,
                "torch_dtype": "bfloat16"
            }
        }"#;
        fs::write(dir.join("config.json"), cfg_json).expect("write config.json");
        fs::write(
            dir.join("model-00001-of-00001.safetensors"),
            vec![0u8; 4096],
        )
        .expect("write safetensors");

        let insp = inspect_gguf_header(&dir).expect("inspect safetensors dir");
        assert_eq!(insp.format, "safetensors");
        assert_eq!(insp.architecture, "gemma4");
        assert_eq!(insp.block_count, 42);
        assert_eq!(insp.head_count_kv, 2);
        assert_eq!(insp.key_length, 256);
        assert_eq!(insp.shared_kv_layers, 18);
        assert_eq!(insp.embedding_length_per_layer, 256);
        assert_eq!(insp.file_type_name, "BF16");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn official_sampling_registry_covers_all_required_families() {
        let cases = [
            (
                "gemma4",
                "Huihui-gemma-4-E4B-it",
                "gemma4",
                1.0,
                0.95,
                64,
                true,
            ),
            (
                "qwen3",
                "Qwen3-Coder-30B-A3B-Instruct",
                "qwen3-coder",
                0.7,
                0.8,
                20,
                true,
            ),
            ("qwen3", "Qwen3-8B-Instruct", "qwen3", 0.7, 0.8, 20, true),
            (
                "qwen2",
                "Qwen2.5-Coder-7B-Instruct",
                "qwen2.5",
                0.7,
                0.8,
                20,
                false,
            ),
            (
                "llama",
                "Meta-Llama-3.3-70B-Instruct",
                "llama3",
                0.6,
                0.9,
                40,
                false,
            ),
            (
                "deepseek2",
                "DeepSeek-R1-Distill-Qwen-14B",
                "deepseek-r1",
                0.6,
                0.95,
                40,
                true,
            ),
            (
                "deepseek2",
                "DeepSeek-V3-0324",
                "deepseek-v3",
                0.3,
                0.95,
                40,
                false,
            ),
            (
                "mistral",
                "Devstral-Small-2-24B-Instruct",
                "devstral",
                0.15,
                0.95,
                0,
                false,
            ),
            (
                "mistral",
                "Mistral-Small-3.1-24B",
                "mistral",
                0.3,
                0.95,
                0,
                false,
            ),
            ("phi3", "microsoft-phi-4-14B", "phi4", 0.1, 0.7, 40, false),
            (
                "gpt-oss",
                "openai-gpt-oss-20b",
                "gpt-oss",
                1.0,
                1.0,
                0,
                true,
            ),
        ];

        for (arch, name, fam, temp, top_p, top_k, supports_think) in cases {
            let d = recommended_sampling_for_model(arch, name);
            assert_eq!(d.family, fam, "family mismatch for {name}");
            assert!(
                (d.temperature - temp).abs() < 1e-4,
                "temp mismatch for {name}"
            );
            assert!((d.top_p - top_p).abs() < 1e-4, "top_p mismatch for {name}");
            assert_eq!(d.top_k, top_k, "top_k mismatch for {name}");
            assert_eq!(
                d.supports_thinking, supports_think,
                "thinking support mismatch for {name}"
            );
            assert!(
                !d.recommended_thinking,
                "Sonic default thinking must be OFF for {name}"
            );
        }
    }

    #[test]
    fn tier_and_kv_selection_handles_gpu_only_gpu_ram_nvme_and_arch_differences() {
        let base_insp = GgufModelInspection {
            format: "gguf".to_owned(),
            gguf_version: 3,
            path: PathBuf::from("synthetic.gguf"),
            architecture: "qwen3".to_owned(),
            name: "Qwen3-4B-Q4_K_M".to_owned(),
            file_type: Some(15),
            file_type_name: "Q4_K_M".to_owned(),
            block_count: 36,
            embedding_length: 2560,
            head_count: 32,
            head_count_kv: 8,
            key_length: 128,
            key_length_swa: 128,
            sliding_window: 0,
            is_swa_layer: vec![false; 36],
            shared_kv_layers: 0,
            context_length: 40_960,
            feed_forward_length: 9728,
            expert_count: 0,
            expert_used_count: 0,
            embedding_length_per_layer: 0,
            vocab_size: 151_936,
            tensor_count: 300,
            total_tensor_bytes: 2_600 * MIB,
            sparse_ple_bytes: 0,
            embedding_bytes: 250 * MIB,
            lm_head_bytes: 250 * MIB,
            lm_head_dtype: "Q6_K".to_owned(),
            moe_expert_bytes: 0,
            active_compute_bytes: 2_600 * MIB,
            file_size_bytes: 2_610 * MIB,
            inspect_ms: 0.4,
        };

        // 1. Small 4B model at 8K on RTX 4060 -> gpu_only + f16
        let mut req_small = AutoTuneRequest::new("synthetic.gguf", HardwareProfile::default());
        req_small.target_ctx_k = Some(8);
        req_small.is_windows = Some(true);
        let plan_small = auto_tune_from_inspection(&base_insp, &req_small);
        assert_eq!(plan_small.tier, "gpu_only");
        assert_eq!(plan_small.kv_dtype, "f16");
        assert!(plan_small.use_cuda_graphs);

        // 2. Same 4B model at 32K on Ada sm_89 -> fp8 vs Ampere sm_86 -> q8
        let mut req_ada = AutoTuneRequest::new("synthetic.gguf", HardwareProfile::default());
        req_ada.target_ctx_k = Some(32);
        req_ada.cuda_sm = Some(89);
        let plan_ada = auto_tune_from_inspection(&base_insp, &req_ada);
        assert_eq!(plan_ada.tier, "gpu_only");
        assert_eq!(plan_ada.kv_dtype, "fp8");

        let mut req_ampere = req_ada.clone();
        req_ampere.cuda_sm = Some(86);
        let plan_ampere = auto_tune_from_inspection(&base_insp, &req_ampere);
        assert_eq!(plan_ampere.kv_dtype, "q8");

        // 3. Large 20 GiB model on 8 GiB VRAM + 32 GiB RAM -> gpu_ram
        let mut med_insp = base_insp.clone();
        med_insp.total_tensor_bytes = 20 * GIB;
        med_insp.active_compute_bytes = 20 * GIB;
        let plan_med = auto_tune_from_inspection(&med_insp, &req_ada);
        assert_eq!(plan_med.tier, "gpu_ram");
        assert!(!plan_med.use_cuda_graphs);

        // 4. Huge 60 GiB model on 8 GiB VRAM + 32 GiB RAM -> gpu_ram_nvme
        let mut huge_insp = base_insp.clone();
        huge_insp.total_tensor_bytes = 60 * GIB;
        huge_insp.active_compute_bytes = 60 * GIB;
        let plan_huge = auto_tune_from_inspection(&huge_insp, &req_ada);
        assert_eq!(plan_huge.tier, "gpu_ram_nvme");

        // 5. Huge 60 GiB model on low-RAM (8 GiB) host -> gpu_nvme
        let mut low_ram_req = req_ada;
        low_ram_req.hardware.ram_bytes = 8 * GIB;
        let plan_nvme = auto_tune_from_inspection(&huge_insp, &low_ram_req);
        assert_eq!(plan_nvme.tier, "gpu_nvme");

        // 6. Linux reserve (350 MiB) vs Windows reserve (650 MiB)
        let mut win_req = AutoTuneRequest::new("synthetic.gguf", HardwareProfile::default());
        win_req.is_windows = Some(true);
        let mut lin_req = win_req.clone();
        lin_req.is_windows = Some(false);
        let p_win = auto_tune_from_inspection(&base_insp, &win_req);
        let p_lin = auto_tune_from_inspection(&base_insp, &lin_req);
        assert!((p_win.vram_breakdown.os_safety_reserve_mib - 650.0).abs() < 0.1);
        assert!((p_lin.vram_breakdown.os_safety_reserve_mib - 350.0).abs() < 0.1);
    }

    #[test]
    fn inspects_and_autotunes_real_gemma4_e4b_gguf_on_disk() {
        let real_path = Path::new(
            r"C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf",
        );
        if !real_path.exists() {
            return;
        }

        let insp = inspect_gguf_header(real_path).expect("inspect real gemma4 gguf");
        assert_eq!(insp.format, "gguf");
        assert_eq!(insp.architecture, "gemma4");
        assert_eq!(insp.block_count, 42);
        assert_eq!(insp.embedding_length, 2560);
        assert_eq!(insp.head_count, 8);
        assert_eq!(insp.head_count_kv, 2);
        assert_eq!(insp.key_length, 512);
        assert_eq!(insp.key_length_swa, 256);
        assert_eq!(insp.sliding_window, 512);
        assert_eq!(insp.shared_kv_layers, 18);
        assert_eq!(insp.context_length, 131_072);
        assert_eq!(insp.embedding_length_per_layer, 256);
        assert!(
            insp.sparse_ple_bytes > 1_000 * MIB,
            "expected massive PLE table"
        );
        assert!(
            insp.active_compute_bytes < 4_500 * MIB,
            "compute weights should fit in 8 GiB VRAM"
        );
        let max_inspect_ms = if cfg!(debug_assertions) { 500.0 } else { 15.0 };
        assert!(
            insp.inspect_ms < max_inspect_ms,
            "header inspection should be fast (< {max_inspect_ms} ms), got {:.2} ms",
            insp.inspect_ms
        );

        let mut req = AutoTuneRequest::new(real_path, HardwareProfile::default());
        req.target_ctx_k = Some(128);
        req.is_windows = Some(true);

        let plan = auto_tune_local_model(&req).expect("auto tune real gemma4");
        eprintln!(
            "[real-gemma4] inspect={:.2}ms total={:.0}MiB compute={:.0}MiB ple={:.0}MiB | tier={} kv={} ({:.0}MiB) ctx={} mtp={} lm_head_q4={} vram={:.0}MiB est_tps={:.1} ({})",
            insp.inspect_ms,
            bytes_to_mib(insp.total_tensor_bytes),
            bytes_to_mib(insp.active_compute_bytes),
            bytes_to_mib(insp.sparse_ple_bytes),
            plan.tier,
            plan.kv_dtype,
            plan.vram_breakdown.kv_cache_mib,
            plan.ctx_tokens,
            plan.use_mtp_tree,
            plan.lm_head_q4,
            plan.estimated_vram_mib,
            plan.estimated_tok_per_sec,
            plan.estimated_tok_s_tier,
        );
        assert_eq!(plan.tier, "gpu_ram");
        assert_eq!(plan.kv_dtype, "q4");
        assert_eq!(plan.ctx_tokens, 131_072);
        assert!(plan.use_mtp_tree);
        assert!(plan.use_cuda_graphs);
        assert!(plan.use_flash_attention);
        assert!(
            plan.estimated_vram_mib < 7_538.0,
            "must fit inside Windows usable VRAM"
        );
        assert_eq!(plan.sampling.family, "gemma4");
        assert!(!plan.sampling.recommended_thinking);

        // Also test with Vision (`load_vision = true`) at 128K -> stays safe inside 8 GiB VRAM!
        let mut req_vis = req;
        req_vis.load_vision = true;
        let plan_vis = auto_tune_local_model(&req_vis).expect("auto tune real gemma4 with vision");
        assert!(plan_vis.vision_enabled);
        assert_eq!(plan_vis.tier, "gpu_ram");
        assert_eq!(plan_vis.kv_dtype, "q4");
        assert!(plan_vis.vram_breakdown.vision_mmproj_mib > 900.0);
        assert!(plan_vis.estimated_vram_mib <= 7_538.0);
    }

    #[test]
    fn writes_and_reads_sliding_window_pattern_array() {
        let dir = temp_test_dir("swa_pat");
        let path = dir.join("swa.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        write_kv_str(&mut buf, "general.architecture", "gemma4");
        write_kv_u32(&mut buf, "gemma4.block_count", 6);
        write_kv_bool_array(
            &mut buf,
            "gemma4.attention.sliding_window_pattern",
            &[true, true, true, true, true, false],
        );
        fs::write(&path, &buf).expect("write swa gguf");

        let insp = inspect_gguf_header(&path).expect("inspect swa");
        assert_eq!(insp.is_swa_layer, vec![true, true, true, true, true, false]);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn inspects_and_autotunes_synthetic_muse_glimmer_sonic_with_lora_eagle_and_zero_vram_vision() {
        let dir = temp_test_dir("muse_sonic");
        let sonic_path = dir.join("Muse-Glimmer-1.5-30B-muse-vq8.sonic");
        let lora_path = dir.join("Muse-Glimmer-LoRA.gguf");
        let eagle_path = dir.join("muse_eagle_v6.bin");
        let mmproj_path = dir.join("mmproj-Muse-Glimmer-Q8_0.gguf");
        fs::write(&lora_path, vec![0u8; 42 * 1024 * 1024]).expect("write lora");
        fs::write(&eagle_path, vec![0u8; 32 * 1024 * 1024]).expect("write eagle");
        fs::write(&mmproj_path, vec![0u8; 800 * 1024]).expect("write mmproj");

        let cfg_json = serde_json::json!({
            "arch": 8,
            "arch_name": "muse-glimmer",
            "model_name": "Muse-Glimmer-1.5-30B",
            "n_layers": 52,
            "n_embd": 6144,
            "n_ff": 16384,
            "n_heads": 48,
            "n_kv_heads": 8,
            "n_vocab": 200_704,
            "head_dim": 128,
            "head_dim_swa": 128,
            "max_context": 32_768,
            "swa_window": 0,
            "shared_kv_layers": 0,
            "n_embd_per_layer": 0,
            "is_swa": vec![false; 52]
        })
        .to_string();
        let cfg_bytes = cfg_json.as_bytes();
        let cfg_offset = SONIC_HEADER_BYTES as u64;
        let table_offset = align_up(cfg_offset + cfg_bytes.len() as u64, 4096);
        let tensor_count = 2u32;
        let table_size = u64::from(tensor_count) * SONIC_TENSOR_DESC_BYTES as u64;
        let total_size = table_offset + table_size;

        let mut buf = vec![0u8; total_size as usize];
        buf[0..4].copy_from_slice(&SONIC_MAGIC.to_le_bytes());
        buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        buf[8..12].copy_from_slice(&(SONIC_HEADER_BYTES as u32).to_le_bytes());
        buf[16..20].copy_from_slice(&89u32.to_le_bytes());
        buf[20..24].copy_from_slice(&5u32.to_le_bytes()); // MUSE_VQ8
        buf[24..28].copy_from_slice(&8u32.to_le_bytes()); // MUSE_GLIMMER
        buf[28..32].copy_from_slice(&tensor_count.to_le_bytes());
        buf[32..40].copy_from_slice(&total_size.to_le_bytes());
        buf[40..48].copy_from_slice(&cfg_offset.to_le_bytes());
        buf[48..56].copy_from_slice(&(cfg_bytes.len() as u64).to_le_bytes());
        buf[72..80].copy_from_slice(&table_offset.to_le_bytes());
        buf[80..88].copy_from_slice(&table_size.to_le_bytes());
        buf[cfg_offset as usize..cfg_offset as usize + cfg_bytes.len()].copy_from_slice(cfg_bytes);

        let write_desc = |buf: &mut [u8], idx: usize, name: &str, flags: u32, nbytes: u64| {
            let base = table_offset as usize + idx * SONIC_TENSOR_DESC_BYTES;
            let nb = name.as_bytes();
            buf[base..base + nb.len()].copy_from_slice(nb);
            buf[base + 108..base + 112].copy_from_slice(&flags.to_le_bytes());
            buf[base + 152..base + 160].copy_from_slice(&nbytes.to_le_bytes());
        };
        // Sparse RAM-offloaded token_embd.weight (~700 MiB) + 6,150 MiB VRAM compute weights
        write_desc(
            &mut buf,
            0,
            "token_embd.weight",
            SONIC_TENSOR_FLAG_SPARSE_OFFLOAD,
            700 * MIB,
        );
        write_desc(&mut buf, 1, "blk.0.ffn_gate.weight", 0, 6_150 * MIB);
        fs::write(&sonic_path, &buf).expect("write synthetic .sonic");

        let insp = inspect_gguf_header(&sonic_path).expect("inspect .sonic");
        assert_eq!(insp.format, "sonic");
        assert_eq!(insp.architecture, "muse-glimmer");
        assert_eq!(insp.file_type_name, "MUSE-VQ8");
        assert_eq!(insp.block_count, 52);
        assert_eq!(insp.sparse_ple_bytes, 700 * MIB);
        assert_eq!(insp.active_compute_bytes, 6_150 * MIB);

        let mut req = AutoTuneRequest::new(&sonic_path, HardwareProfile::default());
        req.load_vision = true;
        req.is_windows = Some(true);
        let plan = auto_tune_local_model(&req).expect("auto-tune muse .sonic");
        assert_eq!(plan.sampling.family, "muse-glimmer");
        assert!((plan.sampling.temperature - 1.0).abs() < 1e-5);
        assert_eq!(plan.sampling.top_k, 64);
        assert!(!plan.sampling.recommended_thinking);
        assert!(plan.vision_enabled);
        assert_eq!(
            plan.vram_breakdown.vision_mmproj_mib, 0.0,
            "Muse-Glimmer Vision must use 0 MiB persistent VRAM"
        );
        assert_eq!(plan.tier, "gpu_ram");
        assert!(plan.use_mtp_tree);
        assert!(plan.server_args.contains(&"--lora".to_owned()));
        assert!(plan.server_args.contains(&"--eagle".to_owned()));
        assert!(!plan.server_args.contains(&"--no-mmproj".to_owned()));

        let _ = fs::remove_dir_all(&dir);
    }
}
