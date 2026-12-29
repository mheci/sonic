use serde::{Deserialize, Serialize};

/// Tensor data types matching `engine/include/sonic/types.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[repr(u32)]
pub enum DType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    Iq1M = 29,
    Bf16 = 30,
    Tq1_0 = 34,
    Tq2_0 = 35,
    Q2_0 = 42,
    Fp8E4m3 = 100,
    I32 = 101,
    #[default]
    Unknown = 255,
}

/// 3-tier memory execution mode matching `sonic::MemoryTierMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[repr(u32)]
pub enum MemoryTierMode {
    #[default]
    Auto = 0,
    GpuOnly = 1,
    GpuRam = 2,
    GpuNvme = 3,
    GpuRamNvme = 4,
}

impl MemoryTierMode {
    #[must_use]
    pub fn as_cli_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::GpuOnly => "gpu_only",
            Self::GpuRam => "gpu_ram",
            Self::GpuNvme => "gpu_nvme",
            Self::GpuRamNvme => "gpu_ram_nvme",
        }
    }
}

/// KV cache storage quantization format matching `sonic::KVCacheDType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[repr(u32)]
pub enum KVCacheDType {
    #[default]
    #[serde(alias = "f16", alias = "fp16", alias = "FP16")]
    F16 = 0,
    #[serde(alias = "fp8", alias = "FP8", alias = "fp8_e4m3")]
    Fp8E4m3 = 1,
    #[serde(alias = "q8", alias = "Q8", alias = "q8_0")]
    Q8_0 = 2,
    #[serde(alias = "bf16")]
    Bf16 = 3,
    #[serde(alias = "q4", alias = "Q4", alias = "q4_0")]
    Q4_0 = 4,
}

impl KVCacheDType {
    #[must_use]
    pub fn as_cli_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Q8_0 => "q8_0",
            Self::Bf16 => "bf16",
            Self::Q4_0 => "q4",
        }
    }
}

/// Supported model architectures matching `sonic::ModelArch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[repr(u32)]
pub enum ModelArch {
    #[default]
    Unknown = 0,
    Gemma4 = 1,
    Gemma4Assistant = 2,
    Llama = 3,
    Qwen2 = 4,
    Qwen3 = 5,
    Mistral = 6,
    DeepSeek = 7,
    #[serde(alias = "muse-glimmer", alias = "muse_glimmer")]
    MuseGlimmer = 8,
}

/// Live 60 Hz telemetry frame matching `sonic::TelemetrySnapshot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TelemetrySnapshot {
    pub timestamp_us: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub ram_cache_bytes: u64,
    pub nvme_bytes_read: u64,
    pub nvme_read_ops: u64,
    pub nvme_bandwidth_gbps: f64,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub mtp_acceptance_rate: f64,
    pub mtp_speedup: f64,
    pub kv_pages_vram: u32,
    pub kv_pages_ram: u32,
    pub kv_pages_nvme: u32,
    pub kv_pages_total: u32,
    pub active_sequences: u32,
    pub cuda_graph_hits: u32,
    pub gpu_temp_c: u32,
    pub gpu_util_pct: u32,
    pub tier_mode: MemoryTierMode,
    pub kv_dtype: KVCacheDType,
    pub model_loaded: bool,
    pub mmproj_loaded: bool,
    pub mtp_loaded: bool,
    pub eagle_loaded: bool,
}

impl Default for TelemetrySnapshot {
    fn default() -> Self {
        Self {
            timestamp_us: 0,
            vram_used_bytes: 0,
            vram_total_bytes: 0,
            ram_cache_bytes: 0,
            nvme_bytes_read: 0,
            nvme_read_ops: 0,
            nvme_bandwidth_gbps: 0.0,
            prefill_tok_per_sec: 0.0,
            decode_tok_per_sec: 0.0,
            mtp_acceptance_rate: 0.0,
            mtp_speedup: 1.0,
            kv_pages_vram: 0,
            kv_pages_ram: 0,
            kv_pages_nvme: 0,
            kv_pages_total: 0,
            active_sequences: 0,
            cuda_graph_hits: 0,
            gpu_temp_c: 0,
            gpu_util_pct: 0,
            tier_mode: MemoryTierMode::Auto,
            kv_dtype: KVCacheDType::F16,
            model_loaded: false,
            mmproj_loaded: false,
            mtp_loaded: false,
            eagle_loaded: false,
        }
    }
}

impl TelemetrySnapshot {
    /// Returns VRAM utilization percentage in `0.0..=100.0`.
    #[must_use]
    pub fn vram_utilization_pct(&self) -> f64 {
        if self.vram_total_bytes == 0 {
            0.0
        } else {
            (self.vram_used_bytes as f64 / self.vram_total_bytes as f64) * 100.0
        }
    }
}

/// Individual benchmark case measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkCaseResult {
    pub name: String,
    pub prompt_tokens: u32,
    pub generated_tokens: u32,
    pub context_depth: u32,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub time_to_first_token_ms: f64,
    pub total_ms: f64,
    pub peak_vram_bytes: u64,
    pub peak_ram_bytes: u64,
    pub nvme_bandwidth_gbps: f64,
    pub mtp_acceptance_rate: Option<f64>,
    pub mtp_speedup: Option<f64>,
}

/// Aggregated benchmark report returned by `sonic-server` / `sonic-bench`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkResult {
    pub model_name: String,
    pub arch: ModelArch,
    pub tier_mode: MemoryTierMode,
    pub kv_dtype: KVCacheDType,
    pub mtp_enabled: bool,
    pub device_name: String,
    pub cases: Vec<BenchmarkCaseResult>,
    pub timestamp_utc: String,
}

/// Paged KV cache statistics returned by `GET /sonic/v1/kv/stats`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct KvStats {
    pub seq_len: u32,
    pub vram_bytes: u64,
    pub pages_vram: u32,
    pub pages_ram: u32,
    pub pages_nvme: u32,
    pub pages_total: u32,
    pub page_size_bytes: u32,
    pub prefix_hash: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub evictions_to_ram: u64,
    pub evictions_to_nvme: u64,
    pub kv_dtype: KVCacheDType,
}

/// Request to persist or restore KV prefix cache to NVMe storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvPersistRequest {
    pub slot_id: String,
    pub path: Option<String>,
    pub prefix_hash: Option<String>,
}

/// Response from KV save/load endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct KvPersistResponse {
    pub ok: bool,
    pub slot_id: String,
    pub bytes_transferred: u64,
    pub pages_transferred: u32,
    pub message: Option<String>,
}

/// Health response for `sonic-server`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerHealth {
    pub ok: bool,
    pub version: String,
    pub ipc_available: bool,
    pub model_loaded: bool,
    pub active_model: Option<String>,
}
