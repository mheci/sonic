//! 4-Source Unified Model Catalog (`Hugging Face`, `OpenFace`, `PirateFace`, `HuggingBay`)
//! + Local Disk GGUF/Safetensors Scanner + Hardware VRAM Fit Estimator.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::RwLock;
use walkdir::WalkDir;

use crate::error::{DaemonError, DaemonResult};

const DEFAULT_RTX_4060_VRAM_BYTES: u64 = 8_188 * 1024 * 1024;
const DEFAULT_SYSTEM_RAM_BYTES: u64 = 32 * 1024 * 1024 * 1024;
const MAX_NVME_TIER_BYTES: u64 = 128 * 1024 * 1024 * 1024;

const OPENFACE_REGIONAL_MIRRORS: [&str; 3] = [
    "https://us.mirror.openface.co",
    "https://nl.mirror.openface.co",
    "https://se.mirror.openface.co",
];

const HUGGINGBAY_HF_MIRROR: &str = "https://hf.huggingbay.xyz";

/// Upstream or local catalog provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogSource {
    HuggingFace,
    OpenFace,
    PirateFace,
    HuggingBay,
    Local,
}

impl CatalogSource {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HuggingFace => "huggingface",
            Self::OpenFace => "openface",
            Self::PirateFace => "pirateface",
            Self::HuggingBay => "huggingbay",
            Self::Local => "local",
        }
    }

    pub fn parse_filter(raw: &str) -> Result<Option<Self>, DaemonError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "all" => Ok(None),
            "hf" | "huggingface" | "hugging_face" => Ok(Some(Self::HuggingFace)),
            "openface" | "open_face" => Ok(Some(Self::OpenFace)),
            "pirateface" | "pirate_face" => Ok(Some(Self::PirateFace)),
            "huggingbay" | "hugging_bay" => Ok(Some(Self::HuggingBay)),
            "local" | "disk" => Ok(Some(Self::Local)),
            other => Err(DaemonError::BadRequest(format!(
                "unsupported catalog source '{other}'"
            ))),
        }
    }
}

/// Hardware VRAM fit classification badge for a model or quant file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramFitTier {
    FitsGpuOnly,
    FitsGpuRam,
    NeedsGpuNvme,
    ExceedsTier,
}

impl VramFitTier {
    #[must_use]
    pub fn badge(self) -> &'static str {
        match self {
            Self::FitsGpuOnly => "Fits GPU-Only",
            Self::FitsGpuRam => "Fits GPU+RAM",
            Self::NeedsGpuNvme => "Needs GPU+NVMe",
            Self::ExceedsTier => "Exceeds Tier",
        }
    }

    #[must_use]
    pub fn recommended_tier_mode(self) -> &'static str {
        match self {
            Self::FitsGpuOnly => "GPU_ONLY",
            Self::FitsGpuRam => "GPU_RAM",
            Self::NeedsGpuNvme => "GPU_RAM_NVME",
            Self::ExceedsTier => "GPU_NVME",
        }
    }
}

/// Detected or configured GPU + RAM hardware profile used for VRAM fit estimation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub gpu_name: String,
    pub vram_bytes: u64,
    pub ram_bytes: u64,
    pub detected_via_nvidia_smi: bool,
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self {
            gpu_name: "NVIDIA GeForce RTX 4060 (8 GB)".to_owned(),
            vram_bytes: DEFAULT_RTX_4060_VRAM_BYTES,
            ram_bytes: DEFAULT_SYSTEM_RAM_BYTES,
            detected_via_nvidia_smi: false,
        }
    }
}

impl HardwareProfile {
    /// Detects the active NVIDIA GPU via `nvidia-smi`, falling back cleanly to RTX 4060 8 GB.
    #[must_use]
    pub fn detect() -> Self {
        let mut profile = Self::default();
        if let Ok(output) = Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
            && output.status.success()
        {
            let text = String::from_utf8_lossy(&output.stdout);
            if let Some(first_line) = text.lines().find(|l| !l.trim().is_empty())
                && let Some((name, mem_mib)) = first_line.split_once(',')
                && let Ok(mib) = mem_mib.trim().parse::<u64>()
                && mib > 0
            {
                profile.gpu_name = name.trim().to_owned();
                profile.vram_bytes = mib * 1024 * 1024;
                profile.detected_via_nvidia_smi = true;
            }
        }
        profile
    }
}

/// Computed hardware fit estimate for a model or individual file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareFitEstimate {
    pub tier: VramFitTier,
    pub badge: String,
    pub estimated_vram_bytes: u64,
    pub gpu_vram_bytes: u64,
    pub recommended_tier_mode: String,
    pub notes: String,
}

/// Computes a realistic VRAM/RAM/NVMe tier fit badge for a given weight size in bytes.
#[must_use]
pub fn compute_hardware_fit(size_bytes: u64, hw: &HardwareProfile) -> HardwareFitEstimate {
    let gpu_vram = hw.vram_bytes.max(1);
    let ram_budget = hw.ram_bytes.saturating_mul(65) / 100;
    let estimated_vram = if size_bytes == 0 {
        0
    } else {
        size_bytes.saturating_add(size_bytes / 9) // ~11% KV + activation headroom
    };

    let gpu_only_ceiling = gpu_vram.saturating_mul(88) / 100;
    let gpu_ram_ceiling = gpu_vram.saturating_add(ram_budget);

    let (tier, notes) = if size_bytes == 0 {
        (
            VramFitTier::FitsGpuOnly,
            "Size unknown until file list is inspected; estimated GPU-resident.".to_owned(),
        )
    } else if estimated_vram <= gpu_only_ceiling {
        (
            VramFitTier::FitsGpuOnly,
            format!(
                "Fits directly in {:.2} GiB VRAM on {}",
                gpu_vram as f64 / 1_073_741_824.0,
                hw.gpu_name
            ),
        )
    } else if size_bytes <= gpu_ram_ceiling {
        (
            VramFitTier::FitsGpuRam,
            "Active layers fit in VRAM with sparse embeddings/overflow pinned in system RAM."
                .to_owned(),
        )
    } else if size_bytes <= MAX_NVME_TIER_BYTES {
        (
            VramFitTier::NeedsGpuNvme,
            "Streams cold weights/experts via Sonic 3-tier Direct NVMe + RAM LRU.".to_owned(),
        )
    } else {
        (
            VramFitTier::ExceedsTier,
            "Exceeds 128 GiB consumer NVMe streaming budget; consider a smaller quantization."
                .to_owned(),
        )
    };

    HardwareFitEstimate {
        tier,
        badge: tier.badge().to_owned(),
        estimated_vram_bytes: estimated_vram,
        gpu_vram_bytes: gpu_vram,
        recommended_tier_mode: tier.recommended_tier_mode().to_owned(),
        notes,
    }
}

/// Downloadable or local artifact file belonging to a `CatalogModel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogFile {
    pub path: String,
    pub filename: String,
    pub size_bytes: u64,
    pub format: String,
    pub quant: Option<String>,
    pub role: String,
    pub sha256: Option<String>,
    pub download_url: Option<String>,
    pub mirror_urls: Vec<String>,
    pub local_path: Option<String>,
    pub fit: HardwareFitEstimate,
}

/// Unified model descriptor normalized across all 4 remote catalogs and local disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogModel {
    pub id: String,
    pub source: CatalogSource,
    pub repo: String,
    pub owner: String,
    pub name: String,
    pub artifact_id: Option<String>,
    pub revision: Option<String>,
    pub task: Option<String>,
    pub summary: Option<String>,
    pub license: Option<String>,
    pub tags: Vec<String>,
    pub formats: Vec<String>,
    pub downloads: u64,
    pub likes: u64,
    pub size_bytes: u64,
    pub min_quant_bytes: Option<u64>,
    pub seeder_count: Option<u64>,
    pub leecher_count: Option<u64>,
    pub swarm_health: Option<String>,
    pub verified_org: Option<bool>,
    pub verification_status: Option<String>,
    pub scan_status: Option<String>,
    pub magnet_uri: Option<String>,
    pub infohash: Option<String>,
    pub webseeds: Vec<String>,
    pub mirrors: Vec<String>,
    pub web_url: Option<String>,
    pub updated_at: Option<String>,
    pub files: Vec<CatalogFile>,
    pub companions: Vec<CatalogFile>,
    pub fit: HardwareFitEstimate,
}

/// Partial failure note for one source during federated `source=all` queries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceQueryError {
    pub source: CatalogSource,
    pub message: String,
}

/// Unified search response for `GET /api/models/search`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogSearchResponse {
    pub query: String,
    pub source: String,
    pub format: String,
    pub total: usize,
    pub hardware: HardwareProfile,
    pub models: Vec<CatalogModel>,
    pub source_errors: Vec<SourceQueryError>,
}

/// File listing response for `GET /api/models/files`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFilesResponse {
    pub source: CatalogSource,
    pub repo: String,
    pub artifact_id: Option<String>,
    pub revision: Option<String>,
    pub magnet_uri: Option<String>,
    pub infohash: Option<String>,
    pub seeder_count: Option<u64>,
    pub webseeds: Vec<String>,
    pub mirrors: Vec<String>,
    pub files: Vec<CatalogFile>,
    pub companions: Vec<CatalogFile>,
}

/// Global swarm statistics from `https://openface.co/api/v1/stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct OpenFaceStats {
    #[serde(default)]
    pub total_repos: u64,
    #[serde(default)]
    pub verified_repos: u64,
    #[serde(default)]
    pub total_models: u64,
    #[serde(default)]
    pub total_datasets: u64,
    #[serde(default)]
    pub total_bytes: u64,
    #[serde(default)]
    pub verified_bytes: u64,
    #[serde(default)]
    pub endangered_count: u64,
    #[serde(default)]
    pub vulnerable_count: u64,
    #[serde(default)]
    pub immortal_count: u64,
    #[serde(default)]
    pub active_seed_nodes: u64,
    #[serde(default)]
    pub active_swarm_seeders: u64,
    #[serde(default)]
    pub active_swarm_leechers: u64,
    #[serde(default)]
    pub verified_witness_count: u64,
}

/// PirateFace swarm record parsed from `/api/models/{owner}/{name}/swarms`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PirateFaceSwarm {
    pub id: String,
    pub revision: Option<String>,
    pub magnet: Option<String>,
    pub infohash: Option<String>,
    pub infohash_v2: Option<String>,
    pub served_spec: Option<String>,
    pub license: Option<String>,
    pub seeders: Option<u64>,
    pub leechers: Option<u64>,
    pub webseed_base: Option<String>,
}

/// PirateFace torrent file entry parsed from `/api/torrents?repo={repoId}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PirateFaceTorrentInfo {
    pub repo_id: String,
    pub revision: Option<String>,
    pub seeders: Option<u64>,
    pub leechers: Option<u64>,
    pub status: Option<String>,
    pub file_hashes: HashMap<String, String>,
}

/// PirateFace swarm category summary parsed from `/api/swarm/categories`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PirateFaceCategory {
    pub name: String,
    pub seeders: u64,
    pub downloaders: u64,
    pub top_models: Vec<String>,
}

/// Local scan summary for `GET /api/models/local` and `POST /api/models/local/dirs`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalModelsResponse {
    pub directories: Vec<PathBuf>,
    pub hardware: HardwareProfile,
    pub models: Vec<CatalogModel>,
}

/// Default platform-agnostic local model directories (`~/.sonic/models`).
#[must_use]
pub fn default_local_model_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join(".sonic").join("models"));
    }
    dirs
}

/// Companion module category auto-detected alongside a local or remote base model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompanionKind {
    Vision,
    Mtp,
    Lora,
}

impl CompanionKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Vision => "Vision",
            Self::Mtp => "MTP Fast Decode",
            Self::Lora => "LoRA Adapter",
        }
    }

    #[must_use]
    pub const fn short_badge(self) -> &'static str {
        match self {
            Self::Vision => "Vision",
            Self::Mtp => "MTP",
            Self::Lora => "LoRA",
        }
    }
}

/// A detected Vision (`mmproj`), MTP speculative draft, or LoRA adapter module on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedModule {
    pub kind: CompanionKind,
    pub path: PathBuf,
    pub filename: String,
    pub size_bytes: u64,
    pub quant: Option<String>,
    pub enabled: bool,
}

/// Result of smart-inspecting a user-chosen local model file or directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedLocalModel {
    pub display_name: String,
    pub base_path: PathBuf,
    pub directory: PathBuf,
    pub format: String,
    pub quant: Option<String>,
    pub size_bytes: u64,
    pub fit: HardwareFitEstimate,
    pub vision_modules: Vec<DetectedModule>,
    pub mtp_modules: Vec<DetectedModule>,
    pub lora_modules: Vec<DetectedModule>,
    pub alternative_weights: Vec<PathBuf>,
    pub builtin_vision_config: bool,
}

/// Formats a byte size in plain human-readable units (e.g. `4.8 GB`, `512 MB`).
#[must_use]
pub fn format_bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.1} GB", b / GIB)
    } else if b >= MIB {
        format!("{:.0} MB", b / MIB)
    } else if b >= KIB {
        format!("{:.0} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Smartly inspects a local `.gguf`/`.safetensors` file or folder, locating the base model
/// weights and auto-detecting companion Vision (`mmproj`), MTP draft, and LoRA adapter modules.
pub fn inspect_local_model_path(
    input_path: &Path,
    hw: &HardwareProfile,
) -> Result<DetectedLocalModel, String> {
    if !input_path.exists() {
        return Err(format!("Path does not exist: {}", input_path.display()));
    }

    let (base_dir, explicit_file) = if input_path.is_file() {
        let name = input_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if !is_model_artifact_path(&name) && name != "config.json" && name != "adapter_config.json"
        {
            return Err(
                "Please choose a .sonic, .gguf, or .safetensors model file, or a folder containing one."
                    .to_owned(),
            );
        }
        let parent = input_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let picked = if is_model_artifact_path(&name) {
            Some(input_path.to_path_buf())
        } else {
            None
        };
        (parent, picked)
    } else {
        (input_path.to_path_buf(), None)
    };

    let mut weights: Vec<(PathBuf, u64)> = Vec::new();
    let mut vision_modules: Vec<DetectedModule> = Vec::new();
    let mut mtp_modules: Vec<DetectedModule> = Vec::new();
    let mut lora_modules: Vec<DetectedModule> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut builtin_vision_config = base_dir.join("preprocessor_config.json").is_file();

    let max_depth = if explicit_file.is_some() { 2 } else { 3 };
    for entry in WalkDir::new(&base_dir)
        .max_depth(max_depth)
        .follow_links(false)
        .into_iter()
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let rel_lower = path
            .strip_prefix(&base_dir)
            .unwrap_or(path)
            .to_string_lossy()
            .to_ascii_lowercase();
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_owned();
        let fname_lower = filename.to_ascii_lowercase();

        if fname_lower == "preprocessor_config.json" {
            builtin_vision_config = true;
            continue;
        }
        if !is_model_artifact_path(&fname_lower) {
            continue;
        }
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        if !seen.insert(canonical) {
            continue;
        }
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let role = classify_local_artifact(&fname_lower, &rel_lower);
        let quant = detect_quantization(&filename);

        match role {
            "mmproj" => vision_modules.push(DetectedModule {
                kind: CompanionKind::Vision,
                path: path.to_path_buf(),
                filename,
                size_bytes,
                quant,
                enabled: true,
            }),
            "mtp" => mtp_modules.push(DetectedModule {
                kind: CompanionKind::Mtp,
                path: path.to_path_buf(),
                filename,
                size_bytes,
                quant,
                enabled: true,
            }),
            "lora" => lora_modules.push(DetectedModule {
                kind: CompanionKind::Lora,
                path: path.to_path_buf(),
                filename,
                size_bytes,
                quant,
                enabled: true,
            }),
            _ => weights.push((path.to_path_buf(), size_bytes)),
        }
    }

    // If user explicitly clicked a file that got classified as a companion, still check weights.
    let selected_base = if let Some(ref picked) = explicit_file {
        let picked_role = detect_file_role(
            picked
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default(),
        );
        if picked_role == "weight" {
            let size = std::fs::metadata(picked).map(|m| m.len()).unwrap_or(0);
            Some((picked.clone(), size))
        } else {
            weights.iter().max_by_key(|(_, sz)| *sz).cloned()
        }
    } else {
        // Prefer pre-packed .sonic, then GGUF, then safetensors, breaking ties by largest weight file.
        weights
            .iter()
            .max_by_key(|(p, sz)| {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(str::to_ascii_lowercase);
                let rank: u8 = match ext.as_deref() {
                    Some("sonic") => 2,
                    Some("gguf") => 1,
                    _ => 0,
                };
                (rank, *sz)
            })
            .cloned()
    };

    let Some((base_path, single_weight_size)) = selected_base else {
        return Err(format!(
            "No base .sonic, .gguf, or .safetensors model file found in {}",
            base_dir.display()
        ));
    };

    // If the base file is part of a sharded safetensors/gguf set, sum shard sizes in its folder.
    let base_parent = base_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| base_dir.clone());
    let base_fname = base_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_owned();
    let is_sharded = base_fname.contains("-of-");
    let total_size = if is_sharded {
        weights
            .iter()
            .filter(|(p, _)| {
                p.parent() == Some(base_parent.as_path())
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.contains("-of-"))
            })
            .map(|(_, sz)| *sz)
            .sum::<u64>()
            .max(single_weight_size)
    } else {
        single_weight_size
    };

    vision_modules.sort_by(|a, b| a.filename.cmp(&b.filename));
    mtp_modules.sort_by(|a, b| a.filename.cmp(&b.filename));
    lora_modules.sort_by(|a, b| a.filename.cmp(&b.filename));

    let alternative_weights: Vec<PathBuf> = weights
        .into_iter()
        .map(|(p, _)| p)
        .filter(|p| p != &base_path)
        .collect();

    let format = detect_file_format(&base_fname);
    let quant = detect_quantization(&base_fname);
    let display_name = derive_friendly_model_name(&base_path, &base_dir);
    let fit = compute_hardware_fit(total_size, hw);

    Ok(DetectedLocalModel {
        display_name,
        base_path,
        directory: base_dir,
        format,
        quant,
        size_bytes: total_size,
        fit,
        vision_modules,
        mtp_modules,
        lora_modules,
        alternative_weights,
        builtin_vision_config,
    })
}

fn classify_local_artifact(filename_lower: &str, rel_path_lower: &str) -> &'static str {
    let base_role = detect_file_role(filename_lower);
    if base_role != "weight" {
        return match base_role.as_str() {
            "mmproj" => "mmproj",
            "mtp" => "mtp",
            "lora" => "lora",
            _ => "other",
        };
    }
    if rel_path_lower.contains("/lora/")
        || rel_path_lower.contains("\\lora\\")
        || rel_path_lower.contains("/loras/")
        || rel_path_lower.contains("\\loras\\")
        || rel_path_lower.contains("/adapters/")
        || rel_path_lower.contains("\\adapters\\")
    {
        return "lora";
    }
    if rel_path_lower.contains("/mtp/") || rel_path_lower.contains("\\mtp\\") {
        return "mtp";
    }
    if rel_path_lower.contains("/vision/")
        || rel_path_lower.contains("\\vision\\")
        || rel_path_lower.contains("/mmproj/")
        || rel_path_lower.contains("\\mmproj\\")
    {
        return "mmproj";
    }
    "weight"
}

fn derive_friendly_model_name(base_path: &Path, base_dir: &Path) -> String {
    let stem = base_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("local-model");
    let lower = stem.to_ascii_lowercase();
    if (lower.starts_with("model") || lower.contains("-00001-of-"))
        && let Some(folder) = base_dir.file_name().and_then(|n| n.to_str())
        && !folder.is_empty()
    {
        return folder.to_owned();
    }
    stem.to_owned()
}

/// Configurable base URLs allowing deterministic local mock HTTP servers in tests.
#[derive(Debug, Clone)]
pub struct CatalogEndpoints {
    pub huggingface_base: String,
    pub openface_base: String,
    pub pirateface_base: String,
    pub huggingbay_base: String,
}

impl Default for CatalogEndpoints {
    fn default() -> Self {
        Self {
            huggingface_base: "https://huggingface.co".to_owned(),
            openface_base: "https://openface.co".to_owned(),
            pirateface_base: "https://pirateface.co".to_owned(),
            huggingbay_base: "https://huggingbay.xyz".to_owned(),
        }
    }
}

/// Federated 4-source + local disk model catalog service.
pub struct CatalogService {
    client: reqwest::Client,
    endpoints: CatalogEndpoints,
    hardware: HardwareProfile,
    local_dirs: Arc<RwLock<Vec<PathBuf>>>,
}

impl CatalogService {
    pub fn new(
        hardware: HardwareProfile,
        local_dirs: Vec<PathBuf>,
        endpoints: CatalogEndpoints,
    ) -> DaemonResult<Self> {
        let client = reqwest::Client::builder()
            .user_agent("sonic-agentd/0.1.0")
            .connect_timeout(Duration::from_secs(6))
            .timeout(Duration::from_secs(15))
            .build()?;
        Ok(Self {
            client,
            endpoints,
            hardware,
            local_dirs: Arc::new(RwLock::new(local_dirs)),
        })
    }

    #[must_use]
    pub fn hardware(&self) -> &HardwareProfile {
        &self.hardware
    }

    pub async fn local_dirs(&self) -> Vec<PathBuf> {
        self.local_dirs.read().await.clone()
    }

    pub async fn set_local_dirs(&self, dirs: Vec<PathBuf>) -> Vec<PathBuf> {
        let mut deduped = Vec::new();
        for dir in dirs {
            if !dir.as_os_str().is_empty() && !deduped.contains(&dir) {
                deduped.push(dir);
            }
        }
        let mut guard = self.local_dirs.write().await;
        *guard = deduped.clone();
        deduped
    }

    pub async fn add_local_dir(&self, dir: PathBuf) -> Vec<PathBuf> {
        let mut guard = self.local_dirs.write().await;
        if !dir.as_os_str().is_empty() && !guard.contains(&dir) {
            guard.push(dir);
        }
        guard.clone()
    }

    pub async fn remove_local_dir(&self, dir: &Path) -> Vec<PathBuf> {
        let mut guard = self.local_dirs.write().await;
        guard.retain(|p| p != dir);
        guard.clone()
    }

    /// Scans configured local directories on a blocking worker thread.
    pub async fn scan_local(&self) -> DaemonResult<LocalModelsResponse> {
        let dirs = self.local_dirs().await;
        let hw = self.hardware.clone();
        let dirs_clone = dirs.clone();
        let models = tokio::task::spawn_blocking(move || scan_local_models(&dirs_clone, &hw))
            .await
            .map_err(|err| DaemonError::Internal(format!("local scan join error: {err}")))?;
        Ok(LocalModelsResponse {
            directories: dirs,
            hardware: self.hardware.clone(),
            models,
        })
    }

    /// Searches across one or all 4 remote sources + local disk in parallel.
    pub async fn search(
        &self,
        source_raw: &str,
        query: &str,
        format_filter: &str,
        limit: usize,
    ) -> DaemonResult<CatalogSearchResponse> {
        let parsed_source = CatalogSource::parse_filter(source_raw)?;
        let limit = limit.clamp(1, 100);
        let fmt_norm = format_filter.trim().to_ascii_lowercase();

        let targets: Vec<CatalogSource> = match parsed_source {
            Some(src) => vec![src],
            None => vec![
                CatalogSource::Local,
                CatalogSource::HuggingFace,
                CatalogSource::OpenFace,
                CatalogSource::PirateFace,
                CatalogSource::HuggingBay,
            ],
        };

        let mut models = Vec::new();
        let mut source_errors = Vec::new();

        let futs = targets.into_iter().map(|src| {
            let q = query.to_owned();
            async move {
                let res = match src {
                    CatalogSource::HuggingFace => self.search_huggingface(&q, limit).await,
                    CatalogSource::OpenFace => self.search_openface(&q, limit).await,
                    CatalogSource::PirateFace => self.search_pirateface(&q, limit).await,
                    CatalogSource::HuggingBay => self.search_huggingbay(&q, limit).await,
                    CatalogSource::Local => self.search_local(&q, limit).await,
                };
                (src, res)
            }
        });

        let results = futures::future::join_all(futs).await;
        for (src, outcome) in results {
            match outcome {
                Ok(mut items) => models.append(&mut items),
                Err(err) => {
                    if parsed_source.is_some() {
                        return Err(err);
                    }
                    source_errors.push(SourceQueryError {
                        source: src,
                        message: err.to_string(),
                    });
                }
            }
        }

        if !fmt_norm.is_empty() && fmt_norm != "all" {
            models.retain(|m| model_matches_format(m, &fmt_norm));
        }

        Ok(CatalogSearchResponse {
            query: query.to_owned(),
            source: if source_raw.trim().is_empty() {
                "all".to_owned()
            } else {
                source_raw.trim().to_ascii_lowercase()
            },
            format: if fmt_norm.is_empty() {
                "all".to_owned()
            } else {
                fmt_norm
            },
            total: models.len(),
            hardware: self.hardware.clone(),
            models,
            source_errors,
        })
    }

    /// Fetches detailed file list, SHA-256 hashes, download URLs, and mirrors for a specific model.
    pub async fn fetch_files(
        &self,
        source: CatalogSource,
        repo: &str,
        artifact_id: Option<&str>,
    ) -> DaemonResult<ModelFilesResponse> {
        match source {
            CatalogSource::HuggingFace => self.fetch_hf_files(repo).await,
            CatalogSource::OpenFace => self.fetch_openface_files(repo).await,
            CatalogSource::PirateFace => self.fetch_pirateface_files(repo).await,
            CatalogSource::HuggingBay => self.fetch_huggingbay_files(repo, artifact_id).await,
            CatalogSource::Local => self.fetch_local_files(repo).await,
        }
    }

    /// Fetches live global stats from `https://openface.co/api/v1/stats`.
    pub async fn fetch_openface_stats(&self) -> DaemonResult<OpenFaceStats> {
        let url = format!("{}/api/v1/stats", self.endpoints.openface_base);
        let body = self.get_text(&url, "openface", None).await?;
        parse_openface_stats_json(&body)
    }

    async fn search_local(&self, query: &str, limit: usize) -> DaemonResult<Vec<CatalogModel>> {
        let scanned = self.scan_local().await?;
        let q = query.trim().to_ascii_lowercase();
        let mut items: Vec<CatalogModel> = scanned
            .models
            .into_iter()
            .filter(|m| {
                q.is_empty()
                    || m.repo.to_ascii_lowercase().contains(&q)
                    || m.name.to_ascii_lowercase().contains(&q)
                    || m.files
                        .iter()
                        .any(|f| f.filename.to_ascii_lowercase().contains(&q))
            })
            .collect();
        items.truncate(limit);
        Ok(items)
    }

    async fn fetch_local_files(&self, repo: &str) -> DaemonResult<ModelFilesResponse> {
        let scanned = self.scan_local().await?;
        let found = scanned
            .models
            .into_iter()
            .find(|m| m.repo == repo || m.name == repo || m.id == repo)
            .ok_or_else(|| DaemonError::NotFound(format!("local model '{repo}' not found")))?;
        Ok(ModelFilesResponse {
            source: CatalogSource::Local,
            repo: found.repo,
            artifact_id: None,
            revision: None,
            magnet_uri: None,
            infohash: None,
            seeder_count: None,
            webseeds: Vec::new(),
            mirrors: Vec::new(),
            files: found.files,
            companions: found.companions,
        })
    }

    async fn search_huggingface(
        &self,
        query: &str,
        limit: usize,
    ) -> DaemonResult<Vec<CatalogModel>> {
        let url = format!("{}/api/models", self.endpoints.huggingface_base);
        let hf_token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
        let mut req = self.client.get(&url).query(&[
            ("search", query),
            ("limit", &limit.to_string()),
            ("sort", "downloads"),
            ("direction", "-1"),
        ]);
        if let Some(token) = hf_token {
            req = req.bearer_auth(token);
        }
        let resp = req.send().await?;
        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            return Err(DaemonError::Upstream {
                source_name: "huggingface".to_owned(),
                message: format!("HTTP {status}: {}", truncate_snippet(&body, 200)),
            });
        }
        parse_hf_models_json(&body, &self.hardware)
    }

    async fn fetch_hf_files(&self, repo: &str) -> DaemonResult<ModelFilesResponse> {
        let clean_repo = repo.trim().trim_matches('/');
        if !clean_repo.contains('/') {
            return Err(DaemonError::BadRequest(format!(
                "Hugging Face repo must be 'owner/name', got '{repo}'"
            )));
        }
        let url = format!(
            "{}/api/models/{clean_repo}/tree/main?recursive=true",
            self.endpoints.huggingface_base
        );
        let hf_token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
        let body = self
            .get_text(&url, "huggingface", hf_token.as_deref())
            .await?;
        let (files, companions) = parse_hf_tree_json(clean_repo, "main", &body, &self.hardware)?;
        Ok(ModelFilesResponse {
            source: CatalogSource::HuggingFace,
            repo: clean_repo.to_owned(),
            artifact_id: None,
            revision: Some("main".to_owned()),
            magnet_uri: None,
            infohash: None,
            seeder_count: None,
            webseeds: vec![format!(
                "{}/{clean_repo}/resolve/main/",
                self.endpoints.huggingface_base
            )],
            mirrors: vec![format!("{HUGGINGBAY_HF_MIRROR}/{clean_repo}/resolve/main/")],
            files,
            companions,
        })
    }

    async fn search_openface(&self, query: &str, limit: usize) -> DaemonResult<Vec<CatalogModel>> {
        let url = format!("{}/api/v1/repos", self.endpoints.openface_base);
        let resp = self
            .client
            .get(&url)
            .query(&[("q", query), ("limit", &limit.to_string())])
            .send()
            .await?;
        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            return Err(DaemonError::Upstream {
                source_name: "openface".to_owned(),
                message: format!("HTTP {status}: {}", truncate_snippet(&body, 200)),
            });
        }
        parse_openface_repos_json(&body, &self.hardware)
    }

    async fn fetch_openface_files(&self, repo: &str) -> DaemonResult<ModelFilesResponse> {
        let items = self.search_openface(repo, 12).await?;
        let found = items
            .into_iter()
            .find(|m| m.repo.eq_ignore_ascii_case(repo))
            .ok_or_else(|| DaemonError::NotFound(format!("OpenFace repo '{repo}' not found")))?;
        Ok(ModelFilesResponse {
            source: CatalogSource::OpenFace,
            repo: found.repo,
            artifact_id: None,
            revision: found.revision,
            magnet_uri: found.magnet_uri,
            infohash: found.infohash,
            seeder_count: found.seeder_count,
            webseeds: found.webseeds,
            mirrors: found.mirrors,
            files: found.files,
            companions: found.companions,
        })
    }

    async fn search_pirateface(
        &self,
        query: &str,
        limit: usize,
    ) -> DaemonResult<Vec<CatalogModel>> {
        let home_url = format!("{}/api/home", self.endpoints.pirateface_base);
        let cats_url = format!("{}/api/swarm/categories", self.endpoints.pirateface_base);

        let (home_res, cats_res) = futures::future::join(
            self.get_text(&home_url, "pirateface", None),
            self.get_text(&cats_url, "pirateface", None),
        )
        .await;

        let mut models = Vec::new();
        let mut seen_repos = HashSet::new();

        if let Ok(home_body) = home_res {
            for m in parse_pirateface_home_json(&home_body, query, &self.hardware)? {
                if seen_repos.insert(m.repo.to_ascii_lowercase()) {
                    models.push(m);
                }
            }
        } else if let Err(err) = home_res
            && cats_res.is_err()
        {
            return Err(err);
        }

        let trimmed_q = query.trim();
        let q_lower = trimmed_q.to_ascii_lowercase();

        // Also match top models advertised in `/api/swarm/categories` and hydrate them via `/api/models/cards?ids=...`
        if let Ok(cats_body) = cats_res
            && let Ok(categories) = parse_pirateface_categories_json(&cats_body)
        {
            let mut extra_ids = Vec::new();
            for cat in categories {
                let cat_matches =
                    !q_lower.is_empty() && cat.name.to_ascii_lowercase().contains(&q_lower);
                for repo_id in cat.top_models {
                    let repo_matches = q_lower.is_empty()
                        || cat_matches
                        || repo_id.to_ascii_lowercase().contains(&q_lower);
                    if repo_matches
                        && !seen_repos.contains(&repo_id.to_ascii_lowercase())
                        && !extra_ids.contains(&repo_id)
                    {
                        extra_ids.push(repo_id);
                    }
                }
            }
            if !extra_ids.is_empty() {
                extra_ids.truncate(limit.min(20));
                let ids_param = extra_ids.join(",");
                let cards_url = format!("{}/api/models/cards", self.endpoints.pirateface_base);
                if let Ok(resp) = self
                    .client
                    .get(&cards_url)
                    .query(&[("ids", ids_param.as_str())])
                    .send()
                    .await
                    && resp.status().is_success()
                    && let Ok(cards_body) = resp.text().await
                    && let Ok(card_models) =
                        parse_pirateface_cards_json(&cards_body, &self.hardware)
                {
                    for m in card_models {
                        if seen_repos.insert(m.repo.to_ascii_lowercase()) {
                            models.push(m);
                        }
                    }
                }
            }
        }

        // Direct owner/name lookup via `/api/models/{owner}/{name}/detail` when query is a repo slug
        if trimmed_q.contains('/')
            && !seen_repos.contains(&q_lower)
            && let Ok(files_resp) = self.fetch_pirateface_files(trimmed_q).await
        {
            let (owner, name) = split_owner_name(&files_resp.repo);
            let total_size: u64 = files_resp.files.iter().map(|f| f.size_bytes).sum();
            let min_weight = files_resp
                .files
                .iter()
                .filter(|f| f.role == "weight" && f.size_bytes > 0)
                .map(|f| f.size_bytes)
                .min();
            let fit = compute_hardware_fit(min_weight.unwrap_or(total_size), &self.hardware);
            let formats = collect_formats_from_files(&files_resp.files);
            models.insert(
                0,
                CatalogModel {
                    id: format!("pirateface:{}", files_resp.repo),
                    source: CatalogSource::PirateFace,
                    repo: files_resp.repo.clone(),
                    owner,
                    name,
                    artifact_id: None,
                    revision: files_resp.revision,
                    task: None,
                    summary: None,
                    license: None,
                    tags: Vec::new(),
                    formats,
                    downloads: 0,
                    likes: 0,
                    size_bytes: total_size,
                    min_quant_bytes: min_weight,
                    seeder_count: files_resp.seeder_count,
                    leecher_count: None,
                    swarm_health: files_resp
                        .seeder_count
                        .map(|s| if s > 0 { "seeded" } else { "unseeded" }.to_owned()),
                    verified_org: None,
                    verification_status: None,
                    scan_status: None,
                    magnet_uri: files_resp.magnet_uri,
                    infohash: files_resp.infohash,
                    webseeds: files_resp.webseeds,
                    mirrors: files_resp.mirrors,
                    web_url: Some(format!("https://pirateface.co/models/{}", files_resp.repo)),
                    updated_at: None,
                    files: files_resp.files,
                    companions: files_resp.companions,
                    fit,
                },
            );
        }

        models.truncate(limit);
        Ok(models)
    }

    async fn fetch_pirateface_files(&self, repo: &str) -> DaemonResult<ModelFilesResponse> {
        let clean_repo = repo.trim().trim_matches('/');
        let Some((owner, name)) = clean_repo.split_once('/') else {
            return Err(DaemonError::BadRequest(format!(
                "PirateFace repo must be 'owner/name', got '{repo}'"
            )));
        };

        let detail_url = format!(
            "{}/api/models/{owner}/{name}/detail",
            self.endpoints.pirateface_base
        );
        let swarms_url = format!(
            "{}/api/models/{owner}/{name}/swarms",
            self.endpoints.pirateface_base
        );
        let torrents_url = format!(
            "{}/api/torrents?repo={clean_repo}",
            self.endpoints.pirateface_base
        );

        let (detail_res, swarms_res, torrents_res) = futures::future::join3(
            self.get_text(&detail_url, "pirateface", None),
            self.get_text(&swarms_url, "pirateface", None),
            self.get_text(&torrents_url, "pirateface", None),
        )
        .await;

        let detail_body = detail_res?;
        let mut files = parse_pirateface_detail_json(clean_repo, &detail_body, &self.hardware)?;

        let swarms = swarms_res
            .ok()
            .and_then(|body| parse_pirateface_swarms_json(&body).ok())
            .unwrap_or_default();
        let torrent = torrents_res
            .ok()
            .and_then(|body| parse_pirateface_torrents_json(&body).ok());

        let primary_swarm = swarms.first();
        let mut webseeds = Vec::new();
        if let Some(ws) = primary_swarm.and_then(|s| s.webseed_base.clone()) {
            webseeds.push(ws);
        }

        if let Some(ref tor) = torrent {
            for file in &mut files {
                if file.sha256.is_none()
                    && let Some(hash) = tor.file_hashes.get(&file.path)
                {
                    file.sha256 = Some(hash.clone());
                }
            }
            // Add any files present in torrent metadata that weren't in detail
            let existing: HashSet<String> = files.iter().map(|f| f.path.clone()).collect();
            for (path, hash) in &tor.file_hashes {
                if !existing.contains(path) && is_model_artifact_path(path) {
                    let mirror_url = webseeds
                        .first()
                        .map(|ws| join_webseed_url(ws, path))
                        .unwrap_or_else(|| {
                            format!("https://huggingface.co/{clean_repo}/resolve/main/{path}")
                        });
                    files.push(build_catalog_file(
                        path,
                        0,
                        Some(hash.clone()),
                        Some(mirror_url),
                        Vec::new(),
                        None,
                        &self.hardware,
                    ));
                }
            }
        }

        // Add PirateFace webseed as a mirror URL for every file
        if let Some(ws_base) = webseeds.first() {
            for file in &mut files {
                let ws_url = join_webseed_url(ws_base, &file.path);
                if file.download_url.is_none() {
                    file.download_url = Some(ws_url);
                } else if !file.mirror_urls.contains(&ws_url) {
                    file.mirror_urls.push(ws_url);
                }
            }
        }

        let companions = extract_companions(&files);
        let seeder_count = torrent
            .as_ref()
            .and_then(|t| t.seeders)
            .or_else(|| primary_swarm.and_then(|s| s.seeders));
        let revision = torrent
            .as_ref()
            .and_then(|t| t.revision.clone())
            .or_else(|| primary_swarm.and_then(|s| s.revision.clone()));

        Ok(ModelFilesResponse {
            source: CatalogSource::PirateFace,
            repo: clean_repo.to_owned(),
            artifact_id: None,
            revision,
            magnet_uri: primary_swarm.and_then(|s| s.magnet.clone()),
            infohash: primary_swarm
                .and_then(|s| s.infohash_v2.clone().or_else(|| s.infohash.clone())),
            seeder_count,
            webseeds,
            mirrors: vec![format!("https://huggingface.co/{clean_repo}/resolve/main/")],
            files,
            companions,
        })
    }

    async fn search_huggingbay(
        &self,
        query: &str,
        limit: usize,
    ) -> DaemonResult<Vec<CatalogModel>> {
        let url = format!("{}/api/v1/search", self.endpoints.huggingbay_base);
        let resp = self
            .client
            .get(&url)
            .query(&[("q", query), ("limit", &limit.to_string())])
            .send()
            .await?;
        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            return Err(DaemonError::Upstream {
                source_name: "huggingbay".to_owned(),
                message: format!("HTTP {status}: {}", truncate_snippet(&body, 200)),
            });
        }
        parse_huggingbay_search_json(&body, &self.hardware)
    }

    async fn fetch_huggingbay_files(
        &self,
        repo: &str,
        artifact_id: Option<&str>,
    ) -> DaemonResult<ModelFilesResponse> {
        let resolved_id = match artifact_id {
            Some(id) if !id.trim().is_empty() => id.trim().to_owned(),
            _ => {
                // Discover artifact_id via search by repo name
                let found = self.search_huggingbay(repo, 10).await?;
                found
                    .into_iter()
                    .find(|m| m.repo.eq_ignore_ascii_case(repo))
                    .and_then(|m| m.artifact_id)
                    .ok_or_else(|| {
                        DaemonError::NotFound(format!(
                            "HuggingBay artifact_id not found for repo '{repo}'"
                        ))
                    })?
            }
        };

        let url = format!(
            "{}/api/v1/artifacts/{resolved_id}/download-plan",
            self.endpoints.huggingbay_base
        );
        let body = self.get_text(&url, "huggingbay", None).await?;
        let (files, companions) = parse_huggingbay_download_plan_json(repo, &body, &self.hardware)?;

        Ok(ModelFilesResponse {
            source: CatalogSource::HuggingBay,
            repo: repo.to_owned(),
            artifact_id: Some(resolved_id),
            revision: Some("main".to_owned()),
            magnet_uri: None,
            infohash: None,
            seeder_count: None,
            webseeds: vec![format!("{HUGGINGBAY_HF_MIRROR}/{repo}/resolve/main/")],
            mirrors: vec![format!("{HUGGINGBAY_HF_MIRROR}/{repo}/resolve/main/")],
            files,
            companions,
        })
    }

    async fn get_text(
        &self,
        url: &str,
        source_name: &str,
        bearer_token: Option<&str>,
    ) -> DaemonResult<String> {
        let mut req = self.client.get(url);
        if let Some(tok) = bearer_token {
            req = req.bearer_auth(tok);
        }
        let resp = req.send().await?;
        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            return Err(DaemonError::Upstream {
                source_name: source_name.to_owned(),
                message: format!("HTTP {status}: {}", truncate_snippet(&body, 200)),
            });
        }
        Ok(body)
    }
}

// ---------------------------------------------------------------------------
// Pure JSON parsers for all 4 sources (unit-tested against real API shapes)
// ---------------------------------------------------------------------------

/// Parses `GET https://huggingface.co/api/models?...` response JSON.
pub fn parse_hf_models_json(body: &str, hw: &HardwareProfile) -> DaemonResult<Vec<CatalogModel>> {
    let items: Vec<Value> = serde_json::from_str(body)?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let repo = item
            .get("id")
            .or_else(|| item.get("modelId"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if repo.is_empty() {
            continue;
        }
        let (owner, name) = split_owner_name(&repo);
        let tags = string_array(item.get("tags"));
        let license = tags
            .iter()
            .find_map(|t| t.strip_prefix("license:").map(ToOwned::to_owned));
        let mut formats = Vec::new();
        if tags.iter().any(|t| t.eq_ignore_ascii_case("gguf"))
            || repo.to_ascii_lowercase().contains("gguf")
        {
            formats.push("gguf".to_owned());
        }
        if tags.iter().any(|t| t.eq_ignore_ascii_case("safetensors"))
            || item
                .get("library_name")
                .and_then(Value::as_str)
                .is_some_and(|l| l.eq_ignore_ascii_case("transformers"))
        {
            formats.push("safetensors".to_owned());
        }
        let downloads = item.get("downloads").and_then(Value::as_u64).unwrap_or(0);
        let likes = item.get("likes").and_then(Value::as_u64).unwrap_or(0);
        let task = item
            .get("pipeline_tag")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let updated_at = item
            .get("lastModified")
            .or_else(|| item.get("createdAt"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        out.push(CatalogModel {
            id: format!("huggingface:{repo}"),
            source: CatalogSource::HuggingFace,
            repo: repo.clone(),
            owner,
            name,
            artifact_id: None,
            revision: Some("main".to_owned()),
            task,
            summary: None,
            license,
            tags,
            formats,
            downloads,
            likes,
            size_bytes: 0,
            min_quant_bytes: None,
            seeder_count: None,
            leecher_count: None,
            swarm_health: None,
            verified_org: None,
            verification_status: None,
            scan_status: None,
            magnet_uri: None,
            infohash: None,
            webseeds: vec![format!("https://huggingface.co/{repo}/resolve/main/")],
            mirrors: vec![format!("{HUGGINGBAY_HF_MIRROR}/{repo}/resolve/main/")],
            web_url: Some(format!("https://huggingface.co/{repo}")),
            updated_at,
            files: Vec::new(),
            companions: Vec::new(),
            fit: compute_hardware_fit(0, hw),
        });
    }
    Ok(out)
}

/// Parses `GET https://huggingface.co/api/models/{repo}/tree/main?recursive=true`.
pub fn parse_hf_tree_json(
    repo: &str,
    revision: &str,
    body: &str,
    hw: &HardwareProfile,
) -> DaemonResult<(Vec<CatalogFile>, Vec<CatalogFile>)> {
    let entries: Vec<Value> = serde_json::from_str(body)?;
    let mut files = Vec::new();

    for entry in entries {
        if entry.get("type").and_then(Value::as_str) != Some("file") {
            continue;
        }
        let Some(path) = entry.get("path").and_then(Value::as_str) else {
            continue;
        };
        if !is_model_artifact_path(path) {
            continue;
        }
        let size = entry
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(Value::as_u64)
            .or_else(|| entry.get("size").and_then(Value::as_u64))
            .unwrap_or(0);
        let sha256 = entry
            .get("lfs")
            .and_then(|l| l.get("oid"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let download_url = format!("https://huggingface.co/{repo}/resolve/{revision}/{path}");
        let mirror_urls = vec![format!(
            "{HUGGINGBAY_HF_MIRROR}/{repo}/resolve/{revision}/{path}"
        )];

        files.push(build_catalog_file(
            path,
            size,
            sha256,
            Some(download_url),
            mirror_urls,
            None,
            hw,
        ));
    }

    let companions = extract_companions(&files);
    Ok((files, companions))
}

/// Parses `GET https://openface.co/api/v1/repos?q=...&limit=...`.
pub fn parse_openface_repos_json(
    body: &str,
    hw: &HardwareProfile,
) -> DaemonResult<Vec<CatalogModel>> {
    let root: Value = serde_json::from_str(body)?;
    let items = root
        .get("items")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(manifest) = item.get("manifest") else {
            continue;
        };
        let repo = manifest
            .get("repo_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if repo.is_empty() {
            continue;
        }
        let (owner, name) = split_owner_name(&repo);
        let revision = manifest
            .get("revision")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let license = manifest
            .get("license")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let tags = string_array(manifest.get("tags"));
        let total_size_bytes = manifest
            .get("total_size_bytes")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let min_quant_bytes = item.get("min_quant_bytes").and_then(Value::as_u64);
        let magnet_uri = manifest
            .get("magnet_uri")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let infohash = manifest
            .get("infohash_v2")
            .or_else(|| manifest.get("infohash_v1"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let webseeds = string_array(manifest.get("webseeds"));
        let regional_mirrors = build_openface_regional_mirrors(&webseeds);

        let security_status = manifest
            .get("security")
            .and_then(|s| s.get("status"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        let mut files = Vec::new();
        if let Some(raw_files) = manifest.get("files").and_then(Value::as_array) {
            for rf in raw_files {
                let Some(path) = rf.get("path").and_then(Value::as_str) else {
                    continue;
                };
                if !is_model_artifact_path(path) {
                    continue;
                }
                let size_bytes = rf.get("size_bytes").and_then(Value::as_u64).unwrap_or(0);
                let sha256 = rf
                    .get("sha256")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let primary_url = webseeds.first().map(|ws| join_webseed_url(ws, path));
                let mut file_mirrors: Vec<String> = webseeds
                    .iter()
                    .skip(1)
                    .map(|ws| join_webseed_url(ws, path))
                    .collect();
                for rm in &regional_mirrors {
                    let candidate = join_webseed_url(rm, path);
                    if !file_mirrors.contains(&candidate) {
                        file_mirrors.push(candidate);
                    }
                }
                files.push(build_catalog_file(
                    path,
                    size_bytes,
                    sha256,
                    primary_url,
                    file_mirrors,
                    None,
                    hw,
                ));
            }
        }

        let companions = extract_companions(&files);
        let formats = collect_formats_from_files_and_tags(&files, &tags);
        let fit_basis = min_quant_bytes
            .or_else(|| {
                files
                    .iter()
                    .filter(|f| f.role == "weight" && f.size_bytes > 0)
                    .map(|f| f.size_bytes)
                    .min()
            })
            .unwrap_or(total_size_bytes);

        let seeder_count = item.get("seeder_count").and_then(Value::as_u64);
        let leecher_count = item.get("tracker_leechers").and_then(Value::as_u64);
        let swarm_health = item
            .get("health")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let verified_org = item.get("verified_org").and_then(Value::as_bool);
        let updated_at = item
            .get("updated_at")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        out.push(CatalogModel {
            id: format!("openface:{repo}"),
            source: CatalogSource::OpenFace,
            repo: repo.clone(),
            owner,
            name,
            artifact_id: None,
            revision,
            task: None,
            summary: manifest
                .get("security")
                .and_then(|s| s.get("notes"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            license,
            tags,
            formats,
            downloads: 0,
            likes: 0,
            size_bytes: total_size_bytes,
            min_quant_bytes,
            seeder_count,
            leecher_count,
            swarm_health,
            verified_org,
            verification_status: verified_org
                .map(|v| if v { "verified_org" } else { "unverified" }.to_owned()),
            scan_status: security_status,
            magnet_uri,
            infohash,
            webseeds,
            mirrors: regional_mirrors,
            web_url: Some(format!("https://openface.co/repo/{repo}")),
            updated_at,
            files,
            companions,
            fit: compute_hardware_fit(fit_basis, hw),
        });
    }

    Ok(out)
}

/// Parses `GET https://openface.co/api/v1/stats`.
pub fn parse_openface_stats_json(body: &str) -> DaemonResult<OpenFaceStats> {
    Ok(serde_json::from_str(body)?)
}

/// Parses `GET https://pirateface.co/api/home` and filters gracefully by `query`.
pub fn parse_pirateface_home_json(
    body: &str,
    query: &str,
    hw: &HardwareProfile,
) -> DaemonResult<Vec<CatalogModel>> {
    let root: Value = serde_json::from_str(body)?;
    let mut raw_entries = Vec::new();
    for bucket in ["makers", "spotlights", "needsSeeders", "creator"] {
        if let Some(arr) = root.get(bucket).and_then(Value::as_array) {
            raw_entries.extend(arr.iter().cloned());
        }
    }
    let q = query.trim().to_ascii_lowercase();
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for entry in raw_entries {
        if let Some(model) = parse_pirateface_card_value(&entry, hw) {
            if !seen.insert(model.repo.to_ascii_lowercase()) {
                continue;
            }
            if q.is_empty()
                || model.repo.to_ascii_lowercase().contains(&q)
                || model.name.to_ascii_lowercase().contains(&q)
                || model.owner.to_ascii_lowercase().contains(&q)
                || model
                    .task
                    .as_deref()
                    .is_some_and(|t| t.to_ascii_lowercase().contains(&q))
                || model
                    .formats
                    .iter()
                    .any(|f| f.to_ascii_lowercase().contains(&q))
            {
                out.push(model);
            }
        }
    }
    Ok(out)
}

/// Parses `GET https://pirateface.co/api/models/cards?ids=...`.
pub fn parse_pirateface_cards_json(
    body: &str,
    hw: &HardwareProfile,
) -> DaemonResult<Vec<CatalogModel>> {
    let val: Value = serde_json::from_str(body)?;
    let arr = val
        .as_array()
        .or_else(|| val.get("models").and_then(Value::as_array))
        .or_else(|| val.get("cards").and_then(Value::as_array))
        .cloned()
        .unwrap_or_default();
    let mut out = Vec::new();
    for entry in arr {
        if let Some(model) = parse_pirateface_card_value(&entry, hw) {
            out.push(model);
        }
    }
    Ok(out)
}

fn parse_pirateface_card_value(entry: &Value, hw: &HardwareProfile) -> Option<CatalogModel> {
    let repo = entry.get("id").and_then(Value::as_str)?.to_owned();
    if repo.is_empty() {
        return None;
    }
    let (owner_split, name_split) = split_owner_name(&repo);
    let owner = entry
        .get("author")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or(owner_split);
    let name = entry
        .get("name")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or(name_split);
    let task = entry
        .get("task")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let license = entry
        .get("license")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let revision = entry
        .get("revision")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let size_bytes = entry
        .get("sizeBytes")
        .or_else(|| entry.get("repoBytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let downloads = entry.get("downloads").and_then(Value::as_u64).unwrap_or(0);
    let likes = entry.get("likes").and_then(Value::as_u64).unwrap_or(0);
    let seed = entry.get("seed").and_then(Value::as_u64);
    let leech = entry.get("leech").and_then(Value::as_u64);
    let seeded = entry
        .get("seeded")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let fmt = entry
        .get("format")
        .and_then(Value::as_str)
        .map(|f| f.to_ascii_lowercase());
    let formats = fmt.into_iter().collect();

    let swarm_health = match (seeded, seed) {
        (true, Some(s)) if s >= 10 => Some("healthy".to_owned()),
        (true, _) => Some("seeded".to_owned()),
        _ => Some("needs_seeders".to_owned()),
    };

    let mut webseeds = Vec::new();
    if let Some(ref rev) = revision {
        webseeds.push(format!("https://pirateface.co/api/ws/{repo}/{rev}/"));
    }

    Some(CatalogModel {
        id: format!("pirateface:{repo}"),
        source: CatalogSource::PirateFace,
        repo: repo.clone(),
        owner,
        name,
        artifact_id: None,
        revision,
        task,
        summary: entry
            .get("baseModel")
            .and_then(Value::as_str)
            .map(|b| format!("Base model: {b}")),
        license,
        tags: entry
            .get("type")
            .and_then(Value::as_str)
            .map(|t| vec![t.to_owned()])
            .unwrap_or_default(),
        formats,
        downloads,
        likes,
        size_bytes,
        min_quant_bytes: None,
        seeder_count: seed,
        leecher_count: leech,
        swarm_health,
        verified_org: entry.get("authorUpload").and_then(Value::as_bool),
        verification_status: None,
        scan_status: None,
        magnet_uri: None,
        infohash: None,
        webseeds,
        mirrors: vec![format!("https://huggingface.co/{repo}/resolve/main/")],
        web_url: Some(format!("https://pirateface.co/models/{repo}")),
        updated_at: None,
        files: Vec::new(),
        companions: Vec::new(),
        fit: compute_hardware_fit(size_bytes, hw),
    })
}

/// Parses `GET https://pirateface.co/api/models/{owner}/{name}/detail`.
pub fn parse_pirateface_detail_json(
    repo: &str,
    body: &str,
    hw: &HardwareProfile,
) -> DaemonResult<Vec<CatalogFile>> {
    let root: Value = serde_json::from_str(body)?;
    let raw_files = root
        .get("model")
        .and_then(|m| m.get("files"))
        .or_else(|| root.get("files"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut out = Vec::new();
    for rf in raw_files {
        let Some(path) = rf.get("path").and_then(Value::as_str) else {
            continue;
        };
        if !is_model_artifact_path(path) {
            continue;
        }
        let size = rf
            .get("size")
            .or_else(|| rf.get("sizeBytes"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let sha256 = rf
            .get("sha256")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let web_seed_url = rf
            .get("webSeedUrl")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .or_else(|| Some(format!("https://huggingface.co/{repo}/resolve/main/{path}")));

        out.push(build_catalog_file(
            path,
            size,
            sha256,
            web_seed_url,
            Vec::new(),
            None,
            hw,
        ));
    }
    Ok(out)
}

/// Parses `GET https://pirateface.co/api/models/{owner}/{name}/swarms`.
pub fn parse_pirateface_swarms_json(body: &str) -> DaemonResult<Vec<PirateFaceSwarm>> {
    let items: Vec<Value> = serde_json::from_str(body)?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let magnet = item
            .get("magnet")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let webseed_base = magnet.as_deref().and_then(extract_magnet_ws_param);
        out.push(PirateFaceSwarm {
            id: item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            revision: item
                .get("revision")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            magnet,
            infohash: item
                .get("infohash")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            infohash_v2: item
                .get("infohashV2")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            served_spec: item
                .get("servedSpec")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            license: item
                .get("license")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
            seeders: item.get("seeders").and_then(Value::as_u64),
            leechers: item.get("leechers").and_then(Value::as_u64),
            webseed_base,
        });
    }
    Ok(out)
}

/// Parses `GET https://pirateface.co/api/torrents?repo={repoId}`.
pub fn parse_pirateface_torrents_json(body: &str) -> DaemonResult<PirateFaceTorrentInfo> {
    let root: Value = serde_json::from_str(body)?;
    let mut file_hashes = HashMap::new();
    if let Some(files) = root.get("files").and_then(Value::as_array) {
        for f in files {
            if let (Some(path), Some(sha)) = (
                f.get("path").and_then(Value::as_str),
                f.get("sha256").and_then(Value::as_str),
            ) {
                file_hashes.insert(path.to_owned(), sha.to_owned());
            }
        }
    }
    Ok(PirateFaceTorrentInfo {
        repo_id: root
            .get("repoId")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        revision: root
            .get("revision")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        seeders: root.get("seeders").and_then(Value::as_u64),
        leechers: root.get("leechers").and_then(Value::as_u64),
        status: root
            .get("status")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        file_hashes,
    })
}

/// Parses `GET https://pirateface.co/api/swarm/categories`.
pub fn parse_pirateface_categories_json(body: &str) -> DaemonResult<Vec<PirateFaceCategory>> {
    let items: Vec<Value> = serde_json::from_str(body)?;
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(PirateFaceCategory {
            name: item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            seeders: item.get("seeders").and_then(Value::as_u64).unwrap_or(0),
            downloaders: item.get("downloaders").and_then(Value::as_u64).unwrap_or(0),
            top_models: string_array(item.get("topModels")),
        });
    }
    Ok(out)
}

/// Parses `GET https://huggingbay.xyz/api/v1/search?q=...&limit=...`.
pub fn parse_huggingbay_search_json(
    body: &str,
    hw: &HardwareProfile,
) -> DaemonResult<Vec<CatalogModel>> {
    let root: Value = serde_json::from_str(body)?;
    let rows = root
        .get("rows")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let artifact_id = row.get("id").and_then(Value::as_str).map(ToOwned::to_owned);
        let repo = row
            .get("repo")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if repo.is_empty() {
            continue;
        }
        let (owner_split, name_split) = split_owner_name(&repo);
        let owner = row
            .get("owner")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or(owner_split);
        let name = row
            .get("name")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .unwrap_or(name_split);
        let task = row
            .get("task")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let summary = row
            .get("summary")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let license = row
            .get("license")
            .or_else(|| row.get("licenseLabel"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let tags = string_array(row.get("tags"));
        let formats = string_array(row.get("formats"))
            .into_iter()
            .filter_map(|f| {
                let lower = f.to_ascii_lowercase();
                if lower.contains("gguf") {
                    Some("gguf".to_owned())
                } else if lower.contains("safetensors") {
                    Some("safetensors".to_owned())
                } else {
                    None
                }
            })
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        let downloads = row
            .get("downloadCount")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let likes = row.get("stars").and_then(Value::as_u64).unwrap_or(0);
        let size_bytes = row.get("sizeBytes").and_then(Value::as_u64).unwrap_or(0);
        let default_download_bytes = row.get("defaultDownloadBytes").and_then(Value::as_u64);
        let verification_status = row
            .get("verificationStatus")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let scan_status = row
            .get("scanStatus")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let web_url = row
            .get("webUrl")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let updated_at = row
            .get("updatedAt")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        let fit_basis = default_download_bytes.unwrap_or(size_bytes);

        out.push(CatalogModel {
            id: format!("huggingbay:{}", artifact_id.as_deref().unwrap_or(&repo)),
            source: CatalogSource::HuggingBay,
            repo: repo.clone(),
            owner,
            name,
            artifact_id,
            revision: Some("main".to_owned()),
            task,
            summary,
            license,
            tags,
            formats,
            downloads,
            likes,
            size_bytes,
            min_quant_bytes: default_download_bytes,
            seeder_count: None,
            leecher_count: None,
            swarm_health: None,
            verified_org: None,
            verification_status,
            scan_status,
            magnet_uri: None,
            infohash: None,
            webseeds: vec![format!("{HUGGINGBAY_HF_MIRROR}/{repo}/resolve/main/")],
            mirrors: vec![format!("{HUGGINGBAY_HF_MIRROR}/{repo}/resolve/main/")],
            web_url,
            updated_at,
            files: Vec::new(),
            companions: Vec::new(),
            fit: compute_hardware_fit(fit_basis, hw),
        });
    }
    Ok(out)
}

/// Parses `GET https://huggingbay.xyz/api/v1/artifacts/{id}/download-plan`.
pub fn parse_huggingbay_download_plan_json(
    repo: &str,
    body: &str,
    hw: &HardwareProfile,
) -> DaemonResult<(Vec<CatalogFile>, Vec<CatalogFile>)> {
    let root: Value = serde_json::from_str(body)?;
    let mut raw_files = root
        .get("files")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if raw_files.is_empty()
        && let Some(rec) = root.get("recommendedFile")
        && rec.is_object()
    {
        raw_files.push(rec.clone());
    }

    let mut files = Vec::new();
    for rf in raw_files {
        let Some(path) = rf.get("path").and_then(Value::as_str) else {
            continue;
        };
        if !is_model_artifact_path(path) {
            continue;
        }
        let size = rf
            .get("sizeBytes")
            .or_else(|| rf.get("declaredSizeBytes"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let sha256 = rf
            .get("sha256")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let verified_url = rf
            .get("verifiedDownloadUrl")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let direct_url = rf
            .get("downloadUrl")
            .or_else(|| rf.get("downloadEndpoint"))
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        let primary_url = verified_url.or_else(|| direct_url.clone());
        let mut mirrors = Vec::new();
        if let Some(d) = direct_url
            && primary_url.as_deref() != Some(d.as_str())
        {
            mirrors.push(d);
        }
        if !repo.is_empty() {
            mirrors.push(format!("{HUGGINGBAY_HF_MIRROR}/{repo}/resolve/main/{path}"));
            mirrors.push(format!("https://huggingface.co/{repo}/resolve/main/{path}"));
        }

        files.push(build_catalog_file(
            path,
            size,
            sha256,
            primary_url,
            mirrors,
            None,
            hw,
        ));
    }

    let companions = extract_companions(&files);
    Ok((files, companions))
}

// ---------------------------------------------------------------------------
// Local Disk Models Scanner
// ---------------------------------------------------------------------------

/// Scans local directories for `.gguf` and `.safetensors` models, grouping companions (`mmproj`, `mtp`)
/// alongside their main weights and computing RTX 4060 / detected GPU VRAM fit badges.
#[must_use]
pub fn scan_local_models(dirs: &[PathBuf], hw: &HardwareProfile) -> Vec<CatalogModel> {
    let mut grouped: BTreeMap<PathBuf, Vec<(PathBuf, u64)>> = BTreeMap::new();
    let mut seen_files: HashSet<PathBuf> = HashSet::new();

    for root in dirs {
        if !root.exists() {
            continue;
        }
        for entry in WalkDir::new(root)
            .max_depth(4)
            .follow_links(false)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            if !is_model_artifact_path(&path.to_string_lossy()) {
                continue;
            }
            let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            if !seen_files.insert(canonical) {
                continue;
            }
            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            let parent = path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| root.clone());
            grouped
                .entry(parent)
                .or_default()
                .push((path.to_path_buf(), size));
        }
    }

    let mut models = Vec::new();
    for (dir, mut entries) in grouped {
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        let folder_name = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_owned();

        let mut files = Vec::new();
        for (file_path, size) in entries {
            let filename = file_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_owned();
            files.push(build_catalog_file(
                &filename,
                size,
                None,
                None,
                Vec::new(),
                Some(file_path.to_string_lossy().into_owned()),
                hw,
            ));
        }

        let companions = extract_companions(&files);
        let main_weights: Vec<&CatalogFile> = files.iter().filter(|f| f.role == "weight").collect();
        let total_size: u64 = files.iter().map(|f| f.size_bytes).sum();
        let primary_weight_size = main_weights
            .iter()
            .map(|f| f.size_bytes)
            .max()
            .unwrap_or(total_size);
        let min_weight = main_weights.iter().map(|f| f.size_bytes).min();
        let formats = collect_formats_from_files(&files);

        let mut tags = vec!["local".to_owned()];
        if companions.iter().any(|c| c.role == "mmproj") {
            tags.push("multimodal".to_owned());
            tags.push("mmproj".to_owned());
        }
        if companions.iter().any(|c| c.role == "mtp") {
            tags.push("mtp".to_owned());
            tags.push("speculative".to_owned());
        }
        if companions.iter().any(|c| c.role == "lora") {
            tags.push("lora".to_owned());
        }

        let repo = format!("local/{folder_name}");
        models.push(CatalogModel {
            id: format!("local:{}", dir.to_string_lossy()),
            source: CatalogSource::Local,
            repo,
            owner: "local".to_owned(),
            name: folder_name,
            artifact_id: None,
            revision: None,
            task: Some("text-generation".to_owned()),
            summary: Some(format!("Local directory: {}", dir.display())),
            license: None,
            tags,
            formats,
            downloads: 0,
            likes: 0,
            size_bytes: total_size,
            min_quant_bytes: min_weight,
            seeder_count: None,
            leecher_count: None,
            swarm_health: None,
            verified_org: None,
            verification_status: Some("local_disk".to_owned()),
            scan_status: Some("local".to_owned()),
            magnet_uri: None,
            infohash: None,
            webseeds: Vec::new(),
            mirrors: Vec::new(),
            web_url: None,
            updated_at: None,
            files,
            companions,
            fit: compute_hardware_fit(primary_weight_size, hw),
        });
    }

    models
}

// ---------------------------------------------------------------------------
// Classification & URL Helpers
// ---------------------------------------------------------------------------

fn build_catalog_file(
    path: &str,
    size_bytes: u64,
    sha256: Option<String>,
    download_url: Option<String>,
    mirror_urls: Vec<String>,
    local_path: Option<String>,
    hw: &HardwareProfile,
) -> CatalogFile {
    let filename = path.rsplit(['/', '\\']).next().unwrap_or(path).to_owned();
    let format = detect_file_format(&filename);
    let role = detect_file_role(&filename);
    let quant = detect_quantization(&filename);
    let fit = compute_hardware_fit(size_bytes, hw);
    CatalogFile {
        path: path.to_owned(),
        filename,
        size_bytes,
        format,
        quant,
        role,
        sha256,
        download_url,
        mirror_urls,
        local_path,
        fit,
    }
}

fn is_model_artifact_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".gguf")
        || lower.ends_with(".sonic")
        || lower.ends_with(".safetensors")
        || (lower.ends_with(".bin") && lower.contains("eagle"))
}

fn detect_file_format(filename: &str) -> String {
    let lower = filename.to_ascii_lowercase();
    if lower.ends_with(".sonic") {
        "sonic".to_owned()
    } else if lower.ends_with(".gguf") {
        "gguf".to_owned()
    } else if lower.ends_with(".safetensors") {
        "safetensors".to_owned()
    } else if lower.ends_with(".bin") && lower.contains("eagle") {
        "eagle".to_owned()
    } else {
        "other".to_owned()
    }
}

fn detect_file_role(filename: &str) -> String {
    let lower = filename.to_ascii_lowercase();
    if lower.contains("mmproj")
        || lower.contains("projector")
        || lower.contains("clip-vit")
        || lower.contains("siglip")
        || lower.contains("-vision")
        || lower.contains("_vision")
        || lower.starts_with("vision-")
        || lower.starts_with("vision_")
    {
        "mmproj".to_owned()
    } else if lower.starts_with("mtp")
        || lower.contains("-mtp")
        || lower.contains("_mtp")
        || lower.contains(".mtp")
        || lower.contains("-draft")
        || lower.contains("_draft")
        || lower.starts_with("eagle")
        || lower.contains("-eagle")
        || lower.contains("_eagle")
        || lower.contains("-assistant")
    {
        "mtp".to_owned()
    } else if lower.contains("lora")
        || lower.contains("dora")
        || lower.starts_with("adapter_model")
        || lower.contains("-adapter")
        || lower.contains("_adapter")
    {
        "lora".to_owned()
    } else if lower.ends_with(".gguf")
        || lower.ends_with(".sonic")
        || lower.ends_with(".safetensors")
    {
        "weight".to_owned()
    } else {
        "other".to_owned()
    }
}

fn detect_quantization(filename: &str) -> Option<String> {
    let upper = filename.to_ascii_uppercase();
    const QUANTS: [&str; 32] = [
        "MUSE-VQ8", "MUSE_VQ8", "VQ8", "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ2_XXS",
        "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M", "TQ2_0", "TQ1_0", "Q8_0", "Q6_K_L", "Q6_K", "Q5_K_M",
        "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_K", "Q4_0", "Q3_K_M", "Q3_K_S", "Q2_K", "Q2_0",
        "FP8", "BF16", "F16",
    ];
    for q in QUANTS {
        if upper.contains(q) {
            return Some(q.to_owned());
        }
    }
    if upper.contains("F32") {
        return Some("F32".to_owned());
    }
    None
}

fn extract_companions(files: &[CatalogFile]) -> Vec<CatalogFile> {
    files
        .iter()
        .filter(|f| f.role == "mmproj" || f.role == "mtp" || f.role == "lora")
        .cloned()
        .collect()
}

fn collect_formats_from_files(files: &[CatalogFile]) -> Vec<String> {
    let mut set = HashSet::new();
    for f in files {
        if f.format == "gguf" || f.format == "sonic" || f.format == "safetensors" {
            set.insert(f.format.clone());
        }
    }
    let mut out: Vec<String> = set.into_iter().collect();
    out.sort();
    out
}

fn collect_formats_from_files_and_tags(files: &[CatalogFile], tags: &[String]) -> Vec<String> {
    let mut set: HashSet<String> = collect_formats_from_files(files).into_iter().collect();
    for t in tags {
        let lower = t.to_ascii_lowercase();
        if lower == "gguf" || lower == "safetensors" {
            set.insert(lower);
        }
    }
    let mut out: Vec<String> = set.into_iter().collect();
    out.sort();
    out
}

fn build_openface_regional_mirrors(webseeds: &[String]) -> Vec<String> {
    let mut mirrors = Vec::new();
    for ws in webseeds {
        if let Some(rest) = ws.strip_prefix("https://openface.co") {
            for host in OPENFACE_REGIONAL_MIRRORS {
                mirrors.push(format!("{host}{rest}"));
            }
            break;
        }
    }
    if mirrors.is_empty() {
        for host in OPENFACE_REGIONAL_MIRRORS {
            mirrors.push(host.to_owned());
        }
    }
    mirrors
}

fn join_webseed_url(base: &str, file_path: &str) -> String {
    let clean_base = base.trim_end_matches('/');
    let clean_path = file_path.trim_start_matches('/');
    format!("{clean_base}/{clean_path}")
}

fn extract_magnet_ws_param(magnet: &str) -> Option<String> {
    let query = magnet.split_once('?')?.1;
    for pair in query.split('&') {
        if let Some(val) = pair.strip_prefix("ws=") {
            return Some(percent_decode(val));
        }
    }
    None
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn split_owner_name(repo: &str) -> (String, String) {
    if let Some((owner, name)) = repo.split_once('/') {
        (owner.to_owned(), name.to_owned())
    } else {
        ("unknown".to_owned(), repo.to_owned())
    }
}

fn string_array(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn model_matches_format(model: &CatalogModel, fmt: &str) -> bool {
    if model.formats.iter().any(|f| f.eq_ignore_ascii_case(fmt)) {
        return true;
    }
    if model
        .files
        .iter()
        .any(|f| f.format.eq_ignore_ascii_case(fmt))
    {
        return true;
    }
    model.repo.to_ascii_lowercase().contains(fmt)
}

fn truncate_snippet(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
}
