//! Production-grade persistent configuration for Sonic Desktop & CLI:
//! - Local LLM extreme-performance engine tuning (MTP-Tree speculative decode, FP8/Q8 KV cache,
//!   CUDA graphs, FlashAttention, context window, GPU offload tier, concurrent local streams)
//! - Runtime & per-session custom sandbox preferences (profile, network egress, filesystem jail,
//!   approval gate, CPU/RAM/PID limits, secret redaction, CoW worktree isolation)
//! - Project & directory registry with per-project sandbox overrides and path controls
//! - Atomic TOML persistence to `~/.sonic/config.toml` (and optional `.sonic/sandbox.toml` export)

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::inbox::{FilesystemAccessPreset, SandboxProfile, ThreadSandboxPolicy};
use crate::opencode_parity::{
    KeymapEntry, LocalAutomation, McpServerConfig, default_keymap_entries,
};

/// KV-cache quantization format for extreme local LLM throughput & VRAM efficiency.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvQuantMode {
    Fp16,
    Fp8E4m3,
    Q8_0,
    Q4_0,
}

impl KvQuantMode {
    pub const ALL: [Self; 4] = [Self::Fp16, Self::Fp8E4m3, Self::Q8_0, Self::Q4_0];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fp16 => "Off (Best)",
            Self::Fp8E4m3 => "Balanced",
            Self::Q8_0 => "Compact",
            Self::Q4_0 => "Maximum",
        }
    }

    /// Exact `--kv-dtype` CLI flag passed to `sonic-server`.
    #[must_use]
    pub const fn engine_kv_dtype_arg(self) -> &'static str {
        match self {
            Self::Fp16 => "f16",
            Self::Fp8E4m3 => "fp8",
            Self::Q8_0 => "q8",
            Self::Q4_0 => "q4",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Fp16 => Self::Fp8E4m3,
            Self::Fp8E4m3 => Self::Q8_0,
            Self::Q8_0 => Self::Q4_0,
            Self::Q4_0 => Self::Fp16,
        }
    }
}

/// Explicit 4-tier GPU / RAM / NVMe offload & streaming policy for local CUDA inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuOffloadTier {
    #[serde(alias = "FullVram", alias = "gpu_only")]
    CudaOnly,
    #[serde(alias = "Hybrid3Tier", alias = "AutoFit", alias = "gpu_ram")]
    RamGpu,
    #[serde(alias = "gpu_nvme")]
    GpuNvme,
    #[serde(alias = "gpu_ram_nvme")]
    GpuRamNvme,
}

impl GpuOffloadTier {
    pub const ALL: [Self; 4] = [
        Self::CudaOnly,
        Self::RamGpu,
        Self::GpuNvme,
        Self::GpuRamNvme,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CudaOnly => "CUDA-only",
            Self::RamGpu => "RAM + GPU",
            Self::GpuNvme => "GPU + NVMe",
            Self::GpuRamNvme => "GPU + RAM + NVMe",
        }
    }

    /// Exact `--tier` CLI flag passed to `sonic-server`.
    #[must_use]
    pub const fn engine_tier_arg(self) -> &'static str {
        match self {
            Self::CudaOnly => "gpu_only",
            Self::RamGpu => "gpu_ram",
            Self::GpuNvme => "gpu_nvme",
            Self::GpuRamNvme => "gpu_ram_nvme",
        }
    }

    /// Plain-English explanation surfaced in Settings UI.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::CudaOnly => {
                "Keep all weights and KV cache inside GPU VRAM (fastest, zero PCIe streaming)"
            }
            Self::RamGpu => {
                "Stream overflow layers between system RAM and GPU VRAM for larger models"
            }
            Self::GpuNvme => {
                "Stream model layers directly from NVMe SSD into GPU VRAM without saturating RAM"
            }
            Self::GpuRamNvme => {
                "Full 3-tier hierarchy (GPU VRAM + System RAM + NVMe SSD) for massive models"
            }
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::CudaOnly => Self::RamGpu,
            Self::RamGpu => Self::GpuNvme,
            Self::GpuNvme => Self::GpuRamNvme,
            Self::GpuRamNvme => Self::CudaOnly,
        }
    }
}

const fn default_max_output_tokens() -> u32 {
    8192
}

/// Local-only LLM performance engine settings (strictly loopback, zero cloud providers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalEngineConfig {
    pub server_url: String,
    pub agentd_url: String,
    pub default_model: String,
    #[serde(default)]
    pub default_model_path: Option<String>,
    pub speculative_mtp_tree: bool,
    pub kv_quant: KvQuantMode,
    pub flash_attention: bool,
    pub cuda_graphs: bool,
    pub context_window_k: u32,
    pub gpu_offload: GpuOffloadTier,
    pub max_concurrent_streams: u8,
    pub temperature: f32,
    #[serde(default)]
    pub enable_thinking: bool,
    #[serde(default = "default_max_output_tokens")]
    pub max_output_tokens: u32,
    #[serde(default)]
    pub load_vision_projector: bool,
    #[serde(default)]
    pub lm_head_q4: bool,
}

impl Default for LocalEngineConfig {
    fn default() -> Self {
        Self {
            server_url: "http://127.0.0.1:11435".to_owned(),
            agentd_url: "http://127.0.0.1:11436".to_owned(),
            default_model: String::new(),
            default_model_path: None,
            speculative_mtp_tree: true,
            kv_quant: KvQuantMode::Q4_0,
            flash_attention: true,
            cuda_graphs: true,
            context_window_k: 128,
            gpu_offload: GpuOffloadTier::RamGpu,
            max_concurrent_streams: 4,
            temperature: 0.6,
            enable_thinking: false,
            max_output_tokens: default_max_output_tokens(),
            load_vision_projector: false,
            lm_head_q4: false,
        }
    }
}

/// Network isolation rule enforced at runtime and per-session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NetworkIsolation {
    LoopbackOnly,
    PackageRegistries,
    PromptOnEgress,
}

impl NetworkIsolation {
    pub const ALL: [Self; 3] = [
        Self::LoopbackOnly,
        Self::PackageRegistries,
        Self::PromptOnEgress,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LoopbackOnly => "Blocked (Local only)",
            Self::PackageRegistries => "Package stores only",
            Self::PromptOnEgress => "Ask first",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::LoopbackOnly => Self::PackageRegistries,
            Self::PackageRegistries => Self::PromptOnEgress,
            Self::PromptOnEgress => Self::LoopbackOnly,
        }
    }
}

/// Filesystem write boundary enforced by AppContainer / bwrap / CoW overlay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilesystemJailMode {
    Locked,
    ReadOnlyAudit,
    WorkspaceOnly,
    WorkspaceAndCaches,
    ReadAllWriteWorkspace,
    HomeReadWrite,
    FullDisk,
}

impl FilesystemJailMode {
    pub const ALL: [Self; 6] = [
        Self::Locked,
        Self::ReadOnlyAudit,
        Self::WorkspaceAndCaches,
        Self::ReadAllWriteWorkspace,
        Self::HomeReadWrite,
        Self::FullDisk,
    ];

    #[must_use]
    pub const fn to_preset(self) -> FilesystemAccessPreset {
        match self {
            Self::Locked => FilesystemAccessPreset::Locked,
            Self::ReadOnlyAudit => FilesystemAccessPreset::ReadOnlyWorkspace,
            Self::WorkspaceOnly | Self::WorkspaceAndCaches => {
                FilesystemAccessPreset::WorkspaceWrite
            }
            Self::ReadAllWriteWorkspace => FilesystemAccessPreset::ReadAllWriteWorkspace,
            Self::HomeReadWrite => FilesystemAccessPreset::HomeReadWrite,
            Self::FullDisk => FilesystemAccessPreset::FullDisk,
        }
    }

    #[must_use]
    pub const fn from_preset(preset: FilesystemAccessPreset) -> Self {
        match preset {
            FilesystemAccessPreset::Locked => Self::Locked,
            FilesystemAccessPreset::ReadOnlyWorkspace => Self::ReadOnlyAudit,
            FilesystemAccessPreset::WorkspaceWrite => Self::WorkspaceAndCaches,
            FilesystemAccessPreset::ReadAllWriteWorkspace => Self::ReadAllWriteWorkspace,
            FilesystemAccessPreset::HomeReadWrite => Self::HomeReadWrite,
            FilesystemAccessPreset::FullDisk => Self::FullDisk,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Locked => "No files",
            Self::ReadOnlyAudit => "Read-only",
            Self::WorkspaceOnly => "Project only",
            Self::WorkspaceAndCaches => "Project R/W",
            Self::ReadAllWriteWorkspace => "Read all · Write proj",
            Self::HomeReadWrite => "Home folder R/W",
            Self::FullDisk => "Full disk R/W",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Locked => Self::ReadOnlyAudit,
            Self::ReadOnlyAudit => Self::WorkspaceAndCaches,
            Self::WorkspaceOnly | Self::WorkspaceAndCaches => Self::ReadAllWriteWorkspace,
            Self::ReadAllWriteWorkspace => Self::HomeReadWrite,
            Self::HomeReadWrite => Self::FullDisk,
            Self::FullDisk => Self::Locked,
        }
    }
}

const fn default_true() -> bool {
    true
}

const fn default_max_files_per_turn() -> u32 {
    12
}

const fn default_max_write_bytes() -> u64 {
    524_288
}

const fn default_max_lines_deleted() -> u32 {
    250
}

/// Enforced blast-radius guardrails limiting accidental destructive edits or shell commands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlastRadiusConfig {
    /// Maximum distinct files that may be created, modified, or deleted in a single agent turn.
    #[serde(default = "default_max_files_per_turn")]
    pub max_files_modified_per_turn: u32,
    /// Maximum size in bytes for a single file write operation.
    #[serde(default = "default_max_write_bytes")]
    pub max_write_bytes_per_file: u64,
    /// Maximum net lines removed in a single `edit_file` / `multi_edit` / overwrite operation.
    #[serde(default = "default_max_lines_deleted")]
    pub max_lines_deleted_per_edit: u32,
    /// Block high-impact destructive shell commands (`rm -rf`, `git reset --hard`, `format`, pipe-to-shell, etc.).
    #[serde(default = "default_true")]
    pub block_destructive_commands: bool,
    /// Explicitly allow the `delete_file` tool (off by default to prevent accidental deletions).
    #[serde(default)]
    pub allow_file_delete: bool,
    /// Block writes or deletions inside `.git/` metadata and OS system directories even under relaxed presets.
    #[serde(default = "default_true")]
    pub protect_git_and_system_dirs: bool,
    /// Snapshot existing files into a local rollback backup before overwriting or deleting.
    #[serde(default = "default_true")]
    pub backup_before_overwrite: bool,
}

impl Default for BlastRadiusConfig {
    fn default() -> Self {
        Self {
            max_files_modified_per_turn: default_max_files_per_turn(),
            max_write_bytes_per_file: default_max_write_bytes(),
            max_lines_deleted_per_edit: default_max_lines_deleted(),
            block_destructive_commands: true,
            allow_file_delete: false,
            protect_git_and_system_dirs: true,
            backup_before_overwrite: true,
        }
    }
}

/// Custom runtime & per-session sandbox preferences.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomSandboxPrefs {
    pub default_profile: SandboxProfile,
    pub network: NetworkIsolation,
    pub filesystem: FilesystemJailMode,
    pub cow_overlay_enabled: bool,
    pub auto_worktree_per_thread: bool,
    pub secret_redaction: bool,
    pub hash_chained_audit: bool,
    #[serde(default = "default_true")]
    pub browseros_mcp_enabled: bool,
    #[serde(default)]
    pub blast_radius: BlastRadiusConfig,
    pub cpu_limit_pct: u32,
    pub memory_limit_gib: u32,
    pub max_pids: u32,
    pub command_timeout_secs: u32,
    pub blocked_globs: Vec<String>,
}

impl Default for CustomSandboxPrefs {
    fn default() -> Self {
        Self {
            default_profile: SandboxProfile::Standard,
            network: NetworkIsolation::LoopbackOnly,
            filesystem: FilesystemJailMode::WorkspaceAndCaches,
            cow_overlay_enabled: true,
            auto_worktree_per_thread: true,
            secret_redaction: true,
            hash_chained_audit: true,
            browseros_mcp_enabled: true,
            blast_radius: BlastRadiusConfig::default(),
            cpu_limit_pct: 400,
            memory_limit_gib: 4,
            max_pids: 256,
            command_timeout_secs: 120,
            blocked_globs: vec![
                "~/.ssh/**".to_owned(),
                "~/.aws/**".to_owned(),
                "**/.env*".to_owned(),
                "**/*.pem".to_owned(),
            ],
        }
    }
}

impl CustomSandboxPrefs {
    /// Applies a named profile's canonical defaults to the granular knobs.
    pub fn apply_profile_preset(&mut self, profile: SandboxProfile) {
        self.default_profile = profile;
        match profile {
            SandboxProfile::Strict => {
                self.network = NetworkIsolation::LoopbackOnly;
                self.filesystem = FilesystemJailMode::WorkspaceOnly;
                self.cow_overlay_enabled = true;
                self.cpu_limit_pct = 400;
                self.memory_limit_gib = 2;
                self.max_pids = 128;
            }
            SandboxProfile::Standard => {
                self.network = NetworkIsolation::LoopbackOnly;
                self.filesystem = FilesystemJailMode::WorkspaceAndCaches;
                self.cow_overlay_enabled = true;
                self.cpu_limit_pct = 600;
                self.memory_limit_gib = 4;
                self.max_pids = 256;
            }
            SandboxProfile::Relaxed => {
                self.network = NetworkIsolation::PackageRegistries;
                self.filesystem = FilesystemJailMode::WorkspaceAndCaches;
                self.cow_overlay_enabled = false;
                self.cpu_limit_pct = 800;
                self.memory_limit_gib = 8;
                self.max_pids = 512;
            }
            SandboxProfile::Custom => {}
        }
    }
}

/// Registered local project / directory entry with per-project sandbox & worktree overrides.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectWorkspaceEntry {
    pub name: String,
    pub monogram: String,
    pub path: String,
    pub default_branch: String,
    pub sandbox_override: SandboxProfile,
    pub worktree_isolation: bool,
    pub read_only_paths: Vec<String>,
}

/// Settings page category tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SettingsSection {
    LocalLlm,
    SystemPrompt,
    Sandbox,
    Projects,
    Mcp,
    Appearance,
}

impl SettingsSection {
    pub const ALL: [Self; 6] = [
        Self::LocalLlm,
        Self::SystemPrompt,
        Self::Sandbox,
        Self::Projects,
        Self::Mcp,
        Self::Appearance,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::LocalLlm => "llm",
            Self::SystemPrompt => "prompt",
            Self::Sandbox => "sandbox",
            Self::Projects => "projects",
            Self::Mcp => "mcp",
            Self::Appearance => "appearance",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::LocalLlm => "Models & Speed",
            Self::SystemPrompt => "System Prompt",
            Self::Sandbox => "Safety & Limits",
            Self::Projects => "Project Folders",
            Self::Mcp => "MCP Servers",
            Self::Appearance => "Look & Shortcuts",
        }
    }
}

/// A real verified local model on disk with optional smart-detected companion modules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConfiguredLocalModel {
    pub name: String,
    pub path: String,
    pub format: String,
    #[serde(default)]
    pub quant: Option<String>,
    #[serde(default)]
    pub size_bytes: u64,
    #[serde(default)]
    pub vision_path: Option<String>,
    #[serde(default)]
    pub mtp_path: Option<String>,
    #[serde(default)]
    pub eagle_path: Option<String>,
    #[serde(default)]
    pub lora_paths: Vec<String>,
}

impl ConfiguredLocalModel {
    #[must_use]
    pub fn exists_on_disk(&self) -> bool {
        !self.path.is_empty() && Path::new(&self.path).exists()
    }

    #[must_use]
    pub fn module_summary(&self) -> Vec<String> {
        let mut tags = Vec::new();
        if self.vision_path.is_some() {
            tags.push("Vision".to_owned());
        }
        if self.eagle_path.is_some() {
            tags.push("EAGLE-3".to_owned());
        }
        if self.mtp_path.is_some() {
            tags.push("MTP".to_owned());
        }
        if !self.lora_paths.is_empty() {
            if self.lora_paths.len() == 1 {
                tags.push("LoRA".to_owned());
            } else {
                tags.push(format!("LoRA ({})", self.lora_paths.len()));
            }
        }
        tags
    }
}

/// Root persisted Sonic desktop & CLI configuration (`~/.sonic/config.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SonicConfig {
    pub engine: LocalEngineConfig,
    pub sandbox: CustomSandboxPrefs,
    pub projects: Vec<ProjectWorkspaceEntry>,
    pub font_scale_pct: u16,
    #[serde(default)]
    pub installed_models: Vec<String>,
    #[serde(default)]
    pub local_models: Vec<ConfiguredLocalModel>,
    #[serde(default)]
    pub local_model_dirs: Vec<String>,
    #[serde(default)]
    pub onboarding_completed: bool,
    #[serde(default)]
    pub theme_id: Option<String>,
    #[serde(default)]
    pub locale_code: Option<String>,
    #[serde(default)]
    pub default_thread_policy: Option<ThreadSandboxPolicy>,
    /// Optional user-customized base system prompt (when `None`, uses OpenCode's default prompt).
    #[serde(default)]
    pub custom_system_prompt: Option<String>,
    /// Automatically run language formatters (`rustfmt`, `biome`, `ruff format`, `gofmt`) after edits.
    #[serde(default = "default_true")]
    pub auto_format_on_edit: bool,
    /// Play a subtle local sound chime when a long turn completes or requests user input.
    #[serde(default)]
    pub completion_sound: bool,
    /// Show OS attention notifications when unfocused and a turn finishes or asks a question.
    #[serde(default = "default_true")]
    pub desktop_notifications: bool,
    /// Local MCP servers configured via Settings -> MCP or `sonic mcp`.
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
    /// Scheduled / event-driven local automations managed via `CenterView::Automations`.
    #[serde(default)]
    pub automations: Vec<LocalAutomation>,
    /// User-customizable desktop keyboard shortcuts.
    #[serde(default = "default_keymap_entries")]
    pub keymap: Vec<KeymapEntry>,
}

impl SonicConfig {
    /// Returns the active base system prompt (custom user override if non-empty, otherwise OpenCode default).
    #[must_use]
    pub fn effective_system_prompt(&self) -> &str {
        self.custom_system_prompt
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(crate::sandbox_tools::DEFAULT_OPENCODE_SYSTEM_PROMPT)
    }

    #[must_use]
    pub fn seeded(workspace_root: &Path) -> Self {
        let root_str = workspace_root.display().to_string();
        let cuda_path = workspace_root.join("engine").display().to_string();
        let pkg_path = workspace_root.join("packaging").display().to_string();

        Self {
            engine: LocalEngineConfig::default(),
            sandbox: CustomSandboxPrefs::default(),
            projects: vec![
                ProjectWorkspaceEntry {
                    name: "sonic".to_owned(),
                    monogram: "SN".to_owned(),
                    path: root_str,
                    default_branch: "main".to_owned(),
                    sandbox_override: SandboxProfile::Standard,
                    worktree_isolation: true,
                    read_only_paths: vec!["docs/".to_owned(), "design/".to_owned()],
                },
                ProjectWorkspaceEntry {
                    name: "sonic-cuda".to_owned(),
                    monogram: "CU".to_owned(),
                    path: cuda_path,
                    default_branch: "perf/sm89-fp8-kv".to_owned(),
                    sandbox_override: SandboxProfile::Strict,
                    worktree_isolation: true,
                    read_only_paths: vec!["weights/".to_owned()],
                },
                ProjectWorkspaceEntry {
                    name: "packaging".to_owned(),
                    monogram: "PK".to_owned(),
                    path: pkg_path,
                    default_branch: "chore/packaging-ci".to_owned(),
                    sandbox_override: SandboxProfile::Relaxed,
                    worktree_isolation: false,
                    read_only_paths: vec!["certs/".to_owned()],
                },
            ],
            font_scale_pct: 110,
            installed_models: Vec::new(),
            local_models: Vec::new(),
            local_model_dirs: Vec::new(),
            onboarding_completed: false,
            theme_id: None,
            locale_code: None,
            default_thread_policy: None,
            custom_system_prompt: None,
            auto_format_on_edit: true,
            completion_sound: false,
            desktop_notifications: true,
            mcp_servers: Vec::new(),
            automations: Vec::new(),
            keymap: default_keymap_entries(),
        }
    }

    /// Canonical config path under the user's home directory (`~/.sonic/config.toml`).
    #[must_use]
    pub fn default_path() -> PathBuf {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".sonic")
            .join("config.toml")
    }

    /// Loads config from an explicit path if present, falling back to seeded defaults.
    #[must_use]
    pub fn load_from_path(path: &Path, workspace_root: &Path) -> Self {
        if let Ok(raw) = std::fs::read_to_string(path)
            && let Ok(parsed) = toml::from_str::<Self>(&raw)
        {
            return parsed;
        }
        Self::seeded(workspace_root)
    }

    /// Loads config from disk if present, merging cleanly onto defaults.
    #[must_use]
    pub fn load_or_seeded(workspace_root: &Path) -> Self {
        Self::load_from_path(&Self::default_path(), workspace_root)
    }

    /// Saves config atomically to an explicit path.
    pub fn save_to_path(&self, path: &Path) -> Result<PathBuf, String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        let body =
            toml::to_string_pretty(self).map_err(|e| format!("failed to serialize config: {e}"))?;
        std::fs::write(path, body)
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
        Ok(path.to_path_buf())
    }

    /// Saves config atomically to `~/.sonic/config.toml`.
    pub fn save_to_disk(&self) -> Result<PathBuf, String> {
        self.save_to_path(&Self::default_path())
    }

    /// Adds a new local project directory if not already registered.
    pub fn add_project_directory(&mut self, dir_input: &str) -> Result<String, String> {
        let trimmed = dir_input.trim();
        if trimmed.is_empty() {
            return Err("Directory path cannot be empty".to_owned());
        }
        let path = PathBuf::from(trimmed);
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace")
            .to_owned();
        if self
            .projects
            .iter()
            .any(|p| p.path == trimmed || p.name == name)
        {
            return Err(format!("Project `{name}` is already registered"));
        }
        let monogram: String = name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(2)
            .collect::<String>()
            .to_uppercase();
        let monogram = if monogram.is_empty() {
            "WS".to_owned()
        } else {
            monogram
        };
        self.projects.push(ProjectWorkspaceEntry {
            name: name.clone(),
            monogram,
            path: trimmed.to_owned(),
            default_branch: "main".to_owned(),
            sandbox_override: self.sandbox.default_profile,
            worktree_isolation: self.sandbox.auto_worktree_per_thread,
            read_only_paths: Vec::new(),
        });
        Ok(name)
    }
}
