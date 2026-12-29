//! Inbox Sidebar V2 state machine (flat thread inbox, rich active cards, collapsible Settled
//! section, auto-settle after 3 days / PR merged, reversible unsettle, snooze presets, filters,
//! fuzzy search / `Ctrl+K` palette, and `j`/`k`/`/`/`N`/`S`/`U` keyboard navigation).

use std::path::Path;

use chrono::{DateTime, Datelike, Duration, NaiveTime, TimeZone, Utc, Weekday};
use serde::{Deserialize, Serialize};

use crate::opencode_parity::{
    DiffLineComment, PendingQuestion, SessionArtifact, TodoItem, TurnSnapshot, UnrevertBundle,
};
use crate::theme::Tone;

/// Auto-settle inactivity threshold (3 days = 72 hours).
pub const AUTO_SETTLE_INACTIVITY_DAYS: i64 = 3;

/// Session execution / attention lifecycle status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThreadStatus {
    Running,
    NeedsMe,
    Completed,
    Failed,
    Snoozed,
    Settled,
}

impl ThreadStatus {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::NeedsMe => "needs me",
            Self::Completed => "ready",
            Self::Failed => "failed",
            Self::Snoozed => "snoozed",
            Self::Settled => "settled",
        }
    }

    #[must_use]
    pub const fn tone(self) -> Tone {
        match self {
            Self::Running => Tone::Accent,
            Self::NeedsMe => Tone::Warning,
            Self::Completed => Tone::Success,
            Self::Failed => Tone::Danger,
            Self::Snoozed => Tone::Info,
            Self::Settled => Tone::Neutral,
        }
    }
}

/// Pull-request badge state attached to an inbox thread.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrBadge {
    None,
    Draft { number: u32 },
    Open { number: u32, checks_ok: bool },
    Merged { number: u32 },
}

impl PrBadge {
    #[must_use]
    pub fn label(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::Draft { number } => Some(format!("PR #{number} draft")),
            Self::Open {
                number,
                checks_ok: true,
            } => Some(format!("PR #{number} ✓")),
            Self::Open {
                number,
                checks_ok: false,
            } => Some(format!("PR #{number} !")),
            Self::Merged { number } => Some(format!("PR #{number} merged")),
        }
    }

    #[must_use]
    pub const fn tone(&self) -> Tone {
        match self {
            Self::None => Tone::Neutral,
            Self::Draft { .. } => Tone::Neutral,
            Self::Open {
                checks_ok: true, ..
            } => Tone::Success,
            Self::Open {
                checks_ok: false, ..
            } => Tone::Danger,
            Self::Merged { .. } => Tone::Info,
        }
    }

    #[must_use]
    pub const fn is_merged(&self) -> bool {
        matches!(self, Self::Merged { .. })
    }
}

/// Reason why a thread was moved to the Settled section.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SettledReason {
    Manual,
    Inactivity3Days,
    PrMerged,
}

impl SettledReason {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Manual => "settled",
            Self::Inactivity3Days => "auto · 3d idle",
            Self::PrMerged => "auto · PR merged",
        }
    }
}

/// Quick snooze presets surfaced on Inbox cards and command palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SnoozePreset {
    OneHour,
    TomorrowNineAm,
    NextMondayNineAm,
}

impl SnoozePreset {
    pub const ALL: [Self; 3] = [Self::OneHour, Self::TomorrowNineAm, Self::NextMondayNineAm];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OneHour => "1h",
            Self::TomorrowNineAm => "Tomorrow 09:00",
            Self::NextMondayNineAm => "Next Mon 09:00",
        }
    }

    /// Computes exact wake timestamp relative to `now` (UTC).
    #[must_use]
    pub fn wake_at(self, now: DateTime<Utc>) -> DateTime<Utc> {
        let nine = NaiveTime::from_hms_opt(9, 0, 0).unwrap_or(NaiveTime::MIN);
        match self {
            Self::OneHour => now + Duration::hours(1),
            Self::TomorrowNineAm => {
                let tomorrow = now.date_naive() + Duration::days(1);
                Utc.from_utc_datetime(&tomorrow.and_time(nine))
            }
            Self::NextMondayNineAm => {
                let days_until_mon = match now.weekday() {
                    Weekday::Mon => 7,
                    Weekday::Tue => 6,
                    Weekday::Wed => 5,
                    Weekday::Thu => 4,
                    Weekday::Fri => 3,
                    Weekday::Sat => 2,
                    Weekday::Sun => 1,
                };
                let next_mon = now.date_naive() + Duration::days(days_until_mon);
                Utc.from_utc_datetime(&next_mon.and_time(nine))
            }
        }
    }
}

/// Granular directory access rule bound to a specific thread/session.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ThreadDirectoryRule {
    pub path: String,
    pub writable: bool,
}

impl ThreadDirectoryRule {
    #[must_use]
    pub fn short_name(&self) -> String {
        Path::new(&self.path)
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| self.path.clone())
    }
}

/// Granular per-thread internet / network access control.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum ThreadNetworkPolicy {
    #[default]
    Blocked,
    PackagesOnly,
    AllowedDomains,
    FullInternet,
}

impl ThreadNetworkPolicy {
    pub const ALL: [Self; 4] = [
        Self::Blocked,
        Self::PackagesOnly,
        Self::AllowedDomains,
        Self::FullInternet,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Blocked => "No internet",
            Self::PackagesOnly => "Packages only",
            Self::AllowedDomains => "Specific sites",
            Self::FullInternet => "Full internet",
        }
    }

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Blocked => "Offline",
            Self::PackagesOnly => "Packages",
            Self::AllowedDomains => "Filtered",
            Self::FullInternet => "Online",
        }
    }

    #[must_use]
    pub const fn tone(self) -> Tone {
        match self {
            Self::Blocked => Tone::Success,
            Self::PackagesOnly => Tone::Info,
            Self::AllowedDomains => Tone::Accent,
            Self::FullInternet => Tone::Warning,
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Blocked => "Only local 127.0.0.1 traffic is allowed for this thread",
            Self::PackagesOnly => "Only package registries (crates.io, npm, PyPI, GitHub)",
            Self::AllowedDomains => "Only the specific domains you list below are reachable",
            Self::FullInternet => "Unrestricted outbound internet access for this thread",
        }
    }
}

/// Filesystem access preset controlling how relaxed or strict disk access is for a thread or global default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum FilesystemAccessPreset {
    #[serde(alias = "NoAccess", alias = "None")]
    Locked,
    #[serde(alias = "ReadOnlyAudit", alias = "ReadOnly")]
    ReadOnlyWorkspace,
    #[default]
    #[serde(alias = "WorkspaceOnly", alias = "WorkspaceAndCaches")]
    WorkspaceWrite,
    #[serde(alias = "ReadAnywhereWriteWorkspace")]
    ReadAllWriteWorkspace,
    #[serde(alias = "HomeDir", alias = "UserHome")]
    HomeReadWrite,
    #[serde(alias = "Unrestricted", alias = "FullAccess")]
    FullDisk,
}

impl FilesystemAccessPreset {
    pub const ALL: [Self; 6] = [
        Self::Locked,
        Self::ReadOnlyWorkspace,
        Self::WorkspaceWrite,
        Self::ReadAllWriteWorkspace,
        Self::HomeReadWrite,
        Self::FullDisk,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Locked => "No files",
            Self::ReadOnlyWorkspace => "Read-only",
            Self::WorkspaceWrite => "Project R/W",
            Self::ReadAllWriteWorkspace => "Read all · Write proj",
            Self::HomeReadWrite => "Home folder R/W",
            Self::FullDisk => "Full disk R/W",
        }
    }

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Locked => "No files",
            Self::ReadOnlyWorkspace => "Read-only",
            Self::WorkspaceWrite => "Project R/W",
            Self::ReadAllWriteWorkspace => "Read all",
            Self::HomeReadWrite => "Home R/W",
            Self::FullDisk => "Full disk",
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Locked => "No filesystem reads or writes; pure chat and reasoning only",
            Self::ReadOnlyWorkspace => {
                "Read allowed folders only; all file writes and edits are blocked"
            }
            Self::WorkspaceWrite => {
                "Read and write inside the active project and any explicitly allowed folders"
            }
            Self::ReadAllWriteWorkspace => {
                "Read any non-secret file on disk; writes stay inside allowed folders"
            }
            Self::HomeReadWrite => {
                "Relaxed read and write anywhere inside your home directory (~) plus allowed folders"
            }
            Self::FullDisk => {
                "Relaxed read and write across the entire filesystem (secret guard optional)"
            }
        }
    }

    #[must_use]
    pub const fn tone(self) -> Tone {
        match self {
            Self::Locked => Tone::Success,
            Self::ReadOnlyWorkspace => Tone::Info,
            Self::WorkspaceWrite => Tone::Accent,
            Self::ReadAllWriteWorkspace => Tone::Accent,
            Self::HomeReadWrite => Tone::Warning,
            Self::FullDisk => Tone::Danger,
        }
    }
}

/// Granular per-thread sandbox permissions: filesystem preset + allowed folders + internet rule + secret guard.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ThreadSandboxPolicy {
    #[serde(default)]
    pub filesystem_preset: FilesystemAccessPreset,
    pub allowed_dirs: Vec<ThreadDirectoryRule>,
    pub network: ThreadNetworkPolicy,
    pub allowed_domains: Vec<String>,
    pub block_secrets: bool,
}

impl Default for ThreadSandboxPolicy {
    fn default() -> Self {
        Self {
            filesystem_preset: FilesystemAccessPreset::WorkspaceWrite,
            allowed_dirs: Vec::new(),
            network: ThreadNetworkPolicy::Blocked,
            allowed_domains: Vec::new(),
            block_secrets: true,
        }
    }
}

impl ThreadSandboxPolicy {
    #[must_use]
    pub fn for_workspace(workspace_root: &Path) -> Self {
        let mut allowed_dirs = Vec::new();
        let path_str = workspace_root.display().to_string();
        if !path_str.is_empty() && path_str != "." {
            allowed_dirs.push(ThreadDirectoryRule {
                path: path_str,
                writable: true,
            });
        }
        Self {
            filesystem_preset: FilesystemAccessPreset::WorkspaceWrite,
            allowed_dirs,
            network: ThreadNetworkPolicy::Blocked,
            allowed_domains: Vec::new(),
            block_secrets: true,
        }
    }

    #[must_use]
    pub fn summary_badge(&self) -> String {
        let fs_part = match self.filesystem_preset {
            FilesystemAccessPreset::Locked => "No files".to_owned(),
            FilesystemAccessPreset::ReadOnlyWorkspace => match self.allowed_dirs.len() {
                0 => "Read-only".to_owned(),
                1 => "1 folder (RO)".to_owned(),
                n => format!("{n} folders (RO)"),
            },
            FilesystemAccessPreset::WorkspaceWrite => match self.allowed_dirs.len() {
                0 => "No folders".to_owned(),
                1 => "1 folder".to_owned(),
                n => format!("{n} folders"),
            },
            FilesystemAccessPreset::ReadAllWriteWorkspace => {
                if self.allowed_dirs.is_empty() {
                    "Read all".to_owned()
                } else {
                    format!("Read all · {} RW", self.allowed_dirs.len())
                }
            }
            FilesystemAccessPreset::HomeReadWrite => "Home R/W".to_owned(),
            FilesystemAccessPreset::FullDisk => "Full disk".to_owned(),
        };
        let net_part = match self.network {
            ThreadNetworkPolicy::AllowedDomains if !self.allowed_domains.is_empty() => {
                format!("{} sites", self.allowed_domains.len())
            }
            other => other.short_label().to_owned(),
        };
        format!("{fs_part} · {net_part}")
    }

    #[must_use]
    pub const fn tone(&self) -> Tone {
        match self.filesystem_preset {
            FilesystemAccessPreset::FullDisk => Tone::Danger,
            FilesystemAccessPreset::HomeReadWrite => Tone::Warning,
            _ => self.network.tone(),
        }
    }
}

/// Per-session sandbox preset pill displayed on cards and header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SandboxProfile {
    Strict,
    Standard,
    Relaxed,
    Custom,
}

impl SandboxProfile {
    pub const ALL: [Self; 4] = [Self::Strict, Self::Standard, Self::Relaxed, Self::Custom];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Strict => "Strict",
            Self::Standard => "Standard",
            Self::Relaxed => "Relaxed",
            Self::Custom => "Custom",
        }
    }

    #[must_use]
    pub const fn short_badge(self) -> &'static str {
        match self {
            Self::Strict => "sandbox:strict",
            Self::Standard => "sandbox:std",
            Self::Relaxed => "sandbox:relax",
            Self::Custom => "sandbox:custom",
        }
    }

    #[must_use]
    pub const fn tone(self) -> Tone {
        match self {
            Self::Strict => Tone::Success,
            Self::Standard => Tone::Accent,
            Self::Relaxed => Tone::Warning,
            Self::Custom => Tone::Info,
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Strict => Self::Standard,
            Self::Standard => Self::Relaxed,
            Self::Relaxed => Self::Custom,
            Self::Custom => Self::Strict,
        }
    }
}

/// Inbox filter pill options (T3 Code Sidebar-V2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InboxFilter {
    All,
    Active,
    NeedsMe,
    Failed,
    Snoozed,
    Settled,
    Starred,
}

impl InboxFilter {
    pub const ALL: [Self; 7] = [
        Self::All,
        Self::Active,
        Self::NeedsMe,
        Self::Failed,
        Self::Snoozed,
        Self::Settled,
        Self::Starred,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Active => "Active",
            Self::NeedsMe => "Needs me",
            Self::Failed => "Failed",
            Self::Snoozed => "Snoozed",
            Self::Settled => "Settled",
            Self::Starred => "Starred",
        }
    }
}

/// Sort ordering for Inbox Sidebar V2 threads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum InboxSort {
    #[default]
    Recent,
    UnreadFirst,
    Attention,
    TokensDesc,
    TitleAsc,
}

impl InboxSort {
    pub const ALL: [Self; 5] = [
        Self::Recent,
        Self::UnreadFirst,
        Self::Attention,
        Self::TokensDesc,
        Self::TitleAsc,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Recent => "Recent",
            Self::UnreadFirst => "Unread",
            Self::Attention => "Attention",
            Self::TokensDesc => "Largest",
            Self::TitleAsc => "A–Z",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Recent => Self::UnreadFirst,
            Self::UnreadFirst => Self::Attention,
            Self::Attention => Self::TokensDesc,
            Self::TokensDesc => Self::TitleAsc,
            Self::TitleAsc => Self::Recent,
        }
    }
}

/// Non-blocking inline permission prompt docked above the composer (opencode-desktop pattern).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingApproval {
    pub action_label: String,
    pub command_preview: String,
    pub scope: String,
    pub risk_level: String,
}

/// Chronological OpenCode-style timeline entries inside a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimelineEntryKind {
    UserPrompt,
    AssistantReply {
        #[serde(default)]
        tok_per_sec_tenths: Option<u32>,
    },
    Reasoning {
        duration_ms: u64,
        summary: String,
    },
    ToolCall {
        tool_name: String,
        target: String,
        exit_ok: bool,
        duration_ms: u64,
    },
    DiffSummary {
        files_changed: usize,
        insertions: usize,
        deletions: usize,
    },
    DiagnosticEvent {
        source: String,
        errors: usize,
        warnings: usize,
    },
    EngineAction {
        model_name: String,
        pending_prompt: String,
    },
    SkillActivated {
        skill_id: String,
        origin_badge: String,
        reason: String,
        explicit_slash: bool,
        token_estimate: usize,
    },
}

/// Kind of file/media attached to a user prompt turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AttachmentKind {
    Image,
    Video,
    Audio,
    TextFile,
    BinaryFile,
}

impl AttachmentKind {
    #[must_use]
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::Image => "IMG",
            Self::Video => "VID",
            Self::Audio => "AUD",
            Self::TextFile => "FILE",
            Self::BinaryFile => "BIN",
        }
    }

    #[must_use]
    pub fn classify_path(path: &Path) -> Self {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match ext.as_str() {
            "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" | "tif" | "tiff" | "ppm" | "heic"
            | "heif" | "avif" => Self::Image,
            "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" | "wmv" | "flv" | "ts" => Self::Video,
            "wav" | "mp3" | "m4a" | "ogg" | "flac" | "aac" | "opus" | "wma" => Self::Audio,
            "pdf" | "zip" | "tar" | "gz" | "7z" | "rar" | "exe" | "dll" | "so" | "dylib"
            | "sonic" | "gguf" | "safetensors" | "bin" | "wasm" => Self::BinaryFile,
            _ => Self::TextFile,
        }
    }
}

/// Persisted file/media attachment delivered with a `UserPrompt` turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnAttachment {
    pub kind: AttachmentKind,
    pub display_name: String,
    pub path: String,
    #[serde(default)]
    pub size_bytes: u64,
    #[serde(default)]
    pub text_content: Option<String>,
    #[serde(default)]
    pub image_paths: Vec<String>,
    #[serde(default)]
    pub audio_paths: Vec<String>,
    #[serde(default)]
    pub detail: Option<String>,
}

/// Single entry in the center chronological session timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineEntry {
    pub id: String,
    pub timestamp: String,
    pub kind: TimelineEntryKind,
    pub body: String,
    pub collapsed: bool,
    #[serde(default)]
    pub attachments: Vec<TurnAttachment>,
}

fn default_context_window_k() -> u32 {
    128
}

/// A flat Inbox Sidebar V2 thread card & its full session timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InboxThread {
    pub id: String,
    pub project: String,
    #[serde(default)]
    pub project_path: Option<String>,
    pub title: String,
    pub preview_snippet: String,
    pub branch: String,
    pub worktree_path: String,
    pub status: ThreadStatus,
    pub pre_settle_status: ThreadStatus,
    pub model: String,
    pub sandbox: SandboxProfile,
    #[serde(default)]
    pub policy: ThreadSandboxPolicy,
    pub tokens_used: u64,
    pub token_budget: u64,
    #[serde(default = "default_context_window_k")]
    pub context_window_k: u32,
    #[serde(default)]
    pub enable_thinking: bool,
    pub cost_usd: f64,
    pub pr: PrBadge,
    pub next_action: String,
    pub unread: bool,
    pub pinned: bool,
    pub starred: bool,
    pub bulk_selected: bool,
    pub pending_approval: Option<PendingApproval>,
    pub updated_at: DateTime<Utc>,
    pub settled_at: Option<DateTime<Utc>>,
    pub settled_reason: Option<SettledReason>,
    pub snoozed_until: Option<DateTime<Utc>>,
    pub timeline: Vec<TimelineEntry>,
    #[serde(default)]
    pub bookmarked_entries: Vec<String>,
    /// Stateful working directory updated by the `cd` tool for this session.
    #[serde(default)]
    pub cwd: Option<String>,
    /// Live structured task checklist mutated by `todo_write` / `todo_read`.
    #[serde(default)]
    pub todos: Vec<TodoItem>,
    /// Interactive multiple-choice / freeform question posed mid-turn by `ask_user`.
    #[serde(default)]
    pub pending_question: Option<PendingQuestion>,
    /// Per-turn workspace snapshots enabling one-click Revert / Unrevert.
    #[serde(default)]
    pub snapshots: Vec<TurnSnapshot>,
    /// Stack of reverted snapshots allowing lossless Unrevert.
    #[serde(default)]
    pub unrevert_stack: Vec<UnrevertBundle>,
    /// GitHub-style inline diff / code review comments queued for the agent.
    #[serde(default)]
    pub diff_comments: Vec<DiffLineComment>,
    /// Typed artifacts generated during this session.
    #[serde(default)]
    pub artifacts: Vec<SessionArtifact>,
    /// Active autonomous `/goal` objective when running in Goal verification mode.
    #[serde(default)]
    pub goal_target: Option<String>,
}

impl InboxThread {
    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.status == ThreadStatus::Settled
    }

    /// Unique isolated KV-cache prefix slot identifier for this session.
    #[must_use]
    pub fn kv_prefix_slot(&self) -> String {
        format!("sonic-thread-{}", self.id)
    }

    /// Effective token capacity derived from this session's unique `context_window_k`.
    #[must_use]
    pub fn effective_token_budget(&self) -> u64 {
        u64::from(self.context_window_k.max(4)) * 1024
    }

    /// Updates this session's independent context window size (in K tokens).
    pub fn set_context_window_k(&mut self, size_k: u32) {
        let clamped = size_k.clamp(4, 256);
        self.context_window_k = clamped;
        self.token_budget = u64::from(clamped) * 1024;
    }

    #[must_use]
    pub fn token_ratio(&self) -> f32 {
        let budget = self.effective_token_budget();
        if budget == 0 {
            return 0.0;
        }
        (self.tokens_used as f32 / budget as f32).clamp(0.0, 1.0)
    }

    #[must_use]
    pub fn age_label(&self, now: DateTime<Utc>) -> String {
        let delta = now.signed_duration_since(self.updated_at);
        let mins = delta.num_minutes().max(0);
        if mins < 1 {
            "now".to_owned()
        } else if mins < 60 {
            format!("{mins}m")
        } else if mins < 60 * 24 {
            format!("{}h", mins / 60)
        } else {
            format!("{}d", mins / (60 * 24))
        }
    }

    #[must_use]
    pub fn token_cost_label(&self) -> String {
        let used_k = self.tokens_used as f64 / 1000.0;
        let budget_k = self.token_budget as f64 / 1000.0;
        if self.cost_usd <= 0.0001 {
            format!("{used_k:.1}k/{budget_k:.0}k · local $0.00")
        } else {
            format!("{used_k:.1}k/{budget_k:.0}k · ${:.3}", self.cost_usd)
        }
    }
}

/// Command palette item produced by fuzzy search across sessions and actions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaletteItem {
    pub id: String,
    pub category: String,
    pub title: String,
    pub subtitle: String,
    pub score: i32,
}

/// Full Inbox Sidebar V2 state container (T3 Code Sidebar-V2 semantics).
#[derive(Debug, Clone)]
pub struct InboxState {
    pub projects: Vec<String>,
    pub active_project: String,
    pub threads: Vec<InboxThread>,
    pub selected_id: String,
    pub filter: InboxFilter,
    pub sort: InboxSort,
    pub group_by_project: bool,
    pub search_query: String,
    pub snoozed_expanded: bool,
    pub settled_expanded: bool,
    pub bulk_mode: bool,
    pub deleted_undo: Option<InboxThread>,
    pub now: DateTime<Utc>,
    next_seq: usize,
}

#[derive(Debug, Serialize, Deserialize)]
struct PersistedInboxSessions {
    version: u32,
    selected_id: String,
    threads: Vec<InboxThread>,
}

impl InboxState {
    /// Default persistence path (`~/.sonic/sessions.json`).
    #[must_use]
    pub fn default_sessions_path() -> std::path::PathBuf {
        dirs::home_dir()
            .unwrap_or_else(|| std::path::PathBuf::from("."))
            .join(".sonic")
            .join("sessions.json")
    }

    /// Saves active sessions cleanly to disk (best-effort atomic write).
    pub fn save_to_disk(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let payload = PersistedInboxSessions {
            version: 1,
            selected_id: self.selected_id.clone(),
            threads: self.threads.clone(),
        };
        let json = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        std::fs::write(path, json).map_err(|e| e.to_string())
    }

    /// Loads persisted sessions from disk if present, otherwise returns a clean empty inbox.
    #[must_use]
    pub fn load_or_empty(path: &Path, workspace_root: &Path, now: DateTime<Utc>) -> Self {
        let mut inbox = Self::empty(workspace_root, now);
        let Ok(raw) = std::fs::read_to_string(path) else {
            return inbox;
        };
        let Ok(doc) = serde_json::from_str::<PersistedInboxSessions>(&raw) else {
            return inbox;
        };
        let mut max_seq = doc.threads.len();
        let mut seen_ids = std::collections::HashSet::new();
        let mut deduped_threads = Vec::with_capacity(doc.threads.len());
        for mut thr in doc.threads {
            if let Some(num) = thr
                .id
                .strip_prefix("thr-local-")
                .and_then(|s| s.parse::<usize>().ok())
            {
                max_seq = max_seq.max(num);
            }
            if !seen_ids.insert(thr.id.clone()) {
                max_seq += 1;
                thr.id = format!("thr-local-{max_seq}");
                seen_ids.insert(thr.id.clone());
            }
            if !thr.project.is_empty() && !inbox.projects.iter().any(|p| p == &thr.project) {
                inbox.projects.push(thr.project.clone());
            }
            deduped_threads.push(thr);
        }
        inbox.next_seq = max_seq + 1;
        inbox.threads = deduped_threads;
        if inbox.threads.iter().any(|t| t.id == doc.selected_id) {
            inbox.selected_id = doc.selected_id;
        } else if let Some(first) = inbox.threads.first() {
            inbox.selected_id = first.id.clone();
        }
        inbox.apply_auto_settle(now);
        inbox
    }

    /// Creates a clean empty inbox for live startup (zero fake/placeholder threads).
    #[must_use]
    pub fn empty(workspace_root: &Path, now: DateTime<Utc>) -> Self {
        let ws_name = workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace")
            .to_owned();
        Self {
            projects: vec!["All Projects".to_owned(), ws_name],
            active_project: "All Projects".to_owned(),
            selected_id: String::new(),
            threads: Vec::new(),
            filter: InboxFilter::All,
            sort: InboxSort::Recent,
            group_by_project: false,
            search_query: String::new(),
            snoozed_expanded: false,
            settled_expanded: false,
            bulk_mode: false,
            deleted_undo: None,
            now,
            next_seq: 1,
        }
    }

    /// Seeds a realistic local-first Sonic inbox demonstrating active cards, pinned work,
    /// inline approval attention items, PR badges, snoozed & auto-settled threads, and
    /// chronological OpenCode-style timelines.
    #[must_use]
    pub fn seeded(now: DateTime<Utc>) -> Self {
        let projects = vec![
            "All Projects".to_owned(),
            "sonic".to_owned(),
            "sonic-cuda".to_owned(),
            "packaging".to_owned(),
        ];

        let threads = vec![
            InboxThread {
                id: "thr-desktop-shell".to_owned(),
                project: "sonic".to_owned(),
                project_path: None,
                title: "Unified Rune Desktop Shell (opencode-desktop + T3 Inbox)".to_owned(),
                preview_snippet: "Verified 3-pane obsidian shell, 15-role swarm & local loopback bridge".to_owned(),
                branch: "main".to_owned(),
                worktree_path: ".worktrees/sonic-desktop".to_owned(),
                status: ThreadStatus::Running,
                pre_settle_status: ThreadStatus::Running,
                model: "gemma-4-e4b-q4k · local".to_owned(),
                sandbox: SandboxProfile::Standard,
                policy: ThreadSandboxPolicy::default(),
                tokens_used: 18_420,
                token_budget: 131_072,
                context_window_k: 128,
                enable_thinking: false,
                cost_usd: 0.0,
                pr: PrBadge::Open {
                    number: 142,
                    checks_ok: true,
                },
                next_action: "Review diff & settle".to_owned(),
                unread: false,
                pinned: true,
                starred: true,
                bulk_selected: false,
                pending_approval: None,
                updated_at: now - Duration::minutes(4),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                bookmarked_entries: Vec::new(),
                cwd: None,
                todos: Vec::new(),
                pending_question: None,
                snapshots: Vec::new(),
                unrevert_stack: Vec::new(),
                diff_comments: Vec::new(),
                artifacts: Vec::new(),
                goal_target: None,
                timeline: vec![
                    TimelineEntry {
                        id: "tl-1".to_owned(),
                        timestamp: "09:02".to_owned(),
                        kind: TimelineEntryKind::UserPrompt,
                        body: "Unify Sonic onto a single native GPU-rendered Rune desktop app replicating opencode-desktop's exact look and feel with T3 Code's Inbox Sidebar V2 integration. Keep everything local-only.".to_owned(),
                        collapsed: false,
                        attachments: Vec::new(),
                    },
                    TimelineEntry {
                        id: "tl-2".to_owned(),
                        timestamp: "09:02".to_owned(),
                        kind: TimelineEntryKind::Reasoning {
                            duration_ms: 380,
                            summary: "Aligned opencode-desktop obsidian surfaces with T3 Code flat Inbox V2".to_owned(),
                        },
                        body: "Canvas #0E0E10, sidebar #131316, cards #18181C, 1px #26262C hairlines, restrained #00D4FF Sonic focus cyan. Enforce loopback-only endpoints (127.0.0.1:11436 / 11435).".to_owned(),
                        collapsed: true,
                        attachments: Vec::new(),
                    },
                    TimelineEntry {
                        id: "tl-3".to_owned(),
                        timestamp: "09:03".to_owned(),
                        kind: TimelineEntryKind::ToolCall {
                            tool_name: "Bash".to_owned(),
                            target: "cargo test -p sonic-desktop".to_owned(),
                            exit_ok: true,
                            duration_ms: 1_420,
                        },
                        body: "sandbox=Standard (AppContainer/bwrap) -> 0 warnings, all layout + inbox + audit tests passed".to_owned(),
                        collapsed: true,
                        attachments: Vec::new(),
                    },
                    TimelineEntry {
                        id: "tl-4".to_owned(),
                        timestamp: "09:03".to_owned(),
                        kind: TimelineEntryKind::DiffSummary {
                            files_changed: 12,
                            insertions: 1_940,
                            deletions: 48,
                        },
                        body: "crates/sonic-desktop/src/{theme,inbox,harness,daemon_client,state,lib,main}.rs + views/*".to_owned(),
                        collapsed: false,
                        attachments: Vec::new(),
                    },
                    TimelineEntry {
                        id: "tl-5".to_owned(),
                        timestamp: "09:04".to_owned(),
                        kind: TimelineEntryKind::DiagnosticEvent {
                            source: "rust-analyzer + clippy".to_owned(),
                            errors: 0,
                            warnings: 0,
                        },
                        body: "0 errors, 0 warnings across workspace (--all-targets -D warnings).".to_owned(),
                        collapsed: false,
                        attachments: Vec::new(),
                    },
                    TimelineEntry {
                        id: "tl-6".to_owned(),
                        timestamp: "09:04".to_owned(),
                        kind: TimelineEntryKind::AssistantReply {
                        tok_per_sec_tenths: Some(1342),
                    },
                        body: "Sonic Desktop is live on **Rune** with layered obsidian surfaces, Inter & IBM Plex Mono typography, and a strictly local loopback bridge (`127.0.0.1:11436` for `sonic-agentd`, `127.0.0.1:11435` for `sonic-server`).\n\n### Ready for review\n- **Inbox triage**: Press `j`/`k` to step threads, `S` to settle, `U` to restore, `/` to filter, or `Ctrl+K` for the command palette.\n- **Diff & checks**: Open the right review pane (`Ctrl+I`) to inspect worktree diffs, PTY output, 15 swarm roles, and the SHA-256 sandbox audit chain.\n\n```bash\ncargo test -p sonic-desktop && cargo run -p sonic-desktop -- --headless-check\n```".to_owned(),
                        collapsed: false,
                        attachments: Vec::new(),
                    },
                ],
            },
            InboxThread {
                id: "thr-seccomp-audit".to_owned(),
                project: "sonic".to_owned(),
                project_path: None,
                title: "Approve strict AppContainer & seccomp syscall allowlist".to_owned(),
                preview_snippet: "Needs approval: deny ptrace, kexec_load & raw io_uring in Strict profile".to_owned(),
                branch: "feat/sandbox-strict".to_owned(),
                worktree_path: ".worktrees/core-sandbox".to_owned(),
                status: ThreadStatus::NeedsMe,
                pre_settle_status: ThreadStatus::NeedsMe,
                model: "gemma-4-26b-a4b · local".to_owned(),
                sandbox: SandboxProfile::Strict,
                policy: ThreadSandboxPolicy::default(),
                tokens_used: 31_100,
                token_budget: 131_072,
                context_window_k: 128,
                enable_thinking: false,
                cost_usd: 0.0,
                pr: PrBadge::Open {
                    number: 139,
                    checks_ok: true,
                },
                next_action: "Approve policy diff".to_owned(),
                unread: true,
                pinned: false,
                starred: false,
                bulk_selected: false,
                pending_approval: Some(PendingApproval {
                    action_label: "Write .sonic/sandbox.toml policy update".to_owned(),
                    command_preview: "sonic sandbox apply --profile strict --deny ptrace,kexec_load,io_uring_setup".to_owned(),
                    scope: "Workspace · .sonic/sandbox.toml".to_owned(),
                    risk_level: "Medium · Policy Change".to_owned(),
                }),
                updated_at: now - Duration::minutes(26),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                bookmarked_entries: Vec::new(),
                cwd: None,
                todos: Vec::new(),
                pending_question: None,
                snapshots: Vec::new(),
                unrevert_stack: Vec::new(),
                diff_comments: Vec::new(),
                artifacts: Vec::new(),
                goal_target: None,
                timeline: vec![
                    TimelineEntry {
                        id: "tl-s1".to_owned(),
                        timestamp: "08:36".to_owned(),
                        kind: TimelineEntryKind::UserPrompt,
                        body: "Audit Windows AppContainer & Linux seccomp profiles and verify hash-chained audit records stay tamper-evident.".to_owned(),
                        collapsed: false,
                        attachments: Vec::new(),
                    },
                    TimelineEntry {
                        id: "tl-s2".to_owned(),
                        timestamp: "08:38".to_owned(),
                        kind: TimelineEntryKind::AssistantReply {
                        tok_per_sec_tenths: Some(1342),
                    },
                        body: "Ready to tighten Strict mode: denies `ptrace`, `kexec_load`, and raw `io_uring_setup` on Linux plus zero outbound sockets in Windows AppContainer while preserving `cargo test` and `git`. Approve below to land `.sonic/sandbox.toml`.".to_owned(),
                        collapsed: false,
                        attachments: Vec::new(),
                    },
                ],
            },
            InboxThread {
                id: "thr-mtp-kernel".to_owned(),
                project: "sonic-cuda".to_owned(),
                project_path: None,
                title: "Fix FP8 KV dequantization warp divergence on sm_89".to_owned(),
                preview_snippet: "clang-tidy: register count 96 exceeds 64-reg occupancy budget".to_owned(),
                branch: "perf/sm89-fp8-kv".to_owned(),
                worktree_path: ".worktrees/cuda-fp8".to_owned(),
                status: ThreadStatus::Failed,
                pre_settle_status: ThreadStatus::Failed,
                model: "qwen3-coder-30b · local".to_owned(),
                sandbox: SandboxProfile::Standard,
                policy: ThreadSandboxPolicy::default(),
                tokens_used: 64_900,
                token_budget: 131_072,
                context_window_k: 128,
                enable_thinking: false,
                cost_usd: 0.0,
                pr: PrBadge::Open {
                    number: 137,
                    checks_ok: false,
                },
                next_action: "Retry with Build Fixer".to_owned(),
                unread: true,
                pinned: false,
                starred: true,
                bulk_selected: false,
                pending_approval: None,
                updated_at: now - Duration::hours(3),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                bookmarked_entries: Vec::new(),
                cwd: None,
                todos: Vec::new(),
                pending_question: None,
                snapshots: Vec::new(),
                unrevert_stack: Vec::new(),
                diff_comments: Vec::new(),
                artifacts: Vec::new(),
                goal_target: None,
                timeline: vec![
                    TimelineEntry {
                        id: "tl-m1".to_owned(),
                        timestamp: "06:12".to_owned(),
                        kind: TimelineEntryKind::ToolCall {
                            tool_name: "Checker".to_owned(),
                            target: "clang-tidy engine/cuda/kv_fp8.cu".to_owned(),
                            exit_ok: false,
                            duration_ms: 910,
                        },
                        body: "warning: register count 96 exceeds 64-reg occupancy budget on sm_89".to_owned(),
                        collapsed: false,
                        attachments: Vec::new(),
                    },
                ],
            },
            InboxThread {
                id: "thr-nix-flake".to_owned(),
                project: "packaging".to_owned(),
                project_path: None,
                title: "Verify MSIX, WiX v5 MSI, .deb, .rpm & NixOS flake CI".to_owned(),
                preview_snippet: "All 4 desktop packaging targets green; release v0.1.0 attested".to_owned(),
                branch: "chore/packaging-ci".to_owned(),
                worktree_path: ".worktrees/packaging-ci".to_owned(),
                status: ThreadStatus::Completed,
                pre_settle_status: ThreadStatus::Completed,
                model: "gemma-4-e4b-q4k · local".to_owned(),
                sandbox: SandboxProfile::Relaxed,
                policy: ThreadSandboxPolicy::default(),
                tokens_used: 12_300,
                token_budget: 65_536,
                context_window_k: 64,
                enable_thinking: false,
                cost_usd: 0.0,
                pr: PrBadge::Draft { number: 144 },
                next_action: "Settle thread".to_owned(),
                unread: false,
                pinned: false,
                starred: false,
                bulk_selected: false,
                pending_approval: None,
                updated_at: now - Duration::hours(5),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                bookmarked_entries: Vec::new(),
                cwd: None,
                todos: Vec::new(),
                pending_question: None,
                snapshots: Vec::new(),
                unrevert_stack: Vec::new(),
                diff_comments: Vec::new(),
                artifacts: Vec::new(),
                goal_target: None,
                timeline: vec![TimelineEntry {
                    id: "tl-n1".to_owned(),
                    timestamp: "04:10".to_owned(),
                    kind: TimelineEntryKind::AssistantReply {
                        tok_per_sec_tenths: Some(1342),
                    },
                    body: "Unified `sonic-desktop` packaging wired for MSIX, WiX v5 MSI, Debian Stable `.deb`, Fedora Stable `.rpm`, and NixOS `flake.nix`.".to_owned(),
                    collapsed: false,
                    attachments: Vec::new(),
                }],
            },
            InboxThread {
                id: "thr-pr-merged".to_owned(),
                project: "sonic".to_owned(),
                project_path: None,
                title: "Add 4-source local Model Catalog & SHA-256 downloader".to_owned(),
                preview_snippet: "PR #128 merged to main — auto-settled into archive".to_owned(),
                branch: "feat/agentd-catalog".to_owned(),
                worktree_path: ".worktrees/agentd".to_owned(),
                status: ThreadStatus::Completed,
                pre_settle_status: ThreadStatus::Completed,
                model: "gemma-4-e4b-q4k · local".to_owned(),
                sandbox: SandboxProfile::Standard,
                policy: ThreadSandboxPolicy::default(),
                tokens_used: 42_100,
                token_budget: 131_072,
                context_window_k: 128,
                enable_thinking: false,
                cost_usd: 0.0,
                pr: PrBadge::Merged { number: 128 },
                next_action: "Merged to main".to_owned(),
                unread: false,
                pinned: false,
                starred: false,
                bulk_selected: false,
                pending_approval: None,
                updated_at: now - Duration::hours(18),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                bookmarked_entries: Vec::new(),
                cwd: None,
                todos: Vec::new(),
                pending_question: None,
                snapshots: Vec::new(),
                unrevert_stack: Vec::new(),
                diff_comments: Vec::new(),
                artifacts: Vec::new(),
                goal_target: None,
                timeline: vec![TimelineEntry {
                    id: "tl-p1".to_owned(),
                    timestamp: "Yesterday".to_owned(),
                    kind: TimelineEntryKind::AssistantReply {
                        tok_per_sec_tenths: Some(1342),
                    },
                    body: "PR #128 merged cleanly into main; auto-settled into archive.".to_owned(),
                    collapsed: false,
                    attachments: Vec::new(),
                }],
            },
            InboxThread {
                id: "thr-old-idle".to_owned(),
                project: "sonic-cuda".to_owned(),
                project_path: None,
                title: "Benchmark Iter 19 suffix hybrid speculation (521 tok/s)".to_owned(),
                preview_snippet: "Archived after 3d inactivity — reversible with Unsettle".to_owned(),
                branch: "perf/iter19-suffix".to_owned(),
                worktree_path: ".worktrees/iter19".to_owned(),
                status: ThreadStatus::Completed,
                pre_settle_status: ThreadStatus::Completed,
                model: "gemma-4-e4b-q4k · local".to_owned(),
                sandbox: SandboxProfile::Standard,
                policy: ThreadSandboxPolicy::default(),
                tokens_used: 9_800,
                token_budget: 65_536,
                context_window_k: 64,
                enable_thinking: false,
                cost_usd: 0.0,
                pr: PrBadge::None,
                next_action: "Archived after 3d inactivity".to_owned(),
                unread: false,
                pinned: false,
                starred: false,
                bulk_selected: false,
                pending_approval: None,
                updated_at: now - Duration::days(5),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                bookmarked_entries: Vec::new(),
                cwd: None,
                todos: Vec::new(),
                pending_question: None,
                snapshots: Vec::new(),
                unrevert_stack: Vec::new(),
                diff_comments: Vec::new(),
                artifacts: Vec::new(),
                goal_target: None,
                timeline: vec![TimelineEntry {
                    id: "tl-o1".to_owned(),
                    timestamp: "5d ago".to_owned(),
                    kind: TimelineEntryKind::AssistantReply {
                        tok_per_sec_tenths: Some(1342),
                    },
                    body: "Captured 521.5 tok/s hybrid decode numbers in docs/BENCHMARKS.md.".to_owned(),
                    collapsed: false,
                    attachments: Vec::new(),
                }],
            },
        ];

        let mut inbox = Self {
            projects,
            active_project: "All Projects".to_owned(),
            selected_id: "thr-desktop-shell".to_owned(),
            threads,
            filter: InboxFilter::All,
            sort: InboxSort::Recent,
            group_by_project: false,
            search_query: String::new(),
            snoozed_expanded: false,
            settled_expanded: false,
            bulk_mode: false,
            deleted_undo: None,
            now,
            next_seq: 1,
        };
        inbox.apply_auto_settle(now);
        inbox
    }

    /// Auto-settles threads that are inactive for >= 3 days OR whose PR is merged.
    /// Running or starred threads are protected from automatic settling.
    pub fn apply_auto_settle(&mut self, now: DateTime<Utc>) -> usize {
        self.now = now;
        let threshold = Duration::days(AUTO_SETTLE_INACTIVITY_DAYS);
        let mut count = 0;
        for thr in &mut self.threads {
            if thr.status == ThreadStatus::Settled
                || thr.status == ThreadStatus::Running
                || thr.starred
            {
                continue;
            }
            if thr.pr.is_merged() {
                thr.pre_settle_status = thr.status;
                thr.status = ThreadStatus::Settled;
                thr.settled_at = Some(now);
                thr.settled_reason = Some(SettledReason::PrMerged);
                count += 1;
            } else if now.signed_duration_since(thr.updated_at) >= threshold {
                thr.pre_settle_status = thr.status;
                thr.status = ThreadStatus::Settled;
                thr.settled_at = Some(now);
                thr.settled_reason = Some(SettledReason::Inactivity3Days);
                count += 1;
            }
        }
        count
    }

    /// Manually settles a thread (reversible via `unsettle_thread`).
    pub fn settle_thread(&mut self, id: &str, now: DateTime<Utc>) -> bool {
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id)
            && thr.status != ThreadStatus::Settled
        {
            thr.pre_settle_status = thr.status;
            thr.status = ThreadStatus::Settled;
            thr.settled_at = Some(now);
            thr.settled_reason = Some(SettledReason::Manual);
            thr.snoozed_until = None;
            return true;
        }
        false
    }

    /// Reversibly unsettles a thread, restoring it to the active inbox list.
    pub fn unsettle_thread(&mut self, id: &str, now: DateTime<Utc>) -> bool {
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id)
            && thr.status == ThreadStatus::Settled
        {
            thr.status = match thr.pre_settle_status {
                ThreadStatus::Settled | ThreadStatus::Snoozed => ThreadStatus::Completed,
                other => other,
            };
            thr.settled_at = None;
            thr.settled_reason = None;
            thr.updated_at = now;
            return true;
        }
        false
    }

    /// Snoozes a thread using a preset (1h, tomorrow 9:00, next Monday 9:00).
    pub fn snooze_thread(
        &mut self,
        id: &str,
        preset: SnoozePreset,
        now: DateTime<Utc>,
    ) -> Option<DateTime<Utc>> {
        let wake = preset.wake_at(now);
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id) {
            if thr.status != ThreadStatus::Snoozed {
                thr.pre_settle_status = thr.status;
            }
            thr.status = ThreadStatus::Snoozed;
            thr.snoozed_until = Some(wake);
            thr.next_action = format!("Snoozed until {}", wake.format("%a %H:%M"));
            return Some(wake);
        }
        None
    }

    /// Wakes any snoozed threads whose `snoozed_until <= now`.
    pub fn wake_due_snoozes(&mut self, now: DateTime<Utc>) -> usize {
        self.now = now;
        let mut woken = 0;
        for thr in &mut self.threads {
            if thr.status == ThreadStatus::Snoozed
                && let Some(until) = thr.snoozed_until
                && until <= now
            {
                thr.status = ThreadStatus::NeedsMe;
                thr.snoozed_until = None;
                thr.updated_at = now;
                thr.next_action = "Snooze expired · ready for review".to_owned();
                woken += 1;
            }
        }
        woken
    }

    /// Toggles starred state on a thread.
    pub fn toggle_star(&mut self, id: &str) -> bool {
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id) {
            thr.starred = !thr.starred;
            return thr.starred;
        }
        false
    }

    /// Toggles pinned state on a thread.
    pub fn toggle_pin(&mut self, id: &str) -> bool {
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id) {
            thr.pinned = !thr.pinned;
            return thr.pinned;
        }
        false
    }

    /// Toggles unread marker on a thread.
    pub fn toggle_unread(&mut self, id: &str) -> bool {
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id) {
            thr.unread = !thr.unread;
            return thr.unread;
        }
        false
    }

    /// Marks a thread as read when opened.
    pub fn mark_read(&mut self, id: &str) {
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id) {
            thr.unread = false;
        }
    }

    /// Immediately wakes a snoozed thread back into the active inbox queue.
    pub fn wake_thread(&mut self, id: &str, now: DateTime<Utc>) -> bool {
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id)
            && thr.status == ThreadStatus::Snoozed
        {
            thr.status = ThreadStatus::NeedsMe;
            thr.snoozed_until = None;
            thr.unread = true;
            thr.updated_at = now;
            thr.next_action = "Woken · ready for review".to_owned();
            return true;
        }
        false
    }

    /// Forks a thread into a new active sibling branch at the top of the inbox.
    pub fn fork_thread(&mut self, id: &str) -> Option<String> {
        let orig = self.threads.iter().find(|t| t.id == id)?.clone();
        let seq = self.next_seq;
        self.next_seq += 1;
        let new_id = format!("thr-fork-{seq}");
        let now = Utc::now();
        self.now = now;
        let forked = InboxThread {
            id: new_id.clone(),
            title: format!("{} (fork #{seq})", orig.title),
            branch: format!("{}-fork-{seq}", orig.branch),
            status: ThreadStatus::NeedsMe,
            pre_settle_status: ThreadStatus::NeedsMe,
            unread: false,
            pinned: false,
            bulk_selected: false,
            pending_approval: None,
            settled_at: None,
            settled_reason: None,
            snoozed_until: None,
            updated_at: now,
            next_action: "Forked branch ready".to_owned(),
            ..orig
        };
        self.threads.insert(0, forked);
        self.selected_id = new_id.clone();
        Some(new_id)
    }

    /// Resolves a pending inline approval prompt on a thread without blocking the app.
    pub fn resolve_approval(&mut self, id: &str, approved: bool, session_wide: bool) -> bool {
        let now = Utc::now();
        self.now = now;
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id)
            && let Some(req) = thr.pending_approval.take()
        {
            let verdict = if approved {
                if session_wide {
                    "Approved for session"
                } else {
                    "Approved once"
                }
            } else {
                "Denied by user"
            };
            thr.status = if approved {
                ThreadStatus::Completed
            } else {
                ThreadStatus::NeedsMe
            };
            thr.unread = false;
            thr.updated_at = now;
            thr.preview_snippet = format!("{verdict}: {}", req.action_label);
            thr.next_action = if approved {
                "Policy applied · ready to settle".to_owned()
            } else {
                "Revise command or adjust sandbox".to_owned()
            };
            thr.timeline.push(TimelineEntry {
                id: format!("tl-appr-{}", thr.timeline.len() + 1),
                timestamp: now.format("%H:%M").to_string(),
                kind: TimelineEntryKind::ToolCall {
                    tool_name: "Approval".to_owned(),
                    target: req.command_preview,
                    exit_ok: approved,
                    duration_ms: 12,
                },
                body: format!("{verdict} ({})", req.scope),
                collapsed: false,
                attachments: Vec::new(),
            });
            return true;
        }
        false
    }

    #[must_use]
    pub fn unread_count(&self) -> usize {
        self.threads
            .iter()
            .filter(|t| t.unread && !t.is_settled())
            .count()
    }

    #[must_use]
    pub fn needs_me_count(&self) -> usize {
        self.threads
            .iter()
            .filter(|t| t.status == ThreadStatus::NeedsMe)
            .count()
    }

    #[must_use]
    pub fn bulk_selected_count(&self) -> usize {
        self.threads.iter().filter(|t| t.bulk_selected).count()
    }

    pub fn bulk_toggle(&mut self, id: &str) {
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id) {
            thr.bulk_selected = !thr.bulk_selected;
        }
    }

    pub fn bulk_clear(&mut self) {
        for thr in &mut self.threads {
            thr.bulk_selected = false;
        }
        self.bulk_mode = false;
    }

    pub fn bulk_settle(&mut self, now: DateTime<Utc>) -> usize {
        let ids: Vec<String> = self
            .threads
            .iter()
            .filter(|t| t.bulk_selected)
            .map(|t| t.id.clone())
            .collect();
        let mut count = 0;
        for id in ids {
            if self.settle_thread(&id, now) {
                count += 1;
            }
        }
        self.bulk_clear();
        count
    }

    pub fn bulk_snooze(&mut self, preset: SnoozePreset, now: DateTime<Utc>) -> usize {
        let ids: Vec<String> = self
            .threads
            .iter()
            .filter(|t| t.bulk_selected)
            .map(|t| t.id.clone())
            .collect();
        let mut count = 0;
        for id in ids {
            if self.snooze_thread(&id, preset, now).is_some() {
                count += 1;
            }
        }
        self.bulk_clear();
        count
    }

    pub fn bulk_mark_read(&mut self) -> usize {
        let mut count = 0;
        for thr in &mut self.threads {
            if thr.bulk_selected && thr.unread {
                thr.unread = false;
                count += 1;
            }
        }
        self.bulk_clear();
        count
    }

    /// Creates a new active local session at the top of the inbox and selects it.
    pub fn create_new_session(&mut self, project: Option<&str>, model: &str) -> String {
        self.create_new_session_with_policy(project, model, None, ThreadSandboxPolicy::default())
    }

    /// Creates a new active local session with explicit per-thread folder & network policy.
    pub fn create_new_session_with_policy(
        &mut self,
        project: Option<&str>,
        model: &str,
        title_override: Option<&str>,
        policy: ThreadSandboxPolicy,
    ) -> String {
        self.create_new_session_configured(project, model, title_override, policy, 128, false)
    }

    /// Creates a new active local session with explicit policy, independent context window,
    /// and per-session thinking mode preference.
    pub fn create_new_session_configured(
        &mut self,
        project: Option<&str>,
        model: &str,
        title_override: Option<&str>,
        policy: ThreadSandboxPolicy,
        context_window_k: u32,
        enable_thinking: bool,
    ) -> String {
        let seq = self.next_seq;
        self.next_seq += 1;
        let id = format!("thr-local-{seq}");
        let proj = project
            .filter(|p| *p != "All Projects" && !p.is_empty())
            .unwrap_or("No project")
            .to_owned();
        let has_project = proj != "No project";
        let now = Utc::now();
        self.now = now;
        let ctx_k = context_window_k.clamp(4, 256);
        let title = title_override
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                let mut chars = s.chars();
                let clipped: String = chars.by_ref().take(54).collect();
                if chars.next().is_some() {
                    format!("{clipped}...")
                } else {
                    clipped
                }
            })
            .unwrap_or_else(|| format!("New session #{seq}"));
        let thread = InboxThread {
            id: id.clone(),
            project: proj,
            project_path: None,
            title,
            preview_snippet: policy.summary_badge(),
            branch: if has_project {
                "main".to_owned()
            } else {
                String::new()
            },
            worktree_path: String::new(),
            status: ThreadStatus::NeedsMe,
            pre_settle_status: ThreadStatus::NeedsMe,
            model: model.to_owned(),
            sandbox: SandboxProfile::Custom,
            policy,
            tokens_used: 0,
            token_budget: u64::from(ctx_k) * 1024,
            context_window_k: ctx_k,
            enable_thinking,
            cost_usd: 0.0,
            pr: PrBadge::None,
            next_action: "Ready for prompt".to_owned(),
            unread: false,
            pinned: false,
            starred: false,
            bulk_selected: false,
            pending_approval: None,
            updated_at: now,
            settled_at: None,
            settled_reason: None,
            snoozed_until: None,
            timeline: Vec::new(),
            bookmarked_entries: Vec::new(),
            cwd: None,
            todos: Vec::new(),
            pending_question: None,
            snapshots: Vec::new(),
            unrevert_stack: Vec::new(),
            diff_comments: Vec::new(),
            artifacts: Vec::new(),
            goal_target: None,
        };
        self.threads.insert(0, thread);
        self.selected_id = id.clone();
        id
    }

    /// Returns currently selected thread reference.
    #[must_use]
    pub fn selected(&self) -> Option<&InboxThread> {
        self.threads
            .iter()
            .find(|t| t.id == self.selected_id)
            .or_else(|| self.threads.first())
    }

    /// Returns currently selected thread mutably.
    pub fn selected_mut(&mut self) -> Option<&mut InboxThread> {
        let sel = self.selected_id.clone();
        if let Some(pos) = self.threads.iter().position(|t| t.id == sel) {
            self.threads.get_mut(pos)
        } else {
            self.threads.first_mut()
        }
    }

    /// Cycles the active project filter.
    pub fn cycle_project(&mut self) {
        if self.projects.is_empty() {
            return;
        }
        let idx = self
            .projects
            .iter()
            .position(|p| p == &self.active_project)
            .unwrap_or(0);
        let next = (idx + 1) % self.projects.len();
        self.active_project = self.projects[next].clone();
    }

    /// Renames a thread in place.
    pub fn rename_thread(&mut self, id: &str, new_title: &str) -> bool {
        let trimmed = new_title.trim();
        if trimmed.is_empty() {
            return false;
        }
        if let Some(thr) = self.threads.iter_mut().find(|t| t.id == id) {
            thr.title = trimmed.chars().take(80).collect();
            thr.updated_at = Utc::now();
            return true;
        }
        false
    }

    /// Deletes a thread and stores it in `deleted_undo` for one-click recovery.
    pub fn delete_thread(&mut self, id: &str) -> Option<InboxThread> {
        let pos = self.threads.iter().position(|t| t.id == id)?;
        let removed = self.threads.remove(pos);
        self.deleted_undo = Some(removed.clone());
        if self.selected_id == id {
            self.selected_id = self
                .threads
                .get(pos)
                .or_else(|| self.threads.first())
                .map(|t| t.id.clone())
                .unwrap_or_default();
        }
        Some(removed)
    }

    /// Restores the most recently deleted thread.
    pub fn undo_delete(&mut self) -> Option<String> {
        let restored = self.deleted_undo.take()?;
        let id = restored.id.clone();
        self.threads.insert(0, restored);
        self.selected_id = id.clone();
        Some(id)
    }

    /// Forks a thread up to and including a specific timeline entry ID.
    pub fn fork_thread_at(&mut self, id: &str, up_to_entry_id: &str) -> Option<String> {
        let orig = self.threads.iter().find(|t| t.id == id)?.clone();
        let cutoff = orig
            .timeline
            .iter()
            .position(|e| e.id == up_to_entry_id)
            .map(|idx| idx + 1)
            .unwrap_or(orig.timeline.len());
        let seq = self.next_seq;
        self.next_seq += 1;
        let new_id = format!("thr-fork-{seq}");
        let now = Utc::now();
        self.now = now;
        let forked = InboxThread {
            id: new_id.clone(),
            title: format!("{} (branch #{seq})", orig.title),
            branch: format!("{}-fork-{seq}", orig.branch),
            status: ThreadStatus::NeedsMe,
            pre_settle_status: ThreadStatus::NeedsMe,
            unread: false,
            pinned: false,
            bulk_selected: false,
            pending_approval: None,
            settled_at: None,
            settled_reason: None,
            snoozed_until: None,
            updated_at: now,
            next_action: "Branched from message".to_owned(),
            timeline: orig.timeline.into_iter().take(cutoff).collect(),
            ..orig
        };
        self.threads.insert(0, forked);
        self.selected_id = new_id.clone();
        Some(new_id)
    }

    /// Toggles a bookmark on a timeline entry inside a thread.
    pub fn toggle_bookmark(&mut self, thread_id: &str, entry_id: &str) -> bool {
        let Some(thr) = self.threads.iter_mut().find(|t| t.id == thread_id) else {
            return false;
        };
        if let Some(pos) = thr.bookmarked_entries.iter().position(|e| e == entry_id) {
            thr.bookmarked_entries.remove(pos);
            false
        } else {
            thr.bookmarked_entries.push(entry_id.to_owned());
            true
        }
    }

    /// Compacts older messages in a thread into a single concise summary block, reclaiming context tokens.
    pub fn compact_thread_context(&mut self, id: &str) -> Option<u64> {
        let thr = self.threads.iter_mut().find(|t| t.id == id)?;
        if thr.timeline.len() <= 4 {
            return None;
        }
        let keep_tail = 4usize;
        let split_at = thr.timeline.len().saturating_sub(keep_tail);
        let older: Vec<TimelineEntry> = thr.timeline.drain(0..split_at).collect();
        let mut highlights = Vec::new();
        for entry in &older {
            let prefix = match &entry.kind {
                TimelineEntryKind::UserPrompt => "User",
                TimelineEntryKind::AssistantReply { .. } => "Assistant",
                TimelineEntryKind::ToolCall { tool_name, .. } => tool_name.as_str(),
                TimelineEntryKind::SkillActivated { skill_id, .. } => skill_id.as_str(),
                _ => continue,
            };
            let line: String = entry
                .body
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(96)
                .collect();
            if !line.trim().is_empty() && highlights.len() < 10 {
                highlights.push(format!("- {prefix}: {line}"));
            }
        }
        let summary_entry = TimelineEntry {
            id: format!("tl-compact-{}", Utc::now().timestamp()),
            timestamp: Utc::now().format("%H:%M").to_string(),
            kind: TimelineEntryKind::Reasoning {
                duration_ms: 12,
                summary: format!("Compacted {} earlier turns to free context", older.len()),
            },
            body: highlights.join("\n"),
            collapsed: true,
            attachments: Vec::new(),
        };
        thr.timeline.insert(0, summary_entry);
        let prev_tokens = thr.tokens_used;
        let new_tokens: u64 = thr
            .timeline
            .iter()
            .map(|e| ((e.body.len() / 4) as u64).max(16))
            .sum();
        thr.tokens_used = new_tokens;
        thr.updated_at = Utc::now();
        Some(prev_tokens.saturating_sub(new_tokens))
    }

    /// Settles every thread currently in `Completed` state.
    pub fn settle_all_completed(&mut self, now: DateTime<Utc>) -> usize {
        let ids: Vec<String> = self
            .threads
            .iter()
            .filter(|t| t.status == ThreadStatus::Completed && !t.pinned && !t.starred)
            .map(|t| t.id.clone())
            .collect();
        let mut count = 0;
        for id in ids {
            if self.settle_thread(&id, now) {
                count += 1;
            }
        }
        count
    }

    /// Permanently removes all settled threads from the archive.
    pub fn clear_settled(&mut self) -> usize {
        let before = self.threads.len();
        self.threads.retain(|t| !t.is_settled());
        let removed = before.saturating_sub(self.threads.len());
        if !self.threads.iter().any(|t| t.id == self.selected_id) {
            self.selected_id = self
                .threads
                .first()
                .map(|t| t.id.clone())
                .unwrap_or_default();
        }
        removed
    }

    /// Exports a full thread conversation (including tool logs & token speeds) to Markdown.
    #[must_use]
    pub fn export_thread_markdown(&self, id: &str) -> Option<String> {
        let thr = self.threads.iter().find(|t| t.id == id)?;
        let mut md = format!(
            "# {}\n\n- **Project**: `{}`\n- **Branch**: `{}`\n- **Model**: `{}`\n- **Sandbox**: `{}`\n- **Tokens**: `{}`\n\n---\n\n",
            thr.title,
            thr.project,
            thr.branch,
            thr.model,
            thr.policy.summary_badge(),
            thr.tokens_used
        );
        for entry in &thr.timeline {
            match &entry.kind {
                TimelineEntryKind::UserPrompt => {
                    md.push_str(&format!(
                        "## User ({})\n\n{}\n\n",
                        entry.timestamp, entry.body
                    ));
                }
                TimelineEntryKind::AssistantReply { tok_per_sec_tenths } => {
                    let speed = tok_per_sec_tenths
                        .filter(|v| *v > 0)
                        .map(|v| format!(" · {:.1} tok/s", f64::from(v) / 10.0))
                        .unwrap_or_default();
                    md.push_str(&format!(
                        "## Assistant ({}{speed})\n\n{}\n\n",
                        entry.timestamp, entry.body
                    ));
                }
                TimelineEntryKind::ToolCall {
                    tool_name,
                    target,
                    exit_ok,
                    duration_ms,
                } => {
                    let status = if *exit_ok { "OK" } else { "FAILED/BLOCKED" };
                    md.push_str(&format!(
                        "> **Tool `{tool_name}`** (`{target}`) — {status} ({duration_ms}ms)\n>\n```text\n{}\n```\n\n",
                        entry.body
                    ));
                }
                TimelineEntryKind::SkillActivated {
                    skill_id,
                    origin_badge,
                    reason,
                    ..
                } => {
                    md.push_str(&format!(
                        "> **Skill `/{skill_id}`** ({origin_badge} · {reason})\n\n"
                    ));
                }
                TimelineEntryKind::Reasoning {
                    duration_ms,
                    summary,
                } => {
                    md.push_str(&format!(
                        "<details><summary>Worked for {duration_ms}ms — {summary}</summary>\n\n{}\n\n</details>\n\n",
                        entry.body
                    ));
                }
                _ => {}
            }
        }
        Some(md)
    }

    /// Returns matching threads grouped into exact T3 Code Sidebar-V2 buckets using `self.search_query`.
    #[must_use]
    pub fn visible_buckets(
        &self,
    ) -> (
        Vec<&InboxThread>,
        Vec<&InboxThread>,
        Vec<&InboxThread>,
        Vec<&InboxThread>,
    ) {
        self.visible_buckets_with_query(&self.search_query)
    }

    /// Returns matching threads grouped into exact T3 Code Sidebar-V2 buckets using a live query string
    /// (searching titles, ALL timeline message bodies, tool logs, skills, project, branch, and model).
    #[must_use]
    pub fn visible_buckets_with_query(
        &self,
        raw_query: &str,
    ) -> (
        Vec<&InboxThread>,
        Vec<&InboxThread>,
        Vec<&InboxThread>,
        Vec<&InboxThread>,
    ) {
        let query = raw_query.trim();
        let q_lower = query.to_ascii_lowercase();
        let matches = |thr: &&InboxThread| -> bool {
            if self.active_project != "All Projects" && thr.project != self.active_project {
                return false;
            }
            let filter_ok = match self.filter {
                InboxFilter::All => true,
                InboxFilter::Active => matches!(
                    thr.status,
                    ThreadStatus::Running
                        | ThreadStatus::NeedsMe
                        | ThreadStatus::Completed
                        | ThreadStatus::Failed
                ),
                InboxFilter::NeedsMe => thr.status == ThreadStatus::NeedsMe,
                InboxFilter::Failed => thr.status == ThreadStatus::Failed,
                InboxFilter::Snoozed => thr.status == ThreadStatus::Snoozed,
                InboxFilter::Settled => thr.status == ThreadStatus::Settled,
                InboxFilter::Starred => thr.starred,
            };
            if !filter_ok {
                return false;
            }
            if query.is_empty() {
                return true;
            }
            let hay = format!("{} {} {} {}", thr.title, thr.project, thr.branch, thr.model);
            if fuzzy_score(query, &hay).is_some()
                || thr.preview_snippet.to_ascii_lowercase().contains(&q_lower)
                || thr.next_action.to_ascii_lowercase().contains(&q_lower)
            {
                return true;
            }
            // Deep full-text search across every message, tool output, and activated skill in timeline
            thr.timeline.iter().any(|entry| {
                entry.body.to_ascii_lowercase().contains(&q_lower)
                    || match &entry.kind {
                        TimelineEntryKind::ToolCall {
                            tool_name, target, ..
                        } => {
                            tool_name.to_ascii_lowercase().contains(&q_lower)
                                || target.to_ascii_lowercase().contains(&q_lower)
                        }
                        TimelineEntryKind::SkillActivated { skill_id, .. } => {
                            skill_id.to_ascii_lowercase().contains(&q_lower)
                        }
                        _ => false,
                    }
            })
        };

        let mut pinned = Vec::new();
        let mut active = Vec::new();
        let mut snoozed = Vec::new();
        let mut settled = Vec::new();
        for thr in self.threads.iter().filter(matches) {
            if thr.is_settled() {
                settled.push(thr);
            } else if thr.status == ThreadStatus::Snoozed {
                snoozed.push(thr);
            } else if thr.pinned {
                pinned.push(thr);
            } else {
                active.push(thr);
            }
        }
        let sort_bucket = |bucket: &mut Vec<&InboxThread>| match self.sort {
            InboxSort::Recent => bucket.sort_by_key(|a| std::cmp::Reverse(a.updated_at)),
            InboxSort::UnreadFirst => bucket.sort_by(|a, b| {
                b.unread
                    .cmp(&a.unread)
                    .then_with(|| b.updated_at.cmp(&a.updated_at))
            }),
            InboxSort::Attention => {
                let rank = |s: ThreadStatus| match s {
                    ThreadStatus::NeedsMe => 0,
                    ThreadStatus::Failed => 1,
                    ThreadStatus::Running => 2,
                    ThreadStatus::Completed => 3,
                    ThreadStatus::Snoozed => 4,
                    ThreadStatus::Settled => 5,
                };
                bucket.sort_by(|a, b| {
                    rank(a.status)
                        .cmp(&rank(b.status))
                        .then_with(|| b.updated_at.cmp(&a.updated_at))
                });
            }
            InboxSort::TokensDesc => bucket.sort_by_key(|a| std::cmp::Reverse(a.tokens_used)),
            InboxSort::TitleAsc => bucket.sort_by(|a, b| {
                a.title
                    .to_ascii_lowercase()
                    .cmp(&b.title.to_ascii_lowercase())
            }),
        };
        sort_bucket(&mut pinned);
        sort_bucket(&mut active);
        sort_bucket(&mut snoozed);
        sort_bucket(&mut settled);
        (pinned, active, snoozed, settled)
    }

    /// Backwards-compatible active vs settled split.
    #[must_use]
    pub fn visible_split(&self) -> (Vec<&InboxThread>, Vec<&InboxThread>) {
        let (mut pinned, active, snoozed, settled) = self.visible_buckets();
        pinned.extend(active);
        pinned.extend(snoozed);
        (pinned, settled)
    }

    /// Flat ordered list of visible thread IDs for `j`/`k` keyboard navigation.
    #[must_use]
    pub fn visible_ids(&self) -> Vec<String> {
        let (pinned, active, snoozed, settled) = self.visible_buckets();
        let mut ids: Vec<String> = pinned
            .into_iter()
            .chain(active)
            .map(|t| t.id.clone())
            .collect();
        if self.snoozed_expanded || self.filter == InboxFilter::Snoozed {
            ids.extend(snoozed.into_iter().map(|t| t.id.clone()));
        }
        if self.settled_expanded || self.filter == InboxFilter::Settled {
            ids.extend(settled.into_iter().map(|t| t.id.clone()));
        }
        ids
    }

    /// Moves selection down (`+1`, `j`) or up (`-1`, `k`) across visible inbox threads.
    pub fn move_selection(&mut self, delta: isize) -> Option<String> {
        let ids = self.visible_ids();
        if ids.is_empty() {
            return None;
        }
        let cur = ids.iter().position(|id| id == &self.selected_id);
        let next_idx = match cur {
            Some(i) => {
                let len = ids.len() as isize;
                ((i as isize + delta).rem_euclid(len)) as usize
            }
            None => 0,
        };
        let next_id = ids[next_idx].clone();
        self.selected_id = next_id.clone();
        Some(next_id)
    }

    /// Produces fuzzy-ranked entries for the `Ctrl+K` command palette.
    #[must_use]
    pub fn palette_items(&self, query: &str) -> Vec<PaletteItem> {
        let mut items = Vec::new();
        let actions = [
            (
                "act:new",
                "Action",
                "New Local Session",
                "N · Create worktree thread",
            ),
            (
                "act:speed",
                "Action",
                "Toggle Sonic Speed Mode",
                "MTP-Tree speculative decode",
            ),
            (
                "act:thinking",
                "Action",
                "Toggle Thinking / Reasoning Mode",
                "Turn model thinking Off or On for this session",
            ),
            (
                "act:fork",
                "Action",
                "Fork Active Session",
                "Branch current conversation into a sibling thread",
            ),
            (
                "act:compact",
                "Action",
                "Compact Context Window",
                "Summarize earlier turns to free context tokens",
            ),
            (
                "act:rename",
                "Action",
                "Rename Active Session",
                "Edit the current thread title inline",
            ),
            (
                "act:export",
                "Action",
                "Export Session to Markdown",
                "Save full transcript with tool outputs & tok/s",
            ),
            (
                "act:skills-sync",
                "Action",
                "Rescan ~/.agents & Workspace Skills",
                "Reload symlinked npx skills & SKILL.md files",
            ),
            (
                "act:git-refresh",
                "Action",
                "Refresh Git Diff & Worktrees",
                "Sync branch, dirty files, and split diff",
            ),
            (
                "act:load-model",
                "Action",
                "Load Active Local Model",
                "Start local CUDA engine with progress",
            ),
            (
                "act:stop-model",
                "Action",
                "Stop Local Engine & Free VRAM",
                "Unload sonic-server process cleanly",
            ),
            (
                "act:settle-done",
                "Action",
                "Settle All Completed Threads",
                "Archive finished sessions cleanly",
            ),
            (
                "act:drawer",
                "Action",
                "Toggle Right Context Drawer",
                "Diff / Terminal / Swarm / LSP",
            ),
            (
                "act:theme",
                "Action",
                "Cycle Theme",
                "Obsidian / Light / High Contrast",
            ),
            (
                "act:locale",
                "Action",
                "Toggle EN / AR RTL Locale",
                "Mirror layout & labels",
            ),
            (
                "view:skills",
                "View",
                "Open Skills Manager",
                "~/.agents symlinks, npx skills & SKILL.md",
            ),
            (
                "view:soul",
                "View",
                "Open SOUL.md Persona Editor",
                "Edit ~/.sonic/SOUL.md & project overlay",
            ),
            (
                "view:history",
                "View",
                "Open Session History & Cross-Session Inspector",
                "Search sessions, preview timelines & attach @session:",
            ),
            (
                "view:swarm",
                "View",
                "Open Sub-Agent Swarm",
                "15 built-in roles & budgets",
            ),
            (
                "view:diagnostics",
                "View",
                "Open LSP & Checkers Diagnostics",
                "18 LSPs + 32 checkers + Fix All",
            ),
            (
                "view:sandbox",
                "View",
                "Open Per-Session Sandbox",
                "Granular folders, network rules & SHA-256 audit",
            ),
            (
                "view:terminal",
                "View",
                "Open Sandbox Terminal (PTY)",
                "Isolated local shell",
            ),
            (
                "view:worktrees",
                "View",
                "Open Git Worktrees & Split Diff",
                "Side-by-side patch review",
            ),
            (
                "view:settings",
                "View",
                "Open Local-Only Settings",
                "127.0.0.1 daemon, models & theme",
            ),
        ];

        for (id, cat, title, sub) in actions {
            let score = if query.trim().is_empty() {
                50
            } else {
                match fuzzy_score(query, &format!("{title} {sub} {cat}")) {
                    Some(s) => s + 10,
                    None => continue,
                }
            };
            items.push(PaletteItem {
                id: id.to_owned(),
                category: cat.to_owned(),
                title: title.to_owned(),
                subtitle: sub.to_owned(),
                score,
            });
        }

        let q_low = query.trim().to_ascii_lowercase();
        for thr in &self.threads {
            let hay = format!("{} {} {} {}", thr.title, thr.project, thr.branch, thr.model);
            let score = if query.trim().is_empty() {
                40
            } else if let Some(s) = fuzzy_score(query, &hay) {
                s
            } else if thr
                .timeline
                .iter()
                .any(|e| e.body.to_ascii_lowercase().contains(&q_low))
            {
                25
            } else {
                continue;
            };
            items.push(PaletteItem {
                id: format!("thread:{}", thr.id),
                category: "Session".to_owned(),
                title: thr.title.clone(),
                subtitle: format!("{} · {} · {}", thr.project, thr.branch, thr.status.label()),
                score,
            });
        }

        items.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.title.cmp(&b.title)));
        items
    }

    /// Command palette items enriched with all discovered skills (`skill:<id>` -> `/id`).
    #[must_use]
    pub fn palette_items_with_skills(
        &self,
        query: &str,
        skills: &[crate::harness::SkillCard],
    ) -> Vec<PaletteItem> {
        let mut items = self.palette_items(query);
        let trimmed = query.trim();
        let needle = trimmed.strip_prefix('/').unwrap_or(trimmed);
        for sk in skills.iter().filter(|s| s.enabled) {
            let hay = format!("/{} {} {}", sk.id, sk.origin_badge, sk.description);
            let score = if trimmed.is_empty() {
                15
            } else if let Some(s) = fuzzy_score(needle, &hay) {
                if trimmed.starts_with('/') { s + 40 } else { s }
            } else {
                continue;
            };
            let short_desc: String = sk.description.chars().take(44).collect();
            items.push(PaletteItem {
                id: format!("skill:{}", sk.id),
                category: "Skill".to_owned(),
                title: format!("/{}", sk.id),
                subtitle: format!("{} · {}", sk.origin_badge, short_desc),
                score,
            });
        }
        items.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.title.cmp(&b.title)));
        items
    }
}

/// Subsequence fuzzy matcher returning a deterministic relevance score (`None` if no match).
#[must_use]
pub fn fuzzy_score(query: &str, haystack: &str) -> Option<i32> {
    let q = query.trim().to_ascii_lowercase();
    if q.is_empty() {
        return Some(0);
    }
    let h = haystack.to_ascii_lowercase();
    if let Some(pos) = h.find(&q) {
        return Some(200 - (pos as i32).min(120) + (q.len() as i32 * 4));
    }

    let mut score = 0i32;
    let mut last_idx: Option<usize> = None;
    let mut h_iter = h.char_indices();
    for qc in q.chars() {
        let mut found = None;
        for (idx, hc) in h_iter.by_ref() {
            if hc == qc {
                found = Some(idx);
                break;
            }
        }
        let idx = found?;
        score += 10;
        if let Some(prev) = last_idx
            && idx == prev + 1
        {
            score += 8;
        }
        if idx == 0 {
            score += 12;
        }
        last_idx = Some(idx);
    }
    Some(score)
}
