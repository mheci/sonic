//! Inbox Sidebar V2 state machine (flat thread inbox, rich active cards, collapsible Settled
//! section, auto-settle after 3 days / PR merged, reversible unsettle, snooze presets, filters,
//! fuzzy search / `Ctrl+K` palette, and `j`/`k`/`/`/`N`/`S`/`U` keyboard navigation).

use chrono::{DateTime, Datelike, Duration, NaiveTime, TimeZone, Utc, Weekday};
use serde::{Deserialize, Serialize};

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
            Self::Strict => "bwrap:strict",
            Self::Standard => "bwrap:std",
            Self::Relaxed => "bwrap:relax",
            Self::Custom => "bwrap:custom",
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

/// Inbox filter pill options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InboxFilter {
    All,
    Active,
    NeedsMe,
    Failed,
    Settled,
    Starred,
}

impl InboxFilter {
    pub const ALL: [Self; 6] = [
        Self::All,
        Self::Active,
        Self::NeedsMe,
        Self::Failed,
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
            Self::Settled => "Settled",
            Self::Starred => "Starred",
        }
    }
}

/// Chronological OpenCode-style timeline entries inside a session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TimelineEntryKind {
    UserPrompt,
    AssistantReply,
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
}

/// Single entry in the center chronological session timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineEntry {
    pub id: String,
    pub timestamp: String,
    pub kind: TimelineEntryKind,
    pub body: String,
    pub collapsed: bool,
}

/// A flat Inbox Sidebar V2 thread card & its full session timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InboxThread {
    pub id: String,
    pub project: String,
    pub title: String,
    pub branch: String,
    pub worktree_path: String,
    pub status: ThreadStatus,
    pub pre_settle_status: ThreadStatus,
    pub model: String,
    pub sandbox: SandboxProfile,
    pub tokens_used: u64,
    pub token_budget: u64,
    pub cost_usd: f64,
    pub pr: PrBadge,
    pub next_action: String,
    pub starred: bool,
    pub updated_at: DateTime<Utc>,
    pub settled_at: Option<DateTime<Utc>>,
    pub settled_reason: Option<SettledReason>,
    pub snoozed_until: Option<DateTime<Utc>>,
    pub timeline: Vec<TimelineEntry>,
}

impl InboxThread {
    #[must_use]
    pub fn is_settled(&self) -> bool {
        self.status == ThreadStatus::Settled
    }

    #[must_use]
    pub fn token_ratio(&self) -> f32 {
        if self.token_budget == 0 {
            return 0.0;
        }
        (self.tokens_used as f32 / self.token_budget as f32).clamp(0.0, 1.0)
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

/// Full Inbox Sidebar V2 state container.
#[derive(Debug, Clone)]
pub struct InboxState {
    pub projects: Vec<String>,
    pub active_project: String,
    pub threads: Vec<InboxThread>,
    pub selected_id: String,
    pub filter: InboxFilter,
    pub search_query: String,
    pub settled_expanded: bool,
    pub now: DateTime<Utc>,
    next_seq: usize,
}

impl InboxState {
    /// Seeds a realistic local-first Sonic inbox demonstrating active cards, attention items,
    /// PR badges, auto-settled threads, and chronological OpenCode-style timelines.
    #[must_use]
    pub fn seeded(now: DateTime<Utc>) -> Self {
        let projects = vec![
            "All Projects".to_owned(),
            "sonic".to_owned(),
            "sonic-cuda".to_owned(),
            "nix-workstation".to_owned(),
        ];

        let threads = vec![
            InboxThread {
                id: "thr-linux-shell".to_owned(),
                project: "sonic".to_owned(),
                title: "Build native Linux Rune shell (opencode-desktop UX)".to_owned(),
                branch: "swarm/linux-rune".to_owned(),
                worktree_path: ".worktrees/linux-rune".to_owned(),
                status: ThreadStatus::Running,
                pre_settle_status: ThreadStatus::Running,
                model: "gemma-4-e4b-q4k · local".to_owned(),
                sandbox: SandboxProfile::Strict,
                tokens_used: 18_420,
                token_budget: 128_000,
                cost_usd: 0.0,
                pr: PrBadge::Open {
                    number: 142,
                    checks_ok: true,
                },
                next_action: "Verify headless layout & commit".to_owned(),
                starred: true,
                updated_at: now - Duration::minutes(4),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                timeline: vec![
                    TimelineEntry {
                        id: "tl-1".to_owned(),
                        timestamp: "06:13".to_owned(),
                        kind: TimelineEntryKind::UserPrompt,
                        body: "Implement sonic-linux with opencode-desktop obsidian surfaces, Inbox Sidebar V2, 15-agent swarm view, 18 LSPs + 30+ checkers, and Linux bwrap/seccomp sandbox. Strictly local-only.".to_owned(),
                        collapsed: false,
                    },
                    TimelineEntry {
                        id: "tl-2".to_owned(),
                        timestamp: "06:13".to_owned(),
                        kind: TimelineEntryKind::Reasoning {
                            duration_ms: 420,
                            summary: "Mapped 3-pane opencode-desktop spatial layout + Rune headless test harness".to_owned(),
                        },
                        body: "Canvas #0E0E10, sidebar #131316, cards #18181C, 1px #26262C hairlines, restrained #00D4FF Sonic focus cyan. Enforce loopback-only endpoints (127.0.0.1:11436 / 11435).".to_owned(),
                        collapsed: true,
                    },
                    TimelineEntry {
                        id: "tl-3".to_owned(),
                        timestamp: "06:14".to_owned(),
                        kind: TimelineEntryKind::ToolCall {
                            tool_name: "sandbox.bwrap_exec".to_owned(),
                            target: "cargo test -p sonic-linux".to_owned(),
                            exit_ok: true,
                            duration_ms: 1_840,
                        },
                        body: "namespaces=user,pid,mnt,net(lo) seccomp=strict cgroup=2GiB -> 0 warnings, all tests passed".to_owned(),
                        collapsed: true,
                    },
                    TimelineEntry {
                        id: "tl-4".to_owned(),
                        timestamp: "06:14".to_owned(),
                        kind: TimelineEntryKind::DiffSummary {
                            files_changed: 11,
                            insertions: 1_940,
                            deletions: 12,
                        },
                        body: "crates/sonic-linux/src/{theme,inbox,harness,daemon_client,state,lib,main}.rs + views/*".to_owned(),
                        collapsed: false,
                    },
                    TimelineEntry {
                        id: "tl-5".to_owned(),
                        timestamp: "06:15".to_owned(),
                        kind: TimelineEntryKind::DiagnosticEvent {
                            source: "rust-analyzer + cargo clippy".to_owned(),
                            errors: 0,
                            warnings: 0,
                        },
                        body: "0 errors, 0 warnings across crates/sonic-linux (--all-targets -D warnings).".to_owned(),
                        collapsed: false,
                    },
                    TimelineEntry {
                        id: "tl-6".to_owned(),
                        timestamp: "06:15".to_owned(),
                        kind: TimelineEntryKind::AssistantReply,
                        body: "Ready for interactive review. Local daemon bridge is pinned to 127.0.0.1:11436 (sonic-agentd) and 127.0.0.1:11435 (sonic-server). Use j/k to navigate inbox cards, / to filter, Ctrl+K for command palette, or toggle the right drawer to inspect Diff, PTY Terminal, Swarm, Diagnostics, Skills, and Sandbox audit entries.".to_owned(),
                        collapsed: false,
                    },
                ],
            },
            InboxThread {
                id: "thr-seccomp-audit".to_owned(),
                project: "sonic".to_owned(),
                title: "Review seccomp-bpf syscall allowlist for bwrap sessions".to_owned(),
                branch: "feat/linux-seccomp".to_owned(),
                worktree_path: ".worktrees/core-sandbox".to_owned(),
                status: ThreadStatus::NeedsMe,
                pre_settle_status: ThreadStatus::NeedsMe,
                model: "gemma-4-26b-a4b · local".to_owned(),
                sandbox: SandboxProfile::Strict,
                tokens_used: 31_100,
                token_budget: 128_000,
                cost_usd: 0.0,
                pr: PrBadge::Open {
                    number: 139,
                    checks_ok: true,
                },
                next_action: "Approve ptrace/io_uring deny rule".to_owned(),
                starred: false,
                updated_at: now - Duration::minutes(26),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                timeline: vec![
                    TimelineEntry {
                        id: "tl-s1".to_owned(),
                        timestamp: "05:49".to_owned(),
                        kind: TimelineEntryKind::UserPrompt,
                        body: "Audit Linux seccomp profile and verify hash-chained audit records stay tamper-evident.".to_owned(),
                        collapsed: false,
                    },
                    TimelineEntry {
                        id: "tl-s2".to_owned(),
                        timestamp: "05:51".to_owned(),
                        kind: TimelineEntryKind::AssistantReply,
                        body: "Waiting for approval to deny `ptrace`, `kexec_load`, and raw `io_uring_setup` in Strict profile while preserving `cargo test` and `git`.".to_owned(),
                        collapsed: false,
                    },
                ],
            },
            InboxThread {
                id: "thr-mtp-kernel".to_owned(),
                project: "sonic-cuda".to_owned(),
                title: "Fix FP8 KV dequantization warp divergence on sm_89".to_owned(),
                branch: "perf/sm89-fp8-kv".to_owned(),
                worktree_path: ".worktrees/cuda-fp8".to_owned(),
                status: ThreadStatus::Failed,
                pre_settle_status: ThreadStatus::Failed,
                model: "qwen3-coder-30b · local".to_owned(),
                sandbox: SandboxProfile::Standard,
                tokens_used: 64_900,
                token_budget: 128_000,
                cost_usd: 0.0,
                pr: PrBadge::Open {
                    number: 137,
                    checks_ok: false,
                },
                next_action: "Inspect clang-tidy + PTX register spill".to_owned(),
                starred: true,
                updated_at: now - Duration::hours(3),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                timeline: vec![
                    TimelineEntry {
                        id: "tl-m1".to_owned(),
                        timestamp: "03:12".to_owned(),
                        kind: TimelineEntryKind::ToolCall {
                            tool_name: "checker.run".to_owned(),
                            target: "clang-tidy engine/cuda/kv_fp8.cu".to_owned(),
                            exit_ok: false,
                            duration_ms: 910,
                        },
                        body: "warning: register count 96 exceeds 64-reg occupancy budget on sm_89".to_owned(),
                        collapsed: false,
                    },
                ],
            },
            InboxThread {
                id: "thr-nix-flake".to_owned(),
                project: "nix-workstation".to_owned(),
                title: "Wire NixOS programs.sonic + Wayland/Vulkan devShell".to_owned(),
                branch: "chore/nixos-flake".to_owned(),
                worktree_path: ".worktrees/packaging-ci".to_owned(),
                status: ThreadStatus::Completed,
                pre_settle_status: ThreadStatus::Completed,
                model: "gemma-4-e4b-q4k · local".to_owned(),
                sandbox: SandboxProfile::Relaxed,
                tokens_used: 12_300,
                token_budget: 64_000,
                cost_usd: 0.0,
                pr: PrBadge::Draft { number: 144 },
                next_action: "Run nix flake check".to_owned(),
                starred: false,
                updated_at: now - Duration::hours(6),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                timeline: vec![TimelineEntry {
                    id: "tl-n1".to_owned(),
                    timestamp: "00:10".to_owned(),
                    kind: TimelineEntryKind::AssistantReply,
                    body: "Added `packages.sonic-desktop` with libxkbcommon, wayland, and vulkan-loader runtime paths.".to_owned(),
                    collapsed: false,
                }],
            },
            InboxThread {
                id: "thr-pr-merged".to_owned(),
                project: "sonic".to_owned(),
                title: "Add 4-source local Model Catalog & SHA-256 downloader".to_owned(),
                branch: "feat/agentd-catalog".to_owned(),
                worktree_path: ".worktrees/agentd".to_owned(),
                status: ThreadStatus::Completed,
                pre_settle_status: ThreadStatus::Completed,
                model: "gemma-4-e4b-q4k · local".to_owned(),
                sandbox: SandboxProfile::Standard,
                tokens_used: 42_100,
                token_budget: 128_000,
                cost_usd: 0.0,
                pr: PrBadge::Merged { number: 128 },
                next_action: "Merged to main".to_owned(),
                starred: false,
                updated_at: now - Duration::hours(18),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                timeline: vec![TimelineEntry {
                    id: "tl-p1".to_owned(),
                    timestamp: "Yesterday".to_owned(),
                    kind: TimelineEntryKind::AssistantReply,
                    body: "PR #128 merged cleanly into main; auto-settled into archive.".to_owned(),
                    collapsed: false,
                }],
            },
            InboxThread {
                id: "thr-old-idle".to_owned(),
                project: "sonic-cuda".to_owned(),
                title: "Benchmark Iter 15 suffix hybrid speculation".to_owned(),
                branch: "perf/iter15-suffix".to_owned(),
                worktree_path: ".worktrees/iter15".to_owned(),
                status: ThreadStatus::Completed,
                pre_settle_status: ThreadStatus::Completed,
                model: "gemma-4-e4b-q4k · local".to_owned(),
                sandbox: SandboxProfile::Standard,
                tokens_used: 9_800,
                token_budget: 64_000,
                cost_usd: 0.0,
                pr: PrBadge::None,
                next_action: "Archived after 3d inactivity".to_owned(),
                starred: false,
                updated_at: now - Duration::days(5),
                settled_at: None,
                settled_reason: None,
                snoozed_until: None,
                timeline: vec![TimelineEntry {
                    id: "tl-o1".to_owned(),
                    timestamp: "5d ago".to_owned(),
                    kind: TimelineEntryKind::AssistantReply,
                    body: "Captured 485 tok/s hybrid decode numbers in docs/BENCHMARKS.md.".to_owned(),
                    collapsed: false,
                }],
            },
        ];

        let mut inbox = Self {
            projects,
            active_project: "All Projects".to_owned(),
            selected_id: "thr-linux-shell".to_owned(),
            threads,
            filter: InboxFilter::All,
            search_query: String::new(),
            settled_expanded: false,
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

    /// Creates a new active local session at the top of the inbox and selects it.
    pub fn create_new_session(&mut self, project: Option<&str>, model: &str) -> String {
        let seq = self.next_seq;
        self.next_seq += 1;
        let id = format!("thr-local-{seq}");
        let proj = project
            .filter(|p| *p != "All Projects")
            .unwrap_or("sonic")
            .to_owned();
        let now = Utc::now();
        self.now = now;
        let thread = InboxThread {
            id: id.clone(),
            project: proj,
            title: format!("New local session #{seq}"),
            branch: format!("sonic/session-{seq}"),
            worktree_path: format!(".worktrees/session-{seq}"),
            status: ThreadStatus::NeedsMe,
            pre_settle_status: ThreadStatus::NeedsMe,
            model: model.to_owned(),
            sandbox: SandboxProfile::Strict,
            tokens_used: 0,
            token_budget: 128_000,
            cost_usd: 0.0,
            pr: PrBadge::None,
            next_action: "Ready for prompt".to_owned(),
            starred: false,
            updated_at: now,
            settled_at: None,
            settled_reason: None,
            snoozed_until: None,
            timeline: vec![TimelineEntry {
                id: format!("tl-init-{seq}"),
                timestamp: now.format("%H:%M").to_string(),
                kind: TimelineEntryKind::AssistantReply,
                body: "Local session initialized inside isolated Linux bwrap sandbox. Type a prompt below or use `/` commands and `@` file mentions.".to_owned(),
                collapsed: false,
            }],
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

    /// Returns matching active (non-settled) and settled thread indices according to active
    /// project, filter pill, and fuzzy search query.
    #[must_use]
    pub fn visible_split(&self) -> (Vec<&InboxThread>, Vec<&InboxThread>) {
        let query = self.search_query.trim();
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
                        | ThreadStatus::Snoozed
                ),
                InboxFilter::NeedsMe => thr.status == ThreadStatus::NeedsMe,
                InboxFilter::Failed => thr.status == ThreadStatus::Failed,
                InboxFilter::Settled => thr.status == ThreadStatus::Settled,
                InboxFilter::Starred => thr.starred,
            };
            if !filter_ok {
                return false;
            }
            if query.is_empty() {
                return true;
            }
            let hay = format!(
                "{} {} {} {} {}",
                thr.title, thr.project, thr.branch, thr.model, thr.next_action
            );
            fuzzy_score(query, &hay).is_some()
        };

        let mut active = Vec::new();
        let mut settled = Vec::new();
        for thr in self.threads.iter().filter(matches) {
            if thr.is_settled() {
                settled.push(thr);
            } else {
                active.push(thr);
            }
        }
        (active, settled)
    }

    /// Flat ordered list of visible thread IDs for `j`/`k` keyboard navigation.
    #[must_use]
    pub fn visible_ids(&self) -> Vec<String> {
        let (active, settled) = self.visible_split();
        let mut ids: Vec<String> = active.into_iter().map(|t| t.id.clone()).collect();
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
                "SKILL.md & skills.sh trust",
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
                "bwrap / seccomp / cgroups / audit",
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
                "127.0.0.1 daemon & theme",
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

        for thr in &self.threads {
            let hay = format!("{} {} {}", thr.title, thr.project, thr.branch);
            let score = if query.trim().is_empty() {
                40
            } else {
                match fuzzy_score(query, &hay) {
                    Some(s) => s,
                    None => continue,
                }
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
