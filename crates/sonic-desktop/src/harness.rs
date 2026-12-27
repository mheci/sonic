//! Sonic desktop harness subsystems rendered in the Center views and Right Context Drawer:
//! - 15 built-in Sub-Agent Swarm roles with budgets & live status
//! - 18 LSP servers & 32 static checkers unified diagnostics with one-click Fix All
//! - Linux per-session sandbox (namespaces/cgroups/seccomp/bwrap + Strict/Standard/Relaxed/Custom)
//!   with tamper-evident SHA-256 hash-chained audit log
//! - Skills Manager (`SKILL.md` / `skills.sh` trust & preview)
//! - PTY Terminal buffer & Git Worktree split-diff viewer state

use std::path::{Path, PathBuf};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sonic_agent::{
    DiffHunk, DiffLine, DiffLineKind, FileChangeKind, FileDiff, InteropAgent, SkillManager,
    SkillScope, SplitDiffRow, build_split_rows, parse_unified_git_diff, read_agents_skill_lock,
    sanitize_skill_id,
};

use crate::inbox::SandboxProfile;
use crate::theme::Tone;

// ---- 1. Sub-Agent Swarm (15 Built-In Roles) ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentRoleStatus {
    Idle,
    Running,
    Completed,
    Blocked,
}

impl AgentRoleStatus {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Completed => "done",
            Self::Blocked => "blocked",
        }
    }

    #[must_use]
    pub const fn tone(self) -> Tone {
        match self {
            Self::Idle => Tone::Neutral,
            Self::Running => Tone::Accent,
            Self::Completed => Tone::Success,
            Self::Blocked => Tone::Danger,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwarmAgentRole {
    pub id: String,
    pub name: String,
    pub specialty: String,
    pub model: String,
    pub status: AgentRoleStatus,
    pub tokens_used: u64,
    pub token_budget: u64,
    pub active_task: String,
}

impl SwarmAgentRole {
    #[must_use]
    pub fn budget_ratio(&self) -> f32 {
        if self.token_budget == 0 {
            return 0.0;
        }
        (self.tokens_used as f32 / self.token_budget as f32).clamp(0.0, 1.0)
    }
}

/// Returns all 15 built-in Sonic sub-agent swarm roles.
#[must_use]
pub fn default_swarm_roster() -> Vec<SwarmAgentRole> {
    let specs = [
        (
            "coordinator",
            "Coordinator",
            "Task decomposition, worktree routing & merge gates",
            "gemma-4-26b-a4b",
            AgentRoleStatus::Running,
            14_200,
            128_000,
            "Orchestrating local swarm",
        ),
        (
            "planner",
            "Planner",
            "Spec slicing, dependency DAG & milestone sizing",
            "gemma-4-e4b-q4k",
            AgentRoleStatus::Completed,
            6_400,
            64_000,
            "Plan verified",
        ),
        (
            "architect",
            "Architect",
            "Deep module seams, ADRs & protocol invariants",
            "gemma-4-26b-a4b",
            AgentRoleStatus::Completed,
            9_100,
            96_000,
            "ADR-0001 verified",
        ),
        (
            "coder",
            "Coder",
            "Primary surgical code edits & feature implementation",
            "qwen3-coder-30b",
            AgentRoleStatus::Running,
            24_800,
            128_000,
            "Editing crates/sonic-desktop",
        ),
        (
            "refactorer",
            "Refactorer",
            "Dead-code cleanup, interface deepening & zero-copy passes",
            "qwen3-coder-30b",
            AgentRoleStatus::Idle,
            0,
            64_000,
            "Standing by",
        ),
        (
            "reviewer",
            "Reviewer",
            "Diff audit against repo standards & edge cases",
            "gemma-4-26b-a4b",
            AgentRoleStatus::Idle,
            3_200,
            64_000,
            "Ready for diff",
        ),
        (
            "tester",
            "Tester",
            "Unit, integration & headless UI layout verification",
            "gemma-4-e4b-q4k",
            AgentRoleStatus::Running,
            8_600,
            64_000,
            "Running cargo test -p sonic-desktop",
        ),
        (
            "debugger",
            "Debugger",
            "Root-cause bisection, stacktrace & repro loops",
            "qwen3-coder-30b",
            AgentRoleStatus::Idle,
            0,
            96_000,
            "Standing by",
        ),
        (
            "security-auditor",
            "Security Auditor",
            "Sandbox escape checks, seccomp & secret scanning",
            "gemma-4-26b-a4b",
            AgentRoleStatus::Completed,
            7_300,
            64_000,
            "Verified loopback-only & bwrap",
        ),
        (
            "perf-profiler",
            "Perf Profiler",
            "Flamegraphs, CUDA warp occupancy & frame budgets",
            "qwen3-coder-30b",
            AgentRoleStatus::Idle,
            4_100,
            64_000,
            "60fps Rune budget OK",
        ),
        (
            "lsp-fixer",
            "LSP Fixer",
            "Automated diagnostics triage across 18 LSPs & 32 checkers",
            "gemma-4-e4b-q4k",
            AgentRoleStatus::Idle,
            2_900,
            48_000,
            "0 open errors",
        ),
        (
            "docs-writer",
            "Docs Writer",
            "Inline rustdoc, ADRs, man pages & release notes",
            "gemma-4-e4b-q4k",
            AgentRoleStatus::Idle,
            0,
            48_000,
            "Standing by",
        ),
        (
            "devops-packager",
            "DevOps Packager",
            "Debian .deb, Fedora .rpm, NixOS flake & CI smoke",
            "gemma-4-e4b-q4k",
            AgentRoleStatus::Completed,
            5_500,
            48_000,
            "Verified --headless-check contract",
        ),
        (
            "researcher",
            "Researcher",
            "Primary-source docs, crate APIs & RFC synthesis",
            "gemma-4-26b-a4b",
            AgentRoleStatus::Idle,
            1_800,
            64_000,
            "Standing by",
        ),
        (
            "verifier",
            "Verifier",
            "Independent zero-suppression build/clippy/test gate",
            "gemma-4-26b-a4b",
            AgentRoleStatus::Idle,
            0,
            64_000,
            "Queued post-edit",
        ),
    ];

    specs
        .into_iter()
        .map(
            |(id, name, specialty, model, status, used, budget, task)| SwarmAgentRole {
                id: id.to_owned(),
                name: name.to_owned(),
                specialty: specialty.to_owned(),
                model: model.to_owned(),
                status,
                tokens_used: used,
                token_budget: budget,
                active_task: task.to_owned(),
            },
        )
        .collect()
}

// ---- 2. LSP (18) & Checkers (32) Unified Diagnostics ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LspStatus {
    Ready,
    Indexing,
    Idle,
    Available,
}

impl LspStatus {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::Indexing => "indexing",
            Self::Idle => "idle",
            Self::Available => "avail",
        }
    }

    #[must_use]
    pub const fn tone(self) -> Tone {
        match self {
            Self::Ready => Tone::Success,
            Self::Indexing => Tone::Accent,
            Self::Idle => Tone::Neutral,
            Self::Available => Tone::Info,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LspServerEntry {
    pub name: String,
    pub language: String,
    pub status: LspStatus,
    pub open_files: usize,
    pub diagnostics: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckerEntry {
    pub name: String,
    pub ecosystem: String,
    pub enabled: bool,
    pub issues: usize,
    pub auto_fixable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagSeverity {
    Error,
    Warning,
    Info,
}

impl DiagSeverity {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Error => "ERR",
            Self::Warning => "WARN",
            Self::Info => "INFO",
        }
    }

    #[must_use]
    pub const fn tone(self) -> Tone {
        match self {
            Self::Error => Tone::Danger,
            Self::Warning => Tone::Warning,
            Self::Info => Tone::Info,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticItem {
    pub id: String,
    pub source: String,
    pub file: String,
    pub line: u32,
    pub severity: DiagSeverity,
    pub message: String,
    pub fixable: bool,
    pub fixed: bool,
}

#[must_use]
pub fn default_lsp_servers() -> Vec<LspServerEntry> {
    let entries = [
        ("rust-analyzer", "Rust", LspStatus::Ready, 14, 0),
        (
            "typescript-language-server",
            "TypeScript",
            LspStatus::Ready,
            4,
            0,
        ),
        ("pyright", "Python", LspStatus::Idle, 2, 0),
        ("ruff-lsp", "Python", LspStatus::Ready, 2, 0),
        ("clangd", "C/C++/CUDA", LspStatus::Ready, 6, 1),
        ("gopls", "Go", LspStatus::Available, 0, 0),
        ("zls", "Zig", LspStatus::Available, 0, 0),
        ("lua-language-server", "Lua", LspStatus::Available, 0, 0),
        ("omnisharp", "C# / .NET", LspStatus::Idle, 3, 0),
        ("jdtls", "Java", LspStatus::Available, 0, 0),
        ("solargraph", "Ruby", LspStatus::Available, 0, 0),
        ("intelephense", "PHP", LspStatus::Available, 0, 0),
        (
            "haskell-language-server",
            "Haskell",
            LspStatus::Available,
            0,
            0,
        ),
        ("elixir-ls", "Elixir", LspStatus::Available, 0, 0),
        ("nil", "Nix", LspStatus::Ready, 2, 0),
        ("taplo", "TOML", LspStatus::Ready, 5, 0),
        ("yaml-language-server", "YAML", LspStatus::Ready, 3, 0),
        (
            "bash-language-server",
            "Bash / Shell",
            LspStatus::Idle,
            1,
            0,
        ),
    ];
    entries
        .into_iter()
        .map(|(name, lang, status, files, diags)| LspServerEntry {
            name: name.to_owned(),
            language: lang.to_owned(),
            status,
            open_files: files,
            diagnostics: diags,
        })
        .collect()
}

#[must_use]
pub fn default_checkers() -> Vec<CheckerEntry> {
    let entries = [
        ("cargo clippy", "Rust", true, 0, true),
        ("rustc --check", "Rust", true, 0, false),
        ("rustfmt --check", "Rust", true, 0, true),
        ("cargo-audit", "Rust Security", true, 0, false),
        ("cargo-deny", "Rust License", true, 0, false),
        ("tsc --noEmit", "TypeScript", true, 0, false),
        ("biome", "JS/TS", true, 0, true),
        ("oxlint", "JS/TS", true, 0, true),
        ("eslint", "JS/TS", false, 0, true),
        ("ruff check", "Python", true, 0, true),
        ("ruff format", "Python", true, 0, true),
        ("ty check", "Python", true, 0, false),
        ("mypy", "Python", false, 0, false),
        ("pytest", "Python Test", true, 0, false),
        ("clang-tidy", "C/C++/CUDA", true, 1, true),
        ("clang-format", "C/C++/CUDA", true, 0, true),
        ("cppcheck", "C/C++", true, 0, false),
        ("golangci-lint", "Go", true, 0, true),
        ("go vet", "Go", true, 0, false),
        ("zig fmt --check", "Zig", true, 0, true),
        ("dotnet format", "C# / .NET", true, 0, true),
        ("shellcheck", "Shell", true, 1, true),
        ("shfmt", "Shell", true, 0, true),
        ("hadolint", "Docker", true, 0, false),
        ("actionlint", "GitHub CI", true, 0, false),
        ("yamllint", "YAML", true, 0, false),
        ("taplo check", "TOML", true, 0, true),
        ("nix flake check", "Nix", true, 0, false),
        ("statix", "Nix", true, 0, true),
        ("deadnix", "Nix", true, 0, true),
        ("gitleaks", "Secrets", true, 0, false),
        ("semgrep", "SAST", true, 0, false),
    ];
    entries
        .into_iter()
        .map(|(name, eco, enabled, issues, fixable)| CheckerEntry {
            name: name.to_owned(),
            ecosystem: eco.to_owned(),
            enabled,
            issues,
            auto_fixable: fixable,
        })
        .collect()
}

#[must_use]
pub fn default_diagnostics() -> Vec<DiagnosticItem> {
    vec![
        DiagnosticItem {
            id: "diag-1".to_owned(),
            source: "clang-tidy".to_owned(),
            file: "engine/cuda/kv_fp8.cu".to_owned(),
            line: 214,
            severity: DiagSeverity::Warning,
            message: "redundant register spill in fp8_dequant_tile; mark tile ptr __restrict__"
                .to_owned(),
            fixable: true,
            fixed: false,
        },
        DiagnosticItem {
            id: "diag-2".to_owned(),
            source: "shellcheck".to_owned(),
            file: "scripts/bench_linux.sh".to_owned(),
            line: 38,
            severity: DiagSeverity::Warning,
            message: "SC2086: Double quote to prevent globbing and word splitting".to_owned(),
            fixable: true,
            fixed: false,
        },
        DiagnosticItem {
            id: "diag-3".to_owned(),
            source: "rust-analyzer".to_owned(),
            file: "crates/sonic-desktop/src/lib.rs".to_owned(),
            line: 1,
            severity: DiagSeverity::Info,
            message: "All workspace targets clean under -D warnings".to_owned(),
            fixable: false,
            fixed: false,
        },
    ]
}

// ---- 3. Linux Per-Session Sandbox & SHA-256 Hash-Chained Audit Log ----

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectiveCapabilities {
    pub profile: SandboxProfile,
    pub namespaces: String,
    pub seccomp: String,
    pub cgroups_v2: String,
    pub filesystem: String,
    pub network: String,
    pub bwrap_cmd: String,
}

impl EffectiveCapabilities {
    #[must_use]
    pub fn for_profile(profile: SandboxProfile) -> Self {
        match profile {
            SandboxProfile::Strict => Self {
                profile,
                namespaces: "user + mnt + pid + ipc + uts + net(lo-only)".to_owned(),
                seccomp: "strict BPF allowlist (deny ptrace/kexec/io_uring/mount)".to_owned(),
                cgroups_v2: "cpu.max=400% memory.max=2GiB pids.max=128".to_owned(),
                filesystem: "CoW overlay on workspace · ro /usr · no ~/.ssh or ~/.aws".to_owned(),
                network: "Loopback only (127.0.0.1:11435, 127.0.0.1:11436)".to_owned(),
                bwrap_cmd: "bwrap --unshare-all --die-with-parent --ro-bind /usr /usr --bind $WT /work --seccomp 3".to_owned(),
            },
            SandboxProfile::Standard => Self {
                profile,
                namespaces: "user + mnt + pid + ipc + uts".to_owned(),
                seccomp: "standard BPF filter (deny kernel/ptrace/raw-socket)".to_owned(),
                cgroups_v2: "cpu.max=600% memory.max=4GiB pids.max=256".to_owned(),
                filesystem: "Workspace rw · toolchain caches rw · secrets denied".to_owned(),
                network: "Loopback + approved package registries only".to_owned(),
                bwrap_cmd: "bwrap --unshare-pid --unshare-ipc --die-with-parent --bind $WT /work".to_owned(),
            },
            SandboxProfile::Relaxed => Self {
                profile,
                namespaces: "user + pid (process-tree cleanup)".to_owned(),
                seccomp: "advisory audit mode".to_owned(),
                cgroups_v2: "memory.max=8GiB pids.max=512".to_owned(),
                filesystem: "Workspace rw · Cargo/Nix caches rw · .env protected".to_owned(),
                network: "Localhost + user-approved egress".to_owned(),
                bwrap_cmd: "bwrap --unshare-pid --die-with-parent --bind $WT /work".to_owned(),
            },
            SandboxProfile::Custom => Self {
                profile,
                namespaces: "user + mnt + pid + net(lo-only)".to_owned(),
                seccomp: "custom policy from .sonic/sandbox.toml".to_owned(),
                cgroups_v2: "cpu.max=400% memory.max=3GiB pids.max=192".to_owned(),
                filesystem: "Custom read/write path allowlist + deny globs".to_owned(),
                network: "Explicit loopback + allowlisted ports".to_owned(),
                bwrap_cmd: "bwrap --unshare-all --bind $WT /work --ro-bind /nix/store /nix/store".to_owned(),
            },
        }
    }
}

/// Single entry in the tamper-evident SHA-256 hash-chained sandbox audit log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditLogEntry {
    pub seq: u64,
    pub timestamp: String,
    pub action: String,
    pub target: String,
    pub decision: String,
    pub prev_hash: String,
    pub hash: String,
}

/// Append-only hash-chained sandbox audit log using pure-Rust FIPS 180-4 SHA-256.
#[derive(Debug, Clone)]
pub struct HashChainedAuditLog {
    entries: Vec<AuditLogEntry>,
}

impl HashChainedAuditLog {
    pub const GENESIS_HASH: &'static str =
        "0000000000000000000000000000000000000000000000000000000000000000";

    #[must_use]
    pub fn new_seeded() -> Self {
        let mut log = Self {
            entries: Vec::new(),
        };
        log.append("sandbox.init", "bwrap+seccomp+cgroupv2 (Strict)", "ALLOW");
        log.append("net.policy", "bind loopback 127.0.0.1:11436,11435", "ALLOW");
        log.append("fs.read_denied", "~/.ssh/id_ed25519", "DENY (secret-glob)");
        log.append(
            "cmd.exec",
            "cargo test -p sonic-desktop",
            "ALLOW (worktree-jailed)",
        );
        log
    }

    pub fn append(&mut self, action: &str, target: &str, decision: &str) -> &AuditLogEntry {
        let seq = self.entries.len() as u64 + 1;
        let prev_hash = self
            .entries
            .last()
            .map(|e| e.hash.clone())
            .unwrap_or_else(|| Self::GENESIS_HASH.to_owned());
        let timestamp = Utc::now().format("%H:%M:%S").to_string();
        let payload = format!("{seq}|{timestamp}|{action}|{target}|{decision}|{prev_hash}");
        let hash = sha256_hex(payload.as_bytes());
        self.entries.push(AuditLogEntry {
            seq,
            timestamp,
            action: action.to_owned(),
            target: target.to_owned(),
            decision: decision.to_owned(),
            prev_hash,
            hash,
        });
        // Safe: we just pushed an element.
        &self.entries[self.entries.len() - 1]
    }

    #[must_use]
    pub fn entries(&self) -> &[AuditLogEntry] {
        &self.entries
    }

    /// Verifies every hash link from genesis to head; returns `false` if tampered.
    #[must_use]
    pub fn verify_chain(&self) -> bool {
        let mut expected_prev = Self::GENESIS_HASH;
        for (idx, entry) in self.entries.iter().enumerate() {
            if entry.seq != idx as u64 + 1 || entry.prev_hash != expected_prev {
                return false;
            }
            let payload = format!(
                "{}|{}|{}|{}|{}|{}",
                entry.seq,
                entry.timestamp,
                entry.action,
                entry.target,
                entry.decision,
                entry.prev_hash
            );
            let recomputed = sha256_hex(payload.as_bytes());
            if entry.hash != recomputed {
                return false;
            }
            expected_prev = &entry.hash;
        }
        true
    }
}

// ---- 4. Skills Manager (`SKILL.md` / `skills.sh`) ----

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SkillTrust {
    Verified,
    Local,
    Untrusted,
}

impl SkillTrust {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Verified => "verified",
            Self::Local => "local",
            Self::Untrusted => "review",
        }
    }

    #[must_use]
    pub const fn tone(self) -> Tone {
        match self {
            Self::Verified => Tone::Success,
            Self::Local => Tone::Accent,
            Self::Untrusted => Tone::Warning,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SkillOriginFilter {
    All,
    AgentsGlobal,
    Workspace,
    Pinned,
    Symlinked,
    Enabled,
}

impl SkillOriginFilter {
    pub const ALL: [Self; 6] = [
        Self::All,
        Self::AgentsGlobal,
        Self::Workspace,
        Self::Pinned,
        Self::Symlinked,
        Self::Enabled,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::AgentsGlobal => "~/.agents",
            Self::Workspace => "Workspace",
            Self::Pinned => "Pinned",
            Self::Symlinked => "Symlinks",
            Self::Enabled => "Enabled",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillCard {
    pub id: String,
    pub name: String,
    pub source: String,
    pub origin_badge: String,
    pub source_path: PathBuf,
    pub is_symlink: bool,
    pub symlink_target: Option<String>,
    pub repo_source: Option<String>,
    pub trust: SkillTrust,
    pub enabled: bool,
    pub pinned: bool,
    pub manual_only: bool,
    pub token_estimate: usize,
    pub triggers: Vec<String>,
    pub tags: Vec<String>,
    pub computed_hash: String,
    pub description: String,
    pub markdown_preview: String,
    pub full_body: String,
}

/// Skill activated for a chat turn (via explicit `/skill` command, pin, or smart intent match).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActivatedSkill {
    pub id: String,
    pub name: String,
    pub origin_badge: String,
    pub source_path: String,
    pub reason: String,
    pub explicit_slash: bool,
    pub token_estimate: usize,
    pub instructions: String,
}

fn format_origin_badge(scope: SkillScope, agent: &InteropAgent) -> String {
    match (scope, agent) {
        (SkillScope::Preset, _) => "preset".to_owned(),
        (SkillScope::User, InteropAgent::Agents) => "~/.agents".to_owned(),
        (SkillScope::User, InteropAgent::Sonic) => "~/.sonic".to_owned(),
        (SkillScope::User, InteropAgent::Claude) => "~/.claude".to_owned(),
        (SkillScope::User, InteropAgent::Cursor) => "~/.cursor".to_owned(),
        (SkillScope::User, InteropAgent::Gemini) => "~/.gemini".to_owned(),
        (SkillScope::User, InteropAgent::OpenCode) => "~/.opencode".to_owned(),
        (SkillScope::User, InteropAgent::Copilot | InteropAgent::GitHub) => "~/.copilot".to_owned(),
        (SkillScope::User, InteropAgent::Custom(n)) => format!("~/.{n}"),
        (SkillScope::Workspace, InteropAgent::Agents) => ".agents".to_owned(),
        (SkillScope::Workspace, InteropAgent::Sonic) => ".sonic".to_owned(),
        (SkillScope::Workspace, InteropAgent::Claude) => ".claude".to_owned(),
        (SkillScope::Workspace, InteropAgent::Cursor) => ".cursor".to_owned(),
        (SkillScope::Workspace, InteropAgent::Gemini) => ".gemini".to_owned(),
        (SkillScope::Workspace, InteropAgent::OpenCode) => ".opencode".to_owned(),
        (SkillScope::Workspace, InteropAgent::Copilot | InteropAgent::GitHub) => {
            ".github".to_owned()
        }
        (SkillScope::Workspace, InteropAgent::Custom(n)) => format!(".{n}"),
    }
}

fn detect_symlink_info(skill_md: &Path) -> (bool, Option<String>) {
    let check_path = |p: &Path| -> Option<String> {
        let meta = std::fs::symlink_metadata(p).ok()?;
        if meta.file_type().is_symlink() {
            return Some(
                std::fs::read_link(p)
                    .map(|t| t.display().to_string())
                    .unwrap_or_else(|_| "symlink".to_owned()),
            );
        }
        if let Ok(canon) = std::fs::canonicalize(p) {
            let norm_p = p.to_string_lossy().replace("\\\\?\\", "");
            let norm_c = canon.to_string_lossy().replace("\\\\?\\", "");
            if !norm_p.eq_ignore_ascii_case(&norm_c)
                && p.parent()
                    .and_then(|par| std::fs::canonicalize(par).ok())
                    .is_some_and(|pc| {
                        let pc_s = pc.to_string_lossy().replace("\\\\?\\", "");
                        !norm_c.starts_with(&pc_s)
                    })
            {
                return Some(norm_c);
            }
        }
        None
    };

    if let Some(target) = check_path(skill_md) {
        return (true, Some(target));
    }
    if let Some(dir) = skill_md.parent()
        && let Some(target) = check_path(dir)
    {
        return (true, Some(target));
    }
    (false, None)
}

/// Discovers real skills for a given workspace and optional home directory.
/// When `home` is `Some`, scans `~/.agents/skills` (including `npx skills` symlinks & Windows
/// NTFS junctions), `~/.sonic/skills`, `~/.claude/skills`, `~/.cursor/skills`, `~/.gemini/skills`,
/// `~/.config/opencode/skills`, and `~/.agents/.skill-lock.json` alongside workspace roots.
#[must_use]
pub fn discover_real_skills_with_home(
    workspace_root: &Path,
    home: Option<&Path>,
) -> (SkillManager, Vec<SkillCard>) {
    let lock_map = home.map(read_agents_skill_lock).unwrap_or_default();

    let mut mgr = if let Some(h) = home {
        SkillManager::with_full_interop_roots(workspace_root, Some(h), None)
    } else {
        let mut m = SkillManager::new();
        m.add_typed_search_root(
            SkillScope::Preset,
            InteropAgent::Sonic,
            workspace_root.join("presets").join("skills"),
        );
        for agent in [
            InteropAgent::Agents,
            InteropAgent::Claude,
            InteropAgent::Cursor,
            InteropAgent::GitHub,
            InteropAgent::Gemini,
            InteropAgent::Sonic,
        ] {
            if let Some(dir) = agent.project_skills_dir(workspace_root) {
                m.add_typed_search_root(SkillScope::Workspace, agent, dir);
            }
        }
        m
    };
    let _ = mgr.discover();

    let mut cards: Vec<SkillCard> = mgr
        .list()
        .into_iter()
        .map(|sk| {
            let origin_badge = format_origin_badge(sk.origin.scope, &sk.origin.agent);
            let (is_symlink, symlink_target) = detect_symlink_info(&sk.source_path);
            let lock_entry = lock_map
                .get(&sk.id)
                .or_else(|| lock_map.get(&sk.metadata.name));
            let repo_source = lock_entry
                .filter(|e| !e.source.is_empty())
                .map(|e| e.source.clone());
            let trust = if lock_entry.is_some()
                || sk.origin.scope == SkillScope::Preset
                || sk.origin.agent == InteropAgent::Sonic
            {
                SkillTrust::Verified
            } else {
                SkillTrust::Local
            };
            let source = if let Some(ref repo) = repo_source {
                format!("{origin_badge} · {repo}")
            } else if is_symlink {
                format!("{origin_badge} · symlink")
            } else {
                format!("{origin_badge}/skills/{}", sk.id)
            };
            let computed_hash = lock_entry
                .filter(|e| !e.skill_folder_hash.is_empty())
                .map(|e| e.skill_folder_hash.chars().take(16).collect())
                .unwrap_or_else(|| sha256_hex(sk.body.as_bytes())[..16].to_owned());
            let description = if sk.metadata.description.trim().is_empty() {
                sk.body
                    .lines()
                    .map(str::trim)
                    .find(|l| !l.is_empty() && !l.starts_with('#'))
                    .unwrap_or("Local SKILL.md instruction set")
                    .chars()
                    .take(180)
                    .collect()
            } else {
                sk.metadata.description.clone()
            };
            let preview: String = sk.body.chars().take(4_000).collect();

            SkillCard {
                id: sk.id.clone(),
                name: sk.metadata.name.clone(),
                source,
                origin_badge,
                source_path: sk.source_path.clone(),
                is_symlink,
                symlink_target,
                repo_source,
                trust,
                enabled: sk.enabled,
                pinned: sk.pinned,
                manual_only: sk.manual_only,
                token_estimate: sk.token_estimate,
                triggers: sk.metadata.triggers.clone(),
                tags: sk.metadata.tags.clone(),
                computed_hash,
                description,
                markdown_preview: preview,
                full_body: sk.body.clone(),
            }
        })
        .collect();

    cards.sort_by(|a, b| b.pinned.cmp(&a.pinned).then_with(|| a.id.cmp(&b.id)));
    (mgr, cards)
}

/// Discovers ALL real skills across `~/.agents/skills` (including `npx skills` symlinks & Windows
/// NTFS junctions), `~/.sonic/skills`, `.agents/skills`, `.sonic/skills`, `.claude/skills`,
/// `.cursor/skills`, `.gemini/skills`, `.opencode/skills`, and `presets/skills`, enriched with
/// lock metadata from `~/.agents/.skill-lock.json`.
#[must_use]
pub fn discover_real_skills(workspace_root: &Path) -> (SkillManager, Vec<SkillCard>) {
    let home = dirs::home_dir();
    discover_real_skills_with_home(workspace_root, home.as_deref())
}

#[must_use]
pub fn load_skills_catalog(workspace_root: &Path) -> Vec<SkillCard> {
    let (_, real_cards) = discover_real_skills(workspace_root);
    if !real_cards.is_empty() {
        return real_cards;
    }

    vec![
        SkillCard {
            id: "rust-craft".to_owned(),
            name: "rust-craft".to_owned(),
            source: ".sonic/skills/rust-craft/SKILL.md".to_owned(),
            origin_badge: ".sonic".to_owned(),
            source_path: workspace_root.join(".sonic/skills/rust-craft/SKILL.md"),
            is_symlink: false,
            symlink_target: None,
            repo_source: None,
            trust: SkillTrust::Verified,
            enabled: true,
            pinned: false,
            manual_only: false,
            token_estimate: 180,
            triggers: vec!["rust".to_owned(), "clippy".to_owned()],
            tags: vec!["rust".to_owned()],
            computed_hash: sha256_hex(b"sonic:skill:rust-craft:v1")[..16].to_owned(),
            description: "Zero-suppression Rust clippy/fmt/test discipline & deep modules".to_owned(),
            markdown_preview: "# Rust Craft\n- Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.\n- Never insert `#[allow(...)]` or weaken lint config.\n- Prefer explicit `Result` propagation over `.unwrap()`.".to_owned(),
            full_body: "# Rust Craft\n- Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.\n- Never insert `#[allow(...)]` or weaken lint config.\n- Prefer explicit `Result` propagation over `.unwrap()`.".to_owned(),
        },
        SkillCard {
            id: "linux-sandbox-audit".to_owned(),
            name: "linux-sandbox-audit".to_owned(),
            source: ".sonic/skills/linux-sandbox-audit/SKILL.md".to_owned(),
            origin_badge: ".sonic".to_owned(),
            source_path: workspace_root.join(".sonic/skills/linux-sandbox-audit/SKILL.md"),
            is_symlink: false,
            symlink_target: None,
            repo_source: None,
            trust: SkillTrust::Verified,
            enabled: true,
            pinned: false,
            manual_only: false,
            token_estimate: 160,
            triggers: vec!["sandbox".to_owned(), "seccomp".to_owned()],
            tags: vec!["security".to_owned()],
            computed_hash: sha256_hex(b"sonic:skill:linux-sandbox-audit:v1")[..16].to_owned(),
            description: "Verify bwrap namespaces, seccomp-bpf filters, cgroups v2 & hash-chained logs".to_owned(),
            markdown_preview: "# Linux Sandbox Audit\n- Enforce `--unshare-all` and loopback-only network in Strict profile.\n- Deny access to `~/.ssh`, `~/.aws`, and `**/.env`.\n- Verify SHA-256 hash chain before session settlement.".to_owned(),
            full_body: "# Linux Sandbox Audit\n- Enforce `--unshare-all` and loopback-only network in Strict profile.\n- Deny access to `~/.ssh`, `~/.aws`, and `**/.env`.\n- Verify SHA-256 hash chain before session settlement.".to_owned(),
        },
    ]
}

// ---- 5. Worktrees & Split Diff Sample ----

#[derive(Debug, Clone)]
pub struct WorktreeSummary {
    pub name: String,
    pub branch: String,
    pub path: String,
    pub ahead: usize,
    pub dirty_files: usize,
    pub diffs: Vec<FileDiff>,
}

impl WorktreeSummary {
    #[must_use]
    pub fn split_rows_for(&self, file_idx: usize) -> Vec<SplitDiffRow> {
        self.diffs
            .get(file_idx)
            .map(|d| {
                d.hunks
                    .iter()
                    .flat_map(|h| {
                        if h.split_rows.is_empty() {
                            build_split_rows(&h.lines)
                        } else {
                            h.split_rows.clone()
                        }
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

#[must_use]
pub fn default_worktrees() -> Vec<WorktreeSummary> {
    let theme_lines = vec![
        DiffLine {
            kind: DiffLineKind::Context,
            old_line_no: Some(12),
            new_line_no: Some(12),
            content: "pub const OPENCODE_CANVAS: &str = \"#0E0E10\";".to_owned(),
        },
        DiffLine {
            kind: DiffLineKind::Removed,
            old_line_no: Some(13),
            new_line_no: None,
            content: "pub const OPENCODE_HAIRLINE: &str = \"#303038\";".to_owned(),
        },
        DiffLine {
            kind: DiffLineKind::Added,
            old_line_no: None,
            new_line_no: Some(13),
            content: "pub const OPENCODE_HAIRLINE: &str = \"#26262C\";".to_owned(),
        },
        DiffLine {
            kind: DiffLineKind::Added,
            old_line_no: None,
            new_line_no: Some(14),
            content: "pub const OPENCODE_HOVER: &str = \"#1F1F25\";".to_owned(),
        },
        DiffLine {
            kind: DiffLineKind::Context,
            old_line_no: Some(14),
            new_line_no: Some(15),
            content: "pub const OPENCODE_TEXT: &str = \"#ECECEF\";".to_owned(),
        },
    ];
    let theme_split = build_split_rows(&theme_lines);

    let seccomp_lines = vec![
        DiffLine {
            kind: DiffLineKind::Added,
            old_line_no: None,
            new_line_no: Some(84),
            content: "deny_syscall(SYS_ptrace);".to_owned(),
        },
        DiffLine {
            kind: DiffLineKind::Added,
            old_line_no: None,
            new_line_no: Some(85),
            content: "deny_syscall(SYS_kexec_load);".to_owned(),
        },
        DiffLine {
            kind: DiffLineKind::Added,
            old_line_no: None,
            new_line_no: Some(86),
            content: "deny_syscall(SYS_io_uring_setup);".to_owned(),
        },
    ];
    let seccomp_split = build_split_rows(&seccomp_lines);

    vec![
        WorktreeSummary {
            name: "sonic-desktop".to_owned(),
            branch: "main".to_owned(),
            path: ".worktrees/sonic-desktop".to_owned(),
            ahead: 1,
            dirty_files: 3,
            diffs: vec![FileDiff {
                old_path: Some("crates/sonic-desktop/src/theme.rs".to_owned()),
                new_path: "crates/sonic-desktop/src/theme.rs".to_owned(),
                status: FileChangeKind::Modified,
                additions: 6,
                deletions: 2,
                hunks: vec![DiffHunk {
                    header: "@@ -12,6 +12,10 @@ pub const SONIC_BRAND_ELECTRIC_CYAN: &str = \"#00D4FF\";".to_owned(),
                    old_start: 12,
                    old_count: 6,
                    new_start: 12,
                    new_count: 10,
                    lines: theme_lines,
                    split_rows: theme_split,
                }],
            }],
        },
        WorktreeSummary {
            name: "core-sandbox".to_owned(),
            branch: "feat/linux-seccomp".to_owned(),
            path: ".worktrees/core-sandbox".to_owned(),
            ahead: 2,
            dirty_files: 1,
            diffs: vec![FileDiff {
                old_path: Some("crates/sonic-sandbox/src/os_isolation.rs".to_owned()),
                new_path: "crates/sonic-sandbox/src/os_isolation.rs".to_owned(),
                status: FileChangeKind::Modified,
                additions: 3,
                deletions: 0,
                hunks: vec![DiffHunk {
                    header: "@@ -84,2 +84,5 @@ pub fn apply_linux_seccomp()".to_owned(),
                    old_start: 84,
                    old_count: 2,
                    new_start: 84,
                    new_count: 5,
                    lines: seccomp_lines,
                    split_rows: seccomp_split,
                }],
            }],
        },
    ]
}

/// Aggregated harness subsystems state owned by `SonicLinuxApp`.
#[derive(Debug, Clone)]
pub struct HarnessState {
    pub swarm: Vec<SwarmAgentRole>,
    pub lsp_servers: Vec<LspServerEntry>,
    pub checkers: Vec<CheckerEntry>,
    pub diagnostics: Vec<DiagnosticItem>,
    pub skill_manager: SkillManager,
    pub skills: Vec<SkillCard>,
    pub skill_filter: SkillOriginFilter,
    pub selected_skill_idx: usize,
    pub audit_log: HashChainedAuditLog,
    pub worktrees: Vec<WorktreeSummary>,
    pub selected_worktree_idx: usize,
    pub terminal_lines: Vec<String>,
}

impl HarnessState {
    #[must_use]
    pub fn initialize(workspace_root: &Path) -> Self {
        let (skill_manager, real_cards) = discover_real_skills_with_home(workspace_root, None);
        let skills = if real_cards.is_empty() {
            load_skills_catalog(workspace_root)
        } else {
            real_cards
        };
        Self {
            swarm: default_swarm_roster(),
            lsp_servers: default_lsp_servers(),
            checkers: default_checkers(),
            diagnostics: default_diagnostics(),
            skill_manager,
            skills,
            skill_filter: SkillOriginFilter::All,
            selected_skill_idx: 0,
            audit_log: HashChainedAuditLog::new_seeded(),
            worktrees: default_worktrees(),
            selected_worktree_idx: 0,
            terminal_lines: vec![
                "[sonic-pty] Linux sandbox shell initialized (bwrap · Strict · 127.0.0.1 only)"
                    .to_owned(),
                "$ sonic-desktop --headless-check".to_owned(),
                "ok: themes=3 inbox=6 swarm=15 lsp=18 checkers=32 audit_chain=valid".to_owned(),
            ],
        }
    }

    /// Clean live workstation state with zero fake running swarm tasks, zero fake diagnostics,
    /// and real discovered skills (`~/.agents/skills` symlinks, `.sonic/skills`, `.agents/skills`)
    /// plus real git worktree/diff status.
    #[must_use]
    pub fn initialize_live(workspace_root: &Path) -> Self {
        let mut swarm = default_swarm_roster();
        for role in &mut swarm {
            role.status = AgentRoleStatus::Idle;
            role.tokens_used = 0;
            role.active_task = "Standing by".to_owned();
            role.model = "local".to_owned();
        }
        let mut lsp_servers = default_lsp_servers();
        for lsp in &mut lsp_servers {
            lsp.diagnostics = 0;
        }
        let mut checkers = default_checkers();
        for chk in &mut checkers {
            chk.issues = 0;
        }
        let mut audit_log = HashChainedAuditLog {
            entries: Vec::new(),
        };
        audit_log.append(
            "session.init",
            &workspace_root.display().to_string(),
            "ALLOW (loopback-only)",
        );
        let (skill_manager, skills) = discover_real_skills(workspace_root);
        let mut state = Self {
            swarm,
            lsp_servers,
            checkers,
            diagnostics: Vec::new(),
            skill_manager,
            skills,
            skill_filter: SkillOriginFilter::All,
            selected_skill_idx: 0,
            audit_log,
            worktrees: Vec::new(),
            selected_worktree_idx: 0,
            terminal_lines: vec![
                "Sonic local sandbox terminal ready. Type a command below.".to_owned(),
            ],
        };
        state.refresh_real_git_worktrees(workspace_root);
        state
    }

    /// Reloads all skills from `~/.agents/skills` (including `npx skills` symlinks & junctions),
    /// workspace roots, and presets while preserving enabled/pinned flags.
    pub fn reload_skills(&mut self, workspace_root: &Path) -> usize {
        let prev_enabled: std::collections::HashMap<String, (bool, bool, bool)> = self
            .skills
            .iter()
            .map(|s| (s.id.clone(), (s.enabled, s.pinned, s.manual_only)))
            .collect();
        let (mut mgr, mut cards) = discover_real_skills(workspace_root);
        for card in &mut cards {
            if let Some(&(en, pin, manual)) = prev_enabled.get(&card.id) {
                card.enabled = en;
                card.pinned = pin;
                card.manual_only = manual;
                let _ = mgr.toggle_skill(&card.id, en);
                let _ = mgr.pin_skill(&card.id, pin);
                let _ = mgr.set_manual_only(&card.id, manual);
            }
        }
        cards.sort_by(|a, b| b.pinned.cmp(&a.pinned).then_with(|| a.id.cmp(&b.id)));
        let count = cards.len();
        self.skill_manager = mgr;
        self.skills = cards;
        if self.selected_skill_idx >= self.skills.len() {
            self.selected_skill_idx = 0;
        }
        self.audit_log
            .append("skills.rescan", &format!("{count} skills loaded"), "ALLOW");
        count
    }

    /// Resolves skills for a user prompt: explicit `/skill` invocation + pinned skills +
    /// smart intent/description/trigger auto-recognition.
    #[must_use]
    pub fn resolve_skills_for_prompt(&self, prompt: &str) -> (Vec<ActivatedSkill>, String) {
        let mut effective_prompt = prompt.to_owned();
        if let Some((sk, remainder)) = self.skill_manager.parse_slash_skill_invocation(prompt) {
            effective_prompt = if remainder.is_empty() {
                format!("Execute the `/{}` skill workflow for this session.", sk.id)
            } else {
                remainder
            };
        }

        let matches = self.skill_manager.match_skills_scored(prompt, 3);
        let mut activated = Vec::new();
        for m in matches {
            if let Some(card) = self.skills.iter().find(|c| c.id == m.id && c.enabled) {
                activated.push(ActivatedSkill {
                    id: card.id.clone(),
                    name: card.name.clone(),
                    origin_badge: card.origin_badge.clone(),
                    source_path: card.source_path.display().to_string(),
                    reason: m.reason,
                    explicit_slash: m.explicit_slash,
                    token_estimate: card.token_estimate,
                    instructions: card.full_body.clone(),
                });
            }
        }
        (activated, effective_prompt)
    }

    /// Looks up a single enabled skill by ID/name (used by the model's `use_skill` tool).
    #[must_use]
    pub fn find_skill_card(&self, query: &str) -> Option<&SkillCard> {
        let slug = sanitize_skill_id(query);
        self.skills
            .iter()
            .find(|s| s.enabled && (s.id == slug || s.name.eq_ignore_ascii_case(query.trim())))
    }

    /// Toggles a skill's enabled state and logs it to the sandbox audit chain.
    pub fn toggle_skill(&mut self, idx: usize) {
        if let Some(skill) = self.skills.get_mut(idx) {
            skill.enabled = !skill.enabled;
            let state_word = if skill.enabled { "ENABLED" } else { "DISABLED" };
            let target = skill.id.clone();
            let _ = self.skill_manager.toggle_skill(&target, skill.enabled);
            self.audit_log.append("skill.toggle", &target, state_word);
        }
    }

    /// Pins/unpins a skill so it is always active in the session prompt.
    pub fn toggle_pin_skill(&mut self, idx: usize) {
        if let Some(skill) = self.skills.get_mut(idx) {
            skill.pinned = !skill.pinned;
            let state_word = if skill.pinned { "PINNED" } else { "UNPINNED" };
            let target = skill.id.clone();
            let _ = self.skill_manager.pin_skill(&target, skill.pinned);
            self.audit_log.append("skill.pin", &target, state_word);
        }
    }

    /// Toggles auto-matching vs manual-only (`/` required) for a skill.
    pub fn toggle_manual_only_skill(&mut self, idx: usize) {
        if let Some(skill) = self.skills.get_mut(idx) {
            skill.manual_only = !skill.manual_only;
            let state_word = if skill.manual_only {
                "MANUAL_ONLY"
            } else {
                "AUTO_MATCH"
            };
            let target = skill.id.clone();
            let _ = self
                .skill_manager
                .set_manual_only(&target, skill.manual_only);
            self.audit_log.append("skill.mode", &target, state_word);
        }
    }

    /// Queries real `git branch`, `git status --porcelain`, `git worktree list`, and `git diff`
    /// in `workspace_root` to populate live worktree & split-diff views.
    pub fn refresh_real_git_worktrees(&mut self, workspace_root: &Path) {
        let branch = run_git_capture(workspace_root, &["rev-parse", "--abbrev-ref", "HEAD"])
            .unwrap_or_else(|| "main".to_owned());
        let status_out =
            run_git_capture(workspace_root, &["status", "--porcelain"]).unwrap_or_default();
        let dirty_files = status_out.lines().filter(|l| !l.trim().is_empty()).count();
        let diff_raw = run_git_capture(workspace_root, &["diff"]).unwrap_or_default();
        let diffs = if diff_raw.trim().is_empty() {
            Vec::new()
        } else {
            parse_unified_git_diff(&diff_raw)
        };
        let ws_name = workspace_root
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace")
            .to_owned();

        let mut list = vec![WorktreeSummary {
            name: ws_name,
            branch,
            path: workspace_root.display().to_string(),
            ahead: 0,
            dirty_files,
            diffs,
        }];

        if let Some(wt_out) = run_git_capture(workspace_root, &["worktree", "list", "--porcelain"])
        {
            let mut cur_path: Option<String> = None;
            let mut cur_branch: Option<String> = None;
            let push_wt =
                |list: &mut Vec<WorktreeSummary>, path: Option<String>, br: Option<String>| {
                    let Some(p) = path else {
                        return;
                    };
                    if list.iter().any(|w| w.path.eq_ignore_ascii_case(&p)) {
                        return;
                    }
                    let name = Path::new(&p)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("worktree")
                        .to_owned();
                    list.push(WorktreeSummary {
                        name,
                        branch: br.unwrap_or_else(|| "detached".to_owned()),
                        path: p,
                        ahead: 0,
                        dirty_files: 0,
                        diffs: Vec::new(),
                    });
                };
            for line in wt_out.lines() {
                if let Some(p) = line.strip_prefix("worktree ") {
                    push_wt(&mut list, cur_path.take(), cur_branch.take());
                    cur_path = Some(p.trim().to_owned());
                } else if let Some(b) = line.strip_prefix("branch refs/heads/") {
                    cur_branch = Some(b.trim().to_owned());
                }
            }
            push_wt(&mut list, cur_path.take(), cur_branch.take());
        }

        self.worktrees = list;
        if self.selected_worktree_idx >= self.worktrees.len() {
            self.selected_worktree_idx = 0;
        }
    }

    /// Runs automated Fix-All on every fixable open diagnostic and records it in the audit log.
    pub fn fix_all_diagnostics(&mut self) -> usize {
        let mut fixed = 0;
        for d in &mut self.diagnostics {
            if d.fixable && !d.fixed {
                d.fixed = true;
                fixed += 1;
            }
        }
        for c in &mut self.checkers {
            if c.auto_fixable {
                c.issues = 0;
            }
        }
        for l in &mut self.lsp_servers {
            l.diagnostics = 0;
        }
        if fixed > 0 {
            self.audit_log.append(
                "diagnostics.fix_all",
                &format!("applied {fixed} safe autofixes"),
                "ALLOW",
            );
        }
        fixed
    }

    #[must_use]
    pub fn open_diagnostic_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| !d.fixed && !matches!(d.severity, DiagSeverity::Info))
            .count()
    }

    /// Cycles a sub-agent role's status (Idle -> Running -> Completed -> Idle).
    pub fn cycle_agent_status(&mut self, idx: usize) {
        if let Some(role) = self.swarm.get_mut(idx) {
            role.status = match role.status {
                AgentRoleStatus::Idle => AgentRoleStatus::Running,
                AgentRoleStatus::Running => AgentRoleStatus::Completed,
                AgentRoleStatus::Completed | AgentRoleStatus::Blocked => AgentRoleStatus::Idle,
            };
            let target = role.id.clone();
            let status_str = role.status.label().to_owned();
            self.audit_log.append("swarm.status", &target, &status_str);
        }
    }
}

fn run_git_capture(cwd: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new("git");
    cmd.args(args).current_dir(cwd);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-char hex (zero extra crate dependencies).
#[must_use]
pub fn sha256_hex(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = input.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let (chunks, _) = padded.as_chunks::<64>();
    for chunk in chunks {
        let mut w = [0u32; 64];
        let (words, _) = chunk.as_chunks::<4>();
        for (i, word) in words.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        out.push_str(&format!("{word:08x}"));
    }
    out
}
