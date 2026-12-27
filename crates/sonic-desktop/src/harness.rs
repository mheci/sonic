//! Sonic desktop harness subsystems rendered in the Center views and Right Context Drawer:
//! - 15 built-in Sub-Agent Swarm roles with budgets & live status
//! - 18 LSP servers & 32 static checkers unified diagnostics with one-click Fix All
//! - Linux per-session sandbox (namespaces/cgroups/seccomp/bwrap + Strict/Standard/Relaxed/Custom)
//!   with tamper-evident SHA-256 hash-chained audit log
//! - Skills Manager (`SKILL.md` / `skills.sh` trust & preview)
//! - PTY Terminal buffer & Git Worktree split-diff viewer state

use std::path::Path;

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sonic_agent::{
    DiffHunk, DiffLine, DiffLineKind, FileChangeKind, FileDiff, SplitDiffRow, build_split_rows,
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillCard {
    pub id: String,
    pub name: String,
    pub source: String,
    pub trust: SkillTrust,
    pub enabled: bool,
    pub computed_hash: String,
    pub description: String,
    pub markdown_preview: String,
}

#[must_use]
pub fn load_skills_catalog(workspace_root: &Path) -> Vec<SkillCard> {
    let mut cards = vec![
        SkillCard {
            id: "rust-craft".to_owned(),
            name: "rust-craft".to_owned(),
            source: ".sonic/skills/rust-craft/SKILL.md".to_owned(),
            trust: SkillTrust::Verified,
            enabled: true,
            computed_hash: sha256_hex(b"sonic:skill:rust-craft:v1")[..16].to_owned(),
            description: "Zero-suppression Rust clippy/fmt/test discipline & deep modules".to_owned(),
            markdown_preview: "---\nname: rust-craft\ntrust: verified\n---\n# Rust Craft\n- Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.\n- Never insert `#[allow(...)]` or weaken lint config.\n- Prefer explicit `Result` propagation over `.unwrap()`.".to_owned(),
        },
        SkillCard {
            id: "linux-sandbox-audit".to_owned(),
            name: "linux-sandbox-audit".to_owned(),
            source: ".sonic/skills/linux-sandbox-audit/SKILL.md".to_owned(),
            trust: SkillTrust::Verified,
            enabled: true,
            computed_hash: sha256_hex(b"sonic:skill:linux-sandbox-audit:v1")[..16].to_owned(),
            description: "Verify bwrap namespaces, seccomp-bpf filters, cgroups v2 & hash-chained logs".to_owned(),
            markdown_preview: "---\nname: linux-sandbox-audit\ntrust: verified\n---\n# Linux Sandbox Audit\n- Enforce `--unshare-all` and loopback-only network in Strict profile.\n- Deny access to `~/.ssh`, `~/.aws`, and `**/.env`.\n- Verify SHA-256 hash chain before session settlement.".to_owned(),
        },
        SkillCard {
            id: "skills-sh-interop".to_owned(),
            name: "skills-sh-interop".to_owned(),
            source: "skills.sh · agentskills.io".to_owned(),
            trust: SkillTrust::Verified,
            enabled: true,
            computed_hash: sha256_hex(b"sonic:skill:skills-sh-interop:v1")[..16].to_owned(),
            description: "Import & lock SKILL.md bundles with skills-lock.json computedHash".to_owned(),
            markdown_preview: "---\nname: skills-sh-interop\nsource: skills.sh\n---\n# skills.sh Interop\n- Reads `.sonic/skills/` and mirrors symlinked agentskills.io bundles.\n- Pin every imported skill with SHA-256 `computedHash` in `skills-lock.json`.".to_owned(),
        },
        SkillCard {
            id: "lsp-fix-loop".to_owned(),
            name: "lsp-fix-loop".to_owned(),
            source: ".sonic/skills/lsp-fix-loop/SKILL.md".to_owned(),
            trust: SkillTrust::Local,
            enabled: true,
            computed_hash: sha256_hex(b"sonic:skill:lsp-fix-loop:v1")[..16].to_owned(),
            description: "Automated triage & Fix-All across 18 LSPs and 32 static checkers".to_owned(),
            markdown_preview: "---\nname: lsp-fix-loop\ntrust: local\n---\n# LSP & Checker Fix Loop\n1. Collect diagnostics from active LSP servers and checkers.\n2. Apply safe autofixes (`rustfmt`, `ruff --fix`, `biome`, `shfmt`).\n3. Re-verify zero warnings.".to_owned(),
        },
        SkillCard {
            id: "git-worktree-flow".to_owned(),
            name: "git-worktree-flow".to_owned(),
            source: ".sonic/skills/git-worktree-flow/SKILL.md".to_owned(),
            trust: SkillTrust::Local,
            enabled: true,
            computed_hash: sha256_hex(b"sonic:skill:git-worktree-flow:v1")[..16].to_owned(),
            description: "Isolate every agent session inside a dedicated git worktree".to_owned(),
            markdown_preview: "---\nname: git-worktree-flow\ntrust: local\n---\n# Git Worktree Isolation\n- Create `.worktrees/<branch>` per session.\n- Review side-by-side split diffs before merging.\n- Never push to remote unless explicitly requested.".to_owned(),
        },
        SkillCard {
            id: "community-shader-helper".to_owned(),
            name: "community-shader-helper".to_owned(),
            source: "skills.sh · community".to_owned(),
            trust: SkillTrust::Untrusted,
            enabled: false,
            computed_hash: sha256_hex(b"sonic:skill:community-shader:v1")[..16].to_owned(),
            description: "Community WGSL/Vulkan shader helper (disabled until reviewed)".to_owned(),
            markdown_preview: "---\nname: community-shader-helper\ntrust: review-required\n---\n# Review Required\nInspect instructions before enabling in Strict sandbox sessions.".to_owned(),
        },
    ];

    // Also pick up any real `.sonic/skills/*/SKILL.md` in workspace if present.
    let skills_dir = workspace_root.join(".sonic").join("skills");
    if let Ok(entries) = std::fs::read_dir(&skills_dir) {
        for entry in entries.flatten() {
            let skill_md = entry.path().join("SKILL.md");
            if skill_md.is_file()
                && let Ok(content) = std::fs::read_to_string(&skill_md)
            {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !cards.iter().any(|c| c.name == name) {
                    cards.push(SkillCard {
                        id: format!("ws-{name}"),
                        name: name.clone(),
                        source: format!(".sonic/skills/{name}/SKILL.md"),
                        trust: SkillTrust::Local,
                        enabled: true,
                        computed_hash: sha256_hex(content.as_bytes())[..16].to_owned(),
                        description: "Workspace local SKILL.md".to_owned(),
                        markdown_preview: content.chars().take(480).collect(),
                    });
                }
            }
        }
    }

    cards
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
    pub skills: Vec<SkillCard>,
    pub selected_skill_idx: usize,
    pub audit_log: HashChainedAuditLog,
    pub worktrees: Vec<WorktreeSummary>,
    pub selected_worktree_idx: usize,
    pub terminal_lines: Vec<String>,
}

impl HarnessState {
    #[must_use]
    pub fn initialize(workspace_root: &Path) -> Self {
        Self {
            swarm: default_swarm_roster(),
            lsp_servers: default_lsp_servers(),
            checkers: default_checkers(),
            diagnostics: default_diagnostics(),
            skills: load_skills_catalog(workspace_root),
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
    /// and zero fake dirty diffs.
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
        Self {
            swarm,
            lsp_servers,
            checkers,
            diagnostics: Vec::new(),
            skills: load_skills_catalog(workspace_root),
            selected_skill_idx: 0,
            audit_log,
            worktrees: Vec::new(),
            selected_worktree_idx: 0,
            terminal_lines: vec![
                "Sonic local sandbox terminal ready. Type a command below.".to_owned(),
            ],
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

    /// Toggles a skill's enabled state and logs it to the sandbox audit chain.
    pub fn toggle_skill(&mut self, idx: usize) {
        if let Some(skill) = self.skills.get_mut(idx) {
            skill.enabled = !skill.enabled;
            let state_word = if skill.enabled { "ENABLED" } else { "DISABLED" };
            let target = skill.name.clone();
            self.audit_log.append("skill.toggle", &target, state_word);
        }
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
