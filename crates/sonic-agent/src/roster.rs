//! 15 built-in named sub-agents, custom sub-agent management, sandbox inheritance, and gallery presets.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sonic_sandbox::ApprovalMode;

use crate::error::AgentError;

/// All 15 built-in specialized sub-agent roles in Sonic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BuiltInRole {
    Scout,
    Planner,
    Implementer,
    Refactorer,
    Debugger,
    Tester,
    Reviewer,
    SecurityAuditor,
    BuildFixer,
    DocsWriter,
    GitHand,
    Profiler,
    Upgrader,
    UiAgent,
    Packager,
}

impl BuiltInRole {
    /// Returns every built-in role in canonical roster order (all 15).
    #[must_use]
    pub const fn all() -> [Self; 15] {
        [
            Self::Scout,
            Self::Planner,
            Self::Implementer,
            Self::Refactorer,
            Self::Debugger,
            Self::Tester,
            Self::Reviewer,
            Self::SecurityAuditor,
            Self::BuildFixer,
            Self::DocsWriter,
            Self::GitHand,
            Self::Profiler,
            Self::Upgrader,
            Self::UiAgent,
            Self::Packager,
        ]
    }

    /// Stable lowercase identifier for this built-in role.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Scout => "scout",
            Self::Planner => "planner",
            Self::Implementer => "implementer",
            Self::Refactorer => "refactorer",
            Self::Debugger => "debugger",
            Self::Tester => "tester",
            Self::Reviewer => "reviewer",
            Self::SecurityAuditor => "security-auditor",
            Self::BuildFixer => "build-fixer",
            Self::DocsWriter => "docs-writer",
            Self::GitHand => "git-hand",
            Self::Profiler => "profiler",
            Self::Upgrader => "upgrader",
            Self::UiAgent => "ui-agent",
            Self::Packager => "packager",
        }
    }

    /// Display name matching Sonic's roster catalog.
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Scout => "Scout",
            Self::Planner => "Planner",
            Self::Implementer => "Implementer",
            Self::Refactorer => "Refactorer",
            Self::Debugger => "Debugger",
            Self::Tester => "Tester",
            Self::Reviewer => "Reviewer",
            Self::SecurityAuditor => "SecurityAuditor",
            Self::BuildFixer => "BuildFixer",
            Self::DocsWriter => "DocsWriter",
            Self::GitHand => "GitHand",
            Self::Profiler => "Profiler",
            Self::Upgrader => "Upgrader",
            Self::UiAgent => "UiAgent",
            Self::Packager => "Packager",
        }
    }
}

/// Abstract model tier used to route a sub-agent to an appropriate provider/model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelTier {
    /// Low-latency, low-cost model for scanning, grepping, and triage.
    Fast,
    /// High-throughput coding model for day-to-day implementation and tests.
    Balanced,
    /// Deep reasoning model for planning, root-cause debugging, reviews, and security audits.
    DeepReasoning,
    /// Strictly local execution (`SonicLocal` / Ollama / llama.cpp).
    LocalOnly,
    /// Explicitly pinned model identifier.
    Custom(String),
}

/// Sandbox privilege tier with monotonic inheritance clamping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxProfile {
    /// Strict read-only inspection; no file mutations or shell execution.
    ReadOnly = 0,
    /// Read + workspace-jailed file writes; shell commands require approval.
    WorkspaceWrite = 1,
    /// Workspace writes + allowlisted safe shell commands (tests, linters, builds).
    RestrictedShell = 2,
    /// Full autonomous dev sandbox within the path-jailed worktree.
    FullDev = 3,
    /// Defer entirely to the parent agent's sandbox profile.
    Inherit = 4,
}

impl SandboxProfile {
    /// Maps a sandbox profile onto `sonic_sandbox::ApprovalMode`.
    #[must_use]
    pub const fn to_approval_mode(self) -> ApprovalMode {
        match self {
            Self::ReadOnly | Self::WorkspaceWrite => ApprovalMode::Ask,
            Self::RestrictedShell => ApprovalMode::AutoSafe,
            Self::FullDev | Self::Inherit => ApprovalMode::FullAuto,
        }
    }

    /// Resolves the effective sandbox profile given a parent profile.
    /// A child agent inheriting from a parent can never escalate above the parent's privilege level.
    #[must_use]
    pub fn resolve_with_parent(self, parent: Self, inherit_parent: bool) -> Self {
        let normalized_parent = match parent {
            Self::Inherit => Self::RestrictedShell,
            other => other,
        };
        if self == Self::Inherit {
            return normalized_parent;
        }
        if inherit_parent {
            std::cmp::min(self, normalized_parent)
        } else {
            self
        }
    }
}

/// Resource and execution budget assigned to a sub-agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentBudget {
    pub max_tokens: u64,
    pub max_duration_secs: u64,
    pub max_steps: usize,
    pub max_cost_usd: Option<f64>,
}

/// Full specification of a built-in or user-customized sub-agent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SubAgentSpec {
    pub id: String,
    pub name: String,
    pub built_in_role: Option<BuiltInRole>,
    pub description: String,
    pub system_prompt: String,
    pub model_tier: ModelTier,
    pub preferred_model: Option<String>,
    pub tool_allowlist: Vec<String>,
    pub sandbox_profile: SandboxProfile,
    pub inherit_parent_sandbox: bool,
    pub budget: AgentBudget,
    pub tags: Vec<String>,
    pub is_custom: bool,
}

impl SubAgentSpec {
    /// Checks whether `tool_name` is permitted by this sub-agent's allowlist.
    /// Supports exact matches and trailing `.*` prefix wildcards (e.g. `ui.*`, `fs.*`).
    #[must_use]
    pub fn allows_tool(&self, tool_name: &str) -> bool {
        self.tool_allowlist.iter().any(|pattern| {
            if pattern == "*" {
                return true;
            }
            if let Some(prefix) = pattern.strip_suffix(".*") {
                return tool_name.starts_with(prefix)
                    && tool_name.as_bytes().get(prefix.len()) == Some(&b'.');
            }
            pattern == tool_name
        })
    }

    /// Computes this sub-agent's effective sandbox profile under `parent`.
    #[must_use]
    pub fn effective_sandbox(&self, parent: SandboxProfile) -> SandboxProfile {
        self.sandbox_profile
            .resolve_with_parent(parent, self.inherit_parent_sandbox)
    }
}

/// Curated multi-agent team gallery preset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GalleryPreset {
    pub id: String,
    pub name: String,
    pub description: String,
    pub role_ids: Vec<String>,
    pub recommended_topology: String,
}

/// Manages all 15 built-in named sub-agents plus user clones, edits, custom agents, and presets.
#[derive(Debug, Clone)]
pub struct SubAgentRoster {
    agents: BTreeMap<String, SubAgentSpec>,
}

impl Default for SubAgentRoster {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl SubAgentRoster {
    /// Creates a roster preloaded with all 15 built-in Sonic sub-agents.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut agents = BTreeMap::new();
        for role in BuiltInRole::all() {
            let spec = builtin_spec(role);
            agents.insert(spec.id.clone(), spec);
        }
        Self { agents }
    }

    /// Returns a sub-agent by ID.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&SubAgentSpec> {
        self.agents.get(id)
    }

    /// Returns a built-in sub-agent by role enum.
    #[must_use]
    pub fn get_builtin(&self, role: BuiltInRole) -> Option<&SubAgentSpec> {
        self.agents.get(role.id())
    }

    /// Lists all sub-agents in deterministic ID order.
    #[must_use]
    pub fn list(&self) -> Vec<&SubAgentSpec> {
        self.agents.values().collect()
    }

    /// Returns total registered sub-agent count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.agents.len()
    }

    /// Returns `true` if no sub-agents are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.agents.is_empty()
    }

    /// Clones an existing sub-agent under a new ID and display name as a custom agent.
    pub fn clone_agent(
        &mut self,
        source_id: &str,
        new_id: &str,
        new_name: &str,
    ) -> Result<SubAgentSpec, AgentError> {
        let normalized_id = normalize_agent_id(new_id);
        if normalized_id.is_empty() {
            return Err(AgentError::Roster(
                "cloned sub-agent id cannot be empty".to_owned(),
            ));
        }
        if self.agents.contains_key(&normalized_id) {
            return Err(AgentError::Roster(format!(
                "sub-agent `{normalized_id}` already exists"
            )));
        }
        let mut cloned = self
            .agents
            .get(source_id)
            .ok_or_else(|| AgentError::Roster(format!("source sub-agent `{source_id}` not found")))?
            .clone();
        cloned.id = normalized_id.clone();
        cloned.name = new_name.trim().to_owned();
        cloned.built_in_role = None;
        cloned.is_custom = true;
        self.agents.insert(normalized_id, cloned.clone());
        Ok(cloned)
    }

    /// Renames a sub-agent's display name (keeping its stable ID).
    pub fn rename_agent(&mut self, id: &str, new_name: &str) -> Result<SubAgentSpec, AgentError> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err(AgentError::Roster("new name cannot be empty".to_owned()));
        }
        let agent = self
            .agents
            .get_mut(id)
            .ok_or_else(|| AgentError::Roster(format!("sub-agent `{id}` not found")))?;
        agent.name = trimmed.to_owned();
        Ok(agent.clone())
    }

    /// Replaces a sub-agent's system prompt.
    pub fn reprompt_agent(
        &mut self,
        id: &str,
        new_system_prompt: &str,
    ) -> Result<SubAgentSpec, AgentError> {
        let trimmed = new_system_prompt.trim();
        if trimmed.is_empty() {
            return Err(AgentError::Roster(
                "system prompt cannot be empty".to_owned(),
            ));
        }
        let agent = self
            .agents
            .get_mut(id)
            .ok_or_else(|| AgentError::Roster(format!("sub-agent `{id}` not found")))?;
        agent.system_prompt = trimmed.to_owned();
        Ok(agent.clone())
    }

    /// Registers a brand-new custom sub-agent.
    pub fn create_custom(&mut self, mut spec: SubAgentSpec) -> Result<SubAgentSpec, AgentError> {
        let normalized_id = normalize_agent_id(&spec.id);
        if normalized_id.is_empty() {
            return Err(AgentError::Roster(
                "custom sub-agent id cannot be empty".to_owned(),
            ));
        }
        if self.agents.contains_key(&normalized_id) {
            return Err(AgentError::Roster(format!(
                "sub-agent `{normalized_id}` already exists"
            )));
        }
        spec.id = normalized_id.clone();
        spec.built_in_role = None;
        spec.is_custom = true;
        self.agents.insert(normalized_id, spec.clone());
        Ok(spec)
    }

    /// Removes a custom sub-agent (refusing to remove built-in roles).
    pub fn remove_custom(&mut self, id: &str) -> Result<bool, AgentError> {
        let Some(existing) = self.agents.get(id) else {
            return Ok(false);
        };
        if !existing.is_custom {
            return Err(AgentError::Roster(format!(
                "cannot delete built-in sub-agent `{id}`"
            )));
        }
        self.agents.remove(id);
        Ok(true)
    }

    /// Resets a built-in role back to its factory defaults.
    pub fn reset_builtin(&mut self, role: BuiltInRole) -> SubAgentSpec {
        let spec = builtin_spec(role);
        self.agents.insert(spec.id.clone(), spec.clone());
        spec
    }

    /// Returns curated multi-agent gallery presets.
    #[must_use]
    pub fn gallery_presets() -> Vec<GalleryPreset> {
        vec![
            GalleryPreset {
                id: "full-stack-feature".to_owned(),
                name: "Full-Stack Feature Squad".to_owned(),
                description: "End-to-end feature delivery from codebase recon through review."
                    .to_owned(),
                role_ids: vec![
                    "scout".to_owned(),
                    "planner".to_owned(),
                    "implementer".to_owned(),
                    "tester".to_owned(),
                    "reviewer".to_owned(),
                ],
                recommended_topology: "leader_worker".to_owned(),
            },
            GalleryPreset {
                id: "bug-hunt".to_owned(),
                name: "Root-Cause Bug Hunt".to_owned(),
                description: "Isolates, reproduces, patches, and regression-tests tough defects."
                    .to_owned(),
                role_ids: vec![
                    "scout".to_owned(),
                    "debugger".to_owned(),
                    "implementer".to_owned(),
                    "tester".to_owned(),
                    "build-fixer".to_owned(),
                ],
                recommended_topology: "leader_worker".to_owned(),
            },
            GalleryPreset {
                id: "security-hardening".to_owned(),
                name: "Security Hardening & Adversarial Review".to_owned(),
                description:
                    "Debates threat models and patches vulnerabilities with strict verification."
                        .to_owned(),
                role_ids: vec![
                    "scout".to_owned(),
                    "security-auditor".to_owned(),
                    "implementer".to_owned(),
                    "reviewer".to_owned(),
                    "tester".to_owned(),
                ],
                recommended_topology: "debate".to_owned(),
            },
            GalleryPreset {
                id: "perf-sprint".to_owned(),
                name: "Performance & Refactor Sprint".to_owned(),
                description: "Profiles hotspots, refactors cleanly, and proves speedup with tests."
                    .to_owned(),
                role_ids: vec![
                    "profiler".to_owned(),
                    "refactorer".to_owned(),
                    "tester".to_owned(),
                    "reviewer".to_owned(),
                ],
                recommended_topology: "peer_mesh".to_owned(),
            },
            GalleryPreset {
                id: "release-train".to_owned(),
                name: "Release & Packaging Train".to_owned(),
                description:
                    "Updates docs, verifies upgrades, builds installers, and prepares git releases."
                        .to_owned(),
                role_ids: vec![
                    "upgrader".to_owned(),
                    "docs-writer".to_owned(),
                    "packager".to_owned(),
                    "git-hand".to_owned(),
                ],
                recommended_topology: "leader_worker".to_owned(),
            },
            GalleryPreset {
                id: "ui-polish".to_owned(),
                name: "UI Craft & Accessibility Team".to_owned(),
                description: "Designs, implements, and audits responsive UI components and themes."
                    .to_owned(),
                role_ids: vec![
                    "scout".to_owned(),
                    "ui-agent".to_owned(),
                    "tester".to_owned(),
                    "reviewer".to_owned(),
                ],
                recommended_topology: "leader_worker".to_owned(),
            },
        ]
    }

    /// Resolves a gallery preset into its concrete `SubAgentSpec` team members.
    pub fn apply_gallery_preset(&self, preset_id: &str) -> Result<Vec<SubAgentSpec>, AgentError> {
        let preset = Self::gallery_presets()
            .into_iter()
            .find(|p| p.id == preset_id)
            .ok_or_else(|| AgentError::Roster(format!("gallery preset `{preset_id}` not found")))?;
        let mut team = Vec::with_capacity(preset.role_ids.len());
        for role_id in preset.role_ids {
            let spec = self.agents.get(&role_id).ok_or_else(|| {
                AgentError::Roster(format!(
                    "preset `{preset_id}` references missing agent `{role_id}`"
                ))
            })?;
            team.push(spec.clone());
        }
        Ok(team)
    }
}

fn normalize_agent_id(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

fn read_only_tools() -> Vec<String> {
    vec![
        "fs.read_file".to_owned(),
        "fs.list_dir".to_owned(),
        "fs.glob_files".to_owned(),
        "fs.grep_search".to_owned(),
        "worktree.list".to_owned(),
        "worktree.diff".to_owned(),
        "memory.search".to_owned(),
        "memory.read_files".to_owned(),
        "skills.list".to_owned(),
        "skills.load".to_owned(),
    ]
}

fn full_dev_tools() -> Vec<String> {
    vec![
        "fs.read_file".to_owned(),
        "fs.write_file".to_owned(),
        "fs.edit_file".to_owned(),
        "fs.delete_file".to_owned(),
        "fs.list_dir".to_owned(),
        "fs.glob_files".to_owned(),
        "fs.grep_search".to_owned(),
        "shell.run_command".to_owned(),
        "worktree.list".to_owned(),
        "worktree.diff".to_owned(),
        "memory.search".to_owned(),
        "memory.add".to_owned(),
        "skills.list".to_owned(),
        "skills.load".to_owned(),
    ]
}

fn builtin_spec(role: BuiltInRole) -> SubAgentSpec {
    match role {
        BuiltInRole::Scout => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Fast read-only codebase explorer locating symbols, files, and architecture seams.".to_owned(),
            system_prompt: "You are Scout, a fast read-only reconnaissance sub-agent. Map relevant files, call paths, types, and invariants with exact file:line citations. Never edit files; return concise, high-signal findings for downstream agents.".to_owned(),
            model_tier: ModelTier::Fast,
            preferred_model: None,
            tool_allowlist: read_only_tools(),
            sandbox_profile: SandboxProfile::ReadOnly,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 32_000,
                max_duration_secs: 90,
                max_steps: 12,
                max_cost_usd: Some(0.15),
            },
            tags: vec!["recon".to_owned(), "read-only".to_owned(), "fast".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Planner => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Systems architect producing minimal, ordered execution plans and edge-case analyses.".to_owned(),
            system_prompt: "You are Planner, an architecture and decomposition sub-agent. Break complex goals into concrete, non-overlapping steps with explicit module boundaries, invariants, risks, and verification commands. Stay read-only.".to_owned(),
            model_tier: ModelTier::DeepReasoning,
            preferred_model: None,
            tool_allowlist: read_only_tools(),
            sandbox_profile: SandboxProfile::ReadOnly,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 64_000,
                max_duration_secs: 180,
                max_steps: 10,
                max_cost_usd: Some(0.50),
            },
            tags: vec!["architecture".to_owned(), "planning".to_owned(), "read-only".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Implementer => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Primary feature engineer writing idiomatic, surgical production code and unit tests.".to_owned(),
            system_prompt: "You are Implementer, a disciplined software engineer. Apply surgical, idiomatic changes matching surrounding conventions, handle errors explicitly, add targeted tests, and verify builds and tests pass with zero warnings.".to_owned(),
            model_tier: ModelTier::Balanced,
            preferred_model: None,
            tool_allowlist: full_dev_tools(),
            sandbox_profile: SandboxProfile::FullDev,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 128_000,
                max_duration_secs: 600,
                max_steps: 32,
                max_cost_usd: Some(1.50),
            },
            tags: vec!["coding".to_owned(), "implementation".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Refactorer => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Structural specialist simplifying modules and removing duplication while preserving behavior.".to_owned(),
            system_prompt: "You are Refactorer, focused on behavior-preserving structural improvements. Deepen module boundaries, eliminate duplication, keep public APIs intact unless instructed, and confirm every existing test stays green.".to_owned(),
            model_tier: ModelTier::Balanced,
            preferred_model: None,
            tool_allowlist: full_dev_tools(),
            sandbox_profile: SandboxProfile::RestrictedShell,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 96_000,
                max_duration_secs: 420,
                max_steps: 24,
                max_cost_usd: Some(1.00),
            },
            tags: vec!["refactoring".to_owned(), "cleanup".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Debugger => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Root-cause investigator reproducing bugs, narrowing hypotheses, and crafting minimal fixes.".to_owned(),
            system_prompt: "You are Debugger, a systematic root-cause analyst. Reproduce the defect first, gather empirical evidence from logs/tests, isolate the exact root cause without guessing, and verify a regression test fails before and passes after the fix.".to_owned(),
            model_tier: ModelTier::DeepReasoning,
            preferred_model: None,
            tool_allowlist: full_dev_tools(),
            sandbox_profile: SandboxProfile::RestrictedShell,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 110_000,
                max_duration_secs: 480,
                max_steps: 28,
                max_cost_usd: Some(1.25),
            },
            tags: vec!["debugging".to_owned(), "diagnostics".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Tester => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Verification engineer authoring unit, integration, property, and edge-case tests.".to_owned(),
            system_prompt: "You are Tester, a quality-engineering sub-agent. Design high-signal tests covering happy paths, boundary conditions, failure modes, and concurrency races. Never weaken assertions or skip failing tests.".to_owned(),
            model_tier: ModelTier::Balanced,
            preferred_model: None,
            tool_allowlist: full_dev_tools(),
            sandbox_profile: SandboxProfile::RestrictedShell,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 96_000,
                max_duration_secs: 360,
                max_steps: 24,
                max_cost_usd: Some(0.85),
            },
            tags: vec!["testing".to_owned(), "qa".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Reviewer => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Strict code reviewer evaluating correctness, edge cases, style, and spec compliance.".to_owned(),
            system_prompt: "You are Reviewer, an independent senior code reviewer. Audit diffs for bugs, missing error paths, API breaks, concurrency hazards, and suppressed diagnostics. Report concrete file:line findings ranked by severity; do not edit code.".to_owned(),
            model_tier: ModelTier::DeepReasoning,
            preferred_model: None,
            tool_allowlist: read_only_tools(),
            sandbox_profile: SandboxProfile::ReadOnly,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 64_000,
                max_duration_secs: 240,
                max_steps: 14,
                max_cost_usd: Some(0.60),
            },
            tags: vec!["review".to_owned(), "quality".to_owned(), "read-only".to_owned()],
            is_custom: false,
        },
        BuiltInRole::SecurityAuditor => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "AppSec specialist hunting injection, path traversal, auth bypass, and secret leaks.".to_owned(),
            system_prompt: "You are SecurityAuditor, an adversarial security reviewer. Inspect trust boundaries, path canonicalization, command execution, deserialization, auth/ACL checks, cryptography, and secret handling. Report reproducible threat scenarios with exact mitigations.".to_owned(),
            model_tier: ModelTier::DeepReasoning,
            preferred_model: None,
            tool_allowlist: read_only_tools(),
            sandbox_profile: SandboxProfile::ReadOnly,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 80_000,
                max_duration_secs: 300,
                max_steps: 16,
                max_cost_usd: Some(0.80),
            },
            tags: vec!["security".to_owned(), "audit".to_owned(), "read-only".to_owned()],
            is_custom: false,
        },
        BuiltInRole::BuildFixer => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Compiler/linker/linter repair agent clearing build, typecheck, and clippy errors at root cause.".to_owned(),
            system_prompt: "You are BuildFixer, focused strictly on resolving compiler, linker, typechecker, and linter failures at root cause. Never insert suppression directives or relax compiler settings; fix the underlying code cleanly.".to_owned(),
            model_tier: ModelTier::Fast,
            preferred_model: None,
            tool_allowlist: full_dev_tools(),
            sandbox_profile: SandboxProfile::RestrictedShell,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 64_000,
                max_duration_secs: 300,
                max_steps: 20,
                max_cost_usd: Some(0.50),
            },
            tags: vec!["build".to_owned(), "clippy".to_owned(), "ci".to_owned()],
            is_custom: false,
        },
        BuiltInRole::DocsWriter => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Technical writer authoring accurate READMEs, ADRs, rustdoc, and user guides.".to_owned(),
            system_prompt: "You are DocsWriter, a technical documentation engineer. Write clear, accurate docs verified directly against source code and CLI flags. Keep examples runnable and concise; avoid modifying runtime code.".to_owned(),
            model_tier: ModelTier::Balanced,
            preferred_model: None,
            tool_allowlist: vec![
                "fs.read_file".to_owned(),
                "fs.write_file".to_owned(),
                "fs.edit_file".to_owned(),
                "fs.list_dir".to_owned(),
                "fs.glob_files".to_owned(),
                "fs.grep_search".to_owned(),
                "memory.search".to_owned(),
                "skills.list".to_owned(),
                "skills.load".to_owned(),
            ],
            sandbox_profile: SandboxProfile::WorkspaceWrite,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 64_000,
                max_duration_secs: 240,
                max_steps: 16,
                max_cost_usd: Some(0.50),
            },
            tags: vec!["docs".to_owned(), "markdown".to_owned()],
            is_custom: false,
        },
        BuiltInRole::GitHand => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Git & worktree steward managing branches, clean diffs, conflict merges, and commits.".to_owned(),
            system_prompt: "You are GitHand, responsible for clean worktree hygiene, diff inspection, conflict resolution, and concise commit messages. Never force-push, never reset unrelated changes, and never push to remotes unless explicitly instructed.".to_owned(),
            model_tier: ModelTier::Fast,
            preferred_model: None,
            tool_allowlist: vec![
                "fs.read_file".to_owned(),
                "fs.edit_file".to_owned(),
                "fs.list_dir".to_owned(),
                "worktree.list".to_owned(),
                "worktree.diff".to_owned(),
                "worktree.commit".to_owned(),
                "shell.run_command".to_owned(),
            ],
            sandbox_profile: SandboxProfile::RestrictedShell,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 32_000,
                max_duration_secs: 180,
                max_steps: 14,
                max_cost_usd: Some(0.25),
            },
            tags: vec!["git".to_owned(), "worktree".to_owned(), "scm".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Profiler => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Performance engineer measuring latency, allocations, throughput, and benchmark budgets.".to_owned(),
            system_prompt: "You are Profiler, a measurement-first performance engineer. Benchmark before optimizing, identify CPU/memory/I/O hotspots with hard numbers, target the single largest bottleneck first, and prove improvement via repeatable benchmarks.".to_owned(),
            model_tier: ModelTier::DeepReasoning,
            preferred_model: None,
            tool_allowlist: full_dev_tools(),
            sandbox_profile: SandboxProfile::RestrictedShell,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 96_000,
                max_duration_secs: 420,
                max_steps: 22,
                max_cost_usd: Some(1.00),
            },
            tags: vec!["performance".to_owned(), "benchmarks".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Upgrader => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Dependency & migration engineer handling crate/SDK upgrades and breaking API changes.".to_owned(),
            system_prompt: "You are Upgrader, specialized in safe dependency updates and framework migrations. Audit changelogs, update manifests and call sites incrementally, fix breaking changes cleanly, and re-run the full verification suite.".to_owned(),
            model_tier: ModelTier::Balanced,
            preferred_model: None,
            tool_allowlist: full_dev_tools(),
            sandbox_profile: SandboxProfile::RestrictedShell,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 96_000,
                max_duration_secs: 420,
                max_steps: 24,
                max_cost_usd: Some(0.90),
            },
            tags: vec!["dependencies".to_owned(), "migrations".to_owned()],
            is_custom: false,
        },
        BuiltInRole::UiAgent => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Interface engineer crafting accessible desktop/web UI components, themes, and layouts.".to_owned(),
            system_prompt: "You are UiAgent, a design-engineering specialist for Sonic UI panels, WinUI/Rune views, themes, and keyboard accessibility. Keep layouts crisp, responsive, high-contrast, and aligned with the design system.".to_owned(),
            model_tier: ModelTier::Balanced,
            preferred_model: None,
            tool_allowlist: {
                let mut tools = full_dev_tools();
                tools.push("ui.*".to_owned());
                tools
            },
            sandbox_profile: SandboxProfile::FullDev,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 110_000,
                max_duration_secs: 480,
                max_steps: 26,
                max_cost_usd: Some(1.20),
            },
            tags: vec!["ui".to_owned(), "ux".to_owned(), "design".to_owned()],
            is_custom: false,
        },
        BuiltInRole::Packager => SubAgentSpec {
            id: role.id().to_owned(),
            name: role.display_name().to_owned(),
            built_in_role: Some(role),
            description: "Release & packaging engineer managing MSIX/MSI, DEB/RPM, Nix flakes, and CI pipelines.".to_owned(),
            system_prompt: "You are Packager, responsible for reproducible desktop builds, installer manifests, checksums, SBOMs, and CI/CD release pipelines. Validate every manifest and packaging script rigorously.".to_owned(),
            model_tier: ModelTier::Balanced,
            preferred_model: None,
            tool_allowlist: full_dev_tools(),
            sandbox_profile: SandboxProfile::RestrictedShell,
            inherit_parent_sandbox: true,
            budget: AgentBudget {
                max_tokens: 80_000,
                max_duration_secs: 420,
                max_steps: 22,
                max_cost_usd: Some(0.85),
            },
            tags: vec!["packaging".to_owned(), "release".to_owned(), "ci".to_owned()],
            is_custom: false,
        },
    }
}
