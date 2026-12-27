use std::collections::HashSet;
use std::future::Future;
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use globset::{Glob, GlobSet, GlobSetBuilder};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::error::SandboxError;

/// Approval policy governing potentially impactful file or shell operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalMode {
    /// Ask approval for every write, delete, and shell execution.
    Ask,
    /// Auto-approve read-only operations and explicitly allowlisted safe commands; ask otherwise.
    #[default]
    AutoSafe,
    /// Auto-approve all operations permitted by the sandbox policy (deny rules still enforced).
    FullAuto,
}

/// Outbound network access policy for sandboxed execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum NetworkPolicy {
    #[default]
    Disabled,
    LocalhostOnly,
    AllowList {
        hosts: Vec<String>,
    },
    Unrestricted,
}

/// Execution resource limits enforced by the OS isolation layer and runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ResourceLimits {
    pub max_execution_ms: u64,
    pub max_memory_bytes: u64,
    pub max_output_bytes: usize,
    pub max_cpu_seconds: Option<u64>,
    pub max_file_read_bytes: usize,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_execution_ms: 60_000,
            max_memory_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB
            max_output_bytes: 1024 * 1024,            // 1 MiB
            max_cpu_seconds: None,
            max_file_read_bytes: 4 * 1024 * 1024, // 4 MiB
        }
    }
}

/// Declarative sandbox rule set loadable from TOML or Markdown (with optional frontmatter).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RuleSet {
    pub name: String,
    pub description: String,
    pub path_allow: Vec<String>,
    pub path_deny: Vec<String>,
    pub command_allow: Vec<String>,
    pub command_deny: Vec<String>,
    pub safe_commands: Vec<String>,
    pub network: NetworkPolicy,
    pub limits: ResourceLimits,
    pub instructions: Vec<String>,
}

impl Default for RuleSet {
    fn default() -> Self {
        Self {
            name: "default".to_owned(),
            description: "Default Sonic sandbox rule set".to_owned(),
            path_allow: vec!["**/*".to_owned()],
            path_deny: vec![
                "**/.env".to_owned(),
                "**/.env.*".to_owned(),
                "**/*.pem".to_owned(),
                "**/*.key".to_owned(),
                "**/.git/objects/**".to_owned(),
            ],
            command_allow: Vec::new(),
            command_deny: vec![
                r"(?i)\brm\s+-rf\s+/".to_owned(),
                r"(?i)\bformat\s+[a-z]:".to_owned(),
                r"(?i)\bshutdown\b".to_owned(),
                r"(?i)\bgit\s+push\b".to_owned(),
                r"(?i)\bgit\s+reset\s+--hard\b".to_owned(),
            ],
            safe_commands: vec![
                r"^(git\s+(status|diff|log|branch|show|rev-parse)\b)".to_owned(),
                r"^(cargo\s+(check|test|clippy|fmt|metadata)\b)".to_owned(),
                r"^(rg|fd|ls|dir|pwd|echo|cat|type)\b".to_owned(),
            ],
            network: NetworkPolicy::Disabled,
            limits: ResourceLimits::default(),
            instructions: Vec::new(),
        }
    }
}

impl RuleSet {
    /// Parses a `RuleSet` from TOML text.
    pub fn from_toml_str(input: &str) -> Result<Self, SandboxError> {
        Ok(toml::from_str(input)?)
    }

    /// Loads a `RuleSet` from a TOML file.
    pub fn from_toml_file(path: &Path) -> Result<Self, SandboxError> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_toml_str(&raw)
    }

    /// Parses a `RuleSet` from a Markdown rules file.
    ///
    /// Supports optional `+++` TOML frontmatter or `---` key/list frontmatter,
    /// and collects Markdown bullet lines into `instructions` (plus explicit
    /// `allow_path:`, `deny_path:`, `allow_cmd:`, `deny_cmd:` directives).
    pub fn from_markdown_str(input: &str) -> Result<Self, SandboxError> {
        let normalized = input.replace("\r\n", "\n");
        let mut rule_set = Self::default();
        let body = if let Some(rest) = normalized.strip_prefix("+++\n")
            && let Some(end) = rest.find("\n+++")
        {
            let frontmatter = &rest[..end];
            rule_set = Self::from_toml_str(frontmatter)?;
            &rest[end + 4..]
        } else if let Some(rest) = normalized.strip_prefix("---\n")
            && let Some(end) = rest.find("\n---")
        {
            let frontmatter = &rest[..end];
            parse_simple_yaml_frontmatter(frontmatter, &mut rule_set);
            &rest[end + 4..]
        } else {
            normalized.as_str()
        };

        for line in body.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let item = trimmed
                .strip_prefix("- ")
                .or_else(|| trimmed.strip_prefix("* "))
                .unwrap_or(trimmed)
                .trim();

            if let Some(glob) = item.strip_prefix("deny_path:") {
                rule_set.path_deny.push(glob.trim().to_owned());
            } else if let Some(glob) = item.strip_prefix("allow_path:") {
                rule_set.path_allow.push(glob.trim().to_owned());
            } else if let Some(pat) = item.strip_prefix("deny_cmd:") {
                rule_set.command_deny.push(pat.trim().to_owned());
            } else if let Some(pat) = item.strip_prefix("allow_cmd:") {
                rule_set.command_allow.push(pat.trim().to_owned());
            } else if !item.is_empty() {
                rule_set.instructions.push(item.to_owned());
            }
        }

        Ok(rule_set)
    }

    /// Loads a `RuleSet` from a Markdown file.
    pub fn from_markdown_file(path: &Path) -> Result<Self, SandboxError> {
        let raw = std::fs::read_to_string(path)?;
        Self::from_markdown_str(&raw)
    }

    /// Merges another rule set on top of this one (additive denies, overrides limits/network).
    pub fn merge(&mut self, other: RuleSet) {
        if !other.name.is_empty() && other.name != "default" {
            self.name = other.name;
        }
        if !other.description.is_empty() {
            self.description = other.description;
        }
        self.path_allow.extend(other.path_allow);
        self.path_deny.extend(other.path_deny);
        self.command_allow.extend(other.command_allow);
        self.command_deny.extend(other.command_deny);
        self.safe_commands.extend(other.safe_commands);
        self.instructions.extend(other.instructions);
        self.network = other.network;
        self.limits = other.limits;
    }
}

fn parse_simple_yaml_frontmatter(frontmatter: &str, rule_set: &mut RuleSet) {
    let mut current_list: Option<&str> = None;
    for line in frontmatter.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(item) = trimmed.strip_prefix("- ") {
            let val = item.trim().trim_matches('"').trim_matches('\'').to_owned();
            match current_list {
                Some("path_allow") => rule_set.path_allow.push(val),
                Some("path_deny") => rule_set.path_deny.push(val),
                Some("command_allow") => rule_set.command_allow.push(val),
                Some("command_deny") => rule_set.command_deny.push(val),
                Some("safe_commands") => rule_set.safe_commands.push(val),
                _ => {}
            }
            continue;
        }
        if let Some((key, val)) = trimmed.split_once(':') {
            let key = key.trim();
            let val = val.trim().trim_matches('"').trim_matches('\'');
            current_list = None;
            match key {
                "name" if !val.is_empty() => rule_set.name = val.to_owned(),
                "description" if !val.is_empty() => rule_set.description = val.to_owned(),
                "path_allow" | "path_deny" | "command_allow" | "command_deny" | "safe_commands"
                    if val.is_empty() =>
                {
                    current_list = Some(key);
                }
                _ => {}
            }
        }
    }
}

/// Evaluation outcome for a command or write action.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyDecision {
    Allow,
    RequireApproval { reason: String },
    Deny { reason: String },
}

/// Structured approval prompt passed to the configured approval callback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    pub action: String,
    pub target: String,
    pub reason: String,
}

/// User or host response to an `ApprovalRequest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApprovalDecision {
    ApproveOnce,
    ApproveSession,
    Deny(String),
}

/// Async approval gate callback type.
pub type ApprovalCallback = Arc<
    dyn Fn(ApprovalRequest) -> Pin<Box<dyn Future<Output = ApprovalDecision> + Send>> + Send + Sync,
>;

/// Compiled, enforceable sandbox policy rooted at a canonicalized workspace directory.
#[derive(Clone)]
pub struct SandboxPolicy {
    workspace_root: PathBuf,
    extra_allowed_roots: Vec<PathBuf>,
    approval_mode: ApprovalMode,
    rules: RuleSet,
    path_allow_set: GlobSet,
    path_deny_set: GlobSet,
    command_allow_re: Vec<Regex>,
    command_deny_re: Vec<Regex>,
    safe_commands_re: Vec<Regex>,
    session_approved_keys: Arc<RwLock<HashSet<String>>>,
}

impl std::fmt::Debug for SandboxPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxPolicy")
            .field("workspace_root", &self.workspace_root)
            .field("extra_allowed_roots", &self.extra_allowed_roots)
            .field("approval_mode", &self.approval_mode)
            .field("rules", &self.rules)
            .finish()
    }
}

impl SandboxPolicy {
    /// Builds a compiled policy anchored at `workspace_root`.
    pub fn new(
        workspace_root: impl AsRef<Path>,
        approval_mode: ApprovalMode,
        rules: RuleSet,
    ) -> Result<Self, SandboxError> {
        let canonical_root = std::fs::canonicalize(workspace_root.as_ref()).map_err(|err| {
            SandboxError::InvalidConfig(format!(
                "workspace root {} cannot be canonicalized: {err}",
                workspace_root.as_ref().display()
            ))
        })?;

        let path_allow_set = compile_globs(&rules.path_allow)?;
        let path_deny_set = compile_globs(&rules.path_deny)?;
        let command_allow_re = compile_regexes(&rules.command_allow)?;
        let command_deny_re = compile_regexes(&rules.command_deny)?;
        let safe_commands_re = compile_regexes(&rules.safe_commands)?;

        Ok(Self {
            workspace_root: canonical_root,
            extra_allowed_roots: Vec::new(),
            approval_mode,
            rules,
            path_allow_set,
            path_deny_set,
            command_allow_re,
            command_deny_re,
            safe_commands_re,
            session_approved_keys: Arc::new(RwLock::new(HashSet::new())),
        })
    }

    /// Adds an additional canonicalized root directory permitted by the path jail.
    pub fn add_allowed_root(&mut self, root: impl AsRef<Path>) -> Result<(), SandboxError> {
        let canonical = std::fs::canonicalize(root.as_ref())?;
        self.extra_allowed_roots.push(canonical);
        Ok(())
    }

    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    #[must_use]
    pub fn extra_allowed_roots(&self) -> &[PathBuf] {
        &self.extra_allowed_roots
    }

    #[must_use]
    pub fn approval_mode(&self) -> ApprovalMode {
        self.approval_mode
    }

    pub fn set_approval_mode(&mut self, mode: ApprovalMode) {
        self.approval_mode = mode;
    }

    #[must_use]
    pub fn rules(&self) -> &RuleSet {
        &self.rules
    }

    #[must_use]
    pub fn limits(&self) -> &ResourceLimits {
        &self.rules.limits
    }

    /// Records a session-level approval key (e.g. `"cmd:cargo test"`).
    pub fn remember_session_approval(&self, key: impl Into<String>) {
        if let Ok(mut guard) = self.session_approved_keys.write() {
            guard.insert(key.into());
        }
    }

    #[must_use]
    pub fn is_session_approved(&self, key: &str) -> bool {
        self.session_approved_keys
            .read()
            .map(|guard| guard.contains(key))
            .unwrap_or(false)
    }

    /// Resolves `raw_path` (relative to `workspace_root` or absolute), enforces strict
    /// canonicalized path-jail containment (including non-existent targets and symlink resolution),
    /// and validates against `path_deny` / `path_allow` globs.
    pub fn resolve_and_check_path(
        &self,
        raw_path: impl AsRef<Path>,
    ) -> Result<PathBuf, SandboxError> {
        let input = raw_path.as_ref();
        let candidate = if input.is_absolute() {
            input.to_path_buf()
        } else {
            self.workspace_root.join(input)
        };

        let resolved = canonicalize_with_nonexistent_tail(&candidate)?;
        let Some(relative_to_root) = self.strip_allowed_root(&resolved) else {
            return Err(SandboxError::PathEscape { path: resolved });
        };

        let rel_posix = to_posix_rel_path(&relative_to_root);
        if !rel_posix.is_empty() && self.path_deny_set.is_match(&rel_posix) {
            return Err(SandboxError::PathDenied {
                path: resolved,
                rule: "path_deny".to_owned(),
            });
        }
        if !self.rules.path_allow.is_empty()
            && !rel_posix.is_empty()
            && !self.path_allow_set.is_match(&rel_posix)
        {
            return Err(SandboxError::PathDenied {
                path: resolved,
                rule: "path_allow".to_owned(),
            });
        }

        Ok(resolved)
    }

    /// Fast zero-syscall path check for an already-canonicalized non-symlink path produced by `WalkDir`
    /// rooted at an already-canonicalized directory.
    pub fn check_canonical_path(&self, canonical_path: &Path) -> Result<(), SandboxError> {
        let Some(relative_to_root) = self.strip_allowed_root(canonical_path) else {
            return Err(SandboxError::PathEscape {
                path: canonical_path.to_path_buf(),
            });
        };

        let rel_posix = to_posix_rel_path(&relative_to_root);
        if !rel_posix.is_empty() && self.path_deny_set.is_match(&rel_posix) {
            return Err(SandboxError::PathDenied {
                path: canonical_path.to_path_buf(),
                rule: "path_deny".to_owned(),
            });
        }
        if !self.rules.path_allow.is_empty()
            && !rel_posix.is_empty()
            && !self.path_allow_set.is_match(&rel_posix)
        {
            return Err(SandboxError::PathDenied {
                path: canonical_path.to_path_buf(),
                rule: "path_allow".to_owned(),
            });
        }

        Ok(())
    }

    /// Evaluates whether writing or deleting a path requires approval under `approval_mode`.
    #[must_use]
    pub fn evaluate_file_write(&self, canonical_path: &Path) -> PolicyDecision {
        let key = format!("write:{}", canonical_path.display());
        if self.is_session_approved(&key) {
            return PolicyDecision::Allow;
        }
        match self.approval_mode {
            ApprovalMode::Ask => PolicyDecision::RequireApproval {
                reason: format!(
                    "Approval mode is Ask; file modification requires confirmation: {}",
                    canonical_path.display()
                ),
            },
            ApprovalMode::AutoSafe | ApprovalMode::FullAuto => PolicyDecision::Allow,
        }
    }

    /// Evaluates a shell/command invocation against deny/allow/safe patterns and `approval_mode`.
    #[must_use]
    pub fn evaluate_command(&self, command: &str) -> PolicyDecision {
        let trimmed = command.trim();
        for re in &self.command_deny_re {
            if re.is_match(trimmed) {
                return PolicyDecision::Deny {
                    reason: format!("matched deny rule `{}`", re.as_str()),
                };
            }
        }

        let key = format!("cmd:{trimmed}");
        if self.is_session_approved(&key) {
            return PolicyDecision::Allow;
        }

        match self.approval_mode {
            ApprovalMode::FullAuto => PolicyDecision::Allow,
            ApprovalMode::AutoSafe => {
                if self.command_allow_re.iter().any(|re| re.is_match(trimmed))
                    || self.safe_commands_re.iter().any(|re| re.is_match(trimmed))
                {
                    PolicyDecision::Allow
                } else {
                    PolicyDecision::RequireApproval {
                        reason: format!("command `{trimmed}` is not in safe_commands allowlist"),
                    }
                }
            }
            ApprovalMode::Ask => PolicyDecision::RequireApproval {
                reason: format!("Approval mode is Ask; command requires confirmation: `{trimmed}`"),
            },
        }
    }

    fn strip_allowed_root(&self, canonical: &Path) -> Option<PathBuf> {
        if let Ok(rel) = canonical.strip_prefix(&self.workspace_root) {
            return Some(rel.to_path_buf());
        }
        for root in &self.extra_allowed_roots {
            if let Ok(rel) = canonical.strip_prefix(root) {
                return Some(rel.to_path_buf());
            }
        }
        None
    }
}

fn compile_globs(patterns: &[String]) -> Result<GlobSet, SandboxError> {
    let mut builder = GlobSetBuilder::new();
    for pat in patterns {
        builder.add(Glob::new(pat)?);
    }
    Ok(builder.build()?)
}

fn compile_regexes(patterns: &[String]) -> Result<Vec<Regex>, SandboxError> {
    patterns
        .iter()
        .map(|pat| Regex::new(pat).map_err(SandboxError::from))
        .collect()
}

fn to_posix_rel_path(rel: &Path) -> String {
    rel.components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

/// Canonicalizes `path` even when its leaf (or multiple trailing segments) does not exist yet.
/// Prevents `..` traversal through non-existent segments by lexically normalizing and walking
/// up to the deepest existing ancestor before canonicalizing and re-appending normal tail segments.
fn canonicalize_with_nonexistent_tail(path: &Path) -> Result<PathBuf, SandboxError> {
    if path.exists() {
        return Ok(std::fs::canonicalize(path)?);
    }

    let mut existing = path.to_path_buf();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();

    while !existing.exists() {
        match existing.file_name() {
            Some(name) => {
                tail.push(name.to_os_string());
                if !existing.pop() {
                    break;
                }
            }
            None => {
                // Handle trailing `..` or `.` components cleanly.
                let normalized = lexically_normalize(path);
                if normalized == existing {
                    return Err(SandboxError::PathEscape {
                        path: path.to_path_buf(),
                    });
                }
                return canonicalize_with_nonexistent_tail(&normalized);
            }
        }
    }

    let mut base = std::fs::canonicalize(&existing)?;
    for seg in tail.into_iter().rev() {
        if seg == ".." {
            base.pop();
        } else if seg != "." {
            base.push(seg);
        }
    }
    Ok(base)
}

fn lexically_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(s) => out.push(s),
        }
    }
    out
}
