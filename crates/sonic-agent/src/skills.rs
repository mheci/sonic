use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::context::estimate_tokens;
use crate::error::AgentError;

/// Recommended maximum line count for `SKILL.md` body before suggesting `references/`.
pub const RECOMMENDED_MAX_SKILL_LINES: usize = 500;

/// Recommended maximum estimated tokens for `SKILL.md` body before suggesting `references/`.
pub const RECOMMENDED_MAX_SKILL_TOKENS: usize = 5_000;

/// Maximum `name` length per `agentskills.io` specification.
pub const MAX_SKILL_NAME_LEN: usize = 64;

/// Maximum `description` length per `agentskills.io` specification.
pub const MAX_SKILL_DESCRIPTION_LEN: usize = 1_024;

/// Maximum `compatibility` length per `agentskills.io` specification.
pub const MAX_SKILL_COMPATIBILITY_LEN: usize = 500;

/// Discovery scope of a `SKILL.md` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillScope {
    Preset,
    User,
    Workspace,
}

/// Ecosystem agent/tool directory an installed skill originated from or targets.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InteropAgent {
    #[default]
    Sonic,
    Agents,
    Claude,
    Cursor,
    GitHub,
    Copilot,
    Gemini,
    OpenCode,
    Custom(String),
}

impl InteropAgent {
    /// Canonical CLI slug for `--agent <name>`.
    #[must_use]
    pub fn slug(&self) -> &str {
        match self {
            Self::Sonic => "sonic",
            Self::Agents => "agents",
            Self::Claude => "claude",
            Self::Cursor => "cursor",
            Self::GitHub => "github",
            Self::Copilot => "copilot",
            Self::Gemini => "gemini",
            Self::OpenCode => "opencode",
            Self::Custom(name) => name.as_str(),
        }
    }

    /// Parses an agent identifier from CLI arguments (e.g. `claude`, `cursor`, `opencode`).
    #[must_use]
    pub fn from_slug(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "sonic" => Self::Sonic,
            "agents" | "universal" => Self::Agents,
            "claude" | "claude-code" => Self::Claude,
            "cursor" => Self::Cursor,
            "github" => Self::GitHub,
            "copilot" | "github-copilot" => Self::Copilot,
            "gemini" | "gemini-cli" => Self::Gemini,
            "opencode" | "open-code" => Self::OpenCode,
            other => Self::Custom(other.to_owned()),
        }
    }

    /// Returns the project-relative skills directory for this agent, if supported.
    #[must_use]
    pub fn project_skills_dir(&self, workspace_root: &Path) -> Option<PathBuf> {
        match self {
            Self::Sonic => Some(workspace_root.join(".sonic").join("skills")),
            Self::Agents => Some(workspace_root.join(".agents").join("skills")),
            Self::Claude => Some(workspace_root.join(".claude").join("skills")),
            Self::Cursor => Some(workspace_root.join(".cursor").join("skills")),
            Self::GitHub | Self::Copilot => Some(workspace_root.join(".github").join("skills")),
            Self::Gemini => Some(workspace_root.join(".gemini").join("skills")),
            Self::OpenCode => Some(workspace_root.join(".opencode").join("skills")),
            Self::Custom(name) => Some(workspace_root.join(format!(".{name}")).join("skills")),
        }
    }

    /// Returns the global (home-relative) skills directory for this agent.
    #[must_use]
    pub fn global_skills_dir(&self, home_dir: &Path) -> PathBuf {
        match self {
            Self::Sonic => home_dir.join(".sonic").join("skills"),
            Self::Agents => home_dir.join(".agents").join("skills"),
            Self::Claude => home_dir.join(".claude").join("skills"),
            Self::Cursor => home_dir.join(".cursor").join("skills"),
            Self::GitHub | Self::Copilot => home_dir.join(".copilot").join("skills"),
            Self::Gemini => home_dir.join(".gemini").join("skills"),
            Self::OpenCode => home_dir.join(".config").join("opencode").join("skills"),
            Self::Custom(name) => home_dir.join(format!(".{name}")).join("skills"),
        }
    }
}

/// Origin details describing which scope and ecosystem root provided a discovered skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillOrigin {
    pub scope: SkillScope,
    pub agent: InteropAgent,
    pub root_path: PathBuf,
}

impl Default for SkillOrigin {
    fn default() -> Self {
        Self {
            scope: SkillScope::Workspace,
            agent: InteropAgent::Sonic,
            root_path: PathBuf::new(),
        }
    }
}

/// Parsed YAML frontmatter metadata from a `SKILL.md` file (backwards-compatible core fields).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct SkillMetadata {
    pub name: String,
    pub description: String,
    pub tags: Vec<String>,
    pub triggers: Vec<String>,
    pub version: Option<String>,
    pub author: Option<String>,
    pub allowed_tools: Vec<String>,
}

/// Full `agentskills.io`-compliant `SKILL.md` frontmatter specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct AgentSkillFrontmatter {
    pub name: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compatibility: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_tools: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub author: Option<String>,
    /// When `true`, the skill is never auto-triggered by prompt matching and requires explicit invocation.
    #[serde(default)]
    pub manual_only: bool,
    /// Unknown top-level frontmatter keys preserved for validation warnings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown_fields: Vec<String>,
}

impl AgentSkillFrontmatter {
    /// Projects into the compact `SkillMetadata` view.
    #[must_use]
    pub fn to_skill_metadata(&self) -> SkillMetadata {
        SkillMetadata {
            name: self.name.clone(),
            description: self.description.clone(),
            tags: self.tags.clone(),
            triggers: self.triggers.clone(),
            version: self
                .version
                .clone()
                .or_else(|| self.metadata.get("version").cloned()),
            author: self
                .author
                .clone()
                .or_else(|| self.metadata.get("author").cloned()),
            allowed_tools: self.allowed_tools.clone(),
        }
    }

    /// Constructs full frontmatter from compact `SkillMetadata`.
    #[must_use]
    pub fn from_skill_metadata(meta: &SkillMetadata) -> Self {
        let mut extra = BTreeMap::new();
        if let Some(ref author) = meta.author {
            extra.insert("author".to_owned(), author.clone());
        }
        if let Some(ref version) = meta.version {
            extra.insert("version".to_owned(), version.clone());
        }
        Self {
            name: meta.name.clone(),
            description: meta.description.clone(),
            license: None,
            compatibility: None,
            metadata: extra,
            allowed_tools: meta.allowed_tools.clone(),
            tags: meta.tags.clone(),
            triggers: meta.triggers.clone(),
            version: meta.version.clone(),
            author: meta.author.clone(),
            manual_only: false,
            unknown_fields: Vec::new(),
        }
    }
}

/// Kind of auxiliary file bundled alongside `SKILL.md` (`scripts/`, `references/`, `assets/`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillResourceKind {
    Script,
    Reference,
    Asset,
}

/// Metadata for a bundled file inside `scripts/`, `references/`, or `assets/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillResourceFile {
    pub kind: SkillResourceKind,
    pub relative_path: PathBuf,
    pub full_path: PathBuf,
    pub size_bytes: u64,
}

/// On-demand discoverable resource inventory for a skill directory.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SkillResources {
    pub scripts: Vec<SkillResourceFile>,
    pub references: Vec<SkillResourceFile>,
    pub assets: Vec<SkillResourceFile>,
}

impl SkillResources {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scripts.is_empty() && self.references.is_empty() && self.assets.is_empty()
    }

    #[must_use]
    pub fn total_files(&self) -> usize {
        self.scripts.len() + self.references.len() + self.assets.len()
    }
}

/// Severity of a `skills-ref` validation diagnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationSeverity {
    Error,
    Warning,
}

/// Single diagnostic produced by `validate_skill_frontmatter` or `validate_skill_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillValidationIssue {
    pub severity: ValidationSeverity,
    pub field: String,
    pub message: String,
}

/// Complete `skills-ref`-style validation report for a skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillValidationReport {
    pub valid: bool,
    pub errors: Vec<SkillValidationIssue>,
    pub warnings: Vec<SkillValidationIssue>,
    pub line_count: usize,
    pub token_estimate: usize,
    pub resources: SkillResources,
}

/// Single test case for evaluating whether prompts trigger the intended skills.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillTriggerCase {
    pub prompt: String,
    pub expected_skills: Vec<String>,
    #[serde(default)]
    pub forbidden_skills: Vec<String>,
}

/// Evaluation outcome for one trigger prompt case.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillTriggerCaseResult {
    pub prompt: String,
    pub matched_skills: Vec<String>,
    pub false_positives: Vec<String>,
    pub false_negatives: Vec<String>,
    pub passed: bool,
}

/// Aggregate precision/recall/F1 report returned by `evaluate_skill_triggers`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkillTriggerEvalReport {
    pub total_cases: usize,
    pub passed_cases: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub results: Vec<SkillTriggerCaseResult>,
}

/// Scored skill match returned by smart intent/trigger recognition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillMatch {
    pub id: String,
    pub score: u32,
    pub reason: String,
    pub explicit_slash: bool,
}

/// Entry parsed from `~/.agents/.skill-lock.json` written by `npx skills`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct AgentsSkillLockEntry {
    #[serde(default)]
    pub source: String,
    #[serde(default, rename = "sourceType")]
    pub source_type: String,
    #[serde(default, rename = "sourceUrl")]
    pub source_url: String,
    #[serde(default, rename = "skillPath")]
    pub skill_path: String,
    #[serde(default, rename = "skillFolderHash")]
    pub skill_folder_hash: String,
    #[serde(default, rename = "pluginName")]
    pub plugin_name: String,
    #[serde(default)]
    pub commit: String,
    #[serde(default, rename = "installedAt")]
    pub installed_at: String,
    #[serde(default, rename = "updatedAt")]
    pub updated_at: String,
}

#[derive(Debug, Deserialize, Default)]
struct AgentsSkillLockDoc {
    #[serde(default)]
    skills: BTreeMap<String, AgentsSkillLockEntry>,
}

/// Reads `~/.agents/.skill-lock.json` (generated by `npx skills`) if present.
#[must_use]
pub fn read_agents_skill_lock(home_dir: &Path) -> BTreeMap<String, AgentsSkillLockEntry> {
    let lock_path = home_dir.join(".agents").join(".skill-lock.json");
    let Ok(raw) = std::fs::read_to_string(&lock_path) else {
        return BTreeMap::new();
    };
    serde_json::from_str::<AgentsSkillLockDoc>(&raw)
        .map(|doc| doc.skills)
        .unwrap_or_default()
}

/// Complete skill entry managed by `SkillManager`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Skill {
    pub id: String,
    pub metadata: SkillMetadata,
    pub body: String,
    pub source_path: PathBuf,
    pub scope: SkillScope,
    pub enabled: bool,
    pub pinned: bool,
    pub token_estimate: usize,
    #[serde(default)]
    pub frontmatter: AgentSkillFrontmatter,
    #[serde(default)]
    pub origin: SkillOrigin,
    #[serde(default)]
    pub manual_only: bool,
}

impl Skill {
    /// Returns the skill's root directory containing `SKILL.md`.
    #[must_use]
    pub fn skill_dir(&self) -> Option<&Path> {
        self.source_path.parent()
    }

    /// Discovers bundled `scripts/`, `references/`, and `assets/` on demand.
    pub fn discover_resources(&self) -> Result<SkillResources, AgentError> {
        let Some(dir) = self.skill_dir() else {
            return Ok(SkillResources::default());
        };
        discover_skill_resources(dir)
    }

    /// Reads a bundled resource file on demand (path-jailed to the skill directory).
    pub fn read_resource(&self, relative_path: impl AsRef<Path>) -> Result<String, AgentError> {
        let dir = self.skill_dir().ok_or_else(|| {
            AgentError::Skill(format!("skill `{}` has no parent directory", self.id))
        })?;
        read_skill_resource(dir, relative_path.as_ref())
    }
}

/// Auto-discovers, manages, progressively discloses, validates, and distills `SKILL.md` files.
#[derive(Debug, Clone, Default)]
pub struct SkillManager {
    skills: HashMap<String, Skill>,
    search_roots: Vec<(SkillScope, InteropAgent, PathBuf)>,
}

impl SkillManager {
    /// Creates an empty `SkillManager`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures canonical & workspace interop discovery paths:
    /// `presets/skills`, `~/.sonic/skills`, and workspace interop dirs
    /// (`.agents/skills`, `.claude/skills`, `.cursor/skills`, `.github/skills`, `.gemini/skills`, `.sonic/skills`).
    #[must_use]
    pub fn with_default_roots(workspace_root: &Path, presets_dir: Option<&Path>) -> Self {
        let mut mgr = Self::new();
        if let Some(presets) = presets_dir {
            mgr.add_typed_search_root(
                SkillScope::Preset,
                InteropAgent::Sonic,
                presets.join("skills"),
            );
        } else {
            mgr.add_typed_search_root(
                SkillScope::Preset,
                InteropAgent::Sonic,
                workspace_root.join("presets").join("skills"),
            );
        }
        if let Some(home) = dirs::home_dir() {
            mgr.add_typed_search_root(
                SkillScope::User,
                InteropAgent::Sonic,
                home.join(".sonic").join("skills"),
            );
        }
        // Workspace interop roots first, then canonical `.sonic/skills` last so canonical wins.
        for agent in [
            InteropAgent::Agents,
            InteropAgent::Claude,
            InteropAgent::Cursor,
            InteropAgent::GitHub,
            InteropAgent::Gemini,
            InteropAgent::Sonic,
        ] {
            if let Some(dir) = agent.project_skills_dir(workspace_root) {
                mgr.add_typed_search_root(SkillScope::Workspace, agent, dir);
            }
        }
        mgr
    }

    /// Configures ALL canonical + project interop + global interop roots using an explicit `home_dir`.
    ///
    /// Precedence (later entries override earlier ones on matching skill ID):
    /// 1. `presets/skills`
    /// 2. Global interop (`~/.agents/skills`, `~/.claude/skills`, `~/.cursor/skills`, `~/.copilot/skills`, `~/.gemini/skills`, `~/.config/opencode/skills`)
    /// 3. Global canonical (`~/.sonic/skills`)
    /// 4. Project interop (`.agents/skills`, `.claude/skills`, `.cursor/skills`, `.github/skills`, `.gemini/skills`)
    /// 5. Project canonical (`.sonic/skills`)
    #[must_use]
    pub fn with_full_interop_roots(
        workspace_root: &Path,
        home_dir: Option<&Path>,
        presets_dir: Option<&Path>,
    ) -> Self {
        let mut mgr = Self::new();
        if let Some(presets) = presets_dir {
            mgr.add_typed_search_root(
                SkillScope::Preset,
                InteropAgent::Sonic,
                presets.join("skills"),
            );
        } else {
            mgr.add_typed_search_root(
                SkillScope::Preset,
                InteropAgent::Sonic,
                workspace_root.join("presets").join("skills"),
            );
        }

        let resolved_home = home_dir.map(Path::to_path_buf).or_else(dirs::home_dir);
        if let Some(home) = resolved_home {
            for agent in [
                InteropAgent::Claude,
                InteropAgent::Cursor,
                InteropAgent::Copilot,
                InteropAgent::Gemini,
                InteropAgent::OpenCode,
                InteropAgent::Agents,
                InteropAgent::Sonic,
            ] {
                let dir = agent.global_skills_dir(&home);
                mgr.add_typed_search_root(SkillScope::User, agent, dir);
            }
        }

        for agent in [
            InteropAgent::Agents,
            InteropAgent::Claude,
            InteropAgent::Cursor,
            InteropAgent::GitHub,
            InteropAgent::Gemini,
            InteropAgent::Sonic,
        ] {
            if let Some(dir) = agent.project_skills_dir(workspace_root) {
                mgr.add_typed_search_root(SkillScope::Workspace, agent, dir);
            }
        }
        mgr
    }

    pub fn add_search_root(&mut self, scope: SkillScope, path: PathBuf) {
        self.search_roots.push((scope, InteropAgent::Sonic, path));
    }

    pub fn add_typed_search_root(&mut self, scope: SkillScope, agent: InteropAgent, path: PathBuf) {
        self.search_roots.push((scope, agent, path));
    }

    /// Returns all configured `(scope, agent, path)` discovery roots.
    #[must_use]
    pub fn search_roots(&self) -> &[(SkillScope, InteropAgent, PathBuf)] {
        &self.search_roots
    }

    /// Scans all registered search roots for `SKILL.md` files (following symlinks and Windows
    /// NTFS junctions safely with cycle protection) and loads/reloads them.
    pub fn discover(&mut self) -> Result<usize, AgentError> {
        let mut discovered = 0usize;
        for (scope, agent, root) in self.search_roots.clone() {
            if !root.exists() {
                continue;
            }
            let mut visited_dirs = HashSet::new();
            let mut found_files = Vec::new();
            collect_skill_md_files(&root, 0, 4, &mut visited_dirs, &mut found_files);
            found_files.sort();
            for skill_md_path in found_files {
                let origin = SkillOrigin {
                    scope,
                    agent: agent.clone(),
                    root_path: root.clone(),
                };
                let Ok(skill) = load_skill_file(&skill_md_path, scope, origin) else {
                    continue;
                };
                let prev = self.skills.get(&skill.id);
                let enabled = prev.map(|s| s.enabled).unwrap_or(true);
                let pinned = prev.map(|s| s.pinned).unwrap_or(false);
                let mut final_skill = skill;
                final_skill.enabled = enabled;
                final_skill.pinned = pinned;
                self.skills.insert(final_skill.id.clone(), final_skill);
                discovered += 1;
            }
        }
        Ok(discovered)
    }

    /// Lists all loaded skills sorted by pinned status then ID.
    #[must_use]
    pub fn list(&self) -> Vec<&Skill> {
        let mut list: Vec<&Skill> = self.skills.values().collect();
        list.sort_by(|a, b| b.pinned.cmp(&a.pinned).then_with(|| a.id.cmp(&b.id)));
        list
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<&Skill> {
        self.skills.get(id)
    }

    /// Enables or disables a skill for the current session.
    pub fn toggle_skill(&mut self, id: &str, enabled: bool) -> Result<(), AgentError> {
        let skill = self
            .skills
            .get_mut(id)
            .ok_or_else(|| AgentError::Skill(format!("skill not found: {id}")))?;
        skill.enabled = enabled;
        Ok(())
    }

    /// Pins or unpins a skill (pinned skills are always expanded into the active context).
    pub fn pin_skill(&mut self, id: &str, pinned: bool) -> Result<(), AgentError> {
        let skill = self
            .skills
            .get_mut(id)
            .ok_or_else(|| AgentError::Skill(format!("skill not found: {id}")))?;
        skill.pinned = pinned;
        Ok(())
    }

    /// Sets or clears the `manual_only` flag on a loaded skill.
    pub fn set_manual_only(&mut self, id: &str, manual_only: bool) -> Result<(), AgentError> {
        let skill = self
            .skills
            .get_mut(id)
            .ok_or_else(|| AgentError::Skill(format!("skill not found: {id}")))?;
        skill.manual_only = manual_only;
        skill.frontmatter.manual_only = manual_only;
        Ok(())
    }

    /// Creates a new `SKILL.md` on disk and registers it in memory.
    pub fn create_skill(
        &mut self,
        target_dir: &Path,
        scope: SkillScope,
        metadata: SkillMetadata,
        body: impl Into<String>,
    ) -> Result<Skill, AgentError> {
        let fm = AgentSkillFrontmatter::from_skill_metadata(&metadata);
        self.create_agent_skill(target_dir, scope, InteropAgent::Sonic, fm, body)
    }

    /// Creates a new `agentskills.io`-compliant `SKILL.md` on disk and registers it in memory.
    pub fn create_agent_skill(
        &mut self,
        target_dir: &Path,
        scope: SkillScope,
        agent: InteropAgent,
        frontmatter: AgentSkillFrontmatter,
        body: impl Into<String>,
    ) -> Result<Skill, AgentError> {
        let slug = sanitize_skill_id(&frontmatter.name);
        if slug.is_empty() {
            return Err(AgentError::Skill("skill name cannot be empty".to_owned()));
        }
        let skill_dir = target_dir.join(&slug);
        std::fs::create_dir_all(&skill_dir)?;
        let path = skill_dir.join("SKILL.md");
        let body_str = body.into();
        let serialized = serialize_agent_skill_md(&frontmatter, &body_str);
        std::fs::write(&path, &serialized)?;

        let metadata = frontmatter.to_skill_metadata();
        let manual_only = frontmatter.manual_only;
        let skill = Skill {
            id: slug.clone(),
            metadata,
            token_estimate: estimate_tokens(&body_str),
            body: body_str,
            source_path: path,
            scope,
            enabled: true,
            pinned: false,
            frontmatter,
            origin: SkillOrigin {
                scope,
                agent,
                root_path: target_dir.to_path_buf(),
            },
            manual_only,
        };
        self.skills.insert(slug, skill.clone());
        Ok(skill)
    }

    /// Updates an existing skill's metadata/body both in memory and on disk.
    pub fn update_skill(
        &mut self,
        id: &str,
        metadata: SkillMetadata,
        body: impl Into<String>,
    ) -> Result<Skill, AgentError> {
        let existing = self
            .skills
            .get_mut(id)
            .ok_or_else(|| AgentError::Skill(format!("skill not found: {id}")))?;
        let body_str = body.into();
        let mut fm = AgentSkillFrontmatter::from_skill_metadata(&metadata);
        fm.license = existing.frontmatter.license.clone();
        fm.compatibility = existing.frontmatter.compatibility.clone();
        fm.manual_only = existing.manual_only;
        let serialized = serialize_agent_skill_md(&fm, &body_str);
        std::fs::write(&existing.source_path, serialized)?;
        existing.metadata = metadata;
        existing.frontmatter = fm;
        existing.token_estimate = estimate_tokens(&body_str);
        existing.body = body_str;
        Ok(existing.clone())
    }

    /// Deletes a skill from memory and removes its `SKILL.md` file.
    pub fn delete_skill(&mut self, id: &str) -> Result<bool, AgentError> {
        let Some(removed) = self.skills.remove(id) else {
            return Ok(false);
        };
        if removed.source_path.exists() {
            std::fs::remove_file(&removed.source_path)?;
        }
        Ok(true)
    }

    /// Progressive disclosure Level 1: compact catalog (`name: description`) of enabled skills.
    #[must_use]
    pub fn index_prompt(&self) -> String {
        let mut lines = Vec::new();
        for skill in self.list() {
            if !skill.enabled || skill.manual_only {
                continue;
            }
            lines.push(format!(
                "- `{}`: {}",
                skill.metadata.name, skill.metadata.description
            ));
        }
        lines.join("\n")
    }

    /// Parses an explicit `/<skill-name> [args]` slash invocation from a user prompt.
    #[must_use]
    pub fn parse_slash_skill_invocation(&self, prompt: &str) -> Option<(&Skill, String)> {
        let trimmed = prompt.trim();
        let rest = trimmed.strip_prefix('/')?;
        let mut parts = rest.splitn(2, |c: char| c.is_whitespace());
        let raw_cmd = parts.next()?.trim();
        if raw_cmd.is_empty() {
            return None;
        }
        let slug = sanitize_skill_id(raw_cmd);
        let remainder = parts.next().unwrap_or("").trim().to_owned();
        if let Some(skill) = self.skills.get(&slug)
            && skill.enabled
        {
            return Some((skill, remainder));
        }
        let lower = raw_cmd.to_ascii_lowercase();
        self.skills
            .values()
            .find(|s| s.enabled && s.metadata.name.eq_ignore_ascii_case(&lower))
            .map(|s| (s, remainder))
    }

    /// Smart intent & trigger skill matcher combining explicit `/skill` syntax, pinned skills,
    /// frontmatter triggers/tags, and weighted semantic keyword overlap against `description`
    /// and `SKILL.md` instructions.
    #[must_use]
    pub fn match_skills_scored(&self, user_query: &str, max_results: usize) -> Vec<SkillMatch> {
        let mut results: Vec<SkillMatch> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        // 1. Explicit `/skill` invocation anywhere at start of prompt
        if let Some((skill, _)) = self.parse_slash_skill_invocation(user_query) {
            seen.insert(skill.id.clone());
            results.push(SkillMatch {
                id: skill.id.clone(),
                score: 1000,
                reason: format!("invoked via /{}", skill.id),
                explicit_slash: true,
            });
        }

        // 2. Pinned skills are always active
        for skill in self.list() {
            if skill.enabled && skill.pinned && seen.insert(skill.id.clone()) {
                results.push(SkillMatch {
                    id: skill.id.clone(),
                    score: 900,
                    reason: "pinned for session".to_owned(),
                    explicit_slash: false,
                });
            }
        }

        // 3. Score remaining enabled non-manual_only skills (ignore `@path/to/file` mentions so
        //    file paths don't falsely trigger skills whose names happen to match folder names)
        let stripped_query: String = user_query
            .split_whitespace()
            .filter(|tok| !tok.starts_with('@'))
            .collect::<Vec<_>>()
            .join(" ");
        let lower = stripped_query.to_ascii_lowercase();
        let query_tokens = extract_meaningful_tokens(&lower);
        let mut scored_auto: Vec<SkillMatch> = Vec::new();

        for skill in self.list() {
            if !skill.enabled || skill.manual_only || seen.contains(&skill.id) {
                continue;
            }
            let mut score = 0u32;
            let mut reason = String::new();

            let id_lower = skill.id.to_ascii_lowercase();
            let id_spaced = id_lower.replace('-', " ");
            let name_lower = skill.metadata.name.to_ascii_lowercase();

            if contains_phrase(&lower, &format!("/{id_lower}")) {
                score = score.saturating_add(500);
                reason = format!("mentioned /{id_lower}");
            } else if id_lower.len() >= 4
                && (contains_phrase(&lower, &id_lower) || contains_phrase(&lower, &id_spaced))
            {
                score = score.saturating_add(140);
                reason = format!("matched skill name `{}`", skill.id);
            } else if name_lower.len() >= 4 && contains_phrase(&lower, &name_lower) {
                score = score.saturating_add(130);
                reason = format!("matched skill `{}`", skill.metadata.name);
            }

            for trig in &skill.metadata.triggers {
                let tl = trig.trim().to_ascii_lowercase();
                if tl.len() >= 3 && contains_phrase(&lower, &tl) {
                    score = score.saturating_add(110);
                    if reason.is_empty() {
                        reason = format!("matched trigger `{trig}`");
                    }
                }
            }

            for tag in &skill.metadata.tags {
                let tl = tag.trim().to_ascii_lowercase();
                if tl.len() >= 3 && contains_phrase(&lower, &tl) {
                    score = score.saturating_add(65);
                    if reason.is_empty() {
                        reason = format!("matched tag `{tag}`");
                    }
                }
            }

            // Smart description + SKILL.md trigger-clause semantic token overlap
            if !query_tokens.is_empty() {
                let desc_lower = skill.metadata.description.to_ascii_lowercase();
                let desc_tokens = extract_meaningful_tokens(&desc_lower);
                let id_tokens = extract_meaningful_tokens(&id_spaced);
                let mut overlap_terms: Vec<&str> = Vec::new();
                let mut token_score = 0u32;

                for qt in &query_tokens {
                    if id_tokens.contains(qt) {
                        token_score = token_score.saturating_add(28);
                        overlap_terms.push(qt.as_str());
                    } else if desc_tokens.contains(qt) {
                        token_score = token_score.saturating_add(18);
                        overlap_terms.push(qt.as_str());
                    }
                }

                // Bonus if query matches a quoted phrase inside `description` (e.g. "debug this")
                for quoted in extract_quoted_phrases(&desc_lower) {
                    if quoted.len() >= 4 && lower.contains(&quoted) {
                        token_score = token_score.saturating_add(95);
                        if reason.is_empty() {
                            reason = format!("matched instruction phrase \"{quoted}\"");
                        }
                    }
                }

                // Require at least 2 overlapping meaningful terms (or a strong phrase) to avoid false positives
                if token_score >= 48 && (overlap_terms.len() >= 2 || token_score >= 90) {
                    score = score.saturating_add(token_score);
                    if reason.is_empty() {
                        let sample: Vec<&str> = overlap_terms.into_iter().take(3).collect();
                        reason = format!("auto-recognized ({})", sample.join(", "));
                    }
                }
            }

            if score >= 55 {
                scored_auto.push(SkillMatch {
                    id: skill.id.clone(),
                    score,
                    reason,
                    explicit_slash: false,
                });
            }
        }

        scored_auto.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
        let remaining = max_results.saturating_sub(results.len());
        results.extend(scored_auto.into_iter().take(remaining));
        results
    }

    /// Matches enabled, non-`manual_only` skills whose triggers, tags, description keywords, or name appear in `user_query`.
    #[must_use]
    pub fn match_relevant_skills(&self, user_query: &str) -> Vec<String> {
        let lower = user_query.to_lowercase();
        let mut matched = Vec::new();
        for skill in self.list() {
            if !skill.enabled {
                continue;
            }
            if skill.pinned {
                matched.push(skill.id.clone());
                continue;
            }
            if skill.manual_only {
                continue;
            }
            let hit = lower.contains(&skill.id.to_lowercase())
                || lower.contains(&skill.metadata.name.to_lowercase())
                || skill
                    .metadata
                    .triggers
                    .iter()
                    .any(|t| !t.is_empty() && lower.contains(&t.to_lowercase()))
                || skill
                    .metadata
                    .tags
                    .iter()
                    .any(|t| !t.is_empty() && lower.contains(&t.to_lowercase()));
            if hit {
                matched.push(skill.id.clone());
            }
        }
        matched
    }

    /// Progressive disclosure Level 2: renders full bodies for pinned + explicitly requested skill IDs.
    #[must_use]
    pub fn expanded_prompt(&self, active_ids: &[String]) -> String {
        let requested: HashSet<&str> = active_ids.iter().map(String::as_str).collect();
        let mut sections = Vec::new();
        for skill in self.list() {
            if !skill.enabled {
                continue;
            }
            if skill.pinned || requested.contains(skill.id.as_str()) {
                sections.push(format!(
                    "## Skill: {}\n{}\n",
                    skill.metadata.name,
                    skill.body.trim()
                ));
            }
        }
        sections.join("\n")
    }

    /// Hermes-style one-click skill distillation from a session transcript into a reusable `SKILL.md`.
    pub fn distill_session_to_skill(
        &mut self,
        name: &str,
        description: &str,
        transcript: &[(String, String)],
        target_dir: &Path,
        scope: SkillScope,
    ) -> Result<Skill, AgentError> {
        let mut commands = Vec::new();
        let mut steps = Vec::new();
        let mut constraints = Vec::new();

        for (role, text) in transcript {
            for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                if line.starts_with("cargo ")
                    || line.starts_with("git ")
                    || line.starts_with("cmake ")
                    || line.starts_with("bun ")
                    || line.starts_with("uv ")
                {
                    if !commands.contains(&line.to_owned()) {
                        commands.push(line.to_owned());
                    }
                } else if line.to_lowercase().contains("never ")
                    || line.to_lowercase().contains("must ")
                {
                    if constraints.len() < 8 {
                        constraints.push(line.to_owned());
                    }
                } else if role == "assistant" && line.len() > 24 && steps.len() < 10 {
                    steps.push(line.to_owned());
                }
            }
        }

        let mut body = format!("# {name}\n\n## Purpose\n{description}\n\n## Workflow Steps\n");
        if steps.is_empty() {
            body.push_str("1. Inspect the workspace and gather relevant context.\n");
            body.push_str("2. Apply minimal, verified changes.\n");
            body.push_str("3. Run build, lint, and test checks.\n");
        } else {
            for (i, step) in steps.iter().enumerate() {
                body.push_str(&format!("{}. {step}\n", i + 1));
            }
        }

        if !commands.is_empty() {
            body.push_str("\n## Verification Commands\n```bash\n");
            for cmd in &commands {
                body.push_str(cmd);
                body.push('\n');
            }
            body.push_str("```\n");
        }

        if !constraints.is_empty() {
            body.push_str("\n## Guardrails\n");
            for c in &constraints {
                body.push_str(&format!("- {c}\n"));
            }
        }

        let metadata = SkillMetadata {
            name: name.to_owned(),
            description: description.to_owned(),
            tags: vec!["distilled".to_owned(), "workflow".to_owned()],
            triggers: vec![sanitize_skill_id(name)],
            version: Some("1.0.0".to_owned()),
            author: Some("sonic-distiller".to_owned()),
            allowed_tools: Vec::new(),
        };

        self.create_skill(target_dir, scope, metadata, body)
    }
}

/// Evaluates skill trigger precision, recall, and F1 against a benchmark suite of prompts.
#[must_use]
pub fn evaluate_skill_triggers(
    mgr: &SkillManager,
    cases: &[SkillTriggerCase],
) -> SkillTriggerEvalReport {
    let mut results = Vec::with_capacity(cases.len());
    let mut passed_cases = 0usize;
    let mut true_positives = 0usize;
    let mut total_false_positives = 0usize;
    let mut total_false_negatives = 0usize;

    for case in cases {
        let matched = mgr.match_relevant_skills(&case.prompt);
        let matched_set: HashSet<&str> = matched.iter().map(String::as_str).collect();
        let expected_set: HashSet<&str> = case.expected_skills.iter().map(String::as_str).collect();
        let forbidden_set: HashSet<&str> =
            case.forbidden_skills.iter().map(String::as_str).collect();

        let mut false_negatives = Vec::new();
        for exp in &case.expected_skills {
            if matched_set.contains(exp.as_str()) {
                true_positives += 1;
            } else {
                false_negatives.push(exp.clone());
                total_false_negatives += 1;
            }
        }

        let mut false_positives = Vec::new();
        for got in &matched {
            if !expected_set.contains(got.as_str())
                && (forbidden_set.is_empty() || forbidden_set.contains(got.as_str()))
            {
                false_positives.push(got.clone());
                total_false_positives += 1;
            }
        }

        let passed = false_negatives.is_empty() && false_positives.is_empty();
        if passed {
            passed_cases += 1;
        }

        results.push(SkillTriggerCaseResult {
            prompt: case.prompt.clone(),
            matched_skills: matched,
            false_positives,
            false_negatives,
            passed,
        });
    }

    let precision = if true_positives + total_false_positives == 0 {
        1.0
    } else {
        true_positives as f64 / (true_positives + total_false_positives) as f64
    };
    let recall = if true_positives + total_false_negatives == 0 {
        1.0
    } else {
        true_positives as f64 / (true_positives + total_false_negatives) as f64
    };
    let f1 = if (precision + recall) == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };

    SkillTriggerEvalReport {
        total_cases: cases.len(),
        passed_cases,
        precision,
        recall,
        f1,
        results,
    }
}

/// Discovers bundled `scripts/`, `references/`, and `assets/` files inside `skill_dir`.
pub fn discover_skill_resources(skill_dir: &Path) -> Result<SkillResources, AgentError> {
    let mut resources = SkillResources::default();
    let specs = [
        ("scripts", SkillResourceKind::Script),
        ("references", SkillResourceKind::Reference),
        ("assets", SkillResourceKind::Asset),
    ];

    for (subdir, kind) in specs {
        let root = skill_dir.join(subdir);
        if !root.is_dir() {
            continue;
        }
        let mut bucket = Vec::new();
        for entry in WalkDir::new(&root)
            .max_depth(6)
            .into_iter()
            .filter_map(Result::ok)
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let full_path = entry.path().to_path_buf();
            let relative_path = full_path
                .strip_prefix(skill_dir)
                .unwrap_or(&full_path)
                .to_path_buf();
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            bucket.push(SkillResourceFile {
                kind,
                relative_path,
                full_path,
                size_bytes,
            });
        }
        bucket.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
        match kind {
            SkillResourceKind::Script => resources.scripts = bucket,
            SkillResourceKind::Reference => resources.references = bucket,
            SkillResourceKind::Asset => resources.assets = bucket,
        }
    }

    Ok(resources)
}

/// Reads a file inside `skill_dir` (`scripts/`, `references/`, or `assets/`) while blocking path traversal.
pub fn read_skill_resource(skill_dir: &Path, relative_path: &Path) -> Result<String, AgentError> {
    if relative_path.is_absolute()
        || relative_path.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(AgentError::Skill(format!(
            "invalid skill resource path (traversal disallowed): {}",
            relative_path.display()
        )));
    }
    let full_path = skill_dir.join(relative_path);
    if !full_path.is_file() {
        return Err(AgentError::Skill(format!(
            "skill resource not found: {}",
            relative_path.display()
        )));
    }
    Ok(std::fs::read_to_string(full_path)?)
}

/// Validates a `SKILL.md` frontmatter + body according to `agentskills.io` / `skills-ref` rules.
#[must_use]
pub fn validate_skill_frontmatter(
    fm: &AgentSkillFrontmatter,
    body: &str,
    parent_folder_name: Option<&str>,
    resources: SkillResources,
) -> SkillValidationReport {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    // 1. Validate `name`
    let name = fm.name.trim();
    if name.is_empty() {
        errors.push(SkillValidationIssue {
            severity: ValidationSeverity::Error,
            field: "name".to_owned(),
            message: "required `name` field is empty".to_owned(),
        });
    } else {
        if name.len() > MAX_SKILL_NAME_LEN {
            errors.push(SkillValidationIssue {
                severity: ValidationSeverity::Error,
                field: "name".to_owned(),
                message: format!(
                    "`name` exceeds maximum length of {MAX_SKILL_NAME_LEN} characters (got {})",
                    name.len()
                ),
            });
        }
        if !is_valid_agent_skill_name(name) {
            errors.push(SkillValidationIssue {
                severity: ValidationSeverity::Error,
                field: "name".to_owned(),
                message: format!(
                    "`name` `{name}` must use lowercase ASCII letters, digits, and single hyphens without leading/trailing hyphens"
                ),
            });
        }
        if let Some(folder) = parent_folder_name
            && folder != name
        {
            errors.push(SkillValidationIssue {
                severity: ValidationSeverity::Error,
                field: "name".to_owned(),
                message: format!("`name` `{name}` does not match parent directory name `{folder}`"),
            });
        }
    }

    // 2. Validate `description`
    let desc = fm.description.trim();
    if desc.is_empty() {
        errors.push(SkillValidationIssue {
            severity: ValidationSeverity::Error,
            field: "description".to_owned(),
            message: "required `description` field is empty".to_owned(),
        });
    } else {
        if desc.len() > MAX_SKILL_DESCRIPTION_LEN {
            errors.push(SkillValidationIssue {
                severity: ValidationSeverity::Error,
                field: "description".to_owned(),
                message: format!(
                    "`description` exceeds maximum length of {MAX_SKILL_DESCRIPTION_LEN} characters (got {})",
                    desc.len()
                ),
            });
        }
        if desc.len() < 16 {
            warnings.push(SkillValidationIssue {
                severity: ValidationSeverity::Warning,
                field: "description".to_owned(),
                message: "`description` is very short; include both what the skill does and when to trigger it".to_owned(),
            });
        }
    }

    // 3. Validate `compatibility`
    if let Some(ref compat) = fm.compatibility {
        if compat.trim().is_empty() {
            warnings.push(SkillValidationIssue {
                severity: ValidationSeverity::Warning,
                field: "compatibility".to_owned(),
                message: "`compatibility` is present but empty".to_owned(),
            });
        } else if compat.len() > MAX_SKILL_COMPATIBILITY_LEN {
            errors.push(SkillValidationIssue {
                severity: ValidationSeverity::Error,
                field: "compatibility".to_owned(),
                message: format!(
                    "`compatibility` exceeds maximum length of {MAX_SKILL_COMPATIBILITY_LEN} characters (got {})",
                    compat.len()
                ),
            });
        }
    }

    // 4. Warn on unknown frontmatter keys
    for unknown in &fm.unknown_fields {
        warnings.push(SkillValidationIssue {
            severity: ValidationSeverity::Warning,
            field: unknown.clone(),
            message: format!(
                "unrecognized frontmatter field `{unknown}` (move custom keys under `metadata:`)"
            ),
        });
    }

    // 5. Body size guidance warnings
    let line_count = body.lines().count();
    let token_estimate = estimate_tokens(body);
    if body.trim().is_empty() {
        warnings.push(SkillValidationIssue {
            severity: ValidationSeverity::Warning,
            field: "body".to_owned(),
            message: "SKILL.md body is empty".to_owned(),
        });
    }
    if line_count > RECOMMENDED_MAX_SKILL_LINES {
        warnings.push(SkillValidationIssue {
            severity: ValidationSeverity::Warning,
            field: "body".to_owned(),
            message: format!(
                "SKILL.md body has {line_count} lines (recommended <= {RECOMMENDED_MAX_SKILL_LINES}); move detailed docs into `references/`"
            ),
        });
    }
    if token_estimate > RECOMMENDED_MAX_SKILL_TOKENS {
        warnings.push(SkillValidationIssue {
            severity: ValidationSeverity::Warning,
            field: "body".to_owned(),
            message: format!(
                "SKILL.md body is ~{token_estimate} tokens (recommended <= {RECOMMENDED_MAX_SKILL_TOKENS}); split progressive references into `references/`"
            ),
        });
    }

    SkillValidationReport {
        valid: errors.is_empty(),
        errors,
        warnings,
        line_count,
        token_estimate,
        resources,
    }
}

/// Validates a skill directory on disk (`<dir>/SKILL.md` + `scripts/`/`references/`/`assets/`).
pub fn validate_skill_dir(skill_dir: &Path) -> Result<SkillValidationReport, AgentError> {
    let skill_md = skill_dir.join("SKILL.md");
    if !skill_md.is_file() {
        return Err(AgentError::Skill(format!(
            "SKILL.md not found in {}",
            skill_dir.display()
        )));
    }
    let raw = std::fs::read_to_string(&skill_md)?;
    let folder_name = skill_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned());
    let (fm, body) = parse_agent_skill_md(&raw, "")?;
    let resources = discover_skill_resources(skill_dir)?;
    Ok(validate_skill_frontmatter(
        &fm,
        &body,
        folder_name.as_deref(),
        resources,
    ))
}

/// Returns `true` if `name` obeys `agentskills.io` naming rules:
/// lowercase ASCII alphanumeric + single hyphens, not starting or ending with `-`.
#[must_use]
pub fn is_valid_agent_skill_name(name: &str) -> bool {
    if name.is_empty() || name.len() > MAX_SKILL_NAME_LEN {
        return false;
    }
    if name.starts_with('-') || name.ends_with('-') || name.contains("--") {
        return false;
    }
    name.bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

/// Parses a `SKILL.md` file into compact `SkillMetadata` + Markdown body.
pub fn parse_skill_md(
    raw: &str,
    fallback_name: &str,
) -> Result<(SkillMetadata, String), AgentError> {
    let (fm, body) = parse_agent_skill_md(raw, fallback_name)?;
    Ok((fm.to_skill_metadata(), body))
}

/// Parses a `SKILL.md` file into full `agentskills.io` `AgentSkillFrontmatter` + Markdown body.
pub fn parse_agent_skill_md(
    raw: &str,
    fallback_name: &str,
) -> Result<(AgentSkillFrontmatter, String), AgentError> {
    let normalized: std::borrow::Cow<'_, str> = if raw.contains("\r\n") {
        std::borrow::Cow::Owned(raw.replace("\r\n", "\n"))
    } else {
        std::borrow::Cow::Borrowed(raw)
    };
    let mut fm = AgentSkillFrontmatter {
        name: fallback_name.to_owned(),
        ..AgentSkillFrontmatter::default()
    };

    let body = if let Some(rest) = normalized.strip_prefix("---\n")
        && let Some(end) = find_frontmatter_end(rest)
    {
        let block = &rest[..end];
        parse_frontmatter(block, &mut fm);
        let after = &rest[end..];
        let trimmed = after
            .strip_prefix("\n---")
            .or_else(|| after.strip_prefix("---"))
            .unwrap_or(after);
        trimmed.trim_start_matches('\n').to_owned()
    } else {
        normalized.into_owned()
    };

    if fm.name.is_empty() && !fallback_name.is_empty() {
        fm.name = fallback_name.to_owned();
    }
    Ok((fm, body))
}

/// Serializes compact `SkillMetadata` + Markdown body into a standard `SKILL.md` document.
#[must_use]
pub fn serialize_skill_md(meta: &SkillMetadata, body: &str) -> String {
    let fm = AgentSkillFrontmatter::from_skill_metadata(meta);
    serialize_agent_skill_md(&fm, body)
}

/// Serializes full `AgentSkillFrontmatter` + Markdown body into a compliant `SKILL.md` document.
#[must_use]
pub fn serialize_agent_skill_md(fm: &AgentSkillFrontmatter, body: &str) -> String {
    let mut out = String::from("---\n");
    out.push_str(&format!("name: {}\n", fm.name));
    out.push_str(&format!(
        "description: {}\n",
        quote_yaml_if_needed(&fm.description)
    ));
    if let Some(ref license) = fm.license {
        out.push_str(&format!("license: {}\n", quote_yaml_if_needed(license)));
    }
    if let Some(ref compat) = fm.compatibility {
        out.push_str(&format!(
            "compatibility: {}\n",
            quote_yaml_if_needed(compat)
        ));
    }
    if let Some(ref v) = fm.version {
        out.push_str(&format!("version: {v}\n"));
    }
    if let Some(ref a) = fm.author {
        out.push_str(&format!("author: {a}\n"));
    }
    if fm.manual_only {
        out.push_str("disable-model-invocation: true\n");
    }
    if !fm.metadata.is_empty() {
        out.push_str("metadata:\n");
        for (k, v) in &fm.metadata {
            out.push_str(&format!("  {k}: {}\n", quote_yaml_if_needed(v)));
        }
    }
    if !fm.tags.is_empty() {
        out.push_str("tags:\n");
        for tag in &fm.tags {
            out.push_str(&format!("  - {tag}\n"));
        }
    }
    if !fm.triggers.is_empty() {
        out.push_str("triggers:\n");
        for trig in &fm.triggers {
            out.push_str(&format!("  - {trig}\n"));
        }
    }
    if !fm.allowed_tools.is_empty() {
        out.push_str(&format!("allowed-tools: {}\n", fm.allowed_tools.join(" ")));
    }
    out.push_str("---\n\n");
    out.push_str(body.trim_start_matches('\n'));
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn load_skill_file(
    path: &Path,
    scope: SkillScope,
    origin: SkillOrigin,
) -> Result<Skill, AgentError> {
    let raw = std::fs::read_to_string(path)?;
    let fallback = path
        .parent()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unnamed-skill".to_owned());
    let (frontmatter, body) = parse_agent_skill_md(&raw, &fallback)?;
    let metadata = frontmatter.to_skill_metadata();
    let id = sanitize_skill_id(&metadata.name);
    let token_estimate = estimate_tokens(&body);
    let manual_only = frontmatter.manual_only;
    Ok(Skill {
        id,
        metadata,
        body,
        source_path: path.to_path_buf(),
        scope,
        enabled: true,
        pinned: false,
        token_estimate,
        frontmatter,
        origin,
        manual_only,
    })
}

fn find_frontmatter_end(rest: &str) -> Option<usize> {
    if rest.starts_with("---\n") || rest == "---" {
        return Some(0);
    }
    let mut offset = 0usize;
    for line in rest.split_inclusive('\n') {
        let line_no_nl = line.trim_end_matches('\n');
        if line_no_nl == "---" {
            return Some(offset.saturating_sub(1));
        }
        offset += line.len();
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrontmatterBlock {
    None,
    List(&'static str),
    MetadataMap,
    MultilineScalar(&'static str),
}

fn parse_frontmatter(fm_text: &str, fm: &mut AgentSkillFrontmatter) {
    let mut block = FrontmatterBlock::None;
    let mut multiline_buf = String::new();

    let flush_multiline =
        |blk: FrontmatterBlock, buf: &mut String, out: &mut AgentSkillFrontmatter| {
            if let FrontmatterBlock::MultilineScalar(field) = blk {
                let joined = buf.trim().to_owned();
                match field {
                    "description" => out.description = joined,
                    "compatibility" => out.compatibility = Some(joined),
                    _ => {}
                }
                buf.clear();
            }
        };

    for line in fm_text.lines() {
        let indent = line.len() - line.trim_start().len();
        let trimmed = line.trim();

        if trimmed.is_empty() || trimmed.starts_with('#') {
            if matches!(block, FrontmatterBlock::MultilineScalar(_)) && !multiline_buf.is_empty() {
                multiline_buf.push('\n');
            }
            continue;
        }

        if indent > 0 {
            match block {
                FrontmatterBlock::MultilineScalar(_) => {
                    if !multiline_buf.is_empty() {
                        multiline_buf.push(' ');
                    }
                    multiline_buf.push_str(trimmed);
                    continue;
                }
                FrontmatterBlock::MetadataMap => {
                    if let Some((mk, mv)) = trimmed.split_once(':') {
                        let k = mk.trim().to_owned();
                        let v = strip_quotes(mv.trim());
                        if k == "author" && fm.author.is_none() {
                            fm.author = Some(v.clone());
                        } else if k == "version" && fm.version.is_none() {
                            fm.version = Some(v.clone());
                        }
                        fm.metadata.insert(k, v);
                    }
                    continue;
                }
                FrontmatterBlock::List(target) => {
                    if let Some(item) = trimmed.strip_prefix("- ") {
                        let val = strip_quotes(item.trim());
                        push_list_item(fm, target, val);
                        continue;
                    }
                }
                FrontmatterBlock::None => {}
            }
        } else {
            flush_multiline(block, &mut multiline_buf, fm);
            if let Some(item) = trimmed.strip_prefix("- ")
                && let FrontmatterBlock::List(target) = block
            {
                let val = strip_quotes(item.trim());
                push_list_item(fm, target, val);
                continue;
            }
            block = FrontmatterBlock::None;
        }

        let Some((raw_key, raw_val)) = trimmed.split_once(':') else {
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();

        match key {
            "name" => fm.name = strip_quotes(val),
            "description" => {
                if matches!(val, ">" | "|" | ">-" | "|-") {
                    block = FrontmatterBlock::MultilineScalar("description");
                    multiline_buf.clear();
                } else {
                    fm.description = strip_quotes(val);
                }
            }
            "license" => fm.license = Some(strip_quotes(val)),
            "compatibility" => {
                if matches!(val, ">" | "|" | ">-" | "|-") {
                    block = FrontmatterBlock::MultilineScalar("compatibility");
                    multiline_buf.clear();
                } else {
                    fm.compatibility = Some(strip_quotes(val));
                }
            }
            "version" => {
                let v = strip_quotes(val);
                fm.version = Some(v.clone());
                fm.metadata.entry("version".to_owned()).or_insert(v);
            }
            "author" => {
                let a = strip_quotes(val);
                fm.author = Some(a.clone());
                fm.metadata.entry("author".to_owned()).or_insert(a);
            }
            "metadata" => {
                if val.is_empty() {
                    block = FrontmatterBlock::MetadataMap;
                }
            }
            "disable-model-invocation" | "manual-only" | "manual_only" => {
                fm.manual_only = matches!(
                    strip_quotes(val).to_ascii_lowercase().as_str(),
                    "true" | "yes" | "1"
                );
            }
            "tags" => {
                if let Some(items) = parse_inline_list(val) {
                    fm.tags.extend(items);
                } else if val.is_empty() {
                    block = FrontmatterBlock::List("tags");
                }
            }
            "triggers" => {
                if let Some(items) = parse_inline_list(val) {
                    fm.triggers.extend(items);
                } else if val.is_empty() {
                    block = FrontmatterBlock::List("triggers");
                }
            }
            "allowed-tools" | "allowed_tools" => {
                if let Some(items) = parse_inline_list(val) {
                    fm.allowed_tools.extend(items);
                } else if val.is_empty() {
                    block = FrontmatterBlock::List("allowed_tools");
                } else {
                    // Per agentskills.io spec, `allowed-tools` may be space-delimited.
                    let cleaned = strip_quotes(val);
                    fm.allowed_tools.extend(
                        cleaned
                            .split_whitespace()
                            .map(str::to_owned)
                            .filter(|s| !s.is_empty()),
                    );
                }
            }
            other => {
                fm.unknown_fields.push(other.to_owned());
            }
        }
    }

    flush_multiline(block, &mut multiline_buf, fm);
}

fn push_list_item(fm: &mut AgentSkillFrontmatter, target: &str, val: String) {
    match target {
        "tags" => fm.tags.push(val),
        "triggers" => fm.triggers.push(val),
        "allowed_tools" => fm.allowed_tools.push(val),
        _ => {}
    }
}

fn parse_inline_list(val: &str) -> Option<Vec<String>> {
    if val.starts_with('[') && val.ends_with(']') {
        let items: Vec<String> = val[1..val.len() - 1]
            .split(',')
            .map(|s| strip_quotes(s.trim()))
            .filter(|s| !s.is_empty())
            .collect();
        Some(items)
    } else {
        None
    }
}

fn strip_quotes(s: &str) -> String {
    let trimmed = s.trim();
    if (trimmed.starts_with('"') && trimmed.ends_with('"') && trimmed.len() >= 2)
        || (trimmed.starts_with('\'') && trimmed.ends_with('\'') && trimmed.len() >= 2)
    {
        trimmed[1..trimmed.len() - 1].to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn quote_yaml_if_needed(s: &str) -> String {
    if s.contains(':') || s.contains('#') || s.contains('\n') || s.starts_with('[') {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
    } else {
        s.to_owned()
    }
}

/// Normalizes an arbitrary name into a lowercase hyphenated skill ID.
#[must_use]
pub fn sanitize_skill_id(name: &str) -> String {
    name.chars()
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

/// Recursively walks `dir` collecting `SKILL.md` paths while safely following both Unix symlinks
/// and Windows NTFS directory junctions with canonical-path cycle protection.
fn collect_skill_md_files(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    visited: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) {
    if depth > max_depth {
        return;
    }
    let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    if !visited.insert(canon) {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        // `std::fs::metadata` follows both symlinks and Windows NTFS junctions.
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if meta.is_file() && name.eq_ignore_ascii_case("SKILL.md") {
            out.push(path);
        } else if meta.is_dir() && depth < max_depth {
            let skip = name
                .to_str()
                .is_some_and(|n| matches!(n, ".git" | "node_modules" | "target" | "__pycache__"));
            if !skip {
                collect_skill_md_files(&path, depth + 1, max_depth, visited, out);
            }
        }
    }
}

fn contains_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let before_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let after_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn extract_quoted_phrases(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for quote in ['"', '\''] {
        let mut rest = text;
        while let Some(start) = rest.find(quote) {
            let after = &rest[start + 1..];
            let Some(end) = after.find(quote) else {
                break;
            };
            let phrase = after[..end].trim();
            if phrase.len() >= 4 && phrase.len() <= 48 && phrase.contains(' ') {
                out.push(phrase.to_owned());
            }
            rest = &after[end + 1..];
        }
    }
    out
}

fn extract_meaningful_tokens(text: &str) -> HashSet<String> {
    const STOP: &[&str] = &[
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "what", "how", "use",
        "user", "asks", "want", "wants", "need", "needs", "help", "make", "code", "file", "files",
        "project", "app", "should", "can", "will", "not", "are", "you", "your", "our", "about",
        "more", "also", "just", "only", "any", "all", "new", "work", "using", "based", "have",
        "has", "does", "dont", "before", "after", "over", "than", "then", "they", "them", "their",
        "there", "here", "where", "which", "while", "some", "each", "like", "such", "skill",
        "skills", "agent", "agents", "task", "tasks",
    ];
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|w| w.len() >= 4)
        .filter(|w| !STOP.contains(w))
        .map(str::to_owned)
        .collect()
}
