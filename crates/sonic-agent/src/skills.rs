use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::context::estimate_tokens;
use crate::error::AgentError;

/// Discovery scope of a `SKILL.md` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SkillScope {
    Preset,
    User,
    Workspace,
}

/// Parsed YAML frontmatter metadata from a `SKILL.md` file.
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
}

/// Auto-discovers, manages, progressively discloses, and distills `SKILL.md` files.
#[derive(Debug, Clone, Default)]
pub struct SkillManager {
    skills: HashMap<String, Skill>,
    search_roots: Vec<(SkillScope, PathBuf)>,
}

impl SkillManager {
    /// Creates an empty `SkillManager`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures standard discovery paths: `presets/skills`, `~/.sonic/skills`, and workspace skill dirs.
    #[must_use]
    pub fn with_default_roots(workspace_root: &Path, presets_dir: Option<&Path>) -> Self {
        let mut mgr = Self::new();
        if let Some(presets) = presets_dir {
            mgr.add_search_root(SkillScope::Preset, presets.join("skills"));
        } else {
            mgr.add_search_root(
                SkillScope::Preset,
                workspace_root.join("presets").join("skills"),
            );
        }
        if let Some(home) = dirs::home_dir() {
            mgr.add_search_root(SkillScope::User, home.join(".sonic").join("skills"));
        }
        mgr.add_search_root(
            SkillScope::Workspace,
            workspace_root.join(".sonic").join("skills"),
        );
        mgr.add_search_root(
            SkillScope::Workspace,
            workspace_root.join(".agents").join("skills"),
        );
        mgr
    }

    pub fn add_search_root(&mut self, scope: SkillScope, path: PathBuf) {
        self.search_roots.push((scope, path));
    }

    /// Scans all registered search roots for `SKILL.md` files and loads/reloads them.
    pub fn discover(&mut self) -> Result<usize, AgentError> {
        let mut discovered = 0usize;
        for (scope, root) in self.search_roots.clone() {
            if !root.exists() {
                continue;
            }
            for entry in WalkDir::new(&root)
                .max_depth(4)
                .into_iter()
                .filter_map(Result::ok)
            {
                if entry.file_type().is_file() && entry.file_name() == "SKILL.md" {
                    let skill = load_skill_file(entry.path(), scope)?;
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

    /// Creates a new `SKILL.md` on disk and registers it in memory.
    pub fn create_skill(
        &mut self,
        target_dir: &Path,
        scope: SkillScope,
        metadata: SkillMetadata,
        body: impl Into<String>,
    ) -> Result<Skill, AgentError> {
        let slug = sanitize_skill_id(&metadata.name);
        if slug.is_empty() {
            return Err(AgentError::Skill("skill name cannot be empty".to_owned()));
        }
        let skill_dir = target_dir.join(&slug);
        std::fs::create_dir_all(&skill_dir)?;
        let path = skill_dir.join("SKILL.md");
        let body_str = body.into();
        let serialized = serialize_skill_md(&metadata, &body_str);
        std::fs::write(&path, &serialized)?;

        let skill = Skill {
            id: slug.clone(),
            metadata,
            token_estimate: estimate_tokens(&body_str),
            body: body_str,
            source_path: path,
            scope,
            enabled: true,
            pinned: false,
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
        let serialized = serialize_skill_md(&metadata, &body_str);
        std::fs::write(&existing.source_path, serialized)?;
        existing.metadata = metadata;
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
            if !skill.enabled {
                continue;
            }
            lines.push(format!(
                "- `{}`: {}",
                skill.metadata.name, skill.metadata.description
            ));
        }
        lines.join("\n")
    }

    /// Matches enabled skills whose triggers, tags, or name appear in `user_query`.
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

/// Parses a `SKILL.md` file (YAML `---` frontmatter + Markdown body).
pub fn parse_skill_md(
    raw: &str,
    fallback_name: &str,
) -> Result<(SkillMetadata, String), AgentError> {
    let normalized = raw.replace("\r\n", "\n");
    let mut meta = SkillMetadata {
        name: fallback_name.to_owned(),
        ..SkillMetadata::default()
    };

    let body = if let Some(rest) = normalized.strip_prefix("---\n")
        && let Some(end) = rest.find("\n---")
    {
        let fm = &rest[..end];
        parse_frontmatter(fm, &mut meta);
        rest[end + 4..].trim_start_matches('\n').to_owned()
    } else {
        normalized
    };

    if meta.name.is_empty() {
        meta.name = fallback_name.to_owned();
    }
    Ok((meta, body))
}

/// Serializes `SkillMetadata` + Markdown body into a standard `SKILL.md` document.
#[must_use]
pub fn serialize_skill_md(meta: &SkillMetadata, body: &str) -> String {
    let mut out = String::from("---\n");
    out.push_str(&format!("name: {}\n", meta.name));
    out.push_str(&format!("description: {}\n", meta.description));
    if let Some(ref v) = meta.version {
        out.push_str(&format!("version: {v}\n"));
    }
    if let Some(ref a) = meta.author {
        out.push_str(&format!("author: {a}\n"));
    }
    if !meta.tags.is_empty() {
        out.push_str("tags:\n");
        for tag in &meta.tags {
            out.push_str(&format!("  - {tag}\n"));
        }
    }
    if !meta.triggers.is_empty() {
        out.push_str("triggers:\n");
        for trig in &meta.triggers {
            out.push_str(&format!("  - {trig}\n"));
        }
    }
    if !meta.allowed_tools.is_empty() {
        out.push_str("allowed_tools:\n");
        for tool in &meta.allowed_tools {
            out.push_str(&format!("  - {tool}\n"));
        }
    }
    out.push_str("---\n\n");
    out.push_str(body.trim_start_matches('\n'));
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn load_skill_file(path: &Path, scope: SkillScope) -> Result<Skill, AgentError> {
    let raw = std::fs::read_to_string(path)?;
    let fallback = path
        .parent()
        .and_then(|p| p.file_name())
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "unnamed-skill".to_owned());
    let (metadata, body) = parse_skill_md(&raw, &fallback)?;
    let id = sanitize_skill_id(&metadata.name);
    let token_estimate = estimate_tokens(&body);
    Ok(Skill {
        id,
        metadata,
        body,
        source_path: path.to_path_buf(),
        scope,
        enabled: true,
        pinned: false,
        token_estimate,
    })
}

fn parse_frontmatter(fm: &str, meta: &mut SkillMetadata) {
    let mut current_list: Option<&str> = None;
    for line in fm.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(item) = trimmed.strip_prefix("- ") {
            let val = strip_quotes(item.trim());
            match current_list {
                Some("tags") => meta.tags.push(val),
                Some("triggers") => meta.triggers.push(val),
                Some("allowed_tools") => meta.allowed_tools.push(val),
                _ => {}
            }
            continue;
        }
        if let Some((key, val)) = trimmed.split_once(':') {
            let key = key.trim();
            let val = val.trim();
            current_list = None;
            match key {
                "name" => meta.name = strip_quotes(val),
                "description" => meta.description = strip_quotes(val),
                "version" => meta.version = Some(strip_quotes(val)),
                "author" => meta.author = Some(strip_quotes(val)),
                "tags" | "triggers" | "allowed_tools" => {
                    if val.starts_with('[') && val.ends_with(']') {
                        let items: Vec<String> = val[1..val.len() - 1]
                            .split(',')
                            .map(|s| strip_quotes(s.trim()))
                            .filter(|s| !s.is_empty())
                            .collect();
                        match key {
                            "tags" => meta.tags.extend(items),
                            "triggers" => meta.triggers.extend(items),
                            "allowed_tools" => meta.allowed_tools.extend(items),
                            _ => {}
                        }
                    } else if val.is_empty() {
                        current_list = Some(key);
                    }
                }
                _ => {}
            }
        }
    }
}

fn strip_quotes(s: &str) -> String {
    s.trim_matches('"').trim_matches('\'').to_owned()
}

fn sanitize_skill_id(name: &str) -> String {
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
