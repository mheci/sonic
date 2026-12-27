//! Full `skills.sh` / `npx skills` parity CLI engine: discovery, lockfile integrity,
//! trust reporting, ephemeral execution, sync from `node_modules`, and multi-agent linking.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

use crate::error::AgentError;
use crate::skills::{
    AgentSkillFrontmatter, InteropAgent, Skill, SkillManager, SkillScope, discover_skill_resources,
    parse_agent_skill_md, sanitize_skill_id, serialize_agent_skill_md, validate_skill_dir,
};

/// Default `skills.sh` registry API endpoint.
pub const DEFAULT_SKILLS_REGISTRY_URL: &str = "https://skills.sh/api/search";

/// Lockfile filename matching `npx skills` (`skills-lock.json`).
pub const SKILLS_LOCK_FILENAME: &str = "skills-lock.json";

/// Config filename persisted under `.sonic/` or `~/.sonic/`.
pub const SKILLS_CONFIG_FILENAME: &str = "skills-config.json";

/// Parsed source specification supporting `owner/repo`, `owner/repo@skill`,
/// full GitHub URLs, `/tree/<ref>/<subpath>`, and local filesystem paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SkillSourceSpec {
    GitHub {
        owner: String,
        repo: String,
        git_ref: Option<String>,
        subpath: Option<String>,
        skill_name: Option<String>,
    },
    LocalPath {
        path: PathBuf,
        skill_name: Option<String>,
    },
    GitUrl {
        url: String,
        git_ref: Option<String>,
        subpath: Option<String>,
        skill_name: Option<String>,
    },
}

impl SkillSourceSpec {
    /// Canonical human-readable source identifier stored in `skills-lock.json`.
    #[must_use]
    pub fn canonical_source(&self) -> String {
        match self {
            Self::GitHub {
                owner,
                repo,
                skill_name,
                ..
            } => match skill_name {
                Some(skill) => format!("{owner}/{repo}@{skill}"),
                None => format!("{owner}/{repo}"),
            },
            Self::LocalPath { path, skill_name } => match skill_name {
                Some(skill) => format!("{}@{skill}", path.display()),
                None => path.display().to_string(),
            },
            Self::GitUrl {
                url, skill_name, ..
            } => match skill_name {
                Some(skill) => format!("{url}@{skill}"),
                None => url.clone(),
            },
        }
    }

    /// Returns the source type label (`github`, `local`, `git`).
    #[must_use]
    pub fn source_type(&self) -> &'static str {
        match self {
            Self::GitHub { .. } => "github",
            Self::LocalPath { .. } => "local",
            Self::GitUrl { .. } => "git",
        }
    }

    /// Returns the GitHub owner/org when known.
    #[must_use]
    pub fn publisher(&self) -> Option<&str> {
        match self {
            Self::GitHub { owner, .. } => Some(owner.as_str()),
            Self::LocalPath { .. } | Self::GitUrl { .. } => None,
        }
    }
}

/// Parses `npx skills`-compatible source strings.
pub fn parse_skill_source(raw: &str) -> Result<SkillSourceSpec, AgentError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AgentError::Skill("skill source cannot be empty".to_owned()));
    }

    // 1. Local path detection (explicit relative, absolute, Windows drive, or existing path)
    let (path_candidate, local_skill) = split_trailing_skill_at(trimmed);
    let looks_local = path_candidate.starts_with("./")
        || path_candidate.starts_with("../")
        || path_candidate.starts_with(".\\")
        || path_candidate.starts_with("..\\")
        || path_candidate.starts_with('/')
        || path_candidate.starts_with('~')
        || (path_candidate.len() >= 3
            && path_candidate.as_bytes()[0].is_ascii_alphabetic()
            && path_candidate.as_bytes()[1] == b':'
            && (path_candidate.as_bytes()[2] == b'\\' || path_candidate.as_bytes()[2] == b'/'))
        || Path::new(path_candidate).exists();

    if looks_local && !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        return Ok(SkillSourceSpec::LocalPath {
            path: PathBuf::from(path_candidate),
            skill_name: local_skill,
        });
    }

    // 2. Full URL (`https://github.com/owner/repo[/tree/<ref>/<subpath>]`)
    if trimmed.starts_with("https://") || trimmed.starts_with("http://") {
        let (url_part, skill_name) = split_trailing_skill_at(trimmed);
        let without_scheme = url_part
            .strip_prefix("https://")
            .or_else(|| url_part.strip_prefix("http://"))
            .unwrap_or(url_part);

        if let Some(gh_rest) = without_scheme
            .strip_prefix("github.com/")
            .or_else(|| without_scheme.strip_prefix("www.github.com/"))
        {
            let parts: Vec<&str> = gh_rest
                .trim_end_matches('/')
                .split('/')
                .filter(|s| !s.is_empty())
                .collect();
            if parts.len() < 2 {
                return Err(AgentError::Skill(format!(
                    "invalid GitHub URL `{trimmed}`: expected owner/repo"
                )));
            }
            let owner = parts[0].to_owned();
            let repo = parts[1].trim_end_matches(".git").to_owned();
            let (git_ref, subpath) = if parts.len() >= 4 && parts[2] == "tree" {
                let r = Some(parts[3].to_owned());
                let sub = if parts.len() > 4 {
                    Some(parts[4..].join("/"))
                } else {
                    None
                };
                (r, sub)
            } else {
                (None, None)
            };
            return Ok(SkillSourceSpec::GitHub {
                owner,
                repo,
                git_ref,
                subpath,
                skill_name,
            });
        }

        return Ok(SkillSourceSpec::GitUrl {
            url: url_part.to_owned(),
            git_ref: None,
            subpath: None,
            skill_name,
        });
    }

    // 3. GitHub shorthand: `owner/repo[@skill]` or `owner/repo/subpath[@skill]`
    let (spec_part, skill_name) = split_trailing_skill_at(trimmed);
    let segments: Vec<&str> = spec_part.split('/').filter(|s| !s.is_empty()).collect();
    if segments.len() >= 2 {
        let owner = segments[0].to_owned();
        let repo = segments[1].trim_end_matches(".git").to_owned();
        let subpath = if segments.len() > 2 {
            Some(segments[2..].join("/"))
        } else {
            None
        };
        return Ok(SkillSourceSpec::GitHub {
            owner,
            repo,
            git_ref: None,
            subpath,
            skill_name,
        });
    }

    Err(AgentError::Skill(format!(
        "unrecognized skill source `{trimmed}` (expected owner/repo[@skill], GitHub URL, or local path)"
    )))
}

fn split_trailing_skill_at(raw: &str) -> (&str, Option<String>) {
    if let Some((left, right)) = raw.rsplit_once('@')
        && !left.is_empty()
        && !right.is_empty()
        && !right.contains('/')
        && !right.contains('\\')
        && !left.ends_with("git")
    {
        return (left, Some(right.to_owned()));
    }
    (raw, None)
}

/// Entry in the `skills.sh` registry or offline curated fallback index.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistrySkillEntry {
    pub id: String,
    pub name: String,
    pub owner: String,
    pub repo: String,
    pub description: String,
    pub install_count: u64,
    pub github_stars: u64,
    pub tags: Vec<String>,
    pub latest_version: Option<String>,
    pub audited: bool,
}

impl RegistrySkillEntry {
    #[must_use]
    pub fn source_shorthand(&self) -> String {
        format!("{}/{}@{}", self.owner, self.repo, self.name)
    }
}

/// Publisher trust classification used in pre-install trust reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublisherReputation {
    VerifiedOfficial,
    CommunityTrusted,
    Unknown,
    Flagged,
}

/// Static security audit status computed from `SKILL.md` and bundled scripts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum SecurityAuditStatus {
    Passed,
    Warnings { findings: Vec<String> },
    Failed { findings: Vec<String> },
    Unaudited,
}

/// Preview and static scan of a bundled script inside `scripts/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScriptPreview {
    pub relative_path: PathBuf,
    pub preview: String,
    pub suspicious_patterns: Vec<String>,
}

/// Pre-install trust report presented to users before installing external skills.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillTrustReport {
    pub skill_name: String,
    pub source: String,
    pub publisher: Option<String>,
    pub publisher_reputation: PublisherReputation,
    pub install_count: u64,
    pub github_stars: u64,
    pub security_audit: SecurityAuditStatus,
    pub skill_md_preview: String,
    pub script_previews: Vec<ScriptPreview>,
    pub requires_manual_consent: bool,
    pub risk_score: u8,
}

/// Single skill entry inside `skills-lock.json` (`computedHash` SHA-256 parity).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedSkillEntry {
    pub source: String,
    #[serde(rename = "sourceType")]
    pub source_type: String,
    #[serde(rename = "computedHash")]
    pub computed_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_ref: Option<String>,
    pub installed_at: DateTime<Utc>,
    pub scope: SkillScope,
}

/// `skills-lock.json` lockfile tracking installed skills and SHA-256 content digests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillsLockFile {
    pub version: u32,
    pub skills: BTreeMap<String, LockedSkillEntry>,
}

impl Default for SkillsLockFile {
    fn default() -> Self {
        Self {
            version: 1,
            skills: BTreeMap::new(),
        }
    }
}

impl SkillsLockFile {
    /// Loads `skills-lock.json`, returning an empty lockfile if the file does not exist.
    pub fn load(path: &Path) -> Result<Self, AgentError> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Writes `skills-lock.json` cleanly formatted.
    pub fn save(&self, path: &Path) -> Result<(), AgentError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(path, format!("{json}\n"))?;
        Ok(())
    }
}

/// Integrity verification status for one skill in `skills-lock.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LockDriftKind {
    Clean,
    MissingOnDisk,
    HashMismatch,
    UntrackedOnDisk,
}

/// Per-skill lockfile integrity check row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockfileSkillCheck {
    pub skill_name: String,
    pub status: LockDriftKind,
    pub expected_hash: Option<String>,
    pub actual_hash: Option<String>,
}

/// Aggregate result of lockfile SHA-256 verification (including `--frozen-lockfile`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockfileVerificationReport {
    pub valid: bool,
    pub frozen: bool,
    pub entries: Vec<LockfileSkillCheck>,
}

/// Computes a deterministic SHA-256 digest over all files in `skill_dir`
/// (sorted by POSIX-normalized relative paths, hashing path + NUL + bytes).
pub fn compute_skill_dir_sha256(skill_dir: &Path) -> Result<String, AgentError> {
    if !skill_dir.is_dir() {
        return Err(AgentError::Skill(format!(
            "skill directory does not exist: {}",
            skill_dir.display()
        )));
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in WalkDir::new(skill_dir)
        .follow_links(false)
        .into_iter()
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let rel = entry
            .path()
            .strip_prefix(skill_dir)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");
        files.push((rel, entry.path().to_path_buf()));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    for (rel, full) in files {
        hasher.update(rel.as_bytes());
        hasher.update([0u8]);
        let bytes = std::fs::read(&full)?;
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        hasher.update([0xffu8]);
    }
    let digest = hasher.finalize();
    Ok(hex_encode(&digest))
}

/// Verifies installed skills under `skills_root` against `skills-lock.json`.
/// When `frozen` is `true`, any missing, tampered, or untracked skill returns an error.
pub fn verify_lockfile(
    lock_path: &Path,
    skills_root: &Path,
    frozen: bool,
) -> Result<LockfileVerificationReport, AgentError> {
    if frozen && !lock_path.exists() {
        return Err(AgentError::Skill(format!(
            "--frozen-lockfile failed: lockfile missing at {}",
            lock_path.display()
        )));
    }
    let lock = SkillsLockFile::load(lock_path)?;
    let mut entries = Vec::new();
    let mut valid = true;
    let mut seen_on_disk = HashSet::new();

    for (name, locked) in &lock.skills {
        let dir = skills_root.join(name);
        if !dir.is_dir() {
            valid = false;
            entries.push(LockfileSkillCheck {
                skill_name: name.clone(),
                status: LockDriftKind::MissingOnDisk,
                expected_hash: Some(locked.computed_hash.clone()),
                actual_hash: None,
            });
            continue;
        }
        seen_on_disk.insert(name.clone());
        let actual = compute_skill_dir_sha256(&dir)?;
        if actual == locked.computed_hash {
            entries.push(LockfileSkillCheck {
                skill_name: name.clone(),
                status: LockDriftKind::Clean,
                expected_hash: Some(locked.computed_hash.clone()),
                actual_hash: Some(actual),
            });
        } else {
            valid = false;
            entries.push(LockfileSkillCheck {
                skill_name: name.clone(),
                status: LockDriftKind::HashMismatch,
                expected_hash: Some(locked.computed_hash.clone()),
                actual_hash: Some(actual),
            });
        }
    }

    if skills_root.is_dir() {
        for entry in std::fs::read_dir(skills_root)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() && path.join("SKILL.md").is_file() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !seen_on_disk.contains(&name) {
                    let actual = compute_skill_dir_sha256(&path)?;
                    if frozen {
                        valid = false;
                    }
                    entries.push(LockfileSkillCheck {
                        skill_name: name,
                        status: LockDriftKind::UntrackedOnDisk,
                        expected_hash: None,
                        actual_hash: Some(actual),
                    });
                }
            }
        }
    }

    entries.sort_by(|a, b| a.skill_name.cmp(&b.skill_name));

    if frozen && !valid {
        return Err(AgentError::Skill(
            "--frozen-lockfile verification failed: drift, missing, or untracked skills detected"
                .to_owned(),
        ));
    }

    Ok(LockfileVerificationReport {
        valid,
        frozen,
        entries,
    })
}

/// Persisted `sonic skills config` settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillsConfig {
    pub default_agents: Vec<InteropAgent>,
    pub copy_mode: bool,
    pub require_manual_consent: bool,
    pub trusted_publishers: Vec<String>,
    pub registry_url: String,
    pub offline_mode: bool,
}

impl Default for SkillsConfig {
    fn default() -> Self {
        Self {
            default_agents: vec![InteropAgent::Sonic],
            copy_mode: false,
            require_manual_consent: true,
            trusted_publishers: vec![
                "vercel-labs".to_owned(),
                "anthropics".to_owned(),
                "microsoft".to_owned(),
                "google-gemini".to_owned(),
                "openai".to_owned(),
                "rust-lang".to_owned(),
            ],
            registry_url: DEFAULT_SKILLS_REGISTRY_URL.to_owned(),
            offline_mode: false,
        }
    }
}

/// Options for `SkillCliEngine::add`.
#[derive(Debug, Clone, Default)]
pub struct SkillAddOptions {
    pub source: String,
    pub global: bool,
    pub agents: Vec<InteropAgent>,
    pub skill_filter: Vec<String>,
    pub copy: bool,
    pub consent_granted: bool,
    pub frozen_lockfile: bool,
}

/// How an agent target link was materialized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaterializationMode {
    Canonical,
    Symlink,
    CopyFallback,
    CopyExplicit,
}

/// Record of one installed skill.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledSkillRecord {
    pub name: String,
    pub canonical_path: PathBuf,
    pub computed_hash: String,
    pub agent_links: Vec<(InteropAgent, PathBuf, MaterializationMode)>,
    pub trust_report: SkillTrustReport,
}

/// Result returned by `SkillCliEngine::add`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillInstallResult {
    pub installed: Vec<InstalledSkillRecord>,
    pub lockfile_path: PathBuf,
}

/// Options for `SkillCliEngine::list`.
#[derive(Debug, Clone, Default)]
pub struct SkillListOptions {
    pub include_project: bool,
    pub include_global: bool,
    pub agent_filter: Option<InteropAgent>,
}

/// Result returned by `SkillCliEngine::list`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillListResult {
    pub skills: Vec<Skill>,
}

impl SkillListResult {
    pub fn to_json(&self) -> Result<String, AgentError> {
        Ok(serde_json::to_string_pretty(&self.skills)?)
    }
}

/// Ephemeral skill loaded by `use` without modifying installed directories or lockfiles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EphemeralSkillRun {
    pub skill_name: String,
    pub frontmatter: AgentSkillFrontmatter,
    pub body: String,
    pub source: String,
    pub trust_report: SkillTrustReport,
}

/// Per-skill drift / upstream status returned by `SkillCliEngine::check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillCheckEntry {
    pub skill_name: String,
    pub local_drift: LockDriftKind,
    pub upstream_update_available: bool,
    pub installed_hash: Option<String>,
    pub locked_hash: Option<String>,
    pub source: Option<String>,
}

/// Aggregate result returned by `SkillCliEngine::check`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillCheckReport {
    pub entries: Vec<SkillCheckEntry>,
    pub has_drift: bool,
    pub updates_available: usize,
}

/// Aggregate result returned by `SkillCliEngine::update`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillUpdateReport {
    pub updated: Vec<String>,
    pub unchanged: Vec<String>,
    pub skipped: Vec<(String, String)>,
}

/// Aggregate result returned by `SkillCliEngine::sync`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillSyncReport {
    pub scanned_packages: usize,
    pub synced_skills: Vec<String>,
    pub skipped_skills: Vec<String>,
}

/// Complete `npx skills` / `skills.sh` parity engine.
#[derive(Debug, Clone)]
pub struct SkillCliEngine {
    workspace_root: PathBuf,
    home_dir: PathBuf,
    config: SkillsConfig,
    offline_catalog: Vec<RegistrySkillEntry>,
}

impl SkillCliEngine {
    /// Creates a new engine rooted at `workspace_root` with optional explicit `home_dir`.
    #[must_use]
    pub fn new(workspace_root: impl AsRef<Path>, home_dir: Option<PathBuf>) -> Self {
        let ws = workspace_root.as_ref().to_path_buf();
        let home = home_dir
            .or_else(dirs::home_dir)
            .unwrap_or_else(|| ws.join(".sonic-home"));
        let mut engine = Self {
            workspace_root: ws,
            home_dir: home,
            config: SkillsConfig::default(),
            offline_catalog: default_curated_catalog(),
        };
        if let Ok(loaded) = engine.load_config(false) {
            engine.config = loaded;
        }
        engine
    }

    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    #[must_use]
    pub fn home_dir(&self) -> &Path {
        &self.home_dir
    }

    #[must_use]
    pub fn config(&self) -> &SkillsConfig {
        &self.config
    }

    /// Replaces the in-memory offline/curated index (useful for custom enterprise indexes or tests).
    pub fn set_offline_catalog(&mut self, entries: Vec<RegistrySkillEntry>) {
        self.offline_catalog = entries;
    }

    /// Canonical project skills directory (`.sonic/skills`).
    #[must_use]
    pub fn project_skills_dir(&self) -> PathBuf {
        self.workspace_root.join(".sonic").join("skills")
    }

    /// Canonical global skills directory (`~/.sonic/skills`).
    #[must_use]
    pub fn global_skills_dir(&self) -> PathBuf {
        self.home_dir.join(".sonic").join("skills")
    }

    /// Lockfile path (`<workspace>/skills-lock.json` or `~/.sonic/skills-lock.json`).
    #[must_use]
    pub fn lockfile_path(&self, global: bool) -> PathBuf {
        if global {
            self.home_dir.join(".sonic").join(SKILLS_LOCK_FILENAME)
        } else {
            self.workspace_root.join(SKILLS_LOCK_FILENAME)
        }
    }

    /// Config path (`<workspace>/.sonic/skills-config.json` or `~/.sonic/skills-config.json`).
    #[must_use]
    pub fn config_path(&self, global: bool) -> PathBuf {
        if global {
            self.home_dir.join(".sonic").join(SKILLS_CONFIG_FILENAME)
        } else {
            self.workspace_root
                .join(".sonic")
                .join(SKILLS_CONFIG_FILENAME)
        }
    }

    /// Loads `SkillsConfig` from disk (returning defaults if absent).
    pub fn load_config(&self, global: bool) -> Result<SkillsConfig, AgentError> {
        let path = self.config_path(global);
        if !path.exists() {
            return Ok(SkillsConfig::default());
        }
        let raw = std::fs::read_to_string(path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Saves `SkillsConfig` to disk and updates the active engine configuration.
    pub fn save_config(&mut self, cfg: SkillsConfig, global: bool) -> Result<PathBuf, AgentError> {
        let path = self.config_path(global);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_string_pretty(&cfg)?;
        std::fs::write(&path, format!("{json}\n"))?;
        self.config = cfg;
        Ok(path)
    }

    /// Updates a single configuration key (`copy_mode`, `require_manual_consent`, `offline_mode`,
    /// `registry_url`, `default_agents`, `trusted_publishers`).
    pub fn config_set(
        &mut self,
        key: &str,
        value: &str,
        global: bool,
    ) -> Result<SkillsConfig, AgentError> {
        let mut cfg = self.load_config(global)?;
        match key {
            "copy_mode" | "copy" => {
                cfg.copy_mode = parse_bool_flag(value)?;
            }
            "require_manual_consent" | "manual_consent" => {
                cfg.require_manual_consent = parse_bool_flag(value)?;
            }
            "offline_mode" | "offline" => {
                cfg.offline_mode = parse_bool_flag(value)?;
            }
            "registry_url" => {
                cfg.registry_url = value.trim().to_owned();
            }
            "default_agents" => {
                cfg.default_agents = value
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(InteropAgent::from_slug)
                    .collect();
            }
            "trusted_publishers" => {
                cfg.trusted_publishers = value
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
            }
            other => {
                return Err(AgentError::Skill(format!(
                    "unknown skills config key `{other}`"
                )));
            }
        }
        self.save_config(cfg.clone(), global)?;
        Ok(cfg)
    }

    /// Searches the curated/offline index synchronously (filtered by `query` and optional `--owner`).
    #[must_use]
    pub fn find_offline(&self, query: &str, owner: Option<&str>) -> Vec<RegistrySkillEntry> {
        let q = query.trim().to_ascii_lowercase();
        let owner_filter = owner.map(|o| o.trim().to_ascii_lowercase());

        let mut matches: Vec<RegistrySkillEntry> = self
            .offline_catalog
            .iter()
            .filter(|entry| {
                if let Some(ref wanted_owner) = owner_filter
                    && entry.owner.to_ascii_lowercase() != *wanted_owner
                {
                    return false;
                }
                if q.is_empty() {
                    return true;
                }
                entry.name.to_ascii_lowercase().contains(&q)
                    || entry.description.to_ascii_lowercase().contains(&q)
                    || entry.owner.to_ascii_lowercase().contains(&q)
                    || entry.repo.to_ascii_lowercase().contains(&q)
                    || entry
                        .tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().contains(&q))
            })
            .cloned()
            .collect();

        matches.sort_by(|a, b| {
            b.install_count
                .cmp(&a.install_count)
                .then_with(|| a.name.cmp(&b.name))
        });
        matches
    }

    /// Searches the `skills.sh` index (falling back seamlessly to the offline curated cache when offline or unreachable).
    pub async fn find(
        &self,
        query: &str,
        owner: Option<&str>,
    ) -> Result<Vec<RegistrySkillEntry>, AgentError> {
        if !self.config.offline_mode && !self.config.registry_url.is_empty() {
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(4))
                .build()?;
            let mut req = client.get(&self.config.registry_url).query(&[("q", query)]);
            if let Some(o) = owner {
                req = req.query(&[("owner", o)]);
            }
            if let Ok(resp) = req.send().await
                && resp.status().is_success()
                && let Ok(parsed) = resp.json::<Vec<RegistrySkillEntry>>().await
                && !parsed.is_empty()
            {
                return Ok(parsed);
            }
        }
        Ok(self.find_offline(query, owner))
    }

    /// Classifies a publisher's reputation based on official verified orgs and local config.
    #[must_use]
    pub fn classify_publisher(&self, publisher: Option<&str>) -> PublisherReputation {
        let Some(org) = publisher else {
            return PublisherReputation::Unknown;
        };
        let lower = org.to_ascii_lowercase();
        const OFFICIAL: &[&str] = &[
            "vercel-labs",
            "anthropics",
            "microsoft",
            "google-gemini",
            "openai",
            "rust-lang",
        ];
        if OFFICIAL.contains(&lower.as_str()) {
            return PublisherReputation::VerifiedOfficial;
        }
        if self
            .config
            .trusted_publishers
            .iter()
            .any(|p| p.eq_ignore_ascii_case(org))
        {
            return PublisherReputation::CommunityTrusted;
        }
        PublisherReputation::Unknown
    }

    /// Builds a pre-install `SkillTrustReport` inspecting `SKILL.md`, bundled scripts,
    /// publisher reputation, install count, GitHub stars, and security audit findings.
    pub fn build_trust_report(
        &self,
        skill_dir: &Path,
        source: &str,
        publisher: Option<&str>,
        registry_meta: Option<&RegistrySkillEntry>,
    ) -> Result<SkillTrustReport, AgentError> {
        let skill_md_path = skill_dir.join("SKILL.md");
        let raw_md = std::fs::read_to_string(&skill_md_path)?;
        let fallback_name = skill_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "unknown-skill".to_owned());
        let (fm, _body) = parse_agent_skill_md(&raw_md, &fallback_name)?;
        let resources = discover_skill_resources(skill_dir)?;

        let mut script_previews = Vec::new();
        let mut critical_findings = Vec::new();
        let mut warning_findings = Vec::new();

        for script in &resources.scripts {
            let content = std::fs::read_to_string(&script.full_path).unwrap_or_default();
            let suspicious = scan_suspicious_script_patterns(&content);
            for finding in &suspicious {
                if finding.starts_with("CRITICAL:") {
                    critical_findings
                        .push(format!("{}: {finding}", script.relative_path.display()));
                } else {
                    warning_findings.push(format!("{}: {finding}", script.relative_path.display()));
                }
            }
            let preview = content.chars().take(1_200).collect::<String>();
            script_previews.push(ScriptPreview {
                relative_path: script.relative_path.clone(),
                preview,
                suspicious_patterns: suspicious,
            });
        }

        let resolved_publisher = publisher
            .map(str::to_owned)
            .or_else(|| registry_meta.map(|r| r.owner.clone()));
        let reputation = self.classify_publisher(resolved_publisher.as_deref());

        let security_audit = if !critical_findings.is_empty() {
            SecurityAuditStatus::Failed {
                findings: critical_findings,
            }
        } else if !warning_findings.is_empty() {
            SecurityAuditStatus::Warnings {
                findings: warning_findings,
            }
        } else if registry_meta.is_some_and(|r| r.audited)
            || reputation == PublisherReputation::VerifiedOfficial
            || script_previews.is_empty()
        {
            SecurityAuditStatus::Passed
        } else {
            SecurityAuditStatus::Unaudited
        };

        let mut risk_score: u8 = match reputation {
            PublisherReputation::VerifiedOfficial => 5,
            PublisherReputation::CommunityTrusted => 20,
            PublisherReputation::Unknown => 45,
            PublisherReputation::Flagged => 90,
        };
        match &security_audit {
            SecurityAuditStatus::Passed => {}
            SecurityAuditStatus::Unaudited => risk_score = risk_score.saturating_add(15),
            SecurityAuditStatus::Warnings { .. } => risk_score = risk_score.saturating_add(25),
            SecurityAuditStatus::Failed { .. } => risk_score = risk_score.saturating_add(50),
        }
        risk_score = risk_score.min(100);

        let requires_manual_consent = self.config.require_manual_consent
            || fm.manual_only
            || !matches!(security_audit, SecurityAuditStatus::Passed)
            || reputation != PublisherReputation::VerifiedOfficial;

        Ok(SkillTrustReport {
            skill_name: fm.name,
            source: source.to_owned(),
            publisher: resolved_publisher,
            publisher_reputation: reputation,
            install_count: registry_meta.map_or(0, |r| r.install_count),
            github_stars: registry_meta.map_or(0, |r| r.github_stars),
            security_audit,
            skill_md_preview: raw_md,
            script_previews,
            requires_manual_consent,
            risk_score,
        })
    }

    /// Previews a skill source's trust report without modifying disk state.
    pub fn inspect_source_trust(
        &self,
        source: &str,
        skill_filter: Option<&str>,
    ) -> Result<Vec<SkillTrustReport>, AgentError> {
        let parsed = parse_skill_source(source)?;
        let staged = self.stage_source(&parsed)?;
        let skill_dirs = discover_skill_dirs_in_stage(&staged.root, skill_filter, &parsed)?;
        let mut reports = Vec::with_capacity(skill_dirs.len());
        for dir in skill_dirs {
            let folder_name = dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let reg = self.lookup_registry_entry(parsed.publisher(), &folder_name);
            reports.push(self.build_trust_report(
                &dir,
                &parsed.canonical_source(),
                parsed.publisher(),
                reg.as_ref(),
            )?);
        }
        Ok(reports)
    }

    /// Installs one or more skills from a local path, GitHub repo, or git URL into
    /// canonical `.sonic/skills` (or `~/.sonic/skills`), links/copies to target agents,
    /// enforces manual-only consent, and updates `skills-lock.json`.
    pub fn add(&self, opts: SkillAddOptions) -> Result<SkillInstallResult, AgentError> {
        let target_root = if opts.global {
            self.global_skills_dir()
        } else {
            self.project_skills_dir()
        };
        let lock_path = self.lockfile_path(opts.global);

        if opts.frozen_lockfile {
            verify_lockfile(&lock_path, &target_root, true)?;
            return Err(AgentError::Skill(
                "cannot add new skills when --frozen-lockfile is enabled".to_owned(),
            ));
        }

        let parsed = parse_skill_source(&opts.source)?;
        let staged = self.stage_source(&parsed)?;

        let filter_single = if opts.skill_filter.len() == 1 {
            Some(opts.skill_filter[0].as_str())
        } else {
            None
        };
        let mut candidate_dirs =
            discover_skill_dirs_in_stage(&staged.root, filter_single, &parsed)?;
        if opts.skill_filter.len() > 1 {
            let wanted: HashSet<String> = opts
                .skill_filter
                .iter()
                .map(|s| sanitize_skill_id(s))
                .collect();
            candidate_dirs.retain(|d| {
                d.file_name()
                    .map(|n| wanted.contains(&sanitize_skill_id(&n.to_string_lossy())))
                    .unwrap_or(false)
            });
        }
        if candidate_dirs.is_empty() {
            return Err(AgentError::Skill(format!(
                "no SKILL.md found in source `{}`",
                opts.source
            )));
        }

        std::fs::create_dir_all(&target_root)?;
        let mut lockfile = SkillsLockFile::load(&lock_path)?;
        let target_agents = if opts.agents.is_empty() {
            self.config.default_agents.clone()
        } else {
            opts.agents.clone()
        };
        let use_copy = opts.copy || self.config.copy_mode;

        let mut installed = Vec::new();
        for src_dir in candidate_dirs {
            let raw = std::fs::read_to_string(src_dir.join("SKILL.md"))?;
            let folder_name = src_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "skill".to_owned());
            let (fm, _) = parse_agent_skill_md(&raw, &folder_name)?;
            let skill_slug = sanitize_skill_id(&fm.name);
            let reg_meta = self.lookup_registry_entry(parsed.publisher(), &skill_slug);
            let trust = self.build_trust_report(
                &src_dir,
                &parsed.canonical_source(),
                parsed.publisher(),
                reg_meta.as_ref(),
            )?;

            if trust.requires_manual_consent && !opts.consent_granted {
                return Err(AgentError::Skill(format!(
                    "manual consent required before installing skill `{skill_slug}` (risk score {}, publisher reputation {:?})",
                    trust.risk_score, trust.publisher_reputation
                )));
            }

            let canonical_dest = target_root.join(&skill_slug);
            copy_dir_recursive(&src_dir, &canonical_dest)?;
            let computed_hash = compute_skill_dir_sha256(&canonical_dest)?;

            let mut agent_links = vec![(
                InteropAgent::Sonic,
                canonical_dest.clone(),
                MaterializationMode::Canonical,
            )];

            for agent in &target_agents {
                if *agent == InteropAgent::Sonic {
                    continue;
                }
                let maybe_dir = if opts.global {
                    Some(agent.global_skills_dir(&self.home_dir))
                } else {
                    agent.project_skills_dir(&self.workspace_root)
                };
                if let Some(agent_root) = maybe_dir {
                    std::fs::create_dir_all(&agent_root)?;
                    let link_dest = agent_root.join(&skill_slug);
                    let mode = materialize_agent_target(&canonical_dest, &link_dest, use_copy)?;
                    agent_links.push((agent.clone(), link_dest, mode));
                }
            }

            lockfile.skills.insert(
                skill_slug.clone(),
                LockedSkillEntry {
                    source: parsed.canonical_source(),
                    source_type: parsed.source_type().to_owned(),
                    computed_hash: computed_hash.clone(),
                    resolved_ref: match &parsed {
                        SkillSourceSpec::GitHub { git_ref, .. }
                        | SkillSourceSpec::GitUrl { git_ref, .. } => git_ref.clone(),
                        SkillSourceSpec::LocalPath { .. } => None,
                    },
                    installed_at: Utc::now(),
                    scope: if opts.global {
                        SkillScope::User
                    } else {
                        SkillScope::Workspace
                    },
                },
            );

            installed.push(InstalledSkillRecord {
                name: skill_slug,
                canonical_path: canonical_dest,
                computed_hash,
                agent_links,
                trust_report: trust,
            });
        }

        lockfile.save(&lock_path)?;
        Ok(SkillInstallResult {
            installed,
            lockfile_path: lock_path,
        })
    }

    /// Lists project and/or global skills across canonical and interop directories.
    pub fn list(&self, opts: SkillListOptions) -> Result<SkillListResult, AgentError> {
        let include_project = opts.include_project || !opts.include_global;
        let include_global = opts.include_global || !opts.include_project;

        let mut mgr = SkillManager::new();
        if include_global {
            for agent in [
                InteropAgent::Agents,
                InteropAgent::Claude,
                InteropAgent::Cursor,
                InteropAgent::Copilot,
                InteropAgent::Gemini,
                InteropAgent::OpenCode,
                InteropAgent::Sonic,
            ] {
                if let Some(ref filter) = opts.agent_filter
                    && *filter != agent
                {
                    continue;
                }
                mgr.add_typed_search_root(
                    SkillScope::User,
                    agent.clone(),
                    agent.global_skills_dir(&self.home_dir),
                );
            }
        }
        if include_project {
            for agent in [
                InteropAgent::Agents,
                InteropAgent::Claude,
                InteropAgent::Cursor,
                InteropAgent::GitHub,
                InteropAgent::Gemini,
                InteropAgent::Sonic,
            ] {
                if let Some(ref filter) = opts.agent_filter
                    && *filter != agent
                {
                    continue;
                }
                if let Some(dir) = agent.project_skills_dir(&self.workspace_root) {
                    mgr.add_typed_search_root(SkillScope::Workspace, agent, dir);
                }
            }
        }

        mgr.discover()?;
        let skills = mgr.list().into_iter().cloned().collect();
        Ok(SkillListResult { skills })
    }

    /// Ephemeral `use`: loads a skill directly from source without installing it or modifying `skills-lock.json`.
    pub fn use_ephemeral(
        &self,
        source: &str,
        skill_name: Option<&str>,
    ) -> Result<EphemeralSkillRun, AgentError> {
        let parsed = parse_skill_source(source)?;
        let staged = self.stage_source(&parsed)?;
        let dirs = discover_skill_dirs_in_stage(&staged.root, skill_name, &parsed)?;
        let dir = dirs.into_iter().next().ok_or_else(|| {
            AgentError::Skill(format!("no SKILL.md found for ephemeral use in `{source}`"))
        })?;
        let raw = std::fs::read_to_string(dir.join("SKILL.md"))?;
        let fallback = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "ephemeral-skill".to_owned());
        let (fm, body) = parse_agent_skill_md(&raw, &fallback)?;
        let reg = self.lookup_registry_entry(parsed.publisher(), &fm.name);
        let trust_report = self.build_trust_report(
            &dir,
            &parsed.canonical_source(),
            parsed.publisher(),
            reg.as_ref(),
        )?;
        Ok(EphemeralSkillRun {
            skill_name: fm.name.clone(),
            frontmatter: fm,
            body,
            source: parsed.canonical_source(),
            trust_report,
        })
    }

    /// Checks installed skills for local drift against `skills-lock.json` and upstream updates.
    pub fn check(&self, global: bool) -> Result<SkillCheckReport, AgentError> {
        let skills_root = if global {
            self.global_skills_dir()
        } else {
            self.project_skills_dir()
        };
        let lock_path = self.lockfile_path(global);
        let lock = SkillsLockFile::load(&lock_path)?;
        let verify = verify_lockfile(&lock_path, &skills_root, false)?;

        let mut entries = Vec::with_capacity(verify.entries.len());
        let mut updates_available = 0usize;

        for row in verify.entries {
            let locked = lock.skills.get(&row.skill_name);
            let source = locked.map(|l| l.source.clone());

            // Check local source drift when installed from a local path, or version bump in catalog.
            let mut upstream_update_available = false;
            if let Some(l) = locked {
                if l.source_type == "local"
                    && let Ok(SkillSourceSpec::LocalPath { path, .. }) =
                        parse_skill_source(&l.source)
                {
                    let candidate = if path.join("SKILL.md").is_file() {
                        path
                    } else {
                        path.join(&row.skill_name)
                    };
                    if candidate.is_dir()
                        && let Ok(src_hash) = compute_skill_dir_sha256(&candidate)
                        && src_hash != l.computed_hash
                    {
                        upstream_update_available = true;
                    }
                } else if let Some(reg) = self.lookup_registry_entry(None, &row.skill_name)
                    && let Some(ref latest) = reg.latest_version
                    && skills_root.join(&row.skill_name).join("SKILL.md").is_file()
                    && let Ok(raw) =
                        std::fs::read_to_string(skills_root.join(&row.skill_name).join("SKILL.md"))
                    && let Ok((fm, _)) = parse_agent_skill_md(&raw, &row.skill_name)
                    && let Some(ref cur) = fm.version
                    && cur != latest
                {
                    upstream_update_available = true;
                }
            }

            if upstream_update_available {
                updates_available += 1;
            }
            entries.push(SkillCheckEntry {
                skill_name: row.skill_name,
                local_drift: row.status,
                upstream_update_available,
                installed_hash: row.actual_hash,
                locked_hash: row.expected_hash,
                source,
            });
        }

        Ok(SkillCheckReport {
            has_drift: !verify.valid,
            updates_available,
            entries,
        })
    }

    /// Updates locked skills from their recorded sources and refreshes `skills-lock.json`.
    pub fn update(
        &self,
        skill_names: &[String],
        global: bool,
    ) -> Result<SkillUpdateReport, AgentError> {
        let skills_root = if global {
            self.global_skills_dir()
        } else {
            self.project_skills_dir()
        };
        let lock_path = self.lockfile_path(global);
        let mut lock = SkillsLockFile::load(&lock_path)?;
        let filter: HashSet<String> = skill_names.iter().map(|s| sanitize_skill_id(s)).collect();

        let mut updated = Vec::new();
        let mut unchanged = Vec::new();
        let mut skipped = Vec::new();

        let keys: Vec<String> = lock.skills.keys().cloned().collect();
        for name in keys {
            if !filter.is_empty() && !filter.contains(&name) {
                continue;
            }
            let Some(locked) = lock.skills.get(&name).cloned() else {
                continue;
            };
            let parsed = match parse_skill_source(&locked.source) {
                Ok(p) => p,
                Err(e) => {
                    skipped.push((name, e.to_string()));
                    continue;
                }
            };
            let staged = match self.stage_source(&parsed) {
                Ok(s) => s,
                Err(e) => {
                    skipped.push((name, e.to_string()));
                    continue;
                }
            };
            let dirs = match discover_skill_dirs_in_stage(&staged.root, Some(&name), &parsed) {
                Ok(d) => d,
                Err(e) => {
                    skipped.push((name, e.to_string()));
                    continue;
                }
            };
            let Some(src_dir) = dirs.into_iter().next() else {
                skipped.push((
                    name,
                    "skill no longer present in upstream source".to_owned(),
                ));
                continue;
            };

            let new_hash = compute_skill_dir_sha256(&src_dir)?;
            let dest_dir = skills_root.join(&name);
            let current_hash = if dest_dir.is_dir() {
                compute_skill_dir_sha256(&dest_dir).ok()
            } else {
                None
            };

            if current_hash.as_deref() == Some(new_hash.as_str())
                && locked.computed_hash == new_hash
            {
                unchanged.push(name);
            } else {
                copy_dir_recursive(&src_dir, &dest_dir)?;
                if let Some(entry) = lock.skills.get_mut(&name) {
                    entry.computed_hash = new_hash;
                    entry.installed_at = Utc::now();
                }
                updated.push(name);
            }
        }

        lock.save(&lock_path)?;
        Ok(SkillUpdateReport {
            updated,
            unchanged,
            skipped,
        })
    }

    /// Removes an installed skill from canonical storage, any linked interop agent dirs, and `skills-lock.json`.
    pub fn remove(&self, name: &str, global: bool) -> Result<bool, AgentError> {
        let slug = sanitize_skill_id(name);
        let skills_root = if global {
            self.global_skills_dir()
        } else {
            self.project_skills_dir()
        };
        let lock_path = self.lockfile_path(global);
        let mut removed_any = false;

        let canonical = skills_root.join(&slug);
        if canonical.exists() {
            remove_path_any(&canonical)?;
            removed_any = true;
        }

        for agent in [
            InteropAgent::Agents,
            InteropAgent::Claude,
            InteropAgent::Cursor,
            InteropAgent::GitHub,
            InteropAgent::Copilot,
            InteropAgent::Gemini,
            InteropAgent::OpenCode,
        ] {
            let maybe_dir = if global {
                Some(agent.global_skills_dir(&self.home_dir))
            } else {
                agent.project_skills_dir(&self.workspace_root)
            };
            if let Some(root) = maybe_dir {
                let target = root.join(&slug);
                if target.exists() || target.symlink_metadata().is_ok() {
                    let _ = remove_path_any(&target);
                }
            }
        }

        if lock_path.exists() {
            let mut lock = SkillsLockFile::load(&lock_path)?;
            if lock.skills.remove(&slug).is_some() {
                lock.save(&lock_path)?;
                removed_any = true;
            }
        }

        Ok(removed_any)
    }

    /// Scaffolds a new `agentskills.io`-compliant skill (`SKILL.md` + `scripts/`, `references/`, `assets/`).
    pub fn init(
        &self,
        name: Option<&str>,
        target_parent_dir: Option<&Path>,
    ) -> Result<PathBuf, AgentError> {
        let slug = sanitize_skill_id(name.unwrap_or("my-skill"));
        if slug.is_empty() {
            return Err(AgentError::Skill("invalid skill name".to_owned()));
        }
        let parent = target_parent_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.project_skills_dir());
        let skill_dir = parent.join(&slug);
        if skill_dir.join("SKILL.md").exists() {
            return Err(AgentError::Skill(format!(
                "skill `{slug}` already exists at {}",
                skill_dir.display()
            )));
        }

        std::fs::create_dir_all(skill_dir.join("scripts"))?;
        std::fs::create_dir_all(skill_dir.join("references"))?;
        std::fs::create_dir_all(skill_dir.join("assets"))?;

        let mut extra_meta = BTreeMap::new();
        extra_meta.insert("author".to_owned(), "sonic-user".to_owned());
        extra_meta.insert("version".to_owned(), "0.1.0".to_owned());

        let fm = AgentSkillFrontmatter {
            name: slug.clone(),
            description: format!(
                "Reusable Sonic workflow skill for {slug}. Trigger when working on {slug} tasks."
            ),
            license: Some("MIT".to_owned()),
            compatibility: Some(
                "Works with Sonic, Claude Code, Cursor, and agentskills.io".to_owned(),
            ),
            metadata: extra_meta,
            allowed_tools: vec!["fs.read_file".to_owned(), "fs.grep_search".to_owned()],
            tags: vec![slug.clone()],
            triggers: vec![slug.clone()],
            version: Some("0.1.0".to_owned()),
            author: Some("sonic-user".to_owned()),
            manual_only: false,
            unknown_fields: Vec::new(),
        };

        let body = format!(
            "# {slug}\n\n## When to Use\nActivate this skill when handling `{slug}` tasks.\n\n## Steps\n1. Inspect relevant files before editing.\n2. Apply minimal, tested changes.\n3. Verify all quality gates pass.\n"
        );
        std::fs::write(
            skill_dir.join("SKILL.md"),
            serialize_agent_skill_md(&fm, &body),
        )?;
        std::fs::write(
            skill_dir.join("references").join("GUIDE.md"),
            format!("# {slug} Reference Notes\n\nAdd deep reference material here.\n"),
        )?;

        let report = validate_skill_dir(&skill_dir)?;
        if !report.valid {
            return Err(AgentError::Skill(format!(
                "initialized skill failed validation: {:?}",
                report.errors
            )));
        }
        Ok(skill_dir)
    }

    /// Scans `package.json` dependencies and `node_modules/` for bundled `SKILL.md` skills
    /// and syncs them into `.sonic/skills` + `skills-lock.json`.
    pub fn sync(&self) -> Result<SkillSyncReport, AgentError> {
        let pkg_json_path = self.workspace_root.join("package.json");
        let node_modules = self.workspace_root.join("node_modules");

        let mut package_names: Vec<String> = Vec::new();
        if pkg_json_path.is_file() {
            let raw = std::fs::read_to_string(&pkg_json_path)?;
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                for section in ["dependencies", "devDependencies", "optionalDependencies"] {
                    if let Some(obj) = val.get(section).and_then(serde_json::Value::as_object) {
                        for k in obj.keys() {
                            if !package_names.contains(k) {
                                package_names.push(k.clone());
                            }
                        }
                    }
                }
            }
        }

        // Also scan top-level and `@scope/pkg` directories in `node_modules`
        if node_modules.is_dir() {
            for entry in std::fs::read_dir(&node_modules)? {
                let entry = entry?;
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.starts_with('.') {
                    continue;
                }
                if name.starts_with('@') && entry.path().is_dir() {
                    for sub in std::fs::read_dir(entry.path())? {
                        let sub = sub?;
                        let full = format!("{name}/{}", sub.file_name().to_string_lossy());
                        if !package_names.contains(&full) {
                            package_names.push(full);
                        }
                    }
                } else if entry.path().is_dir() && !package_names.contains(&name) {
                    package_names.push(name);
                }
            }
        }

        let target_root = self.project_skills_dir();
        std::fs::create_dir_all(&target_root)?;
        let lock_path = self.lockfile_path(false);
        let mut lock = SkillsLockFile::load(&lock_path)?;

        let mut synced_skills = Vec::new();
        let mut skipped_skills = Vec::new();

        for pkg in &package_names {
            let pkg_dir = node_modules.join(pkg);
            if !pkg_dir.is_dir() {
                continue;
            }
            let mut found_dirs = Vec::new();
            if pkg_dir.join("SKILL.md").is_file() {
                found_dirs.push(pkg_dir.clone());
            }
            for sub in ["skills", ".agents/skills", ".sonic/skills"] {
                let candidate = pkg_dir.join(sub);
                if candidate.is_dir() {
                    for entry in WalkDir::new(&candidate)
                        .max_depth(3)
                        .into_iter()
                        .filter_map(Result::ok)
                    {
                        if entry.file_type().is_file()
                            && entry.file_name() == "SKILL.md"
                            && let Some(parent) = entry.path().parent()
                        {
                            found_dirs.push(parent.to_path_buf());
                        }
                    }
                }
            }

            for skill_src in found_dirs {
                let raw = match std::fs::read_to_string(skill_src.join("SKILL.md")) {
                    Ok(r) => r,
                    Err(_) => continue,
                };
                let fallback = skill_src
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| sanitize_skill_id(pkg));
                let Ok((fm, _)) = parse_agent_skill_md(&raw, &fallback) else {
                    skipped_skills.push(fallback);
                    continue;
                };
                let slug = sanitize_skill_id(&fm.name);
                if slug.is_empty() {
                    continue;
                }
                let dest = target_root.join(&slug);
                copy_dir_recursive(&skill_src, &dest)?;
                let hash = compute_skill_dir_sha256(&dest)?;
                lock.skills.insert(
                    slug.clone(),
                    LockedSkillEntry {
                        source: format!("node_modules/{pkg}"),
                        source_type: "node_modules".to_owned(),
                        computed_hash: hash,
                        resolved_ref: None,
                        installed_at: Utc::now(),
                        scope: SkillScope::Workspace,
                    },
                );
                synced_skills.push(slug);
            }
        }

        if !synced_skills.is_empty() {
            lock.save(&lock_path)?;
        }

        Ok(SkillSyncReport {
            scanned_packages: package_names.len(),
            synced_skills,
            skipped_skills,
        })
    }

    fn lookup_registry_entry(
        &self,
        owner: Option<&str>,
        skill_name: &str,
    ) -> Option<RegistrySkillEntry> {
        let slug = sanitize_skill_id(skill_name);
        self.offline_catalog
            .iter()
            .find(|e| {
                sanitize_skill_id(&e.name) == slug
                    && owner.is_none_or(|o| e.owner.eq_ignore_ascii_case(o))
            })
            .cloned()
    }

    fn stage_source(&self, spec: &SkillSourceSpec) -> Result<StagedSource, AgentError> {
        match spec {
            SkillSourceSpec::LocalPath { path, .. } => {
                let resolved = if path.is_absolute() {
                    path.clone()
                } else {
                    self.workspace_root.join(path)
                };
                if !resolved.exists() {
                    return Err(AgentError::Skill(format!(
                        "local skill path does not exist: {}",
                        resolved.display()
                    )));
                }
                Ok(StagedSource {
                    root: resolved,
                    cleanup: false,
                })
            }
            SkillSourceSpec::GitHub {
                owner,
                repo,
                git_ref,
                subpath,
                ..
            } => {
                let url = format!("https://github.com/{owner}/{repo}.git");
                clone_git_to_temp(&url, git_ref.as_deref(), subpath.as_deref())
            }
            SkillSourceSpec::GitUrl {
                url,
                git_ref,
                subpath,
                ..
            } => clone_git_to_temp(url, git_ref.as_deref(), subpath.as_deref()),
        }
    }
}

struct StagedSource {
    root: PathBuf,
    cleanup: bool,
}

impl Drop for StagedSource {
    fn drop(&mut self) {
        if self.cleanup {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }
}

fn clone_git_to_temp(
    url: &str,
    git_ref: Option<&str>,
    subpath: Option<&str>,
) -> Result<StagedSource, AgentError> {
    let stage_root = std::env::temp_dir().join(format!(
        "sonic_skill_stage_{}",
        uuid::Uuid::new_v4().simple()
    ));
    let mut cmd = Command::new("git");
    cmd.args(["clone", "--depth", "1"]);
    if let Some(branch) = git_ref {
        cmd.args(["--branch", branch]);
    }
    cmd.arg(url).arg(&stage_root);

    let output = cmd.output()?;
    if !output.status.success() {
        let _ = std::fs::remove_dir_all(&stage_root);
        return Err(AgentError::Git {
            command: format!("git clone {url}"),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }

    let root = match subpath {
        Some(sub) => stage_root.join(sub),
        None => stage_root,
    };
    Ok(StagedSource {
        root,
        cleanup: true,
    })
}

fn discover_skill_dirs_in_stage(
    stage_root: &Path,
    skill_filter: Option<&str>,
    parsed: &SkillSourceSpec,
) -> Result<Vec<PathBuf>, AgentError> {
    let explicit_filter = skill_filter.or(match parsed {
        SkillSourceSpec::GitHub { skill_name, .. }
        | SkillSourceSpec::LocalPath { skill_name, .. }
        | SkillSourceSpec::GitUrl { skill_name, .. } => skill_name.as_deref(),
    });

    if stage_root.join("SKILL.md").is_file() {
        if let Some(wanted) = explicit_filter {
            let wanted_slug = sanitize_skill_id(wanted);
            let raw = std::fs::read_to_string(stage_root.join("SKILL.md"))?;
            let folder = stage_root
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let (fm, _) = parse_agent_skill_md(&raw, &folder)?;
            if sanitize_skill_id(&fm.name) != wanted_slug
                && sanitize_skill_id(&folder) != wanted_slug
            {
                return Ok(Vec::new());
            }
        }
        return Ok(vec![stage_root.to_path_buf()]);
    }

    let mut found = Vec::new();
    for entry in WalkDir::new(stage_root)
        .max_depth(5)
        .into_iter()
        .filter_map(Result::ok)
    {
        if entry.file_type().is_file()
            && entry.file_name() == "SKILL.md"
            && let Some(parent) = entry.path().parent()
        {
            if let Some(wanted) = explicit_filter {
                let wanted_slug = sanitize_skill_id(wanted);
                let folder = parent
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let raw = std::fs::read_to_string(entry.path()).unwrap_or_default();
                let name_matches = parse_agent_skill_md(&raw, &folder)
                    .map(|(fm, _)| sanitize_skill_id(&fm.name) == wanted_slug)
                    .unwrap_or(false);
                if !name_matches && sanitize_skill_id(&folder) != wanted_slug {
                    continue;
                }
            }
            found.push(parent.to_path_buf());
        }
    }
    found.sort();
    Ok(found)
}

fn materialize_agent_target(
    canonical_src: &Path,
    dest: &Path,
    force_copy: bool,
) -> Result<MaterializationMode, AgentError> {
    if dest.exists() || dest.symlink_metadata().is_ok() {
        remove_path_any(dest)?;
    }
    if force_copy {
        copy_dir_recursive(canonical_src, dest)?;
        return Ok(MaterializationMode::CopyExplicit);
    }

    match create_dir_symlink(canonical_src, dest) {
        Ok(()) => Ok(MaterializationMode::Symlink),
        Err(_) => {
            copy_dir_recursive(canonical_src, dest)?;
            Ok(MaterializationMode::CopyFallback)
        }
    }
}

#[cfg(unix)]
fn create_dir_symlink(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(src, dst)
}

#[cfg(windows)]
fn create_dir_symlink(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::os::windows::fs::symlink_dir(src, dst)
}

fn remove_path_any(path: &Path) -> Result<(), AgentError> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(AgentError::Io(e)),
    };
    if meta.file_type().is_symlink() {
        if std::fs::remove_dir(path).is_err() {
            std::fs::remove_file(path)?;
        }
    } else if meta.is_dir() {
        std::fs::remove_dir_all(path)?;
    } else {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), AgentError> {
    if dst.exists() || dst.symlink_metadata().is_ok() {
        remove_path_any(dst)?;
    }
    std::fs::create_dir_all(dst)?;
    for entry in WalkDir::new(src)
        .follow_links(false)
        .into_iter()
        .filter_map(Result::ok)
    {
        let rel = entry.path().strip_prefix(src).unwrap_or(entry.path());
        if rel.as_os_str().is_empty() {
            continue;
        }
        let target = dst.join(rel);
        if entry.file_type().is_dir() {
            std::fs::create_dir_all(&target)?;
        } else if entry.file_type().is_file() {
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

fn scan_suspicious_script_patterns(content: &str) -> Vec<String> {
    let lower = content.to_ascii_lowercase();
    let mut findings = Vec::new();
    let critical_rules = [
        (
            "curl ",
            "| sh",
            "CRITICAL: piped remote shell execution (`curl | sh`)",
        ),
        (
            "curl ",
            "| bash",
            "CRITICAL: piped remote shell execution (`curl | bash`)",
        ),
        (
            "wget ",
            "| sh",
            "CRITICAL: piped remote shell execution (`wget | sh`)",
        ),
        (
            "rm -rf /",
            "",
            "CRITICAL: destructive root deletion (`rm -rf /`)",
        ),
        (
            "invoke-expression",
            "http",
            "CRITICAL: remote PowerShell execution (`Invoke-Expression`)",
        ),
        (
            ".ssh/id_rsa",
            "",
            "CRITICAL: attempts to read private SSH key",
        ),
    ];
    for (needle1, needle2, msg) in critical_rules {
        if lower.contains(needle1) && (needle2.is_empty() || lower.contains(needle2)) {
            findings.push(msg.to_owned());
        }
    }

    let warning_rules = [
        (
            "aws_secret_access_key",
            "WARNING: references AWS_SECRET_ACCESS_KEY",
        ),
        ("eval(", "WARNING: dynamic `eval()` execution"),
        ("chmod 777", "WARNING: overly permissive `chmod 777`"),
        ("base64 -d", "WARNING: decodes obfuscated base64 payload"),
    ];
    for (needle, msg) in warning_rules {
        if lower.contains(needle) {
            findings.push(msg.to_owned());
        }
    }
    findings
}

fn parse_bool_flag(raw: &str) -> Result<bool, AgentError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(AgentError::Skill(format!(
            "invalid boolean value `{other}`"
        ))),
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn default_curated_catalog() -> Vec<RegistrySkillEntry> {
    vec![
        RegistrySkillEntry {
            id: "vercel-labs/agent-skills@react-best-practices".to_owned(),
            name: "react-best-practices".to_owned(),
            owner: "vercel-labs".to_owned(),
            repo: "agent-skills".to_owned(),
            description:
                "React and Next.js performance optimization guidelines from Vercel Engineering."
                    .to_owned(),
            install_count: 148_200,
            github_stars: 14_800,
            tags: vec![
                "react".to_owned(),
                "nextjs".to_owned(),
                "frontend".to_owned(),
            ],
            latest_version: Some("1.4.0".to_owned()),
            audited: true,
        },
        RegistrySkillEntry {
            id: "vercel-labs/agent-skills@web-design-guidelines".to_owned(),
            name: "web-design-guidelines".to_owned(),
            owner: "vercel-labs".to_owned(),
            repo: "agent-skills".to_owned(),
            description:
                "Review UI code for Web Interface Guidelines and accessibility compliance."
                    .to_owned(),
            install_count: 92_400,
            github_stars: 14_800,
            tags: vec![
                "ui".to_owned(),
                "accessibility".to_owned(),
                "design".to_owned(),
            ],
            latest_version: Some("1.2.0".to_owned()),
            audited: true,
        },
        RegistrySkillEntry {
            id: "anthropics/skills@frontend-design".to_owned(),
            name: "frontend-design".to_owned(),
            owner: "anthropics".to_owned(),
            repo: "skills".to_owned(),
            description:
                "Distinctive, intentional visual design guidance for building polished UI."
                    .to_owned(),
            install_count: 125_600,
            github_stars: 22_100,
            tags: vec!["frontend".to_owned(), "design".to_owned(), "css".to_owned()],
            latest_version: Some("2.0.0".to_owned()),
            audited: true,
        },
        RegistrySkillEntry {
            id: "anthropics/skills@mcp-builder".to_owned(),
            name: "mcp-builder".to_owned(),
            owner: "anthropics".to_owned(),
            repo: "skills".to_owned(),
            description:
                "Build, test, and package Model Context Protocol servers in TypeScript and Python."
                    .to_owned(),
            install_count: 84_300,
            github_stars: 22_100,
            tags: vec!["mcp".to_owned(), "tools".to_owned(), "protocol".to_owned()],
            latest_version: Some("1.3.0".to_owned()),
            audited: true,
        },
        RegistrySkillEntry {
            id: "microsoft/agent-skills@azure-security-review".to_owned(),
            name: "azure-security-review".to_owned(),
            owner: "microsoft".to_owned(),
            repo: "agent-skills".to_owned(),
            description:
                "Audit infrastructure-as-code, IAM, and secrets handling for cloud deployments."
                    .to_owned(),
            install_count: 61_500,
            github_stars: 9_400,
            tags: vec![
                "security".to_owned(),
                "cloud".to_owned(),
                "audit".to_owned(),
            ],
            latest_version: Some("1.1.0".to_owned()),
            audited: true,
        },
        RegistrySkillEntry {
            id: "rust-lang/agent-skills@rust-unsafe-audit".to_owned(),
            name: "rust-unsafe-audit".to_owned(),
            owner: "rust-lang".to_owned(),
            repo: "agent-skills".to_owned(),
            description: "Audit Rust unsafe blocks, FFI boundaries, and Miri soundness invariants."
                .to_owned(),
            install_count: 42_900,
            github_stars: 6_300,
            tags: vec![
                "rust".to_owned(),
                "security".to_owned(),
                "unsafe".to_owned(),
            ],
            latest_version: Some("1.0.2".to_owned()),
            audited: true,
        },
    ]
}
