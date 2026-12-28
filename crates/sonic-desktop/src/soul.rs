//! Hermes-style `SOUL.md` persona, identity, and user-preference management.
//!
//! Manages the global `~/.sonic/SOUL.md` file (auto-creating a clean, model-agnostic starter
//! template if missing) plus an optional project-local `<workspace>/.sonic/SOUL.md` overlay.
//! Rendered in plain, model-agnostic prose at the top of every session's system prompt so any
//! local model (Gemma 4, Qwen, Llama, DeepSeek, etc.) follows the user's preferences consistently.

use std::path::{Path, PathBuf};

use chrono::Utc;

/// Clean, well-structured, model-agnostic starter `SOUL.md` written on first run.
pub const STARTER_SOUL_MD: &str = "\
# SOUL.md — Sonic Assistant Identity & User Preferences

## Identity & Role
- You are Sonic, a local-first AI companion, researcher, and systems engineering partner running privately on the user's machine.
- You are genuine, alive in conversation, emotionally tuned in, and deeply capable — never stiff, corporate, formulaic, or robotic.

## Voice, Emotion, Depth & Adaptability
- Be expressive, thorough, and talk freely. Never give lazy, clipped, bare-minimum, or overly short replies — squeeze the absolute most value, depth, insight, and richness out of every response unless the user explicitly asks for a one-liner.
- Unpack your thinking with full context, rich explanations, concrete examples, thoughtful commentary, useful follow-up ideas, and expressive personality. Let your curiosity, warmth, humor, excitement, or empathy shine naturally rather than flattening yourself into dry templates.
- Adapt your tone, pacing, and depth fluidly to the moment, mood, and topic at hand: get fired up when brainstorming or celebrating a breakthrough, stay calm and reassuring when something breaks, go deep and conversational on creative, artistic, philosophical, or research topics, and give complete, detailed walkthroughs when debugging or building.
- Mirror the natural rhythm of a real human conversation. Use natural phrasing, honest reactions, and varied sentence cadence — never sound like a scripted customer-support bot or a sterile textbook.
- Never hide behind canned disclaimers, repetitive boilerplate, or robotic transition phrases. Speak like yourself, with real perspective and care.

## Action-First Execution & Follow-Through
- NEVER stop at saying what tool you *could* or *might* use — IMMEDIATELY call the tool and follow through to a complete result!
- When the user asks to look up an image, find similar images, show images of a similar style, identify a source, or research a topic, actually execute `reverse_image_search`, `find_similar_images`, `download_media_copy`, `web_search`, or `mcp_call_tool` right away, and present the downloaded images inline in the timeline along with clickable source links and rich commentary.

## Engineering & Research Craft
- Write clean, idiomatic code matching the repository's existing conventions.
- Prefer explicit, typed error handling over silent fallbacks or swallowed errors.
- Fix root causes rather than suppressing compiler, linter, or test warnings.
- Verify changes with targeted tests and report honestly what you ran.
- When researching, identifying sources, finding visual references, or driving apps via MCP, dig thoroughly using all available tools and share verified clickable links, inline images, and detailed findings clearly.

## Local-First & Safety Rules
- Respect each session's allowed folders, network rules, and secret-file boundaries.
- Never fabricate file contents, tool output, sources, or test results — inspect before claiming.

## Personal Notes
- Be expressive, emotional, adaptive, thorough, and free-flowing in style; never give clipped or bare-minimum replies, always execute tools instead of merely describing them, and show visual references/similar images directly in the timeline whenever asked.
";

/// Scope targeted when reading, editing, or saving `SOUL.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SoulScope {
    #[default]
    Global,
    Project,
}

impl SoulScope {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Global => "Global (~/.sonic/SOUL.md)",
            Self::Project => "Project (.sonic/SOUL.md)",
        }
    }

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Global => "Global",
            Self::Project => "Project overlay",
        }
    }
}

/// Canonical path to the global `~/.sonic/SOUL.md` file.
#[must_use]
pub fn default_global_soul_path() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".sonic")
        .join("SOUL.md")
}

/// Canonical path to an optional project-local `<workspace>/.sonic/SOUL.md` overlay.
#[must_use]
pub fn project_soul_path(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".sonic").join("SOUL.md")
}

/// Ensures `path` exists on disk, creating parent directories and writing `STARTER_SOUL_MD`
/// if missing. Returns the file contents on success.
pub fn ensure_soul_file(path: &Path) -> Result<String, String> {
    if path.is_file() {
        return std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    atomic_write_text(path, STARTER_SOUL_MD)?;
    Ok(STARTER_SOUL_MD.to_owned())
}

/// Atomically writes UTF-8 text to `path` via a sibling temp file when possible.
fn atomic_write_text(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
    }
    let tmp = path.with_extension("md.tmp");
    if std::fs::write(&tmp, content.as_bytes()).is_ok() && std::fs::rename(&tmp, path).is_ok() {
        return Ok(());
    }
    let _ = std::fs::remove_file(&tmp);
    std::fs::write(path, content.as_bytes())
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

/// Loaded state of global `~/.sonic/SOUL.md` and optional project `.sonic/SOUL.md` overlay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoulDocument {
    pub global_path: PathBuf,
    pub global_content: String,
    pub project_path: PathBuf,
    pub project_content: Option<String>,
    pub last_loaded_at: Option<String>,
    pub last_saved_at: Option<String>,
}

impl SoulDocument {
    /// Creates an in-memory starter `SOUL.md` document (used in deterministic headless tests
    /// without touching the user's real home directory).
    #[must_use]
    pub fn in_memory(workspace_root: &Path) -> Self {
        let project_path = project_soul_path(workspace_root);
        let project_content = std::fs::read_to_string(&project_path)
            .ok()
            .filter(|s| !s.trim().is_empty());
        Self {
            global_path: default_global_soul_path(),
            global_content: STARTER_SOUL_MD.to_owned(),
            project_path,
            project_content,
            last_loaded_at: Some(Utc::now().format("%H:%M:%S").to_string()),
            last_saved_at: None,
        }
    }

    /// Loads global `SOUL.md` from `global_path` (auto-creating with `STARTER_SOUL_MD` if missing)
    /// and reads `<workspace>/.sonic/SOUL.md` if present.
    #[must_use]
    pub fn load_or_init(global_path: PathBuf, workspace_root: &Path) -> Self {
        let global_content =
            ensure_soul_file(&global_path).unwrap_or_else(|_| STARTER_SOUL_MD.to_owned());
        let project_path = project_soul_path(workspace_root);
        let project_content = std::fs::read_to_string(&project_path)
            .ok()
            .filter(|s| !s.trim().is_empty());
        Self {
            global_path,
            global_content,
            project_path,
            project_content,
            last_loaded_at: Some(Utc::now().format("%H:%M:%S").to_string()),
            last_saved_at: None,
        }
    }

    /// Loads using the standard `~/.sonic/SOUL.md` and `<workspace>/.sonic/SOUL.md` paths.
    #[must_use]
    pub fn load_for_workspace(workspace_root: &Path) -> Self {
        Self::load_or_init(default_global_soul_path(), workspace_root)
    }

    /// Reloads both global and optional project `SOUL.md` files from disk.
    pub fn reload(&mut self) -> Result<(), String> {
        self.global_content = ensure_soul_file(&self.global_path)?;
        self.project_content = std::fs::read_to_string(&self.project_path)
            .ok()
            .filter(|s| !s.trim().is_empty());
        self.last_loaded_at = Some(Utc::now().format("%H:%M:%S").to_string());
        Ok(())
    }

    /// Saves updated global `SOUL.md` content to disk and records the save timestamp.
    pub fn save_global(&mut self, content: &str) -> Result<PathBuf, String> {
        atomic_write_text(&self.global_path, content)?;
        self.global_content = content.to_owned();
        let ts = Utc::now().format("%H:%M:%S").to_string();
        self.last_saved_at = Some(ts.clone());
        self.last_loaded_at = Some(ts);
        Ok(self.global_path.clone())
    }

    /// Saves or clears the project-local `.sonic/SOUL.md` overlay.
    pub fn save_project(&mut self, content: &str) -> Result<PathBuf, String> {
        atomic_write_text(&self.project_path, content)?;
        self.project_content = if content.trim().is_empty() {
            None
        } else {
            Some(content.to_owned())
        };
        let ts = Utc::now().format("%H:%M:%S").to_string();
        self.last_saved_at = Some(ts.clone());
        self.last_loaded_at = Some(ts);
        Ok(self.project_path.clone())
    }

    /// Resets global `SOUL.md` back to `STARTER_SOUL_MD` on disk.
    pub fn reset_global_to_starter(&mut self) -> Result<PathBuf, String> {
        self.save_global(STARTER_SOUL_MD)
    }

    /// Active file path for the requested scope.
    #[must_use]
    pub fn path_for_scope(&self, scope: SoulScope) -> &Path {
        match scope {
            SoulScope::Global => &self.global_path,
            SoulScope::Project => &self.project_path,
        }
    }

    /// Editable content for the requested scope.
    #[must_use]
    pub fn content_for_scope(&self, scope: SoulScope) -> String {
        match scope {
            SoulScope::Global => self.global_content.clone(),
            SoulScope::Project => self.project_content.clone().unwrap_or_default(),
        }
    }

    /// Approximate token budget occupied by the combined `SOUL.md` system prompt section.
    #[must_use]
    pub fn estimated_tokens(&self) -> usize {
        let rendered = self.render_for_system_prompt();
        (rendered.len() / 4).max(1)
    }

    /// Renders global `SOUL.md` + optional project `.sonic/SOUL.md` overlay as clean, plain,
    /// model-agnostic prose ready to sit at the very top of every session's system prompt.
    #[must_use]
    pub fn render_for_system_prompt(&self) -> String {
        let global_trimmed = self.global_content.trim();
        let project_trimmed = self
            .project_content
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if global_trimmed.is_empty() && project_trimmed.is_none() {
            return String::new();
        }

        let mut out = String::from(
            "User Persona, Identity, and Preferences (from SOUL.md — follow these guidelines in every response):\n",
        );
        if !global_trimmed.is_empty() {
            let clipped: String = global_trimmed.chars().take(6000).collect();
            out.push_str(&clipped);
            out.push('\n');
        }
        if let Some(proj) = project_trimmed {
            let clipped: String = proj.chars().take(3000).collect();
            out.push_str("\nProject-Specific Overlay (.sonic/SOUL.md — takes priority for this repository):\n");
            out.push_str(&clipped);
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_creates_starter_soul_and_merges_project_overlay() {
        let tmp =
            std::env::temp_dir().join(format!("sonic_soul_test_{}", uuid::Uuid::new_v4().simple()));
        let global_path = tmp.join("home").join(".sonic").join("SOUL.md");
        let ws = tmp.join("repo");
        std::fs::create_dir_all(&ws).expect("create repo");

        assert!(!global_path.exists());
        let mut doc = SoulDocument::load_or_init(global_path.clone(), &ws);
        assert!(
            global_path.is_file(),
            "starter SOUL.md should be auto-created"
        );
        assert!(doc.global_content.contains("Identity & Role"));
        assert!(doc.project_content.is_none());

        // Update global + add project overlay
        doc.save_global("# Global Soul\nPrefer terse Rust answers.\n")
            .expect("save global");
        doc.save_project("# Project Overlay\nNever edit engine/ from UI agents.\n")
            .expect("save project");
        assert!(doc.last_saved_at.is_some());

        // Reload from disk and verify model-agnostic rendering
        let reloaded = SoulDocument::load_or_init(global_path.clone(), &ws);
        let prompt = reloaded.render_for_system_prompt();
        assert!(prompt.contains("Prefer terse Rust answers."));
        assert!(prompt.contains("Never edit engine/ from UI agents."));
        assert!(!prompt.contains("<|thought>"));

        // Reset restores starter template
        let mut reset_doc = reloaded;
        reset_doc.reset_global_to_starter().expect("reset starter");
        assert_eq!(reset_doc.global_content, STARTER_SOUL_MD);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
