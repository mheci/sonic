//! Desktop & tool adapter bridging `sonic_agent::hermes` into `sonic-desktop`.
//!
//! Connects Hermes bounded memory (`MEMORY.md` + `USER.md` with frozen KV-cache prefix snapshot),
//! the closed procedural skill-learning loop (`skill_manage` + `SkillLearningNudge`), the offline
//! `LocalUserModel` (`~/.sonic/user_model.json`), the 5-stage `HermesContextCompressor`, and the
//! isolated `delegate_task` contract into `sonic-desktop` with a minimal 5-line glue surface.
//!
//! Strictly local-first: zero messaging/gateway integrations (no Telegram, Discord, Slack,
//! WhatsApp, Email, Signal, or Matrix).

use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{Value, json};
use sonic_agent::hermes::{
    CompressionConfig, CompressionOutcome, DelegateAccessMode, DelegateTaskSpec,
    HermesContextCompressor, HermesError, HermesMemoryStore, HermesMemoryTarget,
    HermesSkillLearner, LocalUserModel, SkillLearningNudge, SkillManageAction, SkillNudgeConfig,
    SkillTargetScope, TurnComplexityObservation,
};
use sonic_protocol::ChatMessage;

use crate::sandbox_tools::{ParsedToolCall, ToolExecutionOutcome};

/// Tool names handled directly by `HermesDesktopBridge`.
pub const HERMES_DESKTOP_TOOL_NAMES: &[&str] = &[
    "memory_add",
    "memory_replace",
    "memory_remove",
    "memory_status",
    "skill_manage",
    "user_model_summary",
    "delegate_task",
];

/// Concise system-prompt catalog describing Hermes local-first tools for local CUDA LLMs.
pub const HERMES_TOOL_CATALOG_PROMPT: &str = "\
# Hermes Local Memory, Skills & Delegation Tools
- `memory_add`: Persist a concise durable fact to `MEMORY.md` (`target=\"memory\"`) or user preference to `USER.md` (`target=\"user\"`). Mid-session writes save to disk without invalidating the active KV-cache prefix. Never store secrets/keys.
- `memory_replace`: Update an existing entry in `MEMORY.md` or `USER.md` (`target`, `old` or `id`, `new`).
- `memory_remove`: Remove an obsolete entry from `MEMORY.md` or `USER.md` (`target`, `query` or `id`).
- `memory_status`: Inspect live character utilization and frozen KV-cache snapshot hash.
- `skill_manage`: Manage reusable procedural `SKILL.md` files (`action`: `create` | `patch` | `edit` | `delete` | `list`, `slug`, `description`, `body`, `scope`: `global_agents` | `workspace_sonic`).
- `user_model_summary`: Read the synthesized offline local user profile (`~/.sonic/user_model.json`).
- `delegate_task`: Prepare a bounded, fresh-context isolated subagent spec (`title`, `goal`, `context_brief`, `mode`: `read_only` | `scoped_write`, `allowed_paths`, `max_steps`).";

/// Returns `true` when `tool_name` belongs to the Hermes desktop adapter.
#[must_use]
pub fn is_hermes_tool(tool_name: &str) -> bool {
    let lower = tool_name.trim().to_ascii_lowercase();
    HERMES_DESKTOP_TOOL_NAMES.contains(&lower.as_str())
}

/// Stateful desktop bridge bundling all Hermes local-first subsystems for one Sonic workspace.
#[derive(Debug, Clone)]
pub struct HermesDesktopBridge {
    memory: HermesMemoryStore,
    skill_learner: HermesSkillLearner,
    user_model: LocalUserModel,
    compressor: HermesContextCompressor,
    workspace_root: PathBuf,
    workspace_name: String,
    frozen_user_model_block: String,
    last_compression: Option<CompressionOutcome>,
    pending_skill_nudge: Option<SkillLearningNudge>,
    persist_user_model: bool,
}

impl HermesDesktopBridge {
    /// Loads Hermes state from `~/.sonic/`, `~/.agents/skills/`, and `<workspace>/.sonic/skills/`.
    ///
    /// Falls back cleanly to an in-memory initialized instance inside `workspace_root/.sonic`
    /// if the home directory is unwritable.
    #[must_use]
    pub fn load_for_workspace(workspace_root: impl AsRef<Path>, context_window_k: u32) -> Self {
        let ws = workspace_root.as_ref().to_path_buf();
        let sonic_home = HermesMemoryStore::default_root_dir();
        let agents_skills = dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".agents")
            .join("skills");

        match Self::open_in_dirs(&sonic_home, &agents_skills, &ws, context_window_k) {
            Ok(bridge) => bridge,
            Err(_) => Self::in_memory(&ws, context_window_k),
        }
    }

    /// Opens Hermes state from explicit directories (deterministic for tests and isolated sandboxes).
    pub fn open_in_dirs(
        sonic_home: impl AsRef<Path>,
        global_agents_skills: impl AsRef<Path>,
        workspace_root: impl AsRef<Path>,
        context_window_k: u32,
    ) -> Result<Self, HermesError> {
        let sonic_dir = sonic_home.as_ref();
        let ws = workspace_root.as_ref().to_path_buf();
        let ws_skills = ws.join(".sonic").join("skills");

        let memory = HermesMemoryStore::open(sonic_dir)?;
        let skill_learner = HermesSkillLearner::new(
            global_agents_skills.as_ref(),
            ws_skills,
            SkillNudgeConfig::default(),
        );
        let user_model = LocalUserModel::load_or_new(sonic_dir.join("user_model.json"))?;
        let frozen_user_model_block = user_model.render_user_profile_summary();
        let compressor = HermesContextCompressor::with_context_window_k(context_window_k);
        let workspace_name = workspace_display_name(&ws);

        Ok(Self {
            memory,
            skill_learner,
            user_model,
            compressor,
            workspace_root: ws,
            workspace_name,
            frozen_user_model_block,
            last_compression: None,
            pending_skill_nudge: None,
            persist_user_model: true,
        })
    }

    /// Creates an in-memory bridge that never mutates the user's real home directory
    /// (for `--headless-check` and deterministic UI preview scenes).
    #[must_use]
    pub fn in_memory(workspace_root: impl AsRef<Path>, context_window_k: u32) -> Self {
        let ws = workspace_root.as_ref().to_path_buf();
        let scratch = std::env::temp_dir().join("sonic-hermes-in-memory");
        let memory = HermesMemoryStore::empty_in_memory(&scratch);
        let skill_learner = HermesSkillLearner::new(
            scratch.join("agents_skills"),
            ws.join(".sonic").join("skills"),
            SkillNudgeConfig::default(),
        );
        let user_model = LocalUserModel::default();
        let compressor = HermesContextCompressor::with_context_window_k(context_window_k);
        let workspace_name = workspace_display_name(&ws);

        Self {
            memory,
            skill_learner,
            user_model,
            compressor,
            workspace_root: ws,
            workspace_name,
            frozen_user_model_block: String::new(),
            last_compression: None,
            pending_skill_nudge: None,
            persist_user_model: false,
        }
    }

    #[must_use]
    pub fn memory(&self) -> &HermesMemoryStore {
        &self.memory
    }

    #[must_use]
    pub fn memory_mut(&mut self) -> &mut HermesMemoryStore {
        &mut self.memory
    }

    #[must_use]
    pub fn skill_learner(&self) -> &HermesSkillLearner {
        &self.skill_learner
    }

    #[must_use]
    pub fn user_model(&self) -> &LocalUserModel {
        &self.user_model
    }

    #[must_use]
    pub fn compressor(&self) -> &HermesContextCompressor {
        &self.compressor
    }

    #[must_use]
    pub fn last_compression(&self) -> Option<&CompressionOutcome> {
        self.last_compression.as_ref()
    }

    #[must_use]
    pub fn pending_skill_nudge(&self) -> Option<&SkillLearningNudge> {
        self.pending_skill_nudge.as_ref()
    }

    /// Consumes and clears the latest procedural skill-learning nudge once presented to the user.
    pub fn take_pending_skill_nudge(&mut self) -> Option<SkillLearningNudge> {
        self.pending_skill_nudge.take()
    }

    /// Updates the active context window size (in Ki-tokens) used by the 5-stage compressor.
    pub fn set_context_window_k(&mut self, context_window_k: u32) {
        self.compressor.set_context_window_k(context_window_k);
    }

    /// Updates full compression parameters (e.g. custom threshold or protected tail turns).
    pub fn set_compression_config(&mut self, config: CompressionConfig) {
        self.compressor = HermesContextCompressor::new(config);
    }

    /// Returns the immutable KV-cache-friendly system prompt block captured at session start:
    /// frozen `MEMORY.md` + `USER.md` snapshot, snapshotted offline `LocalUserModel` summary,
    /// and Hermes tool catalog.
    #[must_use]
    pub fn frozen_system_prompt_block(&self) -> String {
        let mut sections = vec![self.memory.frozen_system_block().to_owned()];
        if !self.frozen_user_model_block.is_empty() {
            sections.push(self.frozen_user_model_block.clone());
        }
        sections.push(HERMES_TOOL_CATALOG_PROMPT.to_owned());
        sections.join("\n\n")
    }

    /// Deterministic SHA-256 hash of the frozen memory snapshot prefix.
    #[must_use]
    pub fn frozen_prefix_hash(&self) -> &str {
        self.memory.frozen_prefix_hash()
    }

    /// Refreshes the frozen snapshot and user-model projection for a brand-new session/thread.
    pub fn refresh_for_new_session(&mut self) {
        self.memory.refresh_frozen_snapshot();
        self.frozen_user_model_block = self.user_model.render_user_profile_summary();
        self.last_compression = None;
    }

    /// Runs the 5-stage `HermesContextCompressor` automatically if `messages` reaches 80% of
    /// `context_window_k`, storing the latest report for UI/telemetry inspection.
    pub fn prepare_messages_for_llm(
        &mut self,
        messages: &[ChatMessage],
        context_window_k: u32,
    ) -> CompressionOutcome {
        self.compressor.set_context_window_k(context_window_k);
        let outcome = self.compressor.compress_if_needed(messages);
        if outcome.triggered {
            self.last_compression = Some(outcome.clone());
        }
        outcome
    }

    /// Forces 5-stage compression immediately (e.g. `/compact` command).
    pub fn force_compact_messages(&mut self, messages: &[ChatMessage]) -> CompressionOutcome {
        let outcome = self.compressor.compress_force(messages);
        self.last_compression = Some(outcome.clone());
        outcome
    }

    /// Records a user prompt into the offline `LocalUserModel` and persists if enabled.
    pub fn observe_user_prompt(&mut self, prompt: &str) {
        self.user_model
            .observe_prompt(prompt, Some(&self.workspace_name));
        if self.persist_user_model {
            let _ = self.user_model.save();
        }
    }

    /// Records a tool invocation and optional command into the offline `LocalUserModel`.
    pub fn observe_tool_execution(
        &mut self,
        tool_name: &str,
        target_path: Option<&str>,
        command: Option<&str>,
    ) {
        self.user_model
            .observe_tool_call(tool_name, target_path, Some(&self.workspace_name));
        if let Some(cmd) = command {
            self.user_model
                .observe_command(cmd, Some(&self.workspace_name));
        }
        if self.persist_user_model {
            let _ = self.user_model.save();
        }
    }

    /// Evaluates turn complexity after a turn finishes and stores any resulting skill-learning nudge.
    pub fn evaluate_completed_turn(
        &mut self,
        obs: &TurnComplexityObservation,
    ) -> Option<SkillLearningNudge> {
        let nudge = self.skill_learner.evaluate_turn(obs);
        if nudge.is_some() {
            self.pending_skill_nudge = nudge.clone();
        }
        nudge
    }

    /// Executes a Hermes tool call if `call.name` is owned by `HermesDesktopBridge`.
    /// Returns `None` for non-Hermes tools so the caller can continue normal tool dispatch.
    pub fn try_execute_tool(&mut self, call: &ParsedToolCall) -> Option<ToolExecutionOutcome> {
        if !is_hermes_tool(&call.name) {
            return None;
        }
        let t0 = Instant::now();
        let name = call.name.trim().to_ascii_lowercase();
        let outcome = match name.as_str() {
            "memory_add" => self.exec_memory_add(&call.arguments, t0),
            "memory_replace" => self.exec_memory_replace(&call.arguments, t0),
            "memory_remove" => self.exec_memory_remove(&call.arguments, t0),
            "memory_status" => self.exec_memory_status(t0),
            "skill_manage" => self.exec_skill_manage(&call.arguments, t0),
            "user_model_summary" => self.exec_user_model_summary(t0),
            "delegate_task" => self.exec_delegate_task(&call.arguments, t0),
            _ => return None,
        };
        Some(outcome)
    }

    fn exec_memory_add(&mut self, args: &Value, t0: Instant) -> ToolExecutionOutcome {
        let target_raw = args
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("memory");
        let Some(target) = HermesMemoryTarget::parse(target_raw) else {
            return err_outcome(
                "memory_add",
                target_raw,
                format!("Invalid target `{target_raw}`; expected `memory` or `user`."),
                t0,
            );
        };
        let content = args
            .get("content")
            .or_else(|| args.get("text"))
            .or_else(|| args.get("entry"))
            .and_then(Value::as_str)
            .unwrap_or("");
        match self.memory.memory_add(target, content) {
            Ok(res) => ok_outcome(
                "memory_add",
                target.as_str(),
                format!(
                    "{} entry `{}` in {} ({}/{} chars, {} remaining). Persisted to {} (active KV-cache snapshot remains frozen).",
                    res.action,
                    res.entry_id,
                    res.target.as_str(),
                    res.char_count,
                    res.char_limit,
                    res.remaining_chars,
                    res.persisted_path.display()
                ),
                t0,
            ),
            Err(e) => err_outcome("memory_add", target.as_str(), e.to_string(), t0),
        }
    }

    fn exec_memory_replace(&mut self, args: &Value, t0: Instant) -> ToolExecutionOutcome {
        let target_raw = args
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("memory");
        let Some(target) = HermesMemoryTarget::parse(target_raw) else {
            return err_outcome(
                "memory_replace",
                target_raw,
                format!("Invalid target `{target_raw}`; expected `memory` or `user`."),
                t0,
            );
        };
        let query = args
            .get("id")
            .or_else(|| args.get("old"))
            .or_else(|| args.get("old_text"))
            .or_else(|| args.get("query"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let new_content = args
            .get("new")
            .or_else(|| args.get("new_text"))
            .or_else(|| args.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");
        match self.memory.memory_replace(target, query, new_content) {
            Ok(res) => ok_outcome(
                "memory_replace",
                target.as_str(),
                format!(
                    "Replaced entry `{}` in {} ({}/{} chars, {} remaining). Persisted to {} (active KV-cache snapshot remains frozen).",
                    res.entry_id,
                    res.target.as_str(),
                    res.char_count,
                    res.char_limit,
                    res.remaining_chars,
                    res.persisted_path.display()
                ),
                t0,
            ),
            Err(e) => err_outcome("memory_replace", target.as_str(), e.to_string(), t0),
        }
    }

    fn exec_memory_remove(&mut self, args: &Value, t0: Instant) -> ToolExecutionOutcome {
        let target_raw = args
            .get("target")
            .and_then(Value::as_str)
            .unwrap_or("memory");
        let Some(target) = HermesMemoryTarget::parse(target_raw) else {
            return err_outcome(
                "memory_remove",
                target_raw,
                format!("Invalid target `{target_raw}`; expected `memory` or `user`."),
                t0,
            );
        };
        let query = args
            .get("id")
            .or_else(|| args.get("query"))
            .or_else(|| args.get("old"))
            .and_then(Value::as_str)
            .unwrap_or("");
        match self.memory.memory_remove(target, query) {
            Ok(res) => ok_outcome(
                "memory_remove",
                target.as_str(),
                format!(
                    "Removed entry `{}` from {} ({}/{} chars, {} remaining). Persisted to {} (active KV-cache snapshot remains frozen).",
                    res.entry_id,
                    res.target.as_str(),
                    res.char_count,
                    res.char_limit,
                    res.remaining_chars,
                    res.persisted_path.display()
                ),
                t0,
            ),
            Err(e) => err_outcome("memory_remove", target.as_str(), e.to_string(), t0),
        }
    }

    fn exec_memory_status(&self, t0: Instant) -> ToolExecutionOutcome {
        let mem = self.memory.usage(HermesMemoryTarget::Memory);
        let usr = self.memory.usage(HermesMemoryTarget::User);
        let payload = json!({
            "memory": mem,
            "user": usr,
            "frozen_prefix_sha256": self.memory.frozen_prefix_hash(),
            "memory_path": self.memory.memory_path(),
            "user_path": self.memory.user_path(),
        });
        ok_outcome(
            "memory_status",
            "MEMORY.md + USER.md",
            serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string()),
            t0,
        )
    }

    fn exec_skill_manage(&self, args: &Value, t0: Instant) -> ToolExecutionOutcome {
        let action_str = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("list")
            .trim()
            .to_ascii_lowercase();
        let scope = args
            .get("scope")
            .and_then(Value::as_str)
            .and_then(SkillTargetScope::parse)
            .unwrap_or(SkillTargetScope::WorkspaceSonic);
        let slug = args
            .get("slug")
            .or_else(|| args.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let description = args
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let body = args
            .get("body")
            .or_else(|| args.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let tags = extract_string_array(args.get("tags"));
        let triggers = extract_string_array(args.get("triggers"));
        let allowed_tools = extract_string_array(args.get("allowed_tools"));

        let action = match action_str.as_str() {
            "create" => SkillManageAction::Create {
                slug: slug.clone(),
                description,
                body,
                tags,
                triggers,
                allowed_tools,
                scope,
            },
            "edit" => SkillManageAction::Edit {
                slug: slug.clone(),
                description,
                body,
                tags,
                triggers,
                allowed_tools,
                scope,
            },
            "patch" => SkillManageAction::Patch {
                slug: slug.clone(),
                old_text: args
                    .get("old_text")
                    .or_else(|| args.get("old"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                new_text: args
                    .get("new_text")
                    .or_else(|| args.get("new"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                scope,
            },
            "delete" => SkillManageAction::Delete {
                slug: slug.clone(),
                scope,
            },
            "list" => SkillManageAction::List {
                scope: args
                    .get("scope")
                    .and_then(Value::as_str)
                    .and_then(SkillTargetScope::parse),
            },
            other => {
                return err_outcome(
                    "skill_manage",
                    other,
                    format!(
                        "Unsupported skill_manage action `{other}`; expected create, patch, edit, delete, or list."
                    ),
                    t0,
                );
            }
        };

        let target_label = if slug.is_empty() {
            action_str.clone()
        } else {
            format!("{action_str}:{slug}")
        };
        match self.skill_learner.skill_manage(action) {
            Ok(res) => ok_outcome(
                "skill_manage",
                &target_label,
                serde_json::to_string_pretty(&res).unwrap_or(res.message),
                t0,
            ),
            Err(e) => err_outcome("skill_manage", &target_label, e.to_string(), t0),
        }
    }

    fn exec_user_model_summary(&self, t0: Instant) -> ToolExecutionOutcome {
        let summary = self.user_model.render_user_profile_summary();
        let output = if summary.is_empty() {
            "Local user model has not collected enough observations yet.".to_owned()
        } else {
            summary
        };
        ok_outcome("user_model_summary", "user_model.json", output, t0)
    }

    fn exec_delegate_task(&self, args: &Value, t0: Instant) -> ToolExecutionOutcome {
        let title = args
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("Delegated Task")
            .to_owned();
        let goal = args
            .get("goal")
            .or_else(|| args.get("prompt"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let context_brief = args
            .get("context_brief")
            .or_else(|| args.get("context"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let max_steps = args
            .get("max_steps")
            .and_then(Value::as_u64)
            .map_or(8, |n| n as u32);
        let mode = args
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("read_only")
            .trim()
            .to_ascii_lowercase();

        let mut spec = if mode == "scoped_write" {
            let allowed_paths = extract_string_array(args.get("allowed_paths"));
            DelegateTaskSpec::scoped_write(
                title.clone(),
                goal,
                context_brief,
                allowed_paths,
                max_steps,
            )
        } else {
            DelegateTaskSpec::read_only(title.clone(), goal, context_brief, max_steps)
        };

        let custom_tools = extract_string_array(args.get("tool_allowlist"));
        if !custom_tools.is_empty() {
            spec.tool_allowlist = custom_tools;
        }
        spec.workspace_root = Some(self.workspace_root.clone());

        match spec.build_isolated_messages() {
            Ok(messages) => {
                let access = match &spec.access_mode {
                    DelegateAccessMode::ReadOnly => "read_only",
                    DelegateAccessMode::ScopedWrite { .. } => "scoped_write",
                };
                let payload = json!({
                    "ready_for_subagent": true,
                    "access_mode": access,
                    "spec": spec,
                    "isolated_messages": messages,
                });
                ok_outcome(
                    "delegate_task",
                    &title,
                    serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string()),
                    t0,
                )
            }
            Err(e) => err_outcome("delegate_task", &title, e.to_string(), t0),
        }
    }
}

fn workspace_display_name(path: &Path) -> String {
    path.file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("workspace")
        .to_owned()
}

fn extract_string_array(val: Option<&Value>) -> Vec<String> {
    val.and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn ok_outcome(tool_name: &str, target: &str, output: String, t0: Instant) -> ToolExecutionOutcome {
    ToolExecutionOutcome {
        tool_name: tool_name.to_owned(),
        target: target.to_owned(),
        allowed: true,
        exit_ok: true,
        output,
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

fn err_outcome(tool_name: &str, target: &str, output: String, t0: Instant) -> ToolExecutionOutcome {
    ToolExecutionOutcome {
        tool_name: tool_name.to_owned(),
        target: target.to_owned(),
        allowed: false,
        exit_ok: false,
        output,
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn bridge_executes_memory_skill_user_model_and_delegate_tools() {
        let root =
            std::env::temp_dir().join(format!("sonic_hermes_bridge_{}", Uuid::new_v4().simple()));
        let sonic_home = root.join(".sonic");
        let agents_skills = root.join(".agents").join("skills");
        let ws = root.join("repo");
        std::fs::create_dir_all(&ws).expect("create ws");

        let mut bridge = HermesDesktopBridge::open_in_dirs(&sonic_home, &agents_skills, &ws, 4)
            .expect("open bridge");
        let initial_hash = bridge.frozen_prefix_hash().to_owned();

        // Memory add keeps frozen prefix stable.
        let add_call = ParsedToolCall {
            name: "memory_add".to_owned(),
            arguments: json!({
                "target": "memory",
                "content": "Desktop builds run against anomalyco/rune."
            }),
            raw_block: String::new(),
        };
        let add_out = bridge.try_execute_tool(&add_call).expect("handled");
        assert!(add_out.exit_ok);
        assert_eq!(bridge.frozen_prefix_hash(), initial_hash);

        // User model observation & tool summary.
        bridge.observe_user_prompt("Keep Rust clippy spotless with zero warnings.");
        let um_call = ParsedToolCall {
            name: "user_model_summary".to_owned(),
            arguments: json!({}),
            raw_block: String::new(),
        };
        let um_out = bridge.try_execute_tool(&um_call).expect("handled");
        assert!(um_out.exit_ok);
        assert!(um_out.output.contains("rust"));

        // Skill manage create & list.
        let skill_call = ParsedToolCall {
            name: "skill_manage".to_owned(),
            arguments: json!({
                "action": "create",
                "slug": "verify-rune-ui",
                "description": "Verify sonic-desktop headless checks and clippy.",
                "body": "# Verify Rune UI\n\nRun `cargo clippy -p sonic-desktop --all-targets -- -D warnings`.\n",
                "scope": "workspace_sonic"
            }),
            raw_block: String::new(),
        };
        let skill_out = bridge.try_execute_tool(&skill_call).expect("handled");
        assert!(skill_out.exit_ok);

        // Delegate task read-only contract.
        let del_call = ParsedToolCall {
            name: "delegate_task".to_owned(),
            arguments: json!({
                "title": "Audit hermes_bridge",
                "goal": "Check all Hermes tool handlers",
                "context_brief": "Inspect crates/sonic-desktop/src/hermes_bridge.rs",
                "mode": "read_only",
                "max_steps": 6
            }),
            raw_block: String::new(),
        };
        let del_out = bridge.try_execute_tool(&del_call).expect("handled");
        assert!(del_out.exit_ok);
        assert!(del_out.output.contains("\"ready_for_subagent\": true"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
