//! Real per-thread sandboxed tool executor & multi-turn conversation builder.
//!
//! Enforces each thread's exact `ThreadSandboxPolicy` (allowed directories with Read/Write vs
//! Read-Only boundaries, canonicalized path-traversal prevention, secret-file blocking, and
//! per-thread network/internet rules) and parses both standard JSON `<tool_call>` blocks and
//! native Gemma 4 `<|call>call:...<call|>` tool invocations.

use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sonic_protocol::{ChatMessage, ChatRole, MessageContent};

use crate::harness::{ActivatedSkill, discover_real_skills};
use crate::inbox::{
    FilesystemAccessPreset, InboxState, InboxThread, ThreadNetworkPolicy, ThreadSandboxPolicy,
    TimelineEntry, TimelineEntryKind,
};
use crate::soul::{SoulDocument, default_global_soul_path};

const PACKAGE_REGISTRY_HOSTS: [&str; 12] = [
    "crates.io",
    "static.crates.io",
    "index.crates.io",
    "registry.npmjs.org",
    "pypi.org",
    "files.pythonhosted.org",
    "github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "huggingface.co",
    "docs.rs",
    "proxy.golang.org",
];

/// Parsed tool invocation emitted by the local LLM.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Value,
    pub raw_block: String,
}

/// Lightweight read-only snapshot of a single timeline turn for cross-session tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionTurnSnapshot {
    pub id: String,
    pub timestamp: String,
    pub role: String,
    pub body: String,
}

/// Live snapshot of an `InboxThread` passed into `TurnPromptContext` and cross-session tools
/// (`list_sessions`, `read_session`, `search_sessions`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSnapshot {
    pub id: String,
    pub title: String,
    pub project: String,
    pub branch: String,
    pub status: String,
    pub model: String,
    pub context_window_k: u32,
    pub tokens_used: u64,
    pub updated_at: String,
    pub preview_snippet: String,
    pub turns: Vec<SessionTurnSnapshot>,
}

impl SessionSnapshot {
    #[must_use]
    pub fn from_thread(thr: &InboxThread) -> Self {
        let turns = thr
            .timeline
            .iter()
            .filter_map(|e| {
                let role = match &e.kind {
                    TimelineEntryKind::UserPrompt => "user".to_owned(),
                    TimelineEntryKind::AssistantReply { .. } => "assistant".to_owned(),
                    TimelineEntryKind::ToolCall {
                        tool_name, target, ..
                    } => format!("tool:{tool_name}({target})"),
                    TimelineEntryKind::SkillActivated { skill_id, .. } => {
                        format!("skill:/{skill_id}")
                    }
                    TimelineEntryKind::DiffSummary {
                        files_changed,
                        insertions,
                        deletions,
                    } => format!("diff:{files_changed}f +{insertions}/-{deletions}"),
                    _ => return None,
                };
                if e.body.trim().is_empty() {
                    return None;
                }
                Some(SessionTurnSnapshot {
                    id: e.id.clone(),
                    timestamp: e.timestamp.clone(),
                    role,
                    body: e.body.chars().take(2000).collect(),
                })
            })
            .collect();
        Self {
            id: thr.id.clone(),
            title: thr.title.clone(),
            project: thr.project.clone(),
            branch: thr.branch.clone(),
            status: thr.status.label().to_owned(),
            model: thr.model.clone(),
            context_window_k: thr.context_window_k,
            tokens_used: thr.tokens_used,
            updated_at: thr.updated_at.format("%Y-%m-%d %H:%M UTC").to_string(),
            preview_snippet: thr.preview_snippet.clone(),
            turns,
        }
    }

    #[must_use]
    pub fn format_transcript(&self, max_turns: usize) -> String {
        let mut out = format!(
            "Session `{}` — \"{}\"\nProject: {} | Branch: {} | Status: {} | Model: {} | Context: {}k ({} tok used) | Updated: {}\n",
            self.id,
            self.title,
            self.project,
            self.branch,
            self.status,
            self.model,
            self.context_window_k,
            self.tokens_used,
            self.updated_at
        );
        if self.turns.is_empty() {
            out.push_str("(No conversation turns recorded yet.)\n");
            return out;
        }
        let start = self.turns.len().saturating_sub(max_turns.max(1));
        for turn in &self.turns[start..] {
            let clipped: String = turn.body.chars().take(1200).collect();
            out.push_str(&format!(
                "\n[{} · {}]\n{}\n",
                turn.timestamp, turn.role, clipped
            ));
        }
        out
    }
}

/// Execution outcome of a sandbox-enforced tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolExecutionOutcome {
    pub tool_name: String,
    pub target: String,
    pub allowed: bool,
    pub exit_ok: bool,
    pub output: String,
    pub duration_ms: u64,
}

/// Runtime context supplied to sandboxed tools for cross-session inspection, `SOUL.md`, and BrowserOS MCP.
#[derive(Debug, Clone)]
pub struct ToolExecutionContext {
    pub current_session_id: String,
    pub sessions_snapshot: Vec<SessionSnapshot>,
    pub sessions_path: PathBuf,
    pub soul_global_path: PathBuf,
    pub browseros_mcp_url: Option<String>,
    pub browseros_mcp_enabled: bool,
}

impl Default for ToolExecutionContext {
    fn default() -> Self {
        Self {
            current_session_id: String::new(),
            sessions_snapshot: Vec::new(),
            sessions_path: InboxState::default_sessions_path(),
            soul_global_path: default_global_soul_path(),
            browseros_mcp_url: None,
            browseros_mcp_enabled: true,
        }
    }
}

/// Extra turn context injected into the system prompt (SOUL.md persona, thinking toggle,
/// activated skills, catalog index, attached files, cross-session snapshots, BrowserOS MCP, and active mode).
#[derive(Debug, Clone, Default)]
pub struct TurnPromptContext {
    pub soul_prompt: String,
    pub enable_thinking: bool,
    pub current_session_id: String,
    pub other_sessions: Vec<SessionSnapshot>,
    pub referenced_sessions: Vec<SessionSnapshot>,
    pub activated_skills: Vec<ActivatedSkill>,
    pub available_skill_index: Vec<(String, String)>,
    pub attached_files: Vec<(String, String)>,
    pub mode_label: String,
    pub subagent_focus: Option<String>,
    pub browseros_mcp_status: Option<String>,
}

/// Builds the full multi-turn `Vec<ChatMessage>` for `sonic-server` from the thread's timeline
/// plus a concise system prompt describing the thread's live sandbox rules and available tools.
#[must_use]
pub fn build_thread_chat_messages(
    timeline: &[TimelineEntry],
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
) -> Vec<ChatMessage> {
    build_thread_chat_messages_with_context(
        timeline,
        policy,
        workspace_root,
        &TurnPromptContext::default(),
    )
}

/// Builds multi-turn `Vec<ChatMessage>` including active `SKILL.md` instructions, skill catalog,
/// attached files, and subagent role context.
#[must_use]
pub fn build_thread_chat_messages_with_context(
    timeline: &[TimelineEntry],
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &TurnPromptContext,
) -> Vec<ChatMessage> {
    let mut messages = Vec::new();
    let mut sys = String::new();

    // 1. Inject Hermes-style SOUL.md persona & preferences at the very top of every session
    if !ctx.soul_prompt.trim().is_empty() {
        sys.push_str(ctx.soul_prompt.trim());
        sys.push_str("\n\n---\n\n");
    }

    sys.push_str(&build_system_prompt(policy, workspace_root));

    // 2. Explicit model-agnostic reasoning/thinking directive (default OFF)
    if !ctx.enable_thinking {
        sys.push_str(
            "\n\nReasoning / thinking mode is OFF. Respond directly with your final answer or tool call. Do NOT emit <think>, <thought>, or <|thought> blocks or internal chain-of-thought monologues.",
        );
    } else {
        sys.push_str(
            "\n\nReasoning / thinking mode is ON. You may think step-by-step before giving your final answer.",
        );
    }

    if !ctx.mode_label.is_empty() {
        sys.push_str(&format!("\n\nActive session mode: {}", ctx.mode_label));
    }
    if let Some(ref role) = ctx.subagent_focus {
        sys.push_str(&format!("\nActive specialist focus: {role}"));
    }
    if let Some(ref bos_status) = ctx.browseros_mcp_status {
        sys.push_str(&format!("\nDetected web browser / MCP: {bos_status}"));
    }

    if !ctx.other_sessions.is_empty() {
        sys.push_str(
            "\n\n# Other Local Sessions (use `list_sessions`, `read_session`, or `search_sessions` to inspect or cite them)\n",
        );
        for sess in ctx.other_sessions.iter().take(16) {
            if sess.id == ctx.current_session_id {
                continue;
            }
            sys.push_str(&format!(
                "- `{}` ({} · {} · {}k ctx · {} turns): {}\n",
                sess.id,
                sess.project,
                sess.status,
                sess.context_window_k,
                sess.turns.len(),
                sess.title
            ));
        }
    }

    if !ctx.referenced_sessions.is_empty() {
        sys.push_str("\n\n# User-Referenced Sessions (@session attachments)\n");
        for sess in &ctx.referenced_sessions {
            let excerpt: String = sess.format_transcript(12).chars().take(4500).collect();
            sys.push_str(&format!("\n### @session:{}\n{}\n", sess.id, excerpt));
        }
    }

    if !ctx.activated_skills.is_empty() {
        sys.push_str("\n\n# Activated Skills (FOLLOW THESE INSTRUCTIONS STRICTLY)\n");
        for sk in &ctx.activated_skills {
            let clipped: String = sk.instructions.chars().take(6000).collect();
            sys.push_str(&format!(
                "\n## Skill `/{}` ({} · {})\nSource: {}\n{}\n",
                sk.id, sk.origin_badge, sk.reason, sk.source_path, clipped
            ));
        }
    }

    if !ctx.available_skill_index.is_empty() {
        sys.push_str("\n\n# Additional Installed Skills (call `use_skill` tool if one fits the user's request)\n");
        for (id, desc) in ctx.available_skill_index.iter().take(48) {
            let short_desc: String = desc.chars().take(120).collect();
            sys.push_str(&format!("- `/{id}`: {short_desc}\n"));
        }
    }

    if !ctx.attached_files.is_empty() {
        sys.push_str("\n\n# User-Attached Files\n");
        for (path, snippet) in &ctx.attached_files {
            let clipped: String = snippet.chars().take(4000).collect();
            sys.push_str(&format!("\n### {path}\n```\n{clipped}\n```\n"));
        }
    }

    messages.push(ChatMessage {
        role: ChatRole::System,
        content: Some(MessageContent::Text(sys)),
        name: None,
        tool_calls: None,
        tool_call_id: None,
    });

    // Keep the most recent turns (up to 40 entries) so memory stays sharp within context window.
    let start = timeline.len().saturating_sub(40);
    for entry in &timeline[start..] {
        match &entry.kind {
            TimelineEntryKind::UserPrompt => {
                if !entry.body.trim().is_empty() {
                    messages.push(ChatMessage {
                        role: ChatRole::User,
                        content: Some(MessageContent::Text(entry.body.clone())),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                }
            }
            TimelineEntryKind::AssistantReply { .. } => {
                if !entry.body.trim().is_empty() {
                    messages.push(ChatMessage {
                        role: ChatRole::Assistant,
                        content: Some(MessageContent::Text(entry.body.clone())),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                }
            }
            TimelineEntryKind::ToolCall {
                tool_name,
                target,
                exit_ok,
                ..
            } => {
                let status = if *exit_ok { "OK" } else { "DENIED/ERROR" };
                let snippet: String = entry.body.chars().take(1200).collect();
                messages.push(ChatMessage {
                    role: ChatRole::Tool,
                    content: Some(MessageContent::Text(format!(
                        "[{status}] {tool_name}({target}): {snippet}"
                    ))),
                    name: Some(tool_name.clone()),
                    tool_calls: None,
                    tool_call_id: Some(entry.id.clone()),
                });
            }
            _ => {}
        }
    }

    messages
}

/// Builds the system prompt informing the local LLM of its exact tools and live per-thread sandbox.
#[must_use]
pub fn build_system_prompt(policy: &ThreadSandboxPolicy, workspace_root: &Path) -> String {
    let dirs_desc = if policy.allowed_dirs.is_empty() {
        "None (no folder access granted for this thread)".to_owned()
    } else {
        policy
            .allowed_dirs
            .iter()
            .map(|d| {
                format!(
                    "{} ({})",
                    d.path,
                    if d.writable {
                        "read+write"
                    } else {
                        "read-only"
                    }
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    };

    let net_desc = match policy.network {
        ThreadNetworkPolicy::Blocked => {
            "No internet (loopback 127.0.0.1 only; external hosts are blocked by sandbox)"
                .to_owned()
        }
        ThreadNetworkPolicy::PackagesOnly => {
            "Packages only (crates.io, npm, PyPI, GitHub, Hugging Face only)".to_owned()
        }
        ThreadNetworkPolicy::AllowedDomains => {
            if policy.allowed_domains.is_empty() {
                "Specific sites (none allowlisted yet)".to_owned()
            } else {
                format!("Specific sites only: {}", policy.allowed_domains.join(", "))
            }
        }
        ThreadNetworkPolicy::FullInternet => "Full internet access allowed".to_owned(),
    };

    let fs_desc = format!(
        "{} ({})",
        policy.filesystem_preset.label(),
        policy.filesystem_preset.description()
    );
    let workspace_line =
        if workspace_root.as_os_str().is_empty() || workspace_root == Path::new(".") {
            "No project selected".to_owned()
        } else {
            workspace_root.display().to_string()
        };

    format!(
        "You are Sonic, a local desktop AI coding assistant running directly on the user's computer.\n\
         Workspace: {workspace_line}\n\
         This thread's sandbox permissions:\n\
         - Filesystem preset: {fs_desc}\n\
         - Allowed folders: {dirs_desc}\n\
         - Internet access: {net_desc}\n\
         - Secret files (.env, SSH/AWS keys): {}\n\n\
         You HAVE real local tools enforced by this thread's sandbox. When the user asks to check network/host reachability, fetch a URL, inspect/edit files, or run a command, ALWAYS call the appropriate tool instead of saying you cannot access the network or filesystem.\n\
         To call a tool, output ONLY a single block in this exact format:\n\
         <tool_call>{{\"name\": \"TOOL_NAME\", \"arguments\": {{...}}}}</tool_call>\n\n\
         Available tools:\n\
         1. network_check: {{\"host\": \"1.1.1.1\", \"port\": 443}} — checks if a host/IP is reachable under this thread's internet rule.\n\
         2. http_get: {{\"url\": \"https://example.com\"}} — fetches a URL if allowed by this thread's internet rule.\n\
         3. list_dir: {{\"path\": \"...\"}} — lists files inside an allowed folder.\n\
         4. read_file: {{\"path\": \"...\"}} — reads a file inside an allowed folder.\n\
         5. write_file: {{\"path\": \"...\", \"content\": \"...\"}} — writes a file inside a read+write allowed folder.\n\
         6. edit_file: {{\"path\": \"...\", \"old_text\": \"...\", \"new_text\": \"...\"}} — surgical find/replace edit in a read+write folder.\n\
         7. search_files: {{\"query\": \"...\", \"path\": \".\"}} — searches file contents inside allowed folders.\n\
         8. git_status: {{}} / git_diff: {{}} — inspects git status or unified diff in an allowed repo.\n\
         9. run_command: {{\"command\": \"...\", \"cwd\": \"...\"}} — runs a local shell command subject to folder & internet rules.\n\
         10. list_skills: {{\"query\": \"...\"}} / use_skill: {{\"name\": \"...\"}} — discovers and loads full SKILL.md instructions from ~/.agents/skills and workspace skills.\n\
         11. list_sessions: {{\"query\": \"...\"}} / read_session: {{\"id\": \"...\", \"max_turns\": 20}} / search_sessions: {{\"query\": \"...\"}} — inspects, searches, and cites work done in other local Sonic sessions.\n\
         12. read_soul: {{\"scope\": \"all\"}} / update_soul: {{\"content\": \"...\", \"mode\": \"append\"|\"replace\", \"scope\": \"global\"|\"project\"}} — reads or updates the user's persistent SOUL.md persona & preferences.\n\
         13. browser_status: {{}} / browseros_run: {{\"code\": \"await page.goto('https://...'); return await page.ariaSnapshot()\"}} — inspects detected web browsers and runs Playwright scripts via BrowserOS MCP (browseros-neo) when available.\n\n\
         Remember previous turns in this conversation. If a tool returns SANDBOX BLOCKED, tell the user clearly which thread permission blocked it so they can adjust it in the header pill.",
        if policy.block_secrets {
            "blocked"
        } else {
            "allowed"
        }
    )
}

/// Extracts the first tool call from an assistant response, supporting:
/// 1. `<tool_call>{"name": ..., "arguments": ...}</tool_call>`
/// 2. Gemma 4 native `<|call>call:tool_name{key:"val"}<call|>`
/// 3. Fenced ```` ```tool_call ```` JSON block
#[must_use]
pub fn parse_tool_call(response: &str) -> Option<ParsedToolCall> {
    // 1. `<tool_call>...</tool_call>`
    if let Some(start) = response.find("<tool_call>") {
        let after = &response[start + "<tool_call>".len()..];
        let end_rel = after.find("</tool_call>").unwrap_or(after.len());
        let inner = after[..end_rel].trim();
        if let Some(parsed) = parse_json_tool_payload(
            inner,
            &response[start..start + "<tool_call>".len() + end_rel],
        ) {
            return Some(parsed);
        }
    }

    // 2. Gemma 4 native `<|call>call:name{...}<call|>`
    if let Some(start) = response.find("<|call>") {
        let after = &response[start + "<|call>".len()..];
        let end_rel = after.find("<call|>").unwrap_or(after.len());
        let inner = after[..end_rel].trim();
        let body = inner.strip_prefix("call:").unwrap_or(inner).trim();
        if let Some(brace_idx) = body.find('{') {
            let name = body[..brace_idx].trim().to_owned();
            let raw_args = body[brace_idx..].trim();
            if !name.is_empty() {
                let args = parse_relaxed_gemma_args(raw_args);
                return Some(ParsedToolCall {
                    name,
                    arguments: args,
                    raw_block: inner.to_owned(),
                });
            }
        }
    }

    // 3. Fenced ```tool_call ... ```
    if let Some(start) = response.find("```tool_call") {
        let after = &response[start + "```tool_call".len()..];
        if let Some(end_rel) = after.find("```") {
            let inner = after[..end_rel].trim();
            if let Some(parsed) = parse_json_tool_payload(inner, inner) {
                return Some(parsed);
            }
        }
    }

    None
}

fn parse_json_tool_payload(inner: &str, raw: &str) -> Option<ParsedToolCall> {
    let val: Value = serde_json::from_str(inner).ok()?;
    let name = val
        .get("name")
        .or_else(|| val.get("tool"))
        .and_then(Value::as_str)?
        .trim()
        .to_owned();
    if name.is_empty() {
        return None;
    }
    let arguments = val
        .get("arguments")
        .or_else(|| val.get("args"))
        .or_else(|| val.get("parameters"))
        .cloned()
        .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
    Some(ParsedToolCall {
        name,
        arguments,
        raw_block: raw.to_owned(),
    })
}

/// Parses Gemma 4's relaxed object literal (`{host:<|"|>1.1.1.1<|"|>,port:443}` or `{host:"1.1.1.1"}`).
fn parse_relaxed_gemma_args(raw: &str) -> Value {
    let normalized = raw.replace("<|\"|>", "\"");
    if let Ok(v) = serde_json::from_str::<Value>(&normalized) {
        return v;
    }
    // Quote unquoted keys like `{host:"1.1.1.1", port:443}`
    let trimmed = normalized
        .trim()
        .trim_start_matches('{')
        .trim_end_matches('}');
    let mut map = serde_json::Map::new();
    for pair in split_top_level_commas(trimmed) {
        if let Some((k, v)) = pair.split_once(':') {
            let key = k.trim().trim_matches('"').trim_matches('\'').to_owned();
            let v_trim = v.trim();
            let parsed_v = if let Ok(json_v) = serde_json::from_str::<Value>(v_trim) {
                json_v
            } else {
                Value::String(v_trim.trim_matches('"').trim_matches('\'').to_owned())
            };
            if !key.is_empty() {
                map.insert(key, parsed_v);
            }
        }
    }
    Value::Object(map)
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_quotes = false;
    let mut prev_escape = false;
    for (idx, ch) in s.char_indices() {
        if ch == '"' && !prev_escape {
            in_quotes = !in_quotes;
        } else if ch == ',' && !in_quotes {
            parts.push(&s[start..idx]);
            start = idx + 1;
        }
        prev_escape = ch == '\\' && !prev_escape;
    }
    if start <= s.len() {
        parts.push(&s[start..]);
    }
    parts
}

/// Checks whether a target host is permitted under the thread's `ThreadNetworkPolicy`.
pub fn check_network_host_allowed(host: &str, policy: &ThreadSandboxPolicy) -> Result<(), String> {
    let clean = host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    if matches!(clean.as_str(), "127.0.0.1" | "localhost" | "::1") {
        return Ok(());
    }
    match policy.network {
        ThreadNetworkPolicy::Blocked => Err(format!(
            "SANDBOX BLOCKED: Internet access is set to 'No internet' for this thread (blocked host `{clean}`). Change this thread's network rule in the top header pill to allow external access."
        )),
        ThreadNetworkPolicy::PackagesOnly => {
            if PACKAGE_REGISTRY_HOSTS
                .iter()
                .any(|h| clean == *h || clean.ends_with(&format!(".{h}")))
            {
                Ok(())
            } else {
                Err(format!(
                    "SANDBOX BLOCKED: This thread is restricted to 'Packages only' (blocked host `{clean}`)."
                ))
            }
        }
        ThreadNetworkPolicy::AllowedDomains => {
            let matched = policy.allowed_domains.iter().any(|allowed| {
                let a = allowed.trim().to_ascii_lowercase();
                !a.is_empty() && (clean == a || clean.ends_with(&format!(".{a}")))
            });
            if matched {
                Ok(())
            } else {
                Err(format!(
                    "SANDBOX BLOCKED: `{clean}` is not in this thread's allowed sites list ({}).",
                    if policy.allowed_domains.is_empty() {
                        "empty".to_owned()
                    } else {
                        policy.allowed_domains.join(", ")
                    }
                ))
            }
        }
        ThreadNetworkPolicy::FullInternet => Ok(()),
    }
}

/// Validates a filesystem path against the thread's `filesystem_preset`, `allowed_dirs`,
/// and `block_secrets` rules.
pub fn check_path_allowed(
    target: &Path,
    require_write: bool,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
) -> Result<PathBuf, String> {
    let resolved = if target.is_absolute() {
        target.to_path_buf()
    } else if workspace_root.as_os_str().is_empty() || workspace_root == Path::new(".") {
        if let Some(first_dir) = policy.allowed_dirs.first() {
            PathBuf::from(&first_dir.path).join(target)
        } else if matches!(
            policy.filesystem_preset,
            FilesystemAccessPreset::HomeReadWrite
                | FilesystemAccessPreset::FullDisk
                | FilesystemAccessPreset::ReadAllWriteWorkspace
        ) {
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(target)
        } else {
            workspace_root.join(target)
        }
    } else {
        workspace_root.join(target)
    };
    let canonical = canonicalize_best_effort(&resolved);

    if policy.block_secrets && is_secret_path(&canonical) {
        return Err(format!(
            "SANDBOX BLOCKED: Access to protected secret path `{}` is blocked for this thread.",
            canonical.display()
        ));
    }

    match policy.filesystem_preset {
        FilesystemAccessPreset::Locked => {
            return Err(
                "SANDBOX BLOCKED: Filesystem preset for this thread is 'No files' (Locked). Relax the preset in the thread permissions pill."
                    .to_owned(),
            );
        }
        FilesystemAccessPreset::FullDisk => {
            return Ok(canonical);
        }
        FilesystemAccessPreset::HomeReadWrite => {
            if let Some(home) = dirs::home_dir() {
                let home_canon = canonicalize_best_effort(&home);
                if canonical.starts_with(&home_canon) {
                    return Ok(canonical);
                }
            }
            // Fall through to check explicitly allowed folders outside home
        }
        FilesystemAccessPreset::ReadAllWriteWorkspace => {
            if !require_write {
                return Ok(canonical);
            }
            // Writes must match an explicitly allowed writable folder below
        }
        FilesystemAccessPreset::ReadOnlyWorkspace => {
            if require_write {
                return Err(format!(
                    "SANDBOX BLOCKED: Filesystem preset for this thread is 'Read-only' (write to `{}` blocked).",
                    canonical.display()
                ));
            }
        }
        FilesystemAccessPreset::WorkspaceWrite => {}
    }

    if policy.allowed_dirs.is_empty() {
        return Err(format!(
            "SANDBOX BLOCKED: No folders are allowed for this thread under '{}' preset. Select a project folder or relax the preset in the header pill.",
            policy.filesystem_preset.label()
        ));
    }

    for rule in &policy.allowed_dirs {
        let root_canon = canonicalize_best_effort(Path::new(&rule.path));
        if canonical.starts_with(&root_canon) {
            if require_write && !rule.writable {
                return Err(format!(
                    "SANDBOX BLOCKED: Folder `{}` is mounted Read only for this thread.",
                    rule.path
                ));
            }
            return Ok(canonical);
        }
    }

    Err(format!(
        "SANDBOX BLOCKED: Path `{}` is outside this thread's allowed folders.",
        canonical.display()
    ))
}

fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(c) = std::fs::canonicalize(path) {
        return c;
    }
    // Walk up until an existing ancestor can be canonicalized, then re-append normalized tail.
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cur = path;
    while !cur.exists() {
        if let Some(name) = cur.file_name() {
            tail.push(name.to_os_string());
        } else {
            break;
        }
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    let mut base = std::fs::canonicalize(cur).unwrap_or_else(|_| cur.to_path_buf());
    for part in tail.into_iter().rev() {
        if part == ".." {
            base.pop();
        } else if part != "." {
            base.push(part);
        }
    }
    base
}

fn is_secret_path(path: &Path) -> bool {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    fname == ".env"
        || fname.starts_with(".env.")
        || fname.ends_with(".pem")
        || fname.ends_with(".key")
        || fname == "id_rsa"
        || fname == "id_ed25519"
        || lower.contains("/.ssh/")
        || lower.contains("\\.ssh\\")
        || lower.contains("/.aws/")
        || lower.contains("\\.aws\\")
}

/// Executes a single parsed tool call strictly inside the thread's `ThreadSandboxPolicy`.
pub async fn execute_sandboxed_tool(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    http: &reqwest::Client,
) -> ToolExecutionOutcome {
    execute_sandboxed_tool_with_context(
        call,
        policy,
        workspace_root,
        http,
        &ToolExecutionContext::default(),
    )
    .await
}

/// Executes a single parsed tool call with full cross-session & `SOUL.md` runtime context.
pub async fn execute_sandboxed_tool_with_context(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    http: &reqwest::Client,
    ctx: &ToolExecutionContext,
) -> ToolExecutionOutcome {
    let t0 = Instant::now();
    match call.name.as_str() {
        "list_sessions" => return exec_list_sessions(call, workspace_root, ctx, t0),
        "read_session" => return exec_read_session(call, workspace_root, ctx, t0),
        "search_sessions" => return exec_search_sessions(call, workspace_root, ctx, t0),
        "read_soul" => return exec_read_soul(call, workspace_root, ctx, t0),
        "update_soul" => return exec_update_soul(call, workspace_root, ctx, t0),
        "browser_status" => return exec_browser_status(t0).await,
        "browseros_run" => return exec_browseros_run(call, policy, ctx, t0).await,
        _ => {}
    }
    match call.name.as_str() {
        "network_check" => {
            let host = call
                .arguments
                .get("host")
                .or_else(|| call.arguments.get("target"))
                .or_else(|| call.arguments.get("ip"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let port = call
                .arguments
                .get("port")
                .and_then(Value::as_u64)
                .unwrap_or(443) as u16;
            let target = format!("{host}:{port}");
            if host.is_empty() {
                return ToolExecutionOutcome {
                    tool_name: "network_check".to_owned(),
                    target: "<empty>".to_owned(),
                    allowed: false,
                    exit_ok: false,
                    output: "Error: missing `host` argument.".to_owned(),
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }
            if let Err(denied) = check_network_host_allowed(&host, policy) {
                return ToolExecutionOutcome {
                    tool_name: "network_check".to_owned(),
                    target,
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }
            let probe_target = target.clone();
            let res = tokio::task::spawn_blocking(move || {
                let start = Instant::now();
                let addrs: Vec<SocketAddr> = probe_target
                    .to_socket_addrs()
                    .map_err(|e| format!("DNS/resolve failed for {probe_target}: {e}"))?
                    .collect();
                let Some(addr) = addrs.first().copied() else {
                    return Err(format!("No socket addresses resolved for {probe_target}"));
                };
                TcpStream::connect_timeout(&addr, Duration::from_secs(4))
                    .map_err(|e| format!("Connection to {addr} failed: {e}"))?;
                Ok::<String, String>(format!(
                    "REACHABLE: TCP connect to {addr} succeeded in {} ms.",
                    start.elapsed().as_millis()
                ))
            })
            .await
            .unwrap_or_else(|e| Err(format!("probe join error: {e}")));

            let (exit_ok, output) = match res {
                Ok(msg) => (true, msg),
                Err(msg) => (false, msg),
            };
            ToolExecutionOutcome {
                tool_name: "network_check".to_owned(),
                target,
                allowed: true,
                exit_ok,
                output,
                duration_ms: t0.elapsed().as_millis() as u64,
            }
        }
        "http_get" => {
            let url_str = call
                .arguments
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let parsed = match url::Url::parse(&url_str) {
                Ok(u) => u,
                Err(e) => {
                    return ToolExecutionOutcome {
                        tool_name: "http_get".to_owned(),
                        target: url_str,
                        allowed: false,
                        exit_ok: false,
                        output: format!("Invalid URL: {e}"),
                        duration_ms: t0.elapsed().as_millis() as u64,
                    };
                }
            };
            let host = parsed.host_str().unwrap_or_default().to_owned();
            if let Err(denied) = check_network_host_allowed(&host, policy) {
                return ToolExecutionOutcome {
                    tool_name: "http_get".to_owned(),
                    target: url_str,
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }
            match http
                .get(url_str.clone())
                .timeout(Duration::from_secs(8))
                .send()
                .await
            {
                Ok(resp) => {
                    let status = resp.status();
                    let body = resp.text().await.unwrap_or_default();
                    let clipped: String = body.chars().take(1500).collect();
                    ToolExecutionOutcome {
                        tool_name: "http_get".to_owned(),
                        target: url_str,
                        allowed: true,
                        exit_ok: status.is_success(),
                        output: format!("HTTP {status}\n{clipped}"),
                        duration_ms: t0.elapsed().as_millis() as u64,
                    }
                }
                Err(err) => ToolExecutionOutcome {
                    tool_name: "http_get".to_owned(),
                    target: url_str,
                    allowed: true,
                    exit_ok: false,
                    output: format!("HTTP request failed: {err}"),
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
            }
        }
        "list_dir" => {
            let raw = call
                .arguments
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or(".")
                .to_owned();
            match check_path_allowed(Path::new(&raw), false, policy, workspace_root) {
                Err(denied) => ToolExecutionOutcome {
                    tool_name: "list_dir".to_owned(),
                    target: raw,
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
                Ok(dir) => match std::fs::read_dir(&dir) {
                    Ok(entries) => {
                        let mut names: Vec<String> = entries
                            .filter_map(Result::ok)
                            .map(|e| {
                                let name = e.file_name().to_string_lossy().into_owned();
                                let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
                                if is_dir { format!("{name}/") } else { name }
                            })
                            .take(80)
                            .collect();
                        names.sort();
                        ToolExecutionOutcome {
                            tool_name: "list_dir".to_owned(),
                            target: dir.display().to_string(),
                            allowed: true,
                            exit_ok: true,
                            output: names.join("\n"),
                            duration_ms: t0.elapsed().as_millis() as u64,
                        }
                    }
                    Err(e) => ToolExecutionOutcome {
                        tool_name: "list_dir".to_owned(),
                        target: dir.display().to_string(),
                        allowed: true,
                        exit_ok: false,
                        output: format!("Failed to read dir: {e}"),
                        duration_ms: t0.elapsed().as_millis() as u64,
                    },
                },
            }
        }
        "read_file" => {
            let raw = call
                .arguments
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            match check_path_allowed(Path::new(&raw), false, policy, workspace_root) {
                Err(denied) => ToolExecutionOutcome {
                    tool_name: "read_file".to_owned(),
                    target: raw,
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
                Ok(path) => match std::fs::read_to_string(&path) {
                    Ok(content) => {
                        let clipped: String = content.chars().take(4000).collect();
                        ToolExecutionOutcome {
                            tool_name: "read_file".to_owned(),
                            target: path.display().to_string(),
                            allowed: true,
                            exit_ok: true,
                            output: clipped,
                            duration_ms: t0.elapsed().as_millis() as u64,
                        }
                    }
                    Err(e) => ToolExecutionOutcome {
                        tool_name: "read_file".to_owned(),
                        target: path.display().to_string(),
                        allowed: true,
                        exit_ok: false,
                        output: format!("Failed to read file: {e}"),
                        duration_ms: t0.elapsed().as_millis() as u64,
                    },
                },
            }
        }
        "write_file" => {
            let raw = call
                .arguments
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let content = call
                .arguments
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            match check_path_allowed(Path::new(&raw), true, policy, workspace_root) {
                Err(denied) => ToolExecutionOutcome {
                    tool_name: "write_file".to_owned(),
                    target: raw,
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
                Ok(path) => {
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    match std::fs::write(&path, content.as_bytes()) {
                        Ok(()) => ToolExecutionOutcome {
                            tool_name: "write_file".to_owned(),
                            target: path.display().to_string(),
                            allowed: true,
                            exit_ok: true,
                            output: format!("Wrote {} bytes to {}", content.len(), path.display()),
                            duration_ms: t0.elapsed().as_millis() as u64,
                        },
                        Err(e) => ToolExecutionOutcome {
                            tool_name: "write_file".to_owned(),
                            target: path.display().to_string(),
                            allowed: true,
                            exit_ok: false,
                            output: format!("Write failed: {e}"),
                            duration_ms: t0.elapsed().as_millis() as u64,
                        },
                    }
                }
            }
        }
        "run_command" => {
            let command = call
                .arguments
                .get("command")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let cwd_raw = call
                .arguments
                .get("cwd")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_else(|| workspace_root.to_path_buf());

            let cmd_lower = command.to_ascii_lowercase();
            let looks_networked = [
                "ping ",
                "curl ",
                "wget ",
                "nslookup ",
                "tracert ",
                "traceroute ",
                "invoke-webrequest",
                "invoke-restmethod",
                "test-netconnection",
                "ssh ",
                "nc ",
            ]
            .iter()
            .any(|k| cmd_lower.contains(k));
            if looks_networked && policy.network != ThreadNetworkPolicy::FullInternet {
                return ToolExecutionOutcome {
                    tool_name: "run_command".to_owned(),
                    target: command,
                    allowed: false,
                    exit_ok: false,
                    output: format!(
                        "SANDBOX BLOCKED: Network shell command blocked because this thread's internet access is '{}' (not 'Full internet'). Use `network_check` / `http_get` or enable 'Full internet' for this thread.",
                        policy.network.label()
                    ),
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }

            let cwd = match check_path_allowed(&cwd_raw, false, policy, workspace_root) {
                Ok(p) => p,
                Err(denied) => {
                    return ToolExecutionOutcome {
                        tool_name: "run_command".to_owned(),
                        target: command,
                        allowed: false,
                        exit_ok: false,
                        output: denied,
                        duration_ms: t0.elapsed().as_millis() as u64,
                    };
                }
            };

            let mut proc_cmd = if cfg!(windows) {
                let mut c = tokio::process::Command::new("powershell");
                c.args(["-NoProfile", "-Command", &command]);
                c
            } else {
                let mut c = tokio::process::Command::new("sh");
                c.args(["-c", &command]);
                c
            };
            proc_cmd
                .current_dir(&cwd)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            #[cfg(windows)]
            {
                const CREATE_NO_WINDOW: u32 = 0x0800_0000;
                proc_cmd.creation_flags(CREATE_NO_WINDOW);
            }

            match tokio::time::timeout(Duration::from_secs(15), proc_cmd.output()).await {
                Ok(Ok(out)) => {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let mut combined = String::new();
                    if !stdout.is_empty() {
                        combined.push_str(&stdout);
                    }
                    if !stderr.is_empty() {
                        if !combined.is_empty() {
                            combined.push('\n');
                        }
                        combined.push_str(&stderr);
                    }
                    let clipped: String = combined.chars().take(2500).collect();
                    ToolExecutionOutcome {
                        tool_name: "run_command".to_owned(),
                        target: command,
                        allowed: true,
                        exit_ok: out.status.success(),
                        output: if clipped.is_empty() {
                            format!("Exited with {}", out.status)
                        } else {
                            clipped
                        },
                        duration_ms: t0.elapsed().as_millis() as u64,
                    }
                }
                Ok(Err(e)) => ToolExecutionOutcome {
                    tool_name: "run_command".to_owned(),
                    target: command,
                    allowed: true,
                    exit_ok: false,
                    output: format!("Failed to run command: {e}"),
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
                Err(_) => ToolExecutionOutcome {
                    tool_name: "run_command".to_owned(),
                    target: command,
                    allowed: true,
                    exit_ok: false,
                    output: "Command timed out after 15s.".to_owned(),
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
            }
        }
        "edit_file" => {
            let raw = call
                .arguments
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let old_text = call
                .arguments
                .get("old_text")
                .or_else(|| call.arguments.get("target"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let new_text = call
                .arguments
                .get("new_text")
                .or_else(|| call.arguments.get("replacement"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            match check_path_allowed(Path::new(&raw), true, policy, workspace_root) {
                Err(denied) => ToolExecutionOutcome {
                    tool_name: "edit_file".to_owned(),
                    target: raw,
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
                Ok(path) => match std::fs::read_to_string(&path) {
                    Ok(existing) => {
                        if old_text.is_empty() || !existing.contains(&old_text) {
                            ToolExecutionOutcome {
                                tool_name: "edit_file".to_owned(),
                                target: path.display().to_string(),
                                allowed: true,
                                exit_ok: false,
                                output: "Target text not found in file.".to_owned(),
                                duration_ms: t0.elapsed().as_millis() as u64,
                            }
                        } else {
                            let updated = existing.replacen(&old_text, &new_text, 1);
                            match std::fs::write(&path, updated.as_bytes()) {
                                Ok(()) => ToolExecutionOutcome {
                                    tool_name: "edit_file".to_owned(),
                                    target: path.display().to_string(),
                                    allowed: true,
                                    exit_ok: true,
                                    output: format!(
                                        "Applied surgical replacement in {}",
                                        path.display()
                                    ),
                                    duration_ms: t0.elapsed().as_millis() as u64,
                                },
                                Err(e) => ToolExecutionOutcome {
                                    tool_name: "edit_file".to_owned(),
                                    target: path.display().to_string(),
                                    allowed: true,
                                    exit_ok: false,
                                    output: format!("Failed to write edited file: {e}"),
                                    duration_ms: t0.elapsed().as_millis() as u64,
                                },
                            }
                        }
                    }
                    Err(e) => ToolExecutionOutcome {
                        tool_name: "edit_file".to_owned(),
                        target: path.display().to_string(),
                        allowed: true,
                        exit_ok: false,
                        output: format!("Failed to read file: {e}"),
                        duration_ms: t0.elapsed().as_millis() as u64,
                    },
                },
            }
        }
        "search_files" => {
            let query = call
                .arguments
                .get("query")
                .or_else(|| call.arguments.get("pattern"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let raw_dir = call
                .arguments
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or(".")
                .to_owned();
            match check_path_allowed(Path::new(&raw_dir), false, policy, workspace_root) {
                Err(denied) => ToolExecutionOutcome {
                    tool_name: "search_files".to_owned(),
                    target: query,
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
                Ok(dir) => {
                    let q_low = query.to_ascii_lowercase();
                    let mut hits = Vec::new();
                    search_dir_recursive(&dir, &q_low, 0, &mut hits);
                    ToolExecutionOutcome {
                        tool_name: "search_files".to_owned(),
                        target: format!("{query} in {}", dir.display()),
                        allowed: true,
                        exit_ok: true,
                        output: if hits.is_empty() {
                            format!("No matches for `{query}`.")
                        } else {
                            hits.join("\n")
                        },
                        duration_ms: t0.elapsed().as_millis() as u64,
                    }
                }
            }
        }
        "git_status" | "git_diff" => {
            let tool = call.name.clone();
            let args: &[&str] = if tool == "git_status" {
                &["status", "--short", "--branch"]
            } else {
                &["diff", "--stat"]
            };
            match check_path_allowed(workspace_root, false, policy, workspace_root) {
                Err(denied) => ToolExecutionOutcome {
                    tool_name: tool,
                    target: workspace_root.display().to_string(),
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
                Ok(cwd) => {
                    let mut cmd = tokio::process::Command::new("git");
                    cmd.args(args).current_dir(&cwd);
                    #[cfg(windows)]
                    cmd.creation_flags(0x0800_0000);
                    match cmd.output().await {
                        Ok(out) => {
                            let txt = String::from_utf8_lossy(&out.stdout).to_string();
                            ToolExecutionOutcome {
                                tool_name: tool,
                                target: cwd.display().to_string(),
                                allowed: true,
                                exit_ok: out.status.success(),
                                output: if txt.trim().is_empty() {
                                    "Working tree clean.".to_owned()
                                } else {
                                    txt.chars().take(2500).collect()
                                },
                                duration_ms: t0.elapsed().as_millis() as u64,
                            }
                        }
                        Err(e) => ToolExecutionOutcome {
                            tool_name: tool,
                            target: cwd.display().to_string(),
                            allowed: true,
                            exit_ok: false,
                            output: format!("git error: {e}"),
                            duration_ms: t0.elapsed().as_millis() as u64,
                        },
                    }
                }
            }
        }
        "list_skills" => {
            let query = call
                .arguments
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let (_, cards) = discover_real_skills(workspace_root);
            let lines: Vec<String> = cards
                .iter()
                .filter(|c| {
                    query.is_empty()
                        || c.id.to_ascii_lowercase().contains(&query)
                        || c.description.to_ascii_lowercase().contains(&query)
                })
                .take(40)
                .map(|c| format!("/{} [{}] — {}", c.id, c.origin_badge, c.description))
                .collect();
            ToolExecutionOutcome {
                tool_name: "list_skills".to_owned(),
                target: if query.is_empty() {
                    "all".to_owned()
                } else {
                    query
                },
                allowed: true,
                exit_ok: true,
                output: if lines.is_empty() {
                    "No matching skills found.".to_owned()
                } else {
                    lines.join("\n")
                },
                duration_ms: t0.elapsed().as_millis() as u64,
            }
        }
        "use_skill" => {
            let name = call
                .arguments
                .get("name")
                .or_else(|| call.arguments.get("skill"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .trim_start_matches('/')
                .to_owned();
            let (_, cards) = discover_real_skills(workspace_root);
            let slug = sonic_agent::sanitize_skill_id(&name);
            if let Some(card) = cards
                .iter()
                .find(|c| c.id == slug || c.name.eq_ignore_ascii_case(&name))
            {
                let body: String = card.full_body.chars().take(6000).collect();
                ToolExecutionOutcome {
                    tool_name: "use_skill".to_owned(),
                    target: format!("/{}", card.id),
                    allowed: true,
                    exit_ok: true,
                    output: format!(
                        "Loaded skill `/{}` from {}:\n\n{}",
                        card.id,
                        card.source_path.display(),
                        body
                    ),
                    duration_ms: t0.elapsed().as_millis() as u64,
                }
            } else {
                ToolExecutionOutcome {
                    tool_name: "use_skill".to_owned(),
                    target: name.clone(),
                    allowed: true,
                    exit_ok: false,
                    output: format!(
                        "Skill `{name}` not found. Call `list_skills` to inspect installed skills."
                    ),
                    duration_ms: t0.elapsed().as_millis() as u64,
                }
            }
        }
        other => ToolExecutionOutcome {
            tool_name: other.to_owned(),
            target: String::new(),
            allowed: false,
            exit_ok: false,
            output: format!("Unknown tool `{other}`."),
            duration_ms: t0.elapsed().as_millis() as u64,
        },
    }
}

fn load_merged_sessions(workspace_root: &Path, ctx: &ToolExecutionContext) -> Vec<SessionSnapshot> {
    let mut merged: Vec<SessionSnapshot> = ctx.sessions_snapshot.clone();
    if ctx.sessions_path.is_file() {
        let disk_inbox =
            InboxState::load_or_empty(&ctx.sessions_path, workspace_root, chrono::Utc::now());
        for thr in &disk_inbox.threads {
            if !merged.iter().any(|s| s.id == thr.id) {
                merged.push(SessionSnapshot::from_thread(thr));
            }
        }
    }
    merged
}

fn exec_list_sessions(
    call: &ParsedToolCall,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let query = call
        .arguments
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let sessions = load_merged_sessions(workspace_root, ctx);
    let mut lines = Vec::new();
    for s in &sessions {
        let hay = format!(
            "{} {} {} {} {}",
            s.id, s.title, s.project, s.branch, s.preview_snippet
        )
        .to_ascii_lowercase();
        if !query.is_empty() && !hay.contains(&query) {
            continue;
        }
        let marker = if s.id == ctx.current_session_id {
            " (current)"
        } else {
            ""
        };
        lines.push(format!(
            "- `{}`{marker} | \"{}\" | project={} | branch={} | status={} | ctx={}k ({} tok) | {} turns",
            s.id,
            s.title,
            s.project,
            s.branch,
            s.status,
            s.context_window_k,
            s.tokens_used,
            s.turns.len()
        ));
    }
    ToolExecutionOutcome {
        tool_name: "list_sessions".to_owned(),
        target: if query.is_empty() {
            "all".to_owned()
        } else {
            query
        },
        allowed: true,
        exit_ok: true,
        output: if lines.is_empty() {
            "No sessions found.".to_owned()
        } else {
            lines.join("\n")
        },
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

fn exec_read_session(
    call: &ParsedToolCall,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let raw_id = call
        .arguments
        .get("id")
        .or_else(|| call.arguments.get("session_id"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .trim_start_matches("@session:")
        .to_owned();
    let max_turns = call
        .arguments
        .get("max_turns")
        .and_then(Value::as_u64)
        .unwrap_or(20)
        .clamp(1, 60) as usize;

    if raw_id.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "read_session".to_owned(),
            target: "<empty>".to_owned(),
            allowed: true,
            exit_ok: false,
            output: "Missing `id` argument. Call `list_sessions` to discover session IDs."
                .to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let sessions = load_merged_sessions(workspace_root, ctx);
    let q_low = raw_id.to_ascii_lowercase();
    let found = sessions
        .iter()
        .find(|s| s.id.eq_ignore_ascii_case(&raw_id))
        .or_else(|| {
            sessions
                .iter()
                .find(|s| s.id.to_ascii_lowercase().contains(&q_low))
        })
        .or_else(|| {
            sessions
                .iter()
                .find(|s| s.title.to_ascii_lowercase().contains(&q_low))
        });

    if let Some(sess) = found {
        let transcript: String = sess
            .format_transcript(max_turns)
            .chars()
            .take(6000)
            .collect();
        ToolExecutionOutcome {
            tool_name: "read_session".to_owned(),
            target: sess.id.clone(),
            allowed: true,
            exit_ok: true,
            output: transcript,
            duration_ms: t0.elapsed().as_millis() as u64,
        }
    } else {
        ToolExecutionOutcome {
            tool_name: "read_session".to_owned(),
            target: raw_id.clone(),
            allowed: true,
            exit_ok: false,
            output: format!(
                "Session `{raw_id}` not found. Call `list_sessions` to see available sessions."
            ),
            duration_ms: t0.elapsed().as_millis() as u64,
        }
    }
}

fn exec_search_sessions(
    call: &ParsedToolCall,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let query = call
        .arguments
        .get("query")
        .or_else(|| call.arguments.get("pattern"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    if query.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "search_sessions".to_owned(),
            target: "<empty>".to_owned(),
            allowed: true,
            exit_ok: false,
            output: "Missing `query` argument.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let q_low = query.to_ascii_lowercase();
    let sessions = load_merged_sessions(workspace_root, ctx);
    let mut hits = Vec::new();
    for s in &sessions {
        if hits.len() >= 30 {
            break;
        }
        let header_hay = format!(
            "{} {} {} {}",
            s.title, s.project, s.branch, s.preview_snippet
        )
        .to_ascii_lowercase();
        if header_hay.contains(&q_low) {
            hits.push(format!(
                "[`{}` · {}] title match: \"{}\"",
                s.id, s.project, s.title
            ));
        }
        for turn in &s.turns {
            if hits.len() >= 30 {
                break;
            }
            if turn.body.to_ascii_lowercase().contains(&q_low) {
                let snippet: String = turn
                    .body
                    .lines()
                    .find(|l| l.to_ascii_lowercase().contains(&q_low))
                    .unwrap_or(&turn.body)
                    .trim()
                    .chars()
                    .take(140)
                    .collect();
                hits.push(format!(
                    "[`{}` · {} · {} {}] {}",
                    s.id, s.title, turn.timestamp, turn.role, snippet
                ));
            }
        }
    }

    ToolExecutionOutcome {
        tool_name: "search_sessions".to_owned(),
        target: query.clone(),
        allowed: true,
        exit_ok: true,
        output: if hits.is_empty() {
            format!("No session matches for `{query}`.")
        } else {
            hits.join("\n")
        },
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

fn exec_read_soul(
    call: &ParsedToolCall,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let scope = call
        .arguments
        .get("scope")
        .and_then(Value::as_str)
        .unwrap_or("all")
        .trim()
        .to_ascii_lowercase();
    let doc = SoulDocument::load_or_init(ctx.soul_global_path.clone(), workspace_root);
    let output = match scope.as_str() {
        "global" => format!(
            "Global SOUL.md ({}):\n\n{}",
            doc.global_path.display(),
            doc.global_content
        ),
        "project" => match &doc.project_content {
            Some(proj) => format!(
                "Project overlay ({}):\n\n{proj}",
                doc.project_path.display()
            ),
            None => format!(
                "No project overlay present at {}.",
                doc.project_path.display()
            ),
        },
        _ => {
            let mut combined = format!(
                "Global SOUL.md ({}):\n\n{}",
                doc.global_path.display(),
                doc.global_content
            );
            if let Some(ref proj) = doc.project_content {
                combined.push_str(&format!(
                    "\n\n---\nProject overlay ({}):\n\n{proj}",
                    doc.project_path.display()
                ));
            }
            combined
        }
    };
    ToolExecutionOutcome {
        tool_name: "read_soul".to_owned(),
        target: doc.global_path.display().to_string(),
        allowed: true,
        exit_ok: true,
        output,
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

fn exec_update_soul(
    call: &ParsedToolCall,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let content = call
        .arguments
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let mode = call
        .arguments
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("append")
        .trim()
        .to_ascii_lowercase();
    let scope = call
        .arguments
        .get("scope")
        .and_then(Value::as_str)
        .unwrap_or("global")
        .trim()
        .to_ascii_lowercase();

    if content.trim().is_empty() {
        return ToolExecutionOutcome {
            tool_name: "update_soul".to_owned(),
            target: ctx.soul_global_path.display().to_string(),
            allowed: true,
            exit_ok: false,
            output: "Refused empty `content` for update_soul.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mut doc = SoulDocument::load_or_init(ctx.soul_global_path.clone(), workspace_root);
    let res = if scope == "project" {
        let next = if mode == "replace" {
            content
        } else {
            let mut cur = doc.project_content.clone().unwrap_or_default();
            if !cur.is_empty() && !cur.ends_with('\n') {
                cur.push('\n');
            }
            cur.push_str(&content);
            if !cur.ends_with('\n') {
                cur.push('\n');
            }
            cur
        };
        doc.save_project(&next)
    } else {
        let next = if mode == "replace" {
            content
        } else {
            let mut cur = doc.global_content.clone();
            if !cur.is_empty() && !cur.ends_with('\n') {
                cur.push('\n');
            }
            cur.push_str(&content);
            if !cur.ends_with('\n') {
                cur.push('\n');
            }
            cur
        };
        doc.save_global(&next)
    };

    match res {
        Ok(saved_path) => ToolExecutionOutcome {
            tool_name: "update_soul".to_owned(),
            target: saved_path.display().to_string(),
            allowed: true,
            exit_ok: true,
            output: format!(
                "Updated SOUL.md ({scope}, mode={mode}) at {}.",
                saved_path.display()
            ),
            duration_ms: t0.elapsed().as_millis() as u64,
        },
        Err(err) => ToolExecutionOutcome {
            tool_name: "update_soul".to_owned(),
            target: ctx.soul_global_path.display().to_string(),
            allowed: true,
            exit_ok: false,
            output: format!("Failed to update SOUL.md: {err}"),
            duration_ms: t0.elapsed().as_millis() as u64,
        },
    }
}

fn search_dir_recursive(dir: &Path, query_lower: &str, depth: usize, out: &mut Vec<String>) {
    if depth > 5 || out.len() >= 40 || query_lower.is_empty() {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= 40 {
            break;
        }
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            ".git" | "target" | "node_modules" | "build" | ".worktrees"
        ) {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            search_dir_recursive(&path, query_lower, depth + 1, out);
        } else if meta.is_file()
            && meta.len() < 512_000
            && !is_secret_path(&path)
            && let Ok(content) = std::fs::read_to_string(&path)
        {
            for (line_no, line) in content.lines().enumerate() {
                if line.to_ascii_lowercase().contains(query_lower) {
                    let trimmed: String = line.trim().chars().take(120).collect();
                    out.push(format!("{}:{}: {}", path.display(), line_no + 1, trimmed));
                    if out.len() >= 40 {
                        break;
                    }
                }
            }
        }
    }
}

async fn exec_browser_status(t0: Instant) -> ToolExecutionOutcome {
    let base = tokio::task::spawn_blocking(sonic_agent::detect_browsers)
        .await
        .unwrap_or_default();
    let report = sonic_agent::enrich_browseros_mcp_live(base).await;
    let mut lines = vec![report.summary_line()];
    if let Some(ref bos) = report.browseros_mcp {
        lines.push(format!(
            "BrowserOS MCP: {} | running={} | cdp=:{} | version={} | tools=[{}]",
            bos.mcp_url,
            bos.running,
            bos.cdp_port,
            bos.browseros_version.as_deref().unwrap_or("unknown"),
            bos.mcp_tools.join(", ")
        ));
    }
    for b in &report.browsers {
        let exe = b
            .executable_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".to_owned());
        lines.push(format!(
            "- {} (agent_browser={}, cdp_live={}, mcp_live={}) -> {}",
            b.name, b.is_agent_browser, b.cdp_reachable, b.mcp_reachable, exe
        ));
    }
    ToolExecutionOutcome {
        tool_name: "browser_status".to_owned(),
        target: "local-browsers".to_owned(),
        allowed: true,
        exit_ok: true,
        output: lines.join("\n"),
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

async fn exec_browseros_run(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    if !ctx.browseros_mcp_enabled {
        return ToolExecutionOutcome {
            tool_name: "browseros_run".to_owned(),
            target: "browseros-neo".to_owned(),
            allowed: false,
            exit_ok: false,
            output: "SANDBOX BLOCKED: BrowserOS MCP is disabled in Settings -> Safety & Limits."
                .to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let code = call
        .arguments
        .get("code")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if code.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "browseros_run".to_owned(),
            target: "browseros-neo".to_owned(),
            allowed: true,
            exit_ok: false,
            output: "Missing `code` argument for `browseros_run`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    // Enforce thread network policy unless the script only targets local loopback URLs
    let targets_only_loopback = !code.contains("http://") && !code.contains("https://")
        || (code.contains("127.0.0.1") || code.contains("localhost")) && !code.contains("https://");
    if policy.network == ThreadNetworkPolicy::Blocked && !targets_only_loopback {
        return ToolExecutionOutcome {
            tool_name: "browseros_run".to_owned(),
            target: "browseros-neo".to_owned(),
            allowed: false,
            exit_ok: false,
            output: "SANDBOX BLOCKED: This thread's internet access is set to 'No internet'. Allow internet in the top header pill to browse external sites with BrowserOS MCP."
                .to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mcp_url = match ctx.browseros_mcp_url.clone() {
        Some(u) if !u.is_empty() => u,
        _ => {
            let det = tokio::task::spawn_blocking(sonic_agent::detect_browsers)
                .await
                .unwrap_or_default();
            match det.browseros_mcp {
                Some(bos) if bos.running => bos.mcp_url,
                Some(bos) => {
                    return ToolExecutionOutcome {
                        tool_name: "browseros_run".to_owned(),
                        target: bos.mcp_url,
                        allowed: true,
                        exit_ok: false,
                        output: "BrowserOS MCP is installed but not currently running. Launch BrowserOS neo and retry."
                            .to_owned(),
                        duration_ms: t0.elapsed().as_millis() as u64,
                    };
                }
                None => {
                    return ToolExecutionOutcome {
                        tool_name: "browseros_run".to_owned(),
                        target: "browseros-neo".to_owned(),
                        allowed: true,
                        exit_ok: false,
                        output: "BrowserOS MCP was not detected on this machine (expected 127.0.0.1:9010/mcp)."
                            .to_owned(),
                        duration_ms: t0.elapsed().as_millis() as u64,
                    };
                }
            }
        }
    };

    match sonic_agent::invoke_browseros_mcp_run(&mcp_url, code).await {
        Ok(val) => {
            let rendered = serde_json::to_string_pretty(&val).unwrap_or_else(|_| val.to_string());
            let clipped: String = rendered.chars().take(6000).collect();
            ToolExecutionOutcome {
                tool_name: "browseros_run".to_owned(),
                target: mcp_url,
                allowed: true,
                exit_ok: true,
                output: clipped,
                duration_ms: t0.elapsed().as_millis() as u64,
            }
        }
        Err(err) => ToolExecutionOutcome {
            tool_name: "browseros_run".to_owned(),
            target: mcp_url,
            allowed: true,
            exit_ok: false,
            output: format!("BrowserOS MCP call failed: {err}"),
            duration_ms: t0.elapsed().as_millis() as u64,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inbox::ThreadDirectoryRule;

    #[test]
    fn builds_full_multi_turn_history_preserving_prior_turns() {
        let timeline = vec![
            TimelineEntry {
                id: "t1".to_owned(),
                timestamp: "09:48".to_owned(),
                kind: TimelineEntryKind::UserPrompt,
                body: "can you lookup if 1.1.1.1 is reachable".to_owned(),
                collapsed: false,
            },
            TimelineEntry {
                id: "t2".to_owned(),
                timestamp: "09:48".to_owned(),
                kind: TimelineEntryKind::AssistantReply {
                    tok_per_sec_tenths: None,
                },
                body: "Blocked by this thread's No internet policy.".to_owned(),
                collapsed: false,
            },
            TimelineEntry {
                id: "t3".to_owned(),
                timestamp: "09:49".to_owned(),
                kind: TimelineEntryKind::UserPrompt,
                body: "try again".to_owned(),
                collapsed: false,
            },
        ];
        let policy = ThreadSandboxPolicy::default();
        let msgs = build_thread_chat_messages(&timeline, &policy, Path::new("."));
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0].role, ChatRole::System);
        assert_eq!(msgs[1].role, ChatRole::User);
        assert_eq!(msgs[2].role, ChatRole::Assistant);
        assert_eq!(msgs[3].role, ChatRole::User);
    }

    #[test]
    fn enforces_per_thread_network_and_directory_sandbox_rules() {
        let mut policy = ThreadSandboxPolicy {
            filesystem_preset: FilesystemAccessPreset::WorkspaceWrite,
            allowed_dirs: vec![ThreadDirectoryRule {
                path: std::env::temp_dir().display().to_string(),
                writable: false,
            }],
            network: ThreadNetworkPolicy::Blocked,
            allowed_domains: Vec::new(),
            block_secrets: true,
        };

        // Network blocked for 1.1.1.1, allowed for loopback
        assert!(check_network_host_allowed("1.1.1.1", &policy).is_err());
        assert!(check_network_host_allowed("127.0.0.1", &policy).is_ok());

        // Packages only blocks 1.1.1.1 but allows crates.io
        policy.network = ThreadNetworkPolicy::PackagesOnly;
        assert!(check_network_host_allowed("1.1.1.1", &policy).is_err());
        assert!(check_network_host_allowed("crates.io", &policy).is_ok());

        // Specific sites allows only allowlisted host
        policy.network = ThreadNetworkPolicy::AllowedDomains;
        policy.allowed_domains = vec!["1.1.1.1".to_owned()];
        assert!(check_network_host_allowed("1.1.1.1", &policy).is_ok());
        assert!(check_network_host_allowed("example.com", &policy).is_err());

        // Full internet allows 1.1.1.1
        policy.network = ThreadNetworkPolicy::FullInternet;
        assert!(check_network_host_allowed("1.1.1.1", &policy).is_ok());

        // Read-only folder allows read, blocks write, blocks .env secret
        let sample = std::env::temp_dir().join("sonic_test_ok.txt");
        let secret = std::env::temp_dir().join(".env");
        assert!(check_path_allowed(&sample, false, &policy, &std::env::temp_dir()).is_ok());
        assert!(check_path_allowed(&sample, true, &policy, &std::env::temp_dir()).is_err());
        assert!(check_path_allowed(&secret, false, &policy, &std::env::temp_dir()).is_err());
    }

    #[test]
    fn parses_json_and_gemma4_native_tool_calls() {
        let json_call = parse_tool_call(
            r#"<tool_call>{"name": "network_check", "arguments": {"host": "1.1.1.1", "port": 443}}</tool_call>"#,
        )
        .expect("json tool call");
        assert_eq!(json_call.name, "network_check");
        assert_eq!(json_call.arguments["host"], "1.1.1.1");

        let gemma_call =
            parse_tool_call(r#"<|call>call:network_check{host:<|"|>1.1.1.1<|"|>,port:443}<call|>"#)
                .expect("gemma4 tool call");
        assert_eq!(gemma_call.name, "network_check");
        assert_eq!(gemma_call.arguments["host"], "1.1.1.1");
        assert_eq!(gemma_call.arguments["port"], 443);
    }

    #[test]
    fn injects_soul_at_top_and_thinking_off_guidance_and_referenced_sessions() {
        let policy = ThreadSandboxPolicy::default();
        let ref_session = SessionSnapshot {
            id: "thr-beta".to_owned(),
            title: "CUDA 128K KV Optimization".to_owned(),
            project: "sonic-cuda".to_owned(),
            branch: "perf/128k".to_owned(),
            status: "ready".to_owned(),
            model: "gemma-4".to_owned(),
            context_window_k: 128,
            tokens_used: 4096,
            updated_at: "2026-12-27 10:00 UTC".to_owned(),
            preview_snippet: "Measured 195 tok/s".to_owned(),
            turns: vec![SessionTurnSnapshot {
                id: "t1".to_owned(),
                timestamp: "10:00".to_owned(),
                role: "assistant".to_owned(),
                body: "Vectorized uint4 FP8 KV loads hit 195 tok/s at 128K.".to_owned(),
            }],
        };
        let ctx = TurnPromptContext {
            soul_prompt: "User Persona (SOUL.md): Be ultra-concise and idiomatic.".to_owned(),
            enable_thinking: false,
            current_session_id: "thr-alpha".to_owned(),
            other_sessions: vec![ref_session.clone()],
            referenced_sessions: vec![ref_session],
            ..TurnPromptContext::default()
        };
        let msgs = build_thread_chat_messages_with_context(&[], &policy, Path::new("."), &ctx);
        let sys_text = msgs[0]
            .content
            .as_ref()
            .map(MessageContent::text_lossy)
            .unwrap_or_default();
        assert!(
            sys_text.starts_with("User Persona (SOUL.md): Be ultra-concise"),
            "SOUL.md must be injected at the very top of the system prompt"
        );
        assert!(sys_text.contains("Reasoning / thinking mode is OFF"));
        assert!(sys_text.contains("list_sessions"));
        assert!(sys_text.contains("read_soul"));
        assert!(sys_text.contains("### @session:thr-beta"));
        assert!(sys_text.contains("Vectorized uint4 FP8 KV loads hit 195 tok/s"));
    }

    #[tokio::test]
    async fn cross_session_and_soul_tools_work_end_to_end() {
        let tmp = std::env::temp_dir().join(format!(
            "sonic_cross_soul_tools_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let ws = tmp.join("repo");
        std::fs::create_dir_all(&ws).expect("mkdir repo");
        let global_soul = tmp.join("home").join(".sonic").join("SOUL.md");
        let sessions_path = tmp.join("home").join(".sonic").join("sessions.json");

        let seeded = InboxState::seeded(chrono::Utc::now());
        seeded.save_to_disk(&sessions_path).expect("save sessions");

        let live_extra = SessionSnapshot {
            id: "thr-live-memory".to_owned(),
            title: "Live Session Beta".to_owned(),
            project: "sonic".to_owned(),
            branch: "feat/live".to_owned(),
            status: "running".to_owned(),
            model: "gemma-4".to_owned(),
            context_window_k: 64,
            tokens_used: 1200,
            updated_at: "2026-12-27 11:00 UTC".to_owned(),
            preview_snippet: "Unique alpha-omega token".to_owned(),
            turns: vec![SessionTurnSnapshot {
                id: "tl-1".to_owned(),
                timestamp: "11:00".to_owned(),
                role: "assistant".to_owned(),
                body: "Found secret benchmark needle: ZETA-9001.".to_owned(),
            }],
        };

        let ctx = ToolExecutionContext {
            current_session_id: "thr-desktop-shell".to_owned(),
            sessions_snapshot: vec![live_extra],
            sessions_path,
            soul_global_path: global_soul.clone(),
            browseros_mcp_url: None,
            browseros_mcp_enabled: true,
        };
        let policy = ThreadSandboxPolicy::default();
        let http = reqwest::Client::new();

        // 1. list_sessions merges live snapshot + sessions.json
        let list_out = execute_sandboxed_tool_with_context(
            &ParsedToolCall {
                name: "list_sessions".to_owned(),
                arguments: serde_json::json!({}),
                raw_block: String::new(),
            },
            &policy,
            &ws,
            &http,
            &ctx,
        )
        .await;
        assert!(list_out.allowed && list_out.exit_ok);
        assert!(list_out.output.contains("thr-live-memory"));
        assert!(list_out.output.contains("thr-seccomp-audit"));

        // 2. read_session inspects another session's transcript
        let read_out = execute_sandboxed_tool_with_context(
            &ParsedToolCall {
                name: "read_session".to_owned(),
                arguments: serde_json::json!({"id": "thr-live-memory"}),
                raw_block: String::new(),
            },
            &policy,
            &ws,
            &http,
            &ctx,
        )
        .await;
        assert!(read_out.allowed && read_out.exit_ok);
        assert!(read_out.output.contains("ZETA-9001"));

        // 3. search_sessions finds matches across live + disk sessions
        let search_out = execute_sandboxed_tool_with_context(
            &ParsedToolCall {
                name: "search_sessions".to_owned(),
                arguments: serde_json::json!({"query": "ZETA-9001"}),
                raw_block: String::new(),
            },
            &policy,
            &ws,
            &http,
            &ctx,
        )
        .await;
        assert!(search_out.allowed && search_out.exit_ok);
        assert!(search_out.output.contains("thr-live-memory"));

        // 4. read_soul auto-creates starter SOUL.md and update_soul appends cleanly
        let soul_read = execute_sandboxed_tool_with_context(
            &ParsedToolCall {
                name: "read_soul".to_owned(),
                arguments: serde_json::json!({"scope": "global"}),
                raw_block: String::new(),
            },
            &policy,
            &ws,
            &http,
            &ctx,
        )
        .await;
        assert!(soul_read.allowed && soul_read.exit_ok);
        assert!(soul_read.output.contains("Identity & Role"));

        let soul_upd = execute_sandboxed_tool_with_context(
            &ParsedToolCall {
                name: "update_soul".to_owned(),
                arguments: serde_json::json!({
                    "scope": "global",
                    "mode": "append",
                    "content": "- Prefer Bun over npm for JS projects."
                }),
                raw_block: String::new(),
            },
            &policy,
            &ws,
            &http,
            &ctx,
        )
        .await;
        assert!(soul_upd.allowed && soul_upd.exit_ok);
        let saved_text = std::fs::read_to_string(&global_soul).expect("read updated soul");
        assert!(saved_text.contains("Prefer Bun over npm for JS projects."));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
