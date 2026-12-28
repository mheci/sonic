//! OpenCode parity core primitives for Sonic Desktop & CLI:
//! - Automatic tool-input JSON repair & parallel multi-tool parser (`parse_all_tool_calls`)
//! - Atomic multi-file `apply_patch` engine (OpenCode `*** Begin Patch` + standard unified diffs)
//! - Per-turn workspace Snapshots with one-click Revert / Unrevert (`TurnSnapshot`, `SnapshotStore`)
//! - Hierarchical instruction auto-discovery (`AGENTS.md`, `CLAUDE.md`, `.cursorrules`)
//! - Auto-format-on-edit integration (`rustfmt`, `biome`/`prettier`, `ruff format`, `gofmt`, `clang-format`)
//! - Session Todo items (`todo_write` / `todo_read`), interactive `ask_user` Questions,
//!   typed Session Artifacts, async Background Jobs (`<background-result>`),
//!   sandboxed `codemode_exec` (embedded Rhai + optional Bun), local `web_search`,
//!   live SQLite WAL + FTS5 session search index, and usage/analytics stats.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::inbox::{InboxThread, ThreadSandboxPolicy, TimelineEntryKind};
use crate::sandbox_tools::{
    ParsedToolCall, ToolExecutionContext, check_path_allowed, check_write_blast_radius,
};

// ============================================================================
// 1. Automatic Tool-Input JSON Repair & Multi-Tool Call Parser
// ============================================================================

/// Attempts to repair common LLM JSON formatting glitches (code fences, trailing commas,
/// smart quotes, Gemma `<|"|>` delimiters, unquoted object keys, single-quoted strings,
/// and truncated closing braces/brackets) before parsing tool call payloads.
#[must_use]
pub fn repair_json_str(raw: &str) -> String {
    let mut s = raw.trim().to_owned();
    if let Some(rest) = s.strip_prefix("```json") {
        s = rest.trim().to_owned();
    } else if let Some(rest) = s.strip_prefix("```") {
        s = rest.trim().to_owned();
    }
    if let Some(rest) = s.strip_suffix("```") {
        s = rest.trim().to_owned();
    }
    s = s
        .replace("<|\"|>", "\"")
        .replace(['\u{201C}', '\u{201D}'], "\"")
        .replace(['\u{2018}', '\u{2019}'], "'");

    if serde_json::from_str::<Value>(&s).is_ok() {
        return s;
    }

    // Remove trailing commas before `}` or `]` outside strings.
    let no_trailing = strip_trailing_commas(&s);
    if serde_json::from_str::<Value>(&no_trailing).is_ok() {
        return no_trailing;
    }

    // Balance any missing closing `}` / `]` at EOF.
    let balanced = balance_json_delimiters(&no_trailing);
    if serde_json::from_str::<Value>(&balanced).is_ok() {
        return balanced;
    }

    // Fallback: quote unquoted ASCII identifier keys after `{` or `,`.
    let quoted_keys = quote_unquoted_keys(&balanced);
    if serde_json::from_str::<Value>(&quoted_keys).is_ok() {
        return quoted_keys;
    }

    balanced
}

fn strip_trailing_commas(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut in_str = false;
    let mut escape = false;
    let mut i = 0;
    while i < bytes.len() {
        let ch = input[i..].chars().next().unwrap_or('\0');
        let clen = ch.len_utf8();
        if in_str {
            out.push(ch);
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            i += clen;
            continue;
        }
        if ch == '"' {
            in_str = true;
            out.push(ch);
            i += clen;
            continue;
        }
        if ch == ',' {
            let mut j = i + clen;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && matches!(bytes[j], b'}' | b']') {
                i += clen;
                continue;
            }
        }
        out.push(ch);
        i += clen;
    }
    out
}

fn balance_json_delimiters(input: &str) -> String {
    let mut stack: Vec<char> = Vec::new();
    let mut in_str = false;
    let mut escape = false;
    for ch in input.chars() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            '}' | ']' if stack.last() == Some(&ch) => {
                stack.pop();
            }
            _ => {}
        }
    }
    let mut out = input.to_owned();
    if in_str {
        out.push('"');
    }
    while let Some(closing) = stack.pop() {
        out.push(closing);
    }
    out
}

fn quote_unquoted_keys(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len() + 16);
    let mut i = 0;
    let mut in_str = false;
    let mut escape = false;
    let mut expect_key = false;
    while i < chars.len() {
        let ch = chars[i];
        if in_str {
            out.push(ch);
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if ch == '"' {
            in_str = true;
            expect_key = false;
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '{' || ch == ',' {
            expect_key = true;
            out.push(ch);
            i += 1;
            continue;
        }
        if expect_key && (ch.is_ascii_alphabetic() || ch == '_') {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let mut k = i;
            while k < chars.len() && chars[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < chars.len() && chars[k] == ':' {
                out.push('"');
                for c in &chars[start..i] {
                    out.push(*c);
                }
                out.push('"');
                expect_key = false;
                continue;
            }
            for c in &chars[start..i] {
                out.push(*c);
            }
            continue;
        }
        if !ch.is_ascii_whitespace() {
            expect_key = false;
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn parse_repaired_tool_payload(inner: &str, raw: &str) -> Option<ParsedToolCall> {
    let repaired = repair_json_str(inner);
    let val: Value = serde_json::from_str(&repaired).ok()?;
    let name = val
        .get("name")
        .or_else(|| val.get("tool"))
        .and_then(Value::as_str)?
        .trim()
        .to_owned();
    if name.is_empty() {
        return None;
    }
    let arguments = match val
        .get("arguments")
        .or_else(|| val.get("args"))
        .or_else(|| val.get("parameters"))
    {
        Some(Value::String(encoded)) => {
            let fixed = repair_json_str(encoded);
            serde_json::from_str::<Value>(&fixed).unwrap_or_else(|_| Value::String(encoded.clone()))
        }
        Some(v) => v.clone(),
        None => Value::Object(serde_json::Map::new()),
    };
    Some(ParsedToolCall {
        name,
        arguments,
        raw_block: raw.to_owned(),
    })
}

/// Extracts top-level balanced `{ ... }` JSON object slices from `text`, properly honoring
/// double-quoted string escapes (`\"`, `\\`).
fn extract_balanced_json_objects(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    let mut obj_start: Option<usize> = None;
    let mut in_str = false;
    let mut escaped = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => {
                if depth == 0 {
                    obj_start = Some(i);
                }
                depth += 1;
            }
            b'}' if depth > 0 => {
                depth -= 1;
                if depth == 0
                    && let Some(start) = obj_start.take()
                {
                    out.push((start, &text[start..=i]));
                }
            }
            _ => {}
        }
        i += 1;
    }
    // Recover a truncated trailing `{ ...` object that was missing its final `}`
    if depth > 0
        && let Some(start) = obj_start
    {
        out.push((start, text[start..].trim()));
    }
    out
}

/// Parses ALL tool calls from an assistant response (preserving source order) with automatic
/// JSON repair so independent tool calls can execute in parallel — even when small local LLMs
/// omit intermediate `</tool_call>` closing tags or pack multiple JSON objects into one tag.
#[must_use]
pub fn parse_all_tool_calls(response: &str) -> Vec<ParsedToolCall> {
    let mut found: Vec<(usize, ParsedToolCall)> = Vec::new();

    // 1. All `<tool_call>...</tool_call>` blocks (also handles unclosed `<tool_call>` followed
    //    directly by another `<tool_call>`, or multiple JSON objects inside one `<tool_call>`!)
    let mut cursor = 0;
    while let Some(rel) = response[cursor..].find("<tool_call>") {
        let start = cursor + rel;
        let body_start = start + "<tool_call>".len();
        let after = &response[body_start..];
        let next_close = after.find("</tool_call>");
        let next_open = after.find("<tool_call>");
        let (end_rel, advance) = match (next_close, next_open) {
            (Some(c), Some(o)) if o < c => (o, "<tool_call>".len() + o),
            (Some(c), _) => (c, "<tool_call>".len() + c + "</tool_call>".len()),
            (None, Some(o)) => (o, "<tool_call>".len() + o),
            (None, None) => (after.len(), "<tool_call>".len() + after.len()),
        };
        let inner = after[..end_rel].trim();
        if let Some(parsed) =
            parse_repaired_tool_payload(inner, &response[start..body_start + end_rel])
        {
            found.push((start, parsed));
        } else {
            // Multiple JSON objects packed into one `<tool_call>` or trailing prose inside tag
            for (rel_obj, obj_slice) in extract_balanced_json_objects(inner) {
                if let Some(parsed) = parse_repaired_tool_payload(obj_slice, obj_slice) {
                    found.push((body_start + rel_obj, parsed));
                }
            }
        }
        cursor = start + advance.max(1);
    }

    // 2. All Gemma 4 native `<|call>call:name{...}<call|>` blocks
    cursor = 0;
    while let Some(rel) = response[cursor..].find("<|call>") {
        let start = cursor + rel;
        let body_start = start + "<|call>".len();
        let after = &response[body_start..];
        let next_close = after.find("<call|>");
        let next_open = after.find("<|call>");
        let (end_rel, advance) = match (next_close, next_open) {
            (Some(c), Some(o)) if o < c => (o, "<|call>".len() + o),
            (Some(c), _) => (c, "<|call>".len() + c + "<call|>".len()),
            (None, Some(o)) => (o, "<|call>".len() + o),
            (None, None) => (after.len(), "<|call>".len() + after.len()),
        };
        let inner = after[..end_rel].trim();
        let body = inner.strip_prefix("call:").unwrap_or(inner).trim();
        if let Some(brace_idx) = body.find('{') {
            let name = body[..brace_idx].trim().to_owned();
            let raw_args = body[brace_idx..].trim();
            if !name.is_empty() {
                let repaired = repair_json_str(raw_args);
                let args = serde_json::from_str::<Value>(&repaired)
                    .unwrap_or_else(|_| Value::Object(serde_json::Map::new()));
                found.push((
                    start,
                    ParsedToolCall {
                        name,
                        arguments: args,
                        raw_block: inner.to_owned(),
                    },
                ));
            }
        }
        cursor = start + advance.max(1);
    }

    // 3. All fenced ```tool_call ... ``` blocks (only when not overlapping an XML block)
    cursor = 0;
    while let Some(rel) = response[cursor..].find("```tool_call") {
        let start = cursor + rel;
        let after = &response[start + "```tool_call".len()..];
        if let Some(end_rel) = after.find("```") {
            let inner = after[..end_rel].trim();
            if let Some(parsed) = parse_repaired_tool_payload(inner, inner) {
                found.push((start, parsed));
            } else {
                for (rel_obj, obj_slice) in extract_balanced_json_objects(inner) {
                    if let Some(parsed) = parse_repaired_tool_payload(obj_slice, obj_slice) {
                        found.push((start + rel_obj, parsed));
                    }
                }
            }
            cursor = start + "```tool_call".len() + end_rel + 3;
        } else {
            break;
        }
    }

    // 4. Fallback for small local LLMs that emit fenced ```json {"name": "...", "arguments": {...}}```
    //    instead of `<tool_call>...</tool_call>`.
    if found.is_empty() {
        cursor = 0;
        while let Some(rel) = response[cursor..].find("```json") {
            let start = cursor + rel;
            let after = &response[start + "```json".len()..];
            if let Some(end_rel) = after.find("```") {
                let inner = after[..end_rel].trim();
                for (rel_obj, obj_slice) in extract_balanced_json_objects(inner) {
                    if let Some(parsed) = parse_repaired_tool_payload(obj_slice, obj_slice)
                        && parsed
                            .name
                            .chars()
                            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                        && parsed.arguments.is_object()
                        && obj_slice.contains("\"arguments\"")
                    {
                        found.push((start + rel_obj, parsed));
                    }
                }
                cursor = start + "```json".len() + end_rel + 3;
            } else {
                break;
            }
        }
    }

    // 5. Fallback for bare `call:tool_name{...}` emitted without `<|call>` wrapper.
    if found.is_empty() {
        for line in response.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("call:")
                && let Some(brace_idx) = rest.find('{')
            {
                let name = rest[..brace_idx].trim();
                let raw_args = rest[brace_idx..].trim();
                if !name.is_empty()
                    && name
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                {
                    let repaired = repair_json_str(raw_args);
                    if let Ok(args) = serde_json::from_str::<Value>(&repaired)
                        && args.is_object()
                    {
                        found.push((
                            0,
                            ParsedToolCall {
                                name: name.to_owned(),
                                arguments: args,
                                raw_block: trimmed.to_owned(),
                            },
                        ));
                    }
                }
            }
        }
    }

    // 6. Last-resort bare JSON tool object fallback (`{"name": "tool_name", "arguments": {...}}`)
    if found.is_empty() && response.contains("\"arguments\"") && response.contains("\"name\"") {
        for (pos, obj_slice) in extract_balanced_json_objects(response) {
            if let Some(parsed) = parse_repaired_tool_payload(obj_slice, obj_slice)
                && parsed
                    .name
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
                && parsed.arguments.is_object()
                && obj_slice.contains("\"arguments\"")
            {
                found.push((pos, parsed));
            }
        }
    }

    found.sort_by_key(|(pos, _)| *pos);
    found.into_iter().map(|(_, call)| call).collect()
}

// ============================================================================
// 2. Per-Turn Workspace Snapshots & Revert / Unrevert
// ============================================================================

/// Pre-edit file state captured before a turn modifies or creates a file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotFileEntry {
    pub path: String,
    /// `None` means the file did not exist before the turn (revert removes it).
    /// `Some(bytes)` stores exact original contents to restore on revert.
    pub prior_bytes: Option<Vec<u8>>,
}

/// Complete workspace + timeline snapshot anchored to a user turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnSnapshot {
    pub id: String,
    pub thread_id: String,
    pub label: String,
    pub created_at: DateTime<Utc>,
    /// Number of timeline entries right BEFORE the user turn was submitted.
    pub timeline_len: usize,
    pub files: Vec<SnapshotFileEntry>,
}

/// Stashed state created by `revert` so `unrevert` can restore both files and timeline entries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnrevertBundle {
    pub snapshot_id: String,
    pub label: String,
    pub post_files: Vec<SnapshotFileEntry>,
    pub removed_entries: Vec<crate::inbox::TimelineEntry>,
}

/// Summary returned after reverting or unreverting a turn snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RevertReport {
    pub snapshot_id: String,
    pub files_restored: usize,
    pub files_removed: usize,
    pub summary: String,
}

/// Shared mutable collector passed into tools during a turn so every file write/edit/delete
/// records its pre-mutation bytes once (first write wins).
#[derive(Debug, Clone, Default)]
pub struct TurnSnapshotCollector {
    inner: Arc<Mutex<BTreeMap<PathBuf, Option<Vec<u8>>>>>,
}

impl TurnSnapshotCollector {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Captures the original bytes of `path` on disk before the first mutation in this turn.
    pub fn record_pre_mutation(&self, path: &Path) {
        if let Ok(mut map) = self.inner.lock() {
            if map.contains_key(path) {
                return;
            }
            let prior = if path.is_file() {
                std::fs::read(path).ok()
            } else {
                None
            };
            map.insert(path.to_path_buf(), prior);
        }
    }

    #[must_use]
    pub fn into_entries(&self) -> Vec<SnapshotFileEntry> {
        let Ok(map) = self.inner.lock() else {
            return Vec::new();
        };
        map.iter()
            .map(|(p, b)| SnapshotFileEntry {
                path: p.display().to_string(),
                prior_bytes: b.clone(),
            })
            .collect()
    }
}

/// Applies a `TurnSnapshot` to disk, returning the pre-revert disk state for `unrevert`.
pub fn apply_snapshot_revert(
    snapshot: &TurnSnapshot,
) -> Result<(Vec<SnapshotFileEntry>, RevertReport), String> {
    let mut post_files = Vec::with_capacity(snapshot.files.len());
    let mut restored = 0usize;
    let mut removed = 0usize;

    for entry in &snapshot.files {
        let p = Path::new(&entry.path);
        let current = if p.is_file() {
            Some(std::fs::read(p).map_err(|e| format!("Failed reading {}: {e}", p.display()))?)
        } else {
            None
        };
        post_files.push(SnapshotFileEntry {
            path: entry.path.clone(),
            prior_bytes: current,
        });
    }

    for entry in &snapshot.files {
        let p = Path::new(&entry.path);
        match &entry.prior_bytes {
            Some(bytes) => {
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(p, bytes)
                    .map_err(|e| format!("Failed restoring {}: {e}", p.display()))?;
                restored += 1;
            }
            None => {
                if p.is_file() {
                    std::fs::remove_file(p)
                        .map_err(|e| format!("Failed removing {}: {e}", p.display()))?;
                    removed += 1;
                }
            }
        }
    }

    let summary = format!(
        "Reverted `{}` ({restored} file(s) restored, {removed} created file(s) removed).",
        snapshot.label
    );
    Ok((
        post_files,
        RevertReport {
            snapshot_id: snapshot.id.clone(),
            files_restored: restored,
            files_removed: removed,
            summary,
        },
    ))
}

/// Reapplies a previously reverted `UnrevertBundle` to disk.
pub fn apply_snapshot_unrevert(bundle: &UnrevertBundle) -> Result<RevertReport, String> {
    let mut restored = 0usize;
    let mut removed = 0usize;
    for entry in &bundle.post_files {
        let p = Path::new(&entry.path);
        match &entry.prior_bytes {
            Some(bytes) => {
                if let Some(parent) = p.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(p, bytes)
                    .map_err(|e| format!("Failed restoring {}: {e}", p.display()))?;
                restored += 1;
            }
            None => {
                if p.is_file() {
                    std::fs::remove_file(p)
                        .map_err(|e| format!("Failed removing {}: {e}", p.display()))?;
                    removed += 1;
                }
            }
        }
    }
    Ok(RevertReport {
        snapshot_id: bundle.snapshot_id.clone(),
        files_restored: restored,
        files_removed: removed,
        summary: format!(
            "Unreverted `{}` ({restored} file(s) re-applied, {removed} removed).",
            bundle.label
        ),
    })
}

// ============================================================================
// 3. Atomic Multi-File `apply_patch` Engine
// ============================================================================

#[derive(Debug, Clone)]
enum PatchOp {
    Add {
        path: String,
        content: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        hunks: Vec<PatchHunk>,
    },
}

#[derive(Debug, Clone)]
struct PatchHunk {
    old_lines: Vec<String>,
    new_lines: Vec<String>,
}

/// Parses OpenCode/Codex `*** Begin Patch` patches or standard unified diffs (`--- a/` / `+++ b/`).
fn parse_patch_ops(patch_text: &str) -> Result<Vec<PatchOp>, String> {
    let lines: Vec<&str> = patch_text.lines().collect();
    if lines.iter().any(|l| {
        l.trim_start().starts_with("*** Update File:")
            || l.trim_start().starts_with("*** Add File:")
            || l.trim_start().starts_with("*** Delete File:")
    }) {
        return parse_opencode_patch(&lines);
    }
    if lines.iter().any(|l| l.starts_with("--- ")) && lines.iter().any(|l| l.starts_with("+++ ")) {
        return parse_unified_diff(&lines);
    }
    Err(
        "Unrecognized patch format. Use `*** Begin Patch` (`*** Add File:` / `*** Update File:` / `*** Delete File:`) or standard `--- a/file` / `+++ b/file` unified diff."
            .to_owned(),
    )
}

fn parse_opencode_patch(lines: &[&str]) -> Result<Vec<PatchOp>, String> {
    let mut ops = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if let Some(path) = line.strip_prefix("*** Add File:") {
            let path = path.trim().to_owned();
            i += 1;
            let mut body = Vec::new();
            while i < lines.len() && !lines[i].starts_with("*** ") {
                if let Some(added) = lines[i].strip_prefix('+') {
                    body.push(added);
                } else {
                    body.push(lines[i]);
                }
                i += 1;
            }
            ops.push(PatchOp::Add {
                path,
                content: body.join("\n"),
            });
            continue;
        }
        if let Some(path) = line.strip_prefix("*** Delete File:") {
            ops.push(PatchOp::Delete {
                path: path.trim().to_owned(),
            });
            i += 1;
            continue;
        }
        if let Some(path) = line.strip_prefix("*** Update File:") {
            let path = path.trim().to_owned();
            i += 1;
            let mut move_to = None;
            if i < lines.len()
                && let Some(dest) = lines[i].strip_prefix("*** Move to:")
            {
                move_to = Some(dest.trim().to_owned());
                i += 1;
            }
            let mut hunks = Vec::new();
            let mut cur_old = Vec::new();
            let mut cur_new = Vec::new();
            while i < lines.len() && !lines[i].starts_with("*** ") {
                let l = lines[i];
                if l.starts_with("@@") {
                    if !cur_old.is_empty() || !cur_new.is_empty() {
                        hunks.push(PatchHunk {
                            old_lines: std::mem::take(&mut cur_old),
                            new_lines: std::mem::take(&mut cur_new),
                        });
                    }
                } else if let Some(rest) = l.strip_prefix('-') {
                    cur_old.push(rest.to_owned());
                } else if let Some(rest) = l.strip_prefix('+') {
                    cur_new.push(rest.to_owned());
                } else if let Some(rest) = l.strip_prefix(' ') {
                    cur_old.push(rest.to_owned());
                    cur_new.push(rest.to_owned());
                } else if l.is_empty() {
                    cur_old.push(String::new());
                    cur_new.push(String::new());
                }
                i += 1;
            }
            if !cur_old.is_empty() || !cur_new.is_empty() {
                hunks.push(PatchHunk {
                    old_lines: cur_old,
                    new_lines: cur_new,
                });
            }
            ops.push(PatchOp::Update {
                path,
                move_to,
                hunks,
            });
            continue;
        }
        i += 1;
    }
    if ops.is_empty() {
        return Err("Patch contained no file operations.".to_owned());
    }
    Ok(ops)
}

fn parse_unified_diff(lines: &[&str]) -> Result<Vec<PatchOp>, String> {
    let mut ops = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].starts_with("--- ") && i + 1 < lines.len() && lines[i + 1].starts_with("+++ ") {
            let old_p = lines[i][4..]
                .split('\t')
                .next()
                .unwrap_or("")
                .trim()
                .trim_start_matches("a/");
            let new_p = lines[i + 1][4..]
                .split('\t')
                .next()
                .unwrap_or("")
                .trim()
                .trim_start_matches("b/");
            i += 2;
            let mut hunks = Vec::new();
            let mut cur_old = Vec::new();
            let mut cur_new = Vec::new();
            while i < lines.len() && !lines[i].starts_with("--- ") {
                let l = lines[i];
                if l.starts_with("@@") {
                    if !cur_old.is_empty() || !cur_new.is_empty() {
                        hunks.push(PatchHunk {
                            old_lines: std::mem::take(&mut cur_old),
                            new_lines: std::mem::take(&mut cur_new),
                        });
                    }
                } else if let Some(rest) = l.strip_prefix('-') {
                    cur_old.push(rest.to_owned());
                } else if let Some(rest) = l.strip_prefix('+') {
                    cur_new.push(rest.to_owned());
                } else if let Some(rest) = l.strip_prefix(' ') {
                    cur_old.push(rest.to_owned());
                    cur_new.push(rest.to_owned());
                }
                i += 1;
            }
            if !cur_old.is_empty() || !cur_new.is_empty() {
                hunks.push(PatchHunk {
                    old_lines: cur_old,
                    new_lines: cur_new,
                });
            }
            if old_p == "/dev/null" {
                let content = hunks
                    .into_iter()
                    .flat_map(|h| h.new_lines)
                    .collect::<Vec<_>>()
                    .join("\n");
                ops.push(PatchOp::Add {
                    path: new_p.to_owned(),
                    content,
                });
            } else if new_p == "/dev/null" {
                ops.push(PatchOp::Delete {
                    path: old_p.to_owned(),
                });
            } else {
                ops.push(PatchOp::Update {
                    path: new_p.to_owned(),
                    move_to: (old_p != new_p && !old_p.is_empty()).then(|| new_p.to_owned()),
                    hunks,
                });
            }
            continue;
        }
        i += 1;
    }
    if ops.is_empty() {
        return Err("Unified diff contained no file headers.".to_owned());
    }
    Ok(ops)
}

fn apply_hunks_to_text(original: &str, hunks: &[PatchHunk], path: &str) -> Result<String, String> {
    let had_trailing_nl = original.ends_with('\n');
    let line_ending = if original.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let mut lines: Vec<String> = original.lines().map(ToOwned::to_owned).collect();

    for (idx, hunk) in hunks.iter().enumerate() {
        if hunk.old_lines.is_empty() {
            lines.extend(hunk.new_lines.iter().cloned());
            continue;
        }
        let needle_len = hunk.old_lines.len();
        let match_pos = if needle_len <= lines.len() {
            (0..=lines.len() - needle_len)
                .find(|&pos| {
                    lines[pos..pos + needle_len]
                        .iter()
                        .zip(&hunk.old_lines)
                        .all(|(a, b)| a == b)
                })
                .or_else(|| {
                    // Relaxed trailing-whitespace fallback
                    (0..=lines.len() - needle_len).find(|&pos| {
                        lines[pos..pos + needle_len]
                            .iter()
                            .zip(&hunk.old_lines)
                            .all(|(a, b)| a.trim_end() == b.trim_end())
                    })
                })
        } else {
            None
        };
        let Some(pos) = match_pos else {
            return Err(format!(
                "Patch hunk #{} failed to match in `{path}` (expected starting line: {:?}).",
                idx + 1,
                hunk.old_lines.first().map(String::as_str).unwrap_or("")
            ));
        };
        lines.splice(pos..pos + needle_len, hunk.new_lines.iter().cloned());
    }

    let mut out = lines.join(line_ending);
    if had_trailing_nl && !out.ends_with('\n') {
        out.push_str(line_ending);
    }
    Ok(out)
}

/// Validates and applies a multi-file patch atomically under the thread's sandbox,
/// blast-radius protections, snapshot collector, and optional auto-formatting.
pub fn apply_unified_patch(
    patch_text: &str,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    auto_format: bool,
) -> Result<String, String> {
    let ops = parse_patch_ops(patch_text)?;

    struct StagedWrite {
        src_path: Option<PathBuf>,
        dst_path: PathBuf,
        new_content: Option<String>,
        deleted_lines: u32,
        label: String,
    }

    // Phase 1: Validate every operation before touching disk (all-or-nothing!)
    let mut staged: Vec<StagedWrite> = Vec::with_capacity(ops.len());
    for op in ops {
        match op {
            PatchOp::Add { path, content } => {
                let dst = check_path_allowed(Path::new(&path), true, policy, workspace_root)?;
                check_write_blast_radius(&dst, content.len() as u64, 0, ctx)?;
                staged.push(StagedWrite {
                    src_path: None,
                    dst_path: dst,
                    new_content: Some(content),
                    deleted_lines: 0,
                    label: format!("A {path}"),
                });
            }
            PatchOp::Delete { path } => {
                if !ctx.blast_radius.allow_file_delete {
                    return Err(format!(
                        "BLAST RADIUS BLOCKED: Patch attempts to delete `{path}`, but `allow_file_delete` is disabled in Settings -> Safety & Limits."
                    ));
                }
                let dst = check_path_allowed(Path::new(&path), true, policy, workspace_root)?;
                let existing = std::fs::read_to_string(&dst).unwrap_or_default();
                let del_lines = existing.lines().count() as u32;
                check_write_blast_radius(&dst, 0, del_lines, ctx)?;
                staged.push(StagedWrite {
                    src_path: None,
                    dst_path: dst,
                    new_content: None,
                    deleted_lines: del_lines,
                    label: format!("D {path}"),
                });
            }
            PatchOp::Update {
                path,
                move_to,
                hunks,
            } => {
                let src = check_path_allowed(Path::new(&path), true, policy, workspace_root)?;
                let original = std::fs::read_to_string(&src)
                    .map_err(|e| format!("Failed reading `{}`: {e}", src.display()))?;
                let updated = apply_hunks_to_text(&original, &hunks, &path)?;
                let del_lines = original
                    .lines()
                    .count()
                    .saturating_sub(updated.lines().count()) as u32;
                let dst = if let Some(ref new_rel) = move_to {
                    check_path_allowed(Path::new(new_rel), true, policy, workspace_root)?
                } else {
                    src.clone()
                };
                check_write_blast_radius(&dst, updated.len() as u64, del_lines, ctx)?;
                staged.push(StagedWrite {
                    src_path: (dst != src).then_some(src),
                    dst_path: dst,
                    new_content: Some(updated),
                    deleted_lines: del_lines,
                    label: if let Some(m) = move_to {
                        format!("R {path} -> {m}")
                    } else {
                        format!("M {path}")
                    },
                });
            }
        }
    }

    // Phase 2: Commit staged writes + record pre-mutation snapshots + optional auto-format
    let mut summary_lines = Vec::new();
    for item in staged {
        if let Some(ref src) = item.src_path {
            ctx.snapshot_collector.record_pre_mutation(src);
        }
        ctx.snapshot_collector.record_pre_mutation(&item.dst_path);
        match item.new_content {
            Some(content) => {
                if let Some(parent) = item.dst_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                std::fs::write(&item.dst_path, &content)
                    .map_err(|e| format!("Failed writing {}: {e}", item.dst_path.display()))?;
                if let Some(src) = item.src_path
                    && src.is_file()
                {
                    let _ = std::fs::remove_file(&src);
                }
                let fmt_note = if auto_format {
                    auto_format_file(&item.dst_path)
                        .map(|f| format!(" [formatted: {f}]"))
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                summary_lines.push(format!(
                    "{} ({} bytes, -{} net lines){fmt_note}",
                    item.label,
                    content.len(),
                    item.deleted_lines
                ));
            }
            None => {
                if item.dst_path.is_file() {
                    std::fs::remove_file(&item.dst_path)
                        .map_err(|e| format!("Failed deleting {}: {e}", item.dst_path.display()))?;
                }
                summary_lines.push(item.label);
            }
        }
    }

    Ok(format!(
        "Applied patch to {} file(s):\n{}",
        summary_lines.len(),
        summary_lines.join("\n")
    ))
}

// ============================================================================
// 4. Hierarchical Instruction Auto-Discovery (`AGENTS.md`, `CLAUDE.md`, `.cursorrules`)
// ============================================================================

/// Discovers and merges instruction files (`AGENTS.md`, `CLAUDE.md`, `.cursorrules`,
/// `.sonic/instructions.md`) from user global paths and along the ancestor chain from
/// `workspace_root` down to `active_dir`.
#[must_use]
pub fn discover_directory_instructions(
    workspace_root: &Path,
    active_dir: &Path,
) -> Vec<(String, String)> {
    const CANDIDATE_NAMES: [&str; 4] = [
        "AGENTS.md",
        "CLAUDE.md",
        ".cursorrules",
        ".sonic/instructions.md",
    ];
    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut dirs_to_check: Vec<PathBuf> = Vec::new();

    if let Some(home) = dirs::home_dir() {
        dirs_to_check.push(home.join(".sonic"));
        dirs_to_check.push(home.join(".claude"));
    }

    let root_canon =
        std::fs::canonicalize(workspace_root).unwrap_or_else(|_| workspace_root.to_path_buf());
    let active_canon =
        std::fs::canonicalize(active_dir).unwrap_or_else(|_| active_dir.to_path_buf());

    if !root_canon.as_os_str().is_empty() && root_canon != Path::new(".") {
        dirs_to_check.push(root_canon.clone());
    }

    // Walk from active_dir up to workspace_root, then reverse so root instructions come first.
    let mut chain = Vec::new();
    let mut cur = active_canon.as_path();
    while cur.starts_with(&root_canon) && cur != root_canon {
        chain.push(cur.to_path_buf());
        match cur.parent() {
            Some(p) if p != cur => cur = p,
            _ => break,
        }
    }
    chain.reverse();
    dirs_to_check.extend(chain);

    let mut found = Vec::new();
    let mut total_chars = 0usize;
    const MAX_TOTAL_CHARS: usize = 12_000;

    for dir in dirs_to_check {
        for name in CANDIDATE_NAMES {
            let candidate = dir.join(name);
            if !candidate.is_file() {
                continue;
            }
            let canon = std::fs::canonicalize(&candidate).unwrap_or(candidate);
            if !seen.insert(canon.clone()) {
                continue;
            }
            if let Ok(content) = std::fs::read_to_string(&canon) {
                let trimmed = content.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let budget = MAX_TOTAL_CHARS.saturating_sub(total_chars);
                if budget < 200 {
                    break;
                }
                let clipped: String = trimmed.chars().take(budget.min(4000)).collect();
                total_chars += clipped.len();
                found.push((canon.display().to_string(), clipped));
            }
        }
    }

    found
}

// ============================================================================
// 5. Auto-Format-On-Edit Integration
// ============================================================================

/// Best-effort runs the appropriate local code formatter on `path` after an agent edit.
/// Returns `Some(formatter_name)` if formatting ran and succeeded.
pub fn auto_format_file(path: &Path) -> Option<&'static str> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let p_str = path.to_string_lossy().into_owned();
    let candidates: &[(&'static str, Vec<&str>)] = match ext.as_str() {
        "rs" => &[("rustfmt", vec!["--edition", "2024", &p_str])],
        "py" => &[("ruff", vec!["format", &p_str])],
        "go" => &[("gofmt", vec!["-w", &p_str])],
        "ts" | "tsx" | "js" | "jsx" | "json" | "css" => &[
            ("biome", vec!["format", "--write", &p_str]),
            ("prettier", vec!["--write", &p_str]),
        ],
        "c" | "cc" | "cpp" | "h" | "hpp" | "cu" => &[("clang-format", vec!["-i", &p_str])],
        _ => return None,
    };

    for (bin, args) in candidates {
        let mut cmd = std::process::Command::new(bin);
        cmd.args(args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        if let Ok(status) = cmd.status()
            && status.success()
        {
            return Some(bin);
        }
    }
    None
}

// ============================================================================
// 6. Session Todo Checklist, Interactive Question, Artifacts & Diff Comments
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    #[default]
    Pending,
    InProgress,
    Completed,
    Cancelled,
}

impl TodoStatus {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in progress",
            Self::Completed => "done",
            Self::Cancelled => "cancelled",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Pending => Self::InProgress,
            Self::InProgress => Self::Completed,
            Self::Completed => Self::Pending,
            Self::Cancelled => Self::Pending,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TodoPriority {
    High,
    #[default]
    Medium,
    Low,
}

/// A single structured task item tracked inside a session via `todo_write` / `todo_read`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    pub id: String,
    pub content: String,
    #[serde(default)]
    pub status: TodoStatus,
    #[serde(default)]
    pub priority: TodoPriority,
}

/// Option displayed inside an interactive `ask_user` question card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionOption {
    pub label: String,
    #[serde(default)]
    pub description: String,
}

/// Non-blocking structured question posed by the agent mid-turn (`ask_user` tool).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingQuestion {
    pub id: String,
    pub header: String,
    pub question: String,
    #[serde(default)]
    pub options: Vec<QuestionOption>,
    #[serde(default = "default_allow_freeform")]
    pub allow_freeform: bool,
}

const fn default_allow_freeform() -> bool {
    true
}

/// GitHub-style inline review comment anchored to a file & line in the Diff / Files view.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffLineComment {
    pub id: String,
    pub file: String,
    pub line: usize,
    pub body: String,
    pub created_at: DateTime<Utc>,
}

/// Kind of typed artifact generated by the agent or user inside a session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    #[default]
    Markdown,
    Code,
    Diagram,
    Json,
    Diff,
    Html,
}

impl ArtifactKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Markdown => "Markdown",
            Self::Code => "Code",
            Self::Diagram => "Mermaid",
            Self::Json => "JSON",
            Self::Diff => "Diff",
            Self::Html => "HTML",
        }
    }

    #[must_use]
    pub fn from_str_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "code" | "rust" | "ts" | "python" | "cpp" => Self::Code,
            "diagram" | "mermaid" => Self::Diagram,
            "json" | "data" => Self::Json,
            "diff" | "patch" => Self::Diff,
            "html" | "web" => Self::Html,
            _ => Self::Markdown,
        }
    }

    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Code => "txt",
            Self::Diagram => "mmd",
            Self::Json => "json",
            Self::Diff => "diff",
            Self::Html => "html",
        }
    }
}

/// Persistent session artifact stored locally under `~/.sonic/artifacts/<session_id>/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionArtifact {
    pub id: String,
    pub session_id: String,
    pub title: String,
    pub kind: ArtifactKind,
    pub path: String,
    pub size_bytes: u64,
    pub created_at: DateTime<Utc>,
    #[serde(default)]
    pub preview: String,
}

/// Writes a typed session artifact to `~/.sonic/artifacts/<session_id>/` and returns its descriptor.
pub fn save_session_artifact(
    session_id: &str,
    title: &str,
    kind: ArtifactKind,
    content: &str,
) -> Result<SessionArtifact, String> {
    let safe_session: String = session_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let dir = dirs::home_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(".sonic")
        .join("artifacts")
        .join(if safe_session.is_empty() {
            "default"
        } else {
            &safe_session
        });
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("Failed creating artifacts dir {}: {e}", dir.display()))?;

    let slug: String = title
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .take(40)
        .collect();
    let id = format!("art-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
    let fname = format!("{id}-{}.{}", slug.trim_matches('-'), kind.extension());
    let path = dir.join(fname);
    std::fs::write(&path, content)
        .map_err(|e| format!("Failed writing artifact {}: {e}", path.display()))?;

    let preview: String = content.chars().take(240).collect();
    Ok(SessionArtifact {
        id,
        session_id: session_id.to_owned(),
        title: title.to_owned(),
        kind,
        path: path.display().to_string(),
        size_bytes: content.len() as u64,
        created_at: Utc::now(),
        preview,
    })
}

/// Lists all persisted local artifacts for a session (or all sessions if `session_id` is empty).
#[must_use]
pub fn list_session_artifacts(session_id: &str) -> Vec<SessionArtifact> {
    let root = dirs::home_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(".sonic")
        .join("artifacts");
    let target_dir = if session_id.is_empty() {
        root
    } else {
        let safe: String = session_id
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        root.join(safe)
    };
    if !target_dir.exists() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for entry in walkdir::WalkDir::new(&target_dir)
        .max_depth(2)
        .into_iter()
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        let fname = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("artifact");
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("md")
            .to_ascii_lowercase();
        let kind = match ext.as_str() {
            "mmd" => ArtifactKind::Diagram,
            "json" => ArtifactKind::Json,
            "diff" | "patch" => ArtifactKind::Diff,
            "html" => ArtifactKind::Html,
            "txt" | "rs" | "ts" | "py" => ArtifactKind::Code,
            _ => ArtifactKind::Markdown,
        };
        let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let preview = std::fs::read_to_string(path)
            .map(|s| s.chars().take(200).collect())
            .unwrap_or_default();
        let parent_session = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("default")
            .to_owned();
        out.push(SessionArtifact {
            id: fname.split('-').take(2).collect::<Vec<_>>().join("-"),
            session_id: parent_session,
            title: fname.to_owned(),
            kind,
            path: path.display().to_string(),
            size_bytes,
            created_at: Utc::now(),
            preview,
        });
    }
    out
}

// ============================================================================
// 7. Async Background Job Manager (`background_run` / `<background-result>`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackgroundJobStatus {
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl BackgroundJobStatus {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackgroundJobInfo {
    pub id: String,
    pub thread_id: String,
    pub command: String,
    pub cwd: String,
    pub status: BackgroundJobStatus,
    pub started_at: DateTime<Utc>,
    pub exit_code: Option<i32>,
    pub output_tail: String,
}

impl BackgroundJobInfo {
    /// Formats the official OpenCode `<background-result>` XML envelope injected into the session.
    #[must_use]
    pub fn format_xml_envelope(&self) -> String {
        let code = self
            .exit_code
            .map(|c| c.to_string())
            .unwrap_or_else(|| "none".to_owned());
        format!(
            "<background-result job_id=\"{}\" status=\"{}\" exit_code=\"{}\" command=\"{}\">\n{}\n</background-result>",
            self.id,
            self.status.label(),
            code,
            self.command.replace('"', "'"),
            self.output_tail
        )
    }
}

struct ManagedBgJob {
    info: BackgroundJobInfo,
    cancel_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

/// Process-wide background job manager owned by `DaemonBridge`.
#[derive(Clone, Default)]
pub struct BackgroundJobManager {
    jobs: Arc<Mutex<BTreeMap<String, ManagedBgJob>>>,
}

impl BackgroundJobManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn spawn_command(
        &self,
        thread_id: String,
        command: String,
        cwd: PathBuf,
        on_done: impl FnOnce(BackgroundJobInfo) + Send + 'static,
    ) -> BackgroundJobInfo {
        let id = format!("bg-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]);
        let info = BackgroundJobInfo {
            id: id.clone(),
            thread_id,
            command: command.clone(),
            cwd: cwd.display().to_string(),
            status: BackgroundJobStatus::Running,
            started_at: Utc::now(),
            exit_code: None,
            output_tail: String::new(),
        };
        let (cancel_tx, mut cancel_rx) = tokio::sync::oneshot::channel::<()>();
        if let Ok(mut g) = self.jobs.lock() {
            g.insert(
                id.clone(),
                ManagedBgJob {
                    info: info.clone(),
                    cancel_tx: Some(cancel_tx),
                },
            );
        }

        let jobs_ref = self.jobs.clone();
        let job_id = id.clone();
        tokio::spawn(async move {
            #[cfg(windows)]
            let mut proc_cmd = {
                let mut c = tokio::process::Command::new("powershell");
                c.args(["-NoProfile", "-NonInteractive", "-Command", &command]);
                c.creation_flags(0x0800_0000);
                c
            };
            #[cfg(not(windows))]
            let mut proc_cmd = {
                let mut c = tokio::process::Command::new("sh");
                c.args(["-lc", &command]);
                c
            };

            if cwd.exists() {
                proc_cmd.current_dir(&cwd);
            }
            proc_cmd
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true);

            let (final_status, exit_code, output_tail) = match proc_cmd.spawn() {
                Ok(child) => {
                    let wait_fut = child.wait_with_output();
                    tokio::select! {
                        _ = &mut cancel_rx => {
                            (BackgroundJobStatus::Cancelled, None, "Cancelled by user/agent.".to_owned())
                        }
                        res = wait_fut => match res {
                            Ok(out) => {
                                let stdout = String::from_utf8_lossy(&out.stdout);
                                let stderr = String::from_utf8_lossy(&out.stderr);
                                let combined = if stderr.trim().is_empty() {
                                    stdout.into_owned()
                                } else if stdout.trim().is_empty() {
                                    stderr.into_owned()
                                } else {
                                    format!("{stdout}\n[stderr]\n{stderr}")
                                };
                                let clipped: String = combined.chars().take(6000).collect();
                                let st = if out.status.success() {
                                    BackgroundJobStatus::Completed
                                } else {
                                    BackgroundJobStatus::Failed
                                };
                                (st, out.status.code(), clipped)
                            }
                            Err(err) => (
                                BackgroundJobStatus::Failed,
                                None,
                                format!("Background process wait error: {err}"),
                            ),
                        }
                    }
                }
                Err(err) => (
                    BackgroundJobStatus::Failed,
                    None,
                    format!("Failed to spawn background command: {err}"),
                ),
            };

            let finished = {
                let mut g = jobs_ref.lock().ok();
                if let Some(ref mut map) = g
                    && let Some(entry) = map.get_mut(&job_id)
                {
                    entry.info.status = final_status;
                    entry.info.exit_code = exit_code;
                    entry.info.output_tail = output_tail;
                    entry.cancel_tx = None;
                    Some(entry.info.clone())
                } else {
                    None
                }
            };
            if let Some(done_info) = finished {
                on_done(done_info);
            }
        });

        info
    }

    #[must_use]
    pub fn list(&self) -> Vec<BackgroundJobInfo> {
        self.jobs
            .lock()
            .map(|g| g.values().map(|m| m.info.clone()).collect())
            .unwrap_or_default()
    }

    #[must_use]
    pub fn get(&self, id: &str) -> Option<BackgroundJobInfo> {
        self.jobs
            .lock()
            .ok()
            .and_then(|g| g.get(id).map(|m| m.info.clone()))
    }

    pub fn cancel(&self, id: &str) -> Result<String, String> {
        let mut g = self
            .jobs
            .lock()
            .map_err(|_| "BackgroundJobManager lock poisoned".to_owned())?;
        let Some(entry) = g.get_mut(id) else {
            return Err(format!("No background job `{id}` found."));
        };
        if let Some(tx) = entry.cancel_tx.take() {
            let _ = tx.send(());
            entry.info.status = BackgroundJobStatus::Cancelled;
            Ok(format!("Cancelled background job `{id}`."))
        } else {
            Ok(format!(
                "Background job `{id}` is already {}.",
                entry.info.status.label()
            ))
        }
    }
}

// ============================================================================
// 8. Sandboxed `codemode_exec` (Embedded Rhai + Optional Local Bun)
// ============================================================================

/// Executes a sandboxed Rhai (default, zero external deps, operation-capped) or Bun/JS
/// snippet inside the active workspace for data transforms, math, or structured scripting.
pub fn run_codemode_script(
    runtime: &str,
    code: &str,
    workspace_root: &Path,
) -> Result<String, String> {
    if code.trim().is_empty() {
        return Err("codemode_exec requires non-empty `code`.".to_owned());
    }
    let rt = runtime.trim().to_ascii_lowercase();
    if rt == "bun" || rt == "js" || rt == "ts" || rt == "typescript" || rt == "javascript" {
        let mut cmd = std::process::Command::new("bun");
        cmd.args(["-e", code]);
        if workspace_root.exists() {
            cmd.current_dir(workspace_root);
        }
        cmd.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let out = cmd.output().map_err(|e| {
            format!("Failed to invoke `bun` (use runtime=\"rhai\" for built-in execution): {e}")
        })?;
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.success() {
            let text = if stdout.trim().is_empty() && !stderr.trim().is_empty() {
                stderr.into_owned()
            } else {
                stdout.into_owned()
            };
            return Ok(text.chars().take(8000).collect());
        }
        return Err(format!(
            "Bun script failed ({}): {}",
            out.status,
            stderr.chars().take(4000).collect::<String>()
        ));
    }

    // Embedded Rhai sandboxed engine (operation cap = 500_000 ops, zero FS/network escape)
    let mut engine = rhai::Engine::new();
    engine.set_max_operations(500_000);
    engine.set_max_expr_depths(64, 64);
    engine.set_max_string_size(256 * 1024);
    engine.set_max_array_size(16_384);

    let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let logs_cb = logs.clone();
    engine.on_print(move |msg| {
        if let Ok(mut g) = logs_cb.lock()
            && g.len() < 512
        {
            g.push(msg.to_owned());
        }
    });

    let mut scope = rhai::Scope::new();
    scope.push("WORKSPACE", workspace_root.display().to_string());

    let result = engine
        .eval_with_scope::<rhai::Dynamic>(&mut scope, code)
        .map_err(|e| format!("Rhai script error: {e}"))?;

    let mut out = String::new();
    if let Ok(g) = logs.lock()
        && !g.is_empty()
    {
        out.push_str(&g.join("\n"));
        out.push('\n');
    }
    if !result.is_unit() {
        out.push_str(&format!("=> {result}"));
    }
    if out.trim().is_empty() {
        out.push_str("(script completed with no output)");
    }
    Ok(out.chars().take(8000).collect())
}

// ============================================================================
// 9. Local Sandboxed `web_search` Tool (Exa Free MCP + Brave + Bing + SearXNG)
// ============================================================================

/// Performs a ranked, unfiltered multi-engine web search (Exa Free MCP + Brave + Bing +
/// optional local SearXNG) subject to the thread's `ThreadNetworkPolicy`.
pub async fn run_sandboxed_web_search(
    query: &str,
    max_results: usize,
    policy: &ThreadSandboxPolicy,
    http: &reqwest::Client,
) -> Result<String, String> {
    crate::web_search::run_sandboxed_web_search(query, max_results, policy, http).await
}

// ============================================================================
// 10. SQLite WAL + FTS5 Live Session Search Index
// ============================================================================

/// Lightweight hit returned from the SQLite WAL + FTS5 session index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FtsSearchHit {
    pub thread_id: String,
    pub title: String,
    pub snippet: String,
}

/// SQLite WAL + FTS5 full-text search index over all local Sonic sessions and turns.
pub struct SessionFtsIndex {
    conn: Connection,
}

impl SessionFtsIndex {
    /// Opens or creates `~/.sonic/sessions_fts.db` in WAL mode with FTS5 enabled.
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let conn = Connection::open(path)
            .map_err(|e| format!("Failed opening SQLite FTS DB {}: {e}", path.display()))?;
        Self::init_conn(conn)
    }

    /// Creates an in-memory FTS5 index (used in headless unit tests).
    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("Failed opening in-memory SQLite FTS DB: {e}"))?;
        Self::init_conn(conn)
    }

    fn init_conn(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             CREATE VIRTUAL TABLE IF NOT EXISTS sessions_fts USING fts5(
                 thread_id UNINDEXED,
                 title,
                 project,
                 body,
                 tokenize = 'porter unicode61'
             );",
        )
        .map_err(|e| format!("Failed initializing FTS5 schema: {e}"))?;
        Ok(Self { conn })
    }

    /// Re-indexes all active threads in one fast transaction.
    pub fn sync_threads(&self, threads: &[InboxThread]) -> Result<(), String> {
        let tx = self
            .conn
            .unchecked_transaction()
            .map_err(|e| format!("FTS tx start failed: {e}"))?;
        tx.execute("DELETE FROM sessions_fts", [])
            .map_err(|e| format!("FTS clear failed: {e}"))?;
        {
            let mut stmt = tx
                .prepare(
                    "INSERT INTO sessions_fts (thread_id, title, project, body) VALUES (?1, ?2, ?3, ?4)",
                )
                .map_err(|e| format!("FTS prepare failed: {e}"))?;
            for thr in threads {
                let mut body = String::new();
                for entry in &thr.timeline {
                    if !entry.body.trim().is_empty() {
                        body.push_str(&entry.body);
                        body.push('\n');
                    }
                }
                stmt.execute(params![thr.id, thr.title, thr.project, body])
                    .map_err(|e| format!("FTS insert failed: {e}"))?;
            }
        }
        tx.commit().map_err(|e| format!("FTS commit failed: {e}"))
    }

    /// Executes a ranked FTS5 full-text search returning thread IDs + highlighted snippets.
    pub fn search(&self, query: &str, limit: usize) -> Vec<FtsSearchHit> {
        let tokens: Vec<String> = query
            .split_whitespace()
            .map(|t| {
                t.chars()
                    .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
                    .collect::<String>()
            })
            .filter(|t| !t.is_empty())
            .map(|t| format!("\"{t}\"*"))
            .collect();
        if tokens.is_empty() {
            return Vec::new();
        }
        let fts_query = tokens.join(" AND ");
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT thread_id, title, snippet(sessions_fts, 3, '[', ']', '...', 16)
             FROM sessions_fts
             WHERE sessions_fts MATCH ?1
             ORDER BY bm25(sessions_fts)
             LIMIT ?2",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map(params![fts_query, limit as i64], |row| {
            Ok(FtsSearchHit {
                thread_id: row.get(0)?,
                title: row.get(1)?,
                snippet: row.get::<_, Option<String>>(2)?.unwrap_or_default(),
            })
        }) else {
            return Vec::new();
        };
        rows.flatten().collect()
    }
}

// ============================================================================
// 11. Lossless Session Export / Import, Stats Dashboard, Automations & MCP Config
// ============================================================================

/// Lossless JSON session archive envelope (`sonic session export/import`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionArchive {
    pub version: u32,
    pub exported_at: DateTime<Utc>,
    pub thread: InboxThread,
}

pub fn export_thread_to_json(thread: &InboxThread) -> Result<String, String> {
    let archive = SessionArchive {
        version: 1,
        exported_at: Utc::now(),
        thread: thread.clone(),
    };
    serde_json::to_string_pretty(&archive).map_err(|e| format!("Session export failed: {e}"))
}

pub fn import_thread_from_json(raw: &str) -> Result<InboxThread, String> {
    if let Ok(archive) = serde_json::from_str::<SessionArchive>(raw) {
        return Ok(archive.thread);
    }
    serde_json::from_str::<InboxThread>(raw).map_err(|e| format!("Session import failed: {e}"))
}

/// Per-model usage breakdown surfaced in the Stats & Analytics dashboard (`CenterView::Stats`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelStatsRow {
    pub model: String,
    pub sessions: usize,
    pub total_tokens: u64,
    pub avg_tok_per_sec: f64,
}

/// Aggregate local usage & performance analytics computed from all Sonic sessions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SonicStatsReport {
    pub total_sessions: usize,
    pub total_user_turns: usize,
    pub total_assistant_turns: usize,
    pub total_tool_calls: usize,
    pub tool_success_pct: f64,
    pub total_tokens: u64,
    pub avg_tok_per_sec: f64,
    pub peak_tok_per_sec: f64,
    pub models: Vec<ModelStatsRow>,
}

#[must_use]
pub fn compute_sonic_stats(threads: &[InboxThread]) -> SonicStatsReport {
    let mut user_turns = 0usize;
    let mut assistant_turns = 0usize;
    let mut tool_total = 0usize;
    let mut tool_ok = 0usize;
    let mut total_tokens = 0u64;
    let mut speed_sum = 0.0f64;
    let mut speed_cnt = 0usize;
    let mut peak_speed = 0.0f64;
    let mut by_model: BTreeMap<String, (usize, u64, f64, usize)> = BTreeMap::new();

    for thr in threads {
        total_tokens = total_tokens.saturating_add(thr.tokens_used);
        let model_key = if thr.model.trim().is_empty() {
            "Unassigned".to_owned()
        } else {
            thr.model.clone()
        };
        let entry = by_model.entry(model_key).or_insert((0, 0, 0.0, 0));
        entry.0 += 1;
        entry.1 = entry.1.saturating_add(thr.tokens_used);

        for item in &thr.timeline {
            match &item.kind {
                TimelineEntryKind::UserPrompt => user_turns += 1,
                TimelineEntryKind::AssistantReply { tok_per_sec_tenths } => {
                    assistant_turns += 1;
                    if let Some(t) = tok_per_sec_tenths {
                        let tps = f64::from(*t) / 10.0;
                        if tps > 0.0 {
                            speed_sum += tps;
                            speed_cnt += 1;
                            if tps > peak_speed {
                                peak_speed = tps;
                            }
                            entry.2 += tps;
                            entry.3 += 1;
                        }
                    }
                }
                TimelineEntryKind::ToolCall { exit_ok, .. } => {
                    tool_total += 1;
                    if *exit_ok {
                        tool_ok += 1;
                    }
                }
                _ => {}
            }
        }
    }

    let mut models: Vec<ModelStatsRow> = by_model
        .into_iter()
        .map(
            |(model, (sessions, tokens, sp_sum, sp_cnt))| ModelStatsRow {
                model,
                sessions,
                total_tokens: tokens,
                avg_tok_per_sec: if sp_cnt > 0 {
                    sp_sum / sp_cnt as f64
                } else {
                    0.0
                },
            },
        )
        .collect();
    models.sort_by_key(|a| std::cmp::Reverse(a.total_tokens));

    SonicStatsReport {
        total_sessions: threads.len(),
        total_user_turns: user_turns,
        total_assistant_turns: assistant_turns,
        total_tool_calls: tool_total,
        tool_success_pct: if tool_total > 0 {
            (tool_ok as f64 / tool_total as f64) * 100.0
        } else {
            100.0
        },
        total_tokens,
        avg_tok_per_sec: if speed_cnt > 0 {
            speed_sum / speed_cnt as f64
        } else {
            0.0
        },
        peak_tok_per_sec: peak_speed,
        models,
    }
}

/// Configured local MCP server managed via UI (`Settings -> MCP`) and CLI (`sonic mcp`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub transport: String, // "http" | "stdio"
    pub endpoint_or_cmd: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default = "default_true_flag")]
    pub enabled: bool,
    #[serde(default)]
    pub last_status: String,
}

const fn default_true_flag() -> bool {
    true
}

/// Local scheduled or event-driven agent automation (`CenterView::Automations`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalAutomation {
    pub id: String,
    pub name: String,
    pub schedule: String, // e.g. "0 9 * * 1-5" or "on_git_commit"
    pub prompt: String,
    #[serde(default = "default_true_flag")]
    pub enabled: bool,
    #[serde(default)]
    pub last_run: Option<String>,
    #[serde(default)]
    pub last_result: Option<String>,
}

/// Remappable desktop keyboard shortcut entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeymapEntry {
    pub action: String,
    pub label: String,
    pub binding: String,
}

#[must_use]
pub fn default_keymap_entries() -> Vec<KeymapEntry> {
    vec![
        KeymapEntry {
            action: "command_palette".to_owned(),
            label: "Open Command Palette".to_owned(),
            binding: "Ctrl+K".to_owned(),
        },
        KeymapEntry {
            action: "new_session".to_owned(),
            label: "New Session".to_owned(),
            binding: "Ctrl+N".to_owned(),
        },
        KeymapEntry {
            action: "find_in_session".to_owned(),
            label: "Find in Session Transcript".to_owned(),
            binding: "Ctrl+F".to_owned(),
        },
        KeymapEntry {
            action: "toggle_sidebar".to_owned(),
            label: "Toggle Inbox Sidebar".to_owned(),
            binding: "Ctrl+B".to_owned(),
        },
        KeymapEntry {
            action: "toggle_drawer".to_owned(),
            label: "Toggle Inspector Drawer".to_owned(),
            binding: "Ctrl+\\".to_owned(),
        },
        KeymapEntry {
            action: "paste_image".to_owned(),
            label: "Paste Clipboard Image".to_owned(),
            binding: "Ctrl+Shift+V".to_owned(),
        },
        KeymapEntry {
            action: "toggle_split".to_owned(),
            label: "Toggle Split Pane".to_owned(),
            binding: "Ctrl+Shift+S".to_owned(),
        },
        KeymapEntry {
            action: "open_settings".to_owned(),
            label: "Open Settings".to_owned(),
            binding: "Ctrl+,".to_owned(),
        },
    ]
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inbox::ThreadDirectoryRule;

    #[test]
    fn repairs_malformed_json_and_parses_multiple_parallel_tool_calls() {
        let reply = r#"I'll check both files in parallel:
<tool_call>{"name": "read_file", "arguments": {"path": "src/main.rs",}}</tool_call>
<tool_call>{name: "grep_files", arguments: {"pattern": "TODO", "path": "."}</tool_call>"#;

        let calls = parse_all_tool_calls(reply);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments["path"], "src/main.rs");
        assert_eq!(calls[1].name, "grep_files");
        assert_eq!(calls[1].arguments["pattern"], "TODO");

        // Regression test: small local LLMs frequently open multiple `<tool_call>` tags and only
        // emit a single `</tool_call>` at the very end (or pack multiple JSON objects in one tag).
        let unclosed_multi = "thought\nI will execute the three necessary tools again, ensuring no extra commentary.<tool_call>{\"name\": \"media_inspect_metadata\", \"arguments\": {\"path\": \"D:\\\\images\\\\sample.jpeg\"}}\n<tool_call>{\"name\": \"reverse_image_search\", \"arguments\": {\"path\": \"D:\\\\images\\\\sample.jpeg\"}}\n<tool_call>{\"name\": \"find_similar_images\", \"arguments\": {\"path\": \"D:\\\\images\\\\sample.jpeg\"}}\n</tool_call>";
        let calls3 = parse_all_tool_calls(unclosed_multi);
        assert_eq!(
            calls3.len(),
            3,
            "Must parse all 3 unclosed parallel tool calls"
        );
        assert_eq!(calls3[0].name, "media_inspect_metadata");
        assert_eq!(calls3[1].name, "reverse_image_search");
        assert_eq!(calls3[2].name, "find_similar_images");
        assert_eq!(calls3[1].arguments["path"], r"D:\images\sample.jpeg");
    }

    #[test]
    fn apply_patch_and_snapshot_revert_unrevert_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("sonic-patch-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let existing = tmp.join("hello.txt");
        std::fs::write(&existing, "line 1\nline 2\nline 3\n").expect("write original");

        let policy = ThreadSandboxPolicy {
            allowed_dirs: vec![ThreadDirectoryRule {
                path: tmp.display().to_string(),
                writable: true,
            }],
            ..ThreadSandboxPolicy::default()
        };
        let ctx = ToolExecutionContext::default();

        let patch = "*** Begin Patch\n\
*** Update File: hello.txt\n\
@@\n\
 line 1\n\
-line 2\n\
+line TWO\n\
 line 3\n\
*** Add File: created.txt\n\
+brand new file\n\
*** End Patch\n";

        let res = apply_unified_patch(patch, &policy, &tmp, &ctx, false).expect("patch ok");
        assert!(res.contains("Applied patch to 2 file(s)"));
        assert_eq!(
            std::fs::read_to_string(&existing).unwrap(),
            "line 1\nline TWO\nline 3\n"
        );
        assert_eq!(
            std::fs::read_to_string(tmp.join("created.txt")).unwrap(),
            "brand new file"
        );

        let snap = TurnSnapshot {
            id: "snap-1".to_owned(),
            thread_id: "thr-1".to_owned(),
            label: "Edit hello & add created".to_owned(),
            created_at: Utc::now(),
            timeline_len: 1,
            files: ctx.snapshot_collector.into_entries(),
        };
        let (post_files, rev_rep) = apply_snapshot_revert(&snap).expect("revert ok");
        assert_eq!(rev_rep.files_restored, 1);
        assert_eq!(rev_rep.files_removed, 1);
        assert_eq!(
            std::fs::read_to_string(&existing).unwrap(),
            "line 1\nline 2\nline 3\n"
        );
        assert!(!tmp.join("created.txt").exists());

        let bundle = UnrevertBundle {
            snapshot_id: snap.id.clone(),
            label: snap.label.clone(),
            post_files,
            removed_entries: Vec::new(),
        };
        let unrev = apply_snapshot_unrevert(&bundle).expect("unrevert ok");
        assert_eq!(unrev.files_restored, 2);
        assert_eq!(
            std::fs::read_to_string(&existing).unwrap(),
            "line 1\nline TWO\nline 3\n"
        );
        assert!(tmp.join("created.txt").exists());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discovers_hierarchical_agents_md_and_claude_md() {
        let tmp = std::env::temp_dir().join(format!("sonic-inst-{}", uuid::Uuid::new_v4()));
        let sub = tmp.join("crates").join("sub");
        std::fs::create_dir_all(&sub).expect("create dirs");
        std::fs::write(tmp.join("AGENTS.md"), "Root agent rule").unwrap();
        std::fs::write(sub.join("CLAUDE.md"), "Subdir claude rule").unwrap();

        let found = discover_directory_instructions(&tmp, &sub);
        assert!(found.iter().any(|(_, c)| c.contains("Root agent rule")));
        assert!(found.iter().any(|(_, c)| c.contains("Subdir claude rule")));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn codemode_rhai_executes_safely_and_captures_output() {
        let out = run_codemode_script(
            "rhai",
            "let s = 0; for i in 1..=10 { s += i; } print(s); s * 2",
            Path::new("."),
        )
        .expect("rhai ok");
        assert!(out.contains("55"));
        assert!(out.contains("=> 110"));
    }

    #[test]
    fn sqlite_fts5_indexes_and_searches_threads_fast() {
        let idx = SessionFtsIndex::open_in_memory().expect("fts open");
        let mut inbox = crate::inbox::InboxState::empty(Path::new("."), Utc::now());
        let id = inbox.create_new_session(Some("sonic"), "gemma4");
        if let Some(thr) = inbox.threads.iter_mut().find(|t| t.id == id) {
            thr.title = "Fix CUDA kernel".to_owned();
            thr.timeline.push(crate::inbox::TimelineEntry {
                id: "e1".to_owned(),
                timestamp: "12:00".to_owned(),
                kind: TimelineEntryKind::UserPrompt,
                body: "Investigate multimodal chunked prefill overflow".to_owned(),
                collapsed: false,
                attachments: Vec::new(),
            });
        }
        idx.sync_threads(&inbox.threads).expect("sync");
        let hits = idx.search("multimodal prefill", 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].thread_id, id);
    }
}
