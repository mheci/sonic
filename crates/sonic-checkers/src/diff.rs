//! Unified diff preview builder for non-destructive fix-all previews.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Preview of edits a fixer/formatter would apply to a single file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDiffPreview {
    /// Target file path.
    pub file: PathBuf,
    /// Checker/formatter that produced the changes.
    pub checker: String,
    /// Number of added lines.
    pub lines_added: usize,
    /// Number of removed lines.
    pub lines_removed: usize,
    /// Unified diff text (`--- a/...`, `+++ b/...`, hunks).
    pub unified_diff: String,
}

/// Computes a clean unified diff preview between `original` and `modified`.
///
/// Returns `None` if `original == modified`.
#[must_use]
pub fn build_unified_diff(
    file: PathBuf,
    checker: impl Into<String>,
    original: &str,
    modified: &str,
) -> Option<FileDiffPreview> {
    if original == modified {
        return None;
    }

    let orig_lines: Vec<&str> = original.lines().collect();
    let mod_lines: Vec<&str> = modified.lines().collect();

    // Compute longest common prefix and suffix for compact single-hunk diff previews.
    let prefix = orig_lines
        .iter()
        .zip(mod_lines.iter())
        .take_while(|(a, b)| a == b)
        .count();

    let orig_rem = orig_lines.len() - prefix;
    let mod_rem = mod_lines.len() - prefix;
    let suffix = orig_lines[prefix..]
        .iter()
        .rev()
        .zip(mod_lines[prefix..].iter().rev())
        .take(orig_rem.min(mod_rem))
        .take_while(|(a, b)| a == b)
        .count();

    let orig_end = orig_lines.len() - suffix;
    let mod_end = mod_lines.len() - suffix;

    let ctx_before = prefix.saturating_sub(2);
    let ctx_after_orig = (orig_end + 2).min(orig_lines.len());
    let ctx_after_mod = (mod_end + 2).min(mod_lines.len());

    let display_path = file.to_string_lossy().replace('\\', "/");
    let mut diff = format!(
        "--- a/{display_path}\n+++ b/{display_path}\n@@ -{},{} +{},{} @@\n",
        ctx_before + 1,
        ctx_after_orig - ctx_before,
        ctx_before + 1,
        ctx_after_mod - ctx_before
    );

    for line in &orig_lines[ctx_before..prefix] {
        diff.push(' ');
        diff.push_str(line);
        diff.push('\n');
    }

    let mut lines_removed = 0usize;
    for line in &orig_lines[prefix..orig_end] {
        diff.push('-');
        diff.push_str(line);
        diff.push('\n');
        lines_removed += 1;
    }

    let mut lines_added = 0usize;
    for line in &mod_lines[prefix..mod_end] {
        diff.push('+');
        diff.push_str(line);
        diff.push('\n');
        lines_added += 1;
    }

    for line in &orig_lines[orig_end..ctx_after_orig] {
        diff.push(' ');
        diff.push_str(line);
        diff.push('\n');
    }

    Some(FileDiffPreview {
        file,
        checker: checker.into(),
        lines_added,
        lines_removed,
        unified_diff: diff,
    })
}
