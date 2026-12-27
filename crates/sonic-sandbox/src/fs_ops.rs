use std::path::{Path, PathBuf};

use globset::Glob;
use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::error::SandboxError;
use crate::policy::SandboxPolicy;

/// Result of a path-jailed `read_file` call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadFileResult {
    pub path: PathBuf,
    pub content: String,
    pub start_line: usize,
    pub end_line: usize,
    pub total_lines: usize,
    pub truncated: bool,
}

/// Result of a path-jailed `write_file` call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WriteFileResult {
    pub path: PathBuf,
    pub bytes_written: usize,
    pub created: bool,
}

/// Result of an exact-patch `edit_file` call with unified diff output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditFileResult {
    pub path: PathBuf,
    pub replacements: usize,
    pub unified_diff: String,
}

/// Directory entry metadata returned by `list_dir`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirEntryInfo {
    pub path: PathBuf,
    pub name: String,
    pub is_dir: bool,
    pub size_bytes: u64,
}

/// Single regex match returned by `grep_search`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrepMatch {
    pub path: PathBuf,
    pub line_number: usize,
    pub line_text: String,
}

/// Reads a UTF-8 text file with optional 1-indexed inclusive `[start_line, end_line]` range.
pub fn read_file(
    policy: &SandboxPolicy,
    path: impl AsRef<Path>,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<ReadFileResult, SandboxError> {
    let resolved = policy.resolve_and_check_path(path)?;
    let bytes = std::fs::read(&resolved)?;
    let max_bytes = policy.limits().max_file_read_bytes;
    let truncated = bytes.len() > max_bytes;
    let slice = if truncated {
        &bytes[..max_bytes]
    } else {
        &bytes[..]
    };
    let text = String::from_utf8_lossy(slice);
    let lines: Vec<&str> = text.lines().collect();
    let total_lines = lines.len();

    let start = start_line.unwrap_or(1).max(1);
    let end = end_line.unwrap_or(total_lines.max(1)).min(total_lines);

    let selected = if total_lines == 0 || start > total_lines {
        String::new()
    } else {
        lines[(start - 1)..end].join("\n")
    };

    Ok(ReadFileResult {
        path: resolved,
        content: selected,
        start_line: start,
        end_line: end,
        total_lines,
        truncated,
    })
}

/// Atomically writes `content` to a path-jailed file.
pub fn write_file(
    policy: &SandboxPolicy,
    path: impl AsRef<Path>,
    content: &str,
    create_dirs: bool,
) -> Result<WriteFileResult, SandboxError> {
    let resolved = policy.resolve_and_check_path(path)?;
    let created = !resolved.exists();

    if create_dirs && let Some(parent) = resolved.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let tmp_path = resolved.with_extension(format!(
        "sonic_tmp_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::write(&tmp_path, content.as_bytes())?;
    if let Err(err) = std::fs::rename(&tmp_path, &resolved) {
        let _ = std::fs::remove_file(&tmp_path);
        // Fallback for cross-device / Windows replace edge cases.
        std::fs::write(&resolved, content.as_bytes()).map_err(|_| SandboxError::Io(err))?;
    }

    Ok(WriteFileResult {
        path: resolved,
        bytes_written: content.len(),
        created,
    })
}

/// Performs an exact string patch on a path-jailed file and returns a unified diff.
pub fn edit_file(
    policy: &SandboxPolicy,
    path: impl AsRef<Path>,
    old_text: &str,
    new_text: &str,
    replace_all: bool,
) -> Result<EditFileResult, SandboxError> {
    if old_text.is_empty() {
        return Err(SandboxError::EditFailed(
            "old_text must not be empty".to_owned(),
        ));
    }

    let resolved = policy.resolve_and_check_path(path)?;
    let original = std::fs::read_to_string(&resolved)?;

    let match_count = original.matches(old_text).count();
    if match_count == 0 {
        return Err(SandboxError::EditFailed(format!(
            "target text not found in {}",
            resolved.display()
        )));
    }
    if !replace_all && match_count > 1 {
        return Err(SandboxError::EditFailed(format!(
            "target text matched {match_count} times in {}; provide more context or set replace_all=true",
            resolved.display()
        )));
    }

    let (updated, replacements) = if replace_all {
        (original.replace(old_text, new_text), match_count)
    } else {
        (original.replacen(old_text, new_text, 1), 1)
    };

    let unified_diff = compute_unified_diff(&resolved, &original, &updated);
    let _ = write_file(policy, &resolved, &updated, false)?;

    Ok(EditFileResult {
        path: resolved,
        replacements,
        unified_diff,
    })
}

/// Deletes a path-jailed file.
pub fn delete_file(
    policy: &SandboxPolicy,
    path: impl AsRef<Path>,
) -> Result<PathBuf, SandboxError> {
    let resolved = policy.resolve_and_check_path(path)?;
    std::fs::remove_file(&resolved)?;
    Ok(resolved)
}

/// Lists entries inside a path-jailed directory up to `max_depth` (default 1).
pub fn list_dir(
    policy: &SandboxPolicy,
    path: impl AsRef<Path>,
    max_depth: Option<usize>,
) -> Result<Vec<DirEntryInfo>, SandboxError> {
    let resolved = policy.resolve_and_check_path(path)?;
    let depth = max_depth.unwrap_or(1).max(1);
    let mut entries = Vec::new();

    for entry in WalkDir::new(&resolved)
        .min_depth(1)
        .max_depth(depth)
        .sort_by_file_name()
        .into_iter()
        .filter_map(Result::ok)
    {
        let entry_path = entry.path();
        let allowed = if entry.path_is_symlink() {
            policy.resolve_and_check_path(entry_path).is_ok()
        } else {
            policy.check_canonical_path(entry_path).is_ok()
        };
        if !allowed {
            continue;
        }
        let meta = entry.metadata().ok();
        entries.push(DirEntryInfo {
            path: entry_path.to_path_buf(),
            name: entry.file_name().to_string_lossy().into_owned(),
            is_dir: entry.file_type().is_dir(),
            size_bytes: meta.map(|m| m.len()).unwrap_or(0),
        });
    }

    Ok(entries)
}

/// Finds path-jailed files matching a glob pattern under `base_dir` (defaults to workspace root).
pub fn glob_files(
    policy: &SandboxPolicy,
    pattern: &str,
    base_dir: Option<&Path>,
    max_results: usize,
) -> Result<Vec<PathBuf>, SandboxError> {
    let base = match base_dir {
        Some(dir) => policy.resolve_and_check_path(dir)?,
        None => policy.workspace_root().to_path_buf(),
    };
    let matcher = Glob::new(pattern)?.compile_matcher();
    let mut results = Vec::new();

    for entry in WalkDir::new(&base)
        .into_iter()
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target")
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let resolved = if entry.path_is_symlink() {
            let Ok(r) = policy.resolve_and_check_path(entry.path()) else {
                continue;
            };
            r
        } else {
            if policy.check_canonical_path(entry.path()).is_err() {
                continue;
            }
            entry.path().to_path_buf()
        };
        let rel = resolved.strip_prefix(&base).unwrap_or(&resolved);
        if matcher.is_match(rel) {
            results.push(resolved);
            if results.len() >= max_results {
                break;
            }
        } else {
            let rel_posix = rel.to_string_lossy().replace('\\', "/");
            if matcher.is_match(rel_posix.as_str()) {
                results.push(resolved);
                if results.len() >= max_results {
                    break;
                }
            }
        }
    }

    Ok(results)
}

/// Regex content search across path-jailed text files.
pub fn grep_search(
    policy: &SandboxPolicy,
    query: &str,
    base_dir: Option<&Path>,
    glob_filter: Option<&str>,
    case_insensitive: bool,
    max_results: usize,
) -> Result<Vec<GrepMatch>, SandboxError> {
    if max_results == 0 {
        return Ok(Vec::new());
    }
    let base = match base_dir {
        Some(dir) => policy.resolve_and_check_path(dir)?,
        None => policy.workspace_root().to_path_buf(),
    };

    let regex = RegexBuilder::new(query)
        .case_insensitive(case_insensitive)
        .build()?;
    let glob_matcher = match glob_filter {
        Some(pat) => Some(Glob::new(pat)?.compile_matcher()),
        None => None,
    };

    let max_file_bytes = policy.limits().max_file_read_bytes;
    let mut candidate_files: Vec<PathBuf> = Vec::new();

    for entry in WalkDir::new(&base)
        .into_iter()
        .filter_entry(|e| e.file_name() != ".git" && e.file_name() != "target")
        .filter_map(Result::ok)
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let resolved = if entry.path_is_symlink() {
            let Ok(r) = policy.resolve_and_check_path(entry.path()) else {
                continue;
            };
            r
        } else {
            if policy.check_canonical_path(entry.path()).is_err() {
                continue;
            }
            entry.path().to_path_buf()
        };
        if let Some(ref gm) = glob_matcher {
            let rel = resolved.strip_prefix(&base).unwrap_or(&resolved);
            let matched = gm.is_match(rel)
                || resolved
                    .file_name()
                    .is_some_and(|name| gm.is_match(Path::new(name)));
            if !matched {
                continue;
            }
        }
        candidate_files.push(resolved);
    }

    let scan_single = |path: &PathBuf, cap: usize| -> Vec<GrepMatch> {
        let Ok(bytes) = std::fs::read(path) else {
            return Vec::new();
        };
        if bytes.len() > max_file_bytes || bytes.contains(&0) {
            return Vec::new();
        };
        let Ok(text) = std::str::from_utf8(&bytes) else {
            return Vec::new();
        };
        let mut local = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            if regex.is_match(line) {
                local.push(GrepMatch {
                    path: path.clone(),
                    line_number: idx + 1,
                    line_text: line.to_owned(),
                });
                if local.len() >= cap {
                    break;
                }
            }
        }
        local
    };

    if candidate_files.len() < 16 {
        let mut matches = Vec::new();
        for path in &candidate_files {
            let rem = max_results.saturating_sub(matches.len());
            if rem == 0 {
                break;
            }
            matches.extend(scan_single(path, rem));
        }
        return Ok(matches);
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4)
        .min(candidate_files.len());
    let chunk_size = candidate_files.len().div_ceil(workers);
    let found_total = std::sync::atomic::AtomicUsize::new(0);

    let chunk_results: Vec<Vec<GrepMatch>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for chunk in candidate_files.chunks(chunk_size) {
            let found_ref = &found_total;
            let scan_ref = &scan_single;
            handles.push(scope.spawn(move || {
                let mut out = Vec::new();
                for path in chunk {
                    if found_ref.load(std::sync::atomic::Ordering::Relaxed) >= max_results {
                        break;
                    }
                    let hits = scan_ref(path, max_results);
                    if !hits.is_empty() {
                        found_ref.fetch_add(hits.len(), std::sync::atomic::Ordering::Relaxed);
                        out.extend(hits);
                    }
                }
                out
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });

    let mut matches = Vec::with_capacity(max_results.min(64));
    for part in chunk_results {
        for item in part {
            matches.push(item);
            if matches.len() >= max_results {
                return Ok(matches);
            }
        }
    }

    Ok(matches)
}

/// Produces a compact unified diff between `old_text` and `new_text`.
#[must_use]
pub fn compute_unified_diff(path: &Path, old_text: &str, new_text: &str) -> String {
    let old_lines: Vec<&str> = old_text.lines().collect();
    let new_lines: Vec<&str> = new_text.lines().collect();

    let mut prefix = 0usize;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0usize;
    while suffix + prefix < old_lines.len()
        && suffix + prefix < new_lines.len()
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let old_change_end = old_lines.len() - suffix;
    let new_change_end = new_lines.len() - suffix;
    if prefix == old_change_end && prefix == new_change_end {
        return String::new();
    }

    let ctx_start = prefix.saturating_sub(3);
    let old_ctx_end = (old_change_end + 3).min(old_lines.len());
    let new_ctx_end = (new_change_end + 3).min(new_lines.len());

    let mut out = format!(
        "--- a/{}\n+++ b/{}\n@@ -{},{} +{},{} @@\n",
        path.display(),
        path.display(),
        ctx_start + 1,
        old_ctx_end - ctx_start,
        ctx_start + 1,
        new_ctx_end - ctx_start,
    );

    for line in &old_lines[ctx_start..prefix] {
        out.push(' ');
        out.push_str(line);
        out.push('\n');
    }
    for line in &old_lines[prefix..old_change_end] {
        out.push('-');
        out.push_str(line);
        out.push('\n');
    }
    for line in &new_lines[prefix..new_change_end] {
        out.push('+');
        out.push_str(line);
        out.push('\n');
    }
    for line in &old_lines[old_change_end..old_ctx_end] {
        out.push(' ');
        out.push_str(line);
        out.push('\n');
    }

    out
}
