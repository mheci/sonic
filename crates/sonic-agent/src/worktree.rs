use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::AgentError;

/// Metadata describing an active git worktree session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorktreeInfo {
    pub id: String,
    pub path: PathBuf,
    pub branch: String,
    pub head_commit: String,
    pub base_branch: Option<String>,
    pub is_dirty: bool,
    pub created_at: DateTime<Utc>,
}

/// Kind of line inside a unified diff hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffLineKind {
    Context,
    Added,
    Removed,
}

/// Single line inside a diff hunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub old_line_no: Option<usize>,
    pub new_line_no: Option<usize>,
    pub content: String,
}

/// Paired row for side-by-side split diff rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SplitDiffRow {
    pub old_line_no: Option<usize>,
    pub old_text: Option<String>,
    pub new_line_no: Option<usize>,
    pub new_text: Option<String>,
    pub kind: DiffLineKind,
}

/// Single unified diff hunk with both linear and paired split rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
    pub header: String,
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub lines: Vec<DiffLine>,
    pub split_rows: Vec<SplitDiffRow>,
}

/// Change status of a file in a worktree diff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeKind {
    Added,
    Modified,
    Deleted,
    Renamed,
    Untracked,
}

/// Rich per-file diff containing unified hunks and split-view rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDiff {
    pub old_path: Option<String>,
    pub new_path: String,
    pub status: FileChangeKind,
    pub additions: usize,
    pub deletions: usize,
    pub hunks: Vec<DiffHunk>,
}

/// Result of merging or rebasing a worktree branch back into a target branch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeReport {
    pub source_branch: String,
    pub target_branch: String,
    pub rebased: bool,
    pub merge_commit: String,
    pub summary: String,
}

/// Manages isolated `.worktrees/sonic-<id>` git worktree sessions for local agent runs.
#[derive(Debug, Clone)]
pub struct WorktreeManager {
    repo_root: PathBuf,
}

impl WorktreeManager {
    /// Creates a manager bound to `repo_root`.
    pub fn new(repo_root: impl AsRef<Path>) -> Result<Self, AgentError> {
        let canonical = strip_verbatim_prefix(std::fs::canonicalize(repo_root.as_ref())?);
        Ok(Self {
            repo_root: canonical,
        })
    }

    #[must_use]
    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    /// Creates an isolated worktree under `.worktrees/sonic-<id>` on a descriptive branch.
    pub fn create_worktree(
        &self,
        name_hint: &str,
        base_ref: Option<&str>,
    ) -> Result<WorktreeInfo, AgentError> {
        self.ensure_worktrees_excluded()?;

        let short_id = Uuid::new_v4().simple().to_string()[..8].to_owned();
        let slug = sanitize_branch_slug(name_hint);
        let id = if slug.is_empty() {
            format!("sonic-{short_id}")
        } else {
            format!("sonic-{slug}-{short_id}")
        };
        let branch = if slug.is_empty() {
            format!("sonic/{short_id}")
        } else {
            format!("sonic/{slug}-{short_id}")
        };

        let base_branch = match base_ref {
            Some(b) => b.to_owned(),
            None => self.current_branch(&self.repo_root)?,
        };

        let worktrees_dir = self.repo_root.join(".worktrees");
        std::fs::create_dir_all(&worktrees_dir)?;
        let wt_path = worktrees_dir.join(&id);
        let wt_path_str = wt_path.to_string_lossy().into_owned();

        run_git(
            &self.repo_root,
            &["worktree", "add", "-b", &branch, &wt_path_str, &base_branch],
        )?;

        let head_commit = run_git(&wt_path, &["rev-parse", "HEAD"])?.trim().to_owned();
        let canonical_wt =
            strip_verbatim_prefix(std::fs::canonicalize(&wt_path).unwrap_or(wt_path));

        Ok(WorktreeInfo {
            id,
            path: canonical_wt,
            branch,
            head_commit,
            base_branch: Some(base_branch),
            is_dirty: false,
            created_at: Utc::now(),
        })
    }

    /// Lists all active git worktrees parsed from `git worktree list --porcelain`.
    pub fn list_worktrees(&self) -> Result<Vec<WorktreeInfo>, AgentError> {
        let output = run_git(&self.repo_root, &["worktree", "list", "--porcelain"])?;
        let mut results = Vec::new();
        let mut cur_path: Option<PathBuf> = None;
        let mut cur_head = String::new();
        let mut cur_branch = String::new();

        for line in output.lines().chain(std::iter::once("")) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                if let Some(path) = cur_path.take() {
                    let id = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "root".to_owned());
                    let is_dirty = self.is_worktree_dirty(&path).unwrap_or(false);
                    results.push(WorktreeInfo {
                        id,
                        path,
                        branch: std::mem::take(&mut cur_branch),
                        head_commit: std::mem::take(&mut cur_head),
                        base_branch: None,
                        is_dirty,
                        created_at: Utc::now(),
                    });
                }
                continue;
            }
            if let Some(p) = trimmed.strip_prefix("worktree ") {
                cur_path = Some(PathBuf::from(p));
            } else if let Some(h) = trimmed.strip_prefix("HEAD ") {
                cur_head = h.to_owned();
            } else if let Some(b) = trimmed.strip_prefix("branch refs/heads/") {
                cur_branch = b.to_owned();
            } else if trimmed == "detached" {
                cur_branch = "HEAD (detached)".to_owned();
            }
        }

        Ok(results)
    }

    /// Computes rich per-file split diffs (tracked changes + untracked new files) inside `worktree_path`.
    pub fn compute_diff(
        &self,
        worktree_path: impl AsRef<Path>,
        base_ref: Option<&str>,
    ) -> Result<Vec<FileDiff>, AgentError> {
        let wt = worktree_path.as_ref();
        let diff_raw = match base_ref {
            Some(base) => run_git(wt, &["diff", "--unified=3", base])?,
            None => run_git(wt, &["diff", "--unified=3", "HEAD"])?,
        };

        let mut diffs = parse_unified_git_diff(&diff_raw);

        // Also include untracked files so the UI shows newly created files in split diff view.
        let untracked_raw = run_git(wt, &["ls-files", "--others", "--exclude-standard"])?;
        for rel in untracked_raw
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let full = wt.join(rel);
            let Ok(content) = std::fs::read_to_string(&full) else {
                continue;
            };
            let lines: Vec<DiffLine> = content
                .lines()
                .enumerate()
                .map(|(i, text)| DiffLine {
                    kind: DiffLineKind::Added,
                    old_line_no: None,
                    new_line_no: Some(i + 1),
                    content: text.to_owned(),
                })
                .collect();
            let additions = lines.len();
            let split_rows = build_split_rows(&lines);
            diffs.push(FileDiff {
                old_path: None,
                new_path: rel.to_owned(),
                status: FileChangeKind::Untracked,
                additions,
                deletions: 0,
                hunks: vec![DiffHunk {
                    header: format!("@@ -0,0 +1,{additions} @@"),
                    old_start: 0,
                    old_count: 0,
                    new_start: 1,
                    new_count: additions,
                    lines,
                    split_rows,
                }],
            });
        }

        Ok(diffs)
    }

    /// Stages specified paths (or all changes if `paths` is `None`) and commits them.
    pub fn stage_and_commit(
        &self,
        worktree_path: impl AsRef<Path>,
        paths: Option<&[String]>,
        message: &str,
    ) -> Result<String, AgentError> {
        let wt = worktree_path.as_ref();
        match paths {
            Some(list) if !list.is_empty() => {
                let mut args = vec!["add", "--"];
                for item in list {
                    args.push(item.as_str());
                }
                run_git(wt, &args)?;
            }
            _ => {
                run_git(wt, &["add", "-A"])?;
            }
        }

        run_git(wt, &["commit", "-m", message])?;
        let sha = run_git(wt, &["rev-parse", "HEAD"])?.trim().to_owned();
        Ok(sha)
    }

    /// Optionally rebases `source_branch` onto `target_branch` and merges it into `target_branch`.
    pub fn merge_into_target(
        &self,
        worktree_path: impl AsRef<Path>,
        source_branch: &str,
        target_branch: &str,
        rebase_first: bool,
    ) -> Result<MergeReport, AgentError> {
        let wt = worktree_path.as_ref();
        if rebase_first {
            run_git(wt, &["rebase", target_branch])?;
        }

        let prev_branch = self.current_branch(&self.repo_root)?;
        if prev_branch != target_branch {
            run_git(&self.repo_root, &["checkout", target_branch])?;
        }

        let summary = run_git(
            &self.repo_root,
            &[
                "merge",
                "--no-ff",
                source_branch,
                "-m",
                &format!("Merge {source_branch} into {target_branch}"),
            ],
        )?;
        let merge_commit = run_git(&self.repo_root, &["rev-parse", "HEAD"])?
            .trim()
            .to_owned();

        Ok(MergeReport {
            source_branch: source_branch.to_owned(),
            target_branch: target_branch.to_owned(),
            rebased: rebase_first,
            merge_commit,
            summary: summary.trim().to_owned(),
        })
    }

    /// Safely removes a worktree and optionally deletes its local branch.
    pub fn remove_worktree(
        &self,
        worktree_path: impl AsRef<Path>,
        branch_to_delete: Option<&str>,
        force: bool,
    ) -> Result<(), AgentError> {
        let clean_path = strip_verbatim_prefix(worktree_path.as_ref().to_path_buf());
        let path_str = clean_path.to_string_lossy().into_owned();
        let mut args = vec!["worktree", "remove"];
        if force {
            args.push("--force");
        }
        args.push(&path_str);
        run_git(&self.repo_root, &args)?;
        let _ = run_git(&self.repo_root, &["worktree", "prune"]);

        if let Some(branch) = branch_to_delete {
            let delete_flag = if force { "-D" } else { "-d" };
            let _ = run_git(&self.repo_root, &["branch", delete_flag, branch]);
        }

        Ok(())
    }

    fn current_branch(&self, dir: &Path) -> Result<String, AgentError> {
        let out = run_git(dir, &["rev-parse", "--abbrev-ref", "HEAD"])?;
        let trimmed = out.trim();
        if trimmed == "HEAD" || trimmed.is_empty() {
            Ok(run_git(dir, &["rev-parse", "HEAD"])?.trim().to_owned())
        } else {
            Ok(trimmed.to_owned())
        }
    }

    fn is_worktree_dirty(&self, dir: &Path) -> Result<bool, AgentError> {
        let out = run_git(dir, &["status", "--porcelain"])?;
        Ok(!out.trim().is_empty())
    }

    fn ensure_worktrees_excluded(&self) -> Result<(), AgentError> {
        let common_dir = run_git(&self.repo_root, &["rev-parse", "--git-common-dir"])?;
        let git_dir_path = PathBuf::from(common_dir.trim());
        let resolved_git_dir = if git_dir_path.is_absolute() {
            git_dir_path
        } else {
            self.repo_root.join(git_dir_path)
        };
        let exclude_path = resolved_git_dir.join("info").join("exclude");
        if let Some(parent) = exclude_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let existing = std::fs::read_to_string(&exclude_path).unwrap_or_default();
        if !existing.lines().any(|l| l.trim() == ".worktrees/") {
            let mut updated = existing;
            if !updated.is_empty() && !updated.ends_with('\n') {
                updated.push('\n');
            }
            updated.push_str(".worktrees/\n");
            std::fs::write(&exclude_path, updated)?;
        }
        Ok(())
    }
}

fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let raw = path.to_string_lossy();
        if let Some(stripped) = raw.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{stripped}"));
        }
        if let Some(stripped) = raw.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    path
}

fn run_git(cwd: &Path, args: &[&str]) -> Result<String, AgentError> {
    let output = Command::new("git").current_dir(cwd).args(args).output()?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        Err(AgentError::Git {
            command: format!("git {}", args.join(" ")),
            stderr: String::from_utf8_lossy(&output.stderr).trim().to_owned(),
        })
    }
}

fn sanitize_branch_slug(raw: &str) -> String {
    raw.chars()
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
        .take(4)
        .collect::<Vec<_>>()
        .join("-")
}

/// Parses standard unified `git diff` output into structured per-file diffs with split rows.
#[must_use]
pub fn parse_unified_git_diff(raw: &str) -> Vec<FileDiff> {
    let mut files: Vec<FileDiff> = Vec::new();
    let mut cur_file: Option<FileDiff> = None;
    let mut cur_hunk: Option<DiffHunk> = None;
    let mut old_line = 0usize;
    let mut new_line = 0usize;

    let flush_hunk = |file: &mut Option<FileDiff>, hunk: &mut Option<DiffHunk>| {
        if let (Some(f), Some(mut h)) = (file.as_mut(), hunk.take()) {
            h.split_rows = build_split_rows(&h.lines);
            f.hunks.push(h);
        }
    };

    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            flush_hunk(&mut cur_file, &mut cur_hunk);
            if let Some(f) = cur_file.take() {
                files.push(f);
            }
            let mut parts = rest.split_whitespace();
            let old_p = parts.next().map(|s| s.trim_start_matches("a/").to_owned());
            let new_p = parts
                .next()
                .map(|s| s.trim_start_matches("b/").to_owned())
                .unwrap_or_default();
            cur_file = Some(FileDiff {
                old_path: old_p,
                new_path: new_p,
                status: FileChangeKind::Modified,
                additions: 0,
                deletions: 0,
                hunks: Vec::new(),
            });
            continue;
        }

        if let Some(ref mut file) = cur_file {
            if line.starts_with("new file mode") {
                file.status = FileChangeKind::Added;
                continue;
            }
            if line.starts_with("deleted file mode") {
                file.status = FileChangeKind::Deleted;
                continue;
            }
            if line.starts_with("rename from") {
                file.status = FileChangeKind::Renamed;
                continue;
            }
            if line.starts_with("--- ") || line.starts_with("+++ ") || line.starts_with("index ") {
                continue;
            }
        }

        if line.starts_with("@@ ") {
            flush_hunk(&mut cur_file, &mut cur_hunk);
            let (os, oc, ns, nc) = parse_hunk_header(line);
            old_line = os;
            new_line = ns;
            cur_hunk = Some(DiffHunk {
                header: line.to_owned(),
                old_start: os,
                old_count: oc,
                new_start: ns,
                new_count: nc,
                lines: Vec::new(),
                split_rows: Vec::new(),
            });
            continue;
        }

        if let (Some(file), Some(hunk)) = (cur_file.as_mut(), cur_hunk.as_mut()) {
            if let Some(added) = line.strip_prefix('+') {
                file.additions += 1;
                hunk.lines.push(DiffLine {
                    kind: DiffLineKind::Added,
                    old_line_no: None,
                    new_line_no: Some(new_line),
                    content: added.to_owned(),
                });
                new_line += 1;
            } else if let Some(removed) = line.strip_prefix('-') {
                file.deletions += 1;
                hunk.lines.push(DiffLine {
                    kind: DiffLineKind::Removed,
                    old_line_no: Some(old_line),
                    new_line_no: None,
                    content: removed.to_owned(),
                });
                old_line += 1;
            } else if let Some(ctx) = line.strip_prefix(' ') {
                hunk.lines.push(DiffLine {
                    kind: DiffLineKind::Context,
                    old_line_no: Some(old_line),
                    new_line_no: Some(new_line),
                    content: ctx.to_owned(),
                });
                old_line += 1;
                new_line += 1;
            }
        }
    }

    flush_hunk(&mut cur_file, &mut cur_hunk);
    if let Some(f) = cur_file {
        files.push(f);
    }

    files
}

fn parse_hunk_header(header: &str) -> (usize, usize, usize, usize) {
    // Format: @@ -old_start,old_count +new_start,new_count @@
    let parts: Vec<&str> = header.split_whitespace().collect();
    let (os, oc) = parts
        .get(1)
        .and_then(|s| s.strip_prefix('-'))
        .map(parse_range_pair)
        .unwrap_or((1, 0));
    let (ns, nc) = parts
        .get(2)
        .and_then(|s| s.strip_prefix('+'))
        .map(parse_range_pair)
        .unwrap_or((1, 0));
    (os, oc, ns, nc)
}

fn parse_range_pair(s: &str) -> (usize, usize) {
    if let Some((a, b)) = s.split_once(',') {
        (a.parse().unwrap_or(1), b.parse().unwrap_or(0))
    } else {
        (s.parse().unwrap_or(1), 1)
    }
}

/// Pairs consecutive removed/added lines side-by-side for split diff views.
#[must_use]
pub fn build_split_rows(lines: &[DiffLine]) -> Vec<SplitDiffRow> {
    let mut rows = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        match lines[i].kind {
            DiffLineKind::Context => {
                rows.push(SplitDiffRow {
                    old_line_no: lines[i].old_line_no,
                    old_text: Some(lines[i].content.clone()),
                    new_line_no: lines[i].new_line_no,
                    new_text: Some(lines[i].content.clone()),
                    kind: DiffLineKind::Context,
                });
                i += 1;
            }
            DiffLineKind::Removed => {
                let mut removed = Vec::new();
                while i < lines.len() && lines[i].kind == DiffLineKind::Removed {
                    removed.push(&lines[i]);
                    i += 1;
                }
                let mut added = Vec::new();
                while i < lines.len() && lines[i].kind == DiffLineKind::Added {
                    added.push(&lines[i]);
                    i += 1;
                }
                let max_len = removed.len().max(added.len());
                for idx in 0..max_len {
                    let r = removed.get(idx);
                    let a = added.get(idx);
                    let kind = match (r, a) {
                        (Some(_), Some(_)) | (None, Some(_)) => DiffLineKind::Added,
                        (Some(_), None) => DiffLineKind::Removed,
                        (None, None) => DiffLineKind::Context,
                    };
                    rows.push(SplitDiffRow {
                        old_line_no: r.and_then(|x| x.old_line_no),
                        old_text: r.map(|x| x.content.clone()),
                        new_line_no: a.and_then(|x| x.new_line_no),
                        new_text: a.map(|x| x.content.clone()),
                        kind,
                    });
                }
            }
            DiffLineKind::Added => {
                rows.push(SplitDiffRow {
                    old_line_no: None,
                    old_text: None,
                    new_line_no: lines[i].new_line_no,
                    new_text: Some(lines[i].content.clone()),
                    kind: DiffLineKind::Added,
                });
                i += 1;
            }
        }
    }
    rows
}
