//! Copy-on-Write (CoW) / Overlay per-session workspace isolating untrusted edits
//! so changes can be diffed (`diff_overlay`), discarded (`discard_overlay`), or
//! atomically promoted (`promote_overlay`) back to the real workspace with rollback safety.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use walkdir::WalkDir;

use crate::error::SandboxError;
use crate::fs_ops::{EditFileResult, ReadFileResult, WriteFileResult, compute_unified_diff};
use crate::policy::SandboxPolicy;

const OVERLAY_META_FILE: &str = ".sonic_overlay_meta.json";

/// Classification of a file change staged inside an `OverlayWorkspace`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OverlayChangeKind {
    Added,
    Modified,
    Deleted,
}

/// Detailed change entry for one relative workspace path in an overlay diff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayFileChange {
    pub relative_path: PathBuf,
    pub kind: OverlayChangeKind,
    pub base_bytes: u64,
    pub overlay_bytes: u64,
    pub unified_diff: String,
}

/// Full diff report comparing staged overlay edits against the real workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayDiffReport {
    pub session_id: String,
    pub overlay_root: PathBuf,
    pub changes: Vec<OverlayFileChange>,
    pub added_count: usize,
    pub modified_count: usize,
    pub deleted_count: usize,
}

impl OverlayDiffReport {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.changes.is_empty()
    }
}

/// Summary returned after atomically promoting an overlay back to the real workspace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlayPromoteReport {
    pub session_id: String,
    pub promoted_files: Vec<PathBuf>,
    pub deleted_files: Vec<PathBuf>,
    pub bytes_promoted: u64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct OverlayMetadata {
    session_id: String,
    tombstones: BTreeSet<PathBuf>,
}

/// Per-session Copy-on-Write / Overlay directory layered on top of a canonical workspace root.
#[derive(Debug, Clone)]
pub struct OverlayWorkspace {
    session_id: String,
    base_root: PathBuf,
    overlay_root: PathBuf,
    upper_dir: PathBuf,
    policy: SandboxPolicy,
    tombstones: BTreeSet<PathBuf>,
}

impl OverlayWorkspace {
    /// Creates an isolated overlay directory under `overlay_parent_dir/<session_id>`.
    pub fn create(
        session_id: impl Into<String>,
        policy: SandboxPolicy,
        overlay_parent_dir: impl AsRef<Path>,
    ) -> Result<Self, SandboxError> {
        let session_id = session_id.into();
        if session_id.is_empty()
            || session_id
                .chars()
                .any(|c| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        {
            return Err(SandboxError::Overlay(format!(
                "invalid overlay session_id `{session_id}`"
            )));
        }

        let base_root = policy.workspace_root().to_path_buf();
        let overlay_root = overlay_parent_dir.as_ref().join(&session_id);
        let upper_dir = overlay_root.join("upper");
        std::fs::create_dir_all(&upper_dir)?;

        let meta_path = overlay_root.join(OVERLAY_META_FILE);
        let tombstones = if meta_path.exists() {
            let raw = std::fs::read_to_string(&meta_path)?;
            let meta: OverlayMetadata = serde_json::from_str(&raw)?;
            meta.tombstones
        } else {
            let meta = OverlayMetadata {
                session_id: session_id.clone(),
                tombstones: BTreeSet::new(),
            };
            std::fs::write(&meta_path, serde_json::to_string_pretty(&meta)?)?;
            BTreeSet::new()
        };

        Ok(Self {
            session_id,
            base_root,
            overlay_root,
            upper_dir,
            policy,
            tombstones,
        })
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    #[must_use]
    pub fn base_root(&self) -> &Path {
        &self.base_root
    }

    #[must_use]
    pub fn overlay_root(&self) -> &Path {
        &self.overlay_root
    }

    #[must_use]
    pub fn upper_dir(&self) -> &Path {
        &self.upper_dir
    }

    /// Reads a file through the overlay view: tombstone -> NotFound, else upper -> base.
    pub fn read_file(
        &self,
        path: impl AsRef<Path>,
        start_line: Option<usize>,
        end_line: Option<usize>,
    ) -> Result<ReadFileResult, SandboxError> {
        let rel = self.checked_relative_path(path.as_ref())?;
        if self.tombstones.contains(&rel) {
            return Err(SandboxError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("file deleted in overlay: {}", rel.display()),
            )));
        }

        let upper_path = self.upper_dir.join(&rel);
        let source_path = if upper_path.exists() {
            upper_path
        } else {
            self.base_root.join(&rel)
        };

        let bytes = std::fs::read(&source_path)?;
        let max_bytes = self.policy.limits().max_file_read_bytes;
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
        let content = if total_lines == 0 || start > total_lines {
            String::new()
        } else {
            lines[(start - 1)..end].join("\n")
        };

        Ok(ReadFileResult {
            path: self.base_root.join(&rel),
            content,
            start_line: start,
            end_line: end,
            total_lines,
            truncated,
        })
    }

    /// Writes `content` into the isolated overlay upper layer, leaving `base_root` untouched.
    pub fn write_file(
        &mut self,
        path: impl AsRef<Path>,
        content: &str,
        create_dirs: bool,
    ) -> Result<WriteFileResult, SandboxError> {
        let rel = self.checked_relative_path(path.as_ref())?;
        let base_exists = self.base_root.join(&rel).exists();
        let upper_path = self.upper_dir.join(&rel);
        let created = (!base_exists || self.tombstones.contains(&rel)) && !upper_path.exists();

        if let Some(parent) = upper_path.parent() {
            if create_dirs || self.base_root.join(&rel).parent().is_some_and(Path::exists) {
                std::fs::create_dir_all(parent)?;
            } else if !parent.exists() {
                return Err(SandboxError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("parent directory does not exist for {}", rel.display()),
                )));
            }
        }

        atomic_write_bytes(&upper_path, content.as_bytes())?;
        if self.tombstones.remove(&rel) {
            self.persist_metadata()?;
        }

        Ok(WriteFileResult {
            path: self.base_root.join(&rel),
            bytes_written: content.len(),
            created,
        })
    }

    /// Copy-on-write exact string patch inside the overlay, leaving `base_root` untouched.
    pub fn edit_file(
        &mut self,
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

        let rel = self.checked_relative_path(path.as_ref())?;
        if self.tombstones.contains(&rel) {
            return Err(SandboxError::EditFailed(format!(
                "file was deleted in overlay: {}",
                rel.display()
            )));
        }

        // Copy-on-write from base workspace into upper layer on first edit.
        let upper_path = self.upper_dir.join(&rel);
        if !upper_path.exists() {
            let base_path = self.base_root.join(&rel);
            if !base_path.exists() {
                return Err(SandboxError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("file does not exist: {}", rel.display()),
                )));
            }
            if let Some(parent) = upper_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::copy(&base_path, &upper_path)?;
        }

        let original = std::fs::read_to_string(&upper_path)?;
        let match_count = original.matches(old_text).count();
        if match_count == 0 {
            return Err(SandboxError::EditFailed(format!(
                "target text not found in {}",
                rel.display()
            )));
        }
        if !replace_all && match_count > 1 {
            return Err(SandboxError::EditFailed(format!(
                "target text matched {match_count} times in {}; provide more context or set replace_all=true",
                rel.display()
            )));
        }

        let (updated, replacements) = if replace_all {
            (original.replace(old_text, new_text), match_count)
        } else {
            (original.replacen(old_text, new_text, 1), 1)
        };

        let unified_diff = compute_unified_diff(&rel, &original, &updated);
        atomic_write_bytes(&upper_path, updated.as_bytes())?;

        Ok(EditFileResult {
            path: self.base_root.join(&rel),
            replacements,
            unified_diff,
        })
    }

    /// Marks `path` deleted inside the overlay (tombstone), leaving `base_root` untouched.
    pub fn delete_file(&mut self, path: impl AsRef<Path>) -> Result<PathBuf, SandboxError> {
        let rel = self.checked_relative_path(path.as_ref())?;
        let upper_path = self.upper_dir.join(&rel);
        let existed_in_upper = upper_path.exists();
        let existed_in_base = self.base_root.join(&rel).exists();

        if !existed_in_upper && (!existed_in_base || self.tombstones.contains(&rel)) {
            return Err(SandboxError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("file not found in overlay or workspace: {}", rel.display()),
            )));
        }

        if existed_in_upper {
            std::fs::remove_file(&upper_path)?;
        }
        if existed_in_base {
            self.tombstones.insert(rel.clone());
            self.persist_metadata()?;
        }

        Ok(self.base_root.join(rel))
    }

    /// Computes a full diff of all staged overlay additions, modifications, and deletions.
    pub fn diff_overlay(&self) -> Result<OverlayDiffReport, SandboxError> {
        let mut by_rel: BTreeMap<PathBuf, OverlayFileChange> = BTreeMap::new();

        if self.upper_dir.exists() {
            for entry in WalkDir::new(&self.upper_dir)
                .sort_by_file_name()
                .into_iter()
                .filter_map(Result::ok)
            {
                if !entry.file_type().is_file() {
                    continue;
                }
                let rel = entry
                    .path()
                    .strip_prefix(&self.upper_dir)
                    .map(Path::to_path_buf)
                    .map_err(|err| SandboxError::Overlay(err.to_string()))?;

                let overlay_bytes = std::fs::read(entry.path())?;
                let base_path = self.base_root.join(&rel);
                if base_path.exists() {
                    let base_bytes = std::fs::read(&base_path)?;
                    if base_bytes == overlay_bytes {
                        continue;
                    }
                    let diff = compute_bytes_diff(&rel, &base_bytes, &overlay_bytes);
                    by_rel.insert(
                        rel.clone(),
                        OverlayFileChange {
                            relative_path: rel,
                            kind: OverlayChangeKind::Modified,
                            base_bytes: base_bytes.len() as u64,
                            overlay_bytes: overlay_bytes.len() as u64,
                            unified_diff: diff,
                        },
                    );
                } else {
                    let diff = compute_bytes_diff(&rel, b"", &overlay_bytes);
                    by_rel.insert(
                        rel.clone(),
                        OverlayFileChange {
                            relative_path: rel,
                            kind: OverlayChangeKind::Added,
                            base_bytes: 0,
                            overlay_bytes: overlay_bytes.len() as u64,
                            unified_diff: diff,
                        },
                    );
                }
            }
        }

        for rel in &self.tombstones {
            let base_path = self.base_root.join(rel);
            if base_path.exists() {
                let base_bytes = std::fs::read(&base_path)?;
                let diff = compute_bytes_diff(rel, &base_bytes, b"");
                by_rel.insert(
                    rel.clone(),
                    OverlayFileChange {
                        relative_path: rel.clone(),
                        kind: OverlayChangeKind::Deleted,
                        base_bytes: base_bytes.len() as u64,
                        overlay_bytes: 0,
                        unified_diff: diff,
                    },
                );
            }
        }

        let mut added_count = 0usize;
        let mut modified_count = 0usize;
        let mut deleted_count = 0usize;
        let changes: Vec<OverlayFileChange> = by_rel
            .into_values()
            .inspect(|c| match c.kind {
                OverlayChangeKind::Added => added_count += 1,
                OverlayChangeKind::Modified => modified_count += 1,
                OverlayChangeKind::Deleted => deleted_count += 1,
            })
            .collect();

        Ok(OverlayDiffReport {
            session_id: self.session_id.clone(),
            overlay_root: self.overlay_root.clone(),
            changes,
            added_count,
            modified_count,
            deleted_count,
        })
    }

    /// Discards all staged overlay changes and deletes the isolated overlay directory.
    pub fn discard_overlay(mut self) -> Result<(), SandboxError> {
        self.tombstones.clear();
        if self.overlay_root.exists() {
            std::fs::remove_dir_all(&self.overlay_root)?;
        }
        Ok(())
    }

    /// Atomically promotes staged overlay changes into `base_root` with automatic rollback on error.
    pub fn promote_overlay(&mut self) -> Result<OverlayPromoteReport, SandboxError> {
        let diff = self.diff_overlay()?;
        if diff.is_empty() {
            return Ok(OverlayPromoteReport {
                session_id: self.session_id.clone(),
                promoted_files: Vec::new(),
                deleted_files: Vec::new(),
                bytes_promoted: 0,
            });
        }

        // Phase 1: Re-validate every target path against the sandbox path jail before mutating base_root.
        for change in &diff.changes {
            let _ = self.checked_relative_path(&change.relative_path)?;
            if change.kind != OverlayChangeKind::Deleted {
                let upper_path = self.upper_dir.join(&change.relative_path);
                let meta = std::fs::symlink_metadata(&upper_path)?;
                if meta.file_type().is_symlink() {
                    return Err(SandboxError::SecurityViolation(format!(
                        "refusing to promote symlink from overlay: {}",
                        change.relative_path.display()
                    )));
                }
            }
        }

        // Phase 2: Snapshot affected base files for rollback safety.
        let backup_dir = self.overlay_root.join("backup");
        if backup_dir.exists() {
            std::fs::remove_dir_all(&backup_dir)?;
        }
        std::fs::create_dir_all(&backup_dir)?;

        let mut backups: Vec<(PathBuf, Option<PathBuf>)> = Vec::new();
        for change in &diff.changes {
            let base_target = self.base_root.join(&change.relative_path);
            if base_target.exists() {
                let backup_target = backup_dir.join(&change.relative_path);
                if let Some(parent) = backup_target.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::copy(&base_target, &backup_target)?;
                backups.push((change.relative_path.clone(), Some(backup_target)));
            } else {
                backups.push((change.relative_path.clone(), None));
            }
        }

        // Phase 3: Apply writes and deletions; rollback everything if any step fails.
        let mut promoted_files = Vec::new();
        let mut deleted_files = Vec::new();
        let mut bytes_promoted = 0u64;

        let apply_result: Result<(), SandboxError> = (|| {
            for change in &diff.changes {
                let base_target = self.base_root.join(&change.relative_path);
                match change.kind {
                    OverlayChangeKind::Added | OverlayChangeKind::Modified => {
                        let upper_src = self.upper_dir.join(&change.relative_path);
                        let bytes = std::fs::read(&upper_src)?;
                        if let Some(parent) = base_target.parent() {
                            std::fs::create_dir_all(parent)?;
                        }
                        atomic_write_bytes(&base_target, &bytes)?;
                        bytes_promoted = bytes_promoted.saturating_add(bytes.len() as u64);
                        promoted_files.push(change.relative_path.clone());
                    }
                    OverlayChangeKind::Deleted => {
                        if base_target.exists() {
                            std::fs::remove_file(&base_target)?;
                        }
                        deleted_files.push(change.relative_path.clone());
                    }
                }
            }
            Ok(())
        })();

        if let Err(err) = apply_result {
            // Rollback all touched paths from snapshot.
            for (rel, backup_opt) in backups {
                let base_target = self.base_root.join(&rel);
                match backup_opt {
                    Some(backup_path) => {
                        if let Some(parent) = base_target.parent() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                        let _ = std::fs::copy(&backup_path, &base_target);
                    }
                    None => {
                        let _ = std::fs::remove_file(&base_target);
                    }
                }
            }
            let _ = std::fs::remove_dir_all(&backup_dir);
            return Err(err);
        }

        // Phase 4: Clean staged overlay contents after successful commit.
        let _ = std::fs::remove_dir_all(&backup_dir);
        if self.upper_dir.exists() {
            std::fs::remove_dir_all(&self.upper_dir)?;
            std::fs::create_dir_all(&self.upper_dir)?;
        }
        self.tombstones.clear();
        self.persist_metadata()?;

        Ok(OverlayPromoteReport {
            session_id: self.session_id.clone(),
            promoted_files,
            deleted_files,
            bytes_promoted,
        })
    }

    fn checked_relative_path(&self, raw: &Path) -> Result<PathBuf, SandboxError> {
        let resolved = self.policy.resolve_and_check_path(raw)?;
        let rel = resolved
            .strip_prefix(&self.base_root)
            .map(Path::to_path_buf)
            .map_err(|_| SandboxError::PathEscape { path: resolved })?;
        if rel.as_os_str().is_empty() {
            return Err(SandboxError::Overlay(
                "overlay target path must reference a file inside the workspace".to_owned(),
            ));
        }
        Ok(rel)
    }

    fn persist_metadata(&self) -> Result<(), SandboxError> {
        let meta = OverlayMetadata {
            session_id: self.session_id.clone(),
            tombstones: self.tombstones.clone(),
        };
        let meta_path = self.overlay_root.join(OVERLAY_META_FILE);
        atomic_write_bytes(&meta_path, serde_json::to_string_pretty(&meta)?.as_bytes())?;
        Ok(())
    }
}

fn compute_bytes_diff(rel: &Path, old_bytes: &[u8], new_bytes: &[u8]) -> String {
    match (
        std::str::from_utf8(old_bytes),
        std::str::from_utf8(new_bytes),
    ) {
        (Ok(old_s), Ok(new_s)) => compute_unified_diff(rel, old_s, new_s),
        _ => format!(
            "Binary files a/{} ({} B) and b/{} ({} B) differ\n",
            rel.display(),
            old_bytes.len(),
            rel.display(),
            new_bytes.len()
        ),
    }
}

fn atomic_write_bytes(target: &Path, data: &[u8]) -> Result<(), SandboxError> {
    let tmp = target.with_extension(format!(
        "sonic_ovl_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::write(&tmp, data)?;
    if let Err(err) = std::fs::rename(&tmp, target) {
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(target, data).map_err(|_| SandboxError::Io(err))?;
    }
    Ok(())
}
