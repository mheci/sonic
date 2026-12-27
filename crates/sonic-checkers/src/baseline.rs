//! Baseline suppression files with expiry dates and delta-mode filtering.

use crate::diagnostic::{Diagnostic, normalize_path_key};
use crate::error::CheckerError;
use chrono::NaiveDate;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Single suppression entry inside a baseline file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaselineEntry {
    /// Deterministic SHA-256 fingerprint from `Diagnostic::fingerprint()`.
    pub fingerprint: String,
    /// Checker that emitted the suppressed diagnostic.
    pub checker: String,
    /// Normalized workspace-relative file path.
    pub file: String,
    /// Optional rule code.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Human rationale for suppressing this finding.
    pub reason: String,
    /// Optional ISO-8601 expiry date (`YYYY-MM-DD`). Past this date the suppression expires and surfaces again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_on: Option<NaiveDate>,
}

impl BaselineEntry {
    /// Returns whether this entry is expired relative to `today`.
    #[must_use]
    pub fn is_expired(&self, today: NaiveDate) -> bool {
        self.expires_on.is_some_and(|exp| exp < today)
    }

    /// Creates a baseline suppression entry from a `Diagnostic`.
    #[must_use]
    pub fn from_diagnostic(
        diag: &Diagnostic,
        reason: impl Into<String>,
        expires_on: Option<NaiveDate>,
    ) -> Self {
        Self {
            fingerprint: diag.fingerprint(),
            checker: diag.checker.clone(),
            file: normalize_path_key(&diag.file),
            code: diag.code.clone(),
            reason: reason.into(),
            expires_on,
        }
    }
}

/// Serializable baseline suppression snapshot stored in the repository (e.g. `.sonic/baseline.json`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaselineFile {
    /// Schema version.
    pub version: u32,
    /// Suppressed diagnostic entries.
    pub entries: Vec<BaselineEntry>,
}

impl BaselineFile {
    /// Creates a new baseline from existing diagnostics with a shared rationale and optional expiry date.
    #[must_use]
    pub fn from_diagnostics(
        diagnostics: &[Diagnostic],
        reason: impl Into<String>,
        expires_on: Option<NaiveDate>,
    ) -> Self {
        let reason = reason.into();
        let mut seen = HashSet::new();
        let mut entries = Vec::new();
        for diag in diagnostics {
            let fp = diag.fingerprint();
            if seen.insert(fp) {
                entries.push(BaselineEntry::from_diagnostic(
                    diag,
                    reason.clone(),
                    expires_on,
                ));
            }
        }
        Self {
            version: 1,
            entries,
        }
    }

    /// Loads a JSON baseline file from disk.
    pub fn load(path: &Path) -> Result<Self, CheckerError> {
        let raw = std::fs::read_to_string(path).map_err(|err| CheckerError::Storage {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        Ok(serde_json::from_str(&raw)?)
    }

    /// Saves this baseline file to disk atomically as pretty JSON.
    pub fn save(&self, path: &Path) -> Result<(), CheckerError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = serde_json::to_vec_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Returns all entries whose `expires_on` date is strictly before `today`.
    #[must_use]
    pub fn expired_entries(&self, today: NaiveDate) -> Vec<BaselineEntry> {
        self.entries
            .iter()
            .filter(|e| e.is_expired(today))
            .cloned()
            .collect()
    }
}

/// Delta-mode configuration restricting runs to changed files and/or new diagnostics vs a baseline.
#[derive(Debug, Clone, Default)]
pub struct DeltaFilter {
    /// When `Some`, only check files matching this set (normalized relative paths).
    pub changed_files: Option<HashSet<PathBuf>>,
    /// When `Some`, suppress active (non-expired) baseline diagnostics so only new findings surface.
    pub baseline: Option<BaselineFile>,
    /// Evaluation date for expiry checks (`None` defaults to `chrono::Utc::now().date_naive()`).
    pub reference_date: Option<NaiveDate>,
}

impl DeltaFilter {
    /// Filters a candidate file list down to changed files when `changed_files` is configured.
    #[must_use]
    pub fn filter_files(&self, files: &[PathBuf], workspace_root: &Path) -> Vec<PathBuf> {
        let Some(changed) = &self.changed_files else {
            return files.to_vec();
        };
        let changed_keys: HashSet<String> = changed
            .iter()
            .map(|p| {
                let rel = p.strip_prefix(workspace_root).unwrap_or(p);
                normalize_path_key(rel)
            })
            .collect();

        files
            .iter()
            .filter(|f| {
                let rel = f.strip_prefix(workspace_root).unwrap_or(f);
                changed_keys.contains(&normalize_path_key(rel))
            })
            .cloned()
            .collect()
    }
}

/// Result of comparing current diagnostics against a baseline with expiry enforcement.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaReport {
    /// Diagnostics that are new (or whose baseline suppression expired).
    pub active_diagnostics: Vec<Diagnostic>,
    /// Diagnostics suppressed by a non-expired baseline entry.
    pub suppressed_diagnostics: Vec<Diagnostic>,
    /// Baseline entries that have expired as of the evaluation date.
    pub expired_suppressions: Vec<BaselineEntry>,
    /// Count of active baseline entries no longer reproduced in the current run.
    pub resolved_baseline_count: usize,
}

/// Applies baseline suppression and expiry rules to a list of current diagnostics.
#[must_use]
pub fn apply_baseline_delta(
    current: Vec<Diagnostic>,
    baseline: &BaselineFile,
    today: NaiveDate,
) -> DeltaReport {
    let mut active_fps = HashSet::new();
    let mut expired_suppressions = Vec::new();

    for entry in &baseline.entries {
        if entry.is_expired(today) {
            expired_suppressions.push(entry.clone());
        } else {
            active_fps.insert(entry.fingerprint.clone());
        }
    }

    let mut matched_fps = HashSet::new();
    let mut active_diagnostics = Vec::new();
    let mut suppressed_diagnostics = Vec::new();

    for diag in current {
        let fp = diag.fingerprint();
        if active_fps.contains(&fp) {
            matched_fps.insert(fp);
            suppressed_diagnostics.push(diag);
        } else {
            active_diagnostics.push(diag);
        }
    }

    let resolved_baseline_count = active_fps.saturating_sub_len(&matched_fps);

    DeltaReport {
        active_diagnostics,
        suppressed_diagnostics,
        expired_suppressions,
        resolved_baseline_count,
    }
}

trait SetDiffLen {
    fn saturating_sub_len(&self, other: &Self) -> usize;
}

impl SetDiffLen for HashSet<String> {
    fn saturating_sub_len(&self, other: &Self) -> usize {
        self.iter().filter(|item| !other.contains(*item)).count()
    }
}
