//! Immutable SHA-256 hash-chained JSONL audit log with tamper, truncation, and insertion detection.

use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::SandboxError;
use crate::guardrails::SecretRedactor;

/// 64-character hex genesis hash used as `prev_hash` for sequence number 1.
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// Outcome recorded for an audited sandbox event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditOutcome {
    Allowed,
    Approved,
    Denied,
    Blocked,
    Error,
    Info,
}

impl AuditOutcome {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allowed => "allowed",
            Self::Approved => "approved",
            Self::Denied => "denied",
            Self::Blocked => "blocked",
            Self::Error => "error",
            Self::Info => "info",
        }
    }
}

/// Input record submitted to `AuditLog::append`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditRecord {
    pub session_id: String,
    pub action: String,
    pub profile: String,
    pub outcome: AuditOutcome,
    pub detail: String,
}

impl AuditRecord {
    #[must_use]
    pub fn new(
        session_id: impl Into<String>,
        action: impl Into<String>,
        profile: impl Into<String>,
        outcome: AuditOutcome,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            action: action.into(),
            profile: profile.into(),
            outcome,
            detail: detail.into(),
        }
    }
}

/// Immutable hash-chained JSONL audit log entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEntry {
    pub seq: u64,
    pub timestamp: String,
    pub session_id: String,
    pub action: String,
    pub profile: String,
    pub outcome: AuditOutcome,
    pub detail: String,
    pub prev_hash: String,
    pub entry_hash: String,
}

impl AuditEntry {
    /// Computes the deterministic SHA-256 hash `SHA-256(prev_hash || canonical_payload)`.
    #[must_use]
    pub fn compute_hash(&self) -> String {
        let canonical_payload = serde_json::json!([
            self.seq,
            self.timestamp,
            self.session_id,
            self.action,
            self.profile,
            self.outcome.as_str(),
            self.detail,
        ])
        .to_string();

        let mut hasher = Sha256::new();
        hasher.update(self.prev_hash.as_bytes());
        hasher.update(b"|");
        hasher.update(canonical_payload.as_bytes());
        let digest = hasher.finalize();
        hex_encode(&digest)
    }
}

/// Kind of integrity failure detected by `verify_chain`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditTamperKind {
    CorruptedJson,
    HeadTruncation,
    SequenceGapOrInsertion,
    BrokenHashLink,
    HashMismatch,
    TailTruncation,
}

/// Individual integrity violation in an audit log chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditTamperError {
    pub line_number: usize,
    pub seq: Option<u64>,
    pub kind: AuditTamperKind,
    pub message: String,
}

/// Result of verifying an audit log's cryptographic hash chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditVerificationReport {
    pub valid: bool,
    pub verified_entries: usize,
    pub last_seq: u64,
    pub head_hash: String,
    pub errors: Vec<AuditTamperError>,
}

#[derive(Debug)]
struct AuditState {
    path: Option<PathBuf>,
    entries: Vec<AuditEntry>,
    last_seq: u64,
    last_hash: String,
}

/// Thread-safe, append-only, SHA-256 hash-chained audit log (JSONL file or in-memory).
#[derive(Debug, Clone)]
pub struct AuditLog {
    state: Arc<Mutex<AuditState>>,
}

impl AuditLog {
    /// Creates an in-memory hash-chained audit log (useful for ephemeral sessions and tests).
    #[must_use]
    pub fn in_memory() -> Self {
        Self {
            state: Arc::new(Mutex::new(AuditState {
                path: None,
                entries: Vec::new(),
                last_seq: 0,
                last_hash: GENESIS_HASH.to_owned(),
            })),
        }
    }

    /// Opens or creates a JSONL audit log file, verifying any existing chain before appending.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SandboxError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }

        let mut entries = Vec::new();
        if path.exists() {
            let report = verify_jsonl_file(&path)?;
            if !report.valid {
                let first_msg = report
                    .errors
                    .first()
                    .map_or_else(|| "unknown chain error".to_owned(), |e| e.message.clone());
                return Err(SandboxError::Audit(format!(
                    "existing audit log {} failed integrity verification: {first_msg}",
                    path.display()
                )));
            }
            entries = read_jsonl_entries(&path)?;
        } else {
            let _ = OpenOptions::new().create(true).append(true).open(&path)?;
        }

        let (last_seq, last_hash) = entries.last().map_or_else(
            || (0, GENESIS_HASH.to_owned()),
            |e| (e.seq, e.entry_hash.clone()),
        );

        Ok(Self {
            state: Arc::new(Mutex::new(AuditState {
                path: Some(path),
                entries,
                last_seq,
                last_hash,
            })),
        })
    }

    /// Returns the backing JSONL path, if file-backed.
    #[must_use]
    pub fn path(&self) -> Option<PathBuf> {
        self.state.lock().ok().and_then(|s| s.path.clone())
    }

    /// Appends a new entry, automatically scrubbing secrets from `detail` and chaining SHA-256 hashes.
    pub fn append(&self, record: AuditRecord) -> Result<AuditEntry, SandboxError> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| SandboxError::Audit("audit log mutex poisoned".to_owned()))?;

        let seq = guard.last_seq.saturating_add(1);
        let timestamp = Utc::now().to_rfc3339();
        let redacted_detail = SecretRedactor::new().redact_str(&record.detail);
        let prev_hash = guard.last_hash.clone();
        let mut entry = AuditEntry {
            seq,
            timestamp,
            session_id: record.session_id,
            action: record.action,
            profile: record.profile,
            outcome: record.outcome,
            detail: redacted_detail,
            prev_hash,
            entry_hash: String::new(),
        };
        let entry_hash = entry.compute_hash();
        entry.entry_hash = entry_hash.clone();

        if let Some(ref path) = guard.path {
            let line = serde_json::to_string(&entry)?;
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(file, "{line}")?;
            file.flush()?;
        }

        guard.last_seq = seq;
        guard.last_hash = entry_hash;
        guard.entries.push(entry.clone());

        Ok(entry)
    }

    /// Returns a snapshot of all entries (re-read from disk if file-backed).
    pub fn entries(&self) -> Result<Vec<AuditEntry>, SandboxError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| SandboxError::Audit("audit log mutex poisoned".to_owned()))?;
        if let Some(ref path) = guard.path {
            read_jsonl_entries(path)
        } else {
            Ok(guard.entries.clone())
        }
    }

    /// Verifies the full SHA-256 hash chain (re-reading from disk when file-backed to catch external tampering).
    pub fn verify_chain(&self) -> Result<AuditVerificationReport, SandboxError> {
        let guard = self
            .state
            .lock()
            .map_err(|_| SandboxError::Audit("audit log mutex poisoned".to_owned()))?;
        if let Some(ref path) = guard.path {
            let mut report = verify_jsonl_file(path)?;
            // Also detect tail truncation relative to what this session observed written.
            if report.valid && report.last_seq < guard.last_seq {
                report.valid = false;
                report.errors.push(AuditTamperError {
                    line_number: report.verified_entries + 1,
                    seq: Some(guard.last_seq),
                    kind: AuditTamperKind::TailTruncation,
                    message: format!(
                        "audit log truncated: file ends at seq {}, expected at least seq {}",
                        report.last_seq, guard.last_seq
                    ),
                });
            }
            Ok(report)
        } else {
            Ok(verify_entries(&guard.entries))
        }
    }

    /// Verifies the chain and confirms it reaches at least `(expected_seq, expected_head_hash)`.
    pub fn verify_checkpoint(
        &self,
        expected_seq: u64,
        expected_head_hash: &str,
    ) -> Result<AuditVerificationReport, SandboxError> {
        let mut report = self.verify_chain()?;
        if report.valid
            && (report.last_seq < expected_seq
                || (report.last_seq == expected_seq && report.head_hash != expected_head_hash))
        {
            report.valid = false;
            report.errors.push(AuditTamperError {
                line_number: report.verified_entries + 1,
                seq: Some(expected_seq),
                kind: AuditTamperKind::TailTruncation,
                message: format!(
                    "checkpoint mismatch: observed (seq={}, hash={}) vs expected (seq={}, hash={})",
                    report.last_seq, report.head_hash, expected_seq, expected_head_hash
                ),
            });
        }
        Ok(report)
    }
}

/// Verifies a JSONL audit log file from disk, detecting corruption, tampering, insertion, or truncation.
pub fn verify_jsonl_file(path: &Path) -> Result<AuditVerificationReport, SandboxError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);

    let mut entries = Vec::new();
    let mut errors = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line_number = idx + 1;
        let line = line_res?;
        if line.trim().is_empty() {
            errors.push(AuditTamperError {
                line_number,
                seq: None,
                kind: AuditTamperKind::CorruptedJson,
                message: format!("unexpected blank line at line {line_number}"),
            });
            continue;
        }
        match serde_json::from_str::<AuditEntry>(&line) {
            Ok(entry) => entries.push(entry),
            Err(err) => errors.push(AuditTamperError {
                line_number,
                seq: None,
                kind: AuditTamperKind::CorruptedJson,
                message: format!("corrupted JSON entry at line {line_number}: {err}"),
            }),
        }
    }

    let mut report = verify_entries(&entries);
    if !errors.is_empty() {
        report.valid = false;
        errors.extend(report.errors);
        report.errors = errors;
    }
    Ok(report)
}

/// Verifies an in-memory slice of `AuditEntry` records against the SHA-256 hash chain.
#[must_use]
pub fn verify_entries(entries: &[AuditEntry]) -> AuditVerificationReport {
    let mut errors = Vec::new();
    let mut expected_prev_hash = GENESIS_HASH.to_owned();
    let mut expected_seq = 1u64;
    let mut verified_entries = 0usize;
    let mut last_seq = 0u64;
    let mut head_hash = GENESIS_HASH.to_owned();

    for (idx, entry) in entries.iter().enumerate() {
        let line_number = idx + 1;
        let mut entry_ok = true;

        if idx == 0 && (entry.seq != 1 || entry.prev_hash != GENESIS_HASH) {
            entry_ok = false;
            errors.push(AuditTamperError {
                line_number,
                seq: Some(entry.seq),
                kind: AuditTamperKind::HeadTruncation,
                message: format!(
                    "chain does not start at genesis (seq={}, prev_hash={})",
                    entry.seq, entry.prev_hash
                ),
            });
        } else {
            if entry.seq != expected_seq {
                entry_ok = false;
                errors.push(AuditTamperError {
                    line_number,
                    seq: Some(entry.seq),
                    kind: AuditTamperKind::SequenceGapOrInsertion,
                    message: format!(
                        "expected seq {expected_seq} at line {line_number}, found {}",
                        entry.seq
                    ),
                });
            }
            if entry.prev_hash != expected_prev_hash {
                entry_ok = false;
                errors.push(AuditTamperError {
                    line_number,
                    seq: Some(entry.seq),
                    kind: AuditTamperKind::BrokenHashLink,
                    message: format!(
                        "broken prev_hash link at seq {}: expected {}, found {}",
                        entry.seq, expected_prev_hash, entry.prev_hash
                    ),
                });
            }
        }

        let recomputed = entry.compute_hash();
        if recomputed != entry.entry_hash {
            entry_ok = false;
            errors.push(AuditTamperError {
                line_number,
                seq: Some(entry.seq),
                kind: AuditTamperKind::HashMismatch,
                message: format!(
                    "payload hash mismatch at seq {}: expected {}, stored {}",
                    entry.seq, recomputed, entry.entry_hash
                ),
            });
        }

        if entry_ok {
            verified_entries += 1;
        }
        expected_prev_hash = entry.entry_hash.clone();
        expected_seq = entry.seq.saturating_add(1);
        last_seq = entry.seq;
        head_hash = entry.entry_hash.clone();
    }

    AuditVerificationReport {
        valid: errors.is_empty(),
        verified_entries,
        last_seq,
        head_hash,
        errors,
    }
}

fn read_jsonl_entries(path: &Path) -> Result<Vec<AuditEntry>, SandboxError> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut entries = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        entries.push(serde_json::from_str::<AuditEntry>(&line)?);
    }
    Ok(entries)
}

fn hex_encode(bytes: &[u8]) -> String {
    const LUT: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(LUT[usize::from(b >> 4)] as char);
        out.push(LUT[usize::from(b & 0x0f)] as char);
    }
    out
}
