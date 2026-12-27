//! Unified diagnostic schema shared across all checkers, formatters, agent loops, and UI views.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Normalized diagnostic severity across linters, typecheckers, formatters, and security scanners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    /// Blocking compilation, type, security, or lint error.
    Error,
    /// Non-blocking warning or style violation.
    Warning,
    /// Informational finding or suggestion.
    Info,
    /// Low-priority hint or formatting notice.
    Hint,
}

impl Severity {
    /// Parses a severity token emitted by SARIF, ESLint, Clippy, GCC/Clang, or custom tools.
    #[must_use]
    pub fn from_token(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "error" | "err" | "fatal" | "critical" | "high" | "blocker" | "2" => Self::Error,
            "warning" | "warn" | "medium" | "major" | "convention" | "refactor" | "1" => {
                Self::Warning
            }
            "info" | "information" | "note" | "low" | "minor" => Self::Info,
            "hint" | "style" | "none" | "0" => Self::Hint,
            _ => Self::Warning,
        }
    }
}

/// Unified diagnostic item fed into Sonic's agent `BuildFixerLoop` and GUI problem panel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    /// Path to the diagnosed file (workspace-relative when possible).
    pub file: PathBuf,
    /// 1-based line number (`0` when file-level).
    pub line: u32,
    /// 1-based column number (`0` when line-level or unknown).
    pub col: u32,
    /// Normalized severity level.
    pub severity: Severity,
    /// Checker-specific rule or diagnostic code (e.g. `clippy::unwrap_used`, `E501`, `SC2086`).
    pub code: Option<String>,
    /// Canonical checker identifier (e.g. `"ruff"`, `"clippy"`, `"semgrep"`).
    pub checker: String,
    /// Human-readable diagnostic explanation.
    pub message: String,
    /// Optional suggested fix or autofix command hint.
    pub fix_hint: Option<String>,
}

impl Diagnostic {
    /// Constructs a new `Diagnostic`.
    #[must_use]
    pub fn new(
        file: impl Into<PathBuf>,
        line: u32,
        col: u32,
        severity: Severity,
        checker: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            file: file.into(),
            line,
            col,
            severity,
            code: None,
            checker: checker.into(),
            message: message.into(),
            fix_hint: None,
        }
    }

    /// Attaches an optional checker rule/error code.
    #[must_use]
    pub fn with_code(mut self, code: Option<String>) -> Self {
        self.code = code;
        self
    }

    /// Attaches an optional fix hint or autofix suggestion.
    #[must_use]
    pub fn with_fix_hint(mut self, fix_hint: Option<String>) -> Self {
        self.fix_hint = fix_hint;
        self
    }

    /// Computes a deterministic SHA-256 fingerprint stable across platforms for baseline and delta matching.
    ///
    /// Uses normalized forward-slash path, checker ID, rule code, and trimmed message so minor
    /// line-number shifts don't needlessly break suppressions when combined with line-agnostic matching,
    /// while still disambiguating distinct rules in the same file.
    #[must_use]
    pub fn fingerprint(&self) -> String {
        let mut hasher = Sha256::new();
        let norm_path = normalize_path_key(&self.file);
        hasher.update(self.checker.as_bytes());
        hasher.update(b"\0");
        hasher.update(norm_path.as_bytes());
        hasher.update(b"\0");
        if let Some(code) = &self.code {
            hasher.update(code.as_bytes());
        }
        hasher.update(b"\0");
        hasher.update(self.message.trim().as_bytes());
        hex_encode(&hasher.finalize())
    }

    /// Returns a path normalized to workspace-relative forward slashes when under `workspace_root`.
    #[must_use]
    pub fn normalize_to_workspace(mut self, workspace_root: &Path) -> Self {
        if let Ok(rel) = self.file.strip_prefix(workspace_root) {
            self.file = rel.to_path_buf();
        }
        self
    }
}

/// Normalizes a filesystem path into a canonical forward-slash string key.
#[must_use]
pub fn normalize_path_key(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    raw.strip_prefix("./").unwrap_or(&raw).to_owned()
}

/// Lowercase hexadecimal encoder for SHA-256 digests.
#[must_use]
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
