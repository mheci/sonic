use std::path::PathBuf;
use thiserror::Error;

/// Unified error type for `sonic-sandbox`.
#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("path escapes sandbox jail: {path}")]
    PathEscape { path: PathBuf },

    #[error("path denied by sandbox policy ({rule}): {path}")]
    PathDenied { path: PathBuf, rule: String },

    #[error("command denied by sandbox policy: {reason}")]
    CommandDenied { reason: String },

    #[error("operation rejected by approval gate: {reason}")]
    ApprovalDenied { reason: String },

    #[error("command timed out after {timeout_ms} ms")]
    Timeout { timeout_ms: u64 },

    #[error("file edit failed: {0}")]
    EditFailed(String),

    #[error("invalid sandbox configuration: {0}")]
    InvalidConfig(String),

    #[error("OS isolation error: {0}")]
    Isolation(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("glob pattern error: {0}")]
    Glob(#[from] globset::Error),

    #[error("regex error: {0}")]
    Regex(#[from] regex::Error),

    #[error("TOML parse error: {0}")]
    Toml(#[from] toml::de::Error),
}
