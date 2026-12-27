//! Error types for Sonic's parallel code checker, linter, and formatter runner.

use std::path::PathBuf;
use thiserror::Error;

/// Errors returned by checker registration, execution, parsing, caching, and fix loops.
#[derive(Debug, Error)]
pub enum CheckerError {
    /// Filesystem or subprocess I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON parsing/serialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// TOML parsing error.
    #[error("TOML error: {0}")]
    Toml(#[from] toml::de::Error),

    /// Invalid custom plain-text output regex.
    #[error("invalid regex for checker '{checker}': {source}")]
    InvalidRegex {
        /// Checker identifier.
        checker: String,
        /// Underlying regex compilation error.
        source: regex::Error,
    },

    /// Requested checker ID is not registered.
    #[error("unknown checker: '{0}'")]
    UnknownChecker(String),

    /// Checker executable could not be found.
    #[error("checker '{checker}' binary '{binary}' was not found on PATH")]
    BinaryNotFound {
        /// Checker identifier.
        checker: String,
        /// Executable name attempted.
        binary: String,
    },

    /// Checker timed out while executing.
    #[error("checker '{checker}' timed out after {timeout_ms}ms")]
    Timeout {
        /// Checker identifier.
        checker: String,
        /// Timeout in milliseconds.
        timeout_ms: u64,
    },

    /// Checker does not support automatic fix-all mode.
    #[error("checker '{0}' does not support automatic fix-all mode")]
    FixNotSupported(String),

    /// Failed to parse checker output in the declared format.
    #[error("failed to parse {format} output from '{checker}': {reason}")]
    ParseOutput {
        /// Checker identifier.
        checker: String,
        /// Expected format name (e.g. `SARIF 2.1.0`, `JSON`).
        format: String,
        /// Detailed failure message.
        reason: String,
    },

    /// Failed to read or write a baseline or cache file.
    #[error("storage error at '{}': {reason}", path.display())]
    Storage {
        /// Target file path.
        path: PathBuf,
        /// Underlying reason.
        reason: String,
    },

    /// Agent/UI fix handler aborted or returned an unrecoverable error during `BuildFixerLoop`.
    #[error("fix agent error: {0}")]
    Agent(String),
}
