//! Error types for the Sonic managed LSP engine.

use std::path::PathBuf;
use thiserror::Error;

/// Errors returned by LSP discovery, transport, protocol, and supervision operations.
#[derive(Debug, Error)]
pub enum LspError {
    /// I/O error on process stdio, filesystem, or framing streams.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization/deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// TOML configuration parsing error.
    #[error("TOML config error: {0}")]
    Toml(#[from] toml::de::Error),

    /// Malformed Content-Length framing header or oversized frame.
    #[error("LSP transport framing error: {0}")]
    Framing(String),

    /// Remote language server returned a JSON-RPC error object.
    #[error("JSON-RPC error ({code}): {message}")]
    Rpc {
        /// JSON-RPC numeric error code.
        code: i64,
        /// Human-readable error description.
        message: String,
        /// Optional structured error data payload.
        data: Option<serde_json::Value>,
    },

    /// Request did not receive a response within the configured timeout.
    #[error("LSP request '{method}' timed out after {timeout_ms}ms")]
    Timeout {
        /// LSP method name.
        method: String,
        /// Timeout in milliseconds.
        timeout_ms: u64,
    },

    /// Language server binary was not found on PATH or configured override path.
    #[error("language server '{server_id}' binary not found (tried: {tried})")]
    BinaryNotFound {
        /// Canonical server identifier.
        server_id: String,
        /// Comma-separated list of attempted binary names/paths.
        tried: String,
    },

    /// Unknown language server identifier or unsupported language.
    #[error("unknown language server: {0}")]
    UnknownServer(String),

    /// Language server is disabled in `.sonic/lsp.toml`.
    #[error("language server '{0}' is disabled by project configuration")]
    ServerDisabled(String),

    /// Transport closed or server process crashed unexpectedly.
    #[error("language server '{server_id}' disconnected: {reason}")]
    Disconnected {
        /// Canonical server identifier.
        server_id: String,
        /// Reason for disconnection.
        reason: String,
    },

    /// Failed to convert between filesystem path and `file://` URI.
    #[error("invalid file URI or path '{path}': {reason}")]
    InvalidUri {
        /// Original path or URI string.
        path: String,
        /// Reason for failure.
        reason: String,
    },

    /// Configuration file error at a specific path.
    #[error("failed to load LSP config at '{}': {reason}", path.display())]
    ConfigLoad {
        /// Path to the `.sonic/lsp.toml` file.
        path: PathBuf,
        /// Underlying failure reason.
        reason: String,
    },
}
