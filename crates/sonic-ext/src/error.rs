//! Typed error definitions for Sonic's runtime extensibility subsystem.

use std::path::PathBuf;
use thiserror::Error;

/// Result alias for `sonic-ext` operations.
pub type ExtResult<T> = Result<T, ExtError>;

/// Errors produced across theme/layout parsing, UI DSL validation, agent `ui.*`
/// tools, filesystem hot-reloading, Rhai scripts, and WASM plugins.
#[derive(Debug, Error)]
pub enum ExtError {
    #[error("I/O error at {path}: {source}")]
    IoPath {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("TOML parse error: {0}")]
    TomlDe(#[from] toml::de::Error),

    #[error("TOML serialization error: {0}")]
    TomlSer(#[from] toml::ser::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Filesystem watcher error: {0}")]
    Notify(#[from] notify::Error),

    #[error("Theme not found: '{0}'")]
    ThemeNotFound(String),

    #[error("Plugin not found: '{0}'")]
    PluginNotFound(String),

    #[error("Plugin '{0}' is currently disabled")]
    PluginDisabled(String),

    #[error("Custom panel not found: '{0}'")]
    PanelNotFound(String),

    #[error("Unknown UI control tool: '{0}'")]
    UnknownTool(String),

    #[error("Invalid arguments for tool '{tool}': {message}")]
    InvalidToolArguments { tool: String, message: String },

    #[error("Validation error: {0}")]
    Validation(String),

    #[error("Capability '{capability}' denied for plugin '{plugin_id}'")]
    CapabilityDenied {
        plugin_id: String,
        capability: String,
    },

    #[error("Rhai error in '{plugin_id}': {message}")]
    RhaiError { plugin_id: String, message: String },

    #[error("WASM error in '{plugin_id}': {message}")]
    WasmError { plugin_id: String, message: String },
}

impl ExtError {
    pub fn io_path(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::IoPath {
            path: path.into(),
            source,
        }
    }
}
