//! Per-project `.sonic/lsp.toml` configuration and override loader.

use crate::catalog::{ServerCatalog, ServerSpec};
use crate::error::LspError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Relative path from a workspace root to the project LSP override file.
pub const PROJECT_LSP_CONFIG_REL: &str = ".sonic/lsp.toml";

/// Top-level `.sonic/lsp.toml` configuration structure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LspProjectConfig {
    /// Lazily start servers on first touched file of a language.
    pub auto_start: bool,
    /// Maximum number of concurrent managed LSP server processes.
    pub max_concurrent_servers: usize,
    /// Base delay (ms) for exponential backoff when restarting a crashed server.
    pub restart_base_backoff_ms: u64,
    /// Maximum backoff cap (ms) between restart attempts.
    pub restart_max_backoff_ms: u64,
    /// Maximum automatic restarts before marking a server as failed.
    pub default_max_restarts: u32,
    /// Default JSON-RPC request timeout in milliseconds.
    pub default_request_timeout_ms: u64,
    /// Enable built-in lightweight outline parser fallback when no LSP binary is available.
    pub fallback_outline_enabled: bool,
    /// Per-server overrides keyed by canonical server ID or alias (e.g. `[servers.clangd]`).
    pub servers: BTreeMap<String, ServerOverride>,
}

impl Default for LspProjectConfig {
    fn default() -> Self {
        Self {
            auto_start: true,
            max_concurrent_servers: 8,
            restart_base_backoff_ms: 500,
            restart_max_backoff_ms: 30_000,
            default_max_restarts: 5,
            default_request_timeout_ms: 15_000,
            fallback_outline_enabled: true,
            servers: BTreeMap::new(),
        }
    }
}

/// Per-server override settings in `.sonic/lsp.toml`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerOverride {
    /// Explicitly enable or disable this server for the workspace.
    pub enabled: Option<bool>,
    /// Override binary executable name or absolute path.
    pub command: Option<String>,
    /// Replace default arguments when set.
    pub args: Option<Vec<String>>,
    /// Append extra arguments after default (or overridden) arguments.
    pub extra_args: Vec<String>,
    /// Environment variables injected into the spawned LSP process.
    pub env: BTreeMap<String, String>,
    /// Custom `initializationOptions` JSON payload forwarded during `initialize`.
    pub initialization_options: Option<serde_json::Value>,
    /// Additional root markers prepended ahead of the catalog defaults.
    pub root_markers: Vec<String>,
    /// Optional explicit workspace root override.
    pub root_dir: Option<PathBuf>,
    /// Optional per-server restart limit override.
    pub max_restarts: Option<u32>,
    /// Optional per-server request timeout override in milliseconds.
    pub request_timeout_ms: Option<u64>,
    /// Optional pinned server version metadata for reproducible setups.
    pub pinned_version: Option<String>,
}

/// Effective launch settings after merging a catalog `ServerSpec` with any `.sonic/lsp.toml` override.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedServerConfig {
    /// Canonical server identifier.
    pub server_id: String,
    /// Whether the server is enabled.
    pub enabled: bool,
    /// Ordered list of candidate binary names/paths to resolve.
    pub candidate_binaries: Vec<String>,
    /// Command-line arguments passed to the server.
    pub args: Vec<String>,
    /// Extra environment variables.
    pub env: BTreeMap<String, String>,
    /// Optional `initializationOptions` sent in `initialize`.
    pub initialization_options: Option<serde_json::Value>,
    /// Workspace root marker files in priority order.
    pub root_markers: Vec<String>,
    /// Explicit root directory override, if configured.
    pub root_dir: Option<PathBuf>,
    /// Maximum restarts allowed before giving up.
    pub max_restarts: u32,
    /// Request timeout in milliseconds.
    pub request_timeout_ms: u64,
    /// Optional pinned version string.
    pub pinned_version: Option<String>,
}

impl LspProjectConfig {
    /// Parses a TOML string into an `LspProjectConfig`.
    pub fn from_toml_str(content: &str) -> Result<Self, LspError> {
        Ok(toml::from_str(content)?)
    }

    /// Loads `<workspace_root>/.sonic/lsp.toml` if present, returning defaults when missing.
    pub fn load_from_workspace(workspace_root: &Path) -> Result<Self, LspError> {
        let config_path = workspace_root.join(PROJECT_LSP_CONFIG_REL);
        if !config_path.exists() {
            return Ok(Self::default());
        }
        let raw = std::fs::read_to_string(&config_path).map_err(|err| LspError::ConfigLoad {
            path: config_path.clone(),
            reason: err.to_string(),
        })?;
        toml::from_str(&raw).map_err(|err| LspError::ConfigLoad {
            path: config_path,
            reason: err.to_string(),
        })
    }

    /// Looks up a per-server override matching either the spec's canonical ID or any alias.
    #[must_use]
    pub fn override_for(&self, spec: &ServerSpec) -> Option<&ServerOverride> {
        if let Some(exact) = self.servers.get(spec.id) {
            return Some(exact);
        }
        for (key, value) in &self.servers {
            if spec.matches_name(key) {
                return Some(value);
            }
        }
        None
    }

    /// Resolves effective launch configuration for a built-in catalog spec.
    #[must_use]
    pub fn resolve_spec(&self, spec: &ServerSpec) -> ResolvedServerConfig {
        let ov = self.override_for(spec);
        let enabled = ov.and_then(|o| o.enabled).unwrap_or(true);

        let mut candidate_binaries = Vec::new();
        if let Some(cmd) = ov.and_then(|o| o.command.as_ref()) {
            candidate_binaries.push(cmd.clone());
        } else {
            for bin in spec.candidate_binaries() {
                candidate_binaries.push(bin.to_owned());
            }
        }

        let mut args: Vec<String> = match ov.and_then(|o| o.args.as_ref()) {
            Some(custom) => custom.clone(),
            None => spec.default_args.iter().map(|s| (*s).to_owned()).collect(),
        };
        if let Some(extra) = ov.map(|o| &o.extra_args) {
            args.extend(extra.iter().cloned());
        }

        let mut root_markers = Vec::new();
        if let Some(custom_markers) = ov.map(|o| &o.root_markers) {
            root_markers.extend(custom_markers.iter().cloned());
        }
        root_markers.extend(spec.root_markers.iter().map(|m| (*m).to_owned()));

        ResolvedServerConfig {
            server_id: spec.id.to_owned(),
            enabled,
            candidate_binaries,
            args,
            env: ov.map(|o| o.env.clone()).unwrap_or_default(),
            initialization_options: ov.and_then(|o| o.initialization_options.clone()),
            root_markers,
            root_dir: ov.and_then(|o| o.root_dir.clone()),
            max_restarts: ov
                .and_then(|o| o.max_restarts)
                .unwrap_or(self.default_max_restarts),
            request_timeout_ms: ov
                .and_then(|o| o.request_timeout_ms)
                .unwrap_or(self.default_request_timeout_ms),
            pinned_version: ov.and_then(|o| o.pinned_version.clone()),
        }
    }

    /// Resolves effective configuration for either a built-in server or a custom entry declared in `.sonic/lsp.toml`.
    pub fn resolve_by_name(
        &self,
        catalog: &ServerCatalog,
        name: &str,
    ) -> Result<ResolvedServerConfig, LspError> {
        if let Some(spec) = catalog.find_by_name(name) {
            return Ok(self.resolve_spec(spec));
        }
        if let Some(ov) = self.servers.get(name) {
            let cmd = ov
                .command
                .clone()
                .ok_or_else(|| LspError::UnknownServer(name.to_owned()))?;
            let mut args = ov.args.clone().unwrap_or_default();
            args.extend(ov.extra_args.iter().cloned());
            return Ok(ResolvedServerConfig {
                server_id: name.to_owned(),
                enabled: ov.enabled.unwrap_or(true),
                candidate_binaries: vec![cmd],
                args,
                env: ov.env.clone(),
                initialization_options: ov.initialization_options.clone(),
                root_markers: ov.root_markers.clone(),
                root_dir: ov.root_dir.clone(),
                max_restarts: ov.max_restarts.unwrap_or(self.default_max_restarts),
                request_timeout_ms: ov
                    .request_timeout_ms
                    .unwrap_or(self.default_request_timeout_ms),
                pinned_version: ov.pinned_version.clone(),
            });
        }
        Err(LspError::UnknownServer(name.to_owned()))
    }
}
