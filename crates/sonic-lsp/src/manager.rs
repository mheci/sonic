//! Supervised multi-language LSP manager with lazy start, exponential-backoff restarts, and fallback outlines.

use crate::catalog::ServerCatalog;
use crate::client::LspClient;
use crate::config::{LspProjectConfig, ResolvedServerConfig};
use crate::detect::{
    DetectedServer, detect_all_servers, detect_workspace_root, find_binary_in_path,
};
use crate::error::LspError;
use crate::fallback::extract_document_symbols;
use crate::protocol::{DocumentSymbol, path_to_file_uri};
use crate::telemetry::{LspTelemetry, LspTelemetrySnapshot, ServerState};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

/// Exponential backoff policy governing automatic restarts after server crashes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestartPolicy {
    /// Initial backoff delay after the first crash.
    pub base_delay: Duration,
    /// Upper bound on backoff delay.
    pub max_delay: Duration,
    /// Maximum restart attempts allowed before marking the server as `Failed`.
    pub max_restarts: u32,
}

impl RestartPolicy {
    /// Computes the backoff delay for a 1-indexed crash/restart attempt, or `None` if exhausted.
    #[must_use]
    pub fn backoff_for_attempt(&self, attempt: u32) -> Option<Duration> {
        if attempt == 0 || attempt > self.max_restarts {
            return None;
        }
        let exp = attempt.saturating_sub(1).min(16);
        let factor = 1u64 << exp;
        let base_ms = u64::try_from(self.base_delay.as_millis()).unwrap_or(u64::MAX);
        let cap_ms = u64::try_from(self.max_delay.as_millis()).unwrap_or(u64::MAX);
        let delay_ms = base_ms.saturating_mul(factor).min(cap_ms);
        Some(Duration::from_millis(delay_ms))
    }
}

struct ManagedServerEntry {
    config: ResolvedServerConfig,
    root_dir: PathBuf,
    client: Option<Arc<LspClient>>,
    telemetry: LspTelemetry,
    restart_attempts: u32,
}

/// Manages lifecycle, supervision, telemetry, and fallback outlines across all language servers in a workspace.
pub struct LspManager {
    workspace_root: PathBuf,
    catalog: ServerCatalog,
    config: LspProjectConfig,
    servers: Arc<Mutex<HashMap<String, ManagedServerEntry>>>,
}

impl LspManager {
    /// Creates a new `LspManager`, automatically loading `<workspace_root>/.sonic/lsp.toml` if present.
    pub fn new(workspace_root: impl Into<PathBuf>) -> Result<Self, LspError> {
        let workspace_root = workspace_root.into();
        let config = LspProjectConfig::load_from_workspace(&workspace_root)?;
        Ok(Self::with_config(workspace_root, config))
    }

    /// Creates a new `LspManager` with an explicit `LspProjectConfig`.
    #[must_use]
    pub fn with_config(workspace_root: impl Into<PathBuf>, config: LspProjectConfig) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            catalog: ServerCatalog::new(),
            config,
            servers: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Returns a reference to the built-in server catalog.
    #[must_use]
    pub const fn catalog(&self) -> &ServerCatalog {
        &self.catalog
    }

    /// Returns the loaded project LSP configuration.
    #[must_use]
    pub const fn config(&self) -> &LspProjectConfig {
        &self.config
    }

    /// Returns the workspace root directory.
    #[must_use]
    pub fn workspace_root(&self) -> &Path {
        &self.workspace_root
    }

    /// Scans the host for all catalog language server binaries.
    pub async fn detect_installed_servers(&self, probe_versions: bool) -> Vec<DetectedServer> {
        detect_all_servers(&self.catalog, &self.config, probe_versions).await
    }

    /// Computes the restart policy for a resolved server configuration.
    #[must_use]
    pub fn restart_policy_for(&self, resolved: &ResolvedServerConfig) -> RestartPolicy {
        RestartPolicy {
            base_delay: Duration::from_millis(self.config.restart_base_backoff_ms),
            max_delay: Duration::from_millis(self.config.restart_max_backoff_ms),
            max_restarts: resolved.max_restarts,
        }
    }

    /// Lazily starts (or returns an existing healthy) LSP client for the language handling `file_path`.
    pub async fn ensure_server_for_file(
        &self,
        file_path: &Path,
    ) -> Result<Arc<LspClient>, LspError> {
        let spec = self
            .catalog
            .find_for_path(file_path)
            .ok_or_else(|| LspError::UnknownServer(file_path.display().to_string()))?;
        self.ensure_server_by_name(spec.id, Some(file_path)).await
    }

    /// Lazily starts (or returns an existing healthy) LSP client by server name or alias.
    pub async fn ensure_server_by_name(
        &self,
        name: &str,
        hint_file: Option<&Path>,
    ) -> Result<Arc<LspClient>, LspError> {
        let resolved = self.config.resolve_by_name(&self.catalog, name)?;
        if !resolved.enabled {
            return Err(LspError::ServerDisabled(resolved.server_id));
        }

        // Fast path: reuse an active, healthy server if already started.
        {
            let guard = self.servers.lock().await;
            if let Some(entry) = guard.get(&resolved.server_id)
                && let Some(client) = &entry.client
                && !client.is_closed()
            {
                return Ok(Arc::clone(client));
            }
        }

        let root_dir = resolved.root_dir.clone().unwrap_or_else(|| {
            let anchor = hint_file.unwrap_or(&self.workspace_root);
            detect_workspace_root(anchor, &resolved.root_markers)
        });

        let telemetry = {
            let mut guard = self.servers.lock().await;
            let entry =
                guard
                    .entry(resolved.server_id.clone())
                    .or_insert_with(|| ManagedServerEntry {
                        config: resolved.clone(),
                        root_dir: root_dir.clone(),
                        client: None,
                        telemetry: LspTelemetry::new(&resolved.server_id),
                        restart_attempts: 0,
                    });
            entry.telemetry.clone()
        };

        let Some(binary_path) = resolved
            .candidate_binaries
            .iter()
            .find_map(|bin| find_binary_in_path(bin))
        else {
            telemetry.set_state(ServerState::FallbackOnly, None);
            return Err(LspError::BinaryNotFound {
                server_id: resolved.server_id,
                tried: resolved.candidate_binaries.join(", "),
            });
        };

        let client = Arc::new(LspClient::spawn(
            &resolved.server_id,
            &binary_path,
            &resolved.args,
            &root_dir,
            &resolved.env,
            Duration::from_millis(resolved.request_timeout_ms),
            telemetry.clone(),
        )?);

        client
            .initialize(&root_dir, resolved.initialization_options.clone())
            .await?;
        client.initialized()?;

        {
            let mut guard = self.servers.lock().await;
            if let Some(entry) = guard.get_mut(&resolved.server_id) {
                entry.client = Some(Arc::clone(&client));
                entry.root_dir = root_dir;
                entry.config = resolved.clone();
            }
        }

        self.spawn_crash_supervisor(resolved.server_id.clone(), Arc::clone(&client));
        Ok(client)
    }

    /// Registers a pre-built client (e.g. from `LspClient::from_streams` in tests) under supervision.
    pub async fn register_client(
        &self,
        server_id: impl Into<String>,
        client: Arc<LspClient>,
    ) -> Result<(), LspError> {
        let server_id = server_id.into();
        let resolved = self
            .config
            .resolve_by_name(&self.catalog, &server_id)
            .unwrap_or_else(|_| ResolvedServerConfig {
                server_id: server_id.clone(),
                enabled: true,
                candidate_binaries: vec![server_id.clone()],
                args: Vec::new(),
                env: Default::default(),
                initialization_options: None,
                root_markers: Vec::new(),
                root_dir: Some(self.workspace_root.clone()),
                max_restarts: self.config.default_max_restarts,
                request_timeout_ms: self.config.default_request_timeout_ms,
                pinned_version: None,
            });
        let telemetry = client.telemetry().clone();
        let mut guard = self.servers.lock().await;
        guard.insert(
            server_id,
            ManagedServerEntry {
                config: resolved,
                root_dir: self.workspace_root.clone(),
                client: Some(client),
                telemetry,
                restart_attempts: 0,
            },
        );
        Ok(())
    }

    /// Returns document symbols for `file_path`, using a live LSP server when available and
    /// falling back transparently to the built-in lightweight outline parser otherwise.
    pub async fn document_symbols_with_fallback(
        &self,
        file_path: &Path,
        source: &str,
    ) -> Result<Vec<DocumentSymbol>, LspError> {
        if self.config.auto_start
            && let Ok(client) = self.ensure_server_for_file(file_path).await
        {
            let uri = path_to_file_uri(file_path)?;
            if let Ok(symbols) = client.document_symbol(&uri).await {
                return Ok(symbols);
            }
        }

        if self.config.fallback_outline_enabled {
            return Ok(extract_document_symbols(file_path, source));
        }

        Err(LspError::BinaryNotFound {
            server_id: self
                .catalog
                .find_for_path(file_path)
                .map_or("unknown", |s| s.id)
                .to_owned(),
            tried: "fallback outline disabled".to_owned(),
        })
    }

    /// Returns telemetry snapshots for all tracked language servers.
    pub async fn telemetry_snapshots(&self) -> Vec<LspTelemetrySnapshot> {
        let guard = self.servers.lock().await;
        guard
            .values()
            .map(|entry| {
                entry.telemetry.sample_process_memory();
                entry.telemetry.snapshot()
            })
            .collect()
    }

    /// Gracefully shuts down all managed language servers.
    pub async fn shutdown_all(&self) {
        let clients: Vec<Arc<LspClient>> = {
            let mut guard = self.servers.lock().await;
            guard
                .values_mut()
                .filter_map(|entry| entry.client.take())
                .collect()
        };
        for client in clients {
            let _ = client.shutdown().await;
        }
    }

    fn spawn_crash_supervisor(&self, server_id: String, client: Arc<LspClient>) {
        let servers = Arc::clone(&self.servers);
        let base_delay = Duration::from_millis(self.config.restart_base_backoff_ms);
        let max_delay = Duration::from_millis(self.config.restart_max_backoff_ms);
        let mut closed_rx = client.closed_watch();

        tokio::spawn(async move {
            while !*closed_rx.borrow() {
                if closed_rx.changed().await.is_err() {
                    break;
                }
            }

            let restart_plan = {
                let mut guard = servers.lock().await;
                let Some(entry) = guard.get_mut(&server_id) else {
                    return;
                };
                // Ignore expected shutdowns.
                if entry.client.is_none()
                    || entry.telemetry.snapshot().state == ServerState::Stopped
                {
                    return;
                }
                entry.restart_attempts += 1;
                let policy = RestartPolicy {
                    base_delay,
                    max_delay,
                    max_restarts: entry.config.max_restarts,
                };
                match policy.backoff_for_attempt(entry.restart_attempts) {
                    Some(delay) => {
                        entry.telemetry.set_state(ServerState::Restarting, None);
                        entry.telemetry.record_restart();
                        Some((
                            delay,
                            entry.config.clone(),
                            entry.root_dir.clone(),
                            entry.telemetry.clone(),
                        ))
                    }
                    None => {
                        entry.telemetry.set_state(ServerState::Failed, None);
                        entry.client = None;
                        None
                    }
                }
            };

            let Some((delay, cfg, root_dir, telemetry)) = restart_plan else {
                return;
            };

            tokio::time::sleep(delay).await;

            let Some(binary_path) = cfg
                .candidate_binaries
                .iter()
                .find_map(|bin| find_binary_in_path(bin))
            else {
                telemetry.set_state(ServerState::FallbackOnly, None);
                return;
            };

            if let Ok(restarted) = LspClient::spawn(
                &cfg.server_id,
                &binary_path,
                &cfg.args,
                &root_dir,
                &cfg.env,
                Duration::from_millis(cfg.request_timeout_ms),
                telemetry.clone(),
            ) {
                let restarted = Arc::new(restarted);
                if restarted
                    .initialize(&root_dir, cfg.initialization_options.clone())
                    .await
                    .is_ok()
                    && restarted.initialized().is_ok()
                {
                    let mut guard = servers.lock().await;
                    if let Some(entry) = guard.get_mut(&server_id) {
                        entry.client = Some(restarted);
                    }
                    return;
                }
            }

            telemetry.set_state(ServerState::Failed, None);
        });
    }
}
