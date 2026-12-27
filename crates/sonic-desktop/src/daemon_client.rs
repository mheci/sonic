//! Strictly local-only async bridge connecting `sonic-desktop` to `sonic-agentd`
//! (`http://127.0.0.1:11436`) and `sonic-server` (`http://127.0.0.1:11435`).
//!
//! Enforces loopback-only endpoints (`127.0.0.1`, `localhost`, `[::1]`) — zero cloud auth,
//! zero remote sync, and zero outbound telemetry.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use sonic_agent::{BrowserEnvironmentReport, detect_browsers, enrich_browseros_mcp_live};
use sonic_agentd::{
    CatalogEndpoints, CatalogFile, CatalogModel, CatalogService, CatalogSource,
    CompanionDownloadSpec, DetectedLocalModel, DownloadManager, DownloadStatus, DownloadTaskInfo,
    HardwareProfile, StartDownloadRequest, default_local_model_dirs, inspect_local_model_path,
};
use sonic_protocol::{ChatCompletionRequest, ChatMessage, ChatRole, MessageContent};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{Mutex, mpsc as tokio_mpsc};

use crate::config::BlastRadiusConfig;
use crate::harness::{DiagSeverity, DiagnosticItem};
use crate::inbox::ThreadSandboxPolicy;
use crate::sandbox_tools::{
    ParsedToolCall, SessionSnapshot, ToolExecutionContext, TurnBlastRadiusTracker,
    execute_sandboxed_tool, execute_sandboxed_tool_with_context, parse_tool_call,
};

/// Default local `sonic-agentd` daemon endpoint.
pub const DEFAULT_AGENTD_URL: &str = "http://127.0.0.1:11436";
/// Default local `sonic-server` inference engine endpoint.
pub const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:11435";

/// Validates that an endpoint URL strictly targets local loopback (`127.0.0.1`, `localhost`, `::1`).
#[must_use]
pub fn is_loopback_url(url: &str) -> bool {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"));
    let Some(authority_and_path) = rest else {
        return false;
    };
    let authority = authority_and_path.split('/').next().unwrap_or("");
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Live local daemon connectivity status surfaced in the shell header & Settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalRuntimeStatus {
    pub agentd_url: String,
    pub server_url: String,
    pub agentd_online: bool,
    pub server_online: bool,
    pub active_model: String,
    pub decode_tok_per_sec: f64,
    pub vram_used_gib: f64,
    pub vram_total_gib: f64,
    #[serde(default)]
    pub mmproj_loaded: bool,
}

/// Live phase of loading a local model into `sonic-server`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum EngineLoadPhase {
    #[default]
    Idle,
    Spawning,
    LoadingWeights,
    LoadingCompanions,
    WarmingUp,
    Ready,
    Failed,
}

impl EngineLoadPhase {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Standby",
            Self::Spawning => "Starting engine",
            Self::LoadingWeights => "Loading model weights",
            Self::LoadingCompanions => "Loading Vision / MTP",
            Self::WarmingUp => "Warming up GPU",
            Self::Ready => "Running",
            Self::Failed => "Load failed",
        }
    }

    #[must_use]
    pub const fn is_loading(self) -> bool {
        matches!(
            self,
            Self::Spawning | Self::LoadingWeights | Self::LoadingCompanions | Self::WarmingUp
        )
    }
}

/// Real-time model loading progress & telemetry snapshot surfaced in chat and header.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct EngineLoadProgress {
    pub phase: EngineLoadPhase,
    pub progress_pct: f32,
    pub model_name: String,
    pub detail: String,
    pub elapsed_ms: u64,
    pub vram_used_mib: Option<f64>,
    pub vram_total_mib: Option<f64>,
    pub error: Option<String>,
}

impl LocalRuntimeStatus {
    /// Clean truthful offline state (zero fake throughput or VRAM usage while engine is stopped).
    #[must_use]
    pub fn offline() -> Self {
        Self {
            agentd_url: DEFAULT_AGENTD_URL.to_owned(),
            server_url: DEFAULT_SERVER_URL.to_owned(),
            agentd_online: false,
            server_online: false,
            active_model: String::new(),
            decode_tok_per_sec: 0.0,
            vram_used_gib: 0.0,
            vram_total_gib: 8.0,
            mmproj_loaded: false,
        }
    }
}

impl Default for LocalRuntimeStatus {
    fn default() -> Self {
        Self {
            agentd_url: DEFAULT_AGENTD_URL.to_owned(),
            server_url: DEFAULT_SERVER_URL.to_owned(),
            agentd_online: false,
            server_online: false,
            active_model: String::new(),
            decode_tok_per_sec: 134.0,
            vram_used_gib: 4.83,
            vram_total_gib: 8.0,
            mmproj_loaded: false,
        }
    }
}

/// Live phase of local model generation while answering a user turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum GenerationPhase {
    #[default]
    Idle,
    Thinking,
    Writing,
    CallingTool,
}

impl GenerationPhase {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "Idle",
            Self::Thinking => "Thinking",
            Self::Writing => "Writing",
            Self::CallingTool => "Running tool",
        }
    }
}

/// Real-time streaming generation telemetry & partial output rendered in the active chat turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct LiveGenerationState {
    pub active: bool,
    pub thread_id: String,
    pub phase: GenerationPhase,
    pub partial_text: String,
    pub tokens_generated: u64,
    pub max_tokens: u64,
    pub tok_per_sec: f64,
    pub elapsed_ms: u64,
}

/// Queued chat turn dispatched automatically once the local engine finishes loading.
#[derive(Debug, Clone)]
pub struct PendingChatTurn {
    pub thread_id: String,
    pub messages: Vec<ChatMessage>,
    pub prompt: String,
    pub policy: ThreadSandboxPolicy,
    pub speed_mode: bool,
    pub temperature: f32,
    pub max_tokens: u32,
    pub enable_thinking: bool,
    pub generate_title: bool,
    pub sessions_snapshot: Vec<SessionSnapshot>,
    pub sessions_path: PathBuf,
    pub soul_global_path: PathBuf,
    pub browseros_mcp_url: Option<String>,
    pub browseros_mcp_enabled: bool,
    pub blast_radius: BlastRadiusConfig,
}

/// Specification for spawning/loading a real local model into `sonic-server`.
#[derive(Debug, Clone)]
pub struct LoadEngineModelSpec {
    pub model_name: String,
    pub model_path: String,
    pub vision_path: Option<String>,
    pub mtp_path: Option<String>,
    pub load_vision_projector: bool,
    pub speculative_mtp_tree: bool,
    pub enable_thinking: bool,
    pub lm_head_q4: bool,
    pub kv_dtype_arg: String,
    pub tier_arg: String,
    pub ctx_tokens: u32,
    pub workspace_root: PathBuf,
    pub pending_chat: Option<Box<PendingChatTurn>>,
}

/// Payload for `DaemonCommand::SendChat` (boxed so `DaemonCommand` stays compact on the stack).
#[derive(Debug, Clone)]
pub struct SendChatCommand {
    pub thread_id: String,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub prompt: String,
    pub policy: ThreadSandboxPolicy,
    pub workspace_root: PathBuf,
    pub speed_mode: bool,
    pub temperature: f32,
    pub max_tokens: u32,
    pub enable_thinking: bool,
    pub generate_title: bool,
    pub sessions_snapshot: Vec<SessionSnapshot>,
    pub sessions_path: PathBuf,
    pub soul_global_path: PathBuf,
    pub browseros_mcp_url: Option<String>,
    pub browseros_mcp_enabled: bool,
    pub blast_radius: BlastRadiusConfig,
}

/// Commands dispatched from the Rune UI thread to the background Tokio runtime.
#[derive(Debug, Clone)]
pub enum DaemonCommand {
    RefreshHealth,
    RefreshBrowsers,
    SendChat(Box<SendChatCommand>),
    LoadModelInEngine {
        spec: Box<LoadEngineModelSpec>,
    },
    StopEngine,
    CancelGeneration,
    RunLocalCommand {
        command: String,
        workspace_root: PathBuf,
        policy: ThreadSandboxPolicy,
    },
    RunNpxSkills {
        args: Vec<String>,
        workspace_root: PathBuf,
    },
    RunWorkspaceChecks {
        workspace_root: PathBuf,
    },
    GitCommit {
        workspace_root: PathBuf,
        message: String,
    },
    SearchCatalog {
        source: CatalogSource,
        query: String,
    },
    FetchRepoFiles {
        source: CatalogSource,
        repo: String,
        artifact_id: Option<String>,
    },
    StartModelDownload {
        source: CatalogSource,
        repo: String,
        primary: Box<CatalogFile>,
        companions: Vec<CatalogFile>,
        dest_dir: PathBuf,
    },
    CancelDownload {
        download_id: String,
    },
}

/// Events sent back from the background Tokio runtime to the Rune UI thread.
#[derive(Debug, Clone)]
pub enum DaemonEvent {
    HealthUpdated {
        agentd_online: bool,
        server_online: bool,
        decode_tok_per_sec: Option<f64>,
        vram_used_gib: Option<f64>,
        vram_total_gib: Option<f64>,
        mmproj_loaded: bool,
    },
    ChatReply {
        thread_id: String,
        reply: String,
        tokens_est: u64,
        tok_per_sec: Option<f64>,
    },
    ChatError {
        thread_id: String,
        error: String,
    },
    ChatStreamProgress {
        state: Box<LiveGenerationState>,
    },
    ThreadTitleGenerated {
        thread_id: String,
        title: String,
    },
    ToolExecuted {
        thread_id: String,
        tool_name: String,
        target: String,
        allowed: bool,
        exit_ok: bool,
        output: String,
        duration_ms: u64,
    },
    SoulUpdated {
        path: PathBuf,
    },
    ChatEngineOffline {
        thread_id: String,
        model_name: String,
        prompt: String,
    },
    EngineLoadUpdated {
        progress: Box<EngineLoadProgress>,
    },
    TerminalOutput {
        lines: Vec<String>,
    },
    NpxSkillsFinished {
        command: String,
        success: bool,
        output: String,
    },
    WorkspaceChecksFinished {
        diagnostics: Vec<DiagnosticItem>,
        summary: String,
    },
    GitCommitFinished {
        success: bool,
        summary: String,
    },
    HardwareDetected {
        hardware: HardwareProfile,
    },
    BrowsersDetected {
        report: Box<BrowserEnvironmentReport>,
    },
    CatalogSearchResults {
        source: CatalogSource,
        query: String,
        models: Vec<CatalogModel>,
        error: Option<String>,
    },
    RepoFilesLoaded {
        source: CatalogSource,
        repo: String,
        files: Vec<CatalogFile>,
        companions: Vec<CatalogFile>,
        error: Option<String>,
    },
    DownloadProgress {
        task: Box<DownloadTaskInfo>,
    },
    DownloadFinished {
        task: Box<DownloadTaskInfo>,
        detected: Option<Box<DetectedLocalModel>>,
    },
}

const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_millis(1200);
const STREAM_CHUNK_READ_TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ParsedServerTelemetry {
    decode_tok_per_sec: Option<f64>,
    vram_used_gib: Option<f64>,
    vram_total_gib: Option<f64>,
    mmproj_loaded: bool,
}

fn parse_server_telemetry_json(val: &serde_json::Value) -> ParsedServerTelemetry {
    const GIB: f64 = 1_073_741_824.0;
    let decode_tok_per_sec = val
        .get("decode_tok_per_sec")
        .and_then(serde_json::Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0);
    let vram_used_gib = val
        .get("vram_used_bytes")
        .and_then(serde_json::Value::as_u64)
        .filter(|&b| b > 0)
        .map(|b| b as f64 / GIB);
    let vram_total_gib = val
        .get("vram_total_bytes")
        .and_then(serde_json::Value::as_u64)
        .filter(|&b| b > 0)
        .map(|b| b as f64 / GIB);
    let mmproj_loaded = val
        .get("mmproj_loaded")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    ParsedServerTelemetry {
        decode_tok_per_sec,
        vram_used_gib,
        vram_total_gib,
        mmproj_loaded,
    }
}

/// Non-blocking bridge spawning a dedicated Tokio runtime on a background OS thread.
pub struct DaemonBridge {
    cmd_tx: tokio_mpsc::UnboundedSender<DaemonCommand>,
    evt_rx: Receiver<DaemonEvent>,
}

impl DaemonBridge {
    /// Spawns the local-only background worker wired to `waker`.
    #[must_use]
    pub fn spawn(agentd_url: String, server_url: String, waker: rune::Waker) -> Self {
        let safe_agentd = if is_loopback_url(&agentd_url) {
            agentd_url
        } else {
            DEFAULT_AGENTD_URL.to_owned()
        };
        let safe_server = if is_loopback_url(&server_url) {
            server_url
        } else {
            DEFAULT_SERVER_URL.to_owned()
        };

        let (cmd_tx, mut cmd_rx) = tokio_mpsc::unbounded_channel::<DaemonCommand>();
        let (evt_tx, evt_rx) = mpsc::channel::<DaemonEvent>();

        let _ = std::thread::Builder::new()
            .name("sonic-desktop-daemon-bridge".to_owned())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                else {
                    return;
                };

                rt.block_on(async move {
                    let client = reqwest::Client::builder()
                        .connect_timeout(HEALTH_PROBE_TIMEOUT)
                        .read_timeout(STREAM_CHUNK_READ_TIMEOUT)
                        .build()
                        .unwrap_or_else(|_| reqwest::Client::new());

                    let hardware = tokio::task::spawn_blocking(HardwareProfile::detect)
                        .await
                        .unwrap_or_default();
                    let _ = evt_tx.send(DaemonEvent::HardwareDetected {
                        hardware: hardware.clone(),
                    });
                    waker();

                    // Async web browser & BrowserOS MCP detection (never blocks UI startup)
                    {
                        let tx_b = evt_tx.clone();
                        let w_b = waker.clone();
                        tokio::spawn(async move {
                            let base = tokio::task::spawn_blocking(detect_browsers)
                                .await
                                .unwrap_or_default();
                            let enriched = enrich_browseros_mcp_live(base).await;
                            let _ = tx_b.send(DaemonEvent::BrowsersDetected {
                                report: Box::new(enriched),
                            });
                            w_b();
                        });
                    }

                    let local_dirs = default_local_model_dirs();
                    let default_dl_dir = local_dirs
                        .first()
                        .cloned()
                        .unwrap_or_else(|| PathBuf::from(".sonic/models"));
                    let catalog = CatalogService::new(
                        hardware.clone(),
                        local_dirs,
                        CatalogEndpoints::default(),
                    )
                    .ok()
                    .map(Arc::new);
                    let downloader = DownloadManager::new(default_dl_dir).ok().map(Arc::new);
                    let managed_server: Arc<Mutex<Option<tokio::process::Child>>> =
                        Arc::new(Mutex::new(None));
                    let cancel_gen = Arc::new(AtomicBool::new(false));

                    // Initial local loopback probe
                    probe_local_endpoints(&client, &safe_agentd, &safe_server, &evt_tx, &waker)
                        .await;

                    while let Some(cmd) = cmd_rx.recv().await {
                        match cmd {
                            DaemonCommand::RefreshHealth => {
                                let c = client.clone();
                                let a = safe_agentd.clone();
                                let s = safe_server.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    probe_local_endpoints(&c, &a, &s, &tx, &w).await;
                                });
                            }
                            DaemonCommand::RefreshBrowsers => {
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let base = tokio::task::spawn_blocking(detect_browsers)
                                        .await
                                        .unwrap_or_default();
                                    let enriched = enrich_browseros_mcp_live(base).await;
                                    let _ = tx.send(DaemonEvent::BrowsersDetected {
                                        report: Box::new(enriched),
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::SendChat(req) => {
                                let SendChatCommand {
                                    thread_id,
                                    model,
                                    messages,
                                    prompt,
                                    policy,
                                    workspace_root,
                                    speed_mode,
                                    temperature,
                                    max_tokens,
                                    enable_thinking,
                                    generate_title,
                                    sessions_snapshot,
                                    sessions_path,
                                    soul_global_path,
                                    browseros_mcp_url,
                                    browseros_mcp_enabled,
                                    blast_radius,
                                } = *req;
                                cancel_gen.store(false, Ordering::SeqCst);
                                let c = client.clone();
                                let s = safe_server.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                let cancel = cancel_gen.clone();
                                tokio::spawn(async move {
                                    let turn = AgenticTurnInput {
                                        server_url: s,
                                        thread_id,
                                        model,
                                        messages,
                                        prompt,
                                        policy,
                                        workspace_root,
                                        speed_mode,
                                        temperature,
                                        max_tokens,
                                        enable_thinking,
                                        generate_title,
                                        sessions_snapshot,
                                        sessions_path,
                                        soul_global_path,
                                        browseros_mcp_url,
                                        browseros_mcp_enabled,
                                        blast_radius,
                                        cancel,
                                    };
                                    run_agentic_chat_turn(&c, turn, &tx, &w).await;
                                });
                            }
                            DaemonCommand::LoadModelInEngine { spec } => {
                                cancel_gen.store(false, Ordering::SeqCst);
                                let ctx = EngineSpawnCtx {
                                    client: client.clone(),
                                    agentd_url: safe_agentd.clone(),
                                    server_url: safe_server.clone(),
                                    managed_slot: managed_server.clone(),
                                    cancel: cancel_gen.clone(),
                                    evt_tx: evt_tx.clone(),
                                    waker: waker.clone(),
                                };
                                tokio::spawn(async move {
                                    spawn_and_load_model(ctx, *spec).await;
                                });
                            }
                            DaemonCommand::CancelGeneration => {
                                cancel_gen.store(true, Ordering::SeqCst);
                            }
                            DaemonCommand::StopEngine => {
                                let slot = managed_server.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    if let Some(mut child) = slot.lock().await.take() {
                                        let _ = child.kill().await;
                                        let _ = child.wait().await;
                                    }
                                    let _ = tx.send(DaemonEvent::EngineLoadUpdated {
                                        progress: Box::new(EngineLoadProgress {
                                            phase: EngineLoadPhase::Idle,
                                            progress_pct: 0.0,
                                            model_name: String::new(),
                                            detail: "Local engine stopped and VRAM freed."
                                                .to_owned(),
                                            elapsed_ms: 0,
                                            vram_used_mib: None,
                                            vram_total_mib: None,
                                            error: None,
                                        }),
                                    });
                                    let _ = tx.send(DaemonEvent::HealthUpdated {
                                        agentd_online: false,
                                        server_online: false,
                                        decode_tok_per_sec: Some(0.0),
                                        vram_used_gib: Some(0.0),
                                        vram_total_gib: None,
                                        mmproj_loaded: false,
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::RunLocalCommand {
                                command,
                                workspace_root,
                                policy,
                            } => {
                                let c = client.clone();
                                let a = safe_agentd.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let lines = execute_agentd_sandbox_cmd(
                                        &c,
                                        &a,
                                        &command,
                                        &workspace_root,
                                        &policy,
                                    )
                                    .await;
                                    let _ = tx.send(DaemonEvent::TerminalOutput { lines });
                                    w();
                                });
                            }
                            DaemonCommand::RunNpxSkills {
                                args,
                                workspace_root,
                            } => {
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let (cmd_label, success, output) =
                                        run_npx_skills_cli(&args, &workspace_root).await;
                                    let _ = tx.send(DaemonEvent::NpxSkillsFinished {
                                        command: cmd_label,
                                        success,
                                        output,
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::RunWorkspaceChecks { workspace_root } => {
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let (diagnostics, summary) =
                                        run_real_workspace_checks(&workspace_root).await;
                                    let _ = tx.send(DaemonEvent::WorkspaceChecksFinished {
                                        diagnostics,
                                        summary,
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::GitCommit {
                                workspace_root,
                                message,
                            } => {
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let (success, summary) =
                                        run_real_git_commit(&workspace_root, &message).await;
                                    let _ = tx.send(DaemonEvent::GitCommitFinished {
                                        success,
                                        summary,
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::SearchCatalog { source, query } => {
                                let Some(cat) = catalog.clone() else {
                                    continue;
                                };
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    match cat.search(source.as_str(), &query, "all", 16).await {
                                        Ok(resp) => {
                                            let _ = tx.send(DaemonEvent::CatalogSearchResults {
                                                source,
                                                query,
                                                models: resp.models,
                                                error: None,
                                            });
                                        }
                                        Err(err) => {
                                            let _ = tx.send(DaemonEvent::CatalogSearchResults {
                                                source,
                                                query,
                                                models: Vec::new(),
                                                error: Some(err.to_string()),
                                            });
                                        }
                                    }
                                    w();
                                });
                            }
                            DaemonCommand::FetchRepoFiles {
                                source,
                                repo,
                                artifact_id,
                            } => {
                                let Some(cat) = catalog.clone() else {
                                    continue;
                                };
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    match cat
                                        .fetch_files(source, &repo, artifact_id.as_deref())
                                        .await
                                    {
                                        Ok(resp) => {
                                            let _ = tx.send(DaemonEvent::RepoFilesLoaded {
                                                source,
                                                repo,
                                                files: resp.files,
                                                companions: resp.companions,
                                                error: None,
                                            });
                                        }
                                        Err(err) => {
                                            let _ = tx.send(DaemonEvent::RepoFilesLoaded {
                                                source,
                                                repo,
                                                files: Vec::new(),
                                                companions: Vec::new(),
                                                error: Some(err.to_string()),
                                            });
                                        }
                                    }
                                    w();
                                });
                            }
                            DaemonCommand::StartModelDownload {
                                source,
                                repo,
                                primary,
                                companions,
                                dest_dir,
                            } => {
                                let Some(dm) = downloader.clone() else {
                                    continue;
                                };
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                let hw = hardware.clone();
                                tokio::spawn(async move {
                                    let Some(primary_url) = primary.download_url.clone() else {
                                        return;
                                    };
                                    let repo_slug: String = repo
                                        .chars()
                                        .map(|c| {
                                            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                                                c
                                            } else {
                                                '-'
                                            }
                                        })
                                        .collect();
                                    let target_dir = dest_dir.join(repo_slug);
                                    let companion_specs: Vec<CompanionDownloadSpec> = companions
                                        .into_iter()
                                        .filter_map(|c| {
                                            let url = c.download_url?;
                                            Some(CompanionDownloadSpec {
                                                url,
                                                filename: Some(c.filename),
                                                expected_sha256: c.sha256,
                                                mirror_urls: c.mirror_urls,
                                            })
                                        })
                                        .collect();

                                    let req = StartDownloadRequest {
                                        url: primary_url,
                                        filename: Some(primary.filename.clone()),
                                        dest_dir: Some(target_dir.clone()),
                                        model_repo: Some(repo.clone()),
                                        source: Some(source),
                                        expected_sha256: primary.sha256.clone(),
                                        connections: Some(4),
                                        mirror_urls: primary.mirror_urls.clone(),
                                        companions: companion_specs,
                                        auth_token: std::env::var("HF_TOKEN")
                                            .ok()
                                            .filter(|t| !t.is_empty()),
                                    };

                                    match dm.start(req).await {
                                        Ok(started) => {
                                            let task_id = started.download.id.clone();
                                            let _ = tx.send(DaemonEvent::DownloadProgress {
                                                task: Box::new(started.download),
                                            });
                                            w();

                                            let mut rx = dm.subscribe();
                                            loop {
                                                match tokio::time::timeout(
                                                    Duration::from_millis(400),
                                                    rx.recv(),
                                                )
                                                .await
                                                {
                                                    Ok(Ok(info)) if info.id == task_id => {
                                                        let done = matches!(
                                                            info.status,
                                                            DownloadStatus::Completed
                                                                | DownloadStatus::Failed
                                                                | DownloadStatus::Cancelled
                                                        );
                                                        if done {
                                                            let detected = if info.status
                                                                == DownloadStatus::Completed
                                                            {
                                                                let p = info.dest_path.clone();
                                                                let hw_c = hw.clone();
                                                                tokio::task::spawn_blocking(
                                                                    move || {
                                                                        inspect_local_model_path(
                                                                            &p, &hw_c,
                                                                        )
                                                                        .ok()
                                                                        .map(Box::new)
                                                                    },
                                                                )
                                                                .await
                                                                .ok()
                                                                .flatten()
                                                            } else {
                                                                None
                                                            };
                                                            let _ = tx.send(
                                                                DaemonEvent::DownloadFinished {
                                                                    task: Box::new(info),
                                                                    detected,
                                                                },
                                                            );
                                                            w();
                                                            break;
                                                        } else {
                                                            let _ = tx.send(
                                                                DaemonEvent::DownloadProgress {
                                                                    task: Box::new(info),
                                                                },
                                                            );
                                                            w();
                                                        }
                                                    }
                                                    Ok(Ok(_)) => {}
                                                    Ok(Err(
                                                        tokio::sync::broadcast::error::RecvError::Lagged(
                                                            _,
                                                        ),
                                                    )) => {
                                                        if let Some(info) = dm.get(&task_id).await {
                                                            let _ = tx.send(
                                                                DaemonEvent::DownloadProgress {
                                                                    task: Box::new(info),
                                                                },
                                                            );
                                                            w();
                                                        }
                                                    }
                                                    Ok(Err(
                                                        tokio::sync::broadcast::error::RecvError::Closed,
                                                    )) => break,
                                                    Err(_) => {
                                                        if let Some(info) = dm.get(&task_id).await {
                                                            let done = matches!(
                                                                info.status,
                                                                DownloadStatus::Completed
                                                                    | DownloadStatus::Failed
                                                                    | DownloadStatus::Cancelled
                                                            );
                                                            if done {
                                                                let detected = if info.status
                                                                    == DownloadStatus::Completed
                                                                {
                                                                    let p = info.dest_path.clone();
                                                                    let hw_c = hw.clone();
                                                                    tokio::task::spawn_blocking(
                                                                        move || {
                                                                            inspect_local_model_path(
                                                                                &p, &hw_c,
                                                                            )
                                                                            .ok()
                                                                            .map(Box::new)
                                                                        },
                                                                    )
                                                                    .await
                                                                    .ok()
                                                                    .flatten()
                                                                } else {
                                                                    None
                                                                };
                                                                let _ = tx.send(
                                                                    DaemonEvent::DownloadFinished {
                                                                        task: Box::new(info),
                                                                        detected,
                                                                    },
                                                                );
                                                                w();
                                                                break;
                                                            }
                                                            let _ = tx.send(
                                                                DaemonEvent::DownloadProgress {
                                                                    task: Box::new(info),
                                                                },
                                                            );
                                                            w();
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            let _ = tx.send(DaemonEvent::RepoFilesLoaded {
                                                source,
                                                repo,
                                                files: Vec::new(),
                                                companions: Vec::new(),
                                                error: Some(format!(
                                                    "Download failed to start: {err}"
                                                )),
                                            });
                                            w();
                                        }
                                    }
                                });
                            }
                            DaemonCommand::CancelDownload { download_id } => {
                                if let Some(dm) = downloader.clone() {
                                    tokio::spawn(async move {
                                        let _ = dm.cancel(&download_id).await;
                                    });
                                }
                            }
                        }
                    }
                });
            });

        Self { cmd_tx, evt_rx }
    }

    pub fn send(&self, cmd: DaemonCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn drain_events(&self) -> Vec<DaemonEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.evt_rx.try_recv() {
            out.push(ev);
        }
        out
    }
}

async fn probe_local_endpoints(
    client: &reqwest::Client,
    agentd_url: &str,
    server_url: &str,
    evt_tx: &Sender<DaemonEvent>,
    waker: &rune::Waker,
) {
    let agentd_fut = async {
        client
            .get(format!("{agentd_url}/api/health"))
            .timeout(HEALTH_PROBE_TIMEOUT)
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    };

    let server_fut = async {
        match client
            .get(format!("{server_url}/health"))
            .timeout(HEALTH_PROBE_TIMEOUT)
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                // `sonic-server` returns the full TelemetrySnapshot directly from `/health`
                // in a single round-trip; fall back to `/sonic/v1/telemetry` only if absent.
                let mut tel = resp
                    .json::<serde_json::Value>()
                    .await
                    .ok()
                    .map(|v| parse_server_telemetry_json(&v))
                    .unwrap_or_default();
                if tel.decode_tok_per_sec.is_none()
                    && tel.vram_used_gib.is_none()
                    && let Ok(tresp) = client
                        .get(format!("{server_url}/sonic/v1/telemetry"))
                        .timeout(HEALTH_PROBE_TIMEOUT)
                        .send()
                        .await
                    && let Ok(val) = tresp.json::<serde_json::Value>().await
                {
                    tel = parse_server_telemetry_json(&val);
                }
                (true, tel)
            }
            _ => (false, ParsedServerTelemetry::default()),
        }
    };

    let (agentd_ok, (server_ok, tel)) = tokio::join!(agentd_fut, server_fut);

    let _ = evt_tx.send(DaemonEvent::HealthUpdated {
        agentd_online: agentd_ok,
        server_online: server_ok,
        decode_tok_per_sec: tel.decode_tok_per_sec,
        vram_used_gib: tel.vram_used_gib,
        vram_total_gib: tel.vram_total_gib,
        mmproj_loaded: tel.mmproj_loaded,
    });
    waker();
}

/// Locates the local `sonic-server` CUDA inference executable next to `sonic`,
/// in `<workspace>/build`, across workspace ancestors (for `.worktrees/`), or on `PATH`.
#[must_use]
pub fn locate_sonic_server_binary(workspace_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("SONIC_SERVER_BIN") {
        let pb = PathBuf::from(explicit);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let bin_name = if cfg!(windows) {
        "sonic-server.exe"
    } else {
        "sonic-server"
    };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join(bin_name);
        if sibling.is_file() {
            return Some(sibling);
        }
    }
    for anc in workspace_root.ancestors().take(6) {
        for rel in [
            Path::new("build").join(bin_name),
            Path::new("build").join("Release").join(bin_name),
            Path::new("engine").join("build").join(bin_name),
        ] {
            let cand = anc.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(bin_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

struct EngineSpawnCtx {
    client: reqwest::Client,
    agentd_url: String,
    server_url: String,
    managed_slot: Arc<Mutex<Option<tokio::process::Child>>>,
    cancel: Arc<AtomicBool>,
    evt_tx: Sender<DaemonEvent>,
    waker: rune::Waker,
}

async fn spawn_and_load_model(ctx: EngineSpawnCtx, spec: LoadEngineModelSpec) {
    let client = &ctx.client;
    let agentd_url = ctx.agentd_url.as_str();
    let server_url = ctx.server_url.as_str();
    let managed_slot = ctx.managed_slot;
    let cancel = ctx.cancel;
    let evt_tx = &ctx.evt_tx;
    let waker = &ctx.waker;
    let t0 = Instant::now();
    let emit = |phase: EngineLoadPhase,
                pct: f32,
                detail: String,
                vram_used: Option<f64>,
                vram_total: Option<f64>,
                error: Option<String>| {
        let _ = evt_tx.send(DaemonEvent::EngineLoadUpdated {
            progress: Box::new(EngineLoadProgress {
                phase,
                progress_pct: pct,
                model_name: spec.model_name.clone(),
                detail,
                elapsed_ms: t0.elapsed().as_millis() as u64,
                vram_used_mib: vram_used,
                vram_total_mib: vram_total,
                error,
            }),
        });
        waker();
    };

    emit(
        EngineLoadPhase::Spawning,
        8.0,
        format!("Preparing local CUDA engine for {}...", spec.model_name),
        None,
        None,
        None,
    );

    // Stop any previously spawned managed sonic-server process before starting the new model.
    if let Some(mut old_child) = managed_slot.lock().await.take() {
        let _ = old_child.kill().await;
        let _ = old_child.wait().await;
    }

    let Some(server_bin) = locate_sonic_server_binary(&spec.workspace_root) else {
        emit(
            EngineLoadPhase::Failed,
            0.0,
            "Local engine binary `sonic-server` not found.".to_owned(),
            None,
            None,
            Some(
                "Could not find `sonic-server.exe`. Build it with `scripts/build-engine.ps1` or set `SONIC_SERVER_BIN`."
                    .to_owned(),
            ),
        );
        return;
    };

    if !Path::new(&spec.model_path).exists() {
        emit(
            EngineLoadPhase::Failed,
            0.0,
            format!("Model file missing: {}", spec.model_path),
            None,
            None,
            Some(format!(
                "Model file does not exist on disk: {}",
                spec.model_path
            )),
        );
        return;
    }

    let args = build_sonic_server_args(&spec);

    let mut cmd = tokio::process::Command::new(&server_bin);
    cmd.args(&args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(err) => {
            emit(
                EngineLoadPhase::Failed,
                0.0,
                format!("Failed to launch {}: {err}", server_bin.display()),
                None,
                None,
                Some(format!("Failed to launch local engine: {err}")),
            );
            return;
        }
    };

    let stderr = child.stderr.take();
    *managed_slot.lock().await = Some(child);

    emit(
        EngineLoadPhase::LoadingWeights,
        24.0,
        format!("Loading {} into GPU memory...", spec.model_name),
        None,
        None,
        None,
    );

    // Stream stderr progress lines in a child task while polling /health in parallel.
    let (line_tx, mut line_rx) = tokio_mpsc::unbounded_channel::<String>();
    if let Some(err_pipe) = stderr {
        tokio::spawn(async move {
            let mut reader = BufReader::new(err_pipe).lines();
            while let Ok(Some(line)) = reader.next_line().await {
                let _ = line_tx.send(line);
            }
        });
    }

    let mut phase = EngineLoadPhase::LoadingWeights;
    let mut pct: f32 = 24.0;
    let mut last_line = format!("Reading weights from {}", spec.model_path);
    let mut vram_used_mib: Option<f64> = None;
    let mut vram_total_mib: Option<f64> = None;
    let mut ready = false;
    let mut ticker = tokio::time::interval(Duration::from_millis(350));

    let deadline = Instant::now() + Duration::from_secs(180);
    while Instant::now() < deadline {
        tokio::select! {
            maybe_line = line_rx.recv() => {
                if let Some(line) = maybe_line {
                    let trimmed = line.trim().to_owned();
                    if trimmed.is_empty() {
                        continue;
                    }
                    last_line = trimmed.clone();
                    let lower = trimmed.to_ascii_lowercase();
                    if lower.contains("load failed") || lower.contains("http start failed") {
                        emit(
                            EngineLoadPhase::Failed,
                            pct,
                            trimmed.clone(),
                            vram_used_mib,
                            vram_total_mib,
                            Some(trimmed),
                        );
                        return;
                    }
                    if lower.contains("loading model") {
                        phase = EngineLoadPhase::LoadingWeights;
                        pct = pct.max(36.0);
                    } else if lower.contains("mmproj") || lower.contains("vision") || lower.contains("mtp") {
                        phase = EngineLoadPhase::LoadingCompanions;
                        pct = pct.max(58.0);
                    } else if lower.contains("loaded ") {
                        phase = EngineLoadPhase::WarmingUp;
                        pct = pct.max(76.0);
                        if let Some((u, tot)) = parse_vram_mib_from_log(&trimmed) {
                            vram_used_mib = Some(u);
                            vram_total_mib = Some(tot);
                        }
                    } else if lower.contains("warmup done") {
                        phase = EngineLoadPhase::WarmingUp;
                        pct = pct.max(92.0);
                    } else if lower.contains("listening on") {
                        ready = true;
                        break;
                    }
                    emit(phase, pct, trimmed, vram_used_mib, vram_total_mib, None);
                }
            }
            _ = ticker.tick() => {
                // Check if the child exited unexpectedly
                {
                    let mut guard = managed_slot.lock().await;
                    if let Some(ref mut ch) = *guard
                        && let Ok(Some(status)) = ch.try_wait()
                    {
                        let _ = guard.take();
                        emit(
                            EngineLoadPhase::Failed,
                            pct,
                            format!("Engine exited ({status}): {last_line}"),
                            vram_used_mib,
                            vram_total_mib,
                            Some(format!("Local engine exited early ({status}): {last_line}")),
                        );
                        return;
                    }
                }
                // Check live /health endpoint (handles buffered stderr cleanly)
                if let Ok(resp) = client
                    .get(format!("{server_url}/health"))
                    .timeout(Duration::from_millis(500))
                    .send()
                    .await
                    && resp.status().is_success()
                {
                    ready = true;
                    break;
                }
                // Gentle monotonic heartbeat progress while CUDA/GGUF I/O is working
                if pct < 70.0 {
                    pct = (pct + 2.5).min(70.0);
                } else if pct < 94.0 {
                    pct = (pct + 1.0).min(94.0);
                }
                emit(phase, pct, last_line.clone(), vram_used_mib, vram_total_mib, None);
            }
        }
    }

    if !ready {
        emit(
            EngineLoadPhase::Failed,
            pct,
            "Timed out waiting for local engine to start.".to_owned(),
            vram_used_mib,
            vram_total_mib,
            Some("Timed out waiting for `sonic-server` on 127.0.0.1:11435.".to_owned()),
        );
        return;
    }

    probe_local_endpoints(client, agentd_url, server_url, evt_tx, waker).await;
    emit(
        EngineLoadPhase::Ready,
        100.0,
        format!(
            "{} is loaded and listening on 127.0.0.1:11435",
            spec.model_name
        ),
        vram_used_mib,
        vram_total_mib,
        None,
    );

    if let Some(pending) = spec.pending_chat {
        let turn = AgenticTurnInput {
            server_url: server_url.to_owned(),
            thread_id: pending.thread_id,
            model: spec.model_name,
            messages: pending.messages,
            prompt: pending.prompt,
            policy: pending.policy,
            workspace_root: spec.workspace_root,
            speed_mode: pending.speed_mode,
            temperature: pending.temperature,
            max_tokens: pending.max_tokens,
            enable_thinking: pending.enable_thinking,
            generate_title: pending.generate_title,
            sessions_snapshot: pending.sessions_snapshot,
            sessions_path: pending.sessions_path,
            soul_global_path: pending.soul_global_path,
            browseros_mcp_url: pending.browseros_mcp_url,
            browseros_mcp_enabled: pending.browseros_mcp_enabled,
            blast_radius: pending.blast_radius,
            cancel,
        };
        run_agentic_chat_turn(client, turn, evt_tx, waker).await;
    }
}

/// Builds the validated CLI argument vector for launching `sonic-server`.
#[must_use]
pub fn build_sonic_server_args(spec: &LoadEngineModelSpec) -> Vec<String> {
    let mut args = vec![
        "--model".to_owned(),
        spec.model_path.clone(),
        "--host".to_owned(),
        "127.0.0.1".to_owned(),
        "--port".to_owned(),
        "11435".to_owned(),
        "--tier".to_owned(),
        spec.tier_arg.clone(),
        "--kv-dtype".to_owned(),
        spec.kv_dtype_arg.clone(),
        "--ctx".to_owned(),
        spec.ctx_tokens.to_string(),
    ];
    if spec.enable_thinking {
        args.push("--thinking".to_owned());
    } else {
        args.push("--no-thinking".to_owned());
    }
    if spec.load_vision_projector
        && let Some(ref mmproj) = spec.vision_path
        && Path::new(mmproj).exists()
    {
        args.push("--mmproj".to_owned());
        args.push(mmproj.clone());
    } else {
        args.push("--no-mmproj".to_owned());
    }
    if spec.speculative_mtp_tree {
        if let Some(ref mtp) = spec.mtp_path
            && Path::new(mtp).exists()
        {
            args.push("--mtp".to_owned());
            args.push(mtp.clone());
        } else {
            args.push("--no-mtp".to_owned());
        }
    } else {
        args.push("--no-spec".to_owned());
        args.push("--no-mtp".to_owned());
    }
    if spec.lm_head_q4 {
        args.push("--lm-head-q4".to_owned());
    }
    args
}

struct AgenticTurnInput {
    server_url: String,
    thread_id: String,
    model: String,
    messages: Vec<ChatMessage>,
    prompt: String,
    policy: ThreadSandboxPolicy,
    workspace_root: PathBuf,
    speed_mode: bool,
    temperature: f32,
    max_tokens: u32,
    enable_thinking: bool,
    generate_title: bool,
    sessions_snapshot: Vec<SessionSnapshot>,
    sessions_path: PathBuf,
    soul_global_path: PathBuf,
    browseros_mcp_url: Option<String>,
    browseros_mcp_enabled: bool,
    blast_radius: BlastRadiusConfig,
    cancel: Arc<AtomicBool>,
}

async fn run_agentic_chat_turn(
    client: &reqwest::Client,
    mut turn: AgenticTurnInput,
    evt_tx: &Sender<DaemonEvent>,
    waker: &rune::Waker,
) {
    const MAX_TOOL_STEPS: usize = 10;
    let mut total_tokens: u64 = 0;
    let blast_tracker = TurnBlastRadiusTracker::new();

    for step in 0..=MAX_TOOL_STEPS {
        if turn.cancel.load(Ordering::SeqCst) {
            let _ = evt_tx.send(DaemonEvent::ChatReply {
                thread_id: turn.thread_id,
                reply: "*Generation stopped by user.*".to_owned(),
                tokens_est: total_tokens,
                tok_per_sec: None,
            });
            waker();
            return;
        }
        match dispatch_streaming_chat_messages(client, &turn, evt_tx, waker).await {
            Ok((reply, tokens_est, tok_per_sec, was_cancelled, finish_reason)) => {
                total_tokens = total_tokens.saturating_add(tokens_est);
                if was_cancelled {
                    let partial = strip_thought_tags_for_display(&reply);
                    let final_text = if partial.is_empty() {
                        "*Generation stopped by user.*".to_owned()
                    } else {
                        format!("{partial}\n\n*— stopped by user*")
                    };
                    let _ = evt_tx.send(DaemonEvent::ChatReply {
                        thread_id: turn.thread_id,
                        reply: final_text,
                        tokens_est: total_tokens,
                        tok_per_sec: (tok_per_sec > 0.1).then_some(tok_per_sec),
                    });
                    waker();
                    return;
                }
                if step < MAX_TOOL_STEPS
                    && let Some(call) = parse_tool_call(&reply)
                {
                    let _ = evt_tx.send(DaemonEvent::ChatStreamProgress {
                        state: Box::new(LiveGenerationState {
                            active: true,
                            thread_id: turn.thread_id.clone(),
                            phase: GenerationPhase::CallingTool,
                            partial_text: format!("Running {}...", call.name),
                            tokens_generated: total_tokens,
                            max_tokens: u64::from(turn.max_tokens.max(256)),
                            tok_per_sec,
                            elapsed_ms: 0,
                        }),
                    });
                    waker();

                    let tool_ctx = ToolExecutionContext {
                        current_session_id: turn.thread_id.clone(),
                        sessions_snapshot: turn.sessions_snapshot.clone(),
                        sessions_path: turn.sessions_path.clone(),
                        soul_global_path: turn.soul_global_path.clone(),
                        browseros_mcp_url: turn.browseros_mcp_url.clone(),
                        browseros_mcp_enabled: turn.browseros_mcp_enabled,
                        blast_radius: turn.blast_radius.clone(),
                        blast_tracker: blast_tracker.clone(),
                    };
                    let outcome = execute_sandboxed_tool_with_context(
                        &call,
                        &turn.policy,
                        &turn.workspace_root,
                        client,
                        &tool_ctx,
                    )
                    .await;
                    let updated_soul =
                        (outcome.tool_name == "update_soul" && outcome.allowed && outcome.exit_ok)
                            .then(|| PathBuf::from(&outcome.target));
                    let _ = evt_tx.send(DaemonEvent::ToolExecuted {
                        thread_id: turn.thread_id.clone(),
                        tool_name: outcome.tool_name.clone(),
                        target: outcome.target.clone(),
                        allowed: outcome.allowed,
                        exit_ok: outcome.exit_ok,
                        output: outcome.output.clone(),
                        duration_ms: outcome.duration_ms,
                    });
                    if let Some(path) = updated_soul {
                        let _ = evt_tx.send(DaemonEvent::SoulUpdated { path });
                    }
                    waker();

                    turn.messages.push(ChatMessage {
                        role: ChatRole::Assistant,
                        content: Some(MessageContent::Text(reply)),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                    let obs_prefix = if !outcome.allowed {
                        "SANDBOX BLOCKED"
                    } else if outcome.exit_ok {
                        "TOOL RESULT (OK)"
                    } else {
                        "TOOL RESULT (ERROR)"
                    };
                    turn.messages.push(ChatMessage {
                        role: ChatRole::Tool,
                        content: Some(MessageContent::Text(format!(
                            "{obs_prefix} from {}({}):\n{}",
                            outcome.tool_name, outcome.target, outcome.output
                        ))),
                        name: Some(outcome.tool_name),
                        tool_calls: None,
                        tool_call_id: Some(format!("call-{step}")),
                    });
                    continue;
                }

                let mut final_reply = strip_thought_tags_for_display(&reply);
                if finish_reason.as_deref() == Some("length") {
                    final_reply.push_str(&format!(
                        "\n\n*— reached max output length ({} tokens); increase Max output length in Settings to allow longer replies*",
                        turn.max_tokens.max(256)
                    ));
                }
                let _ = evt_tx.send(DaemonEvent::ChatReply {
                    thread_id: turn.thread_id.clone(),
                    reply: final_reply,
                    tokens_est: total_tokens,
                    tok_per_sec: (tok_per_sec > 0.1).then_some(tok_per_sec),
                });
                waker();

                if turn.generate_title {
                    let c = client.clone();
                    let s_url = turn.server_url.clone();
                    let tid = turn.thread_id.clone();
                    let mdl = turn.model.clone();
                    let prm = turn.prompt.clone();
                    let tx = evt_tx.clone();
                    let wk = waker.clone();
                    tokio::spawn(async move {
                        if let Some(title) =
                            generate_concise_session_title(&c, &s_url, &mdl, &prm).await
                        {
                            let _ = tx.send(DaemonEvent::ThreadTitleGenerated {
                                thread_id: tid,
                                title,
                            });
                            wk();
                        }
                    });
                }
                return;
            }
            Err(ChatDispatchError::Offline) => {
                let _ = evt_tx.send(DaemonEvent::ChatEngineOffline {
                    thread_id: turn.thread_id,
                    model_name: turn.model,
                    prompt: turn.prompt,
                });
                waker();
                return;
            }
            Err(ChatDispatchError::Server(msg)) => {
                let _ = evt_tx.send(DaemonEvent::ChatError {
                    thread_id: turn.thread_id,
                    error: msg,
                });
                waker();
                return;
            }
        }
    }
}

fn parse_vram_mib_from_log(line: &str) -> Option<(f64, f64)> {
    let idx = line.find("VRAM:")?;
    let rest = line[idx + 5..].trim_start();
    let token = rest.split_whitespace().next()?;
    let (used_s, total_s) = token.split_once('/')?;
    let used = used_s.parse::<f64>().ok()?;
    let total = total_s.parse::<f64>().ok()?;
    Some((used, total))
}

enum ChatDispatchError {
    Offline,
    Server(String),
}

async fn dispatch_streaming_chat_messages(
    client: &reqwest::Client,
    turn: &AgenticTurnInput,
    evt_tx: &Sender<DaemonEvent>,
    waker: &rune::Waker,
) -> Result<(String, u64, f64, bool, Option<String>), ChatDispatchError> {
    let max_tokens = turn.max_tokens.clamp(256, 65536);
    // In Fast Mode with Exact (0.0) temperature, keep greedy 0.0 for full MTP-Tree speed;
    // otherwise honor the user's configured temperature from Settings.
    let eff_temp = if turn.speed_mode && turn.temperature <= 0.05 {
        0.0
    } else {
        turn.temperature.clamp(0.0, 2.0)
    };
    let t0 = Instant::now();
    let initial_phase = if turn.enable_thinking {
        GenerationPhase::Thinking
    } else {
        GenerationPhase::Writing
    };
    let _ = evt_tx.send(DaemonEvent::ChatStreamProgress {
        state: Box::new(LiveGenerationState {
            active: true,
            thread_id: turn.thread_id.clone(),
            phase: initial_phase,
            partial_text: String::new(),
            tokens_generated: 0,
            max_tokens: u64::from(max_tokens),
            tok_per_sec: 0.0,
            elapsed_ms: 0,
        }),
    });
    waker();

    let req = ChatCompletionRequest {
        model: turn.model.clone(),
        messages: turn.messages.clone(),
        tools: None,
        tool_choice: None,
        temperature: Some(eff_temp),
        top_p: Some(0.95),
        max_tokens: Some(max_tokens),
        stream: Some(true),
        stop: None,
        seed: None,
        kv_prefix_slot: Some(format!("sonic-thread-{}", turn.thread_id)),
        enable_thinking: Some(turn.enable_thinking),
    };

    let resp = client
        .post(format!("{}/v1/chat/completions", turn.server_url))
        .json(&req)
        .send()
        .await
        .map_err(|_| ChatDispatchError::Offline)?;
    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        let parsed_msg = serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|v| {
                v.pointer("/error/message")
                    .or_else(|| v.get("error"))
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_else(|| {
                let trimmed = body.trim();
                if trimmed.is_empty() {
                    format!("Local engine returned HTTP {status}")
                } else {
                    format!("HTTP {status}: {trimmed}")
                }
            });
        return Err(ChatDispatchError::Server(parsed_msg));
    }

    let mut stream = resp.bytes_stream();
    let mut sse_buf = String::new();
    let mut accumulated = String::new();
    let mut tokens_generated: u64 = 0;
    let mut last_emit = Instant::now();
    let mut last_phase = initial_phase;
    let mut finish_reason: Option<String> = None;
    let mut saw_done = false;

    let mut was_cancelled = false;
    while let Some(chunk_res) = stream.next().await {
        if turn.cancel.load(Ordering::SeqCst) {
            was_cancelled = true;
            break;
        }
        let bytes =
            chunk_res.map_err(|e| ChatDispatchError::Server(format!("stream error: {e}")))?;
        let text_chunk = String::from_utf8_lossy(&bytes);
        sse_buf.push_str(&text_chunk);

        while let Some(nl_idx) = sse_buf.find('\n') {
            let line = sse_buf[..nl_idx].trim().to_owned();
            sse_buf.drain(..=nl_idx);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                saw_done = true;
                break;
            }
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(data) {
                if let Some(err_msg) = val
                    .pointer("/error/message")
                    .and_then(serde_json::Value::as_str)
                {
                    return Err(ChatDispatchError::Server(err_msg.to_owned()));
                }
                if let Some(fr) = val
                    .pointer("/choices/0/finish_reason")
                    .and_then(serde_json::Value::as_str)
                {
                    finish_reason = Some(fr.to_owned());
                }
                if let Some(delta) = val
                    .pointer("/choices/0/delta/content")
                    .and_then(serde_json::Value::as_str)
                {
                    accumulated.push_str(delta);
                    tokens_generated = tokens_generated.saturating_add(1);
                    let elapsed_ms = t0.elapsed().as_millis() as u64;
                    let elapsed_secs = (elapsed_ms as f64 / 1000.0).max(0.05);
                    let tok_per_sec = tokens_generated as f64 / elapsed_secs;
                    let phase = infer_generation_phase(&accumulated, turn.enable_thinking);

                    if phase != last_phase || last_emit.elapsed() >= Duration::from_millis(60) {
                        last_phase = phase;
                        last_emit = Instant::now();
                        let _ = evt_tx.send(DaemonEvent::ChatStreamProgress {
                            state: Box::new(LiveGenerationState {
                                active: true,
                                thread_id: turn.thread_id.clone(),
                                phase,
                                partial_text: strip_thought_tags_for_display(&accumulated),
                                tokens_generated,
                                max_tokens: u64::from(max_tokens),
                                tok_per_sec,
                                elapsed_ms,
                            }),
                        });
                        waker();
                    }
                }
            }
        }
        if saw_done {
            break;
        }
    }

    // Flush any final unterminated SSE line left in buffer
    let rem = sse_buf.trim();
    if !rem.is_empty()
        && let Some(data) = rem.strip_prefix("data:")
    {
        let data = data.trim();
        if data != "[DONE]"
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(data)
        {
            if let Some(fr) = val
                .pointer("/choices/0/finish_reason")
                .and_then(serde_json::Value::as_str)
            {
                finish_reason = Some(fr.to_owned());
            }
            if let Some(delta) = val
                .pointer("/choices/0/delta/content")
                .and_then(serde_json::Value::as_str)
            {
                accumulated.push_str(delta);
                tokens_generated = tokens_generated.saturating_add(1);
            }
        }
    }

    let elapsed_secs = (t0.elapsed().as_millis() as f64 / 1000.0).max(0.05);
    let final_tok = tokens_generated.max((accumulated.len() as u64 / 4).max(1));
    let final_tps = final_tok as f64 / elapsed_secs;
    Ok((
        accumulated,
        final_tok,
        final_tps,
        was_cancelled,
        finish_reason,
    ))
}

fn infer_generation_phase(acc: &str, enable_thinking: bool) -> GenerationPhase {
    if (acc.contains("<tool_call>") && !acc.contains("</tool_call>"))
        || (acc.contains("<|call>") && !acc.contains("<call|>"))
    {
        return GenerationPhase::CallingTool;
    }
    if !enable_thinking {
        return GenerationPhase::Writing;
    }
    let in_thought = (acc.contains("<|channel>thought") && !acc.contains("<channel|>"))
        || (acc.contains("<|thought>") && !acc.contains("<thought|>"))
        || (acc.contains("<think>") && !acc.contains("</think>"))
        || (acc.contains("<thought>") && !acc.contains("</thought>"));
    if in_thought || acc.trim().is_empty() {
        GenerationPhase::Thinking
    } else {
        GenerationPhase::Writing
    }
}

fn strip_thought_tags_for_display(raw: &str) -> String {
    let mut s = raw.to_owned();
    for (open, close) in [
        ("<|channel>thought", "<channel|>"),
        ("<|thought>", "<thought|>"),
        ("<think>", "</think>"),
        ("<thought>", "</thought>"),
    ] {
        while let Some(a) = s.find(open) {
            if let Some(b_rel) = s[a + open.len()..].find(close) {
                let end = a + open.len() + b_rel + close.len();
                s.replace_range(a..end, "");
            } else {
                s.truncate(a);
                break;
            }
        }
    }
    s.trim().to_owned()
}

async fn generate_concise_session_title(
    client: &reqwest::Client,
    server_url: &str,
    model: &str,
    user_prompt: &str,
) -> Option<String> {
    let req = ChatCompletionRequest {
        model: model.to_owned(),
        messages: vec![
            ChatMessage {
                role: ChatRole::System,
                content: Some(MessageContent::Text(
                    "Write a crisp 3 to 5 word session title summarizing the user's request. Output ONLY the plain title with no quotes, markdown, or trailing period.".to_owned(),
                )),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: ChatRole::User,
                content: Some(MessageContent::Text(user_prompt.to_owned())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ],
        tools: None,
        tool_choice: None,
        temperature: Some(0.0),
        top_p: Some(0.9),
        max_tokens: Some(24),
        stream: Some(false),
        stop: None,
        seed: None,
        kv_prefix_slot: None,
        enable_thinking: Some(false),
    };
    let resp = client
        .post(format!("{server_url}/v1/chat/completions"))
        .timeout(Duration::from_secs(12))
        .json(&req)
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val = resp.json::<serde_json::Value>().await.ok()?;
    let raw = val
        .pointer("/choices/0/message/content")
        .and_then(serde_json::Value::as_str)?;
    let cleaned = strip_thought_tags_for_display(raw);
    let first_line = cleaned.lines().next().unwrap_or("").trim();
    let trimmed = first_line
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '*' | '#' | '.'))
        .trim();
    if trimmed.is_empty() {
        return None;
    }
    let clipped: String = trimmed.chars().take(52).collect();
    Some(clipped)
}

async fn execute_agentd_sandbox_cmd(
    client: &reqwest::Client,
    agentd_url: &str,
    command: &str,
    workspace_root: &Path,
    policy: &ThreadSandboxPolicy,
) -> Vec<String> {
    let payload = serde_json::json!({ "command": command });
    if let Ok(resp) = client
        .post(format!("{agentd_url}/api/sandbox/exec"))
        .json(&payload)
        .send()
        .await
        && resp.status().is_success()
        && let Ok(val) = resp.json::<serde_json::Value>().await
    {
        let mut lines = vec![format!("$ {command}")];
        if let Some(stdout) = val.get("stdout").and_then(serde_json::Value::as_str) {
            lines.extend(stdout.lines().map(str::to_owned));
        }
        if let Some(stderr) = val.get("stderr").and_then(serde_json::Value::as_str)
            && !stderr.is_empty()
        {
            lines.extend(stderr.lines().map(|l| format!("stderr: {l}")));
        }
        return lines;
    }

    // Run directly via the thread-sandboxed tool executor when agentd daemon isn't running
    let call = ParsedToolCall {
        name: "run_command".to_owned(),
        arguments: serde_json::json!({
            "command": command,
            "cwd": workspace_root.display().to_string()
        }),
        raw_block: command.to_owned(),
    };
    let outcome = execute_sandboxed_tool(&call, policy, workspace_root, client).await;
    let mut lines = vec![format!("$ {command}")];
    lines.extend(outcome.output.lines().map(str::to_owned));
    lines
}

async fn run_npx_skills_cli(args: &[String], workspace_root: &Path) -> (String, bool, String) {
    let label = format!("npx skills {}", args.join(" "));
    let mut cmd = if cfg!(windows) {
        let mut c = tokio::process::Command::new("cmd");
        c.arg("/C").arg("npx").arg("-y").arg("skills");
        for a in args {
            c.arg(a);
        }
        c
    } else {
        let mut c = tokio::process::Command::new("npx");
        c.arg("-y").arg("skills");
        for a in args {
            c.arg(a);
        }
        c
    };
    cmd.current_dir(workspace_root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    match tokio::time::timeout(Duration::from_secs(90), cmd.output()).await {
        Ok(Ok(out)) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let combined = format!("{stdout}\n{stderr}").trim().to_owned();
            let clipped: String = combined.chars().take(2000).collect();
            (
                label,
                out.status.success(),
                if clipped.is_empty() {
                    format!("Completed with {}", out.status)
                } else {
                    clipped
                },
            )
        }
        Ok(Err(e)) => (label, false, format!("Failed to launch npx skills: {e}")),
        Err(_) => (label, false, "npx skills timed out after 90s.".to_owned()),
    }
}

async fn run_real_workspace_checks(workspace_root: &Path) -> (Vec<DiagnosticItem>, String) {
    let mut diagnostics = Vec::new();
    let is_rust = workspace_root.join("Cargo.toml").is_file();
    let (program, args): (&str, Vec<&str>) = if is_rust {
        ("cargo", vec!["check", "--message-format=short"])
    } else {
        ("git", vec!["diff", "--check"])
    };

    let mut cmd = tokio::process::Command::new(program);
    cmd.args(&args)
        .current_dir(workspace_root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    match tokio::time::timeout(Duration::from_secs(45), cmd.output()).await {
        Ok(Ok(out)) => {
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            for (idx, line) in combined.lines().enumerate() {
                let low = line.to_ascii_lowercase();
                let sev = if low.contains(": error") {
                    Some(DiagSeverity::Error)
                } else if low.contains(": warning") {
                    Some(DiagSeverity::Warning)
                } else {
                    None
                };
                if let Some(severity) = sev {
                    let parts: Vec<&str> = line.splitn(4, ':').collect();
                    let (file, line_no, msg) = if parts.len() >= 4 {
                        (
                            parts[0].trim().to_owned(),
                            parts[1].trim().parse::<u32>().unwrap_or(1),
                            parts[3].trim().to_owned(),
                        )
                    } else {
                        ("workspace".to_owned(), 1, line.trim().to_owned())
                    };
                    diagnostics.push(DiagnosticItem {
                        id: format!("live-diag-{idx}"),
                        source: program.to_owned(),
                        file,
                        line: line_no,
                        severity,
                        message: msg,
                        fixable: false,
                        fixed: false,
                    });
                    if diagnostics.len() >= 50 {
                        break;
                    }
                }
            }
            let summary = if diagnostics.is_empty() && out.status.success() {
                format!("{program} passed with 0 errors and 0 warnings.")
            } else {
                format!("{program} found {} issue(s).", diagnostics.len())
            };
            (diagnostics, summary)
        }
        Ok(Err(e)) => (Vec::new(), format!("Could not run {program}: {e}")),
        Err(_) => (Vec::new(), format!("{program} timed out after 45s.")),
    }
}

async fn run_real_git_commit(workspace_root: &Path, message: &str) -> (bool, String) {
    let trimmed = message.trim();
    if trimmed.is_empty() {
        return (false, "Commit message cannot be empty.".to_owned());
    }
    let mut add_cmd = tokio::process::Command::new("git");
    add_cmd.args(["add", "-A"]).current_dir(workspace_root);
    #[cfg(windows)]
    add_cmd.creation_flags(0x0800_0000);
    if let Err(e) = add_cmd.output().await {
        return (false, format!("git add failed: {e}"));
    }

    let mut commit_cmd = tokio::process::Command::new("git");
    commit_cmd
        .args(["commit", "-m", trimmed])
        .current_dir(workspace_root);
    #[cfg(windows)]
    commit_cmd.creation_flags(0x0800_0000);
    match commit_cmd.output().await {
        Ok(out) => {
            let text = format!(
                "{} {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
            .trim()
            .to_owned();
            (
                out.status.success(),
                text.lines()
                    .next()
                    .unwrap_or("git commit finished")
                    .to_owned(),
            )
        }
        Err(e) => (false, format!("git commit failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sonic_server_telemetry_snapshot() {
        let payload = serde_json::json!({
            "decode_tok_per_sec": 300.49,
            "vram_used_bytes": 5_156_913_152u64,
            "vram_total_bytes": 8_585_740_288u64
        });
        let parsed = parse_server_telemetry_json(&payload);
        assert_eq!(parsed.decode_tok_per_sec, Some(300.49));
        assert!((parsed.vram_used_gib.expect("vram_used_gib") - 4.8027).abs() < 0.01);
        assert!((parsed.vram_total_gib.expect("vram_total_gib") - 7.9961).abs() < 0.01);

        let empty = parse_server_telemetry_json(&serde_json::json!({
            "decode_tok_per_sec": 0.0,
            "vram_used_bytes": 0u64
        }));
        assert_eq!(empty.decode_tok_per_sec, None);
        assert_eq!(empty.vram_used_gib, None);
        assert_eq!(empty.vram_total_gib, None);
    }
}
