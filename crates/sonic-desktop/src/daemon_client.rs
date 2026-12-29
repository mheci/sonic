//! Strictly local-only async bridge connecting `sonic-desktop` to `sonic-agentd`
//! (`http://127.0.0.1:11436`) and `sonic-server` (`http://127.0.0.1:11435`).
//!
//! Enforces loopback-only endpoints (`127.0.0.1`, `localhost`, `[::1]`) — zero cloud auth,
//! zero remote sync, and zero outbound telemetry.

use std::collections::HashMap;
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
use sonic_protocol::{ChatCompletionRequest, ChatMessage, ChatRole, ContentPart, MessageContent};
use sonic_sandbox::{
    AgentSafetyWatchdog, PermissionAction, PermissionCheckRequest, PermissionEvaluation,
    PermissionPolicyEngine, PermissionRule, RiskTier, WatchdogStatus,
};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{Mutex, mpsc as tokio_mpsc, oneshot};

use crate::config::BlastRadiusConfig;
use crate::harness::{DiagSeverity, DiagnosticItem};
use crate::inbox::{ThreadNetworkPolicy, ThreadSandboxPolicy};
use crate::mcp_research::{
    MarkdownImageEmbed, McpSessionPool, detect_research_or_identification_intent,
    detect_similar_images_intent, extract_markdown_image_embeds,
};
use crate::opencode_parity::{
    BackgroundJobInfo, BackgroundJobManager, BackgroundJobStatus, PendingQuestion, QuestionOption,
    SnapshotFileEntry, TodoItem, TurnSnapshot, TurnSnapshotCollector, parse_all_tool_calls,
};
use crate::sandbox_tools::{
    ParsedToolCall, SessionSnapshot, ToolExecutionContext, ToolExecutionOutcome,
    TurnBlastRadiusTracker, check_command_blast_radius, check_path_allowed, execute_sandboxed_tool,
    execute_sandboxed_tool_with_context,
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
    #[serde(default)]
    pub eagle_loaded: bool,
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
            eagle_loaded: false,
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
            eagle_loaded: false,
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
    pub mcp_servers: Vec<sonic_agent::McpServerConfig>,
    pub attached_media_paths: Vec<PathBuf>,
    pub blast_radius: BlastRadiusConfig,
    pub auto_format_on_edit: bool,
    pub initial_todos: Vec<TodoItem>,
    pub snapshot_timeline_len: usize,
    pub snapshot_label: String,
}

/// Specification for spawning/loading a real local model into `sonic-server`.
#[derive(Debug, Clone)]
pub struct LoadEngineModelSpec {
    pub model_name: String,
    pub model_path: String,
    pub vision_path: Option<String>,
    pub mtp_path: Option<String>,
    pub eagle_path: Option<String>,
    pub lora_path: Option<String>,
    pub lora_scale: Option<f32>,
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
    pub mcp_servers: Vec<sonic_agent::McpServerConfig>,
    pub attached_media_paths: Vec<PathBuf>,
    pub blast_radius: BlastRadiusConfig,
    pub auto_format_on_edit: bool,
    pub initial_todos: Vec<TodoItem>,
    pub snapshot_timeline_len: usize,
    pub snapshot_label: String,
}

/// User decision choice on a live blocking permission approval card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionGrantChoice {
    ApproveOnce,
    AllowSession,
    AlwaysAllow,
    Deny,
}

impl PermissionGrantChoice {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ApproveOnce => "Approve Once",
            Self::AllowSession => "Allow Session",
            Self::AlwaysAllow => "Always Allow",
            Self::Deny => "Deny",
        }
    }
}

/// Resolution payload sent across the blocking `tokio::sync::oneshot` channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionDecision {
    pub grant: PermissionGrantChoice,
    pub typed_phrase: Option<String>,
}

/// Live blocking permission request surfaced in the Session Approval Card while the tool awaits `oneshot`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LivePermissionRequest {
    pub request_id: String,
    pub thread_id: String,
    pub tool_name: String,
    pub target: String,
    pub evaluation: PermissionEvaluation,
    pub snapshot_guaranteed: bool,
    pub created_at: String,
}

/// Shared map of active blocking `oneshot` approval waiters keyed by `request_id`.
pub type PendingApprovalMap = Arc<Mutex<HashMap<String, oneshot::Sender<PermissionDecision>>>>;

/// Shared runtime permission gate state passed across turns, terminal commands, and subagents.
#[derive(Clone)]
pub struct PermissionGateContext {
    pub engine: PermissionPolicyEngine,
    pub watchdog: AgentSafetyWatchdog,
    pub pending_approvals: PendingApprovalMap,
}

impl PermissionGateContext {
    #[must_use]
    pub fn new(engine: PermissionPolicyEngine, watchdog: AgentSafetyWatchdog) -> Self {
        Self {
            engine,
            watchdog,
            pending_approvals: Arc::new(Mutex::new(HashMap::new())),
        }
    }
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
    /// Resolves a paused tool execution blocked on a `tokio::sync::oneshot` approval waiter.
    ResolvePermission {
        request_id: String,
        grant: PermissionGrantChoice,
        typed_phrase: Option<String>,
    },
    /// Emergency kill switch: cancels generation, denies all pending approvals, and terminates all background jobs.
    EmergencyKillAll,
    /// Resets a tripped `AgentSafetyWatchdog` circuit breaker.
    ResetSafetyWatchdog,
    /// Persists a new Allow or Deny permission rule into `~/.sonic/permissions.toml`.
    AddPermissionRule {
        tool_pattern: String,
        target_pattern: String,
        action: PermissionAction,
        note: String,
    },
    /// Revokes a permission rule by ID from persistent and session storage.
    RemovePermissionRule {
        rule_id: String,
    },
    /// Clears all persisted and session permission rules back to clean defaults.
    ResetPermissionRules,
    /// Requests a fresh snapshot of persistent rules, session grant count, and watchdog status.
    RefreshPermissionState,
    /// Converts a local `.gguf` file into zero-copy 4 KiB-aligned `.sonic` (`SNCM v1`) format.
    ConvertGgufToSonic {
        input_path: PathBuf,
        output_path: PathBuf,
        profile: String,
        workspace_root: PathBuf,
    },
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
    /// Non-polluting `/btw` side-channel question answered without mutating main thread timeline.
    SendBtw {
        thread_id: String,
        model: String,
        context_excerpt: String,
        question: String,
    },
    /// LLM-driven background session compaction summarizing older turns cleanly.
    CompactThread {
        thread_id: String,
        model: String,
        transcript: String,
    },
    /// Probes an HTTP or stdio MCP server to verify connectivity and tools.
    TestMcpServer {
        name: String,
        transport: String,
        endpoint_or_cmd: String,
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
        eagle_loaded: bool,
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
    /// Agent paused mid-turn to ask a structured question (`ask_user`).
    QuestionAsked {
        thread_id: String,
        question: Box<PendingQuestion>,
    },
    /// Session Todo list updated by `todo_write`.
    TodosUpdated {
        thread_id: String,
        todos: Vec<TodoItem>,
    },
    /// Stateful session working directory updated by `cd`.
    SessionCwdUpdated {
        thread_id: String,
        cwd: String,
    },
    /// Workspace snapshot captured after a turn mutated files on disk.
    TurnSnapshotCaptured {
        snapshot: Box<TurnSnapshot>,
    },
    /// Async background job finished and delivered `<background-result>`.
    BackgroundJobFinished {
        job: Box<BackgroundJobInfo>,
    },
    /// Non-polluting `/btw` side-question answer.
    BtwReply {
        thread_id: String,
        question: String,
        answer: String,
    },
    /// LLM-driven background compaction summary ready to apply to thread.
    ThreadCompacted {
        thread_id: String,
        summary: String,
    },
    /// MCP server probe outcome.
    McpServerTested {
        name: String,
        ok: bool,
        detail: String,
    },
    /// Tool execution is paused on a blocking `oneshot` awaiting human approval.
    PermissionRequested {
        thread_id: String,
        request: Box<LivePermissionRequest>,
    },
    /// Auditable permission engine verdict recorded for a tool call.
    PermissionAudited {
        thread_id: String,
        tool_name: String,
        target: String,
        decision: String,
        risk: RiskTier,
        reason: String,
    },
    /// Live sync of `~/.sonic/permissions.toml` rules, session grant count, and watchdog telemetry.
    PermissionStateUpdated {
        rules: Vec<PermissionRule>,
        session_grants: usize,
        watchdog: WatchdogStatus,
    },
    /// Runaway agent circuit breaker tripped and blocked further execution.
    SafetyWatchdogTripped {
        thread_id: String,
        status: WatchdogStatus,
    },
    /// Emergency kill switch completed across generation, pending approvals, and background jobs.
    EmergencyStopped {
        denied_approvals: usize,
        cancelled_jobs: usize,
    },
    /// `.gguf` -> `.sonic` format conversion completed.
    SonicConvertFinished {
        success: bool,
        output_path: PathBuf,
        summary: String,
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
    eagle_loaded: bool,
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
    let eagle_loaded = val
        .get("eagle_loaded")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    ParsedServerTelemetry {
        decode_tok_per_sec,
        vram_used_gib,
        vram_total_gib,
        mmproj_loaded,
        eagle_loaded,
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
                    let bg_jobs = BackgroundJobManager::new();
                    let mcp_pool = Arc::new(McpSessionPool::new());
                    let perm_engine = std::env::current_dir()
                        .ok()
                        .and_then(|cwd| PermissionPolicyEngine::load_for_workspace(cwd).ok())
                        .unwrap_or_default();
                    let watchdog = AgentSafetyWatchdog::default();
                    let perm_gate = PermissionGateContext::new(perm_engine, watchdog);
                    emit_permission_state(&perm_gate, &evt_tx, &waker);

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
                                    mcp_servers,
                                    attached_media_paths,
                                    blast_radius,
                                    auto_format_on_edit,
                                    initial_todos,
                                    snapshot_timeline_len,
                                    snapshot_label,
                                } = *req;
                                cancel_gen.store(false, Ordering::SeqCst);
                                let c = client.clone();
                                let s = safe_server.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                let cancel = cancel_gen.clone();
                                let jobs = bg_jobs.clone();
                                let pool = mcp_pool.clone();
                                let gate = perm_gate.clone();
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
                                        mcp_servers,
                                        mcp_pool: pool,
                                        attached_media_paths,
                                        blast_radius,
                                        auto_format_on_edit,
                                        initial_todos,
                                        snapshot_timeline_len,
                                        snapshot_label,
                                        bg_jobs: jobs,
                                        perm_gate: gate,
                                        subagent_depth: 0,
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
                                    bg_jobs: bg_jobs.clone(),
                                    mcp_pool: mcp_pool.clone(),
                                    perm_gate: perm_gate.clone(),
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
                            DaemonCommand::ResolvePermission {
                                request_id,
                                grant,
                                typed_phrase,
                            } => {
                                let waiters = perm_gate.pending_approvals.clone();
                                tokio::spawn(async move {
                                    if let Some(tx) = waiters.lock().await.remove(&request_id) {
                                        let _ = tx.send(PermissionDecision {
                                            grant,
                                            typed_phrase,
                                        });
                                    }
                                });
                            }
                            DaemonCommand::EmergencyKillAll => {
                                cancel_gen.store(true, Ordering::SeqCst);
                                let waiters = perm_gate.pending_approvals.clone();
                                let jobs = bg_jobs.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let denied_approvals = {
                                        let mut map = waiters.lock().await;
                                        let count = map.len();
                                        for (_, sender) in map.drain() {
                                            let _ = sender.send(PermissionDecision {
                                                grant: PermissionGrantChoice::Deny,
                                                typed_phrase: None,
                                            });
                                        }
                                        count
                                    };
                                    let mut cancelled_jobs = 0usize;
                                    for job in jobs.list() {
                                        if job.status == BackgroundJobStatus::Running
                                            && jobs.cancel(&job.id).is_ok()
                                        {
                                            cancelled_jobs += 1;
                                        }
                                    }
                                    let _ = tx.send(DaemonEvent::EmergencyStopped {
                                        denied_approvals,
                                        cancelled_jobs,
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::ResetSafetyWatchdog => {
                                perm_gate.watchdog.reset();
                                emit_permission_state(&perm_gate, &evt_tx, &waker);
                            }
                            DaemonCommand::AddPermissionRule {
                                tool_pattern,
                                target_pattern,
                                action,
                                note,
                            } => {
                                let rule =
                                    PermissionRule::new(tool_pattern, target_pattern, action, note);
                                let _ = perm_gate.engine.add_persistent_rule(rule);
                                emit_permission_state(&perm_gate, &evt_tx, &waker);
                            }
                            DaemonCommand::RemovePermissionRule { rule_id } => {
                                let _ = perm_gate.engine.remove_rule(&rule_id);
                                emit_permission_state(&perm_gate, &evt_tx, &waker);
                            }
                            DaemonCommand::ResetPermissionRules => {
                                let _ = perm_gate.engine.reset_rules();
                                emit_permission_state(&perm_gate, &evt_tx, &waker);
                            }
                            DaemonCommand::RefreshPermissionState => {
                                emit_permission_state(&perm_gate, &evt_tx, &waker);
                            }
                            DaemonCommand::ConvertGgufToSonic {
                                input_path,
                                output_path,
                                profile,
                                workspace_root,
                            } => {
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let (success, summary) = run_sonic_convert_cli(
                                        &input_path,
                                        &output_path,
                                        &profile,
                                        &workspace_root,
                                    )
                                    .await;
                                    let _ = tx.send(DaemonEvent::SonicConvertFinished {
                                        success,
                                        output_path,
                                        summary,
                                    });
                                    w();
                                });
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
                                        eagle_loaded: false,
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
                                let gate = perm_gate.clone();
                                let cancel = cancel_gen.clone();
                                tokio::spawn(async move {
                                    let req = PermissionCheckRequest::shell("run_command", &command)
                                        .with_workspace_root(&workspace_root);
                                    match enforce_permission_gate(
                                        &gate,
                                        "terminal",
                                        &req,
                                        &cancel,
                                        &tx,
                                        &w,
                                    )
                                    .await
                                    {
                                        Ok(()) => {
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
                                        }
                                        Err(denied) => {
                                            let _ = tx.send(DaemonEvent::TerminalOutput {
                                                lines: vec![
                                                    format!("$ {command}"),
                                                    denied,
                                                ],
                                            });
                                            w();
                                        }
                                    }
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
                            DaemonCommand::SendBtw {
                                thread_id,
                                model,
                                context_excerpt,
                                question,
                            } => {
                                let c = client.clone();
                                let s = safe_server.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let ans = run_oneshot_local_completion(
                                        &c,
                                        &s,
                                        &model,
                                        "Answer the user's brief side question (/btw) concisely using the provided session excerpt. Do not emit tool calls.",
                                        &format!("Session context:\n{context_excerpt}\n\nSide question: {question}"),
                                        512,
                                    )
                                    .await
                                    .unwrap_or_else(|e| format!("Side question failed: {e}"));
                                    let _ = tx.send(DaemonEvent::BtwReply {
                                        thread_id,
                                        question,
                                        answer: ans,
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::CompactThread {
                                thread_id,
                                model,
                                transcript,
                            } => {
                                let c = client.clone();
                                let s = safe_server.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let summary = run_oneshot_local_completion(
                                        &c,
                                        &s,
                                        &model,
                                        "Summarize this coding session concisely for context compaction. Preserve exact file paths, decisions made, bugs fixed, commands run, and pending work.",
                                        &transcript,
                                        768,
                                    )
                                    .await
                                    .unwrap_or_else(|_| {
                                        format!(
                                            "Compacted session summary ({} chars condensed locally).",
                                            transcript.len()
                                        )
                                    });
                                    let _ = tx.send(DaemonEvent::ThreadCompacted {
                                        thread_id,
                                        summary,
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::TestMcpServer {
                                name,
                                transport,
                                endpoint_or_cmd,
                            } => {
                                let c = client.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let (ok, detail) =
                                        probe_mcp_server(&c, &transport, &endpoint_or_cmd).await;
                                    let _ = tx.send(DaemonEvent::McpServerTested {
                                        name,
                                        ok,
                                        detail,
                                    });
                                    w();
                                });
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
        eagle_loaded: tel.eagle_loaded,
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
    bg_jobs: BackgroundJobManager,
    mcp_pool: Arc<McpSessionPool>,
    perm_gate: PermissionGateContext,
    cancel: Arc<AtomicBool>,
    evt_tx: Sender<DaemonEvent>,
    waker: rune::Waker,
}

async fn spawn_and_load_model(ctx: EngineSpawnCtx, spec: LoadEngineModelSpec) {
    let client = &ctx.client;
    let agentd_url = ctx.agentd_url.as_str();
    let server_url = ctx.server_url.as_str();
    let managed_slot = ctx.managed_slot;
    let bg_jobs = ctx.bg_jobs;
    let mcp_pool = ctx.mcp_pool;
    let perm_gate = ctx.perm_gate;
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
                    } else if lower.contains("mmproj")
                        || lower.contains("vision")
                        || lower.contains("mtp")
                        || lower.contains("eagle")
                        || lower.contains("lora")
                    {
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
            mcp_servers: pending.mcp_servers,
            mcp_pool,
            attached_media_paths: pending.attached_media_paths,
            blast_radius: pending.blast_radius,
            auto_format_on_edit: pending.auto_format_on_edit,
            initial_todos: pending.initial_todos,
            snapshot_timeline_len: pending.snapshot_timeline_len,
            snapshot_label: pending.snapshot_label,
            bg_jobs,
            perm_gate,
            subagent_depth: 0,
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
    if let Some(ref lora) = spec.lora_path
        && Path::new(lora).exists()
    {
        args.push("--lora".to_owned());
        args.push(lora.clone());
        if let Some(scale) = spec.lora_scale
            && scale.is_finite()
            && scale > 0.0
        {
            args.push("--lora-scale".to_owned());
            args.push(format!("{scale:.3}"));
        }
    }
    let eagle_file = spec
        .eagle_path
        .as_deref()
        .filter(|p| Path::new(p).exists())
        .or_else(|| {
            spec.mtp_path.as_deref().filter(|p| {
                let lower = p.to_ascii_lowercase();
                lower.contains("eagle") && lower.ends_with(".bin") && Path::new(p).exists()
            })
        });
    let mtp_file = spec.mtp_path.as_deref().filter(|p| {
        let lower = p.to_ascii_lowercase();
        !(lower.contains("eagle") && lower.ends_with(".bin")) && Path::new(p).exists()
    });
    if spec.speculative_mtp_tree {
        if let Some(eagle) = eagle_file {
            args.push("--eagle".to_owned());
            args.push(eagle.to_owned());
        }
        if let Some(mtp) = mtp_file {
            args.push("--mtp".to_owned());
            args.push(mtp.to_owned());
        } else if eagle_file.is_none() {
            args.push("--no-mtp".to_owned());
        }
    } else {
        args.push("--no-spec".to_owned());
        args.push("--no-mtp".to_owned());
        args.push("--no-eagle".to_owned());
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
    mcp_servers: Vec<sonic_agent::McpServerConfig>,
    mcp_pool: Arc<McpSessionPool>,
    attached_media_paths: Vec<PathBuf>,
    blast_radius: BlastRadiusConfig,
    auto_format_on_edit: bool,
    initial_todos: Vec<TodoItem>,
    snapshot_timeline_len: usize,
    snapshot_label: String,
    bg_jobs: BackgroundJobManager,
    perm_gate: PermissionGateContext,
    subagent_depth: u8,
    cancel: Arc<AtomicBool>,
}

const MAX_SUBAGENT_DEPTH: u8 = 3;

fn emit_permission_state(
    gate: &PermissionGateContext,
    evt_tx: &Sender<DaemonEvent>,
    waker: &rune::Waker,
) {
    let _ = evt_tx.send(DaemonEvent::PermissionStateUpdated {
        rules: gate.engine.list_persistent_rules(),
        session_grants: gate.engine.session_rule_count(),
        watchdog: gate.watchdog.status(),
    });
    waker();
}

/// Converts any parsed tool invocation into a structured `PermissionCheckRequest`
/// evaluated by `sonic_sandbox::PermissionPolicyEngine`.
#[must_use]
pub fn build_permission_request(
    call: &ParsedToolCall,
    workspace_root: &Path,
) -> PermissionCheckRequest {
    let name = call.name.as_str();
    let req = match name {
        "run_command" | "background_run" => {
            let cmd = call
                .arguments
                .get("command")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim();
            PermissionCheckRequest::shell(name, cmd)
        }
        "write_file" | "edit_file" | "multi_edit" | "delete_file" | "read_file" | "list_dir"
        | "grep_files" | "glob_files" | "update_soul" => {
            let path = call
                .arguments
                .get("path")
                .or_else(|| call.arguments.get("file_path"))
                .or_else(|| call.arguments.get("target"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or(".")
                .trim();
            PermissionCheckRequest::file_op(name, path)
        }
        "apply_patch" => {
            let patch = call
                .arguments
                .get("patch")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            let mut paths = Vec::new();
            for line in patch.lines() {
                let trimmed = line.trim();
                for prefix in [
                    "*** Update File: ",
                    "*** Add File: ",
                    "*** Delete File: ",
                    "+++ b/",
                    "+++ ",
                ] {
                    if let Some(rest) = trimmed.strip_prefix(prefix) {
                        let clean = rest.trim();
                        if !clean.is_empty()
                            && clean != "/dev/null"
                            && !paths.iter().any(|p| p == clean)
                        {
                            paths.push(clean.to_owned());
                        }
                    }
                }
            }
            if paths.is_empty() {
                paths.push("apply_patch".to_owned());
            }
            PermissionCheckRequest::file_ops("apply_patch", paths)
        }
        "http_get"
        | "web_search"
        | "network_check"
        | "reverse_image_search"
        | "find_similar_images"
        | "search_images"
        | "web_fetch_metadata"
        | "content_identify"
        | "download_media_copy" => {
            let target = call
                .arguments
                .get("url")
                .or_else(|| call.arguments.get("path"))
                .or_else(|| call.arguments.get("host"))
                .or_else(|| call.arguments.get("query"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("")
                .trim();
            PermissionCheckRequest::network(name, target)
        }
        "media_inspect_metadata" | "video_extract_frames" => {
            let path = call
                .arguments
                .get("path")
                .or_else(|| call.arguments.get("file_path"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or(".")
                .trim();
            PermissionCheckRequest::file_op(name, path)
        }
        "mcp_call_tool" => {
            let server = call
                .arguments
                .get("server")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("mcp")
                .trim();
            let tool = call
                .arguments
                .get("tool")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("call")
                .trim();
            PermissionCheckRequest::network("mcp_call_tool", format!("{server}:{tool}"))
        }
        "codemode_exec" => {
            let code = call
                .arguments
                .get("code")
                .or_else(|| call.arguments.get("script"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            PermissionCheckRequest::codemode(code)
        }
        _ => {
            let target = call
                .arguments
                .get("url")
                .or_else(|| call.arguments.get("script"))
                .or_else(|| call.arguments.get("prompt"))
                .or_else(|| call.arguments.get("role"))
                .or_else(|| call.arguments.get("path"))
                .or_else(|| call.arguments.get("command"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or(name)
                .trim();
            PermissionCheckRequest::mcp_or_browser(name, target)
        }
    };
    req.with_workspace_root(workspace_root)
}

/// Real blocking `tokio::sync::oneshot` permission approval gate enforced before ANY
/// dangerous or policy-gated tool call can execute.
pub async fn enforce_permission_gate(
    gate: &PermissionGateContext,
    thread_id: &str,
    req: &PermissionCheckRequest,
    cancel: &Arc<AtomicBool>,
    evt_tx: &Sender<DaemonEvent>,
    waker: &rune::Waker,
) -> Result<(), String> {
    if gate.watchdog.is_tripped() {
        let status = gate.watchdog.status();
        let reason = status
            .trip_reason
            .clone()
            .unwrap_or_else(|| "Runaway agent circuit breaker tripped.".to_owned());
        let _ = evt_tx.send(DaemonEvent::SafetyWatchdogTripped {
            thread_id: thread_id.to_owned(),
            status,
        });
        let _ = evt_tx.send(DaemonEvent::PermissionAudited {
            thread_id: thread_id.to_owned(),
            tool_name: req.tool_name.clone(),
            target: req.target.clone(),
            decision: "DENY (watchdog)".to_owned(),
            risk: RiskTier::Critical,
            reason: reason.clone(),
        });
        waker();
        return Err(format!(
            "SAFETY WATCHDOG TRIPPED: {reason} Reset the watchdog in Settings -> Safety & Limits before continuing."
        ));
    }

    let eval = gate.engine.evaluate_tool_call(req);
    match eval.decision {
        PermissionAction::Allow => {
            let st = gate.watchdog.record_decision(&req.tool_name, &eval, true);
            if st.tripped {
                let reason = st
                    .trip_reason
                    .clone()
                    .unwrap_or_else(|| "Safety watchdog rate ceiling exceeded.".to_owned());
                let _ = evt_tx.send(DaemonEvent::SafetyWatchdogTripped {
                    thread_id: thread_id.to_owned(),
                    status: st,
                });
                emit_permission_state(gate, evt_tx, waker);
                return Err(format!("SAFETY WATCHDOG TRIPPED: {reason}"));
            }
            Ok(())
        }
        PermissionAction::Deny => {
            let st = gate.watchdog.record_decision(&req.tool_name, &eval, false);
            let _ = evt_tx.send(DaemonEvent::PermissionAudited {
                thread_id: thread_id.to_owned(),
                tool_name: req.tool_name.clone(),
                target: req.target.clone(),
                decision: "DENY (policy)".to_owned(),
                risk: eval.risk,
                reason: eval.reason.clone(),
            });
            if st.tripped {
                let _ = evt_tx.send(DaemonEvent::SafetyWatchdogTripped {
                    thread_id: thread_id.to_owned(),
                    status: st,
                });
            }
            emit_permission_state(gate, evt_tx, waker);
            Err(format!(
                "PERMISSION DENIED [{}]: {} (tool=`{}`, target=`{}`). Do not retry without changing approach or asking the user to update `~/.sonic/permissions.toml`.",
                eval.risk.label(),
                eval.reason,
                req.tool_name,
                req.target
            ))
        }
        PermissionAction::AskOnce | PermissionAction::AskAlways | PermissionAction::HardDeny => {
            let request_id = format!("perm-{}", &uuid::Uuid::new_v4().simple().to_string()[..10]);
            let (tx, mut rx) = oneshot::channel::<PermissionDecision>();
            gate.pending_approvals
                .lock()
                .await
                .insert(request_id.clone(), tx);

            let live_req = LivePermissionRequest {
                request_id: request_id.clone(),
                thread_id: thread_id.to_owned(),
                tool_name: req.tool_name.clone(),
                target: req.target.clone(),
                evaluation: eval.clone(),
                snapshot_guaranteed: true,
                created_at: chrono::Utc::now().format("%H:%M:%S").to_string(),
            };
            let _ = evt_tx.send(DaemonEvent::PermissionRequested {
                thread_id: thread_id.to_owned(),
                request: Box::new(live_req),
            });
            waker();

            let decision = loop {
                tokio::select! {
                    res = &mut rx => break res.ok(),
                    _ = tokio::time::sleep(Duration::from_millis(75)) => {
                        if cancel.load(Ordering::SeqCst) {
                            gate.pending_approvals.lock().await.remove(&request_id);
                            break None;
                        }
                    }
                }
            };
            gate.pending_approvals.lock().await.remove(&request_id);

            let Some(decision) = decision else {
                let st = gate.watchdog.record_decision(&req.tool_name, &eval, false);
                let _ = evt_tx.send(DaemonEvent::PermissionAudited {
                    thread_id: thread_id.to_owned(),
                    tool_name: req.tool_name.clone(),
                    target: req.target.clone(),
                    decision: "DENY (cancelled)".to_owned(),
                    risk: eval.risk,
                    reason: "Approval cancelled or emergency-stopped by user.".to_owned(),
                });
                if st.tripped {
                    let _ = evt_tx.send(DaemonEvent::SafetyWatchdogTripped {
                        thread_id: thread_id.to_owned(),
                        status: st,
                    });
                }
                emit_permission_state(gate, evt_tx, waker);
                return Err(format!(
                    "PERMISSION DENIED (cancelled/stopped) for `{}` ({}).",
                    req.tool_name, req.target
                ));
            };

            if decision.grant == PermissionGrantChoice::Deny {
                let st = gate.watchdog.record_decision(&req.tool_name, &eval, false);
                let _ = evt_tx.send(DaemonEvent::PermissionAudited {
                    thread_id: thread_id.to_owned(),
                    tool_name: req.tool_name.clone(),
                    target: req.target.clone(),
                    decision: "DENY (user)".to_owned(),
                    risk: eval.risk,
                    reason: eval.reason.clone(),
                });
                if st.tripped {
                    let _ = evt_tx.send(DaemonEvent::SafetyWatchdogTripped {
                        thread_id: thread_id.to_owned(),
                        status: st,
                    });
                }
                emit_permission_state(gate, evt_tx, waker);
                return Err(format!(
                    "PERMISSION DENIED by user [{}] for `{}` (`{}`): {}",
                    eval.risk.label(),
                    req.tool_name,
                    req.target,
                    eval.reason
                ));
            }

            if eval.decision == PermissionAction::HardDeny {
                let typed = decision.typed_phrase.as_deref().unwrap_or("");
                if !eval.verify_hard_deny_phrase(typed) {
                    let st = gate.watchdog.record_decision(&req.tool_name, &eval, false);
                    let expected = eval
                        .confirmation_phrase
                        .as_deref()
                        .unwrap_or("CONFIRM DESTRUCTIVE ACTION");
                    let _ = evt_tx.send(DaemonEvent::PermissionAudited {
                        thread_id: thread_id.to_owned(),
                        tool_name: req.tool_name.clone(),
                        target: req.target.clone(),
                        decision: "DENY (phrase mismatch)".to_owned(),
                        risk: eval.risk,
                        reason: format!("Missing exact HardDeny confirmation phrase `{expected}`."),
                    });
                    if st.tripped {
                        let _ = evt_tx.send(DaemonEvent::SafetyWatchdogTripped {
                            thread_id: thread_id.to_owned(),
                            status: st,
                        });
                    }
                    emit_permission_state(gate, evt_tx, waker);
                    return Err(format!(
                        "PERMISSION DENIED [HARD DENY]: Exact confirmation phrase `{expected}` was not provided for `{}` (`{}`).",
                        req.tool_name, req.target
                    ));
                }
            } else {
                match decision.grant {
                    PermissionGrantChoice::AllowSession => {
                        gate.engine.grant_session_rule(PermissionRule::new(
                            req.tool_name.clone(),
                            req.target.clone(),
                            PermissionAction::Allow,
                            "Granted for current desktop session",
                        ));
                    }
                    PermissionGrantChoice::AlwaysAllow => {
                        let _ = gate.engine.add_persistent_rule(PermissionRule::new(
                            req.tool_name.clone(),
                            req.target.clone(),
                            PermissionAction::Allow,
                            "Granted permanently via Sonic Desktop approval card",
                        ));
                    }
                    PermissionGrantChoice::ApproveOnce | PermissionGrantChoice::Deny => {}
                }
            }

            let st = gate.watchdog.record_decision(&req.tool_name, &eval, true);
            let decision_label = match decision.grant {
                PermissionGrantChoice::ApproveOnce => "ALLOW (once)",
                PermissionGrantChoice::AllowSession => "ALLOW (session)",
                PermissionGrantChoice::AlwaysAllow => "ALLOW (always)",
                PermissionGrantChoice::Deny => "DENY (user)",
            };
            let _ = evt_tx.send(DaemonEvent::PermissionAudited {
                thread_id: thread_id.to_owned(),
                tool_name: req.tool_name.clone(),
                target: req.target.clone(),
                decision: decision_label.to_owned(),
                risk: eval.risk,
                reason: eval.reason.clone(),
            });
            if st.tripped {
                let reason = st
                    .trip_reason
                    .clone()
                    .unwrap_or_else(|| "Safety watchdog rate ceiling exceeded.".to_owned());
                let _ = evt_tx.send(DaemonEvent::SafetyWatchdogTripped {
                    thread_id: thread_id.to_owned(),
                    status: st,
                });
                emit_permission_state(gate, evt_tx, waker);
                return Err(format!("SAFETY WATCHDOG TRIPPED: {reason}"));
            }
            emit_permission_state(gate, evt_tx, waker);
            Ok(())
        }
    }
}

/// Locates the local `sonic-convert` executable (`.gguf` -> `.sonic` zero-copy converter).
#[must_use]
pub fn locate_sonic_convert_binary(workspace_root: &Path) -> Option<PathBuf> {
    if let Ok(explicit) = std::env::var("SONIC_CONVERT_BIN") {
        let pb = PathBuf::from(explicit);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let bin_name = if cfg!(windows) {
        "sonic-convert.exe"
    } else {
        "sonic-convert"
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

async fn run_sonic_convert_cli(
    input_path: &Path,
    output_path: &Path,
    profile: &str,
    workspace_root: &Path,
) -> (bool, String) {
    let Some(bin) = locate_sonic_convert_binary(workspace_root) else {
        return (
            false,
            "sonic-convert binary not found. Build the CUDA engine with `scripts/build-engine.ps1` or run `sonic convert` once built.".to_owned(),
        );
    };
    if !input_path.is_file() {
        return (
            false,
            format!("Input GGUF file not found: {}", input_path.display()),
        );
    }
    let mut cmd = tokio::process::Command::new(&bin);
    cmd.arg(input_path)
        .arg(output_path)
        .arg("--profile")
        .arg(profile)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);

    match cmd.output().await {
        Ok(out) => {
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let tail = combined
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("conversion finished")
                .trim()
                .to_owned();
            if out.status.success() {
                (
                    true,
                    format!("Converted to {} ({profile}): {tail}", output_path.display()),
                )
            } else {
                (
                    false,
                    format!("sonic-convert failed ({}): {tail}", out.status),
                )
            }
        }
        Err(err) => (false, format!("Failed to launch sonic-convert: {err}")),
    }
}

/// Detects when a local LLM narrated an intent to use a tool (e.g. "I can use the web tool /
/// reverse_image_search to look that up...") and stopped instead of emitting a `<tool_call>`.
/// Returns a targeted continuation instruction telling the model exactly how to proceed.
#[must_use]
pub fn detect_stalled_tool_intent(
    reply: &str,
    user_prompt: &str,
    tools_executed: usize,
    has_media: bool,
) -> Option<String> {
    let clean = strip_thought_tags_for_display(reply);
    let lower = clean.to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }

    // If the model already produced a substantial final answer after running tools, do not disturb.
    let wants_similar = detect_similar_images_intent(user_prompt, has_media);
    let wants_research = detect_research_or_identification_intent(user_prompt, has_media);

    const TOOL_NAMES: &[&str] = &[
        "reverse_image_search",
        "find_similar_images",
        "search_images",
        "download_media_copy",
        "media_inspect_metadata",
        "video_extract_frames",
        "web_search",
        "web_fetch_metadata",
        "content_identify",
        "browseros_run",
        "mcp_call_tool",
        "mcp_list_servers",
        "http_get",
        "read_file",
        "grep_files",
        "run_command",
    ];
    let mentions_tool_name = TOOL_NAMES.iter().any(|t| lower.contains(t));

    const DEFERRED_INTENT_PHRASES: &[&str] = &[
        "i can use ",
        "i could use ",
        "i'll use ",
        "i will use ",
        "let me use ",
        "let me look ",
        "let me search",
        "let me check",
        "let me find",
        "let me fetch",
        "let me run ",
        "i'll look ",
        "i'll search",
        "i'll check",
        "i'll find",
        "i'll fetch",
        "i will search",
        "i will look",
        "i will fetch",
        "i can search",
        "i can look up",
        "i can look this up",
        "i can run ",
        "i can fetch",
        "using the web tool",
        "use the web tool",
        "using a web search",
        "use a reverse image",
        "run a reverse image",
        "perform a reverse image",
        "thinking about using",
        "would need to use",
        "should use the",
        "next, i'll",
        "next i will",
        "going to search",
        "going to look up",
    ];
    let expresses_deferred_intent = DEFERRED_INTENT_PHRASES.iter().any(|p| lower.contains(p));

    // Classic small-LLM false refusal ("I cannot browse / cannot display images") even though tools exist
    const FALSE_INABILITY_PHRASES: &[&str] = &[
        "i cannot browse",
        "i can't browse",
        "i cannot search the web",
        "i can't search the web",
        "i don't have access to the internet",
        "i do not have access to the internet",
        "i cannot display images",
        "i can't display images",
        "i cannot show images",
        "i can't show images",
        "unable to display images",
        "cannot directly show images",
    ];
    let false_inability =
        tools_executed == 0 && FALSE_INABILITY_PHRASES.iter().any(|p| lower.contains(p));

    if tools_executed == 0 && (mentions_tool_name || expresses_deferred_intent || false_inability) {
        if wants_similar {
            return Some(
                "You paused to talk about what tool you could use instead of calling it. \
                 You HAVE live tools (`find_similar_images` and `reverse_image_search`). \
                 Do NOT narrate or stop — immediately emit `<tool_call>{\"name\": \"find_similar_images\", \"arguments\": {...}}</tool_call>` right now to fetch and display real visually similar images in Sonic's timeline."
                    .to_owned(),
            );
        }
        if wants_research {
            return Some(
                "You described a tool or lookup step instead of executing it. \
                 Do NOT stop or explain what you *could* do — immediately emit the `<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>` block right now (such as `reverse_image_search`, `find_similar_images`, `web_search`, or `content_identify`) to get verified results."
                    .to_owned(),
            );
        }
        return Some(
            "You mentioned taking an action or using a tool but did not emit a `<tool_call>` block. \
             Do not stop mid-plan — immediately emit the `<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>` block now and carry the task to completion."
                .to_owned(),
        );
    }

    // After 1 tool call has executed, only nudge if the model explicitly wrote a short
    // trailing promise without links/images — never loop aggressively after multiple tools ran.
    if tools_executed == 1
        && clean.len() < 320
        && expresses_deferred_intent
        && !lower.contains("http://")
        && !lower.contains("https://")
    {
        return Some(
            "You indicated a next tool step without executing it. Either emit the `<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>` block now, or present your complete final answer using the tool results already gathered."
                .to_owned(),
        );
    }

    None
}

fn derive_fallback_image_query(user_prompt: &str, model_draft: &str) -> String {
    let strip_noise = |s: &str| -> String {
        let mut cleaned = s.to_owned();
        for phrase in [
            "show me images similar to",
            "find images similar to",
            "images similar to the one i gave you",
            "images similar to this",
            "look up this image and show me",
            "look up this image",
            "similar to this image",
            "in the timeline",
            "in chat",
            "please",
            "can you",
        ] {
            let re_pat = phrase;
            let lower = cleaned.to_ascii_lowercase();
            if let Some(pos) = lower.find(re_pat) {
                cleaned.replace_range(pos..pos + re_pat.len(), " ");
            }
        }
        cleaned
            .split_whitespace()
            .filter(|w| !w.contains('\\') && !w.contains('/') && !w.starts_with("http"))
            .take(12)
            .collect::<Vec<_>>()
            .join(" ")
    };

    let q_prompt = strip_noise(user_prompt);
    if q_prompt.split_whitespace().count() >= 3 {
        return q_prompt;
    }
    let q_draft = strip_noise(&strip_thought_tags_for_display(model_draft));
    if q_draft.split_whitespace().count() >= 3 {
        return q_draft;
    }
    "digital illustration artwork concept art".to_owned()
}

async fn run_agentic_chat_turn(
    client: &reqwest::Client,
    mut turn: AgenticTurnInput,
    evt_tx: &Sender<DaemonEvent>,
    waker: &rune::Waker,
) {
    const MAX_TOOL_STEPS: usize = 12;
    let mut total_tokens: u64 = 0;
    let mut tools_executed: usize = 0;
    let mut executed_call_keys: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    let mut continuation_nudges: usize = 0;
    let mut visual_nudges: usize = 0;
    let mut auto_similar_fallback_done = false;
    let mut staged_tool_embeds: Vec<MarkdownImageEmbed> = Vec::new();
    let wants_similar_images =
        detect_similar_images_intent(&turn.prompt, !turn.attached_media_paths.is_empty());
    turn.perm_gate.watchdog.begin_turn();
    let blast_tracker = TurnBlastRadiusTracker::new();
    let snapshot_collector = TurnSnapshotCollector::new();
    let session_todos = Arc::new(std::sync::Mutex::new(turn.initial_todos.clone()));
    let session_cwd = Arc::new(std::sync::Mutex::new(turn.workspace_root.clone()));

    let emit_snapshot_if_modified =
        |collector: &TurnSnapshotCollector, thread_id: &str, timeline_len: usize, label: &str| {
            let entries: Vec<SnapshotFileEntry> = collector.into_entries();
            if !entries.is_empty() {
                let snap = TurnSnapshot {
                    id: format!("snap-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]),
                    thread_id: thread_id.to_owned(),
                    label: label.chars().take(64).collect(),
                    created_at: chrono::Utc::now(),
                    timeline_len,
                    files: entries,
                };
                let _ = evt_tx.send(DaemonEvent::TurnSnapshotCaptured {
                    snapshot: Box::new(snap),
                });
                waker();
            }
        };

    for step in 0..=MAX_TOOL_STEPS {
        if turn.cancel.load(Ordering::SeqCst) {
            emit_snapshot_if_modified(
                &snapshot_collector,
                &turn.thread_id,
                turn.snapshot_timeline_len,
                &turn.snapshot_label,
            );
            let _ = evt_tx.send(DaemonEvent::ChatReply {
                thread_id: turn.thread_id,
                reply: "*Generation stopped by user.*".to_owned(),
                tokens_est: total_tokens,
                tok_per_sec: None,
            });
            waker();
            return;
        }

        // Transient retry with exponential backoff (never retries Offline or Cancelled).
        let mut dispatch_result = Err(ChatDispatchError::Offline);
        for attempt in 0..=2u32 {
            dispatch_result = dispatch_streaming_chat_messages(client, &turn, evt_tx, waker).await;
            match &dispatch_result {
                Ok(_) | Err(ChatDispatchError::Offline) => break,
                Err(ChatDispatchError::Server(msg)) => {
                    let transient = msg.contains("502")
                        || msg.contains("503")
                        || msg.contains("504")
                        || msg.contains("timed out")
                        || msg.contains("stream error");
                    if !transient || attempt == 2 || turn.cancel.load(Ordering::SeqCst) {
                        break;
                    }
                    let delay_ms = 350u64 * (1u64 << attempt);
                    tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                }
            }
        }

        match dispatch_result {
            Ok((reply, tokens_est, tok_per_sec, was_cancelled, finish_reason)) => {
                total_tokens = total_tokens.saturating_add(tokens_est);
                if was_cancelled {
                    emit_snapshot_if_modified(
                        &snapshot_collector,
                        &turn.thread_id,
                        turn.snapshot_timeline_len,
                        &turn.snapshot_label,
                    );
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

                let calls = if step < MAX_TOOL_STEPS {
                    parse_all_tool_calls(&reply)
                } else {
                    Vec::new()
                };

                if !calls.is_empty() {
                    // Check if the agent posed an interactive `ask_user` question first.
                    if let Some(q_call) = calls.iter().find(|c| c.name == "ask_user") {
                        let header = q_call
                            .arguments
                            .get("header")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("Question")
                            .to_owned();
                        let question_text = q_call
                            .arguments
                            .get("question")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("Please clarify how you want to proceed.")
                            .to_owned();
                        let options = q_call
                            .arguments
                            .get("options")
                            .and_then(serde_json::Value::as_array)
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|v| {
                                        let label = v
                                            .get("label")
                                            .and_then(serde_json::Value::as_str)
                                            .or_else(|| v.as_str())?
                                            .trim()
                                            .to_owned();
                                        let description = v
                                            .get("description")
                                            .and_then(serde_json::Value::as_str)
                                            .unwrap_or("")
                                            .to_owned();
                                        Some(QuestionOption { label, description })
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_default();
                        let allow_freeform = q_call
                            .arguments
                            .get("allow_freeform")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(true);
                        let q = PendingQuestion {
                            id: format!("q-{}", &uuid::Uuid::new_v4().simple().to_string()[..8]),
                            header,
                            question: question_text.clone(),
                            options,
                            allow_freeform,
                        };
                        emit_snapshot_if_modified(
                            &snapshot_collector,
                            &turn.thread_id,
                            turn.snapshot_timeline_len,
                            &turn.snapshot_label,
                        );
                        let _ = evt_tx.send(DaemonEvent::QuestionAsked {
                            thread_id: turn.thread_id.clone(),
                            question: Box::new(q),
                        });
                        let _ = evt_tx.send(DaemonEvent::ChatReply {
                            thread_id: turn.thread_id,
                            reply: format!("**Waiting for your answer:** {question_text}"),
                            tokens_est: total_tokens,
                            tok_per_sec: (tok_per_sec > 0.1).then_some(tok_per_sec),
                        });
                        waker();
                        return;
                    }

                    // Deduplicate identical repeated tool calls in the same turn so small local
                    // LLMs can never get trapped re-executing the exact same tool call forever.
                    let mut fresh_calls: Vec<ParsedToolCall> = Vec::new();
                    let mut dup_calls: Vec<ParsedToolCall> = Vec::new();
                    for c in calls {
                        let sig = format!(
                            "{}:{}",
                            c.name,
                            serde_json::to_string(&c.arguments).unwrap_or_default()
                        );
                        if executed_call_keys.insert(sig) {
                            fresh_calls.push(c);
                        } else {
                            dup_calls.push(c);
                        }
                    }

                    if fresh_calls.is_empty() {
                        let dup_names = dup_calls
                            .iter()
                            .map(|c| c.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ");
                        turn.messages.push(ChatMessage {
                            role: ChatRole::Assistant,
                            content: Some(MessageContent::Text(reply)),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        });
                        turn.messages.push(ChatMessage {
                            role: ChatRole::User,
                            content: Some(MessageContent::Text(format!(
                                "<system-update>\nYou already ran `{dup_names}` with those exact arguments earlier in this turn and received their full results above. Do NOT call any more tools — write your rich, expressive final response to the user right now using the results already gathered above, including all verified Markdown links and image embeds.\n</system-update>"
                            ))),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        });
                        waker();
                        continue;
                    }

                    let calls = fresh_calls;
                    let names_label = calls
                        .iter()
                        .map(|c| c.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    let _ = evt_tx.send(DaemonEvent::ChatStreamProgress {
                        state: Box::new(LiveGenerationState {
                            active: true,
                            thread_id: turn.thread_id.clone(),
                            phase: GenerationPhase::CallingTool,
                            partial_text: if calls.len() > 1 {
                                format!(
                                    "Running {} tools in parallel: {names_label}...",
                                    calls.len()
                                )
                            } else {
                                format!("Running {names_label}...")
                            },
                            tokens_generated: total_tokens,
                            max_tokens: u64::from(turn.max_tokens.max(256)),
                            tok_per_sec,
                            elapsed_ms: 0,
                        }),
                    });
                    waker();

                    let active_cwd = session_cwd
                        .lock()
                        .map(|g| g.clone())
                        .unwrap_or_else(|_| turn.workspace_root.clone());

                    let tool_ctx = ToolExecutionContext {
                        current_session_id: turn.thread_id.clone(),
                        sessions_snapshot: turn.sessions_snapshot.clone(),
                        sessions_path: turn.sessions_path.clone(),
                        soul_global_path: turn.soul_global_path.clone(),
                        browseros_mcp_url: turn.browseros_mcp_url.clone(),
                        browseros_mcp_enabled: turn.browseros_mcp_enabled,
                        mcp_servers: turn.mcp_servers.clone(),
                        mcp_pool: turn.mcp_pool.clone(),
                        attached_media_paths: turn.attached_media_paths.clone(),
                        blast_radius: turn.blast_radius.clone(),
                        blast_tracker: blast_tracker.clone(),
                        snapshot_collector: snapshot_collector.clone(),
                        auto_format_on_edit: turn.auto_format_on_edit,
                        session_todos: session_todos.clone(),
                        session_cwd: session_cwd.clone(),
                        background_jobs: turn.bg_jobs.clone(),
                        subagent_depth: turn.subagent_depth,
                    };

                    // Execute all parsed tool calls concurrently via join_all, each gated through
                    // the real blocking `tokio::sync::oneshot` PermissionPolicyEngine + Watchdog!
                    let futs = calls.iter().map(|call| {
                        let policy_c = turn.policy.clone();
                        let cwd_c = active_cwd.clone();
                        let ctx_c = tool_ctx.clone();
                        let http_c = client.clone();
                        let server_url_c = turn.server_url.clone();
                        let model_c = turn.model.clone();
                        let tid_c = turn.thread_id.clone();
                        let tx_c = evt_tx.clone();
                        let wk_c = waker.clone();
                        let cancel_c = turn.cancel.clone();
                        let gate_c = turn.perm_gate.clone();
                        let call_c = call.clone();
                        async move {
                            let t0 = Instant::now();
                            let perm_req = build_permission_request(&call_c, &cwd_c);
                            if let Err(denied) = enforce_permission_gate(
                                &gate_c, &tid_c, &perm_req, &cancel_c, &tx_c, &wk_c,
                            )
                            .await
                            {
                                return ToolExecutionOutcome {
                                    tool_name: call_c.name.clone(),
                                    target: perm_req.target,
                                    allowed: false,
                                    exit_ok: false,
                                    output: denied,
                                    duration_ms: t0.elapsed().as_millis() as u64,
                                };
                            }
                            if call_c.name == "background_run" {
                                return exec_background_run_tool(
                                    &call_c, &tid_c, &policy_c, &cwd_c, &ctx_c, tx_c, wk_c,
                                );
                            }
                            if call_c.name == "spawn_subagent" {
                                return exec_spawn_subagent_tool(
                                    &call_c,
                                    SubagentRunParams {
                                        client: &http_c,
                                        server_url: &server_url_c,
                                        model: &model_c,
                                        thread_id: &tid_c,
                                        policy: &policy_c,
                                        workspace_root: &cwd_c,
                                        ctx: &ctx_c,
                                        perm_gate: &gate_c,
                                        evt_tx: &tx_c,
                                        waker: &wk_c,
                                        cancel: cancel_c,
                                    },
                                )
                                .await;
                            }
                            execute_sandboxed_tool_with_context(
                                &call_c, &policy_c, &cwd_c, &http_c, &ctx_c,
                            )
                            .await
                        }
                    });
                    let outcomes: Vec<ToolExecutionOutcome> = futures::future::join_all(futs).await;

                    turn.messages.push(ChatMessage {
                        role: ChatRole::Assistant,
                        content: Some(MessageContent::Text(reply)),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });

                    let mut todos_changed = false;
                    let mut cwd_changed: Option<String> = None;
                    let mut vision_screenshots: Vec<PathBuf> = Vec::new();

                    for (idx, outcome) in outcomes.into_iter().enumerate() {
                        tools_executed = tools_executed.saturating_add(1);
                        let tool_embeds = extract_markdown_image_embeds(&outcome.output);
                        let is_visual_app_tool = matches!(
                            outcome.tool_name.as_str(),
                            "browseros_run" | "mcp_call_tool"
                        );
                        for emb in tool_embeds {
                            if is_visual_app_tool && vision_screenshots.len() < 2 {
                                vision_screenshots.push(emb.path.clone());
                            }
                            let key = emb.path.to_string_lossy().to_ascii_lowercase();
                            if !staged_tool_embeds
                                .iter()
                                .any(|e| e.path.to_string_lossy().eq_ignore_ascii_case(&key))
                            {
                                staged_tool_embeds.push(emb);
                            }
                        }
                        let updated_soul = (outcome.tool_name == "update_soul"
                            && outcome.allowed
                            && outcome.exit_ok)
                            .then(|| PathBuf::from(&outcome.target));
                        if outcome.tool_name == "todo_write" && outcome.exit_ok {
                            todos_changed = true;
                        }
                        if outcome.tool_name == "cd" && outcome.exit_ok {
                            cwd_changed = Some(outcome.target.clone());
                        }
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
                            tool_call_id: Some(format!("call-{step}-{idx}")),
                        });
                    }

                    // Feed BrowserOS / MCP screenshots directly into the model's vision encoder
                    // so Sonic can truly SEE what's on the browser screen before its next action!
                    if !vision_screenshots.is_empty() {
                        let mut parts = vec![ContentPart::Text {
                            text: "<system-update>\nVisual screenshot(s) returned by the browser/MCP tool above are attached below for you to see and inspect before deciding your next action or reply.\n</system-update>".to_owned(),
                        }];
                        for img_path in vision_screenshots {
                            parts.push(ContentPart::from_local_image_path(
                                img_path.display().to_string(),
                            ));
                        }
                        turn.messages.push(ChatMessage {
                            role: ChatRole::User,
                            content: Some(MessageContent::Parts(parts)),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        });
                    }

                    if todos_changed && let Ok(g) = session_todos.lock() {
                        let _ = evt_tx.send(DaemonEvent::TodosUpdated {
                            thread_id: turn.thread_id.clone(),
                            todos: g.clone(),
                        });
                    }
                    if let Some(new_cwd) = cwd_changed {
                        turn.workspace_root = PathBuf::from(&new_cwd);
                        let _ = evt_tx.send(DaemonEvent::SessionCwdUpdated {
                            thread_id: turn.thread_id.clone(),
                            cwd: new_cwd,
                        });
                    }
                    waker();
                    continue;
                }

                // Self-Looping Action Continuation: if the model narrated what tool it *could*
                // use and stopped without emitting a `<tool_call>`, nudge it cleanly and keep
                // looping so small local LLMs reliably follow through to real execution!
                if step + 1 < MAX_TOOL_STEPS
                    && continuation_nudges < 2
                    && let Some(nudge) = detect_stalled_tool_intent(
                        &reply,
                        &turn.prompt,
                        tools_executed,
                        !turn.attached_media_paths.is_empty(),
                    )
                {
                    continuation_nudges += 1;
                    let media_hint = if let Some(first_media) = turn.attached_media_paths.first() {
                        format!(
                            "\nAttached media path you can pass directly as `\"path\"`: `{}`",
                            first_media.display()
                        )
                    } else {
                        String::new()
                    };
                    let _ = evt_tx.send(DaemonEvent::ChatStreamProgress {
                        state: Box::new(LiveGenerationState {
                            active: true,
                            thread_id: turn.thread_id.clone(),
                            phase: GenerationPhase::Thinking,
                            partial_text: "Looping thought -> executing requested action..."
                                .to_owned(),
                            tokens_generated: total_tokens,
                            max_tokens: u64::from(turn.max_tokens.max(256)),
                            tok_per_sec,
                            elapsed_ms: 0,
                        }),
                    });
                    waker();
                    turn.messages.push(ChatMessage {
                        role: ChatRole::Assistant,
                        content: Some(MessageContent::Text(reply)),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                    turn.messages.push(ChatMessage {
                        role: ChatRole::User,
                        content: Some(MessageContent::Text(format!(
                            "<system-update>\n{nudge}{media_hint}\n</system-update>"
                        ))),
                        name: None,
                        tool_calls: None,
                        tool_call_id: None,
                    });
                    continue;
                }

                // Visual / Similar-Images Fulfillment Loop: when the user asked to see similar
                // images or visual references in the timeline and no images have been staged yet,
                // either nudge the model once to call `find_similar_images` OR run a permission-
                // gated `find_similar_images` assist so the user ALWAYS gets real images in chat!
                if step + 1 < MAX_TOOL_STEPS
                    && wants_similar_images
                    && staged_tool_embeds.is_empty()
                    && !matches!(turn.policy.network, ThreadNetworkPolicy::Blocked)
                {
                    if visual_nudges == 0 {
                        visual_nudges += 1;
                        let path_part = turn
                            .attached_media_paths
                            .first()
                            .map(|p| {
                                let p_str = p.to_string_lossy();
                                format!(
                                    "\"path\": {}, ",
                                    serde_json::to_string(p_str.as_ref()).unwrap_or_default()
                                )
                            })
                            .unwrap_or_default();
                        let _ = evt_tx.send(DaemonEvent::ChatStreamProgress {
                            state: Box::new(LiveGenerationState {
                                active: true,
                                thread_id: turn.thread_id.clone(),
                                phase: GenerationPhase::CallingTool,
                                partial_text: "Finding similar images for timeline gallery..."
                                    .to_owned(),
                                tokens_generated: total_tokens,
                                max_tokens: u64::from(turn.max_tokens.max(256)),
                                tok_per_sec,
                                elapsed_ms: 0,
                            }),
                        });
                        waker();
                        turn.messages.push(ChatMessage {
                            role: ChatRole::Assistant,
                            content: Some(MessageContent::Text(reply)),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        });
                        turn.messages.push(ChatMessage {
                            role: ChatRole::User,
                            content: Some(MessageContent::Text(format!(
                                "<system-update>\nThe user wants to SEE visually similar images directly inside the timeline gallery, not just text descriptions. Call `find_similar_images` right now using:\n<tool_call>{{\"name\": \"find_similar_images\", \"arguments\": {{{path_part}\"query\": \"<concise visual style and subject keywords>\", \"count\": 6}}}}</tool_call>\n</system-update>"
                            ))),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        });
                        continue;
                    } else if !auto_similar_fallback_done {
                        auto_similar_fallback_done = true;
                        let _ = evt_tx.send(DaemonEvent::ChatStreamProgress {
                            state: Box::new(LiveGenerationState {
                                active: true,
                                thread_id: turn.thread_id.clone(),
                                phase: GenerationPhase::CallingTool,
                                partial_text:
                                    "Running find_similar_images to populate timeline gallery..."
                                        .to_owned(),
                                tokens_generated: total_tokens,
                                max_tokens: u64::from(turn.max_tokens.max(256)),
                                tok_per_sec,
                                elapsed_ms: 0,
                            }),
                        });
                        waker();

                        let mut args = serde_json::Map::new();
                        if let Some(first_media) = turn.attached_media_paths.first() {
                            args.insert(
                                "path".to_owned(),
                                serde_json::Value::String(
                                    first_media.to_string_lossy().into_owned(),
                                ),
                            );
                        }
                        args.insert(
                            "query".to_owned(),
                            serde_json::Value::String(derive_fallback_image_query(
                                &turn.prompt,
                                &reply,
                            )),
                        );
                        args.insert("count".to_owned(), serde_json::Value::from(6u64));
                        let auto_call = ParsedToolCall {
                            name: "find_similar_images".to_owned(),
                            arguments: serde_json::Value::Object(args),
                            raw_block: "auto:find_similar_images".to_owned(),
                        };
                        let active_cwd = session_cwd
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_else(|_| turn.workspace_root.clone());
                        let tool_ctx = ToolExecutionContext {
                            current_session_id: turn.thread_id.clone(),
                            sessions_snapshot: turn.sessions_snapshot.clone(),
                            sessions_path: turn.sessions_path.clone(),
                            soul_global_path: turn.soul_global_path.clone(),
                            browseros_mcp_url: turn.browseros_mcp_url.clone(),
                            browseros_mcp_enabled: turn.browseros_mcp_enabled,
                            mcp_servers: turn.mcp_servers.clone(),
                            mcp_pool: turn.mcp_pool.clone(),
                            attached_media_paths: turn.attached_media_paths.clone(),
                            blast_radius: turn.blast_radius.clone(),
                            blast_tracker: blast_tracker.clone(),
                            snapshot_collector: snapshot_collector.clone(),
                            auto_format_on_edit: turn.auto_format_on_edit,
                            session_todos: session_todos.clone(),
                            session_cwd: session_cwd.clone(),
                            background_jobs: turn.bg_jobs.clone(),
                            subagent_depth: turn.subagent_depth,
                        };
                        let t0 = Instant::now();
                        let perm_req = build_permission_request(&auto_call, &active_cwd);
                        let outcome = match enforce_permission_gate(
                            &turn.perm_gate,
                            &turn.thread_id,
                            &perm_req,
                            &turn.cancel,
                            evt_tx,
                            waker,
                        )
                        .await
                        {
                            Ok(()) => {
                                execute_sandboxed_tool_with_context(
                                    &auto_call,
                                    &turn.policy,
                                    &active_cwd,
                                    client,
                                    &tool_ctx,
                                )
                                .await
                            }
                            Err(denied) => ToolExecutionOutcome {
                                tool_name: auto_call.name.clone(),
                                target: perm_req.target,
                                allowed: false,
                                exit_ok: false,
                                output: denied,
                                duration_ms: t0.elapsed().as_millis() as u64,
                            },
                        };
                        tools_executed = tools_executed.saturating_add(1);
                        for emb in extract_markdown_image_embeds(&outcome.output) {
                            let key = emb.path.to_string_lossy().to_ascii_lowercase();
                            if !staged_tool_embeds
                                .iter()
                                .any(|e| e.path.to_string_lossy().eq_ignore_ascii_case(&key))
                            {
                                staged_tool_embeds.push(emb);
                            }
                        }
                        let _ = evt_tx.send(DaemonEvent::ToolExecuted {
                            thread_id: turn.thread_id.clone(),
                            tool_name: outcome.tool_name.clone(),
                            target: outcome.target.clone(),
                            allowed: outcome.allowed,
                            exit_ok: outcome.exit_ok,
                            output: outcome.output.clone(),
                            duration_ms: outcome.duration_ms,
                        });
                        turn.messages.push(ChatMessage {
                            role: ChatRole::Assistant,
                            content: Some(MessageContent::Text(reply)),
                            name: None,
                            tool_calls: None,
                            tool_call_id: None,
                        });
                        turn.messages.push(ChatMessage {
                            role: ChatRole::Tool,
                            content: Some(MessageContent::Text(format!(
                                "TOOL RESULT ({}) from find_similar_images({}):\n{}\n\nNow write a rich, expressive, thorough reply presenting these visually similar images, describing what makes their style/composition connect to the user's request, and include the Markdown image lines and clickable source links.",
                                if outcome.exit_ok { "OK" } else { "ERROR" },
                                outcome.target,
                                outcome.output
                            ))),
                            name: Some("find_similar_images".to_owned()),
                            tool_calls: None,
                            tool_call_id: Some(format!("call-{step}-auto-similar")),
                        });
                        waker();
                        continue;
                    }
                }

                emit_snapshot_if_modified(
                    &snapshot_collector,
                    &turn.thread_id,
                    turn.snapshot_timeline_len,
                    &turn.snapshot_label,
                );

                let mut final_reply = strip_thought_tags_for_display(&reply);
                // Guarantee any verified images staged by tools during this turn are rendered
                // directly in the timeline even if a small model forgot to echo the `![](path)` lines.
                if !staged_tool_embeds.is_empty() {
                    let already_in_reply = extract_markdown_image_embeds(&final_reply);
                    let mut missing_lines = Vec::new();
                    for emb in &staged_tool_embeds {
                        let key = emb.path.to_string_lossy().to_ascii_lowercase();
                        if !already_in_reply
                            .iter()
                            .any(|e| e.path.to_string_lossy().eq_ignore_ascii_case(&key))
                        {
                            missing_lines.push(format!("![{}]({})", emb.alt, emb.path.display()));
                            if let Some(ref src) = emb.source_url
                                && !final_reply.contains(src)
                            {
                                missing_lines.push(format!("[{}]({})", emb.alt, src));
                            }
                        }
                    }
                    if !missing_lines.is_empty() {
                        if !final_reply.is_empty() {
                            final_reply.push_str("\n\n");
                        }
                        final_reply.push_str(&missing_lines.join("\n"));
                    }
                }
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

fn exec_background_run_tool(
    call: &ParsedToolCall,
    thread_id: &str,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    evt_tx: Sender<DaemonEvent>,
    waker: rune::Waker,
) -> ToolExecutionOutcome {
    let t0 = Instant::now();
    let command = call
        .arguments
        .get("command")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    let cwd_raw = call
        .arguments
        .get("cwd")
        .and_then(serde_json::Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root.to_path_buf());
    if command.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "background_run".to_owned(),
            target: "<empty>".to_owned(),
            allowed: true,
            exit_ok: false,
            output: "background_run requires a non-empty `command`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }
    if let Err(blocked) = check_command_blast_radius(&command, &ctx.blast_radius) {
        return ToolExecutionOutcome {
            tool_name: "background_run".to_owned(),
            target: command,
            allowed: false,
            exit_ok: false,
            output: blocked,
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }
    let cwd = match check_path_allowed(&cwd_raw, false, policy, workspace_root) {
        Ok(p) => p,
        Err(denied) => {
            return ToolExecutionOutcome {
                tool_name: "background_run".to_owned(),
                target: command,
                allowed: false,
                exit_ok: false,
                output: denied,
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };
    let job = ctx.background_jobs.spawn_command(
        thread_id.to_owned(),
        command.clone(),
        cwd,
        move |done_job| {
            let _ = evt_tx.send(DaemonEvent::BackgroundJobFinished {
                job: Box::new(done_job),
            });
            waker();
        },
    );
    ToolExecutionOutcome {
        tool_name: "background_run".to_owned(),
        target: job.id.clone(),
        allowed: true,
        exit_ok: true,
        output: format!(
            "Started background job `{}` for `{}`. You will receive a `<background-result>` notification when it completes, or inspect with `background_status` / cancel with `background_cancel`.",
            job.id, job.command
        ),
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

struct SubagentRunParams<'a> {
    client: &'a reqwest::Client,
    server_url: &'a str,
    model: &'a str,
    thread_id: &'a str,
    policy: &'a ThreadSandboxPolicy,
    workspace_root: &'a Path,
    ctx: &'a ToolExecutionContext,
    perm_gate: &'a PermissionGateContext,
    evt_tx: &'a Sender<DaemonEvent>,
    waker: &'a rune::Waker,
    cancel: Arc<AtomicBool>,
}

async fn exec_spawn_subagent_tool(
    call: &ParsedToolCall,
    params: SubagentRunParams<'_>,
) -> ToolExecutionOutcome {
    let SubagentRunParams {
        client,
        server_url,
        model,
        thread_id,
        policy,
        workspace_root,
        ctx,
        perm_gate,
        evt_tx,
        waker,
        cancel,
    } = params;
    let t0 = Instant::now();
    let role = call
        .arguments
        .get("role")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("Specialist Subagent")
        .trim()
        .to_owned();
    let prompt = call
        .arguments
        .get("prompt")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    if prompt.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "spawn_subagent".to_owned(),
            target: role,
            allowed: true,
            exit_ok: false,
            output: "spawn_subagent requires a non-empty `prompt`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }
    if ctx.subagent_depth >= MAX_SUBAGENT_DEPTH {
        return ToolExecutionOutcome {
            tool_name: "spawn_subagent".to_owned(),
            target: role,
            allowed: false,
            exit_ok: false,
            output: format!(
                "SUBAGENT DEPTH LIMIT: Already at depth {} (max {MAX_SUBAGENT_DEPTH}). Complete the work directly.",
                ctx.subagent_depth
            ),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mut sub_messages = vec![
        ChatMessage {
            role: ChatRole::System,
            content: Some(MessageContent::Text(format!(
                "You are a focused child subagent ({role}) spawned at depth {} inside Sonic. Complete the delegated task concisely using read-only/local tools if needed and return a crisp structured report. Do not spawn further subagents unless strictly necessary.\nWorkspace: {}",
                ctx.subagent_depth + 1,
                workspace_root.display()
            ))),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::User,
            content: Some(MessageContent::Text(prompt)),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        },
    ];

    let mut child_ctx = ctx.clone();
    child_ctx.subagent_depth = ctx.subagent_depth.saturating_add(1);
    let mut final_report = String::new();
    let mut tool_steps = 0usize;

    for sub_step in 0..=4usize {
        if cancel.load(Ordering::SeqCst) {
            return ToolExecutionOutcome {
                tool_name: "spawn_subagent".to_owned(),
                target: role,
                allowed: true,
                exit_ok: false,
                output: "Subagent tree cancelled (stop-tree).".to_owned(),
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
        let req = ChatCompletionRequest {
            model: model.to_owned(),
            messages: sub_messages.clone(),
            temperature: Some(0.0),
            top_p: Some(0.95),
            max_tokens: Some(1024),
            stream: Some(false),
            enable_thinking: Some(false),
            ..ChatCompletionRequest::default()
        };
        let resp = match client
            .post(format!("{server_url}/v1/chat/completions"))
            .timeout(Duration::from_secs(90))
            .json(&req)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => r,
            Ok(r) => {
                return ToolExecutionOutcome {
                    tool_name: "spawn_subagent".to_owned(),
                    target: role,
                    allowed: true,
                    exit_ok: false,
                    output: format!("Subagent HTTP error {}", r.status()),
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }
            Err(e) => {
                return ToolExecutionOutcome {
                    tool_name: "spawn_subagent".to_owned(),
                    target: role,
                    allowed: true,
                    exit_ok: false,
                    output: format!("Subagent request failed: {e}"),
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }
        };
        let raw_reply = resp
            .json::<serde_json::Value>()
            .await
            .ok()
            .and_then(|v| {
                v.pointer("/choices/0/message/content")
                    .and_then(serde_json::Value::as_str)
                    .map(ToOwned::to_owned)
            })
            .unwrap_or_default();
        let sub_calls = if sub_step < 4 {
            parse_all_tool_calls(&raw_reply)
        } else {
            Vec::new()
        };
        if sub_calls.is_empty() {
            final_report = strip_thought_tags_for_display(&raw_reply);
            break;
        }
        sub_messages.push(ChatMessage {
            role: ChatRole::Assistant,
            content: Some(MessageContent::Text(raw_reply)),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        });
        for (idx, sc) in sub_calls.iter().enumerate() {
            tool_steps += 1;
            let sc_req = build_permission_request(sc, workspace_root);
            let res = match enforce_permission_gate(
                perm_gate, thread_id, &sc_req, &cancel, evt_tx, waker,
            )
            .await
            {
                Ok(()) => {
                    execute_sandboxed_tool_with_context(
                        sc,
                        policy,
                        workspace_root,
                        client,
                        &child_ctx,
                    )
                    .await
                }
                Err(denied) => ToolExecutionOutcome {
                    tool_name: sc.name.clone(),
                    target: sc_req.target,
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: 0,
                },
            };
            sub_messages.push(ChatMessage {
                role: ChatRole::Tool,
                content: Some(MessageContent::Text(format!(
                    "{}({}): {}",
                    res.tool_name, res.target, res.output
                ))),
                name: Some(res.tool_name),
                tool_calls: None,
                tool_call_id: Some(format!("sub-{sub_step}-{idx}")),
            });
        }
    }

    let elapsed_ms = t0.elapsed().as_millis() as u64;
    ToolExecutionOutcome {
        tool_name: "spawn_subagent".to_owned(),
        target: role.clone(),
        allowed: true,
        exit_ok: true,
        output: format!(
            "[Subagent Report · {role} · depth {} · {tool_steps} tool(s) · {elapsed_ms} ms]\n{}",
            child_ctx.subagent_depth,
            if final_report.is_empty() {
                "(no summary returned)"
            } else {
                &final_report
            }
        ),
        duration_ms: elapsed_ms,
    }
}

async fn run_oneshot_local_completion(
    client: &reqwest::Client,
    server_url: &str,
    model: &str,
    system: &str,
    user: &str,
    max_tokens: u32,
) -> Result<String, String> {
    let req = ChatCompletionRequest {
        model: model.to_owned(),
        messages: vec![
            ChatMessage {
                role: ChatRole::System,
                content: Some(MessageContent::Text(system.to_owned())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
            ChatMessage {
                role: ChatRole::User,
                content: Some(MessageContent::Text(user.to_owned())),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            },
        ],
        temperature: Some(0.0),
        top_p: Some(0.9),
        max_tokens: Some(max_tokens),
        stream: Some(false),
        enable_thinking: Some(false),
        ..ChatCompletionRequest::default()
    };
    let resp = client
        .post(format!("{server_url}/v1/chat/completions"))
        .timeout(Duration::from_secs(45))
        .json(&req)
        .send()
        .await
        .map_err(|e| format!("Local engine unreachable: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Local engine HTTP {}", resp.status()));
    }
    let val = resp
        .json::<serde_json::Value>()
        .await
        .map_err(|e| format!("Invalid JSON response: {e}"))?;
    let raw = val
        .pointer("/choices/0/message/content")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    Ok(strip_thought_tags_for_display(raw))
}

async fn probe_mcp_server(
    client: &reqwest::Client,
    transport: &str,
    endpoint_or_cmd: &str,
) -> (bool, String) {
    if transport.eq_ignore_ascii_case("stdio") {
        let bin = endpoint_or_cmd
            .split_whitespace()
            .next()
            .unwrap_or_default();
        if bin.is_empty() {
            return (false, "Empty stdio command".to_owned());
        }
        let found = which_in_path(bin);
        return if found {
            (true, format!("Executable `{bin}` resolved on PATH"))
        } else {
            (false, format!("Executable `{bin}` not found on PATH"))
        };
    }
    if !is_loopback_url(endpoint_or_cmd) {
        return (
            false,
            "Refused non-loopback MCP endpoint (Sonic stays strictly local 127.0.0.1)".to_owned(),
        );
    }
    match client
        .get(endpoint_or_cmd)
        .timeout(Duration::from_secs(3))
        .send()
        .await
    {
        Ok(resp) => (true, format!("Reachable (HTTP {})", resp.status().as_u16())),
        Err(e) => (false, format!("Unreachable: {e}")),
    }
}

fn which_in_path(bin: &str) -> bool {
    if Path::new(bin).is_file() {
        return true;
    }
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&paths) {
        if dir.join(bin).is_file() {
            return true;
        }
        #[cfg(windows)]
        if dir.join(format!("{bin}.exe")).is_file() || dir.join(format!("{bin}.cmd")).is_file() {
            return true;
        }
    }
    false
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
        temperature: Some(eff_temp),
        top_p: Some(0.95),
        max_tokens: Some(max_tokens),
        stream: Some(true),
        kv_prefix_slot: Some(format!("sonic-thread-{}", turn.thread_id)),
        enable_thinking: Some(turn.enable_thinking),
        ..ChatCompletionRequest::default()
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
    let mut usage_completion_tokens: Option<u64> = None;
    let mut engine_tps: Option<f64> = None;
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
                if let Some(ct) = val
                    .pointer("/usage/completion_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .filter(|&n| n > 0)
                {
                    usage_completion_tokens = Some(ct);
                }
                if let Some(tps) = val
                    .pointer("/timings/predicted_per_second")
                    .and_then(serde_json::Value::as_f64)
                    .filter(|v| v.is_finite() && *v > 0.0)
                {
                    engine_tps = Some(tps);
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
                    let tok_per_sec = engine_tps.unwrap_or(tokens_generated as f64 / elapsed_secs);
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
            if let Some(ct) = val
                .pointer("/usage/completion_tokens")
                .and_then(serde_json::Value::as_u64)
                .filter(|&n| n > 0)
            {
                usage_completion_tokens = Some(ct);
            }
            if let Some(tps) = val
                .pointer("/timings/predicted_per_second")
                .and_then(serde_json::Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0)
            {
                engine_tps = Some(tps);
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
            }
        }
    }

    let elapsed_secs = (t0.elapsed().as_millis() as f64 / 1000.0).max(0.05);
    let final_tok = usage_completion_tokens
        .unwrap_or_else(|| tokens_generated.max((accumulated.len() as u64 / 4).max(1)));
    let final_tps = engine_tps.unwrap_or_else(|| final_tok as f64 / elapsed_secs);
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
        ("<tool_call>", "</tool_call>"),
        ("<|call>", "<call|>"),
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
    // Strip leaked bare Gemma 4 `thought\n...` preamble when `sonic-server` omitted `<|channel>`
    // delimiter tokens around an internal reasoning block.
    let trimmed = s.trim_start();
    if let Some(rest) = trimmed
        .strip_prefix("thought\r\n")
        .or_else(|| trimmed.strip_prefix("thought\n"))
    {
        let lower_rest = rest.to_ascii_lowercase();
        if let Some(split_pos) = rest.rfind("\n\n") {
            let tail = rest[split_pos + 2..].trim();
            if !tail.is_empty()
                && !tail.to_ascii_lowercase().starts_with("i will execute")
                && !tail.to_ascii_lowercase().starts_with("the user is ")
            {
                return tail.to_owned();
            }
        }
        if lower_rest.starts_with("the user ")
            || lower_rest.starts_with("i need to ")
            || lower_rest.starts_with("i must ")
            || lower_rest.starts_with("i will execute")
        {
            return String::new();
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
        temperature: Some(0.0),
        top_p: Some(0.9),
        max_tokens: Some(24),
        stream: Some(false),
        enable_thinking: Some(false),
        ..ChatCompletionRequest::default()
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
            "vram_total_bytes": 8_585_740_288u64,
            "mmproj_loaded": true,
            "eagle_loaded": true
        });
        let parsed = parse_server_telemetry_json(&payload);
        assert_eq!(parsed.decode_tok_per_sec, Some(300.49));
        assert!((parsed.vram_used_gib.expect("vram_used_gib") - 4.8027).abs() < 0.01);
        assert!((parsed.vram_total_gib.expect("vram_total_gib") - 7.9961).abs() < 0.01);
        assert!(parsed.mmproj_loaded);
        assert!(parsed.eagle_loaded);

        let empty = parse_server_telemetry_json(&serde_json::json!({
            "decode_tok_per_sec": 0.0,
            "vram_used_bytes": 0u64
        }));
        assert_eq!(empty.decode_tok_per_sec, None);
        assert_eq!(empty.vram_used_gib, None);
        assert_eq!(empty.vram_total_gib, None);
        assert!(!empty.mmproj_loaded);
        assert!(!empty.eagle_loaded);
    }

    #[tokio::test]
    async fn blocking_oneshot_gate_pauses_dangerous_command_until_resolved() {
        let tmp = std::env::temp_dir().join(format!(
            "sonic-perm-gate-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let global_toml = tmp.join("global_permissions.toml");
        let engine = PermissionPolicyEngine::load_from_paths(
            Some(tmp.clone()),
            Some(global_toml.clone()),
            None,
        )
        .expect("engine");
        let gate = PermissionGateContext::new(engine, AgentSafetyWatchdog::default());
        let cancel = Arc::new(AtomicBool::new(false));
        let (evt_tx, evt_rx) = mpsc::channel::<DaemonEvent>();
        let waker: rune::Waker = Arc::new(|| {});

        // 1. Safe read-only command passes immediately without blocking
        let safe_req =
            PermissionCheckRequest::shell("run_command", "git status").with_workspace_root(&tmp);
        assert!(
            enforce_permission_gate(&gate, "thr-1", &safe_req, &cancel, &evt_tx, &waker)
                .await
                .is_ok()
        );

        async fn wait_for_perm_req(rx: &Receiver<DaemonEvent>) -> LivePermissionRequest {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                while let Ok(ev) = rx.try_recv() {
                    if let DaemonEvent::PermissionRequested { request, .. } = ev {
                        return *request;
                    }
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for DaemonEvent::PermissionRequested"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }

        // 2. Dangerous `rm -rf ./dist` blocks on oneshot until user resolves Deny
        let risky_req =
            PermissionCheckRequest::shell("run_command", "rm -rf ./dist").with_workspace_root(&tmp);
        let gate_bg = gate.clone();
        let cancel_bg = cancel.clone();
        let tx_bg = evt_tx.clone();
        let wk_bg = waker.clone();
        let handle = tokio::spawn(async move {
            enforce_permission_gate(&gate_bg, "thr-1", &risky_req, &cancel_bg, &tx_bg, &wk_bg).await
        });

        let req_ev = wait_for_perm_req(&evt_rx).await;
        assert!(req_ev.evaluation.risk >= RiskTier::Critical);
        let req_id = req_ev.request_id;
        // Still blocked while pending
        assert!(!handle.is_finished());
        let sender = gate
            .pending_approvals
            .lock()
            .await
            .remove(&req_id)
            .expect("pending waiter");
        sender
            .send(PermissionDecision {
                grant: PermissionGrantChoice::Deny,
                typed_phrase: None,
            })
            .expect("send deny");
        let outcome = handle.await.expect("join");
        assert!(outcome.is_err());
        assert!(outcome.unwrap_err().contains("PERMISSION DENIED"));

        // 3. HardDeny (`rm -rf /`) rejects wrong phrase and allows ONLY exact phrase
        let hard_req =
            PermissionCheckRequest::shell("run_command", "rm -rf /").with_workspace_root(&tmp);
        let gate_hd = gate.clone();
        let cancel_hd = cancel.clone();
        let tx_hd = evt_tx.clone();
        let wk_hd = waker.clone();
        let hard_handle = tokio::spawn(async move {
            enforce_permission_gate(&gate_hd, "thr-1", &hard_req, &cancel_hd, &tx_hd, &wk_hd).await
        });
        let hd_ev = wait_for_perm_req(&evt_rx).await;
        assert_eq!(hd_ev.evaluation.decision, PermissionAction::HardDeny);
        let hd_id = hd_ev.request_id;
        let expected_phrase = hd_ev
            .evaluation
            .confirmation_phrase
            .expect("confirmation phrase");
        let sender = gate
            .pending_approvals
            .lock()
            .await
            .remove(&hd_id)
            .expect("hard waiter");
        sender
            .send(PermissionDecision {
                grant: PermissionGrantChoice::ApproveOnce,
                typed_phrase: Some("WRONG PHRASE".to_owned()),
            })
            .expect("send wrong phrase");
        assert!(hard_handle.await.expect("join").is_err());

        // Watchdog should have accumulated risk score from previous Critical/HardDeny blocks;
        // reset watchdog cleanly to test exact HardDeny confirmation phrase override.
        gate.watchdog.reset();

        // Now send exact phrase -> succeeds once
        let hard_req2 =
            PermissionCheckRequest::shell("run_command", "rm -rf /").with_workspace_root(&tmp);
        let gate_hd2 = gate.clone();
        let cancel_hd2 = cancel.clone();
        let tx_hd2 = evt_tx.clone();
        let wk_hd2 = waker.clone();
        let hard_handle2 = tokio::spawn(async move {
            enforce_permission_gate(
                &gate_hd2,
                "thr-1",
                &hard_req2,
                &cancel_hd2,
                &tx_hd2,
                &wk_hd2,
            )
            .await
        });
        let hd_id2 = wait_for_perm_req(&evt_rx).await.request_id;
        let sender = gate
            .pending_approvals
            .lock()
            .await
            .remove(&hd_id2)
            .expect("hard waiter 2");
        sender
            .send(PermissionDecision {
                grant: PermissionGrantChoice::ApproveOnce,
                typed_phrase: Some(expected_phrase),
            })
            .expect("send valid phrase");
        assert!(hard_handle2.await.expect("join").is_ok());

        // 4. AlwaysAllow persists rule to permissions.toml (using a Medium-risk mutating command)
        let perm_req = PermissionCheckRequest::shell("run_command", "git commit -m release")
            .with_workspace_root(&tmp);
        let gate_aa = gate.clone();
        let cancel_aa = cancel.clone();
        let tx_aa = evt_tx.clone();
        let wk_aa = waker.clone();
        let aa_handle = tokio::spawn(async move {
            enforce_permission_gate(&gate_aa, "thr-1", &perm_req, &cancel_aa, &tx_aa, &wk_aa).await
        });
        let aa_id = wait_for_perm_req(&evt_rx).await.request_id;
        let sender = gate
            .pending_approvals
            .lock()
            .await
            .remove(&aa_id)
            .expect("aa waiter");
        sender
            .send(PermissionDecision {
                grant: PermissionGrantChoice::AlwaysAllow,
                typed_phrase: None,
            })
            .expect("send always allow");
        assert!(aa_handle.await.expect("join").is_ok());
        assert!(global_toml.is_file());
        assert_eq!(gate.engine.list_persistent_rules().len(), 1);

        // Subsequent invocation of the exact same command now passes without prompting!
        let perm_req_again = PermissionCheckRequest::shell("run_command", "git commit -m release")
            .with_workspace_root(&tmp);
        assert!(
            enforce_permission_gate(&gate, "thr-1", &perm_req_again, &cancel, &evt_tx, &waker)
                .await
                .is_ok()
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
