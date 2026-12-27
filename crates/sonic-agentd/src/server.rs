//! Full local REST + SSE HTTP server (`axum` on `127.0.0.1:11436` by default)
//! exposing Sonic's 4-source Model Catalog, Resumable Downloader, Git Worktrees,
//! Hermes Memory, Context Manager, Skills, MCP, Sandbox, Cron, 3-Layer Extensibility, and Benchmarks.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path as AxumPath, Query, State};
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::Utc;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sonic_agent::{
    McpServerConfig, MemoryLayer, NewMemory, NewScheduledJob, SkillMetadata, SkillScope,
};
use sonic_ext::{PanelSlot, RunScriptRequest};
use sonic_protocol::ChatRole;
use sonic_sandbox::{ApprovalMode, CommandRequest, RuleSet, SandboxPolicy, SandboxRuntime};
use tokio::net::TcpListener;
use tokio_stream::wrappers::BroadcastStream;
use tower_http::cors::{Any, CorsLayer};

use crate::benchmarks::RunBenchmarksRequest;
use crate::catalog::CatalogSource;
use crate::downloader::StartDownloadRequest;
use crate::error::{DaemonError, DaemonResult};
use crate::harness_routes;
use crate::state::DaemonState;

/// Default bind address for `sonic-agentd`.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:11436";

/// Runs the local Sonic background daemon on `host:port` until Ctrl+C.
pub async fn run_daemon(
    host: &str,
    port: u16,
    workspace_root: std::path::PathBuf,
    data_dir: Option<std::path::PathBuf>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut config = crate::DaemonConfig::for_workspace(workspace_root);
    if let Some(dir) = data_dir {
        config.data_dir = dir;
    }
    let state = DaemonState::initialize(config)?;
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(
        "sonic server listening on http://{} (workspace: {})",
        listener.local_addr()?,
        state.workspace_root.display()
    );
    let router = build_router(state.clone());
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("received shutdown signal, stopping sonic server");
        })
        .await?;
    state.shutdown().await;
    Ok(())
}

/// Builds the complete Axum `Router` backed by `state`.
pub fn build_router(state: Arc<DaemonState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route("/api/health", get(health_handler))
        // Model Catalog & Resumable Downloader
        .route("/api/models/search", get(models_search_handler))
        .route("/api/models/files", get(models_files_handler))
        .route("/api/models/openface/stats", get(openface_stats_handler))
        .route("/api/models/local", get(models_local_handler))
        .route("/api/models/local/dirs", post(models_local_dirs_handler))
        .route("/api/downloads", get(downloads_list_handler))
        .route("/api/downloads/start", post(downloads_start_handler))
        .route("/api/downloads/{id}/pause", post(downloads_pause_handler))
        .route("/api/downloads/{id}/resume", post(downloads_resume_handler))
        .route("/api/downloads/{id}/cancel", post(downloads_cancel_handler))
        // Git Worktrees & Split Diffs
        .route(
            "/api/worktrees",
            get(worktrees_list_handler)
                .post(worktrees_create_handler)
                .delete(worktrees_delete_handler),
        )
        .route("/api/worktrees/diff", get(worktrees_diff_handler))
        .route("/api/worktrees/commit", post(worktrees_commit_handler))
        .route("/api/worktrees/merge", post(worktrees_merge_handler))
        // Hermes Layered Memory
        .route(
            "/api/memory/files",
            get(memory_files_get_handler).put(memory_files_put_handler),
        )
        .route("/api/memory/search", get(memory_search_handler))
        .route("/api/memory/entries", post(memory_entries_create_handler))
        .route(
            "/api/memory/entries/{id}",
            delete(memory_entries_delete_handler),
        )
        // Visual Context Manager
        .route("/api/context", get(context_get_handler))
        .route("/api/context/message", post(context_append_message_handler))
        .route("/api/context/pin", post(context_pin_handler))
        .route("/api/context/prune", post(context_prune_handler))
        .route("/api/context/fork", post(context_fork_handler))
        .route("/api/context/rewind", post(context_rewind_handler))
        .route("/api/context/compact", post(context_compact_handler))
        // Skills (`SKILL.md` + `skills.sh` & lockfile)
        .route(
            "/api/skills",
            get(skills_list_handler).post(skills_create_or_update_handler),
        )
        .route("/api/skills/toggle", post(skills_toggle_handler))
        .route("/api/skills/distill", post(skills_distill_handler))
        .route("/api/skills/find", get(harness_routes::skills_find_handler))
        .route(
            "/api/skills/trust",
            post(harness_routes::skills_trust_handler),
        )
        .route(
            "/api/skills/lock/verify",
            get(harness_routes::skills_lock_verify_handler),
        )
        .route(
            "/api/skills/interop",
            get(harness_routes::skills_interop_handler),
        )
        // Inbox Thread Store (`InboxStore`)
        .route(
            "/api/inbox/threads",
            get(harness_routes::inbox_threads_list_handler)
                .post(harness_routes::inbox_threads_create_handler),
        )
        .route(
            "/api/inbox/threads/{id}/settle",
            post(harness_routes::inbox_thread_settle_handler),
        )
        .route(
            "/api/inbox/threads/{id}/unsettle",
            post(harness_routes::inbox_thread_unsettle_handler),
        )
        .route(
            "/api/inbox/threads/{id}/snooze",
            post(harness_routes::inbox_thread_snooze_handler),
        )
        .route(
            "/api/inbox/auto-settle",
            post(harness_routes::inbox_auto_settle_handler),
        )
        .route(
            "/api/inbox/search",
            get(harness_routes::inbox_search_handler),
        )
        // Sub-Agent Swarm (`SubAgentRoster`)
        .route(
            "/api/swarm/roster",
            get(harness_routes::swarm_roster_handler),
        )
        .route(
            "/api/swarm/presets",
            get(harness_routes::swarm_presets_handler),
        )
        // Managed LSP (`sonic-lsp`)
        .route("/api/lsp/servers", get(harness_routes::lsp_servers_handler))
        .route(
            "/api/lsp/outline",
            post(harness_routes::lsp_outline_handler),
        )
        // Code Checkers (`sonic-checkers`)
        .route(
            "/api/checkers/list",
            get(harness_routes::checkers_list_handler),
        )
        .route(
            "/api/checkers/run",
            post(harness_routes::checkers_run_handler),
        )
        // MCP, Per-Session Sandbox & Audit
        .route(
            "/api/mcp/servers",
            get(mcp_servers_list_handler).post(mcp_servers_register_handler),
        )
        .route("/api/mcp/call", post(mcp_call_handler))
        .route(
            "/api/sandbox/policy",
            get(sandbox_policy_get_handler).put(sandbox_policy_put_handler),
        )
        .route("/api/sandbox/exec", post(sandbox_exec_handler))
        .route(
            "/api/sandbox/profiles",
            get(harness_routes::sandbox_profiles_handler),
        )
        .route(
            "/api/sandbox/capabilities",
            get(harness_routes::sandbox_capabilities_handler),
        )
        .route(
            "/api/sandbox/audit/verify",
            post(harness_routes::sandbox_audit_verify_handler),
        )
        // Multi-Provider Router (`ProviderRegistry`)
        .route(
            "/api/providers",
            get(harness_routes::providers_list_handler),
        )
        .route(
            "/api/providers/route",
            post(harness_routes::providers_route_handler),
        )
        // Scheduled Automations (Cron)
        .route(
            "/api/cron/jobs",
            get(cron_jobs_list_handler).post(cron_jobs_create_handler),
        )
        .route("/api/cron/jobs/{id}/toggle", post(cron_jobs_toggle_handler))
        .route("/api/cron/jobs/{id}/run", post(cron_jobs_run_handler))
        // 3-Layer Extensibility (`sonic-ext`)
        .route("/api/ext/state", get(ext_state_handler))
        .route("/api/ext/ui-tool", post(ext_ui_tool_handler))
        .route("/api/ext/action", post(ext_action_handler))
        .route("/api/ext/rhai-eval", post(ext_rhai_eval_handler))
        .route("/api/ext/reload", post(ext_reload_handler))
        .route("/api/ext/events", get(ext_events_sse_handler))
        // Benchmarks
        .route("/api/benchmarks", get(benchmarks_get_handler))
        .route("/api/benchmarks/run", post(benchmarks_run_handler))
        .route("/api/benchmarks/events", get(benchmarks_events_sse_handler))
        .layer(cors)
        .with_state(state)
}

/// Binds a `TcpListener` on `addr` and serves the daemon until shutdown.
pub async fn serve_on(listener: TcpListener, state: Arc<DaemonState>) -> DaemonResult<()> {
    let app = build_router(state);
    axum::serve(listener, app)
        .await
        .map_err(|err| DaemonError::Internal(format!("http server failed: {err}")))
}

/// Binds an ephemeral local port (`127.0.0.1:0`) for integration tests and returns `(addr, handle)`.
pub async fn spawn_ephemeral_server(
    state: Arc<DaemonState>,
) -> DaemonResult<(SocketAddr, tokio::task::JoinHandle<()>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let app = build_router(state);
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok((addr, handle))
}

// ---------------------------------------------------------------------------
// Health
// ---------------------------------------------------------------------------

async fn health_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let uptime_secs = Utc::now()
        .signed_duration_since(state.started_at)
        .num_seconds()
        .max(0);
    let active_downloads = state.downloader.list().await.len();
    let cron_jobs = state
        .cron_scheduler
        .list_jobs()
        .map(|j| j.len())
        .unwrap_or(0);
    let active_theme = state
        .ext_manager
        .read()
        .ok()
        .map(|g| g.active_theme_id().to_owned())
        .unwrap_or_else(|| "obsidian-dark".to_owned());

    Json(json!({
        "status": "ok",
        "service": "sonic-agentd",
        "version": env!("CARGO_PKG_VERSION"),
        "default_bind": DEFAULT_BIND_ADDR,
        "uptime_secs": uptime_secs,
        "workspace_root": state.workspace_root,
        "data_dir": state.data_dir,
        "hardware": state.catalog.hardware(),
        "subsystems": {
            "catalog_sources": ["huggingface", "openface", "pirateface", "huggingbay", "local"],
            "git_worktrees": state.worktree_manager.is_some(),
            "active_downloads": active_downloads,
            "cron_jobs": cron_jobs,
            "active_theme_id": active_theme,
        }
    }))
}

// ---------------------------------------------------------------------------
// Model Catalog & Downloads
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ModelsSearchQuery {
    #[serde(default = "default_all")]
    source: String,
    #[serde(default)]
    q: String,
    #[serde(default = "default_all")]
    format: String,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_all() -> String {
    "all".to_owned()
}

fn default_limit() -> usize {
    24
}

async fn models_search_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<ModelsSearchQuery>,
) -> DaemonResult<Json<Value>> {
    let resp = state
        .catalog
        .search(&query.source, &query.q, &query.format, query.limit)
        .await?;
    Ok(Json(serde_json::to_value(resp)?))
}

#[derive(Deserialize)]
struct ModelsFilesQuery {
    source: String,
    #[serde(default)]
    repo: String,
    #[serde(default)]
    artifact_id: Option<String>,
}

async fn models_files_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<ModelsFilesQuery>,
) -> DaemonResult<Json<Value>> {
    let source = CatalogSource::parse_filter(&query.source)?.ok_or_else(|| {
        DaemonError::BadRequest(
            "source must be one of huggingface, openface, pirateface, huggingbay, local".to_owned(),
        )
    })?;
    let resp = state
        .catalog
        .fetch_files(source, &query.repo, query.artifact_id.as_deref())
        .await?;
    Ok(Json(serde_json::to_value(resp)?))
}

async fn openface_stats_handler(
    State(state): State<Arc<DaemonState>>,
) -> DaemonResult<Json<Value>> {
    let stats = state.catalog.fetch_openface_stats().await?;
    Ok(Json(serde_json::to_value(stats)?))
}

async fn models_local_handler(State(state): State<Arc<DaemonState>>) -> DaemonResult<Json<Value>> {
    let local = state.catalog.scan_local().await?;
    Ok(Json(serde_json::to_value(local)?))
}

#[derive(Deserialize)]
struct LocalDirsUpdateRequest {
    #[serde(default)]
    dirs: Option<Vec<PathBuf>>,
    #[serde(default)]
    add: Option<PathBuf>,
    #[serde(default)]
    remove: Option<PathBuf>,
}

async fn models_local_dirs_handler(
    State(state): State<Arc<DaemonState>>,
    Json(body): Json<LocalDirsUpdateRequest>,
) -> DaemonResult<Json<Value>> {
    if let Some(dirs) = body.dirs {
        state.catalog.set_local_dirs(dirs).await;
    }
    if let Some(add) = body.add {
        state.catalog.add_local_dir(add).await;
    }
    if let Some(remove) = body.remove {
        state.catalog.remove_local_dir(&remove).await;
    }
    let scanned = state.catalog.scan_local().await?;
    Ok(Json(serde_json::to_value(scanned)?))
}

async fn downloads_list_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let downloads = state.downloader.list().await;
    Json(json!({ "downloads": downloads }))
}

async fn downloads_start_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<StartDownloadRequest>,
) -> DaemonResult<Json<Value>> {
    let resp = state.downloader.start(req).await?;
    Ok(Json(serde_json::to_value(resp)?))
}

async fn downloads_pause_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
) -> DaemonResult<Json<Value>> {
    let info = state.downloader.pause(&id).await?;
    Ok(Json(serde_json::to_value(info)?))
}

async fn downloads_resume_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
) -> DaemonResult<Json<Value>> {
    let info = state.downloader.resume(&id).await?;
    Ok(Json(serde_json::to_value(info)?))
}

async fn downloads_cancel_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
) -> DaemonResult<Json<Value>> {
    let info = state.downloader.cancel(&id).await?;
    Ok(Json(serde_json::to_value(info)?))
}

// ---------------------------------------------------------------------------
// Git Worktrees & Diffs
// ---------------------------------------------------------------------------

async fn worktrees_list_handler(
    State(state): State<Arc<DaemonState>>,
) -> DaemonResult<Json<Value>> {
    let mgr = state.require_worktree_manager()?;
    let mgr_clone = Arc::clone(mgr);
    let worktrees = tokio::task::spawn_blocking(move || mgr_clone.list_worktrees())
        .await
        .map_err(|e| DaemonError::Internal(e.to_string()))??;
    Ok(Json(json!({
        "repo_root": mgr.repo_root(),
        "worktrees": worktrees,
    })))
}

#[derive(Deserialize)]
struct CreateWorktreeRequest {
    name: String,
    #[serde(default)]
    base_branch: Option<String>,
}

async fn worktrees_create_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<CreateWorktreeRequest>,
) -> DaemonResult<Json<Value>> {
    let mgr = Arc::clone(state.require_worktree_manager()?);
    let wt = tokio::task::spawn_blocking(move || {
        mgr.create_worktree(&req.name, req.base_branch.as_deref())
    })
    .await
    .map_err(|e| DaemonError::Internal(e.to_string()))??;
    Ok(Json(serde_json::to_value(wt)?))
}

#[derive(Deserialize)]
struct WorktreeDiffQuery {
    path: PathBuf,
    #[serde(default)]
    base: Option<String>,
}

async fn worktrees_diff_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<WorktreeDiffQuery>,
) -> DaemonResult<Json<Value>> {
    let mgr = Arc::clone(state.require_worktree_manager()?);
    let diffs =
        tokio::task::spawn_blocking(move || mgr.compute_diff(&query.path, query.base.as_deref()))
            .await
            .map_err(|e| DaemonError::Internal(e.to_string()))??;
    Ok(Json(json!({ "files": diffs })))
}

#[derive(Deserialize)]
struct WorktreeCommitRequest {
    path: PathBuf,
    #[serde(default)]
    paths: Option<Vec<String>>,
    message: String,
}

async fn worktrees_commit_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<WorktreeCommitRequest>,
) -> DaemonResult<Json<Value>> {
    let mgr = Arc::clone(state.require_worktree_manager()?);
    let sha = tokio::task::spawn_blocking(move || {
        mgr.stage_and_commit(&req.path, req.paths.as_deref(), &req.message)
    })
    .await
    .map_err(|e| DaemonError::Internal(e.to_string()))??;
    Ok(Json(json!({ "commit_sha": sha })))
}

#[derive(Deserialize)]
struct WorktreeMergeRequest {
    path: PathBuf,
    source_branch: String,
    target_branch: String,
    #[serde(default)]
    rebase_first: bool,
}

async fn worktrees_merge_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<WorktreeMergeRequest>,
) -> DaemonResult<Json<Value>> {
    let mgr = Arc::clone(state.require_worktree_manager()?);
    let report = tokio::task::spawn_blocking(move || {
        mgr.merge_into_target(
            &req.path,
            &req.source_branch,
            &req.target_branch,
            req.rebase_first,
        )
    })
    .await
    .map_err(|e| DaemonError::Internal(e.to_string()))??;
    Ok(Json(serde_json::to_value(report)?))
}

#[derive(Deserialize, Default)]
struct DeleteWorktreeQuery {
    #[serde(default)]
    path: Option<PathBuf>,
    #[serde(default)]
    branch: Option<String>,
    #[serde(default)]
    force: Option<bool>,
}

#[derive(Deserialize)]
struct DeleteWorktreeBody {
    path: PathBuf,
    #[serde(default)]
    branch: Option<String>,
    #[serde(default)]
    force: bool,
}

async fn worktrees_delete_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<DeleteWorktreeQuery>,
    body: Option<Json<DeleteWorktreeBody>>,
) -> DaemonResult<Json<Value>> {
    let (path, branch, force) = if let Some(Json(b)) = body {
        (b.path, b.branch, b.force)
    } else if let Some(path) = query.path {
        (path, query.branch, query.force.unwrap_or(false))
    } else {
        return Err(DaemonError::BadRequest(
            "provide worktree `path` in query string or JSON body".to_owned(),
        ));
    };

    let mgr = Arc::clone(state.require_worktree_manager()?);
    let path_for_resp = path.clone();
    tokio::task::spawn_blocking(move || mgr.remove_worktree(&path, branch.as_deref(), force))
        .await
        .map_err(|e| DaemonError::Internal(e.to_string()))??;
    Ok(Json(json!({
        "removed": true,
        "path": path_for_resp,
    })))
}

// ---------------------------------------------------------------------------
// Hermes Memory
// ---------------------------------------------------------------------------

async fn memory_files_get_handler(
    State(state): State<Arc<DaemonState>>,
) -> DaemonResult<Json<Value>> {
    let memory_md = state.memory_store.read_memory_md()?;
    let user_md = state.memory_store.read_user_md()?;
    let entries = state.memory_store.list_memories(None, false, 200)?;
    Ok(Json(json!({
        "memory_md": memory_md,
        "user_md": user_md,
        "memory_md_path": state.memory_store.memory_md_path(),
        "user_md_path": state.memory_store.user_md_path(),
        "entries": entries,
    })))
}

#[derive(Deserialize)]
struct UpdateMemoryFilesRequest {
    #[serde(default)]
    memory_md: Option<String>,
    #[serde(default)]
    user_md: Option<String>,
}

async fn memory_files_put_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<UpdateMemoryFilesRequest>,
) -> DaemonResult<Json<Value>> {
    if let Some(ref content) = req.memory_md {
        state.memory_store.write_memory_md(content)?;
    }
    if let Some(ref content) = req.user_md {
        state.memory_store.write_user_md(content)?;
    }
    Ok(Json(json!({
        "updated": true,
        "memory_md": state.memory_store.read_memory_md()?,
        "user_md": state.memory_store.read_user_md()?,
    })))
}

#[derive(Deserialize)]
struct MemorySearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    layer: Option<MemoryLayer>,
    #[serde(default = "default_memory_limit")]
    limit: usize,
}

fn default_memory_limit() -> usize {
    20
}

async fn memory_search_handler(
    State(state): State<Arc<DaemonState>>,
    Query(query): Query<MemorySearchQuery>,
) -> DaemonResult<Json<Value>> {
    let limit = query.limit.clamp(1, 200);
    if query.q.trim().is_empty() {
        let entries = state
            .memory_store
            .list_memories(query.layer, false, limit)?;
        return Ok(Json(json!({ "query": "", "hits": [], "entries": entries })));
    }
    let hits = state
        .memory_store
        .hybrid_search(&query.q, None, query.layer, limit)?;
    Ok(Json(json!({
        "query": query.q,
        "hits": hits,
    })))
}

#[derive(Deserialize)]
struct CreateMemoryEntryRequest {
    #[serde(default = "default_memory_layer")]
    layer: MemoryLayer,
    title: String,
    content: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    pinned: bool,
    #[serde(default = "default_importance")]
    importance: f32,
    #[serde(default)]
    source_session: Option<String>,
    #[serde(default)]
    embedding: Option<Vec<f32>>,
}

fn default_memory_layer() -> MemoryLayer {
    MemoryLayer::Core
}

fn default_importance() -> f32 {
    0.7
}

async fn memory_entries_create_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<CreateMemoryEntryRequest>,
) -> DaemonResult<Json<Value>> {
    let entry = state.memory_store.add_memory(NewMemory {
        layer: req.layer,
        title: req.title,
        content: req.content,
        tags: req.tags,
        pinned: req.pinned,
        importance: req.importance,
        source_session: req.source_session,
        embedding: req.embedding,
    })?;
    Ok(Json(serde_json::to_value(entry)?))
}

async fn memory_entries_delete_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
) -> DaemonResult<Json<Value>> {
    let deleted = state.memory_store.delete_memory(&id)?;
    if !deleted {
        return Err(DaemonError::NotFound(format!(
            "memory entry '{id}' not found"
        )));
    }
    Ok(Json(json!({ "deleted": true, "id": id })))
}

// ---------------------------------------------------------------------------
// Context Manager
// ---------------------------------------------------------------------------

async fn context_get_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let ctx = state.context_manager.read().await;
    Json(json!({
        "active_branch": ctx.active_branch(),
        "active_head_id": ctx.active_head_id(),
        "branches": ctx.list_branches(),
        "checkpoints": ctx.list_checkpoints(),
        "breakdown": ctx.breakdown(),
        "bucket_items": ctx.bucket_items(),
        "lineage": ctx.active_lineage(),
    }))
}

#[derive(Deserialize)]
struct AppendContextMessageRequest {
    role: ChatRole,
    content: String,
    #[serde(default)]
    checkpoint_label: Option<String>,
}

async fn context_append_message_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<AppendContextMessageRequest>,
) -> DaemonResult<Json<Value>> {
    let mut ctx = state.context_manager.write().await;
    let node_id = ctx.append_message(req.role, req.content, None, None);
    let checkpoint = if let Some(label) = req.checkpoint_label {
        Some(ctx.create_checkpoint(label, Some(&node_id))?)
    } else {
        None
    };
    Ok(Json(json!({
        "node_id": node_id,
        "checkpoint": checkpoint,
        "breakdown": ctx.breakdown(),
    })))
}

#[derive(Deserialize)]
struct ContextPinRequest {
    node_id: String,
    #[serde(default = "default_true")]
    pinned: bool,
}

fn default_true() -> bool {
    true
}

async fn context_pin_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ContextPinRequest>,
) -> DaemonResult<Json<Value>> {
    let mut ctx = state.context_manager.write().await;
    ctx.pin_node(&req.node_id, req.pinned)?;
    Ok(Json(json!({
        "node_id": req.node_id,
        "pinned": req.pinned,
        "breakdown": ctx.breakdown(),
    })))
}

#[derive(Deserialize)]
struct ContextPruneRequest {
    #[serde(default)]
    node_id: Option<String>,
    #[serde(default = "default_true")]
    pruned: bool,
    #[serde(default)]
    target_tokens: Option<usize>,
}

async fn context_prune_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ContextPruneRequest>,
) -> DaemonResult<Json<Value>> {
    let mut ctx = state.context_manager.write().await;
    let mut pruned_ids = Vec::new();
    if let Some(node_id) = req.node_id {
        ctx.prune_node(&node_id, req.pruned)?;
        pruned_ids.push(node_id);
    } else if let Some(target) = req.target_tokens {
        pruned_ids = ctx.prune_unpinned_to_budget(target);
    } else {
        return Err(DaemonError::BadRequest(
            "provide either `node_id` or `target_tokens`".to_owned(),
        ));
    }
    Ok(Json(json!({
        "pruned_ids": pruned_ids,
        "breakdown": ctx.breakdown(),
    })))
}

#[derive(Deserialize)]
struct ContextForkRequest {
    branch_name: String,
    #[serde(default)]
    from_node_id: Option<String>,
}

async fn context_fork_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ContextForkRequest>,
) -> DaemonResult<Json<Value>> {
    let mut ctx = state.context_manager.write().await;
    let name = ctx.fork_branch(req.branch_name, req.from_node_id.as_deref())?;
    Ok(Json(json!({
        "active_branch": name,
        "branches": ctx.list_branches(),
        "active_head_id": ctx.active_head_id(),
    })))
}

#[derive(Deserialize)]
struct ContextRewindRequest {
    node_id: String,
}

async fn context_rewind_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ContextRewindRequest>,
) -> DaemonResult<Json<Value>> {
    let mut ctx = state.context_manager.write().await;
    ctx.rewind_to(&req.node_id)?;
    Ok(Json(json!({
        "active_branch": ctx.active_branch(),
        "active_head_id": ctx.active_head_id(),
        "breakdown": ctx.breakdown(),
    })))
}

#[derive(Deserialize, Default)]
struct ContextCompactRequest {
    #[serde(default = "default_keep_recent")]
    keep_recent: usize,
    #[serde(default)]
    custom_summary: Option<String>,
    #[serde(default)]
    preview_only: bool,
}

fn default_keep_recent() -> usize {
    4
}

async fn context_compact_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ContextCompactRequest>,
) -> DaemonResult<Json<Value>> {
    let mut ctx = state.context_manager.write().await;
    if req.preview_only {
        let preview = ctx.preview_compaction(req.keep_recent);
        return Ok(Json(json!({
            "preview": preview,
            "breakdown": ctx.breakdown(),
        })));
    }
    let result = ctx.apply_compaction(req.custom_summary, req.keep_recent);
    Ok(Json(json!({
        "result": result,
        "breakdown": ctx.breakdown(),
    })))
}

// ---------------------------------------------------------------------------
// Skills (`SKILL.md`)
// ---------------------------------------------------------------------------

async fn skills_list_handler(State(state): State<Arc<DaemonState>>) -> DaemonResult<Json<Value>> {
    let mut mgr = state.skill_manager.write().await;
    let _ = mgr.discover();
    let skills: Vec<_> = mgr.list().into_iter().cloned().collect();
    let index_prompt = mgr.index_prompt();
    Ok(Json(json!({
        "skills": skills,
        "index_prompt": index_prompt,
    })))
}

#[derive(Deserialize)]
struct CreateSkillRequest {
    #[serde(default)]
    id: Option<String>,
    name: String,
    #[serde(default)]
    description: String,
    body: String,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    triggers: Vec<String>,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    author: Option<String>,
    #[serde(default)]
    allowed_tools: Vec<String>,
    #[serde(default = "default_skill_scope")]
    scope: SkillScope,
}

fn default_skill_scope() -> SkillScope {
    SkillScope::User
}

async fn skills_create_or_update_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<CreateSkillRequest>,
) -> DaemonResult<Json<Value>> {
    let metadata = SkillMetadata {
        name: req.name,
        description: req.description,
        tags: req.tags,
        triggers: req.triggers,
        version: req.version,
        author: req.author,
        allowed_tools: req.allowed_tools,
    };

    let mut mgr = state.skill_manager.write().await;
    let skill = if let Some(ref existing_id) = req.id
        && mgr.get(existing_id).is_some()
    {
        mgr.update_skill(existing_id, metadata, req.body)?
    } else {
        let target_dir = match req.scope {
            SkillScope::Preset => state.workspace_root.join("presets").join("skills"),
            SkillScope::Workspace => state.workspace_root.join(".sonic").join("skills"),
            SkillScope::User => state.data_dir.join("skills"),
        };
        mgr.create_skill(&target_dir, req.scope, metadata, req.body)?
    };
    Ok(Json(serde_json::to_value(skill)?))
}

#[derive(Deserialize)]
struct ToggleSkillRequest {
    id: String,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    pinned: Option<bool>,
}

async fn skills_toggle_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ToggleSkillRequest>,
) -> DaemonResult<Json<Value>> {
    let mut mgr = state.skill_manager.write().await;
    if let Some(enabled) = req.enabled {
        mgr.toggle_skill(&req.id, enabled)?;
    }
    if let Some(pinned) = req.pinned {
        mgr.pin_skill(&req.id, pinned)?;
    }
    let skill = mgr
        .get(&req.id)
        .cloned()
        .ok_or_else(|| DaemonError::NotFound(format!("skill '{}' not found", req.id)))?;
    Ok(Json(serde_json::to_value(skill)?))
}

#[derive(Deserialize)]
struct TranscriptTurn {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct DistillSkillRequest {
    name: String,
    description: String,
    transcript: Vec<TranscriptTurn>,
    #[serde(default = "default_skill_scope")]
    scope: SkillScope,
}

async fn skills_distill_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<DistillSkillRequest>,
) -> DaemonResult<Json<Value>> {
    let pairs: Vec<(String, String)> = req
        .transcript
        .into_iter()
        .map(|t| (t.role, t.content))
        .collect();
    let target_dir = match req.scope {
        SkillScope::Preset => state.workspace_root.join("presets").join("skills"),
        SkillScope::Workspace => state.workspace_root.join(".sonic").join("skills"),
        SkillScope::User => state.data_dir.join("skills"),
    };
    let mut mgr = state.skill_manager.write().await;
    let skill =
        mgr.distill_session_to_skill(&req.name, &req.description, &pairs, &target_dir, req.scope)?;
    Ok(Json(serde_json::to_value(skill)?))
}

// ---------------------------------------------------------------------------
// MCP & Sandbox Policy
// ---------------------------------------------------------------------------

async fn mcp_servers_list_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let clients: Vec<_> = {
        let mgr = state.mcp_manager.read().await;
        mgr.server_names()
            .into_iter()
            .filter_map(|name| mgr.get(&name))
            .collect()
    };

    let mut servers = Vec::with_capacity(clients.len());
    for client in clients {
        let health = client.health().await;
        let logs = client.logs().await;
        let server_info = client.server_info().await;
        servers.push(json!({
            "config": client.config(),
            "health": health,
            "server_info": server_info,
            "logs": logs,
        }));
    }

    Json(json!({ "servers": servers }))
}

#[derive(Deserialize)]
struct RegisterMcpServerRequest {
    #[serde(flatten)]
    config: McpServerConfig,
    #[serde(default)]
    connect: bool,
}

async fn mcp_servers_register_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<RegisterMcpServerRequest>,
) -> DaemonResult<Json<Value>> {
    let client = {
        let mut mgr = state.mcp_manager.write().await;
        mgr.register_server(req.config)
    };
    let init_result = if req.connect {
        Some(client.connect_and_initialize().await?)
    } else {
        None
    };
    Ok(Json(json!({
        "config": client.config(),
        "health": client.health().await,
        "initialized": init_result,
    })))
}

#[derive(Deserialize)]
struct McpCallRequest {
    server: String,
    tool: String,
    #[serde(default)]
    arguments: Value,
}

async fn mcp_call_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<McpCallRequest>,
) -> DaemonResult<Json<Value>> {
    let mgr = state.mcp_manager.read().await;
    let out = mgr
        .call_server_tool(&req.server, &req.tool, req.arguments)
        .await?;
    Ok(Json(json!({ "result": out })))
}

async fn sandbox_policy_get_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let runtime = state.sandbox_runtime.read().await;
    let policy = runtime.policy();
    Json(json!({
        "workspace_root": policy.workspace_root(),
        "approval_mode": policy.approval_mode(),
        "rules": policy.rules(),
    }))
}

#[derive(Deserialize)]
struct UpdateSandboxPolicyRequest {
    #[serde(default)]
    approval_mode: Option<ApprovalMode>,
    #[serde(default)]
    rules: Option<RuleSet>,
    #[serde(default)]
    rules_toml: Option<String>,
}

async fn sandbox_policy_put_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<UpdateSandboxPolicyRequest>,
) -> DaemonResult<Json<Value>> {
    let mut guard = state.sandbox_runtime.write().await;
    let current_policy = guard.policy();
    let workspace_root = current_policy.workspace_root().to_path_buf();
    let next_mode = req.approval_mode.unwrap_or(current_policy.approval_mode());
    let next_rules = if let Some(toml_raw) = req.rules_toml {
        RuleSet::from_toml_str(&toml_raw)?
    } else if let Some(rules) = req.rules {
        rules
    } else {
        current_policy.rules().clone()
    };

    let compiled = SandboxPolicy::new(&workspace_root, next_mode, next_rules)?;
    *guard = SandboxRuntime::new(compiled).with_audit_log(state.audit_log.clone());

    Ok(Json(json!({
        "workspace_root": guard.policy().workspace_root(),
        "approval_mode": guard.policy().approval_mode(),
        "rules": guard.policy().rules(),
    })))
}

#[derive(Deserialize)]
struct SandboxExecRequest {
    #[serde(default)]
    shell_command: Option<String>,
    #[serde(default)]
    program: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    cwd: Option<PathBuf>,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

async fn sandbox_exec_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<SandboxExecRequest>,
) -> DaemonResult<Json<Value>> {
    let mut cmd_req = if let Some(shell) = req.shell_command {
        CommandRequest::shell(shell)
    } else if let Some(program) = req.program {
        CommandRequest::exec(program, req.args)
    } else {
        return Err(DaemonError::BadRequest(
            "provide either `shell_command` or `program`".to_owned(),
        ));
    };
    cmd_req.cwd = req.cwd;
    cmd_req.timeout_ms = req.timeout_ms;

    let runtime = state.sandbox_runtime.read().await.clone();
    let output = runtime.run_command(&cmd_req).await?;
    Ok(Json(serde_json::to_value(output)?))
}

// ---------------------------------------------------------------------------
// Scheduled Automations (Cron)
// ---------------------------------------------------------------------------

async fn cron_jobs_list_handler(
    State(state): State<Arc<DaemonState>>,
) -> DaemonResult<Json<Value>> {
    let jobs = state.cron_scheduler.list_jobs()?;
    let mut enriched = Vec::with_capacity(jobs.len());
    for job in jobs {
        let runs = state.cron_scheduler.list_runs(&job.id, 10)?;
        enriched.push(json!({
            "job": job,
            "recent_runs": runs,
        }));
    }
    Ok(Json(json!({ "jobs": enriched })))
}

#[derive(Deserialize)]
struct CreateCronJobRequest {
    name: String,
    cron_expr: String,
    prompt: String,
    #[serde(default)]
    skill_id: Option<String>,
    #[serde(default)]
    workspace_path: Option<String>,
    #[serde(default)]
    paused: bool,
}

async fn cron_jobs_create_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<CreateCronJobRequest>,
) -> DaemonResult<Json<Value>> {
    let job = state.cron_scheduler.add_job(NewScheduledJob {
        name: req.name,
        cron_expr: req.cron_expr,
        prompt: req.prompt,
        skill_id: req.skill_id,
        workspace_path: req.workspace_path,
        paused: req.paused,
    })?;
    Ok(Json(serde_json::to_value(job)?))
}

#[derive(Deserialize, Default)]
struct ToggleCronJobRequest {
    #[serde(default)]
    paused: Option<bool>,
}

async fn cron_jobs_toggle_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<ToggleCronJobRequest>>,
) -> DaemonResult<Json<Value>> {
    let current = state
        .cron_scheduler
        .get_job(&id)?
        .ok_or_else(|| DaemonError::NotFound(format!("cron job '{id}' not found")))?;
    let target_paused = body.and_then(|Json(b)| b.paused).unwrap_or(!current.paused);
    let updated = if target_paused {
        state.cron_scheduler.pause_job(&id)?
    } else {
        state.cron_scheduler.resume_job(&id)?
    };
    Ok(Json(serde_json::to_value(updated)?))
}

async fn cron_jobs_run_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
) -> DaemonResult<Json<Value>> {
    let record = state.cron_scheduler.run_now(&id).await?;
    Ok(Json(serde_json::to_value(record)?))
}

// ---------------------------------------------------------------------------
// 3-Layer Extensibility (`sonic-ext`)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct ExtStateResponse<'a> {
    active_theme_id: &'a str,
    active_theme: &'a sonic_ext::ThemeSheet,
    themes: Vec<&'a sonic_ext::ThemeSheet>,
    layout: &'a sonic_ext::LayoutConfig,
    plugins: Vec<sonic_ext::PluginInfo>,
    panels: Vec<sonic_ext::CustomPanelView>,
    rules: &'a BTreeMap<String, sonic_ext::PresetRuleSet>,
    skills: &'a BTreeMap<String, sonic_ext::SkillSummary>,
    telemetry: &'a sonic_ext::ExtTelemetry,
    ui_tools: &'static [sonic_ext::UiToolDefinition],
}

async fn ext_state_handler(State(state): State<Arc<DaemonState>>) -> DaemonResult<Response> {
    let mut guard = state
        .ext_manager
        .write()
        .map_err(|_| DaemonError::Internal("ExtensionManager lock poisoned".to_owned()))?;
    let panels = guard.render_panels();
    let plugins = guard.plugins();
    let resp = ExtStateResponse {
        active_theme_id: guard.active_theme_id(),
        active_theme: guard.active_theme(),
        themes: guard.themes(),
        layout: guard.layout(),
        plugins,
        panels,
        rules: guard.rule_sets(),
        skills: guard.skills(),
        telemetry: guard.telemetry(),
        ui_tools: sonic_ext::UiController::tool_definitions_slice(),
    };
    Ok(Json(resp).into_response())
}

#[derive(Deserialize)]
struct ExtUiToolRequest {
    tool: String,
    #[serde(default)]
    arguments: Value,
}

async fn ext_ui_tool_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ExtUiToolRequest>,
) -> DaemonResult<Json<sonic_ext::UiToolOutput>> {
    let mut guard = state
        .ext_manager
        .write()
        .map_err(|_| DaemonError::Internal("ExtensionManager lock poisoned".to_owned()))?;
    let output = guard.execute_ui_tool(&req.tool, req.arguments)?;
    Ok(Json(output))
}

#[derive(Deserialize)]
struct ExtActionRequest {
    panel_id: String,
    action_id: String,
    #[serde(default)]
    payload: Option<Value>,
}

#[derive(Serialize)]
struct ExtActionResponse {
    result: sonic_ext::ActionDispatchResult,
    panels: Vec<sonic_ext::CustomPanelView>,
}

async fn ext_action_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ExtActionRequest>,
) -> DaemonResult<Json<ExtActionResponse>> {
    let mut guard = state
        .ext_manager
        .write()
        .map_err(|_| DaemonError::Internal("ExtensionManager lock poisoned".to_owned()))?;
    let result = guard.dispatch_action(&req.panel_id, &req.action_id, req.payload)?;
    let panels = guard.render_panels();
    Ok(Json(ExtActionResponse { result, panels }))
}

#[derive(Deserialize)]
struct ExtRhaiEvalRequest {
    script: String,
    #[serde(default)]
    panel_id: Option<String>,
    #[serde(default)]
    panel_title: Option<String>,
    #[serde(default)]
    slot: Option<PanelSlot>,
    #[serde(default)]
    state: BTreeMap<String, Value>,
}

async fn ext_rhai_eval_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<ExtRhaiEvalRequest>,
) -> DaemonResult<Json<sonic_ext::UiToolOutput>> {
    let mut guard = state
        .ext_manager
        .write()
        .map_err(|_| DaemonError::Internal("ExtensionManager lock poisoned".to_owned()))?;
    let output = guard.execute_command(sonic_ext::UiCommand::RunScript(RunScriptRequest {
        script: req.script,
        panel_id: req.panel_id,
        panel_title: req.panel_title,
        slot: req.slot,
        state: req.state,
    }))?;
    Ok(Json(output))
}

#[derive(Deserialize, Default)]
struct ExtReloadRequest {
    #[serde(default)]
    path: Option<PathBuf>,
}

async fn ext_reload_handler(
    State(state): State<Arc<DaemonState>>,
    body: Option<Json<ExtReloadRequest>>,
) -> DaemonResult<Json<Value>> {
    let mut guard = state
        .ext_manager
        .write()
        .map_err(|_| DaemonError::Internal("ExtensionManager lock poisoned".to_owned()))?;
    let maybe_path = body.and_then(|Json(b)| b.path);
    if let Some(path) = maybe_path {
        let ev = guard.reload_path(&path)?;
        return Ok(Json(json!({
            "reloaded": true,
            "event": ev,
        })));
    }
    guard.load_all()?;
    let panels = guard.render_panels();
    Ok(Json(json!({
        "reloaded": true,
        "themes_count": guard.themes().len(),
        "plugins_count": guard.plugins().len(),
        "panels_count": panels.len(),
    })))
}

async fn ext_events_sse_handler(
    State(state): State<Arc<DaemonState>>,
) -> DaemonResult<Sse<impl futures::Stream<Item = Result<Event, Infallible>>>> {
    let rx = {
        let guard = state
            .ext_manager
            .read()
            .map_err(|_| DaemonError::Internal("ExtensionManager lock poisoned".to_owned()))?;
        guard.subscribe_events()
    };

    let initial = futures::stream::once(async {
        Ok::<Event, Infallible>(
            Event::default()
                .event("connected")
                .data("{\"status\":\"subscribed\"}"),
        )
    });

    let live = BroadcastStream::new(rx).filter_map(|item| async move {
        match item {
            Ok(ev) => {
                let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                Some(Ok::<Event, Infallible>(
                    Event::default().event("ext_event").data(data),
                ))
            }
            Err(_) => None,
        }
    });

    let stream = initial.chain(live);
    Ok(Sse::new(stream).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keepalive"),
    ))
}

// ---------------------------------------------------------------------------
// Benchmarks
// ---------------------------------------------------------------------------

async fn benchmarks_get_handler(
    State(state): State<Arc<DaemonState>>,
) -> DaemonResult<Json<Value>> {
    let report = state.benchmark_runner.load_report().await?;
    Ok(Json(serde_json::to_value(report)?))
}

#[derive(Serialize)]
struct BenchmarkRunStartedResponse {
    run: crate::benchmarks::BenchmarkRunSnapshot,
    events_url: &'static str,
}

async fn benchmarks_run_handler(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    body: Option<Json<RunBenchmarksRequest>>,
) -> DaemonResult<Response> {
    let req = body.map(|Json(b)| b).unwrap_or_default();
    let wants_sse = headers
        .get(axum::http::header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.contains("text/event-stream"));

    // Subscribe BEFORE starting so early stdout lines are never missed
    let rx = state.benchmark_runner.subscribe();
    let snapshot = state.benchmark_runner.start_run(req).await?;

    if wants_sse {
        let run_id = snapshot.run_id.clone().unwrap_or_default();
        let started_event = futures::stream::once(async move {
            Ok::<Event, Infallible>(
                Event::default()
                    .event("started")
                    .data(serde_json::to_string(&snapshot).unwrap_or_else(|_| "{}".to_owned())),
            )
        });
        let live = BroadcastStream::new(rx).filter_map(move |item| {
            let rid = run_id.clone();
            async move {
                match item {
                    Ok(ev) if ev.run_id == rid => {
                        let ev_name = if ev.finished { "done" } else { "log" };
                        let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                        Some(Ok::<Event, Infallible>(
                            Event::default().event(ev_name).data(data),
                        ))
                    }
                    _ => None,
                }
            }
        });
        let sse = Sse::new(started_event.chain(live)).keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keepalive"),
        );
        return Ok(sse.into_response());
    }

    Ok(Json(BenchmarkRunStartedResponse {
        run: snapshot,
        events_url: "/api/benchmarks/events",
    })
    .into_response())
}

async fn benchmarks_events_sse_handler(
    State(state): State<Arc<DaemonState>>,
) -> Sse<impl futures::Stream<Item = Result<Event, Infallible>>> {
    let rx = state.benchmark_runner.subscribe();
    let snap = state.benchmark_runner.snapshot().await;
    let initial = futures::stream::once(async move {
        Ok::<Event, Infallible>(
            Event::default()
                .event("snapshot")
                .data(serde_json::to_string(&snap).unwrap_or_else(|_| "{}".to_owned())),
        )
    });
    let live = BroadcastStream::new(rx).filter_map(|item| async move {
        match item {
            Ok(ev) => {
                let name = if ev.finished { "done" } else { "log" };
                let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_owned());
                Some(Ok::<Event, Infallible>(
                    Event::default().event(name).data(data),
                ))
            }
            Err(_) => None,
        }
    });
    Sse::new(initial.chain(live)).keep_alive(
        KeepAlive::new()
            .interval(Duration::from_secs(15))
            .text("keepalive"),
    )
}
