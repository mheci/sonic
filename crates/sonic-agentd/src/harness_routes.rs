//! Wave 2 Desktop Harness REST handlers for `sonic-agentd`:
//! - Inbox Thread Store (`InboxStore`)
//! - `skills.sh` discovery, trust preview, lockfile verification, and agent interop
//! - Sub-Agent Swarm roster (15 built-in roles) & gallery presets
//! - Managed LSP server catalog/detection (20 servers) & outline extraction
//! - Code Checkers registry (32 checkers) & parallel runner
//! - Per-Session Sandbox profiles, `CapabilitiesReport`, and SHA-256 audit chain verification
//! - Multi-Provider Router (13+ providers) & fallback route resolution

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::Json;
use axum::extract::{Path as AxumPath, Query, State};
use chrono::Utc;
use serde::Deserialize;
use serde_json::{Value, json};
use sonic_agent::{
    DEFAULT_AUTO_SETTLE_DAYS, InboxFilter, InboxQuery, InboxSort, InboxStatus, InteropAgent,
    NewInboxThread, RouteRequirements, RoutingPolicy, SnoozePreset, SubAgentRoster,
    SuggestedAction, verify_lockfile,
};
use sonic_checkers::RunRequest;
use sonic_lsp::{detect_all_servers, extract_document_symbols};
use sonic_sandbox::{SandboxProfile, verify_jsonl_file};

use crate::error::{DaemonError, DaemonResult};
use crate::state::DaemonState;

// ---------------------------------------------------------------------------
// Inbox Thread Store (`InboxStore`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
pub(crate) struct InboxListQuery {
    #[serde(default)]
    filter: Option<InboxFilter>,
    #[serde(default)]
    sort: Option<InboxSort>,
    #[serde(default)]
    project: Option<String>,
    #[serde(default)]
    tag: Option<String>,
    #[serde(default)]
    folder: Option<String>,
    #[serde(default)]
    include_archived: bool,
    #[serde(default)]
    include_snoozed: bool,
}

pub(crate) async fn inbox_threads_list_handler(
    State(state): State<Arc<DaemonState>>,
    Query(q): Query<InboxListQuery>,
) -> DaemonResult<Json<Value>> {
    let threads = state.inbox_store.query_threads(InboxQuery {
        filter: q.filter,
        sort: q.sort,
        project: q.project,
        tag: q.tag,
        folder: q.folder,
        include_archived: q.include_archived,
        include_snoozed: q.include_snoozed,
        now: Some(Utc::now()),
    })?;
    let count = threads.len();
    Ok(Json(json!({
        "threads": threads,
        "count": count,
    })))
}

#[derive(Debug, Deserialize)]
pub(crate) struct CreateInboxThreadRequest {
    #[serde(default)]
    id: Option<String>,
    #[serde(default = "default_project")]
    project: String,
    title: String,
    #[serde(default = "default_inbox_status")]
    status: InboxStatus,
    #[serde(default = "default_model")]
    model: String,
    #[serde(default = "default_sandbox_profile")]
    sandbox_profile: String,
    #[serde(default)]
    budget_limit_usd: Option<f64>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    folder: Option<String>,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    suggested_action: SuggestedAction,
}

fn default_project() -> String {
    "default".to_owned()
}

fn default_inbox_status() -> InboxStatus {
    InboxStatus::Idle
}

fn default_model() -> String {
    "gemma-4-e4b".to_owned()
}

fn default_sandbox_profile() -> String {
    "standard".to_owned()
}

pub(crate) async fn inbox_threads_create_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<CreateInboxThreadRequest>,
) -> DaemonResult<Json<Value>> {
    let thread = state.inbox_store.create_thread(NewInboxThread {
        id: req.id,
        project: req.project,
        title: req.title,
        status: req.status,
        model: req.model,
        sandbox_profile: req.sandbox_profile,
        budget_limit_usd: req.budget_limit_usd,
        tags: req.tags,
        folder: req.folder,
        summary: req.summary,
        suggested_action: req.suggested_action,
        created_at: None,
    })?;
    Ok(Json(serde_json::to_value(thread)?))
}

pub(crate) async fn inbox_thread_settle_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
) -> DaemonResult<Json<Value>> {
    let thread =
        state
            .inbox_store
            .set_status(&id, InboxStatus::Settled, Some(SuggestedAction::None))?;
    Ok(Json(serde_json::to_value(thread)?))
}

pub(crate) async fn inbox_thread_unsettle_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
) -> DaemonResult<Json<Value>> {
    let thread =
        state
            .inbox_store
            .set_status(&id, InboxStatus::Idle, Some(SuggestedAction::Resume))?;
    Ok(Json(serde_json::to_value(thread)?))
}

#[derive(Debug, Deserialize)]
pub(crate) struct SnoozeThreadRequest {
    #[serde(default = "default_snooze_preset")]
    preset: SnoozePreset,
}

fn default_snooze_preset() -> SnoozePreset {
    SnoozePreset::OneHour
}

pub(crate) async fn inbox_thread_snooze_handler(
    State(state): State<Arc<DaemonState>>,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<SnoozeThreadRequest>>,
) -> DaemonResult<Json<Value>> {
    let preset = body.map_or(SnoozePreset::OneHour, |Json(b)| b.preset);
    let thread = state.inbox_store.snooze_thread(&id, preset, Utc::now())?;
    Ok(Json(serde_json::to_value(thread)?))
}

#[derive(Debug, Deserialize, Default)]
pub(crate) struct AutoSettleRequest {
    #[serde(default)]
    inactive_days: Option<i64>,
}

pub(crate) async fn inbox_auto_settle_handler(
    State(state): State<Arc<DaemonState>>,
    body: Option<Json<AutoSettleRequest>>,
) -> DaemonResult<Json<Value>> {
    let days = body
        .and_then(|Json(b)| b.inactive_days)
        .unwrap_or(DEFAULT_AUTO_SETTLE_DAYS);
    let settled_ids = state.inbox_store.auto_settle_sweep(days, Utc::now())?;
    let count = settled_ids.len();
    Ok(Json(json!({
        "inactive_days": days,
        "settled_ids": settled_ids,
        "count": count,
    })))
}

#[derive(Debug, Deserialize, Default)]
pub(crate) struct InboxSearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default = "default_search_limit")]
    limit: usize,
}

fn default_search_limit() -> usize {
    25
}

pub(crate) async fn inbox_search_handler(
    State(state): State<Arc<DaemonState>>,
    Query(q): Query<InboxSearchQuery>,
) -> DaemonResult<Json<Value>> {
    let limit = q.limit.clamp(1, 200);
    let hits = state.inbox_store.search(&q.q, limit)?;
    let count = hits.len();
    Ok(Json(json!({
        "query": q.q,
        "hits": hits,
        "count": count,
    })))
}

// ---------------------------------------------------------------------------
// Skills.sh & Lockfile (`SkillCliEngine`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
pub(crate) struct SkillsFindQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    owner: Option<String>,
}

pub(crate) async fn skills_find_handler(
    State(state): State<Arc<DaemonState>>,
    Query(q): Query<SkillsFindQuery>,
) -> Json<Value> {
    let cli = state.skill_cli.read().await;
    let results = cli.find_offline(&q.q, q.owner.as_deref());
    let count = results.len();
    Json(json!({
        "query": q.q,
        "owner": q.owner,
        "results": results,
        "count": count,
    }))
}

#[derive(Debug, Deserialize)]
pub(crate) struct SkillsTrustRequest {
    source: String,
    #[serde(default)]
    skill: Option<String>,
}

pub(crate) async fn skills_trust_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<SkillsTrustRequest>,
) -> DaemonResult<Json<Value>> {
    let cli = state.skill_cli.read().await.clone();
    let source = req.source.clone();
    let skill_filter = req.skill.clone();
    let reports = tokio::task::spawn_blocking(move || {
        cli.inspect_source_trust(&source, skill_filter.as_deref())
    })
    .await
    .map_err(|e| DaemonError::Internal(e.to_string()))??;
    let count = reports.len();
    Ok(Json(json!({
        "source": req.source,
        "reports": reports,
        "count": count,
    })))
}

#[derive(Debug, Deserialize, Default)]
pub(crate) struct SkillsLockVerifyQuery {
    #[serde(default)]
    global: bool,
    #[serde(default)]
    frozen: bool,
}

pub(crate) async fn skills_lock_verify_handler(
    State(state): State<Arc<DaemonState>>,
    Query(q): Query<SkillsLockVerifyQuery>,
) -> DaemonResult<Json<Value>> {
    let cli = state.skill_cli.read().await;
    let lock_path = cli.lockfile_path(q.global);
    let skills_root = if q.global {
        cli.global_skills_dir()
    } else {
        cli.project_skills_dir()
    };
    let report = verify_lockfile(&lock_path, &skills_root, q.frozen)?;
    Ok(Json(json!({
        "lockfile_path": lock_path,
        "skills_root": skills_root,
        "report": report,
    })))
}

pub(crate) async fn skills_interop_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let cli = state.skill_cli.read().await;
    let agents = [
        InteropAgent::Sonic,
        InteropAgent::Agents,
        InteropAgent::Claude,
        InteropAgent::Cursor,
        InteropAgent::GitHub,
        InteropAgent::Copilot,
        InteropAgent::Gemini,
        InteropAgent::OpenCode,
    ];
    let entries: Vec<Value> = agents
        .iter()
        .map(|agent| {
            let project_dir = agent.project_skills_dir(cli.workspace_root());
            let global_dir = agent.global_skills_dir(cli.home_dir());
            json!({
                "agent": agent.slug(),
                "project_dir": project_dir,
                "project_exists": project_dir.as_ref().is_some_and(|p| p.exists()),
                "global_dir": global_dir,
                "global_exists": global_dir.exists(),
            })
        })
        .collect();
    Json(json!({
        "canonical_project_dir": cli.project_skills_dir(),
        "canonical_global_dir": cli.global_skills_dir(),
        "agents": entries,
        "count": entries.len(),
    }))
}

// ---------------------------------------------------------------------------
// Sub-Agent Swarm (`SubAgentRoster`)
// ---------------------------------------------------------------------------

pub(crate) async fn swarm_roster_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let roster = state.subagent_roster.read().await;
    let agents: Vec<_> = roster.list().into_iter().cloned().collect();
    let count = agents.len();
    Json(json!({
        "agents": agents,
        "count": count,
    }))
}

pub(crate) async fn swarm_presets_handler() -> Json<Value> {
    let presets = SubAgentRoster::gallery_presets();
    let count = presets.len();
    Json(json!({
        "presets": presets,
        "count": count,
    }))
}

// ---------------------------------------------------------------------------
// Managed LSP (`sonic-lsp`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Default)]
pub(crate) struct LspServersQuery {
    #[serde(default)]
    probe_versions: bool,
}

pub(crate) async fn lsp_servers_handler(
    State(state): State<Arc<DaemonState>>,
    Query(q): Query<LspServersQuery>,
) -> Json<Value> {
    let detected =
        detect_all_servers(&state.lsp_catalog, &state.lsp_config, q.probe_versions).await;
    let servers: Vec<Value> = state
        .lsp_catalog
        .all()
        .iter()
        .zip(detected.iter())
        .map(|(spec, det)| {
            json!({
                "id": spec.id,
                "binary": spec.binary,
                "fallback_binaries": spec.fallback_binaries,
                "language_ids": spec.language_ids,
                "extensions": spec.extensions,
                "filenames": spec.filenames,
                "enabled": det.enabled,
                "detected": det.binary_path.is_some(),
                "binary_path": det.binary_path,
                "version": det.version,
                "install_cmd": det.install_cmd,
                "pin_cmd": spec.pin_cmd,
            })
        })
        .collect();
    let count = servers.len();
    Json(json!({
        "servers": servers,
        "count": count,
    }))
}

#[derive(Debug, Deserialize)]
pub(crate) struct LspOutlineRequest {
    path: PathBuf,
    #[serde(default)]
    content: Option<String>,
}

pub(crate) async fn lsp_outline_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<LspOutlineRequest>,
) -> DaemonResult<Json<Value>> {
    let source = match req.content {
        Some(text) => text,
        None => {
            let runtime = state.sandbox_runtime.read().await;
            runtime.read_file(&req.path, None, None)?.content
        }
    };
    let symbols = extract_document_symbols(&req.path, &source);
    let count = symbols.len();
    Ok(Json(json!({
        "path": req.path,
        "symbols": symbols,
        "count": count,
    })))
}

// ---------------------------------------------------------------------------
// Code Checkers (`sonic-checkers`)
// ---------------------------------------------------------------------------

pub(crate) async fn checkers_list_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let checkers: Vec<_> = state
        .checker_runner
        .registry()
        .all()
        .into_iter()
        .cloned()
        .collect();
    let count = checkers.len();
    Json(json!({
        "checkers": checkers,
        "count": count,
    }))
}

#[derive(Debug, Deserialize, Default)]
pub(crate) struct CheckersRunRequest {
    #[serde(default)]
    files: Vec<PathBuf>,
    #[serde(default)]
    checkers: Vec<String>,
    #[serde(default)]
    ci_parity: bool,
    #[serde(default = "default_true")]
    use_cache: bool,
    #[serde(default)]
    timeout_ms: Option<u64>,
}

fn default_true() -> bool {
    true
}

pub(crate) async fn checkers_run_handler(
    State(state): State<Arc<DaemonState>>,
    Json(req): Json<CheckersRunRequest>,
) -> DaemonResult<Json<Value>> {
    let mut run_req = RunRequest::new(state.workspace_root.clone(), req.files);
    run_req.checkers = req.checkers;
    run_req.ci_parity = req.ci_parity;
    run_req.use_cache = req.use_cache;
    if let Some(ms) = req.timeout_ms {
        run_req.timeout = Duration::from_millis(ms.max(100));
    }
    let report = state.checker_runner.run(run_req).await?;
    Ok(Json(serde_json::to_value(report)?))
}

// ---------------------------------------------------------------------------
// Per-Session Sandbox & Audit (`sonic-sandbox`)
// ---------------------------------------------------------------------------

pub(crate) async fn sandbox_profiles_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let runtime = state.sandbox_runtime.read().await;
    let active_kind = runtime.session_state().profile().kind;
    let profiles = vec![
        SandboxProfile::strict(),
        SandboxProfile::standard(),
        SandboxProfile::relaxed(),
        SandboxProfile::custom("custom"),
    ];
    Json(json!({
        "active_profile": active_kind,
        "profiles": profiles,
        "count": profiles.len(),
    }))
}

pub(crate) async fn sandbox_capabilities_handler(
    State(state): State<Arc<DaemonState>>,
) -> Json<Value> {
    let runtime = state.sandbox_runtime.read().await;
    let report = runtime.capabilities_report();
    Json(serde_json::to_value(report).unwrap_or_else(|_| json!({})))
}

#[derive(Debug, Deserialize, Default)]
pub(crate) struct SandboxAuditVerifyRequest {
    #[serde(default)]
    path: Option<PathBuf>,
}

pub(crate) async fn sandbox_audit_verify_handler(
    State(state): State<Arc<DaemonState>>,
    body: Option<Json<SandboxAuditVerifyRequest>>,
) -> DaemonResult<Json<Value>> {
    let target_path = body.and_then(|Json(b)| b.path);
    let report = if let Some(ref path) = target_path {
        verify_jsonl_file(path)?
    } else {
        state.audit_log.verify_chain()?
    };
    Ok(Json(json!({
        "path": target_path.or_else(|| state.audit_log.path()),
        "report": report,
    })))
}

// ---------------------------------------------------------------------------
// Multi-Provider Router (`ProviderRegistry`)
// ---------------------------------------------------------------------------

pub(crate) async fn providers_list_handler(State(state): State<Arc<DaemonState>>) -> Json<Value> {
    let reg = state.provider_registry.read().await;
    let providers: Vec<_> = reg.list_providers().into_iter().cloned().collect();
    let health = reg.health_snapshot();
    let count = providers.len();
    Json(json!({
        "providers": providers,
        "health": health,
        "count": count,
    }))
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub(crate) struct RouteRequirementsInput {
    require_tools: bool,
    require_vision: bool,
    require_reasoning: bool,
    min_context_window: u32,
    prefer_local: bool,
    max_cost_per_million_input: Option<f64>,
}

impl From<RouteRequirementsInput> for RouteRequirements {
    fn from(input: RouteRequirementsInput) -> Self {
        Self {
            require_tools: input.require_tools,
            require_vision: input.require_vision,
            require_reasoning: input.require_reasoning,
            min_context_window: input.min_context_window,
            prefer_local: input.prefer_local,
            max_cost_per_million_input: input.max_cost_per_million_input,
        }
    }
}

#[derive(Debug, Deserialize)]
pub(crate) struct ProvidersRouteRequest {
    #[serde(default = "default_routing_policy")]
    policy: RoutingPolicy,
    #[serde(default)]
    requirements: RouteRequirementsInput,
}

impl Default for ProvidersRouteRequest {
    fn default() -> Self {
        Self {
            policy: default_routing_policy(),
            requirements: RouteRequirementsInput::default(),
        }
    }
}

fn default_routing_policy() -> RoutingPolicy {
    RoutingPolicy::BestQuality
}

pub(crate) async fn providers_route_handler(
    State(state): State<Arc<DaemonState>>,
    body: Option<Json<ProvidersRouteRequest>>,
) -> DaemonResult<Json<Value>> {
    let req = body.map(|Json(b)| b).unwrap_or_default();
    let requirements: RouteRequirements = req.requirements.into();
    let reg = state.provider_registry.read().await;
    let chain = reg.build_fallback_chain(&req.policy, &requirements, Utc::now());
    let primary = chain.first().cloned();
    let count = chain.len();
    Ok(Json(json!({
        "policy": req.policy,
        "requirements": requirements,
        "primary": primary,
        "fallback_chain": chain,
        "count": count,
    })))
}
