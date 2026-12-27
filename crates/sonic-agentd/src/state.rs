//! Shared daemon application state uniting all Sonic Rust subsystems.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock as StdRwLock};
use std::time::Duration;

use chrono::{DateTime, Utc};
use sonic_agent::{
    BoxFuture, ContextManager, CronScheduler, InboxStore, JobExecutor, McpManager, MemoryStore,
    ProviderRegistry, ScheduledJob, SchedulerHandle, SkillCliEngine, SkillManager, SubAgentRoster,
    WorktreeManager,
};
use sonic_checkers::{CheckerRegistry, CheckerRunner};
use sonic_ext::{ExtensionManager, ExtensionPaths, HotReloadHandle};
use sonic_lsp::{LspProjectConfig, ServerCatalog};
use sonic_sandbox::{
    ApprovalMode, AuditLog, AuditOutcome, AuditRecord, RuleSet, SandboxPolicy, SandboxRuntime,
};
use tokio::sync::RwLock;

use crate::benchmarks::BenchmarkRunner;
use crate::catalog::{CatalogEndpoints, CatalogService, HardwareProfile, default_local_model_dirs};
use crate::downloader::DownloadManager;
use crate::error::{DaemonError, DaemonResult};

/// Configuration used to initialize `DaemonState`.
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub workspace_root: PathBuf,
    pub data_dir: PathBuf,
    pub local_model_dirs: Vec<PathBuf>,
    pub catalog_endpoints: CatalogEndpoints,
    pub hardware: HardwareProfile,
    pub enable_hot_reload: bool,
    pub enable_cron_loop: bool,
    pub default_approval_mode: ApprovalMode,
}

impl DaemonConfig {
    pub fn for_workspace(workspace_root: PathBuf) -> Self {
        let data_dir = dirs::home_dir()
            .map(|h| h.join(".sonic"))
            .unwrap_or_else(|| workspace_root.join(".sonic"));
        Self {
            workspace_root,
            data_dir,
            local_model_dirs: default_local_model_dirs(),
            catalog_endpoints: CatalogEndpoints::default(),
            hardware: HardwareProfile::detect(),
            enable_hot_reload: true,
            enable_cron_loop: true,
            default_approval_mode: ApprovalMode::AutoSafe,
        }
    }
}

struct DaemonCronExecutor {
    memory: Arc<MemoryStore>,
}

impl JobExecutor for DaemonCronExecutor {
    fn execute(&self, job: &ScheduledJob) -> BoxFuture<'_, Result<String, String>> {
        let memory = Arc::clone(&self.memory);
        let name = job.name.clone();
        let prompt = job.prompt.clone();
        let skill = job.skill_id.clone();
        let job_id = job.id.clone();
        Box::pin(async move {
            let summary = format!(
                "Executed scheduled automation '{name}' (skill: {})",
                skill.as_deref().unwrap_or("none")
            );
            let _ =
                memory.record_episode(&format!("cron:{job_id}"), "system", &prompt, Some(&summary));
            Ok(summary)
        })
    }
}

/// Complete live state shared across every `sonic-agentd` Axum handler.
pub struct DaemonState {
    pub workspace_root: PathBuf,
    pub data_dir: PathBuf,
    pub started_at: DateTime<Utc>,
    pub catalog: Arc<CatalogService>,
    pub downloader: Arc<DownloadManager>,
    pub worktree_manager: Option<Arc<WorktreeManager>>,
    pub memory_store: Arc<MemoryStore>,
    pub inbox_store: Arc<InboxStore>,
    pub context_manager: Arc<RwLock<ContextManager>>,
    pub skill_manager: Arc<RwLock<SkillManager>>,
    pub skill_cli: Arc<RwLock<SkillCliEngine>>,
    pub subagent_roster: Arc<RwLock<SubAgentRoster>>,
    pub provider_registry: Arc<RwLock<ProviderRegistry>>,
    pub lsp_catalog: Arc<ServerCatalog>,
    pub lsp_config: Arc<LspProjectConfig>,
    pub checker_runner: Arc<CheckerRunner>,
    pub mcp_manager: Arc<RwLock<McpManager>>,
    pub sandbox_runtime: Arc<RwLock<SandboxRuntime>>,
    pub audit_log: AuditLog,
    pub cron_scheduler: Arc<CronScheduler>,
    pub ext_manager: Arc<StdRwLock<ExtensionManager>>,
    pub benchmark_runner: Arc<BenchmarkRunner>,
    hot_reload_handle: Mutex<Option<HotReloadHandle>>,
    cron_handle: Mutex<Option<SchedulerHandle>>,
}

impl DaemonState {
    pub fn initialize(config: DaemonConfig) -> DaemonResult<Arc<Self>> {
        std::fs::create_dir_all(&config.data_dir)?;
        let models_dir = config.data_dir.join("models");
        std::fs::create_dir_all(&models_dir)?;

        let catalog = Arc::new(CatalogService::new(
            config.hardware,
            config.local_model_dirs,
            config.catalog_endpoints,
        )?);
        let downloader = Arc::new(DownloadManager::new(models_dir)?);

        let worktree_manager = WorktreeManager::new(&config.workspace_root)
            .ok()
            .filter(|mgr| mgr.list_worktrees().is_ok())
            .map(Arc::new);

        let memory_dir = config.data_dir.join("memory");
        let memory_store = Arc::new(MemoryStore::open(&memory_dir)?);

        let inbox_store = Arc::new(InboxStore::open(config.data_dir.join("inbox.db"))?);

        let mut context_manager = ContextManager::new(32_768);
        context_manager.set_bucket_item(
            "system-default",
            "Sonic System",
            sonic_agent::ContextBucket::System,
            "You are Sonic, a high-performance local AI coding studio.",
            true,
        );
        let context_manager = Arc::new(RwLock::new(context_manager));

        let mut skill_mgr = SkillManager::with_default_roots(&config.workspace_root, None);
        let _ = skill_mgr.discover();
        let skill_manager = Arc::new(RwLock::new(skill_mgr));

        let skill_cli = Arc::new(RwLock::new(SkillCliEngine::new(
            &config.workspace_root,
            Some(config.data_dir.clone()),
        )));

        let subagent_roster = Arc::new(RwLock::new(SubAgentRoster::with_builtins()));
        let provider_registry = Arc::new(RwLock::new(ProviderRegistry::with_defaults()));
        let lsp_catalog = Arc::new(ServerCatalog::new());
        let lsp_config = Arc::new(
            LspProjectConfig::load_from_workspace(&config.workspace_root).unwrap_or_default(),
        );
        let checker_runner = Arc::new(CheckerRunner::new(CheckerRegistry::with_builtins(), 4));

        let mcp_manager = Arc::new(RwLock::new(McpManager::new()));

        let rules_path = config
            .workspace_root
            .join("presets")
            .join("rules")
            .join("default.toml");
        let rules = if rules_path.is_file() {
            RuleSet::from_toml_file(&rules_path).unwrap_or_default()
        } else {
            RuleSet::default()
        };
        let policy =
            SandboxPolicy::new(&config.workspace_root, config.default_approval_mode, rules)?;
        let audit_log = AuditLog::open(config.data_dir.join("audit.jsonl"))?;
        let _ = audit_log.append(AuditRecord::new(
            "daemon",
            "daemon_init",
            "standard",
            AuditOutcome::Info,
            format!("initialized workspace {}", config.workspace_root.display()),
        ));
        let sandbox_runtime = Arc::new(RwLock::new(
            SandboxRuntime::new(policy).with_audit_log(audit_log.clone()),
        ));

        let cron_db = config.data_dir.join("scheduler.db");
        let executor: Arc<dyn JobExecutor> = Arc::new(DaemonCronExecutor {
            memory: Arc::clone(&memory_store),
        });
        let cron_scheduler = Arc::new(CronScheduler::open(&cron_db, executor)?);
        let cron_handle = if config.enable_cron_loop {
            Some(cron_scheduler.start_background_loop(Duration::from_secs(15)))
        } else {
            None
        };

        let ext_paths = ExtensionPaths {
            presets_dir: Some(config.workspace_root.join("presets")),
            user_dir: Some(config.data_dir.clone()),
            workspace_dir: Some(config.workspace_root.clone()),
        };
        let ext_manager = Arc::new(StdRwLock::new(ExtensionManager::new(ext_paths)?));
        let hot_reload_handle = if config.enable_hot_reload {
            ExtensionManager::start_hot_reload(Arc::clone(&ext_manager)).ok()
        } else {
            None
        };

        let benchmark_runner = Arc::new(BenchmarkRunner::new(config.workspace_root.clone()));

        Ok(Arc::new(Self {
            workspace_root: config.workspace_root,
            data_dir: config.data_dir,
            started_at: Utc::now(),
            catalog,
            downloader,
            worktree_manager,
            memory_store,
            inbox_store,
            context_manager,
            skill_manager,
            skill_cli,
            subagent_roster,
            provider_registry,
            lsp_catalog,
            lsp_config,
            checker_runner,
            mcp_manager,
            sandbox_runtime,
            audit_log,
            cron_scheduler,
            ext_manager,
            benchmark_runner,
            hot_reload_handle: Mutex::new(hot_reload_handle),
            cron_handle: Mutex::new(cron_handle),
        }))
    }

    /// Gracefully stops background handles (hot-reload watcher and cron scheduler loop).
    pub async fn shutdown(&self) {
        if let Ok(mut guard) = self.hot_reload_handle.lock() {
            let _ = guard.take();
        }
        let handle = self.cron_handle.lock().ok().and_then(|mut g| g.take());
        if let Some(h) = handle {
            h.stop().await;
        }
    }

    pub fn require_worktree_manager(&self) -> DaemonResult<&Arc<WorktreeManager>> {
        self.worktree_manager.as_ref().ok_or_else(|| {
            DaemonError::BadRequest(format!(
                "workspace '{}' is not a git repository",
                self.workspace_root.display()
            ))
        })
    }
}
