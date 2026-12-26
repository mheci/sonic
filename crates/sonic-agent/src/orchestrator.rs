use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sonic_sandbox::{ApprovalMode, RuleSet, SandboxPolicy, SandboxRuntime};
use tokio::sync::{RwLock, broadcast};
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::agent::{
    AgentAttachment, AgentConfig, AgentEvent, AgentSession, AgentTurnResult, CancelHandle,
    LlmBackend, ToolRegistry, UiCommandHandler,
};
use crate::error::AgentError;
use crate::mcp::McpManager;
use crate::memory::MemoryStore;
use crate::skills::SkillManager;
use crate::worktree::{FileDiff, WorktreeInfo, WorktreeManager};

/// Specification for one parallel agent thread inside `ParallelOrchestrator`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentThreadSpec {
    pub id: Option<String>,
    pub name: String,
    pub prompt: String,
    pub base_branch: Option<String>,
    pub model: String,
    pub attachments: Vec<AgentAttachment>,
    pub approval_mode: ApprovalMode,
}

/// Lifecycle state of an orchestrated parallel agent thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreadState {
    Queued,
    CreatingWorktree,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// Live snapshot of an orchestrated thread.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreadStatus {
    pub thread_id: String,
    pub name: String,
    pub state: ThreadState,
    pub kv_prefix_slot: String,
    pub worktree: Option<WorktreeInfo>,
    pub final_text: Option<String>,
    pub error: Option<String>,
    pub diffs: Vec<FileDiff>,
}

/// Live events emitted by `ParallelOrchestrator`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum OrchestratorEvent {
    ThreadSpawned {
        thread_id: String,
        name: String,
        kv_prefix_slot: String,
    },
    ThreadStateChanged {
        thread_id: String,
        state: ThreadState,
    },
    KvPrefixShared {
        kv_prefix_slot: String,
        thread_count: usize,
    },
    ThreadAgentEvent {
        thread_id: String,
        agent_event: AgentEvent,
    },
    ThreadCompleted {
        thread_id: String,
        result: AgentTurnResult,
        changed_files: usize,
    },
    ThreadFailed {
        thread_id: String,
        error: String,
    },
}

struct ActiveThreadHandle {
    cancel: CancelHandle,
    join: JoinHandle<Result<ThreadStatus, AgentError>>,
}

/// Runs multiple independent local coding agent threads simultaneously across separate git worktrees,
/// coordinating a shared canonical system-prompt KV prefix slot for zero-waste prefill reuse.
pub struct ParallelOrchestrator {
    worktrees: Arc<WorktreeManager>,
    backend: Arc<dyn LlmBackend>,
    shared_system_prompt: String,
    shared_kv_slot: String,
    rules: RuleSet,
    memory: Option<Arc<MemoryStore>>,
    skills: Option<Arc<RwLock<SkillManager>>>,
    mcp: Option<Arc<McpManager>>,
    ui_handler: Option<UiCommandHandler>,
    statuses: Arc<RwLock<HashMap<String, ThreadStatus>>>,
    handles: Arc<RwLock<HashMap<String, ActiveThreadHandle>>>,
    events_tx: broadcast::Sender<OrchestratorEvent>,
}

impl ParallelOrchestrator {
    /// Creates a new parallel orchestrator bound to `worktrees` and `backend`.
    #[must_use]
    pub fn new(
        worktrees: Arc<WorktreeManager>,
        backend: Arc<dyn LlmBackend>,
        shared_system_prompt: impl Into<String>,
    ) -> Self {
        let prompt = shared_system_prompt.into();
        let shared_kv_slot = compute_kv_prefix_slot(&prompt);
        let (events_tx, _) = broadcast::channel(1024);
        Self {
            worktrees,
            backend,
            shared_system_prompt: prompt,
            shared_kv_slot,
            rules: RuleSet::default(),
            memory: None,
            skills: None,
            mcp: None,
            ui_handler: None,
            statuses: Arc::new(RwLock::new(HashMap::new())),
            handles: Arc::new(RwLock::new(HashMap::new())),
            events_tx,
        }
    }

    #[must_use]
    pub fn with_rules(mut self, rules: RuleSet) -> Self {
        self.rules = rules;
        self
    }

    #[must_use]
    pub fn with_memory(mut self, memory: Arc<MemoryStore>) -> Self {
        self.memory = Some(memory);
        self
    }

    #[must_use]
    pub fn with_skills(mut self, skills: Arc<RwLock<SkillManager>>) -> Self {
        self.skills = Some(skills);
        self
    }

    #[must_use]
    pub fn with_mcp(mut self, mcp: Arc<McpManager>) -> Self {
        self.mcp = Some(mcp);
        self
    }

    #[must_use]
    pub fn with_ui_handler(mut self, handler: UiCommandHandler) -> Self {
        self.ui_handler = Some(handler);
        self
    }

    /// Returns the deterministic KV prefix slot shared by all threads launched by this orchestrator.
    #[must_use]
    pub fn shared_kv_slot(&self) -> &str {
        &self.shared_kv_slot
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<OrchestratorEvent> {
        self.events_tx.subscribe()
    }

    /// Spawns a single isolated worktree agent thread concurrently and returns its `thread_id`.
    pub async fn spawn_thread(&self, spec: AgentThreadSpec) -> String {
        let thread_id = spec
            .id
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let kv_slot = self.shared_kv_slot.clone();

        {
            let mut guard = self.statuses.write().await;
            guard.insert(
                thread_id.clone(),
                ThreadStatus {
                    thread_id: thread_id.clone(),
                    name: spec.name.clone(),
                    state: ThreadState::Queued,
                    kv_prefix_slot: kv_slot.clone(),
                    worktree: None,
                    final_text: None,
                    error: None,
                    diffs: Vec::new(),
                },
            );
            let _ = self.events_tx.send(OrchestratorEvent::ThreadSpawned {
                thread_id: thread_id.clone(),
                name: spec.name.clone(),
                kv_prefix_slot: kv_slot.clone(),
            });
            let _ = self.events_tx.send(OrchestratorEvent::KvPrefixShared {
                kv_prefix_slot: kv_slot.clone(),
                thread_count: guard.len(),
            });
        }

        let worktrees = Arc::clone(&self.worktrees);
        let backend = Arc::clone(&self.backend);
        let shared_prompt = self.shared_system_prompt.clone();
        let rules = self.rules.clone();
        let memory = self.memory.clone();
        let skills = self.skills.clone();
        let mcp = self.mcp.clone();
        let ui_handler = self.ui_handler.clone();
        let statuses = Arc::clone(&self.statuses);
        let events_tx = self.events_tx.clone();
        let cancel = CancelHandle::new();
        let cancel_clone = cancel.clone();
        let tid = thread_id.clone();

        let join = tokio::spawn(async move {
            update_state(&statuses, &events_tx, &tid, ThreadState::CreatingWorktree).await;

            let wt_info = match worktrees.create_worktree(&spec.name, spec.base_branch.as_deref()) {
                Ok(info) => info,
                Err(err) => {
                    return fail_thread(&statuses, &events_tx, &tid, err).await;
                }
            };

            {
                let mut guard = statuses.write().await;
                if let Some(st) = guard.get_mut(&tid) {
                    st.worktree = Some(wt_info.clone());
                }
            }

            let policy = match SandboxPolicy::new(&wt_info.path, spec.approval_mode, rules) {
                Ok(p) => p,
                Err(err) => {
                    return fail_thread(&statuses, &events_tx, &tid, AgentError::Sandbox(err))
                        .await;
                }
            };
            let sandbox = Arc::new(SandboxRuntime::new(policy));

            let mut registry = ToolRegistry::new();
            registry.register_sandbox_tools(sandbox);
            registry.register_worktree_tools(Arc::clone(&worktrees), wt_info.path.clone());
            if let Some(ref mem) = memory {
                registry.register_memory_tools(Arc::clone(mem));
            }
            if let Some(ref sk) = skills {
                registry.register_skill_tools(Arc::clone(sk));
            }
            if let Some(ref ui) = ui_handler {
                registry.register_ui_tools(Arc::clone(ui));
            }
            if let Some(ref mcp_mgr) = mcp {
                let _ = registry.register_mcp_tools(Arc::clone(mcp_mgr), None).await;
            }

            let cfg = AgentConfig {
                model: spec.model.clone(),
                system_prompt: shared_prompt,
                kv_prefix_slot: Some(kv_slot),
                ..AgentConfig::default()
            };

            let mut session = AgentSession::new(cfg, backend, registry);
            if let Some(mem) = memory {
                session = session.with_memory(mem);
            }
            if let Some(sk) = skills {
                session = session.with_skills(sk);
            }

            // Link external cancel handle into session's cancel handle
            let session_cancel = session.cancel_handle();
            let cancel_watcher = tokio::spawn(async move {
                while !cancel_clone.is_cancelled() {
                    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                }
                session_cancel.cancel();
            });

            // Forward per-thread agent events onto the orchestrator broadcast channel
            let mut agent_rx = session.subscribe();
            let fwd_tx = events_tx.clone();
            let fwd_tid = tid.clone();
            let fwd_task = tokio::spawn(async move {
                while let Ok(ev) = agent_rx.recv().await {
                    let _ = fwd_tx.send(OrchestratorEvent::ThreadAgentEvent {
                        thread_id: fwd_tid.clone(),
                        agent_event: ev,
                    });
                }
            });

            update_state(&statuses, &events_tx, &tid, ThreadState::Running).await;
            let turn_res = session.run_turn(&spec.prompt, &spec.attachments).await;
            cancel_watcher.abort();
            fwd_task.abort();

            match turn_res {
                Ok(result) => {
                    let diffs = worktrees
                        .compute_diff(&wt_info.path, wt_info.base_branch.as_deref())
                        .unwrap_or_default();
                    let changed_files = diffs.len();
                    let final_status = {
                        let mut guard = statuses.write().await;
                        if let Some(st) = guard.get_mut(&tid) {
                            st.state = ThreadState::Completed;
                            st.final_text = Some(result.final_text.clone());
                            st.diffs = diffs;
                            st.clone()
                        } else {
                            ThreadStatus {
                                thread_id: tid.clone(),
                                name: spec.name,
                                state: ThreadState::Completed,
                                kv_prefix_slot: String::new(),
                                worktree: Some(wt_info),
                                final_text: Some(result.final_text.clone()),
                                error: None,
                                diffs,
                            }
                        }
                    };
                    let _ = events_tx.send(OrchestratorEvent::ThreadStateChanged {
                        thread_id: tid.clone(),
                        state: ThreadState::Completed,
                    });
                    let _ = events_tx.send(OrchestratorEvent::ThreadCompleted {
                        thread_id: tid,
                        result,
                        changed_files,
                    });
                    Ok(final_status)
                }
                Err(AgentError::Cancelled) => {
                    update_state(&statuses, &events_tx, &tid, ThreadState::Cancelled).await;
                    Err(AgentError::Cancelled)
                }
                Err(err) => fail_thread(&statuses, &events_tx, &tid, err).await,
            }
        });

        self.handles
            .write()
            .await
            .insert(thread_id.clone(), ActiveThreadHandle { cancel, join });

        thread_id
    }

    /// Spawns multiple agent threads concurrently and waits for all of them to finish.
    pub async fn run_parallel(
        &self,
        specs: Vec<AgentThreadSpec>,
    ) -> Vec<Result<ThreadStatus, AgentError>> {
        let mut ids = Vec::with_capacity(specs.len());
        for spec in specs {
            ids.push(self.spawn_thread(spec).await);
        }

        let mut results = Vec::with_capacity(ids.len());
        for id in ids {
            results.push(self.wait_thread(&id).await);
        }
        results
    }

    /// Awaits completion of a spawned thread by ID.
    pub async fn wait_thread(&self, thread_id: &str) -> Result<ThreadStatus, AgentError> {
        let handle = self
            .handles
            .write()
            .await
            .remove(thread_id)
            .ok_or_else(|| AgentError::WorktreeNotFound(thread_id.to_owned()))?;
        handle.join.await.map_err(|err| {
            AgentError::Io(std::io::Error::other(format!("thread panicked: {err}")))
        })?
    }

    /// Cancels a specific active thread.
    pub async fn cancel_thread(&self, thread_id: &str) -> bool {
        if let Some(handle) = self.handles.read().await.get(thread_id) {
            handle.cancel.cancel();
            true
        } else {
            false
        }
    }

    /// Cancels all active threads.
    pub async fn cancel_all(&self) {
        for handle in self.handles.read().await.values() {
            handle.cancel.cancel();
        }
    }

    /// Returns snapshots of all threads known to this orchestrator.
    pub async fn list_threads(&self) -> Vec<ThreadStatus> {
        let mut list: Vec<ThreadStatus> = self.statuses.read().await.values().cloned().collect();
        list.sort_by(|a, b| a.thread_id.cmp(&b.thread_id));
        list
    }
}

/// Deterministic KV prefix slot identifier derived from the shared system prompt.
#[must_use]
pub fn compute_kv_prefix_slot(system_prompt: &str) -> String {
    let mut hasher = DefaultHasher::new();
    system_prompt.hash(&mut hasher);
    format!("sonic-kv-{:016x}", hasher.finish())
}

async fn update_state(
    statuses: &RwLock<HashMap<String, ThreadStatus>>,
    events_tx: &broadcast::Sender<OrchestratorEvent>,
    thread_id: &str,
    state: ThreadState,
) {
    if let Some(st) = statuses.write().await.get_mut(thread_id) {
        st.state = state;
    }
    let _ = events_tx.send(OrchestratorEvent::ThreadStateChanged {
        thread_id: thread_id.to_owned(),
        state,
    });
}

async fn fail_thread(
    statuses: &RwLock<HashMap<String, ThreadStatus>>,
    events_tx: &broadcast::Sender<OrchestratorEvent>,
    thread_id: &str,
    err: AgentError,
) -> Result<ThreadStatus, AgentError> {
    let msg = err.to_string();
    if let Some(st) = statuses.write().await.get_mut(thread_id) {
        st.state = ThreadState::Failed;
        st.error = Some(msg.clone());
    }
    let _ = events_tx.send(OrchestratorEvent::ThreadStateChanged {
        thread_id: thread_id.to_owned(),
        state: ThreadState::Failed,
    });
    let _ = events_tx.send(OrchestratorEvent::ThreadFailed {
        thread_id: thread_id.to_owned(),
        error: msg,
    });
    Err(err)
}
