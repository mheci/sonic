use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sonic_protocol::{ChatCompletionRequest, ChatMessage};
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
use crate::roster::{BuiltInRole, SubAgentRoster, SubAgentSpec};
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

// ---------------------------------------------------------------------------
// Swarm Orchestration Primitives
// ---------------------------------------------------------------------------

/// Coordination topology governing delegation, communication, and nesting limits.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum SwarmTopology {
    /// Hierarchical leader/worker tree with strict recursion depth guard.
    LeaderWorker { leader_id: String, max_depth: usize },
    /// Flat peer-to-peer mesh where agents collaborate symmetrically up to `max_depth`.
    PeerMesh { max_depth: usize },
    /// Structured adversarial debate (`proposer` vs `critic`) synthesized by a `judge`.
    Debate {
        proposer_id: String,
        critic_id: String,
        judge_id: String,
        rounds: usize,
    },
}

impl SwarmTopology {
    /// Maximum allowed delegation/spawning depth for this topology.
    #[must_use]
    pub const fn max_depth(&self) -> usize {
        match self {
            Self::LeaderWorker { max_depth, .. } | Self::PeerMesh { max_depth } => *max_depth,
            Self::Debate { .. } => 1,
        }
    }
}

/// Typed envelope category for agent-to-agent swarm messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwarmMessageKind {
    TaskAssignment,
    Result,
    Question,
    Critique,
    Proposal,
    Vote,
    Heartbeat,
    Alert,
}

/// Typed agent-to-agent message transmitted over `SwarmMessageBus`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwarmMessage {
    pub id: String,
    pub seq: u64,
    pub from_agent: String,
    /// `None` indicates a broadcast message visible to the whole swarm.
    pub to_agent: Option<String>,
    pub kind: SwarmMessageKind,
    pub topic: String,
    pub payload: Value,
    pub timestamp: DateTime<Utc>,
}

/// In-memory typed agent-to-agent message bus with ordered history and live broadcast subscriptions.
#[derive(Debug)]
pub struct SwarmMessageBus {
    next_seq: u64,
    log: Vec<SwarmMessage>,
    tx: broadcast::Sender<SwarmMessage>,
}

impl Default for SwarmMessageBus {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for SwarmMessageBus {
    fn clone(&self) -> Self {
        let (tx, _) = broadcast::channel(512);
        Self {
            next_seq: self.next_seq,
            log: self.log.clone(),
            tx,
        }
    }
}

impl SwarmMessageBus {
    #[must_use]
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(512);
        Self {
            next_seq: 1,
            log: Vec::new(),
            tx,
        }
    }

    /// Publishes a typed message and notifies all live subscribers.
    pub fn publish(
        &mut self,
        from_agent: impl Into<String>,
        to_agent: Option<String>,
        kind: SwarmMessageKind,
        topic: impl Into<String>,
        payload: Value,
    ) -> SwarmMessage {
        let seq = self.next_seq;
        self.next_seq += 1;
        let msg = SwarmMessage {
            id: Uuid::new_v4().to_string(),
            seq,
            from_agent: from_agent.into(),
            to_agent,
            kind,
            topic: topic.into(),
            payload,
            timestamp: Utc::now(),
        };
        self.log.push(msg.clone());
        let _ = self.tx.send(msg.clone());
        msg
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<SwarmMessage> {
        self.tx.subscribe()
    }

    /// Returns all messages strictly after `since_seq`.
    #[must_use]
    pub fn messages_since(&self, since_seq: u64) -> Vec<&SwarmMessage> {
        self.log.iter().filter(|m| m.seq > since_seq).collect()
    }

    /// Returns messages addressed to `agent_id` or broadcast (`to_agent == None`).
    #[must_use]
    pub fn inbox_for(&self, agent_id: &str, since_seq: u64) -> Vec<&SwarmMessage> {
        self.log
            .iter()
            .filter(|m| {
                m.seq > since_seq
                    && (m.to_agent.is_none() || m.to_agent.as_deref() == Some(agent_id))
            })
            .collect()
    }

    #[must_use]
    pub fn all_messages(&self) -> &[SwarmMessage] {
        &self.log
    }
}

/// Execution state of a unit of work in `WorkStealingQueue`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkItemStatus {
    Pending,
    Claimed,
    Completed,
    Failed,
}

/// Unit of work scheduled across swarm workers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkItem {
    pub id: String,
    pub title: String,
    pub prompt: String,
    pub role_hint: Option<BuiltInRole>,
    pub priority: u8,
    pub depth: usize,
    pub assigned_to: Option<String>,
    pub attempts: u32,
    pub max_attempts: u32,
    pub status: WorkItemStatus,
    pub result: Option<String>,
    pub error: Option<String>,
}

impl WorkItem {
    /// Creates a new pending work item with default retry allowance (`max_attempts = 2`).
    #[must_use]
    pub fn new(
        title: impl Into<String>,
        prompt: impl Into<String>,
        role_hint: Option<BuiltInRole>,
        priority: u8,
        depth: usize,
    ) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            title: title.into(),
            prompt: prompt.into(),
            role_hint,
            priority,
            depth,
            assigned_to: None,
            attempts: 0,
            max_attempts: 2,
            status: WorkItemStatus::Pending,
            result: None,
            error: None,
        }
    }
}

/// Work-stealing scheduler queue with per-worker local deques and global overflow queue.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorkStealingQueue {
    global_queue: VecDeque<String>,
    worker_queues: BTreeMap<String, VecDeque<String>>,
    items: BTreeMap<String, WorkItem>,
}

impl WorkStealingQueue {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a worker deque so tasks can be pushed to or stolen from it.
    pub fn register_worker(&mut self, worker_id: impl Into<String>) {
        self.worker_queues.entry(worker_id.into()).or_default();
    }

    /// Enqueues a work item into the global queue (ordered by priority).
    pub fn enqueue(&mut self, item: WorkItem) -> String {
        let id = item.id.clone();
        self.items.insert(id.clone(), item);
        self.push_global_prioritized(id.clone());
        id
    }

    /// Pushes a work item directly onto a specific worker's local deque.
    pub fn enqueue_for_worker(&mut self, worker_id: &str, item: WorkItem) -> String {
        let id = item.id.clone();
        self.items.insert(id.clone(), item);
        self.worker_queues
            .entry(worker_id.to_owned())
            .or_default()
            .push_back(id.clone());
        id
    }

    /// Claims the next available work item for `worker_id`:
    /// 1. Pop from `worker_id`'s own local deque (LIFO/front for cache locality)
    /// 2. Pop from the global queue
    /// 3. Steal from the back of the busiest peer worker's deque!
    pub fn pop_or_steal(&mut self, worker_id: &str) -> Option<WorkItem> {
        self.worker_queues.entry(worker_id.to_owned()).or_default();

        // 1. Own local queue
        if let Some(local) = self.worker_queues.get_mut(worker_id)
            && let Some(id) = local.pop_front()
        {
            return self.claim_item(&id, worker_id);
        }

        // 2. Global queue
        if let Some(id) = self.global_queue.pop_front() {
            return self.claim_item(&id, worker_id);
        }

        // 3. Steal from the peer with the largest pending local queue
        let victim = self
            .worker_queues
            .iter()
            .filter(|(k, q)| k.as_str() != worker_id && !q.is_empty())
            .max_by_key(|(_, q)| q.len())
            .map(|(k, _)| k.clone());

        if let Some(victim_id) = victim
            && let Some(q) = self.worker_queues.get_mut(&victim_id)
            && let Some(stolen_id) = q.pop_back()
        {
            return self.claim_item(&stolen_id, worker_id);
        }

        None
    }

    /// Marks a claimed work item as completed with its result text.
    pub fn complete(&mut self, item_id: &str, result: impl Into<String>) -> Result<(), AgentError> {
        let item = self
            .items
            .get_mut(item_id)
            .ok_or_else(|| AgentError::Swarm(format!("work item `{item_id}` not found")))?;
        item.status = WorkItemStatus::Completed;
        item.result = Some(result.into());
        item.error = None;
        Ok(())
    }

    /// Records a failure on `item_id`. If `attempts < max_attempts`, requeues into the global
    /// queue for another healthy worker to pick up (failure isolation).
    pub fn fail_or_requeue(
        &mut self,
        item_id: &str,
        error: impl Into<String>,
    ) -> Result<WorkItemStatus, AgentError> {
        let err_str = error.into();
        let should_requeue = {
            let item = self
                .items
                .get_mut(item_id)
                .ok_or_else(|| AgentError::Swarm(format!("work item `{item_id}` not found")))?;
            item.error = Some(err_str);
            if item.attempts < item.max_attempts {
                item.status = WorkItemStatus::Pending;
                item.assigned_to = None;
                true
            } else {
                item.status = WorkItemStatus::Failed;
                false
            }
        };

        if should_requeue {
            self.push_global_prioritized(item_id.to_owned());
            Ok(WorkItemStatus::Pending)
        } else {
            Ok(WorkItemStatus::Failed)
        }
    }

    /// Drains all pending work from a quarantined/failed worker back into the global queue.
    pub fn drain_worker_to_global(&mut self, worker_id: &str) -> usize {
        let Some(q) = self.worker_queues.get_mut(worker_id) else {
            return 0;
        };
        let drained: Vec<String> = q.drain(..).collect();
        let count = drained.len();
        for id in drained {
            if let Some(item) = self.items.get_mut(&id) {
                item.status = WorkItemStatus::Pending;
                item.assigned_to = None;
            }
            self.push_global_prioritized(id);
        }
        count
    }

    #[must_use]
    pub fn get(&self, item_id: &str) -> Option<&WorkItem> {
        self.items.get(item_id)
    }

    #[must_use]
    pub fn list_items(&self) -> Vec<&WorkItem> {
        self.items.values().collect()
    }

    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.items
            .values()
            .filter(|i| i.status == WorkItemStatus::Pending)
            .count()
    }

    fn claim_item(&mut self, item_id: &str, worker_id: &str) -> Option<WorkItem> {
        let item = self.items.get_mut(item_id)?;
        item.status = WorkItemStatus::Claimed;
        item.assigned_to = Some(worker_id.to_owned());
        item.attempts += 1;
        Some(item.clone())
    }

    fn push_global_prioritized(&mut self, id: String) {
        let prio = self.items.get(&id).map_or(0, |i| i.priority);
        let pos = self
            .global_queue
            .iter()
            .position(|existing| self.items.get(existing).map_or(0, |i| i.priority) < prio)
            .unwrap_or(self.global_queue.len());
        self.global_queue.insert(pos, id);
    }
}

/// One proposer-vs-critic exchange in a debate session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebateRound {
    pub round: usize,
    pub proposer_argument: String,
    pub critic_argument: String,
}

/// Full outcome of a structured `Implementer` vs `Reviewer` + judge synthesis debate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebateOutcome {
    pub topic: String,
    pub proposer_id: String,
    pub critic_id: String,
    pub judge_id: String,
    pub rounds: Vec<DebateRound>,
    pub judge_synthesis: String,
}

/// Runs a multi-round debate (`proposer` vs `critic`) followed by `judge` synthesis over `backend`.
pub async fn run_debate(
    backend: Arc<dyn LlmBackend>,
    topic: &str,
    proposer: &SubAgentSpec,
    critic: &SubAgentSpec,
    judge: &SubAgentSpec,
    rounds: usize,
    model: &str,
) -> Result<DebateOutcome, AgentError> {
    let total_rounds = rounds.max(1);
    let mut history = Vec::with_capacity(total_rounds);
    let mut transcript = format!("Debate Topic:\n{topic}\n");

    for round in 1..=total_rounds {
        let prop_prompt = format!(
            "{transcript}\nRound {round}: Present your strongest technical proposal and address any prior critiques."
        );
        let proposer_argument =
            single_shot_llm(&backend, model, &proposer.system_prompt, &prop_prompt).await?;
        transcript.push_str(&format!(
            "\n[Round {round} - {}]:\n{proposer_argument}\n",
            proposer.name
        ));

        let crit_prompt = format!(
            "{transcript}\nRound {round}: Critically inspect the proposal for bugs, edge cases, security risks, or simpler alternatives."
        );
        let critic_argument =
            single_shot_llm(&backend, model, &critic.system_prompt, &crit_prompt).await?;
        transcript.push_str(&format!(
            "\n[Round {round} - {}]:\n{critic_argument}\n",
            critic.name
        ));

        history.push(DebateRound {
            round,
            proposer_argument,
            critic_argument,
        });
    }

    let judge_prompt = format!(
        "{transcript}\nAs Judge, synthesize the debate into a clear final decision, reconciling valid critiques with concrete next steps."
    );
    let judge_synthesis =
        single_shot_llm(&backend, model, &judge.system_prompt, &judge_prompt).await?;

    Ok(DebateOutcome {
        topic: topic.to_owned(),
        proposer_id: proposer.id.clone(),
        critic_id: critic.id.clone(),
        judge_id: judge.id.clone(),
        rounds: history,
        judge_synthesis,
    })
}

async fn single_shot_llm(
    backend: &Arc<dyn LlmBackend>,
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
) -> Result<String, AgentError> {
    let req = ChatCompletionRequest {
        model: model.to_owned(),
        messages: vec![
            ChatMessage::system(system_prompt),
            ChatMessage::user(user_prompt),
        ],
        tools: None,
        tool_choice: None,
        temperature: Some(0.2),
        top_p: None,
        max_tokens: Some(2048),
        stream: Some(true),
        stop: None,
        seed: None,
        kv_prefix_slot: None,
        enable_thinking: Some(false),
    };
    let mut stream = backend.stream_chat(req).await?;
    let mut acc = String::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if let Some(choice) = chunk.choices.first()
            && let Some(ref text) = choice.delta.content
        {
            acc.push_str(text);
        }
    }
    Ok(acc)
}

/// Single vote cast by a swarm agent during consensus aggregation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoteBallot {
    pub agent_id: String,
    pub choice: String,
    /// Confidence in `0.0..=1.0`.
    pub confidence: f32,
    pub rationale: String,
}

/// Aggregation rule for voting/consensus decisions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum ConsensusStrategy {
    /// Strict >50% of cast ballots.
    Majority,
    /// Sum of clamped confidences; winner must beat second place.
    WeightedConfidence,
    /// All voters must select the exact same choice.
    Unanimous,
    /// Winner must capture at least `min_share` (0.0..=1.0) of total weight.
    Threshold { min_share: f32 },
}

/// Outcome returned by `aggregate_votes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsensusResult {
    pub winner: Option<String>,
    pub tally: BTreeMap<String, f32>,
    pub reached: bool,
    pub total_votes: usize,
    pub ballots: Vec<VoteBallot>,
}

/// Aggregates agent ballots under the chosen `ConsensusStrategy`.
#[must_use]
pub fn aggregate_votes(ballots: &[VoteBallot], strategy: ConsensusStrategy) -> ConsensusResult {
    let mut tally: BTreeMap<String, f32> = BTreeMap::new();
    let mut total_weight = 0.0f32;

    for b in ballots {
        let w = match strategy {
            ConsensusStrategy::Majority | ConsensusStrategy::Unanimous => 1.0,
            ConsensusStrategy::WeightedConfidence | ConsensusStrategy::Threshold { .. } => {
                b.confidence.clamp(0.0, 1.0)
            }
        };
        *tally.entry(b.choice.clone()).or_insert(0.0) += w;
        total_weight += w;
    }

    let mut ranked: Vec<(String, f32)> = tally.iter().map(|(k, v)| (k.clone(), *v)).collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let (reached, winner) = if ballots.is_empty() || ranked.is_empty() || total_weight <= 0.0 {
        (false, None)
    } else {
        let (top_choice, top_score) = &ranked[0];
        let second_score = ranked.get(1).map_or(0.0, |(_, s)| *s);
        let is_tie = (top_score - second_score).abs() < 1e-6 && ranked.len() > 1;
        match strategy {
            ConsensusStrategy::Majority => {
                let ok = !is_tie && (*top_score > total_weight / 2.0);
                (ok, ok.then(|| top_choice.clone()))
            }
            ConsensusStrategy::WeightedConfidence => {
                let ok = !is_tie;
                (ok, ok.then(|| top_choice.clone()))
            }
            ConsensusStrategy::Unanimous => {
                let ok = ranked.len() == 1;
                (ok, ok.then(|| top_choice.clone()))
            }
            ConsensusStrategy::Threshold { min_share } => {
                let share = *top_score / total_weight;
                let ok = !is_tie && share >= min_share.clamp(0.0, 1.0);
                (ok, ok.then(|| top_choice.clone()))
            }
        }
    };

    ConsensusResult {
        winner,
        tally,
        reached,
        total_votes: ballots.len(),
        ballots: ballots.to_vec(),
    }
}

/// Per-agent health & liveness heartbeat snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentHeartbeat {
    pub agent_id: String,
    pub last_seen: DateTime<Utc>,
    pub current_task_id: Option<String>,
    pub healthy: bool,
    pub quarantined: bool,
    pub consecutive_failures: u32,
    pub last_error: Option<String>,
}

/// Shared swarm blackboard serialized to/from `SWARM_STATE.md`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SwarmBlackboard {
    pub swarm_id: String,
    pub goal: String,
    pub facts: BTreeMap<String, String>,
    pub decisions: Vec<String>,
    pub notes: Vec<String>,
    pub updated_at: DateTime<Utc>,
}

impl SwarmBlackboard {
    #[must_use]
    pub fn new(swarm_id: impl Into<String>, goal: impl Into<String>) -> Self {
        Self {
            swarm_id: swarm_id.into(),
            goal: goal.into(),
            facts: BTreeMap::new(),
            decisions: Vec::new(),
            notes: Vec::new(),
            updated_at: Utc::now(),
        }
    }

    pub fn set_fact(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.facts.insert(key.into(), value.into());
        self.updated_at = Utc::now();
    }

    pub fn add_decision(&mut self, decision: impl Into<String>) {
        self.decisions.push(decision.into());
        self.updated_at = Utc::now();
    }

    pub fn add_note(&mut self, note: impl Into<String>) {
        self.notes.push(note.into());
        self.updated_at = Utc::now();
    }

    /// Serializes the shared blackboard + live agent heartbeats + tasks into `SWARM_STATE.md`.
    #[must_use]
    pub fn to_swarm_state_md(
        &self,
        heartbeats: &BTreeMap<String, AgentHeartbeat>,
        work_items: &[&WorkItem],
    ) -> String {
        let mut md = format!(
            "# SWARM_STATE\n\n- **Swarm ID:** `{}`\n- **Goal:** {}\n- **Updated:** {}\n\n",
            self.swarm_id,
            self.goal,
            self.updated_at.to_rfc3339()
        );

        md.push_str("## Shared Facts\n");
        if self.facts.is_empty() {
            md.push_str("_None recorded._\n");
        } else {
            for (k, v) in &self.facts {
                md.push_str(&format!("- `{k}`: {v}\n"));
            }
        }

        md.push_str("\n## Decisions\n");
        if self.decisions.is_empty() {
            md.push_str("_None recorded._\n");
        } else {
            for d in &self.decisions {
                md.push_str(&format!("- {d}\n"));
            }
        }

        md.push_str("\n## Agents & Heartbeats\n");
        if heartbeats.is_empty() {
            md.push_str("_No agents registered._\n");
        } else {
            for hb in heartbeats.values() {
                let status = if hb.quarantined {
                    "quarantined"
                } else if hb.healthy {
                    "healthy"
                } else {
                    "unhealthy"
                };
                md.push_str(&format!(
                    "- `{}`: {} (last_seen={}, failures={}, task={})\n",
                    hb.agent_id,
                    status,
                    hb.last_seen.to_rfc3339(),
                    hb.consecutive_failures,
                    hb.current_task_id.as_deref().unwrap_or("idle")
                ));
            }
        }

        md.push_str("\n## Work Queue\n");
        if work_items.is_empty() {
            md.push_str("_No work items._\n");
        } else {
            for item in work_items {
                md.push_str(&format!(
                    "- [{}] `{}` (priority={}, depth={}, assigned={:?})\n",
                    work_status_label(item.status),
                    item.title,
                    item.priority,
                    item.depth,
                    item.assigned_to.as_deref().unwrap_or("unassigned")
                ));
            }
        }

        if !self.notes.is_empty() {
            md.push_str("\n## Notes\n");
            for n in &self.notes {
                md.push_str(&format!("- {n}\n"));
            }
        }

        md
    }

    /// Parses core fields (`swarm_id`, `goal`, `facts`, `decisions`, `notes`) back from `SWARM_STATE.md`.
    #[must_use]
    pub fn parse_swarm_state_md(raw: &str) -> Self {
        let mut bb = Self::default();
        let mut section = "";
        for line in raw.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("- **Swarm ID:** ") {
                bb.swarm_id = rest.trim_matches('`').to_owned();
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("- **Goal:** ") {
                bb.goal = rest.to_owned();
                continue;
            }
            if let Some(h) = trimmed.strip_prefix("## ") {
                section = h;
                continue;
            }
            if let Some(item) = trimmed.strip_prefix("- ") {
                match section {
                    "Shared Facts" => {
                        if let Some((k, v)) = item.split_once(": ") {
                            bb.facts
                                .insert(k.trim_matches('`').to_owned(), v.to_owned());
                        }
                    }
                    "Decisions" => bb.decisions.push(item.to_owned()),
                    "Notes" => bb.notes.push(item.to_owned()),
                    _ => {}
                }
            }
        }
        bb
    }
}

fn work_status_label(status: WorkItemStatus) -> &'static str {
    match status {
        WorkItemStatus::Pending => " ",
        WorkItemStatus::Claimed => "~",
        WorkItemStatus::Completed => "x",
        WorkItemStatus::Failed => "!",
    }
}

/// Serializable JSON checkpoint capturing the complete state of a `SwarmEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SwarmCheckpoint {
    pub version: u32,
    pub saved_at: DateTime<Utc>,
    pub topology: SwarmTopology,
    pub blackboard: SwarmBlackboard,
    pub queue: WorkStealingQueue,
    pub heartbeats: BTreeMap<String, AgentHeartbeat>,
    pub messages: Vec<SwarmMessage>,
    pub max_consecutive_failures: u32,
}

/// High-level swarm coordinator combining the 15-agent roster, topology depth limits,
/// work-stealing queue, typed message bus, blackboard (`SWARM_STATE.md`), heartbeats,
/// stall detection, failure isolation, and JSON checkpoint/resume.
#[derive(Debug, Clone)]
pub struct SwarmEngine {
    roster: SubAgentRoster,
    topology: SwarmTopology,
    blackboard: SwarmBlackboard,
    queue: WorkStealingQueue,
    bus: SwarmMessageBus,
    heartbeats: BTreeMap<String, AgentHeartbeat>,
    max_consecutive_failures: u32,
}

impl SwarmEngine {
    /// Creates a new `SwarmEngine` with all 15 built-in roles loaded.
    #[must_use]
    pub fn new(
        swarm_id: impl Into<String>,
        goal: impl Into<String>,
        topology: SwarmTopology,
    ) -> Self {
        Self {
            roster: SubAgentRoster::with_builtins(),
            topology,
            blackboard: SwarmBlackboard::new(swarm_id, goal),
            queue: WorkStealingQueue::new(),
            bus: SwarmMessageBus::new(),
            heartbeats: BTreeMap::new(),
            max_consecutive_failures: 3,
        }
    }

    #[must_use]
    pub fn with_roster(mut self, roster: SubAgentRoster) -> Self {
        self.roster = roster;
        self
    }

    #[must_use]
    pub fn roster(&self) -> &SubAgentRoster {
        &self.roster
    }

    pub fn roster_mut(&mut self) -> &mut SubAgentRoster {
        &mut self.roster
    }

    #[must_use]
    pub fn topology(&self) -> &SwarmTopology {
        &self.topology
    }

    #[must_use]
    pub fn blackboard(&self) -> &SwarmBlackboard {
        &self.blackboard
    }

    pub fn blackboard_mut(&mut self) -> &mut SwarmBlackboard {
        &mut self.blackboard
    }

    #[must_use]
    pub fn queue(&self) -> &WorkStealingQueue {
        &self.queue
    }

    pub fn queue_mut(&mut self) -> &mut WorkStealingQueue {
        &mut self.queue
    }

    #[must_use]
    pub fn bus(&self) -> &SwarmMessageBus {
        &self.bus
    }

    pub fn bus_mut(&mut self) -> &mut SwarmMessageBus {
        &mut self.bus
    }

    /// Registers an agent into the swarm's work-stealing pool and heartbeat table.
    pub fn register_agent(&mut self, agent_id: impl Into<String>, now: DateTime<Utc>) {
        let id = agent_id.into();
        self.queue.register_worker(id.clone());
        self.heartbeats.entry(id.clone()).or_insert(AgentHeartbeat {
            agent_id: id,
            last_seen: now,
            current_task_id: None,
            healthy: true,
            quarantined: false,
            consecutive_failures: 0,
            last_error: None,
        });
    }

    /// Enqueues a work item after enforcing the topology's `max_depth` guard.
    pub fn submit_work(&mut self, item: WorkItem) -> Result<String, AgentError> {
        let max_depth = self.topology.max_depth();
        if item.depth > max_depth {
            return Err(AgentError::Swarm(format!(
                "work item `{}` depth {} exceeds topology max_depth {max_depth}",
                item.title, item.depth
            )));
        }
        Ok(self.queue.enqueue(item))
    }

    /// Claims or steals work for `agent_id` (refusing if the agent is quarantined).
    pub fn claim_work(
        &mut self,
        agent_id: &str,
        now: DateTime<Utc>,
    ) -> Result<Option<WorkItem>, AgentError> {
        if let Some(hb) = self.heartbeats.get(agent_id)
            && hb.quarantined
        {
            return Err(AgentError::Swarm(format!(
                "agent `{agent_id}` is quarantined due to repeated failures"
            )));
        }
        let item = self.queue.pop_or_steal(agent_id);
        let task_id = item.as_ref().map(|i| i.id.clone());
        self.record_heartbeat(agent_id, task_id, now);
        Ok(item)
    }

    /// Updates an agent's heartbeat timestamp and active task.
    pub fn record_heartbeat(
        &mut self,
        agent_id: &str,
        current_task_id: Option<String>,
        now: DateTime<Utc>,
    ) {
        let entry = self
            .heartbeats
            .entry(agent_id.to_owned())
            .or_insert_with(|| AgentHeartbeat {
                agent_id: agent_id.to_owned(),
                last_seen: now,
                current_task_id: None,
                healthy: true,
                quarantined: false,
                consecutive_failures: 0,
                last_error: None,
            });
        entry.last_seen = now;
        entry.current_task_id = current_task_id;
        if !entry.quarantined {
            entry.healthy = true;
        }
    }

    /// Detects active agents whose last heartbeat is older than `stall_timeout_secs`.
    #[must_use]
    pub fn detect_stalled_agents(
        &self,
        now: DateTime<Utc>,
        stall_timeout_secs: i64,
    ) -> Vec<String> {
        self.heartbeats
            .values()
            .filter(|hb| {
                !hb.quarantined && (now - hb.last_seen).num_seconds() >= stall_timeout_secs
            })
            .map(|hb| hb.agent_id.clone())
            .collect()
    }

    /// Failure isolation: records an agent failure, requeues its failed work item for another
    /// worker to steal, and quarantines the agent once `consecutive_failures >= max_consecutive_failures`.
    pub fn record_agent_failure(
        &mut self,
        agent_id: &str,
        item_id: Option<&str>,
        error: impl Into<String>,
        now: DateTime<Utc>,
    ) -> Result<bool, AgentError> {
        let err_msg = error.into();
        let entry = self
            .heartbeats
            .entry(agent_id.to_owned())
            .or_insert_with(|| AgentHeartbeat {
                agent_id: agent_id.to_owned(),
                last_seen: now,
                current_task_id: None,
                healthy: true,
                quarantined: false,
                consecutive_failures: 0,
                last_error: None,
            });
        entry.consecutive_failures += 1;
        entry.healthy = false;
        entry.last_error = Some(err_msg.clone());
        entry.current_task_id = None;
        let quarantined = entry.consecutive_failures >= self.max_consecutive_failures;
        if quarantined {
            entry.quarantined = true;
            self.queue.drain_worker_to_global(agent_id);
        }

        if let Some(wid) = item_id {
            let _ = self.queue.fail_or_requeue(wid, err_msg.clone())?;
        }

        self.bus.publish(
            agent_id.to_owned(),
            None,
            SwarmMessageKind::Alert,
            "agent.failure",
            serde_json::json!({
                "agent_id": agent_id,
                "quarantined": quarantined,
                "error": err_msg,
            }),
        );

        Ok(quarantined)
    }

    #[must_use]
    pub fn heartbeats(&self) -> &BTreeMap<String, AgentHeartbeat> {
        &self.heartbeats
    }

    /// Renders the shared blackboard and swarm state to `SWARM_STATE.md` Markdown.
    #[must_use]
    pub fn render_swarm_state_md(&self) -> String {
        let items = self.queue.list_items();
        self.blackboard.to_swarm_state_md(&self.heartbeats, &items)
    }

    /// Writes `SWARM_STATE.md` to disk.
    pub fn write_swarm_state_md(&self, path: impl AsRef<Path>) -> Result<(), AgentError> {
        let md = self.render_swarm_state_md();
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, md)?;
        Ok(())
    }

    /// Serializes a full JSON checkpoint of the swarm state.
    pub fn checkpoint_json(&self) -> Result<String, AgentError> {
        let cp = SwarmCheckpoint {
            version: 1,
            saved_at: Utc::now(),
            topology: self.topology.clone(),
            blackboard: self.blackboard.clone(),
            queue: self.queue.clone(),
            heartbeats: self.heartbeats.clone(),
            messages: self.bus.all_messages().to_vec(),
            max_consecutive_failures: self.max_consecutive_failures,
        };
        Ok(serde_json::to_string_pretty(&cp)?)
    }

    /// Saves a JSON checkpoint file to disk.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<(), AgentError> {
        let json = self.checkpoint_json()?;
        if let Some(parent) = path.as_ref().parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, format!("{json}\n"))?;
        Ok(())
    }

    /// Restores a `SwarmEngine` from a JSON checkpoint string.
    pub fn resume_from_checkpoint_json(raw: &str) -> Result<Self, AgentError> {
        let cp: SwarmCheckpoint = serde_json::from_str(raw)?;
        let mut bus = SwarmMessageBus::new();
        let next_seq = cp.messages.iter().map(|m| m.seq).max().unwrap_or(0) + 1;
        bus.next_seq = next_seq;
        bus.log = cp.messages;

        Ok(Self {
            roster: SubAgentRoster::with_builtins(),
            topology: cp.topology,
            blackboard: cp.blackboard,
            queue: cp.queue,
            bus,
            heartbeats: cp.heartbeats,
            max_consecutive_failures: cp.max_consecutive_failures,
        })
    }

    /// Loads a `SwarmEngine` from a JSON checkpoint file on disk.
    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self, AgentError> {
        let raw = std::fs::read_to_string(path)?;
        Self::resume_from_checkpoint_json(&raw)
    }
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
