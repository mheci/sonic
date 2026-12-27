use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sonic_protocol::{
    ChatChunkChoice, ChatChunkDelta, ChatChunkStream, ChatCompletionChunk, ChatCompletionRequest,
    ChatRole, ContentPart, EngineClient, FinishReason, FunctionCall, ImageUrl, InputAudio,
    MessageContent, ProtocolError, ToolCall, ToolDefinition, UiCommand, UiCommandResult,
    UiDockArea,
};
use sonic_sandbox::{ApprovalDecision, ApprovalRequest, CommandRequest, SandboxRuntime};
use tokio::sync::{Mutex, RwLock, broadcast};
use uuid::Uuid;

use crate::context::{ContextBucket, ContextManager, TokenBudgetBreakdown};
use crate::error::AgentError;
use crate::mcp::{McpManager, McpToolApprovalPolicy};
use crate::memory::{MemoryLayer, MemoryStore, NewMemory};
use crate::skills::{SkillManager, SkillScope};
use crate::worktree::WorktreeManager;

/// Boxed future helper for async trait methods.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Async handler callback bridging `ui.*` agent tool calls to `sonic-ext` / `sonic-app`.
pub type UiCommandHandler =
    Arc<dyn Fn(UiCommand) -> BoxFuture<'static, Result<UiCommandResult, String>> + Send + Sync>;

/// Async approval gate callback for agent-level tool approvals (e.g. MCP `Ask` tools).
pub type AgentApprovalHandler =
    Arc<dyn Fn(ApprovalRequest) -> BoxFuture<'static, ApprovalDecision> + Send + Sync>;

/// Multimodal or file attachment passed into an agent turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentAttachment {
    ImageBase64 { media_type: String, data: String },
    ImagePath { path: String },
    AudioWavBase64 { data: String },
    AudioPath { path: String },
    FileContext { path: String, content: String },
}

/// Live events emitted during an `AgentSession` run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum AgentEvent {
    StepStarted {
        step: usize,
    },
    ThinkingDelta {
        text: String,
    },
    TextDelta {
        text: String,
    },
    ToolCallStarted {
        call_id: String,
        name: String,
        arguments: Value,
    },
    ToolCallCompleted {
        call_id: String,
        name: String,
        ok: bool,
        output: String,
    },
    ContextUpdated {
        breakdown: TokenBudgetBreakdown,
    },
    TurnCompleted {
        final_text: String,
        steps_used: usize,
    },
    Cancelled,
    Error {
        message: String,
    },
}

/// Cancellation token shared with an active `AgentSession`.
#[derive(Debug, Clone, Default)]
pub struct CancelHandle {
    flag: Arc<AtomicBool>,
}

impl CancelHandle {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }
}

/// Configuration for `AgentSession`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentConfig {
    pub model: String,
    pub system_prompt: String,
    pub max_steps: usize,
    pub temperature: f32,
    pub max_tokens: u32,
    pub max_context_tokens: usize,
    pub auto_compact_threshold_pct: f32,
    pub kv_prefix_slot: Option<String>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            model: "gemma-4-e4b".to_owned(),
            system_prompt: "You are Sonic, a high-speed local coding agent. Use tools cleanly and verify your work.".to_owned(),
            max_steps: 24,
            temperature: 0.2,
            max_tokens: 4096,
            max_context_tokens: 32_768,
            auto_compact_threshold_pct: 85.0,
            kv_prefix_slot: None,
        }
    }
}

/// Streaming LLM backend trait implemented for `EngineClient` and mockable in tests.
pub trait LlmBackend: Send + Sync {
    fn stream_chat(
        &self,
        request: ChatCompletionRequest,
    ) -> BoxFuture<'_, Result<ChatChunkStream, ProtocolError>>;
}

impl LlmBackend for EngineClient {
    fn stream_chat(
        &self,
        request: ChatCompletionRequest,
    ) -> BoxFuture<'_, Result<ChatChunkStream, ProtocolError>> {
        Box::pin(async move { self.chat_completions_stream(&request).await })
    }
}

/// Trait implemented by every tool in `ToolRegistry`.
pub trait AgentTool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters_schema(&self) -> Value;
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>>;

    fn definition(&self) -> ToolDefinition {
        ToolDefinition::function(self.name(), self.description(), self.parameters_schema())
    }
}

/// Registry uniting sandbox, memory, skill, worktree, MCP, and `ui.*` tools.
#[derive(Default)]
pub struct ToolRegistry {
    tools: HashMap<String, Arc<dyn AgentTool>>,
}

impl ToolRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<T: AgentTool + 'static>(&mut self, tool: T) {
        self.tools.insert(tool.name().to_owned(), Arc::new(tool));
    }

    pub fn register_arc(&mut self, tool: Arc<dyn AgentTool>) {
        self.tools.insert(tool.name().to_owned(), tool);
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<dyn AgentTool>> {
        self.tools.get(name).cloned()
    }

    #[must_use]
    pub fn list_definitions(&self) -> Vec<ToolDefinition> {
        let mut defs: Vec<ToolDefinition> = self.tools.values().map(|t| t.definition()).collect();
        defs.sort_by(|a, b| a.function.name.cmp(&b.function.name));
        defs
    }

    #[must_use]
    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tools.keys().cloned().collect();
        names.sort();
        names
    }

    /// Registers all built-in `sonic-sandbox` file, search, and shell tools.
    pub fn register_sandbox_tools(&mut self, sandbox: Arc<SandboxRuntime>) {
        self.register(FsReadTool(Arc::clone(&sandbox)));
        self.register(FsWriteTool(Arc::clone(&sandbox)));
        self.register(FsEditTool(Arc::clone(&sandbox)));
        self.register(FsDeleteTool(Arc::clone(&sandbox)));
        self.register(FsListDirTool(Arc::clone(&sandbox)));
        self.register(FsGlobTool(Arc::clone(&sandbox)));
        self.register(FsGrepTool(Arc::clone(&sandbox)));
        self.register(ShellRunTool(sandbox));
    }

    /// Registers Hermes layered memory tools (`memory.search`, `memory.add`, `memory.read_files`).
    pub fn register_memory_tools(&mut self, memory: Arc<MemoryStore>) {
        self.register(MemorySearchTool(Arc::clone(&memory)));
        self.register(MemoryAddTool(Arc::clone(&memory)));
        self.register(MemoryReadFilesTool(memory));
    }

    /// Registers `skills.*` discovery and loading tools.
    pub fn register_skill_tools(&mut self, skills: Arc<RwLock<SkillManager>>) {
        self.register(SkillsListTool(Arc::clone(&skills)));
        self.register(SkillsLoadTool(skills));
    }

    /// Registers `worktree.*` diff and commit tools.
    pub fn register_worktree_tools(
        &mut self,
        worktree: Arc<WorktreeManager>,
        active_worktree_path: PathBuf,
    ) {
        self.register(WorktreeListTool(Arc::clone(&worktree)));
        self.register(WorktreeDiffTool {
            manager: Arc::clone(&worktree),
            active_path: active_worktree_path.clone(),
        });
        self.register(WorktreeCommitTool {
            manager: worktree,
            active_path: active_worktree_path,
        });
    }

    /// Registers first-class `ui.*` agent control tools dispatched through `handler`.
    pub fn register_ui_tools(&mut self, handler: UiCommandHandler) {
        let specs = [
            (
                "ui.set_theme",
                "Switch the active Sonic UI theme by name.",
                json!({"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}),
            ),
            (
                "ui.create_theme",
                "Create or update a custom Sonic UI theme.",
                json!({"type":"object","properties":{"name":{"type":"string"},"definition":{"type":"object"}},"required":["name","definition"]}),
            ),
            (
                "ui.set_layout",
                "Patch the Sonic UI workspace layout configuration.",
                json!({"type":"object","properties":{"patch":{"type":"object"}},"required":["patch"]}),
            ),
            (
                "ui.navigate",
                "Navigate the Sonic UI to a route or view.",
                json!({"type":"object","properties":{"route":{"type":"string"},"params":{"type":"object"}},"required":["route"]}),
            ),
            (
                "ui.register_panel",
                "Register a declarative custom Rune UI panel.",
                json!({"type":"object","properties":{"panel_id":{"type":"string"},"title":{"type":"string"},"dock":{"type":"string"},"spec":{"type":"object"}},"required":["panel_id","title","spec"]}),
            ),
            (
                "ui.update_panel",
                "Update an existing declarative custom UI panel.",
                json!({"type":"object","properties":{"panel_id":{"type":"string"},"spec":{"type":"object"}},"required":["panel_id","spec"]}),
            ),
            (
                "ui.remove_panel",
                "Remove a custom UI panel by ID.",
                json!({"type":"object","properties":{"panel_id":{"type":"string"}},"required":["panel_id"]}),
            ),
            (
                "ui.inspect_tree",
                "Inspect the live Sonic UI element tree.",
                json!({"type":"object","properties":{"root_id":{"type":"string"}}}),
            ),
            (
                "ui.install_plugin",
                "Install a Sonic UI extension or WASM/Rhai plugin.",
                json!({"type":"object","properties":{"source":{"type":"string"},"enable":{"type":"boolean"}},"required":["source"]}),
            ),
            (
                "ui.toggle_plugin",
                "Enable or disable an installed Sonic UI plugin.",
                json!({"type":"object","properties":{"plugin_id":{"type":"string"},"enabled":{"type":"boolean"}},"required":["plugin_id","enabled"]}),
            ),
            (
                "ui.run_script",
                "Execute a sandboxed Rhai UI script.",
                json!({"type":"object","properties":{"script":{"type":"string"},"panel_id":{"type":"string"}},"required":["script"]}),
            ),
        ];

        for (name, desc, schema) in specs {
            self.register(UiBridgeTool {
                name: name.to_owned(),
                description: desc.to_owned(),
                schema,
                handler: Arc::clone(&handler),
            });
        }
    }

    /// Discovers tools from all healthy MCP servers in `mcp` and registers them as `mcp__<server>__<tool>`.
    pub async fn register_mcp_tools(
        &mut self,
        mcp: Arc<McpManager>,
        approval_handler: Option<AgentApprovalHandler>,
    ) -> usize {
        let discovered = mcp.list_all_tools().await;
        let count = discovered.len();
        for (server_name, info) in discovered {
            let full_name = format!("mcp__{server_name}__{}", info.name);
            self.register(McpBridgeTool {
                registered_name: full_name,
                server_name,
                tool_name: info.name,
                description: info
                    .description
                    .unwrap_or_else(|| "MCP remote tool".to_owned()),
                schema: info.input_schema,
                mcp: Arc::clone(&mcp),
                approval_handler: approval_handler.clone(),
            });
        }
        count
    }
}

/// Summary returned after an `AgentSession::run_turn` completes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTurnResult {
    pub session_id: String,
    pub final_text: String,
    pub steps_used: usize,
    pub tool_calls_executed: usize,
    pub breakdown: TokenBudgetBreakdown,
}

/// Full local coding agent loop uniting LLM streaming, tool calls, context management, memory, and skills.
pub struct AgentSession {
    pub session_id: String,
    config: AgentConfig,
    backend: Arc<dyn LlmBackend>,
    tools: Arc<RwLock<ToolRegistry>>,
    context: Arc<Mutex<ContextManager>>,
    memory: Option<Arc<MemoryStore>>,
    skills: Option<Arc<RwLock<SkillManager>>>,
    events_tx: broadcast::Sender<AgentEvent>,
    cancel: CancelHandle,
}

impl AgentSession {
    #[must_use]
    pub fn new(config: AgentConfig, backend: Arc<dyn LlmBackend>, tools: ToolRegistry) -> Self {
        let mut ctx = ContextManager::new(config.max_context_tokens);
        ctx.set_bucket_item(
            "system-core",
            "System Prompt",
            ContextBucket::System,
            config.system_prompt.clone(),
            true,
        );
        let (events_tx, _) = broadcast::channel(512);
        Self {
            session_id: Uuid::new_v4().to_string(),
            config,
            backend,
            tools: Arc::new(RwLock::new(tools)),
            context: Arc::new(Mutex::new(ctx)),
            memory: None,
            skills: None,
            events_tx,
            cancel: CancelHandle::new(),
        }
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
    pub fn cancel_handle(&self) -> CancelHandle {
        self.cancel.clone()
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<AgentEvent> {
        self.events_tx.subscribe()
    }

    #[must_use]
    pub fn context(&self) -> Arc<Mutex<ContextManager>> {
        Arc::clone(&self.context)
    }

    #[must_use]
    pub fn tools(&self) -> Arc<RwLock<ToolRegistry>> {
        Arc::clone(&self.tools)
    }

    /// Executes a full multi-step user turn (progressive skill/memory injection -> streaming LLM -> tool calls -> final response).
    pub async fn run_turn(
        &self,
        user_prompt: &str,
        attachments: &[AgentAttachment],
    ) -> Result<AgentTurnResult, AgentError> {
        self.cancel.reset();

        // 1. Progressive skill + hybrid memory context injection
        if let Some(ref skills_lock) = self.skills {
            let mgr = skills_lock.read().await;
            let index = mgr.index_prompt();
            let relevant = mgr.match_relevant_skills(user_prompt);
            let expanded = mgr.expanded_prompt(&relevant);
            let mut ctx = self.context.lock().await;
            if !index.is_empty() {
                ctx.set_bucket_item(
                    "skills-index",
                    "Available Skills",
                    ContextBucket::Skills,
                    index,
                    false,
                );
            }
            if !expanded.is_empty() {
                ctx.set_bucket_item(
                    "skills-active",
                    "Active Skill Instructions",
                    ContextBucket::Skills,
                    expanded,
                    true,
                );
            }
        }

        if let Some(ref mem) = self.memory {
            let _ = mem.record_episode(&self.session_id, "user", user_prompt, None);
            if let Ok(hits) = mem.hybrid_search(user_prompt, None, None, 5)
                && !hits.is_empty()
            {
                let rendered = hits
                    .iter()
                    .map(|h| format!("- [{}] {}", h.entry.title, h.entry.content))
                    .collect::<Vec<_>>()
                    .join("\n");
                let mut ctx = self.context.lock().await;
                ctx.set_bucket_item(
                    "memory-recalled",
                    "Recalled Memory",
                    ContextBucket::Memory,
                    rendered,
                    false,
                );
            }
        }

        // Attach text files directly into Files bucket and build multimodal user payload
        let mut user_parts: Vec<ContentPart> = vec![ContentPart::Text {
            text: user_prompt.to_owned(),
        }];
        for (idx, att) in attachments.iter().enumerate() {
            match att {
                AgentAttachment::ImageBase64 { media_type, data } => {
                    user_parts.push(ContentPart::ImageUrl {
                        image_url: ImageUrl {
                            url: format!("data:{media_type};base64,{data}"),
                            detail: Some("high".to_owned()),
                        },
                    });
                }
                AgentAttachment::ImagePath { path } => {
                    user_parts.push(ContentPart::ImagePath { path: path.clone() });
                }
                AgentAttachment::AudioWavBase64 { data } => {
                    user_parts.push(ContentPart::InputAudio {
                        input_audio: InputAudio {
                            data: data.clone(),
                            format: "wav".to_owned(),
                            path: None,
                        },
                    });
                }
                AgentAttachment::AudioPath { path } => {
                    user_parts.push(ContentPart::AudioPath { path: path.clone() });
                }
                AgentAttachment::FileContext { path, content } => {
                    let mut ctx = self.context.lock().await;
                    ctx.set_bucket_item(
                        format!("file-{idx}"),
                        format!("File: {path}"),
                        ContextBucket::Files,
                        content.clone(),
                        false,
                    );
                }
            }
        }

        {
            let mut ctx = self.context.lock().await;
            ctx.append_message(ChatRole::User, user_prompt, None, None);
            let tool_defs = self.tools.read().await.list_definitions();
            if let Ok(tools_json) = serde_json::to_string(&tool_defs) {
                ctx.set_bucket_item(
                    "tools-schema",
                    "Tool Definitions",
                    ContextBucket::Tools,
                    tools_json,
                    false,
                );
            }
            let _ = ctx.auto_compact_if_needed(self.config.auto_compact_threshold_pct, 6);
            let _ = self.events_tx.send(AgentEvent::ContextUpdated {
                breakdown: ctx.breakdown(),
            });
        }

        let mut total_tool_calls = 0usize;
        let mut final_text = String::new();
        let mut steps_used = 0usize;

        for step in 1..=self.config.max_steps {
            if self.cancel.is_cancelled() {
                let _ = self.events_tx.send(AgentEvent::Cancelled);
                return Err(AgentError::Cancelled);
            }
            steps_used = step;
            let _ = self.events_tx.send(AgentEvent::StepStarted { step });

            let mut messages = self.context.lock().await.build_chat_messages();
            // On step 1, if multimodal parts exist, replace the last user message content with Parts.
            if step == 1
                && user_parts.len() > 1
                && let Some(last) = messages.last_mut()
                && last.role == ChatRole::User
            {
                last.content = Some(MessageContent::Parts(user_parts.clone()));
            }

            let tool_defs = self.tools.read().await.list_definitions();
            let req = ChatCompletionRequest {
                model: self.config.model.clone(),
                messages,
                tools: if tool_defs.is_empty() {
                    None
                } else {
                    Some(tool_defs)
                },
                tool_choice: None,
                temperature: Some(self.config.temperature),
                top_p: None,
                max_tokens: Some(self.config.max_tokens),
                stream: Some(true),
                stop: None,
                seed: None,
                kv_prefix_slot: self.config.kv_prefix_slot.clone(),
                enable_thinking: Some(false),
            };

            let mut stream = self.backend.stream_chat(req).await?;
            let mut step_text = String::new();
            let mut assembled_calls: HashMap<usize, (String, String, String)> = HashMap::new();
            let mut cached_tokens: Option<u32> = None;

            while let Some(chunk_res) = stream.next().await {
                if self.cancel.is_cancelled() {
                    let _ = self.events_tx.send(AgentEvent::Cancelled);
                    return Err(AgentError::Cancelled);
                }
                let chunk = chunk_res?;
                if let Some(usage) = chunk.usage {
                    cached_tokens = Some(usage.cached_tokens);
                }
                for choice in chunk.choices {
                    if let Some(reason_text) = choice.delta.reasoning_content {
                        let _ = self
                            .events_tx
                            .send(AgentEvent::ThinkingDelta { text: reason_text });
                    }
                    if let Some(text) = choice.delta.content {
                        step_text.push_str(&text);
                        let _ = self.events_tx.send(AgentEvent::TextDelta { text });
                    }
                    if let Some(tc_deltas) = choice.delta.tool_calls {
                        for tcd in tc_deltas {
                            let entry = assembled_calls
                                .entry(tcd.index)
                                .or_insert_with(|| (String::new(), String::new(), String::new()));
                            if let Some(id) = tcd.id {
                                entry.0.push_str(&id);
                            }
                            if let Some(func) = tcd.function {
                                if let Some(name) = func.name {
                                    entry.1.push_str(&name);
                                }
                                if let Some(args) = func.arguments {
                                    entry.2.push_str(&args);
                                }
                            }
                        }
                    }
                }
            }

            if let Some(kv_toks) = cached_tokens {
                self.context
                    .lock()
                    .await
                    .set_kv_cached_tokens(kv_toks as usize);
            }

            if assembled_calls.is_empty() {
                final_text = step_text.clone();
                let breakdown = {
                    let mut ctx = self.context.lock().await;
                    ctx.append_message(ChatRole::Assistant, &step_text, None, None);
                    ctx.breakdown()
                };
                if let Some(ref mem) = self.memory {
                    let _ = mem.record_episode(&self.session_id, "assistant", &step_text, None);
                    let _ = mem.extract_memories_from_messages(
                        &self.session_id,
                        &[
                            ("user".to_owned(), user_prompt.to_owned()),
                            ("assistant".to_owned(), step_text),
                        ],
                    );
                }
                let _ = self.events_tx.send(AgentEvent::ContextUpdated {
                    breakdown: breakdown.clone(),
                });
                let _ = self.events_tx.send(AgentEvent::TurnCompleted {
                    final_text: final_text.clone(),
                    steps_used,
                });
                return Ok(AgentTurnResult {
                    session_id: self.session_id.clone(),
                    final_text,
                    steps_used,
                    tool_calls_executed: total_tool_calls,
                    breakdown,
                });
            }

            // Build sorted tool calls, record assistant tool-calling turn, and execute each tool.
            let mut indices: Vec<usize> = assembled_calls.keys().copied().collect();
            indices.sort_unstable();
            let tool_calls: Vec<ToolCall> = indices
                .into_iter()
                .filter_map(|idx| assembled_calls.remove(&idx))
                .map(|(id, name, arguments)| ToolCall {
                    id: if id.is_empty() {
                        format!("call_{}", Uuid::new_v4().simple())
                    } else {
                        id
                    },
                    call_type: "function".to_owned(),
                    function: FunctionCall { name, arguments },
                })
                .collect();

            {
                let mut ctx = self.context.lock().await;
                ctx.append_message(
                    ChatRole::Assistant,
                    &step_text,
                    Some(tool_calls.clone()),
                    None,
                );
            }

            for tc in tool_calls {
                if self.cancel.is_cancelled() {
                    let _ = self.events_tx.send(AgentEvent::Cancelled);
                    return Err(AgentError::Cancelled);
                }
                total_tool_calls += 1;
                let parsed_args: Value = serde_json::from_str(&tc.function.arguments)
                    .unwrap_or_else(|_| json!({ "raw": tc.function.arguments }));

                let _ = self.events_tx.send(AgentEvent::ToolCallStarted {
                    call_id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    arguments: parsed_args.clone(),
                });

                let tool_opt = self.tools.read().await.get(&tc.function.name);
                let (ok, output) = match tool_opt {
                    Some(tool) => match tool.execute(parsed_args).await {
                        Ok(res) => (true, res),
                        Err(err) => (false, format!("Error: {err}")),
                    },
                    None => (false, format!("Error: unknown tool `{}`", tc.function.name)),
                };

                let _ = self.events_tx.send(AgentEvent::ToolCallCompleted {
                    call_id: tc.id.clone(),
                    name: tc.function.name.clone(),
                    ok,
                    output: output.clone(),
                });

                let mut ctx = self.context.lock().await;
                ctx.append_message(ChatRole::Tool, output, None, Some(tc.id));
            }

            let breakdown = {
                let mut ctx = self.context.lock().await;
                let _ = ctx.auto_compact_if_needed(self.config.auto_compact_threshold_pct, 6);
                ctx.breakdown()
            };
            let _ = self
                .events_tx
                .send(AgentEvent::ContextUpdated { breakdown });
        }

        let breakdown = self.context.lock().await.breakdown();
        let _ = self.events_tx.send(AgentEvent::TurnCompleted {
            final_text: final_text.clone(),
            steps_used,
        });
        Ok(AgentTurnResult {
            session_id: self.session_id.clone(),
            final_text,
            steps_used,
            tool_calls_executed: total_tool_calls,
            breakdown,
        })
    }
}

/// Helper to construct a simple `ChatCompletionChunk` for tests or custom backends.
#[must_use]
pub fn make_text_chunk(
    model: &str,
    text: &str,
    finish: Option<FinishReason>,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        id: format!("chunk-{}", Uuid::new_v4().simple()),
        object: "chat.completion.chunk".to_owned(),
        created: chrono::Utc::now().timestamp(),
        model: model.to_owned(),
        choices: vec![ChatChunkChoice {
            index: 0,
            delta: ChatChunkDelta {
                role: Some(ChatRole::Assistant),
                content: Some(text.to_owned()),
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: finish,
        }],
        usage: None,
    }
}

// --- Built-in Sandbox Tool Implementations ---

struct FsReadTool(Arc<SandboxRuntime>);
impl AgentTool for FsReadTool {
    fn name(&self) -> &str {
        "fs.read_file"
    }
    fn description(&self) -> &str {
        "Read a file inside the sandbox workspace with optional 1-indexed line range."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "start_line": { "type": "integer" },
                "end_line": { "type": "integer" }
            },
            "required": ["path"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let path = required_str(&args, "path", self.name())?;
            let start = args
                .get("start_line")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let end = args
                .get("end_line")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let res = self.0.read_file(path, start, end)?;
            Ok(serde_json::to_string(&res)?)
        })
    }
}

struct FsWriteTool(Arc<SandboxRuntime>);
impl AgentTool for FsWriteTool {
    fn name(&self) -> &str {
        "fs.write_file"
    }
    fn description(&self) -> &str {
        "Atomically write content to a file inside the sandbox workspace."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "content": { "type": "string" },
                "create_dirs": { "type": "boolean" }
            },
            "required": ["path", "content"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let path = required_str(&args, "path", self.name())?;
            let content = required_str(&args, "content", self.name())?;
            let create_dirs = args
                .get("create_dirs")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let res = self.0.write_file(path, content, create_dirs).await?;
            Ok(serde_json::to_string(&res)?)
        })
    }
}

struct FsEditTool(Arc<SandboxRuntime>);
impl AgentTool for FsEditTool {
    fn name(&self) -> &str {
        "fs.edit_file"
    }
    fn description(&self) -> &str {
        "Apply an exact text replacement patch to a file and return a unified diff."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "old_text": { "type": "string" },
                "new_text": { "type": "string" },
                "replace_all": { "type": "boolean" }
            },
            "required": ["path", "old_text", "new_text"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let path = required_str(&args, "path", self.name())?;
            let old_text = required_str(&args, "old_text", self.name())?;
            let new_text = required_str(&args, "new_text", self.name())?;
            let replace_all = args
                .get("replace_all")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let res = self
                .0
                .edit_file(path, old_text, new_text, replace_all)
                .await?;
            Ok(serde_json::to_string(&res)?)
        })
    }
}

struct FsDeleteTool(Arc<SandboxRuntime>);
impl AgentTool for FsDeleteTool {
    fn name(&self) -> &str {
        "fs.delete_file"
    }
    fn description(&self) -> &str {
        "Delete a file inside the sandbox workspace."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let path = required_str(&args, "path", self.name())?;
            let deleted = self.0.delete_file(path).await?;
            Ok(json!({"deleted": deleted}).to_string())
        })
    }
}

struct FsListDirTool(Arc<SandboxRuntime>);
impl AgentTool for FsListDirTool {
    fn name(&self) -> &str {
        "fs.list_dir"
    }
    fn description(&self) -> &str {
        "List files and directories inside a sandbox path."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "max_depth": { "type": "integer" }
            }
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let path = args.get("path").and_then(Value::as_str).unwrap_or(".");
            let depth = args
                .get("max_depth")
                .and_then(Value::as_u64)
                .map(|v| v as usize);
            let entries = self.0.list_dir(path, depth)?;
            Ok(serde_json::to_string(&entries)?)
        })
    }
}

struct FsGlobTool(Arc<SandboxRuntime>);
impl AgentTool for FsGlobTool {
    fn name(&self) -> &str {
        "fs.glob_files"
    }
    fn description(&self) -> &str {
        "Find files matching a glob pattern inside the sandbox workspace."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "pattern": { "type": "string" },
                "max_results": { "type": "integer" }
            },
            "required": ["pattern"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let pattern = required_str(&args, "pattern", self.name())?;
            let max_results = args
                .get("max_results")
                .and_then(Value::as_u64)
                .unwrap_or(200) as usize;
            let paths = self.0.glob_files(pattern, None, max_results)?;
            Ok(serde_json::to_string(&paths)?)
        })
    }
}

struct FsGrepTool(Arc<SandboxRuntime>);
impl AgentTool for FsGrepTool {
    fn name(&self) -> &str {
        "fs.grep_search"
    }
    fn description(&self) -> &str {
        "Regex search across text files in the sandbox workspace."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" },
                "glob": { "type": "string" },
                "case_insensitive": { "type": "boolean" },
                "max_results": { "type": "integer" }
            },
            "required": ["query"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let query = required_str(&args, "query", self.name())?;
            let glob = args.get("glob").and_then(Value::as_str);
            let ci = args
                .get("case_insensitive")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let max_results = args
                .get("max_results")
                .and_then(Value::as_u64)
                .unwrap_or(100) as usize;
            let hits = self.0.grep_search(query, None, glob, ci, max_results)?;
            Ok(serde_json::to_string(&hits)?)
        })
    }
}

struct ShellRunTool(Arc<SandboxRuntime>);
impl AgentTool for ShellRunTool {
    fn name(&self) -> &str {
        "shell.run_command"
    }
    fn description(&self) -> &str {
        "Execute a command inside the OS-isolated Sonic sandbox."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string" },
                "cwd": { "type": "string" },
                "timeout_ms": { "type": "integer" }
            },
            "required": ["command"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let command = required_str(&args, "command", self.name())?;
            let mut req = CommandRequest::shell(command);
            req.cwd = args.get("cwd").and_then(Value::as_str).map(PathBuf::from);
            req.timeout_ms = args.get("timeout_ms").and_then(Value::as_u64);
            let out = self.0.run_command(&req).await?;
            Ok(serde_json::to_string(&out)?)
        })
    }
}

// --- Memory Tools ---

struct MemorySearchTool(Arc<MemoryStore>);
impl AgentTool for MemorySearchTool {
    fn name(&self) -> &str {
        "memory.search"
    }
    fn description(&self) -> &str {
        "Search persistent layered memory using hybrid FTS5 + vector recall."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string" },
                "limit": { "type": "integer" }
            },
            "required": ["query"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let query = required_str(&args, "query", self.name())?;
            let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
            let hits = self.0.hybrid_search(query, None, None, limit)?;
            Ok(serde_json::to_string(&hits)?)
        })
    }
}

struct MemoryAddTool(Arc<MemoryStore>);
impl AgentTool for MemoryAddTool {
    fn name(&self) -> &str {
        "memory.add"
    }
    fn description(&self) -> &str {
        "Store a durable fact or user preference in Sonic persistent memory."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "layer": { "type": "string", "enum": ["core", "user", "episodic", "semantic"] },
                "title": { "type": "string" },
                "content": { "type": "string" },
                "tags": { "type": "array", "items": { "type": "string" } },
                "pinned": { "type": "boolean" }
            },
            "required": ["title", "content"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let title = required_str(&args, "title", self.name())?.to_owned();
            let content = required_str(&args, "content", self.name())?.to_owned();
            let layer = match args
                .get("layer")
                .and_then(Value::as_str)
                .unwrap_or("semantic")
            {
                "core" => MemoryLayer::Core,
                "user" => MemoryLayer::User,
                "episodic" => MemoryLayer::Episodic,
                _ => MemoryLayer::Semantic,
            };
            let tags: Vec<String> = args
                .get("tags")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let pinned = args.get("pinned").and_then(Value::as_bool).unwrap_or(false);
            let entry = self.0.add_memory(NewMemory {
                layer,
                title,
                content,
                tags,
                pinned,
                importance: 0.75,
                source_session: None,
                embedding: None,
            })?;
            Ok(serde_json::to_string(&entry)?)
        })
    }
}

struct MemoryReadFilesTool(Arc<MemoryStore>);
impl AgentTool for MemoryReadFilesTool {
    fn name(&self) -> &str {
        "memory.read_files"
    }
    fn description(&self) -> &str {
        "Read MEMORY.md and USER.md layered markdown memory files."
    }
    fn parameters_schema(&self) -> Value {
        json!({ "type": "object", "properties": {} })
    }
    fn execute(&self, _args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let mem_md = self.0.read_memory_md()?;
            let user_md = self.0.read_user_md()?;
            Ok(json!({ "MEMORY.md": mem_md, "USER.md": user_md }).to_string())
        })
    }
}

// --- Skills Tools ---

struct SkillsListTool(Arc<RwLock<SkillManager>>);
impl AgentTool for SkillsListTool {
    fn name(&self) -> &str {
        "skills.list"
    }
    fn description(&self) -> &str {
        "List discovered SKILL.md entries with metadata and enabled/pinned status."
    }
    fn parameters_schema(&self) -> Value {
        json!({ "type": "object", "properties": {} })
    }
    fn execute(&self, _args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let mgr = self.0.read().await;
            let summary: Vec<Value> = mgr
                .list()
                .into_iter()
                .map(|s| {
                    json!({
                        "id": s.id,
                        "name": s.metadata.name,
                        "description": s.metadata.description,
                        "scope": s.scope,
                        "enabled": s.enabled,
                        "pinned": s.pinned
                    })
                })
                .collect();
            Ok(serde_json::to_string(&summary)?)
        })
    }
}

struct SkillsLoadTool(Arc<RwLock<SkillManager>>);
impl AgentTool for SkillsLoadTool {
    fn name(&self) -> &str {
        "skills.load"
    }
    fn description(&self) -> &str {
        "Load the full SKILL.md instructions for a skill by ID, or distill a new skill."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "id": { "type": "string" },
                "distill_name": { "type": "string" },
                "distill_description": { "type": "string" },
                "target_dir": { "type": "string" }
            }
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            if let Some(id) = args.get("id").and_then(Value::as_str) {
                let mgr = self.0.read().await;
                let skill = mgr
                    .get(id)
                    .ok_or_else(|| AgentError::Skill(format!("skill `{id}` not found")))?;
                return Ok(serde_json::to_string(skill)?);
            }
            if let Some(name) = args.get("distill_name").and_then(Value::as_str) {
                let desc = args
                    .get("distill_description")
                    .and_then(Value::as_str)
                    .unwrap_or("Distilled workflow skill");
                let dir = PathBuf::from(
                    args.get("target_dir")
                        .and_then(Value::as_str)
                        .unwrap_or(".sonic/skills"),
                );
                let mut mgr = self.0.write().await;
                let skill =
                    mgr.distill_session_to_skill(name, desc, &[], &dir, SkillScope::Workspace)?;
                return Ok(serde_json::to_string(&skill)?);
            }
            Err(AgentError::Skill(
                "provide `id` or `distill_name`".to_owned(),
            ))
        })
    }
}

// --- Worktree Tools ---

struct WorktreeListTool(Arc<WorktreeManager>);
impl AgentTool for WorktreeListTool {
    fn name(&self) -> &str {
        "worktree.list"
    }
    fn description(&self) -> &str {
        "List active git worktrees in the repository."
    }
    fn parameters_schema(&self) -> Value {
        json!({ "type": "object", "properties": {} })
    }
    fn execute(&self, _args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let list = self.0.list_worktrees()?;
            Ok(serde_json::to_string(&list)?)
        })
    }
}

struct WorktreeDiffTool {
    manager: Arc<WorktreeManager>,
    active_path: PathBuf,
}
impl AgentTool for WorktreeDiffTool {
    fn name(&self) -> &str {
        "worktree.diff"
    }
    fn description(&self) -> &str {
        "Compute structured per-file split diffs for the active worktree."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "base_ref": { "type": "string" } }
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let base = args.get("base_ref").and_then(Value::as_str);
            let diffs = self.manager.compute_diff(&self.active_path, base)?;
            Ok(serde_json::to_string(&diffs)?)
        })
    }
}

struct WorktreeCommitTool {
    manager: Arc<WorktreeManager>,
    active_path: PathBuf,
}
impl AgentTool for WorktreeCommitTool {
    fn name(&self) -> &str {
        "worktree.commit"
    }
    fn description(&self) -> &str {
        "Stage and commit changes inside the active git worktree."
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "message": { "type": "string" } },
            "required": ["message"]
        })
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let msg = required_str(&args, "message", self.name())?;
            let sha = self
                .manager
                .stage_and_commit(&self.active_path, None, msg)?;
            Ok(json!({ "commit": sha }).to_string())
        })
    }
}

// --- UI Control Bridge Tool ---

struct UiBridgeTool {
    name: String,
    description: String,
    schema: Value,
    handler: UiCommandHandler,
}

impl AgentTool for UiBridgeTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters_schema(&self) -> Value {
        self.schema.clone()
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            let cmd = parse_ui_tool_command(&self.name, &args)?;
            let result = (self.handler)(cmd)
                .await
                .map_err(|msg| AgentError::ToolExecution {
                    tool: self.name.clone(),
                    message: msg,
                })?;
            Ok(serde_json::to_string(&result)?)
        })
    }
}

fn parse_ui_tool_command(tool_name: &str, args: &Value) -> Result<UiCommand, AgentError> {
    let parse_dock = |v: Option<&str>| match v {
        Some("left") => UiDockArea::Left,
        Some("bottom") => UiDockArea::Bottom,
        Some("center") => UiDockArea::Center,
        Some("floating") => UiDockArea::Floating,
        _ => UiDockArea::Right,
    };

    match tool_name {
        "ui.set_theme" => Ok(UiCommand::SetTheme {
            name: required_str(args, "name", tool_name)?.to_owned(),
        }),
        "ui.create_theme" => Ok(UiCommand::CreateTheme {
            name: required_str(args, "name", tool_name)?.to_owned(),
            definition: args.get("definition").cloned().unwrap_or(json!({})),
        }),
        "ui.set_layout" => Ok(UiCommand::SetLayout {
            patch: args.get("patch").cloned().unwrap_or(json!({})),
        }),
        "ui.navigate" => Ok(UiCommand::Navigate {
            route: required_str(args, "route", tool_name)?.to_owned(),
            params: args.get("params").cloned(),
        }),
        "ui.register_panel" => Ok(UiCommand::RegisterPanel {
            panel_id: required_str(args, "panel_id", tool_name)?.to_owned(),
            title: required_str(args, "title", tool_name)?.to_owned(),
            dock: parse_dock(args.get("dock").and_then(Value::as_str)),
            spec: args.get("spec").cloned().unwrap_or(json!({})),
        }),
        "ui.update_panel" => Ok(UiCommand::UpdatePanel {
            panel_id: required_str(args, "panel_id", tool_name)?.to_owned(),
            spec: args.get("spec").cloned().unwrap_or(json!({})),
        }),
        "ui.remove_panel" => Ok(UiCommand::RemovePanel {
            panel_id: required_str(args, "panel_id", tool_name)?.to_owned(),
        }),
        "ui.inspect_tree" => Ok(UiCommand::InspectTree {
            root_id: args
                .get("root_id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
        }),
        "ui.install_plugin" => Ok(UiCommand::InstallPlugin {
            source: required_str(args, "source", tool_name)?.to_owned(),
            enable: args.get("enable").and_then(Value::as_bool).unwrap_or(true),
        }),
        "ui.toggle_plugin" => Ok(UiCommand::TogglePlugin {
            plugin_id: required_str(args, "plugin_id", tool_name)?.to_owned(),
            enabled: args.get("enabled").and_then(Value::as_bool).unwrap_or(true),
        }),
        "ui.run_script" => Ok(UiCommand::RunScript {
            script: required_str(args, "script", tool_name)?.to_owned(),
            panel_id: args
                .get("panel_id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned),
        }),
        other => Err(AgentError::ToolExecution {
            tool: other.to_owned(),
            message: "unsupported UI tool".to_owned(),
        }),
    }
}

// --- MCP Bridge Tool ---

struct McpBridgeTool {
    registered_name: String,
    server_name: String,
    tool_name: String,
    description: String,
    schema: Value,
    mcp: Arc<McpManager>,
    approval_handler: Option<AgentApprovalHandler>,
}

impl AgentTool for McpBridgeTool {
    fn name(&self) -> &str {
        &self.registered_name
    }
    fn description(&self) -> &str {
        &self.description
    }
    fn parameters_schema(&self) -> Value {
        self.schema.clone()
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<String, AgentError>> {
        Box::pin(async move {
            if let Some(client) = self.mcp.get(&self.server_name) {
                match client.tool_policy(&self.tool_name) {
                    McpToolApprovalPolicy::Deny => {
                        return Err(AgentError::Mcp(format!(
                            "MCP tool `{}` is denied by policy",
                            self.registered_name
                        )));
                    }
                    McpToolApprovalPolicy::Ask => {
                        let Some(ref cb) = self.approval_handler else {
                            return Err(AgentError::Mcp(format!(
                                "MCP tool `{}` requires approval but no handler configured",
                                self.registered_name
                            )));
                        };
                        let decision = cb(ApprovalRequest {
                            action: "mcp.call_tool".to_owned(),
                            target: self.registered_name.clone(),
                            reason: "MCP server tool policy is Ask".to_owned(),
                        })
                        .await;
                        if let ApprovalDecision::Deny(why) = decision {
                            return Err(AgentError::Mcp(format!("approval denied: {why}")));
                        }
                    }
                    McpToolApprovalPolicy::Inherit | McpToolApprovalPolicy::AlwaysAllow => {}
                }
            }
            let result = self
                .mcp
                .call_server_tool(&self.server_name, &self.tool_name, args)
                .await?;
            Ok(serde_json::to_string(&result)?)
        })
    }
}

fn required_str<'a>(args: &'a Value, field: &str, tool: &str) -> Result<&'a str, AgentError> {
    args.get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| AgentError::ToolExecution {
            tool: tool.to_owned(),
            message: format!("missing required string argument `{field}`"),
        })
}
