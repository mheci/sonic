//! Sonic agent runtime: git worktrees, Hermes layered memory, context manager, skills, MCP client, multi-agent & cron.

pub mod agent;
pub mod context;
pub mod error;
pub mod mcp;
pub mod memory;
pub mod orchestrator;
pub mod scheduler;
pub mod skills;
pub mod worktree;

pub use agent::{
    AgentApprovalHandler, AgentAttachment, AgentConfig, AgentEvent, AgentSession, AgentTool,
    AgentTurnResult, BoxFuture, CancelHandle, LlmBackend, ToolRegistry, UiCommandHandler,
    make_text_chunk,
};
pub use context::{
    BucketItem, CheckpointInfo, CompactionPreview, CompactionResult, ContextBucket, ContextManager,
    ContextNode, TokenBudgetBreakdown, estimate_tokens,
};
pub use error::AgentError;
pub use mcp::{
    DEFAULT_LOG_CAPACITY, JsonRpcError, JsonRpcNotification, JsonRpcRequest, JsonRpcResponse,
    MCP_PROTOCOL_VERSION, McpClient, McpInitializeResult, McpLogEntry, McpManager,
    McpPromptArgument, McpPromptInfo, McpResourceInfo, McpServerConfig, McpServerHealth,
    McpToolApprovalPolicy, McpToolInfo, McpTransportConfig, parse_sse_jsonrpc_response,
};
pub use memory::{EpisodeLog, MemoryEntry, MemoryLayer, MemorySearchHit, MemoryStore, NewMemory};
pub use orchestrator::{
    AgentThreadSpec, OrchestratorEvent, ParallelOrchestrator, ThreadState, ThreadStatus,
    compute_kv_prefix_slot,
};
pub use scheduler::{
    CronScheduler, JobExecutor, JobRunRecord, JobRunStatus, NewScheduledJob, ScheduledJob,
    SchedulerHandle,
};
pub use skills::{
    Skill, SkillManager, SkillMetadata, SkillScope, parse_skill_md, serialize_skill_md,
};
pub use worktree::{
    DiffHunk, DiffLine, DiffLineKind, FileChangeKind, FileDiff, MergeReport, SplitDiffRow,
    WorktreeInfo, WorktreeManager, build_split_rows, parse_unified_git_diff,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{Value, json};
    use sonic_protocol::{
        ChatChunkChoice, ChatChunkDelta, ChatChunkStream, ChatCompletionChunk,
        ChatCompletionRequest, ChatRole, FinishReason, FunctionCallDelta, ProtocolError,
        ToolCallDelta, UiCommandResult,
    };
    use sonic_sandbox::{ApprovalMode, SandboxRuntime};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::RwLock;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sonic_agent_test_{}_{}",
            label,
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn init_temp_git_repo(label: &str) -> PathBuf {
        let dir = temp_dir(label);
        let run = |args: &[&str]| {
            let status = Command::new("git")
                .current_dir(&dir)
                .args(args)
                .status()
                .expect("run git");
            assert!(status.success(), "git {args:?} failed");
        };
        run(&["init", "-b", "main"]);
        run(&["config", "user.email", "sonic@test.local"]);
        run(&["config", "user.name", "Sonic Test"]);
        std::fs::write(dir.join("README.md"), "# Sonic Test\nline two\n").expect("write readme");
        run(&["add", "-A"]);
        run(&["commit", "-m", "initial commit"]);
        dir
    }

    #[test]
    fn worktree_lifecycle_split_diff_commit_merge_cleanup() {
        let repo = init_temp_git_repo("wt");
        let mgr = WorktreeManager::new(&repo).expect("worktree mgr");

        let wt = mgr
            .create_worktree("fix parser", Some("main"))
            .expect("create worktree");
        assert!(wt.path.exists());
        assert!(wt.branch.starts_with("sonic/fix-parser-"));

        let listed = mgr.list_worktrees().expect("list worktrees");
        assert!(listed.len() >= 2);

        std::fs::write(wt.path.join("README.md"), "# Sonic Test\nline UPDATED\n")
            .expect("modify tracked file");
        std::fs::write(
            wt.path.join("new_mod.rs"),
            "pub fn answer() -> u32 { 42 }\n",
        )
        .expect("create untracked file");

        let diffs = mgr
            .compute_diff(&wt.path, Some("main"))
            .expect("compute diff");
        assert_eq!(diffs.len(), 2);
        let readme_diff = diffs
            .iter()
            .find(|d| d.new_path == "README.md")
            .expect("README diff");
        assert_eq!(readme_diff.additions, 1);
        assert_eq!(readme_diff.deletions, 1);
        assert!(!readme_diff.hunks[0].split_rows.is_empty());

        let sha = mgr
            .stage_and_commit(&wt.path, None, "feat: add new_mod and update readme")
            .expect("commit");
        assert!(!sha.is_empty());

        let report = mgr
            .merge_into_target(&wt.path, &wt.branch, "main", false)
            .expect("merge back");
        assert_eq!(report.target_branch, "main");
        assert!(repo.join("new_mod.rs").exists());

        mgr.remove_worktree(&wt.path, Some(&wt.branch), true)
            .expect("cleanup worktree");
        assert!(!wt.path.exists());

        let _ = std::fs::remove_dir_all(&repo);
    }

    #[test]
    fn memory_fts5_vector_hybrid_markdown_and_extraction() {
        let dir = temp_dir("mem");
        let store = MemoryStore::open(&dir).expect("open memory store");

        let m1 = store
            .add_memory(NewMemory {
                layer: MemoryLayer::Core,
                title: "CUDA FlashDecoding".to_owned(),
                content: "Gemma 4 uses 18 shared KV layers and SWA window 512 on sm_89.".to_owned(),
                tags: vec!["cuda".to_owned(), "gemma4".to_owned()],
                pinned: true,
                importance: 0.9,
                source_session: Some("sess-1".to_owned()),
                embedding: Some(vec![1.0, 0.0, 0.0]),
            })
            .expect("add m1");
        let _m2 = store
            .add_memory(NewMemory {
                layer: MemoryLayer::User,
                title: "Rust Style".to_owned(),
                content: "Zero allow attributes and strict clippy warnings.".to_owned(),
                tags: vec!["rust".to_owned()],
                pinned: true,
                importance: 0.8,
                source_session: None,
                embedding: Some(vec![0.0, 1.0, 0.0]),
            })
            .expect("add m2");

        let mem_md = store.read_memory_md().expect("read MEMORY.md");
        assert!(mem_md.contains("CUDA FlashDecoding"));
        let user_md = store.read_user_md().expect("read USER.md");
        assert!(user_md.contains("Rust Style"));

        let hits = store
            .hybrid_search("shared KV layers gemma", Some(&[0.99, 0.01, 0.0]), None, 5)
            .expect("hybrid search");
        assert!(!hits.is_empty());
        assert_eq!(hits[0].entry.id, m1.id);
        assert!(hits[0].fts_score > 0.0);
        assert!(hits[0].vector_score > 0.9);

        let updated = store
            .update_memory(
                &m1.id,
                None,
                Some("Updated KV cache detail".to_owned()),
                None,
                None,
                None,
            )
            .expect("update memory");
        assert_eq!(updated.content, "Updated KV cache detail");

        let extracted = store
            .extract_memories_from_messages(
                "sess-2",
                &[(
                    "user".to_owned(),
                    "I prefer bun over npm for every TypeScript project. Remember that sonic-server runs on port 11435."
                        .to_owned(),
                )],
            )
            .expect("auto extract");
        assert_eq!(extracted.len(), 2);

        let ep = store
            .record_episode("sess-2", "user", "hello sonic", None)
            .expect("record episode");
        let eps = store.list_episodes("sess-2", 10).expect("list episodes");
        assert_eq!(eps.len(), 1);
        assert_eq!(eps[0].id, ep.id);

        assert!(store.delete_memory(&m1.id).expect("delete"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn context_manager_buckets_branching_checkpoints_and_compaction() {
        let mut ctx = ContextManager::new(2000);
        ctx.set_bucket_item(
            "sys",
            "System",
            ContextBucket::System,
            "You are Sonic.",
            true,
        );
        ctx.set_bucket_item(
            "rules",
            "Rules",
            ContextBucket::Rules,
            "Never silence lints.",
            true,
        );
        ctx.set_kv_cached_tokens(12);

        let n1 = ctx.append_message(ChatRole::User, "First prompt", None, None);
        ctx.pin_node(&n1, true).expect("pin n1");
        let n2 = ctx.append_message(ChatRole::Assistant, "First reply with details", None, None);
        let cp = ctx
            .create_checkpoint("after-first-turn", Some(&n2))
            .expect("checkpoint");
        assert_eq!(cp.node_id, n2);

        let _n3 = ctx.append_message(ChatRole::User, "Main branch follow-up", None, None);
        let _n4 = ctx.append_message(ChatRole::Assistant, "Main branch answer", None, None);

        // Fork an alternate branch from checkpoint `n2`
        ctx.fork_branch("experiment", Some(&n2)).expect("fork");
        let _e1 = ctx.append_message(ChatRole::User, "Experiment prompt", None, None);
        assert_eq!(ctx.active_lineage().len(), 3);
        assert_eq!(ctx.list_branches(), vec!["experiment", "main"]);

        // Switch back to main and test compaction preserving pinned + recent
        ctx.switch_branch("main").expect("switch main");
        assert_eq!(ctx.active_lineage().len(), 4);

        let preview = ctx.preview_compaction(1);
        assert_eq!(preview.preserved_pinned_count, 1);
        assert_eq!(preview.candidate_node_ids.len(), 2);

        let compacted = ctx.apply_compaction(None, 1);
        assert_eq!(compacted.compacted_count, 2);

        let bd = ctx.breakdown();
        assert!(bd.system > 0);
        assert!(bd.rules > 0);
        assert!(bd.memory > 0);
        assert_eq!(bd.kv_cached, 12);

        // Rewind to checkpoint
        ctx.rewind_to(&n2).expect("rewind");
        assert_eq!(ctx.active_head_id(), Some(n2.as_str()));
        assert_eq!(ctx.list_checkpoints().len(), 1);
    }

    #[test]
    fn skills_discovery_progressive_disclosure_and_distillation() {
        let ws = temp_dir("skills");
        let preset_dir = ws.join("presets").join("skills").join("cuda-tuning");
        std::fs::create_dir_all(&preset_dir).expect("create preset dir");
        std::fs::write(
            preset_dir.join("SKILL.md"),
            "---\nname: cuda-tuning\ndescription: Tune sm_89 kernels\ntags:\n  - cuda\ntriggers:\n  - flashdecoding\n---\n\nAlways benchmark pp512 and tg128.\n",
        )
        .expect("write skill");

        let mut mgr = SkillManager::with_default_roots(&ws, None);
        let count = mgr.discover().expect("discover");
        assert_eq!(count, 1);
        assert!(mgr.index_prompt().contains("cuda-tuning"));

        let matched = mgr.match_relevant_skills("Please optimize flashdecoding");
        assert_eq!(matched, vec!["cuda-tuning"]);
        assert!(mgr.expanded_prompt(&matched).contains("pp512"));

        mgr.toggle_skill("cuda-tuning", false).expect("disable");
        assert!(mgr.index_prompt().is_empty());

        let distilled = mgr
            .distill_session_to_skill(
                "rust-release-check",
                "Verify Rust workspace before commit",
                &[
                    ("user".to_owned(), "Run strict checks".to_owned()),
                    (
                        "assistant".to_owned(),
                        "Always verify formatting and clippy.\ncargo fmt --check\ncargo test\nNever use allow attributes."
                            .to_owned(),
                    ),
                ],
                &ws.join(".sonic").join("skills"),
                SkillScope::Workspace,
            )
            .expect("distill");
        assert!(distilled.source_path.exists());
        assert!(distilled.body.contains("cargo fmt --check"));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn mcp_streamable_http_sse_client_handshake_and_tools() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind tcp");
        let addr = listener.local_addr().expect("local addr");

        let server_task = tokio::spawn(async move {
            for _ in 0..4 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.expect("read req");
                let raw = String::from_utf8_lossy(&buf[..n]);
                let body = raw.split("\r\n\r\n").nth(1).unwrap_or("");
                let req: Value = serde_json::from_str(body).unwrap_or(json!({}));
                let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                let id = req.get("id").cloned();

                let (content_type, resp_body) = match method {
                    "initialize" => (
                        "application/json",
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "protocolVersion": MCP_PROTOCOL_VERSION,
                                "capabilities": { "tools": {} },
                                "serverInfo": { "name": "mock-mcp", "version": "1.0" }
                            }
                        })
                        .to_string(),
                    ),
                    "notifications/initialized" => ("application/json", "{}".to_owned()),
                    "tools/list" => (
                        "text/event-stream",
                        format!(
                            "event: message\ndata: {}\n\n",
                            json!({
                                "jsonrpc": "2.0",
                                "id": id,
                                "result": {
                                    "tools": [{
                                        "name": "ping_tool",
                                        "description": "Echo pong",
                                        "inputSchema": {"type": "object"}
                                    }]
                                }
                            })
                        ),
                    ),
                    "tools/call" => (
                        "application/json",
                        json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": { "content": [{ "type": "text", "text": "pong!" }] }
                        })
                        .to_string(),
                    ),
                    _ => ("application/json", "{}".to_owned()),
                };

                let http_resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nMcp-Session-Id: sess-42\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                    resp_body.len()
                );
                sock.write_all(http_resp.as_bytes())
                    .await
                    .expect("write resp");
            }
        });

        let mut mgr = McpManager::new();
        let client = mgr.register_server(McpServerConfig {
            name: "local-http".to_owned(),
            transport: McpTransportConfig::StreamableHttp {
                url: format!("http://{addr}/mcp"),
                headers: std::collections::HashMap::new(),
            },
            enabled: true,
            default_tool_policy: McpToolApprovalPolicy::AlwaysAllow,
            tool_policies: std::collections::HashMap::new(),
        });

        let init = client.connect_and_initialize().await.expect("init");
        assert_eq!(init.protocol_version, MCP_PROTOCOL_VERSION);
        assert_eq!(client.health().await, McpServerHealth::Healthy);

        let tools = client.list_tools().await.expect("list tools via SSE");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "ping_tool");

        let out = mgr
            .call_server_tool("local-http", "ping_tool", json!({}))
            .await
            .expect("call tool");
        assert_eq!(out["content"][0]["text"], "pong!");

        let _ = server_task.await;
    }

    struct MockScriptedBackend {
        calls: AtomicUsize,
    }

    impl LlmBackend for MockScriptedBackend {
        fn stream_chat(
            &self,
            request: ChatCompletionRequest,
        ) -> BoxFuture<'_, Result<ChatChunkStream, ProtocolError>> {
            let step = self.calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                let chunks = if step == 0 {
                    vec![Ok(ChatCompletionChunk {
                        id: "c1".to_owned(),
                        object: "chat.completion.chunk".to_owned(),
                        created: 0,
                        model: request.model,
                        choices: vec![ChatChunkChoice {
                            index: 0,
                            delta: ChatChunkDelta {
                                role: Some(ChatRole::Assistant),
                                content: None,
                                reasoning_content: None,
                                tool_calls: Some(vec![
                                    ToolCallDelta {
                                        index: 0,
                                        id: Some("tc_write".to_owned()),
                                        call_type: Some("function".to_owned()),
                                        function: Some(FunctionCallDelta {
                                            name: Some("fs.write_file".to_owned()),
                                            arguments: Some(
                                                r#"{"path":"hello.txt","content":"from agent"}"#
                                                    .to_owned(),
                                            ),
                                        }),
                                    },
                                    ToolCallDelta {
                                        index: 1,
                                        id: Some("tc_ui".to_owned()),
                                        call_type: Some("function".to_owned()),
                                        function: Some(FunctionCallDelta {
                                            name: Some("ui.set_theme".to_owned()),
                                            arguments: Some(
                                                r#"{"name":"phosphor-amber"}"#.to_owned(),
                                            ),
                                        }),
                                    },
                                ]),
                            },
                            finish_reason: Some(FinishReason::ToolCalls),
                        }],
                        usage: None,
                    })]
                } else {
                    vec![Ok(make_text_chunk(
                        &request.model,
                        "Wrote hello.txt and switched theme to phosphor-amber.",
                        Some(FinishReason::Stop),
                    ))]
                };
                let stream: ChatChunkStream = Box::pin(futures::stream::iter(chunks));
                Ok(stream)
            })
        }
    }

    #[tokio::test]
    async fn agent_loop_executes_sandbox_and_ui_tools() {
        let ws = temp_dir("agent");
        let sandbox =
            Arc::new(SandboxRuntime::for_workspace(&ws, ApprovalMode::FullAuto).expect("sandbox"));
        let memory = Arc::new(MemoryStore::open(ws.join(".sonic_mem")).expect("memory"));
        let skills = Arc::new(RwLock::new(SkillManager::with_default_roots(&ws, None)));

        let ui_commands = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let ui_commands_clone = Arc::clone(&ui_commands);
        let ui_handler: UiCommandHandler = Arc::new(move |cmd| {
            let log = Arc::clone(&ui_commands_clone);
            Box::pin(async move {
                log.lock().await.push(cmd);
                Ok(UiCommandResult::success(json!({ "applied": true })))
            })
        });

        let mut registry = ToolRegistry::new();
        registry.register_sandbox_tools(sandbox);
        registry.register_memory_tools(Arc::clone(&memory));
        registry.register_skill_tools(Arc::clone(&skills));
        registry.register_ui_tools(ui_handler);

        let backend = Arc::new(MockScriptedBackend {
            calls: AtomicUsize::new(0),
        });
        let session = AgentSession::new(AgentConfig::default(), backend, registry)
            .with_memory(memory)
            .with_skills(skills);

        let result = session
            .run_turn("Create hello.txt and switch theme", &[])
            .await
            .expect("agent turn");

        assert_eq!(result.steps_used, 2);
        assert_eq!(result.tool_calls_executed, 2);
        assert!(result.final_text.contains("phosphor-amber"));
        assert_eq!(
            std::fs::read_to_string(ws.join("hello.txt")).expect("read written file"),
            "from agent"
        );
        assert_eq!(ui_commands.lock().await.len(), 1);

        let _ = std::fs::remove_dir_all(&ws);
    }

    struct EchoBackend;
    impl LlmBackend for EchoBackend {
        fn stream_chat(
            &self,
            request: ChatCompletionRequest,
        ) -> BoxFuture<'_, Result<ChatChunkStream, ProtocolError>> {
            Box::pin(async move {
                let slot = request.kv_prefix_slot.unwrap_or_default();
                let chunk = make_text_chunk(
                    &request.model,
                    &format!("done using slot {slot}"),
                    Some(FinishReason::Stop),
                );
                let stream: ChatChunkStream = Box::pin(futures::stream::iter(vec![Ok(chunk)]));
                Ok(stream)
            })
        }
    }

    #[tokio::test]
    async fn parallel_orchestrator_runs_multiple_worktrees_with_shared_kv_prefix() {
        let repo = init_temp_git_repo("orch");
        let wt_mgr = Arc::new(WorktreeManager::new(&repo).expect("wt mgr"));
        let orch = ParallelOrchestrator::new(
            Arc::clone(&wt_mgr),
            Arc::new(EchoBackend),
            "Shared Sonic System Prompt v1",
        );
        let shared_slot = orch.shared_kv_slot().to_owned();

        let results = orch
            .run_parallel(vec![
                AgentThreadSpec {
                    id: None,
                    name: "worker-alpha".to_owned(),
                    prompt: "Task alpha".to_owned(),
                    base_branch: Some("main".to_owned()),
                    model: "gemma-4-e4b".to_owned(),
                    attachments: Vec::new(),
                    approval_mode: ApprovalMode::FullAuto,
                },
                AgentThreadSpec {
                    id: None,
                    name: "worker-beta".to_owned(),
                    prompt: "Task beta".to_owned(),
                    base_branch: Some("main".to_owned()),
                    model: "gemma-4-e4b".to_owned(),
                    attachments: Vec::new(),
                    approval_mode: ApprovalMode::FullAuto,
                },
            ])
            .await;

        assert_eq!(results.len(), 2);
        for res in results {
            let status = res.expect("thread ok");
            assert_eq!(status.state, ThreadState::Completed);
            assert_eq!(status.kv_prefix_slot, shared_slot);
            assert!(
                status
                    .final_text
                    .as_deref()
                    .unwrap_or("")
                    .contains(&shared_slot)
            );
            if let Some(wt) = status.worktree {
                wt_mgr
                    .remove_worktree(&wt.path, Some(&wt.branch), true)
                    .expect("cleanup wt");
            }
        }

        let _ = std::fs::remove_dir_all(&repo);
    }

    struct CountingExecutor(AtomicUsize);
    impl JobExecutor for CountingExecutor {
        fn execute(&self, job: &ScheduledJob) -> BoxFuture<'_, Result<String, String>> {
            let n = self.0.fetch_add(1, Ordering::SeqCst) + 1;
            let name = job.name.clone();
            Box::pin(async move { Ok(format!("ran {name} #{n}")) })
        }
    }

    #[tokio::test]
    async fn cron_scheduler_persists_pauses_resumes_and_runs_now() {
        let dir = temp_dir("cron");
        let db = dir.join("scheduler.db");
        let exec = Arc::new(CountingExecutor(AtomicUsize::new(0)));
        let sched = CronScheduler::open(&db, exec).expect("open scheduler");

        // Supports standard 5-field POSIX cron expression
        let job = sched
            .add_job(NewScheduledJob {
                name: "daily-summary".to_owned(),
                cron_expr: "*/5 * * * *".to_owned(),
                prompt: "Summarize repo changes".to_owned(),
                skill_id: Some("code-review".to_owned()),
                workspace_path: None,
                paused: false,
            })
            .expect("add job");
        assert!(job.next_run_at.is_some());

        let paused = sched.pause_job(&job.id).expect("pause");
        assert!(paused.paused);
        assert!(paused.next_run_at.is_none());

        let resumed = sched.resume_job(&job.id).expect("resume");
        assert!(!resumed.paused);
        assert!(resumed.next_run_at.is_some());

        let run = sched.run_now(&job.id).await.expect("run now");
        assert_eq!(run.status, JobRunStatus::Success);
        assert_eq!(run.output, "ran daily-summary #1");

        let history = sched.list_runs(&job.id, 10).expect("list runs");
        assert_eq!(history.len(), 1);

        let handle = sched.start_background_loop(std::time::Duration::from_millis(50));
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        handle.stop().await;

        assert!(sched.delete_job(&job.id).expect("delete job"));
        assert!(sched.list_jobs().expect("list jobs").is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
