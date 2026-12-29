//! Agent Client Protocol (ACP) JSON-RPC 2.0 server over stdio.
//!
//! Exposes Sonic's local loopback inference engine (`127.0.0.1:11435`) and local coding
//! tool catalog to ACP-compatible editors and orchestrators via newline-delimited
//! JSON-RPC 2.0 messages on stdin/stdout:
//! - `initialize`
//! - `session/new`
//! - `session/prompt` (with streaming `session/update` notifications)
//! - `session/cancel`
//! - `tools/list`
//! - `shutdown` / `exit`

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sonic_agent::{SONIC_LOCAL_BASE_URL, is_loopback_http_url};
use sonic_protocol::{ChatCompletionRequest, ChatMessage, EngineClient, EngineClientConfig};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, mpsc};

use crate::CliError;

/// ACP protocol revision advertised during `initialize`.
pub const ACP_PROTOCOL_VERSION: &str = "2025-03-26";

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;
const ACP_ERR_UNKNOWN_SESSION: i64 = -32001;
const ACP_ERR_ENGINE_UNAVAILABLE: i64 = -32002;

/// Configuration for the stdio ACP server.
#[derive(Debug, Clone)]
pub struct AcpConfig {
    pub workspace: PathBuf,
    pub home_dir: Option<PathBuf>,
    pub server_url: String,
    pub default_model: String,
}

impl AcpConfig {
    #[must_use]
    pub fn new(workspace: PathBuf, home_dir: Option<PathBuf>) -> Self {
        Self {
            workspace,
            home_dir,
            server_url: SONIC_LOCAL_BASE_URL.to_owned(),
            default_model: "gemma-4-e4b".to_owned(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct JsonRpcIncoming {
    jsonrpc: Option<String>,
    #[serde(default)]
    id: Option<Value>,
    method: Option<String>,
    #[serde(default)]
    params: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcSuccess {
    jsonrpc: &'static str,
    id: Value,
    result: Value,
}

#[derive(Debug, Serialize)]
struct JsonRpcFailure {
    jsonrpc: &'static str,
    id: Value,
    error: JsonRpcErrorObj,
}

#[derive(Debug, Serialize)]
struct JsonRpcErrorObj {
    code: i64,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

#[derive(Debug, Serialize)]
struct JsonRpcNotificationOut {
    jsonrpc: &'static str,
    method: &'static str,
    params: Value,
}

#[derive(Debug)]
struct AcpSession {
    model: String,
    cwd: PathBuf,
    enable_thinking: bool,
    messages: Vec<ChatMessage>,
    cancel_flag: Arc<AtomicBool>,
}

/// Validates that an ACP backend server URL points strictly to local loopback.
pub fn validate_loopback_server_url(raw: &str) -> Result<String, CliError> {
    let trimmed = raw.trim().trim_end_matches('/').to_owned();
    if !is_loopback_http_url(&trimmed) {
        return Err(CliError::Message(format!(
            "refusing non-loopback ACP server URL `{trimmed}`; Sonic ACP only connects to local loopback (127.0.0.1 / localhost / ::1)"
        )));
    }
    Ok(trimmed)
}

/// Runs the ACP JSON-RPC 2.0 server over process stdin/stdout.
pub async fn run_acp_stdio(config: AcpConfig) -> Result<(), CliError> {
    let stdin = BufReader::new(tokio::io::stdin());
    let stdout = tokio::io::stdout();
    serve_acp_io(config, stdin, stdout).await
}

/// Runs the ACP JSON-RPC 2.0 server over arbitrary async reader/writer streams.
pub async fn serve_acp_io<R, W>(
    config: AcpConfig,
    mut reader: R,
    mut writer: W,
) -> Result<(), CliError>
where
    R: AsyncBufRead + Unpin,
    W: AsyncWrite + Unpin + Send + 'static,
{
    let server_url = validate_loopback_server_url(&config.server_url)?;
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<String>();

    let writer_task = tokio::spawn(async move {
        while let Some(line) = out_rx.recv().await {
            if writer.write_all(line.as_bytes()).await.is_err() {
                break;
            }
            if writer.write_all(b"\n").await.is_err() {
                break;
            }
            let _ = writer.flush().await;
        }
    });

    let sessions: Arc<Mutex<HashMap<String, AcpSession>>> = Arc::new(Mutex::new(HashMap::new()));
    let mut in_flight: Vec<tokio::task::JoinHandle<()>> = Vec::new();
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let req: JsonRpcIncoming = match serde_json::from_str(trimmed) {
            Ok(parsed) => parsed,
            Err(err) => {
                send_error(
                    &out_tx,
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!("invalid JSON-RPC payload: {err}"),
                    None,
                );
                continue;
            }
        };

        if req.jsonrpc.as_deref() != Some("2.0") {
            if let Some(id) = req.id {
                send_error(
                    &out_tx,
                    id,
                    JSONRPC_INVALID_REQUEST,
                    "jsonrpc field must be \"2.0\"".to_owned(),
                    None,
                );
            }
            continue;
        }

        let Some(method) = req.method.as_deref() else {
            if let Some(id) = req.id {
                send_error(
                    &out_tx,
                    id,
                    JSONRPC_INVALID_REQUEST,
                    "missing JSON-RPC method".to_owned(),
                    None,
                );
            }
            continue;
        };

        match method {
            "initialize" => {
                if let Some(id) = req.id {
                    send_result(
                        &out_tx,
                        id,
                        json!({
                            "protocolVersion": ACP_PROTOCOL_VERSION,
                            "agentInfo": {
                                "name": "sonic",
                                "version": env!("CARGO_PKG_VERSION"),
                            },
                            "capabilities": {
                                "sessions": true,
                                "streaming": true,
                                "tools": true,
                                "cancel": true,
                                "loopbackOnly": true,
                            },
                            "serverUrl": server_url,
                            "workspace": config.workspace.display().to_string(),
                        }),
                    );
                }
            }
            "notifications/initialized" | "initialized" => {
                // Notification; no response required.
            }
            "session/new" => {
                let model = req
                    .params
                    .get("model")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| config.default_model.clone());
                let cwd = req
                    .params
                    .get("cwd")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(PathBuf::from)
                    .unwrap_or_else(|| config.workspace.clone());
                let enable_thinking = req
                    .params
                    .get("enableThinking")
                    .or_else(|| req.params.get("enable_thinking"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let sys_prompt = req
                    .params
                    .get("systemPrompt")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| {
                        if enable_thinking {
                            "You are Sonic, a high-speed local coding harness.".to_owned()
                        } else {
                            "You are Sonic, a high-speed local coding harness. Thinking mode is OFF: respond directly and concisely without <think> blocks.".to_owned()
                        }
                    });

                let session_id = format!("sess-{}", uuid::Uuid::new_v4().simple());
                let session = AcpSession {
                    model: model.clone(),
                    cwd: cwd.clone(),
                    enable_thinking,
                    messages: vec![ChatMessage::system(sys_prompt)],
                    cancel_flag: Arc::new(AtomicBool::new(false)),
                };
                sessions.lock().await.insert(session_id.clone(), session);

                if let Some(id) = req.id {
                    send_result(
                        &out_tx,
                        id,
                        json!({
                            "sessionId": session_id,
                            "model": model,
                            "cwd": cwd.display().to_string(),
                            "enableThinking": enable_thinking,
                        }),
                    );
                }
            }
            "session/prompt" => {
                let Some(id) = req.id else {
                    continue;
                };
                let session_id = req
                    .params
                    .get("sessionId")
                    .or_else(|| req.params.get("session_id"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let prompt_text = extract_prompt_text(&req.params);

                let (Some(session_id), Some(prompt_text)) = (session_id, prompt_text) else {
                    send_error(
                        &out_tx,
                        id,
                        JSONRPC_INVALID_PARAMS,
                        "session/prompt requires `sessionId` and non-empty `prompt` (string or text content blocks)".to_owned(),
                        None,
                    );
                    continue;
                };

                let (model, cwd, enable_thinking, cancel_flag, mut history) = {
                    let mut guard = sessions.lock().await;
                    let Some(sess) = guard.get_mut(&session_id) else {
                        send_error(
                            &out_tx,
                            id,
                            ACP_ERR_UNKNOWN_SESSION,
                            format!("unknown session `{session_id}`"),
                            None,
                        );
                        continue;
                    };
                    sess.cancel_flag.store(false, Ordering::SeqCst);
                    sess.messages.push(ChatMessage::user(prompt_text.as_str()));
                    (
                        sess.model.clone(),
                        sess.cwd.clone(),
                        sess.enable_thinking,
                        Arc::clone(&sess.cancel_flag),
                        sess.messages.clone(),
                    )
                };

                let model_override = req
                    .params
                    .get("model")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or(model);
                let max_tokens = req
                    .params
                    .get("maxTokens")
                    .or_else(|| req.params.get("max_tokens"))
                    .and_then(Value::as_u64)
                    .map(|n| n.min(u64::from(u32::MAX)) as u32)
                    .unwrap_or(4096);
                let temperature = req
                    .params
                    .get("temperature")
                    .and_then(Value::as_f64)
                    .map(|v| v as f32)
                    .unwrap_or(0.0);
                let stop_sequences: Option<Vec<String>> = req.params.get("stop").and_then(|v| {
                    if let Some(s) = v.as_str() {
                        Some(vec![s.to_owned()])
                    } else {
                        v.as_array().map(|arr| {
                            arr.iter()
                                .filter_map(Value::as_str)
                                .map(ToOwned::to_owned)
                                .collect::<Vec<_>>()
                        })
                    }
                });

                let tx = out_tx.clone();
                let url = server_url.clone();
                let sessions_ref = Arc::clone(&sessions);
                let handle = tokio::spawn(async move {
                    let started = Instant::now();
                    let client = match EngineClient::new(EngineClientConfig {
                        base_url: url.clone(),
                        ..EngineClientConfig::default()
                    }) {
                        Ok(c) => c,
                        Err(err) => {
                            send_error(
                                &tx,
                                id,
                                ACP_ERR_ENGINE_UNAVAILABLE,
                                format!("failed to construct local engine client for {url}: {err}"),
                                None,
                            );
                            return;
                        }
                    };

                    let chat_req = ChatCompletionRequest {
                        model: model_override.clone(),
                        messages: std::mem::take(&mut history),
                        temperature: Some(temperature),
                        max_tokens: Some(max_tokens),
                        stream: Some(true),
                        stop: stop_sequences,
                        kv_prefix_slot: Some(format!("acp-{session_id}")),
                        enable_thinking: Some(enable_thinking),
                        ..ChatCompletionRequest::default()
                    };

                    let mut stream = match client.chat_completions_stream(&chat_req).await {
                        Ok(s) => s,
                        Err(err) => {
                            send_error(
                                &tx,
                                id,
                                ACP_ERR_ENGINE_UNAVAILABLE,
                                format!(
                                    "local sonic-server unreachable at {url}: {err} (start with `sonic service start`)"
                                ),
                                Some(json!({ "serverUrl": url })),
                            );
                            return;
                        }
                    };

                    let mut full_content = String::new();
                    let mut streamed_chunks: u64 = 0;
                    let mut usage_tokens: Option<u64> = None;
                    let mut final_timings: Option<sonic_protocol::CompletionTimings> = None;
                    let mut cancelled = false;

                    while let Some(item) = stream.next().await {
                        if cancel_flag.load(Ordering::SeqCst) {
                            cancelled = true;
                            break;
                        }
                        match item {
                            Ok(chunk) => {
                                if let Some(usage) = chunk.usage
                                    && usage.completion_tokens > 0
                                {
                                    usage_tokens = Some(u64::from(usage.completion_tokens));
                                }
                                if let Some(timings) = chunk.timings {
                                    final_timings = Some(timings);
                                }
                                if let Some(choice) = chunk.choices.first()
                                    && let Some(ref text) = choice.delta.content
                                    && !text.is_empty()
                                {
                                    full_content.push_str(text);
                                    streamed_chunks = streamed_chunks.saturating_add(1);
                                    send_notification(
                                        &tx,
                                        "session/update",
                                        json!({
                                            "sessionId": session_id,
                                            "update": {
                                                "sessionUpdate": "agent_message_chunk",
                                                "content": {
                                                    "type": "text",
                                                    "text": text,
                                                }
                                            }
                                        }),
                                    );
                                }
                            }
                            Err(err) => {
                                send_error(
                                    &tx,
                                    id,
                                    ACP_ERR_ENGINE_UNAVAILABLE,
                                    format!("streaming error from {url}: {err}"),
                                    None,
                                );
                                return;
                            }
                        }
                    }

                    if !full_content.is_empty() {
                        let mut guard = sessions_ref.lock().await;
                        if let Some(sess) = guard.get_mut(&session_id) {
                            sess.messages
                                .push(ChatMessage::assistant(full_content.as_str()));
                        }
                    }

                    let completion_tokens = usage_tokens.unwrap_or(streamed_chunks);
                    let elapsed_secs = started.elapsed().as_secs_f64().max(0.001);
                    let tok_per_sec = final_timings
                        .as_ref()
                        .map(|t| t.predicted_per_second)
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or_else(|| completion_tokens as f64 / elapsed_secs);

                    let mut payload = json!({
                        "sessionId": session_id,
                        "model": model_override,
                        "cwd": cwd.display().to_string(),
                        "stopReason": if cancelled { "cancelled" } else { "end_turn" },
                        "content": full_content,
                        "usage": {
                            "completionTokens": completion_tokens,
                            "tokPerSec": (tok_per_sec * 10.0).round() / 10.0,
                        }
                    });
                    if let Some(timings) = final_timings
                        && let Some(obj) = payload.as_object_mut()
                    {
                        obj.insert(
                            "timings".to_owned(),
                            json!({
                                "promptTokens": timings.prompt_n,
                                "promptCachedTokens": timings.prompt_cached_n,
                                "predictedTokens": timings.predicted_n,
                                "predictedPerSecond": timings.predicted_per_second,
                                "visionEncodeMs": timings.vision_encode_ms,
                                "audioEncodeMs": timings.audio_encode_ms,
                                "eagleAcceptanceRate": timings.eagle_acceptance_rate,
                                "eagleTau": timings.eagle_tau,
                            }),
                        );
                    }
                    send_result(&tx, id, payload);
                });
                in_flight.push(handle);
            }
            "session/cancel" => {
                let session_id = req
                    .params
                    .get("sessionId")
                    .or_else(|| req.params.get("session_id"))
                    .and_then(Value::as_str);
                let Some(session_id) = session_id else {
                    if let Some(id) = req.id {
                        send_error(
                            &out_tx,
                            id,
                            JSONRPC_INVALID_PARAMS,
                            "session/cancel requires `sessionId`".to_owned(),
                            None,
                        );
                    }
                    continue;
                };
                let found = {
                    let guard = sessions.lock().await;
                    if let Some(sess) = guard.get(session_id) {
                        sess.cancel_flag.store(true, Ordering::SeqCst);
                        true
                    } else {
                        false
                    }
                };
                if let Some(id) = req.id {
                    if found {
                        send_result(
                            &out_tx,
                            id,
                            json!({
                                "sessionId": session_id,
                                "cancelled": true,
                            }),
                        );
                    } else {
                        send_error(
                            &out_tx,
                            id,
                            ACP_ERR_UNKNOWN_SESSION,
                            format!("unknown session `{session_id}`"),
                            None,
                        );
                    }
                }
            }
            "tools/list" => {
                if let Some(id) = req.id {
                    send_result(&out_tx, id, json!({ "tools": acp_tool_catalog() }));
                }
            }
            "shutdown" | "exit" => {
                {
                    let guard = sessions.lock().await;
                    for sess in guard.values() {
                        sess.cancel_flag.store(true, Ordering::SeqCst);
                    }
                }
                if let Some(id) = req.id {
                    send_result(&out_tx, id, json!({ "ok": true }));
                }
                break;
            }
            other => {
                if let Some(id) = req.id {
                    send_error(
                        &out_tx,
                        id,
                        JSONRPC_METHOD_NOT_FOUND,
                        format!("unknown ACP method `{other}`"),
                        None,
                    );
                }
            }
        }
    }

    for handle in in_flight {
        let _ = handle.await;
    }
    drop(out_tx);
    let _ = writer_task.await;
    Ok(())
}

fn extract_prompt_text(params: &Value) -> Option<String> {
    if let Some(s) = params
        .get("prompt")
        .or_else(|| params.get("text"))
        .and_then(Value::as_str)
    {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    let blocks = params
        .get("prompt")
        .or_else(|| params.get("content"))
        .and_then(Value::as_array)?;
    let mut parts = Vec::new();
    for block in blocks {
        if let Some(txt) = block.get("text").and_then(Value::as_str)
            && !txt.trim().is_empty()
        {
            parts.push(txt.trim().to_owned());
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn send_result(tx: &mpsc::UnboundedSender<String>, id: Value, result: Value) {
    let msg = JsonRpcSuccess {
        jsonrpc: "2.0",
        id,
        result,
    };
    if let Ok(line) = serde_json::to_string(&msg) {
        let _ = tx.send(line);
    }
}

fn send_error(
    tx: &mpsc::UnboundedSender<String>,
    id: Value,
    code: i64,
    message: String,
    data: Option<Value>,
) {
    let msg = JsonRpcFailure {
        jsonrpc: "2.0",
        id,
        error: JsonRpcErrorObj {
            code,
            message,
            data,
        },
    };
    if let Ok(line) = serde_json::to_string(&msg) {
        let _ = tx.send(line);
    }
}

fn send_notification(tx: &mpsc::UnboundedSender<String>, method: &'static str, params: Value) {
    let msg = JsonRpcNotificationOut {
        jsonrpc: "2.0",
        method,
        params,
    };
    if let Ok(line) = serde_json::to_string(&msg) {
        let _ = tx.send(line);
    }
}

/// Curated catalog of Sonic local harness tools advertised by `tools/list`.
#[must_use]
pub fn acp_tool_catalog() -> Vec<Value> {
    vec![
        json!({
            "name": "fs.read_file",
            "description": "Read a workspace file with optional 1-indexed line bounds inside the sandbox.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "start_line": { "type": "integer" },
                    "end_line": { "type": "integer" }
                },
                "required": ["path"]
            }
        }),
        json!({
            "name": "fs.write_file",
            "description": "Create or overwrite a workspace file within sandbox blast-radius guardrails.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }
        }),
        json!({
            "name": "fs.apply_patch",
            "description": "Atomically apply a multi-file unified or OpenCode patch with snapshot rollback.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "patch": { "type": "string" }
                },
                "required": ["patch"]
            }
        }),
        json!({
            "name": "fs.grep_search",
            "description": "Search workspace source files by regex inside the active sandbox.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "glob": { "type": "string" }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "shell.run_command",
            "description": "Run a sandboxed command with secret redaction and hash-chained audit logging.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "command": { "type": "string" }
                },
                "required": ["command"]
            }
        }),
        json!({
            "name": "lsp.outline",
            "description": "Extract symbol outlines via Sonic's managed LSP / zero-dependency extractor.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file": { "type": "string" }
                },
                "required": ["file"]
            }
        }),
        json!({
            "name": "memory.read",
            "description": "Read curated local Hermes memory (~/.sonic/MEMORY.md and USER.md).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "scope": { "type": "string", "enum": ["memory", "user", "all"] }
                }
            }
        }),
        json!({
            "name": "skills.list",
            "description": "List installed agentskills.io SKILL.md definitions.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "autotune.inspect",
            "description": "Inspect a local GGUF/Safetensors model and compute hardware-fit CUDA defaults.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "model_path": { "type": "string" },
                    "ctx": { "type": "integer" }
                },
                "required": ["model_path"]
            }
        }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn rejects_non_loopback_server_url() {
        assert!(validate_loopback_server_url("http://127.0.0.1:11435").is_ok());
        assert!(validate_loopback_server_url("http://localhost:11435").is_ok());
        assert!(validate_loopback_server_url("https://api.openai.com").is_err());
    }

    #[tokio::test]
    async fn acp_initialize_session_streaming_prompt_tools_cancel_and_shutdown() {
        // Start a mock loopback OpenAI-compatible SSE server.
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server_handle = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut buf = vec![0u8; 4096];
            let _ = sock.read(&mut buf).await;
            let sse = concat!(
                "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gemma-4-e4b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello \"},\"finish_reason\":null}]}\n\n",
                "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gemma-4-e4b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ACP!\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
        });

        let (mut client_in, server_in) = tokio::io::duplex(8192);
        let (server_out, mut client_out) = tokio::io::duplex(16384);

        let mut cfg = AcpConfig::new(PathBuf::from("."), None);
        cfg.server_url = format!("http://{addr}");

        let acp_task =
            tokio::spawn(
                async move { serve_acp_io(cfg, BufReader::new(server_in), server_out).await },
            );

        async fn read_msg<R: AsyncBufRead + Unpin>(reader: &mut R) -> Value {
            let mut s = String::new();
            reader.read_line(&mut s).await.expect("read jsonrpc");
            serde_json::from_str::<Value>(s.trim()).expect("valid json")
        }

        let mut reader = BufReader::new(&mut client_out);

        // 1. initialize
        client_in
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n")
            .await
            .expect("write init");
        let init_resp = read_msg(&mut reader).await;
        assert_eq!(init_resp["id"], 1);
        assert_eq!(init_resp["result"]["agentInfo"]["name"], "sonic");
        assert_eq!(init_resp["result"]["capabilities"]["streaming"], true);

        // 2. tools/list
        client_in
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n")
            .await
            .expect("write tools/list");
        let tools_resp = read_msg(&mut reader).await;
        assert_eq!(tools_resp["id"], 2);
        assert!(
            tools_resp["result"]["tools"]
                .as_array()
                .is_some_and(|a| a.len() >= 8)
        );

        // 3. session/new
        client_in
            .write_all(
                b"{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"session/new\",\"params\":{\"model\":\"gemma-4-e4b\"}}\n",
            )
            .await
            .expect("write session/new");
        let sess_resp = read_msg(&mut reader).await;
        let sess_id = sess_resp["result"]["sessionId"]
            .as_str()
            .expect("sessionId")
            .to_owned();

        // 4. session/prompt (streams 2 chunks then final result)
        let prompt_line = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"session/prompt\",\"params\":{{\"sessionId\":\"{sess_id}\",\"prompt\":\"Say hello\"}}}}\n"
        );
        client_in
            .write_all(prompt_line.as_bytes())
            .await
            .expect("write prompt");

        let mut chunks = Vec::new();
        let prompt_result = loop {
            let msg = read_msg(&mut reader).await;
            if msg.get("method").and_then(Value::as_str) == Some("session/update") {
                if let Some(txt) = msg["params"]["update"]["content"]["text"].as_str() {
                    chunks.push(txt.to_owned());
                }
            } else if msg.get("id") == Some(&json!(4)) {
                break msg;
            }
        };
        assert_eq!(chunks.concat(), "Hello ACP!");
        assert_eq!(prompt_result["result"]["content"], "Hello ACP!");
        assert_eq!(prompt_result["result"]["stopReason"], "end_turn");

        // 5. session/cancel
        let cancel_line = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"session/cancel\",\"params\":{{\"sessionId\":\"{sess_id}\"}}}}\n"
        );
        client_in
            .write_all(cancel_line.as_bytes())
            .await
            .expect("write cancel");
        let cancel_resp = read_msg(&mut reader).await;
        assert_eq!(cancel_resp["result"]["cancelled"], true);

        // 6. shutdown
        client_in
            .write_all(b"{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"shutdown\",\"params\":{}}\n")
            .await
            .expect("write shutdown");
        let shut_resp = read_msg(&mut reader).await;
        assert_eq!(shut_resp["result"]["ok"], true);

        drop(client_in);
        acp_task.await.expect("join acp").expect("acp ok");
        let _ = server_handle.await;
    }
}
