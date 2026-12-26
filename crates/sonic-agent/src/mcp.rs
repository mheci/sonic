use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Utc};
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

use crate::error::AgentError;

/// Default maximum rolling log entries retained per MCP server.
pub const DEFAULT_LOG_CAPACITY: usize = 200;

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";

/// JSON-RPC 2.0 request envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcRequest {
    pub jsonrpc: String,
    pub id: u64,
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

/// JSON-RPC 2.0 notification envelope (no `id`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcNotification {
    pub jsonrpc: String,
    pub method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub params: Option<Value>,
}

/// JSON-RPC 2.0 error object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i64,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

/// JSON-RPC 2.0 response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

/// Transport configuration for an MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "transport", rename_all = "snake_case")]
pub enum McpTransportConfig {
    Stdio {
        command: String,
        #[serde(default)]
        args: Vec<String>,
        #[serde(default)]
        env: HashMap<String, String>,
        #[serde(default)]
        cwd: Option<PathBuf>,
    },
    StreamableHttp {
        url: String,
        #[serde(default)]
        headers: HashMap<String, String>,
    },
}

/// Per-tool approval policy for MCP tool invocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum McpToolApprovalPolicy {
    #[default]
    Inherit,
    AlwaysAllow,
    Ask,
    Deny,
}

/// Configuration for a single named MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    pub transport: McpTransportConfig,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub default_tool_policy: McpToolApprovalPolicy,
    #[serde(default)]
    pub tool_policies: HashMap<String, McpToolApprovalPolicy>,
}

fn default_true() -> bool {
    true
}

/// Health status of a connected MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum McpServerHealth {
    Disconnected,
    Connecting,
    Healthy,
    Degraded { reason: String },
    Error { message: String },
}

/// Rolling diagnostic log entry recorded for an MCP server.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpLogEntry {
    pub timestamp: DateTime<Utc>,
    pub level: String,
    pub message: String,
}

/// MCP `tools/list` tool schema entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(rename = "inputSchema", default = "default_object_schema")]
    pub input_schema: Value,
}

fn default_object_schema() -> Value {
    json!({"type": "object", "properties": {}})
}

/// MCP `resources/list` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpResourceInfo {
    pub uri: String,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(rename = "mimeType", default)]
    pub mime_type: Option<String>,
}

/// MCP `prompts/list` entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptInfo {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub arguments: Vec<McpPromptArgument>,
}

/// Argument definition inside `McpPromptInfo`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpPromptArgument {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub required: bool,
}

/// MCP `initialize` result payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpInitializeResult {
    #[serde(rename = "protocolVersion", default)]
    pub protocol_version: String,
    #[serde(default)]
    pub capabilities: Value,
    #[serde(rename = "serverInfo", default)]
    pub server_info: Value,
}

struct StdioConnection {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Drop for StdioConnection {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

struct HttpConnection {
    client: reqwest::Client,
    url: String,
    headers: HeaderMap,
    session_id: Option<String>,
}

enum TransportState {
    Disconnected,
    Stdio(Box<StdioConnection>),
    Http(HttpConnection),
}

/// Real JSON-RPC 2.0 MCP client supporting `stdio` child processes and `Streamable HTTP / SSE`.
pub struct McpClient {
    config: McpServerConfig,
    next_id: AtomicU64,
    transport: Mutex<TransportState>,
    health: Mutex<McpServerHealth>,
    logs: Arc<Mutex<VecDeque<McpLogEntry>>>,
    log_capacity: usize,
    server_info: Mutex<Option<McpInitializeResult>>,
}

impl McpClient {
    #[must_use]
    pub fn new(config: McpServerConfig) -> Self {
        Self {
            config,
            next_id: AtomicU64::new(1),
            transport: Mutex::new(TransportState::Disconnected),
            health: Mutex::new(McpServerHealth::Disconnected),
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(DEFAULT_LOG_CAPACITY))),
            log_capacity: DEFAULT_LOG_CAPACITY,
            server_info: Mutex::new(None),
        }
    }

    #[must_use]
    pub fn config(&self) -> &McpServerConfig {
        &self.config
    }

    /// Returns effective approval policy for a specific tool name on this server.
    #[must_use]
    pub fn tool_policy(&self, tool_name: &str) -> McpToolApprovalPolicy {
        self.config
            .tool_policies
            .get(tool_name)
            .copied()
            .unwrap_or(self.config.default_tool_policy)
    }

    pub async fn health(&self) -> McpServerHealth {
        self.health.lock().await.clone()
    }

    pub async fn logs(&self) -> Vec<McpLogEntry> {
        self.logs.lock().await.iter().cloned().collect()
    }

    pub async fn server_info(&self) -> Option<McpInitializeResult> {
        self.server_info.lock().await.clone()
    }

    /// Connects the configured transport and performs the MCP `initialize` + `notifications/initialized` handshake.
    pub async fn connect_and_initialize(&self) -> Result<McpInitializeResult, AgentError> {
        *self.health.lock().await = McpServerHealth::Connecting;
        self.push_log("info", "connecting MCP transport").await;

        match &self.config.transport {
            McpTransportConfig::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let mut cmd = Command::new(command);
                cmd.args(args)
                    .envs(env)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .kill_on_drop(true);
                if let Some(dir) = cwd {
                    cmd.current_dir(dir);
                }

                let mut child = cmd.spawn().map_err(|err| {
                    AgentError::Mcp(format!(
                        "failed to spawn MCP stdio server `{command}`: {err}"
                    ))
                })?;

                let stdin = child
                    .stdin
                    .take()
                    .ok_or_else(|| AgentError::Mcp("MCP child missing stdin".to_owned()))?;
                let stdout = child
                    .stdout
                    .take()
                    .ok_or_else(|| AgentError::Mcp("MCP child missing stdout".to_owned()))?;

                if let Some(stderr) = child.stderr.take() {
                    let logs = Arc::clone(&self.logs);
                    let cap = self.log_capacity;
                    tokio::spawn(async move {
                        let mut reader = BufReader::new(stderr).lines();
                        while let Ok(Some(line)) = reader.next_line().await {
                            let mut guard = logs.lock().await;
                            if guard.len() >= cap {
                                guard.pop_front();
                            }
                            guard.push_back(McpLogEntry {
                                timestamp: Utc::now(),
                                level: "stderr".to_owned(),
                                message: line,
                            });
                        }
                    });
                }

                *self.transport.lock().await = TransportState::Stdio(Box::new(StdioConnection {
                    child,
                    stdin,
                    stdout: BufReader::new(stdout),
                }));
            }
            McpTransportConfig::StreamableHttp { url, headers } => {
                let mut header_map = HeaderMap::new();
                header_map.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
                header_map.insert(
                    ACCEPT,
                    HeaderValue::from_static("application/json, text/event-stream"),
                );
                for (k, v) in headers {
                    let name = HeaderName::from_bytes(k.as_bytes()).map_err(|err| {
                        AgentError::Mcp(format!("invalid MCP HTTP header name `{k}`: {err}"))
                    })?;
                    let value = HeaderValue::from_str(v).map_err(|err| {
                        AgentError::Mcp(format!("invalid MCP HTTP header value for `{k}`: {err}"))
                    })?;
                    header_map.insert(name, value);
                }
                let client = reqwest::Client::builder().build()?;
                *self.transport.lock().await = TransportState::Http(HttpConnection {
                    client,
                    url: url.clone(),
                    headers: header_map,
                    session_id: None,
                });
            }
        }

        let init_val = self
            .request(
                "initialize",
                Some(json!({
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "roots": { "listChanged": false },
                        "sampling": {}
                    },
                    "clientInfo": {
                        "name": "sonic-agent",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                })),
            )
            .await;

        match init_val {
            Ok(val) => {
                let init_result: McpInitializeResult = serde_json::from_value(val)?;
                let _ = self.notify("notifications/initialized", None).await;
                *self.server_info.lock().await = Some(init_result.clone());
                *self.health.lock().await = McpServerHealth::Healthy;
                self.push_log("info", "MCP initialize handshake succeeded")
                    .await;
                Ok(init_result)
            }
            Err(err) => {
                *self.health.lock().await = McpServerHealth::Error {
                    message: err.to_string(),
                };
                self.push_log("error", &format!("MCP initialize failed: {err}"))
                    .await;
                Err(err)
            }
        }
    }

    /// Calls `tools/list`.
    pub async fn list_tools(&self) -> Result<Vec<McpToolInfo>, AgentError> {
        let result = self.request("tools/list", Some(json!({}))).await?;
        let tools_val = result.get("tools").cloned().unwrap_or_else(|| json!([]));
        Ok(serde_json::from_value(tools_val)?)
    }

    /// Calls `tools/call`.
    pub async fn call_tool(&self, name: &str, arguments: Value) -> Result<Value, AgentError> {
        self.request(
            "tools/call",
            Some(json!({
                "name": name,
                "arguments": arguments
            })),
        )
        .await
    }

    /// Calls `resources/list`.
    pub async fn list_resources(&self) -> Result<Vec<McpResourceInfo>, AgentError> {
        let result = self.request("resources/list", Some(json!({}))).await?;
        let val = result
            .get("resources")
            .cloned()
            .unwrap_or_else(|| json!([]));
        Ok(serde_json::from_value(val)?)
    }

    /// Calls `resources/read`.
    pub async fn read_resource(&self, uri: &str) -> Result<Value, AgentError> {
        self.request("resources/read", Some(json!({ "uri": uri })))
            .await
    }

    /// Calls `prompts/list`.
    pub async fn list_prompts(&self) -> Result<Vec<McpPromptInfo>, AgentError> {
        let result = self.request("prompts/list", Some(json!({}))).await?;
        let val = result.get("prompts").cloned().unwrap_or_else(|| json!([]));
        Ok(serde_json::from_value(val)?)
    }

    /// Calls `prompts/get`.
    pub async fn get_prompt(
        &self,
        name: &str,
        arguments: Option<Value>,
    ) -> Result<Value, AgentError> {
        let mut params = json!({ "name": name });
        if let Some(args) = arguments {
            params["arguments"] = args;
        }
        self.request("prompts/get", Some(params)).await
    }

    /// Disconnects the transport and stops any child process.
    pub async fn disconnect(&self) {
        let mut guard = self.transport.lock().await;
        if let TransportState::Stdio(ref mut stdio) = *guard {
            let _ = stdio.child.kill().await;
        }
        *guard = TransportState::Disconnected;
        *self.health.lock().await = McpServerHealth::Disconnected;
        self.push_log("info", "MCP disconnected").await;
    }

    /// Sends a JSON-RPC 2.0 request and awaits the matching response.
    pub async fn request(&self, method: &str, params: Option<Value>) -> Result<Value, AgentError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = JsonRpcRequest {
            jsonrpc: "2.0".to_owned(),
            id,
            method: method.to_owned(),
            params,
        };
        let serialized = serde_json::to_string(&req)?;

        let response = {
            let mut guard = self.transport.lock().await;
            match &mut *guard {
                TransportState::Disconnected => {
                    return Err(AgentError::Mcp(format!(
                        "MCP server `{}` is not connected",
                        self.config.name
                    )));
                }
                TransportState::Stdio(stdio) => {
                    stdio.stdin.write_all(serialized.as_bytes()).await?;
                    stdio.stdin.write_all(b"\n").await?;
                    stdio.stdin.flush().await?;

                    loop {
                        let mut line = String::new();
                        let bytes = stdio.stdout.read_line(&mut line).await?;
                        if bytes == 0 {
                            return Err(AgentError::Mcp(format!(
                                "MCP stdio server `{}` closed stdout unexpectedly",
                                self.config.name
                            )));
                        }
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
                            self.push_log("debug", trimmed).await;
                            continue;
                        };
                        // Skip server-initiated notifications (no `id` field).
                        if val.get("id").is_none() {
                            self.push_log("notification", trimmed).await;
                            continue;
                        }
                        let resp: JsonRpcResponse = serde_json::from_value(val)?;
                        if resp.id.as_ref().and_then(Value::as_u64) == Some(id) {
                            break resp;
                        }
                    }
                }
                TransportState::Http(http) => send_http_jsonrpc(http, &serialized, id).await?,
            }
        };

        if let Some(err) = response.error {
            let msg = format!("JSON-RPC error {}: {}", err.code, err.message);
            self.push_log("error", &msg).await;
            return Err(AgentError::Mcp(msg));
        }

        Ok(response.result.unwrap_or(Value::Null))
    }

    /// Sends a JSON-RPC 2.0 notification (no response expected).
    pub async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), AgentError> {
        let notif = JsonRpcNotification {
            jsonrpc: "2.0".to_owned(),
            method: method.to_owned(),
            params,
        };
        let serialized = serde_json::to_string(&notif)?;
        let mut guard = self.transport.lock().await;
        match &mut *guard {
            TransportState::Disconnected => Ok(()),
            TransportState::Stdio(stdio) => {
                stdio.stdin.write_all(serialized.as_bytes()).await?;
                stdio.stdin.write_all(b"\n").await?;
                stdio.stdin.flush().await?;
                Ok(())
            }
            TransportState::Http(http) => {
                let mut builder = http
                    .client
                    .post(&http.url)
                    .headers(http.headers.clone())
                    .body(serialized);
                if let Some(ref sid) = http.session_id {
                    builder = builder.header("Mcp-Session-Id", sid);
                }
                let _ = builder.send().await?;
                Ok(())
            }
        }
    }

    async fn push_log(&self, level: &str, message: &str) {
        let mut guard = self.logs.lock().await;
        if guard.len() >= self.log_capacity {
            guard.pop_front();
        }
        guard.push_back(McpLogEntry {
            timestamp: Utc::now(),
            level: level.to_owned(),
            message: message.to_owned(),
        });
    }
}

async fn send_http_jsonrpc(
    http: &mut HttpConnection,
    body: &str,
    expected_id: u64,
) -> Result<JsonRpcResponse, AgentError> {
    let mut builder = http
        .client
        .post(&http.url)
        .headers(http.headers.clone())
        .body(body.to_owned());
    if let Some(ref sid) = http.session_id {
        builder = builder.header("Mcp-Session-Id", sid);
    }

    let resp = builder.send().await?;
    if let Some(sid) = resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
    {
        http.session_id = Some(sid.to_owned());
    }

    let status = resp.status();
    let content_type = resp
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();
    let text = resp.text().await?;

    if !status.is_success() {
        return Err(AgentError::Mcp(format!(
            "MCP Streamable HTTP error {status}: {text}"
        )));
    }

    if content_type.contains("text/event-stream") {
        parse_sse_jsonrpc_response(&text, expected_id)
    } else {
        Ok(serde_json::from_str(&text)?)
    }
}

/// Parses a Streamable HTTP SSE body (`data: {...}`) and extracts the matching JSON-RPC response.
pub fn parse_sse_jsonrpc_response(
    sse_body: &str,
    expected_id: u64,
) -> Result<JsonRpcResponse, AgentError> {
    let mut last_valid: Option<JsonRpcResponse> = None;
    for line in sse_body.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("data:") else {
            continue;
        };
        let payload = rest.trim();
        if payload.is_empty() || payload == "[DONE]" {
            continue;
        }
        if let Ok(resp) = serde_json::from_str::<JsonRpcResponse>(payload) {
            if resp.id.as_ref().and_then(Value::as_u64) == Some(expected_id) {
                return Ok(resp);
            }
            last_valid = Some(resp);
        }
    }
    last_valid.ok_or_else(|| {
        AgentError::Mcp(format!(
            "no JSON-RPC response for id {expected_id} found in SSE stream"
        ))
    })
}

/// Aggregates multiple named MCP servers, health status, and unified tool routing.
#[derive(Default)]
pub struct McpManager {
    clients: HashMap<String, Arc<McpClient>>,
}

impl McpManager {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a server configuration (does not auto-connect until `connect_server` / `connect_all`).
    pub fn register_server(&mut self, config: McpServerConfig) -> Arc<McpClient> {
        let name = config.name.clone();
        let client = Arc::new(McpClient::new(config));
        self.clients.insert(name, Arc::clone(&client));
        client
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<McpClient>> {
        self.clients.get(name).cloned()
    }

    #[must_use]
    pub fn server_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.clients.keys().cloned().collect();
        names.sort();
        names
    }

    /// Connects and initializes all enabled servers, returning per-server status results.
    pub async fn connect_all(&self) -> HashMap<String, Result<McpInitializeResult, String>> {
        let mut out = HashMap::new();
        for (name, client) in &self.clients {
            if !client.config().enabled {
                continue;
            }
            let res = client
                .connect_and_initialize()
                .await
                .map_err(|e| e.to_string());
            out.insert(name.clone(), res);
        }
        out
    }

    /// Discovers tools across all healthy MCP servers as `(server_name, McpToolInfo)`.
    pub async fn list_all_tools(&self) -> Vec<(String, McpToolInfo)> {
        let mut all = Vec::new();
        for (name, client) in &self.clients {
            if matches!(client.health().await, McpServerHealth::Healthy)
                && let Ok(tools) = client.list_tools().await
            {
                for tool in tools {
                    all.push((name.clone(), tool));
                }
            }
        }
        all
    }

    /// Invokes a tool on a named MCP server, enforcing its configured `McpToolApprovalPolicy`.
    pub async fn call_server_tool(
        &self,
        server_name: &str,
        tool_name: &str,
        arguments: Value,
    ) -> Result<Value, AgentError> {
        let client = self
            .clients
            .get(server_name)
            .ok_or_else(|| AgentError::Mcp(format!("unknown MCP server `{server_name}`")))?;
        if client.tool_policy(tool_name) == McpToolApprovalPolicy::Deny {
            return Err(AgentError::Mcp(format!(
                "MCP tool `{server_name}.{tool_name}` is denied by policy"
            )));
        }
        client.call_tool(tool_name, arguments).await
    }

    /// Returns health status for every registered MCP server.
    pub async fn health_summary(&self) -> HashMap<String, McpServerHealth> {
        let mut map = HashMap::new();
        for (name, client) in &self.clients {
            map.insert(name.clone(), client.health().await);
        }
        map
    }
}
