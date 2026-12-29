use std::path::PathBuf;
use std::pin::Pin;
use std::time::{Duration, Instant};

use futures::{Stream, StreamExt};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use tokio::process::{Child, Command};

use crate::anthropic::{MessagesRequest, MessagesResponse};
use crate::error::ProtocolError;
use crate::ipc::{
    BenchRequest, FrameType, IpcClient, IpcFrame, LoadModelRequest, LoadModelResponse,
    default_ipc_endpoint,
};
use crate::openai::{
    ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, EmbeddingRequest,
    EmbeddingResponse, ModelListResponse, SseDataLineRef, TextCompletionRequest,
    TextCompletionResponse, parse_sse_data_line_ref,
};
use crate::telemetry::{
    BenchmarkResult, KvPersistRequest, KvPersistResponse, KvStats, ServerHealth, TelemetrySnapshot,
};

/// Default HTTP base URL for `sonic-server`.
pub const DEFAULT_SERVER_BASE_URL: &str = "http://127.0.0.1:11435";

/// Configuration for `EngineClient`.
#[derive(Debug, Clone)]
pub struct EngineClientConfig {
    pub base_url: String,
    pub ipc_endpoint: String,
    pub api_key: Option<String>,
    pub request_timeout: Duration,
    pub prefer_ipc: bool,
    pub server_binary: Option<PathBuf>,
    pub server_args: Vec<String>,
}

impl Default for EngineClientConfig {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_SERVER_BASE_URL.to_owned(),
            ipc_endpoint: default_ipc_endpoint().to_owned(),
            api_key: None,
            request_timeout: Duration::from_secs(300),
            prefer_ipc: true,
            server_binary: None,
            server_args: Vec::new(),
        }
    }
}

/// Managed `sonic-server` child process handle.
pub struct ServerProcess {
    child: Child,
}

impl ServerProcess {
    /// Returns the OS process ID if the child is still running.
    #[must_use]
    pub fn id(&self) -> Option<u32> {
        self.child.id()
    }

    /// Checks whether the server process has exited without blocking.
    pub fn try_wait(&mut self) -> Result<Option<std::process::ExitStatus>, ProtocolError> {
        Ok(self.child.try_wait()?)
    }

    /// Gracefully terminates the server process.
    pub async fn shutdown(&mut self) -> Result<(), ProtocolError> {
        self.child.kill().await?;
        let _ = self.child.wait().await;
        Ok(())
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

/// Stream of OpenAI SSE chat completion chunks.
pub type ChatChunkStream =
    Pin<Box<dyn Stream<Item = Result<ChatCompletionChunk, ProtocolError>> + Send>>;

/// Unified client talking to `sonic-server` via binary IPC with automatic HTTP/SSE fallback.
#[derive(Debug, Clone)]
pub struct EngineClient {
    config: EngineClientConfig,
    http: reqwest::Client,
}

impl EngineClient {
    pub fn new(config: EngineClientConfig) -> Result<Self, ProtocolError> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(ref key) = config.api_key {
            let value = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|err| {
                ProtocolError::ServerProcess(format!("invalid API key header value: {err}"))
            })?;
            headers.insert(AUTHORIZATION, value);
        }

        let http = reqwest::Client::builder()
            .default_headers(headers)
            .timeout(config.request_timeout)
            .build()?;

        Ok(Self { config, http })
    }

    #[must_use]
    pub fn config(&self) -> &EngineClientConfig {
        &self.config
    }

    fn url(&self, path: &str) -> String {
        format!(
            "{}/{}",
            self.config.base_url.trim_end_matches('/'),
            path.trim_start_matches('/')
        )
    }

    /// Spawns `sonic-server` using the configured binary path and arguments.
    pub fn spawn_server(&self) -> Result<ServerProcess, ProtocolError> {
        let binary = self.config.server_binary.clone().unwrap_or_else(|| {
            if cfg!(windows) {
                PathBuf::from("sonic-server.exe")
            } else {
                PathBuf::from("sonic-server")
            }
        });

        let mut cmd = Command::new(&binary);
        cmd.args(&self.config.server_args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::inherit())
            .stderr(std::process::Stdio::inherit())
            .kill_on_drop(true);

        let child = cmd.spawn().map_err(|err| {
            ProtocolError::ServerProcess(format!("failed to spawn {}: {err}", binary.display()))
        })?;

        Ok(ServerProcess { child })
    }

    /// Polls `health()` until `sonic-server` responds healthy or `timeout` elapses.
    pub async fn wait_for_healthy(&self, timeout: Duration) -> Result<ServerHealth, ProtocolError> {
        let deadline = Instant::now() + timeout;
        loop {
            if let Ok(health) = self.health().await
                && health.ok
            {
                return Ok(health);
            }
            if Instant::now() >= deadline {
                return Err(ProtocolError::Timeout(format!(
                    "sonic-server did not become healthy within {} ms",
                    timeout.as_millis()
                )));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Checks IPC and HTTP health of `sonic-server`.
    pub async fn health(&self) -> Result<ServerHealth, ProtocolError> {
        let ipc_available = if self.config.prefer_ipc {
            match IpcClient::connect(&self.config.ipc_endpoint).await {
                Ok(mut ipc) => ipc.ping().await.is_ok(),
                Err(_) => false,
            }
        } else {
            false
        };

        let models_resp = self.list_models().await;
        let telemetry_resp = self.telemetry().await;
        match (models_resp, telemetry_resp) {
            (Ok(models), Ok(telemetry)) => Ok(ServerHealth {
                ok: true,
                version: env!("CARGO_PKG_VERSION").to_owned(),
                ipc_available,
                model_loaded: telemetry.model_loaded,
                active_model: models.data.first().map(|m| m.id.clone()),
            }),
            (_, Ok(telemetry)) => Ok(ServerHealth {
                ok: true,
                version: env!("CARGO_PKG_VERSION").to_owned(),
                ipc_available,
                model_loaded: telemetry.model_loaded,
                active_model: None,
            }),
            (Ok(models), Err(_)) => Ok(ServerHealth {
                ok: true,
                version: env!("CARGO_PKG_VERSION").to_owned(),
                ipc_available,
                model_loaded: !models.data.is_empty(),
                active_model: models.data.first().map(|m| m.id.clone()),
            }),
            (Err(err), Err(_)) => {
                if ipc_available {
                    Ok(ServerHealth {
                        ok: true,
                        version: env!("CARGO_PKG_VERSION").to_owned(),
                        ipc_available: true,
                        model_loaded: false,
                        active_model: None,
                    })
                } else {
                    Err(err)
                }
            }
        }
    }

    /// Fetches live engine telemetry, preferring binary IPC with HTTP fallback.
    pub async fn telemetry(&self) -> Result<TelemetrySnapshot, ProtocolError> {
        if self.config.prefer_ipc
            && let Ok(mut ipc) = IpcClient::connect(&self.config.ipc_endpoint).await
            && let Ok(snap) = ipc.request_telemetry_snapshot().await
        {
            return Ok(snap);
        }

        let resp = self
            .http
            .get(self.url("/sonic/v1/telemetry"))
            .send()
            .await?;
        decode_http_json(resp).await
    }

    /// Loads a model in `sonic-server`, preferring binary IPC with HTTP fallback.
    pub async fn load_model(
        &self,
        req: &LoadModelRequest,
    ) -> Result<LoadModelResponse, ProtocolError> {
        if self.config.prefer_ipc
            && let Ok(mut ipc) = IpcClient::connect(&self.config.ipc_endpoint).await
        {
            let payload = serde_json::to_vec(req)?;
            if let Ok(resp) = ipc
                .request_response(FrameType::LoadModelReq, FrameType::LoadModelResp, payload)
                .await
            {
                return resp.decode_json();
            }
        }

        let resp = self
            .http
            .post(self.url("/sonic/v1/model/load"))
            .json(req)
            .send()
            .await?;
        decode_http_json(resp).await
    }

    /// Unloads the currently loaded model in `sonic-server`.
    pub async fn unload_model(&self) -> Result<(), ProtocolError> {
        if self.config.prefer_ipc
            && let Ok(mut ipc) = IpcClient::connect(&self.config.ipc_endpoint).await
        {
            let req_id = ipc.alloc_request_id();
            let frame = IpcFrame::empty(FrameType::UnloadModelReq, req_id);
            if ipc.send_frame(&frame).await.is_ok() {
                return Ok(());
            }
        }

        let resp = self
            .http
            .post(self.url("/sonic/v1/model/unload"))
            .send()
            .await?;
        ensure_http_ok(resp).await
    }

    /// Runs a server-side benchmark suite.
    pub async fn run_benchmark(
        &self,
        req: &BenchRequest,
    ) -> Result<BenchmarkResult, ProtocolError> {
        let resp = self
            .http
            .post(self.url("/sonic/v1/bench"))
            .json(req)
            .send()
            .await?;
        decode_http_json(resp).await
    }

    /// Queries KV cache statistics.
    pub async fn kv_stats(&self) -> Result<KvStats, ProtocolError> {
        let resp = self.http.get(self.url("/sonic/v1/kv/stats")).send().await?;
        decode_http_json(resp).await
    }

    /// Saves a KV cache prefix slot to NVMe storage.
    pub async fn kv_save(
        &self,
        req: &KvPersistRequest,
    ) -> Result<KvPersistResponse, ProtocolError> {
        let resp = self
            .http
            .post(self.url("/sonic/v1/kv/save"))
            .json(req)
            .send()
            .await?;
        decode_http_json(resp).await
    }

    /// Loads a KV cache prefix slot from NVMe storage.
    pub async fn kv_load(
        &self,
        req: &KvPersistRequest,
    ) -> Result<KvPersistResponse, ProtocolError> {
        let resp = self
            .http
            .post(self.url("/sonic/v1/kv/load"))
            .json(req)
            .send()
            .await?;
        decode_http_json(resp).await
    }

    /// Lists available models (`GET /v1/models`).
    pub async fn list_models(&self) -> Result<ModelListResponse, ProtocolError> {
        let resp = self.http.get(self.url("/v1/models")).send().await?;
        decode_http_json(resp).await
    }

    /// Executes a non-streaming OpenAI chat completion (`POST /v1/chat/completions`).
    pub async fn chat_completions(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, ProtocolError> {
        let mut req_copy = req.clone();
        req_copy.stream = Some(false);
        let resp = self
            .http
            .post(self.url("/v1/chat/completions"))
            .json(&req_copy)
            .send()
            .await?;
        decode_http_json(resp).await
    }

    /// Executes a streaming SSE OpenAI chat completion (`POST /v1/chat/completions`).
    pub async fn chat_completions_stream(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<ChatChunkStream, ProtocolError> {
        let mut req_copy = req.clone();
        req_copy.stream = Some(true);
        let resp = self
            .http
            .post(self.url("/v1/chat/completions"))
            .json(&req_copy)
            .send()
            .await?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(ProtocolError::HttpStatus {
                status: status.as_u16(),
                body,
            });
        }

        let byte_stream = resp.bytes_stream();
        let stream = futures::stream::unfold(
            (byte_stream, Vec::<u8>::with_capacity(1024), 0usize, false),
            |(mut bytes, mut buffer, mut cursor, done)| async move {
                if done {
                    return None;
                }
                loop {
                    if let Some(rel_nl) = buffer[cursor..].iter().position(|&b| b == b'\n') {
                        let line_end = cursor + rel_nl;
                        let line_bytes = &buffer[cursor..line_end];
                        cursor = line_end + 1;

                        let line_cow = String::from_utf8_lossy(line_bytes);
                        let parsed = match parse_sse_data_line_ref(&line_cow) {
                            SseDataLineRef::Done => {
                                return None;
                            }
                            SseDataLineRef::Ignore => None,
                            SseDataLineRef::Data(json_str) => Some(parse_sse_chat_chunk(json_str)),
                        };
                        if cursor >= buffer.len() {
                            buffer.clear();
                            cursor = 0;
                        } else if cursor >= 4096 {
                            buffer.drain(..cursor);
                            cursor = 0;
                        }
                        if let Some(item) = parsed {
                            return Some((item, (bytes, buffer, cursor, false)));
                        }
                        continue;
                    }

                    if cursor > 0 {
                        buffer.drain(..cursor);
                        cursor = 0;
                    }

                    match bytes.next().await {
                        Some(Ok(chunk)) => {
                            buffer.extend_from_slice(&chunk);
                        }
                        Some(Err(err)) => {
                            return Some((
                                Err(ProtocolError::from(err)),
                                (bytes, buffer, cursor, true),
                            ));
                        }
                        None => {
                            if !buffer.is_empty() {
                                let rem_cow = String::from_utf8_lossy(&buffer);
                                if let SseDataLineRef::Data(json_str) =
                                    parse_sse_data_line_ref(&rem_cow)
                                {
                                    let item = parse_sse_chat_chunk(json_str);
                                    buffer.clear();
                                    return Some((item, (bytes, buffer, 0, true)));
                                }
                            }
                            return None;
                        }
                    }
                }
            },
        );

        Ok(Box::pin(stream))
    }

    /// Executes a non-streaming OpenAI raw text completion (`POST /v1/completions`).
    pub async fn completions(
        &self,
        req: &TextCompletionRequest,
    ) -> Result<TextCompletionResponse, ProtocolError> {
        let mut req_copy = req.clone();
        req_copy.stream = Some(false);
        let resp = self
            .http
            .post(self.url("/v1/completions"))
            .json(&req_copy)
            .send()
            .await?;
        decode_http_json(resp).await
    }

    /// Executes an Anthropic-compatible `/v1/messages` request.
    pub async fn anthropic_messages(
        &self,
        req: &MessagesRequest,
    ) -> Result<MessagesResponse, ProtocolError> {
        let resp = self
            .http
            .post(self.url("/v1/messages"))
            .json(req)
            .send()
            .await?;
        decode_http_json(resp).await
    }

    /// Executes an OpenAI-compatible `/v1/embeddings` request.
    pub async fn embeddings(
        &self,
        req: &EmbeddingRequest,
    ) -> Result<EmbeddingResponse, ProtocolError> {
        let resp = self
            .http
            .post(self.url("/v1/embeddings"))
            .json(req)
            .send()
            .await?;
        decode_http_json(resp).await
    }
}

fn parse_sse_chat_chunk(json_str: &str) -> Result<ChatCompletionChunk, ProtocolError> {
    if json_str.contains("\"error\"")
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str)
        && let Some(err_val) = val.get("error")
    {
        let message = err_val
            .get("message")
            .and_then(serde_json::Value::as_str)
            .or_else(|| err_val.as_str())
            .unwrap_or("remote engine streaming error")
            .to_owned();
        return Err(ProtocolError::RemoteError { code: -1, message });
    }
    Ok(serde_json::from_str::<ChatCompletionChunk>(json_str)?)
}

async fn ensure_http_ok(resp: reqwest::Response) -> Result<(), ProtocolError> {
    let status = resp.status();
    if status.is_success() {
        Ok(())
    } else {
        let body = resp.text().await.unwrap_or_default();
        Err(ProtocolError::HttpStatus {
            status: status.as_u16(),
            body,
        })
    }
}

async fn decode_http_json<T: serde::de::DeserializeOwned>(
    resp: reqwest::Response,
) -> Result<T, ProtocolError> {
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(ProtocolError::HttpStatus {
            status: status.as_u16(),
            body,
        });
    }
    let bytes = resp.bytes().await?;
    Ok(serde_json::from_slice(&bytes)?)
}
