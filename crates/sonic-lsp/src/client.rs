//! Asynchronous LSP JSON-RPC 2.0 client over stdio or arbitrary async streams.

use crate::error::LspError;
use crate::protocol::{
    CodeAction, DocumentSymbol, Hover, InitializeResult, InlayHint, JSONRPC_VERSION,
    JsonRpcNotification, JsonRpcResponse, Location, LocationLink, LspDiagnostic, Position,
    PublishDiagnosticsParams, Range, SymbolInformation, TextDocumentIdentifier, WorkspaceEdit,
    path_to_file_uri,
};
use crate::telemetry::{LspTelemetry, ServerState};
use crate::transport::{read_frame, write_frame};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncWrite, BufReader, BufWriter};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, mpsc, oneshot, watch};

#[derive(Serialize)]
struct BorrowedRpcRequest<'a, P: Serialize> {
    jsonrpc: &'static str,
    id: u64,
    method: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<P>,
}

#[derive(Serialize)]
struct BorrowedRpcNotification<'a, P: Serialize> {
    jsonrpc: &'static str,
    method: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<P>,
}

#[derive(Serialize)]
struct BorrowedDidOpenParams<'a> {
    #[serde(rename = "textDocument")]
    text_document: BorrowedTextDocumentItem<'a>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BorrowedTextDocumentItem<'a> {
    uri: &'a str,
    language_id: &'a str,
    version: i32,
    text: &'a str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BorrowedDidChangeParams<'a> {
    text_document: BorrowedVersionedDocId<'a>,
    content_changes: [BorrowedContentChange<'a>; 1],
}

#[derive(Serialize)]
struct BorrowedVersionedDocId<'a> {
    uri: &'a str,
    version: i32,
}

#[derive(Serialize)]
struct BorrowedContentChange<'a> {
    text: &'a str,
}

type PendingMap = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, LspError>>>>>;
type DiagnosticsCache = Arc<RwLock<HashMap<String, Vec<LspDiagnostic>>>>;

/// Live JSON-RPC 2.0 client connected to a single language server transport.
pub struct LspClient {
    server_id: String,
    next_id: AtomicU64,
    outbound_tx: mpsc::UnboundedSender<Vec<u8>>,
    pending: PendingMap,
    diagnostics: DiagnosticsCache,
    diagnostics_tx: broadcast::Sender<PublishDiagnosticsParams>,
    notifications_tx: broadcast::Sender<JsonRpcNotification>,
    closed_rx: watch::Receiver<bool>,
    telemetry: LspTelemetry,
    request_timeout: Duration,
    child: Mutex<Option<Child>>,
    _reader_task: tokio::task::JoinHandle<()>,
    _writer_task: tokio::task::JoinHandle<()>,
}

impl std::fmt::Debug for LspClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LspClient")
            .field("server_id", &self.server_id)
            .field("is_closed", &self.is_closed())
            .finish()
    }
}

impl LspClient {
    /// Spawns a language server subprocess and connects an `LspClient` over its stdio pipes.
    pub fn spawn(
        server_id: impl Into<String>,
        program: &Path,
        args: &[String],
        cwd: &Path,
        env: &BTreeMap<String, String>,
        request_timeout: Duration,
        telemetry: LspTelemetry,
    ) -> Result<Self, LspError> {
        let server_id = server_id.into();
        let mut cmd = Command::new(program);
        cmd.args(args)
            .current_dir(cwd)
            .envs(env)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);

        let mut child = cmd.spawn()?;
        let pid = child.id();
        telemetry.set_state(ServerState::Starting, pid);

        let stdin = child.stdin.take().ok_or_else(|| LspError::Disconnected {
            server_id: server_id.clone(),
            reason: "child stdin pipe unavailable".to_owned(),
        })?;
        let stdout = child.stdout.take().ok_or_else(|| LspError::Disconnected {
            server_id: server_id.clone(),
            reason: "child stdout pipe unavailable".to_owned(),
        })?;

        let client = Self::from_streams_with_child(
            server_id,
            stdout,
            stdin,
            request_timeout,
            telemetry,
            Some(child),
        );
        Ok(client)
    }

    /// Creates an `LspClient` over arbitrary async streams (ideal for in-memory mock testing).
    pub fn from_streams<R, W>(
        server_id: impl Into<String>,
        reader: R,
        writer: W,
        request_timeout: Duration,
        telemetry: LspTelemetry,
    ) -> Self
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        Self::from_streams_with_child(server_id, reader, writer, request_timeout, telemetry, None)
    }

    fn from_streams_with_child<R, W>(
        server_id: impl Into<String>,
        reader: R,
        mut writer: W,
        request_timeout: Duration,
        telemetry: LspTelemetry,
        child: Option<Child>,
    ) -> Self
    where
        R: AsyncRead + Unpin + Send + 'static,
        W: AsyncWrite + Unpin + Send + 'static,
    {
        let server_id = server_id.into();
        let (outbound_tx, mut outbound_rx) = mpsc::unbounded_channel::<Vec<u8>>();
        let pending: PendingMap = Arc::new(Mutex::new(HashMap::new()));
        let diagnostics: DiagnosticsCache = Arc::new(RwLock::new(HashMap::new()));
        let (diagnostics_tx, _) = broadcast::channel(128);
        let (notifications_tx, _) = broadcast::channel(128);
        let (closed_tx, closed_rx) = watch::channel(false);

        let writer_task = tokio::spawn(async move {
            let mut buffered_writer = BufWriter::with_capacity(64 * 1024, &mut writer);
            while let Some(payload) = outbound_rx.recv().await {
                if write_frame(&mut buffered_writer, &payload).await.is_err() {
                    break;
                }
            }
        });

        let reader_pending = Arc::clone(&pending);
        let reader_diagnostics = Arc::clone(&diagnostics);
        let reader_diag_tx = diagnostics_tx.clone();
        let reader_notif_tx = notifications_tx.clone();
        let reader_telemetry = telemetry.clone();
        let reader_server_id = server_id.clone();

        let reader_task = tokio::spawn(async move {
            let mut buffered = BufReader::new(reader);
            while let Ok(Some(body)) = read_frame(&mut buffered).await {
                dispatch_incoming(
                    &body,
                    &reader_pending,
                    &reader_diagnostics,
                    &reader_diag_tx,
                    &reader_notif_tx,
                    &reader_telemetry,
                );
            }
            let _ = closed_tx.send(true);
            if let Ok(mut guard) = reader_pending.lock() {
                for (_, tx) in guard.drain() {
                    let _ = tx.send(Err(LspError::Disconnected {
                        server_id: reader_server_id.clone(),
                        reason: "transport closed".to_owned(),
                    }));
                }
            }
        });

        Self {
            server_id,
            next_id: AtomicU64::new(1),
            outbound_tx,
            pending,
            diagnostics,
            diagnostics_tx,
            notifications_tx,
            closed_rx,
            telemetry,
            request_timeout,
            child: Mutex::new(child),
            _reader_task: reader_task,
            _writer_task: writer_task,
        }
    }

    /// Returns the canonical server ID associated with this client.
    #[must_use]
    pub fn server_id(&self) -> &str {
        &self.server_id
    }

    /// Returns whether the underlying transport has closed or crashed.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        *self.closed_rx.borrow()
    }

    /// Returns a watch receiver notified when the transport closes or crashes.
    #[must_use]
    pub fn closed_watch(&self) -> watch::Receiver<bool> {
        self.closed_rx.clone()
    }

    /// Returns the telemetry tracker attached to this client.
    #[must_use]
    pub fn telemetry(&self) -> &LspTelemetry {
        &self.telemetry
    }

    /// Subscribes to live `textDocument/publishDiagnostics` notifications.
    #[must_use]
    pub fn subscribe_diagnostics(&self) -> broadcast::Receiver<PublishDiagnosticsParams> {
        self.diagnostics_tx.subscribe()
    }

    /// Subscribes to all incoming JSON-RPC notifications from the server.
    #[must_use]
    pub fn subscribe_notifications(&self) -> broadcast::Receiver<JsonRpcNotification> {
        self.notifications_tx.subscribe()
    }

    /// Returns the latest cached diagnostics for a document URI.
    #[must_use]
    pub fn diagnostics_for(&self, uri: &str) -> Vec<LspDiagnostic> {
        self.diagnostics
            .read()
            .ok()
            .and_then(|map| map.get(uri).cloned())
            .unwrap_or_default()
    }

    /// Sends a typed JSON-RPC 2.0 request and awaits the response.
    pub async fn request<T: DeserializeOwned>(
        &self,
        method: &str,
        params: Value,
    ) -> Result<T, LspError> {
        let value = self.request_raw(method, Some(params)).await?;
        Ok(serde_json::from_value(value)?)
    }

    /// Sends a raw JSON-RPC 2.0 request and returns the raw JSON `result` value.
    pub async fn request_raw(
        &self,
        method: &str,
        params: Option<Value>,
    ) -> Result<Value, LspError> {
        self.request_serialized(method, params).await
    }

    async fn request_serialized<P: Serialize>(
        &self,
        method: &str,
        params: Option<P>,
    ) -> Result<Value, LspError> {
        if self.is_closed() {
            return Err(LspError::Disconnected {
                server_id: self.server_id.clone(),
                reason: "client transport already closed".to_owned(),
            });
        }

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let req = BorrowedRpcRequest {
            jsonrpc: JSONRPC_VERSION,
            id,
            method,
            params,
        };
        let payload = serde_json::to_vec(&req)?;
        let (tx, rx) = oneshot::channel();

        {
            let mut guard = self.pending.lock().map_err(|_| LspError::Disconnected {
                server_id: self.server_id.clone(),
                reason: "pending request table poisoned".to_owned(),
            })?;
            guard.insert(id, tx);
        }

        let started = Instant::now();
        if self.outbound_tx.send(payload).is_err() {
            if let Ok(mut guard) = self.pending.lock() {
                guard.remove(&id);
            }
            self.telemetry
                .record_request(started.elapsed().as_secs_f64() * 1000.0, false);
            return Err(LspError::Disconnected {
                server_id: self.server_id.clone(),
                reason: "outbound channel closed".to_owned(),
            });
        }

        let outcome = match tokio::time::timeout(self.request_timeout, rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => Err(LspError::Disconnected {
                server_id: self.server_id.clone(),
                reason: "response channel dropped".to_owned(),
            }),
            Err(_) => {
                if let Ok(mut guard) = self.pending.lock() {
                    guard.remove(&id);
                }
                Err(LspError::Timeout {
                    method: method.to_owned(),
                    timeout_ms: u64::try_from(self.request_timeout.as_millis()).unwrap_or(u64::MAX),
                })
            }
        };

        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.telemetry.record_request(elapsed_ms, outcome.is_ok());
        outcome
    }

    /// Sends a JSON-RPC 2.0 notification (fire-and-forget).
    pub fn notify(&self, method: &str, params: Option<Value>) -> Result<(), LspError> {
        self.notify_serialized(method, params)
    }

    fn notify_serialized<P: Serialize>(
        &self,
        method: &str,
        params: Option<P>,
    ) -> Result<(), LspError> {
        if self.is_closed() {
            return Err(LspError::Disconnected {
                server_id: self.server_id.clone(),
                reason: "client transport already closed".to_owned(),
            });
        }
        let notif = BorrowedRpcNotification {
            jsonrpc: JSONRPC_VERSION,
            method,
            params,
        };
        let payload = serde_json::to_vec(&notif)?;
        self.outbound_tx
            .send(payload)
            .map_err(|_| LspError::Disconnected {
                server_id: self.server_id.clone(),
                reason: "outbound channel closed".to_owned(),
            })
    }

    /// Sends the LSP `initialize` request for `root_path`.
    pub async fn initialize(
        &self,
        root_path: &Path,
        initialization_options: Option<Value>,
    ) -> Result<InitializeResult, LspError> {
        let root_uri = path_to_file_uri(root_path)?;
        let workspace_name = root_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("workspace");
        let params = json!({
            "processId": std::process::id(),
            "clientInfo": {
                "name": "sonic-lsp",
                "version": env!("CARGO_PKG_VERSION"),
            },
            "rootUri": root_uri,
            "workspaceFolders": [{
                "uri": root_uri,
                "name": workspace_name,
            }],
            "initializationOptions": initialization_options,
            "capabilities": {
                "textDocument": {
                    "synchronization": { "didSave": true },
                    "definition": { "linkSupport": true },
                    "references": {},
                    "documentSymbol": { "hierarchicalDocumentSymbolSupport": true },
                    "rename": { "prepareSupport": true },
                    "codeAction": { "codeActionLiteralSupport": { "codeActionKind": { "valueSet": ["quickfix", "refactor", "source"] } } },
                    "hover": { "contentFormat": ["markdown", "plaintext"] },
                    "inlayHint": {},
                    "publishDiagnostics": { "relatedInformation": true }
                },
                "workspace": {
                    "symbol": {},
                    "workspaceFolders": true
                }
            }
        });

        let result: InitializeResult = self.request("initialize", params).await?;
        let pid = self
            .child
            .lock()
            .ok()
            .and_then(|c| c.as_ref().and_then(Child::id));
        self.telemetry.set_state(ServerState::Running, pid);
        Ok(result)
    }

    /// Sends the LSP `initialized` notification.
    pub fn initialized(&self) -> Result<(), LspError> {
        self.notify("initialized", Some(json!({})))
    }

    /// Sends `textDocument/didOpen` without cloning `text` into intermediate JSON values.
    pub fn did_open(
        &self,
        uri: &str,
        language_id: &str,
        version: i32,
        text: &str,
    ) -> Result<(), LspError> {
        self.notify_serialized(
            "textDocument/didOpen",
            Some(BorrowedDidOpenParams {
                text_document: BorrowedTextDocumentItem {
                    uri,
                    language_id,
                    version,
                    text,
                },
            }),
        )
    }

    /// Sends full-document `textDocument/didChange` without cloning `text` into intermediate JSON values.
    pub fn did_change(&self, uri: &str, version: i32, text: &str) -> Result<(), LspError> {
        self.notify_serialized(
            "textDocument/didChange",
            Some(BorrowedDidChangeParams {
                text_document: BorrowedVersionedDocId { uri, version },
                content_changes: [BorrowedContentChange { text }],
            }),
        )
    }

    /// Queries `textDocument/definition` and normalizes single `Location`, `Location[]`, or `LocationLink[]`.
    pub async fn definition(
        &self,
        uri: &str,
        position: Position,
    ) -> Result<Vec<Location>, LspError> {
        let raw = self
            .request_raw(
                "textDocument/definition",
                Some(json!({
                    "textDocument": TextDocumentIdentifier { uri: uri.to_owned() },
                    "position": position,
                })),
            )
            .await?;

        parse_locations(raw)
    }

    /// Queries `textDocument/references`.
    pub async fn references(
        &self,
        uri: &str,
        position: Position,
        include_declaration: bool,
    ) -> Result<Vec<Location>, LspError> {
        let raw = self
            .request_raw(
                "textDocument/references",
                Some(json!({
                    "textDocument": TextDocumentIdentifier { uri: uri.to_owned() },
                    "position": position,
                    "context": { "includeDeclaration": include_declaration },
                })),
            )
            .await?;

        if raw.is_null() {
            return Ok(Vec::new());
        }
        Ok(serde_json::from_value(raw)?)
    }

    /// Queries `textDocument/documentSymbol`, normalizing both hierarchical `DocumentSymbol[]` and flat `SymbolInformation[]`.
    pub async fn document_symbol(&self, uri: &str) -> Result<Vec<DocumentSymbol>, LspError> {
        let raw = self
            .request_raw(
                "textDocument/documentSymbol",
                Some(json!({
                    "textDocument": TextDocumentIdentifier { uri: uri.to_owned() },
                })),
            )
            .await?;

        if raw.is_null() {
            return Ok(Vec::new());
        }
        let Some(first) = raw.as_array().and_then(|arr| arr.first()) else {
            return Ok(Vec::new());
        };
        let is_flat = first.get("location").is_some() && first.get("selectionRange").is_none();
        if !is_flat {
            return Ok(serde_json::from_value::<Vec<DocumentSymbol>>(raw)?);
        }
        let flat: Vec<SymbolInformation> = serde_json::from_value(raw)?;
        Ok(flat
            .into_iter()
            .map(|sym| DocumentSymbol {
                name: sym.name,
                detail: sym.container_name,
                kind: sym.kind,
                range: sym.location.range,
                selection_range: sym.location.range,
                children: Vec::new(),
            })
            .collect())
    }

    /// Queries `workspace/symbol`.
    pub async fn workspace_symbol(&self, query: &str) -> Result<Vec<SymbolInformation>, LspError> {
        let raw = self
            .request_raw("workspace/symbol", Some(json!({ "query": query })))
            .await?;
        if raw.is_null() {
            return Ok(Vec::new());
        }
        Ok(serde_json::from_value(raw)?)
    }

    /// Queries `textDocument/rename`.
    pub async fn rename(
        &self,
        uri: &str,
        position: Position,
        new_name: &str,
    ) -> Result<Option<WorkspaceEdit>, LspError> {
        let raw = self
            .request_raw(
                "textDocument/rename",
                Some(json!({
                    "textDocument": TextDocumentIdentifier { uri: uri.to_owned() },
                    "position": position,
                    "newName": new_name,
                })),
            )
            .await?;
        if raw.is_null() {
            return Ok(None);
        }
        Ok(Some(serde_json::from_value(raw)?))
    }

    /// Queries `textDocument/codeAction`.
    pub async fn code_action(
        &self,
        uri: &str,
        range: Range,
        diagnostics: Vec<LspDiagnostic>,
    ) -> Result<Vec<CodeAction>, LspError> {
        let raw = self
            .request_raw(
                "textDocument/codeAction",
                Some(json!({
                    "textDocument": TextDocumentIdentifier { uri: uri.to_owned() },
                    "range": range,
                    "context": { "diagnostics": diagnostics },
                })),
            )
            .await?;
        if raw.is_null() {
            return Ok(Vec::new());
        }
        Ok(serde_json::from_value(raw)?)
    }

    /// Queries `textDocument/hover`.
    pub async fn hover(&self, uri: &str, position: Position) -> Result<Option<Hover>, LspError> {
        let raw = self
            .request_raw(
                "textDocument/hover",
                Some(json!({
                    "textDocument": TextDocumentIdentifier { uri: uri.to_owned() },
                    "position": position,
                })),
            )
            .await?;
        if raw.is_null() {
            return Ok(None);
        }
        Ok(Some(serde_json::from_value(raw)?))
    }

    /// Queries `textDocument/inlayHint`.
    pub async fn inlay_hint(&self, uri: &str, range: Range) -> Result<Vec<InlayHint>, LspError> {
        let raw = self
            .request_raw(
                "textDocument/inlayHint",
                Some(json!({
                    "textDocument": TextDocumentIdentifier { uri: uri.to_owned() },
                    "range": range,
                })),
            )
            .await?;
        if raw.is_null() {
            return Ok(Vec::new());
        }
        Ok(serde_json::from_value(raw)?)
    }

    /// Gracefully shuts down the language server (`shutdown` request followed by `exit` notification).
    pub async fn shutdown(&self) -> Result<(), LspError> {
        let _ = self.request_raw("shutdown", None).await;
        let _ = self.notify("exit", None);
        self.telemetry.set_state(ServerState::Stopped, None);
        if let Ok(mut guard) = self.child.lock()
            && let Some(mut child) = guard.take()
        {
            let _ = child.start_kill();
        }
        Ok(())
    }
}

fn dispatch_incoming(
    body: &[u8],
    pending: &PendingMap,
    diagnostics: &DiagnosticsCache,
    diag_tx: &broadcast::Sender<PublishDiagnosticsParams>,
    notif_tx: &broadcast::Sender<JsonRpcNotification>,
    telemetry: &LspTelemetry,
) {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return;
    };

    // Response has an `id` and either `result` or `error` (and no `method`).
    if value.get("method").is_none() && value.get("id").is_some() {
        if let Ok(resp) = serde_json::from_value::<JsonRpcResponse>(value)
            && let Some(id) = resp.id.as_u64()
            && let Ok(mut guard) = pending.lock()
            && let Some(tx) = guard.remove(&id)
        {
            let outcome = match resp.error {
                Some(err) => Err(LspError::Rpc {
                    code: err.code,
                    message: err.message,
                    data: err.data,
                }),
                None => Ok(resp.result.unwrap_or(Value::Null)),
            };
            let _ = tx.send(outcome);
        }
        return;
    }

    // Server notification (has `method`, no `id`).
    if value.get("method").is_some()
        && value.get("id").is_none()
        && let Ok(mut notif) = serde_json::from_value::<JsonRpcNotification>(value)
    {
        telemetry.record_notification();
        if notif.method == "textDocument/publishDiagnostics" {
            let parsed_params = if notif_tx.receiver_count() == 0 {
                notif
                    .params
                    .take()
                    .and_then(|v| serde_json::from_value::<PublishDiagnosticsParams>(v).ok())
            } else {
                notif.params.as_ref().and_then(|v| {
                    serde_json::from_value::<PublishDiagnosticsParams>(v.clone()).ok()
                })
            };
            if let Some(params) = parsed_params {
                if let Ok(mut map) = diagnostics.write() {
                    map.insert(params.uri.clone(), params.diagnostics.clone());
                }
                let _ = diag_tx.send(params);
            }
        }
        if notif_tx.receiver_count() > 0 {
            let _ = notif_tx.send(notif);
        }
    }
}

fn parse_locations(raw: Value) -> Result<Vec<Location>, LspError> {
    if raw.is_null() {
        return Ok(Vec::new());
    }
    if raw.is_object() {
        if raw.get("targetUri").is_some() {
            if let Ok(link) = serde_json::from_value::<LocationLink>(raw) {
                return Ok(vec![Location {
                    uri: link.target_uri,
                    range: link.target_selection_range,
                }]);
            }
        } else if let Ok(loc) = serde_json::from_value::<Location>(raw) {
            return Ok(vec![loc]);
        }
        return Ok(Vec::new());
    }
    if raw.is_array() {
        let Some(first) = raw.as_array().and_then(|arr| arr.first()) else {
            return Ok(Vec::new());
        };
        if first.get("targetUri").is_some() {
            if let Ok(links) = serde_json::from_value::<Vec<LocationLink>>(raw) {
                return Ok(links
                    .into_iter()
                    .map(|link| Location {
                        uri: link.target_uri,
                        range: link.target_selection_range,
                    })
                    .collect());
            }
        } else if let Ok(locs) = serde_json::from_value::<Vec<Location>>(raw) {
            return Ok(locs);
        }
    }
    Ok(Vec::new())
}
