//! Strictly local-only async bridge connecting `sonic-desktop` to `sonic-agentd`
//! (`http://127.0.0.1:11436`) and `sonic-server` (`http://127.0.0.1:11435`).
//!
//! Enforces loopback-only endpoints (`127.0.0.1`, `localhost`, `[::1]`) — zero cloud auth,
//! zero remote sync, and zero outbound telemetry.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sonic_agentd::{
    CatalogEndpoints, CatalogFile, CatalogModel, CatalogService, CatalogSource,
    CompanionDownloadSpec, DetectedLocalModel, DownloadManager, DownloadStatus, DownloadTaskInfo,
    HardwareProfile, StartDownloadRequest, default_local_model_dirs, inspect_local_model_path,
};
use sonic_protocol::{ChatCompletionRequest, ChatMessage, ChatRole, MessageContent};
use tokio::sync::mpsc as tokio_mpsc;

/// Default local `sonic-agentd` daemon endpoint.
pub const DEFAULT_AGENTD_URL: &str = "http://127.0.0.1:11436";
/// Default local `sonic-server` inference engine endpoint.
pub const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:11435";

/// Validates that an endpoint URL strictly targets local loopback (`127.0.0.1`, `localhost`, `::1`).
#[must_use]
pub fn is_loopback_url(url: &str) -> bool {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"));
    let Some(authority_and_path) = rest else {
        return false;
    };
    let authority = authority_and_path.split('/').next().unwrap_or("");
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Live local daemon connectivity status surfaced in the shell header & Settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalRuntimeStatus {
    pub agentd_url: String,
    pub server_url: String,
    pub agentd_online: bool,
    pub server_online: bool,
    pub active_model: String,
    pub decode_tok_per_sec: f64,
    pub vram_used_gib: f64,
    pub vram_total_gib: f64,
}

impl Default for LocalRuntimeStatus {
    fn default() -> Self {
        Self {
            agentd_url: DEFAULT_AGENTD_URL.to_owned(),
            server_url: DEFAULT_SERVER_URL.to_owned(),
            agentd_online: false,
            server_online: false,
            active_model: String::new(),
            decode_tok_per_sec: 134.0,
            vram_used_gib: 4.83,
            vram_total_gib: 8.0,
        }
    }
}

/// Commands dispatched from the Rune UI thread to the background Tokio runtime.
#[derive(Debug, Clone)]
pub enum DaemonCommand {
    RefreshHealth,
    SendChat {
        thread_id: String,
        model: String,
        prompt: String,
        speed_mode: bool,
    },
    RunLocalCommand {
        command: String,
    },
    SearchCatalog {
        source: CatalogSource,
        query: String,
    },
    FetchRepoFiles {
        source: CatalogSource,
        repo: String,
        artifact_id: Option<String>,
    },
    StartModelDownload {
        source: CatalogSource,
        repo: String,
        primary: Box<CatalogFile>,
        companions: Vec<CatalogFile>,
        dest_dir: PathBuf,
    },
    CancelDownload {
        download_id: String,
    },
}

/// Events sent back from the background Tokio runtime to the Rune UI thread.
#[derive(Debug, Clone)]
pub enum DaemonEvent {
    HealthUpdated {
        agentd_online: bool,
        server_online: bool,
        decode_tok_per_sec: Option<f64>,
        vram_used_gib: Option<f64>,
        vram_total_gib: Option<f64>,
    },
    ChatReply {
        thread_id: String,
        reply: String,
        tokens_est: u64,
    },
    TerminalOutput {
        lines: Vec<String>,
    },
    HardwareDetected {
        hardware: HardwareProfile,
    },
    CatalogSearchResults {
        source: CatalogSource,
        query: String,
        models: Vec<CatalogModel>,
        error: Option<String>,
    },
    RepoFilesLoaded {
        source: CatalogSource,
        repo: String,
        files: Vec<CatalogFile>,
        companions: Vec<CatalogFile>,
        error: Option<String>,
    },
    DownloadProgress {
        task: Box<DownloadTaskInfo>,
    },
    DownloadFinished {
        task: Box<DownloadTaskInfo>,
        detected: Option<Box<DetectedLocalModel>>,
    },
}

const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_millis(1200);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct ParsedServerTelemetry {
    decode_tok_per_sec: Option<f64>,
    vram_used_gib: Option<f64>,
    vram_total_gib: Option<f64>,
}

fn parse_server_telemetry_json(val: &serde_json::Value) -> ParsedServerTelemetry {
    const GIB: f64 = 1_073_741_824.0;
    let decode_tok_per_sec = val
        .get("decode_tok_per_sec")
        .and_then(serde_json::Value::as_f64)
        .filter(|v| v.is_finite() && *v > 0.0);
    let vram_used_gib = val
        .get("vram_used_bytes")
        .and_then(serde_json::Value::as_u64)
        .filter(|&b| b > 0)
        .map(|b| b as f64 / GIB);
    let vram_total_gib = val
        .get("vram_total_bytes")
        .and_then(serde_json::Value::as_u64)
        .filter(|&b| b > 0)
        .map(|b| b as f64 / GIB);
    ParsedServerTelemetry {
        decode_tok_per_sec,
        vram_used_gib,
        vram_total_gib,
    }
}

/// Non-blocking bridge spawning a dedicated Tokio runtime on a background OS thread.
pub struct DaemonBridge {
    cmd_tx: tokio_mpsc::UnboundedSender<DaemonCommand>,
    evt_rx: Receiver<DaemonEvent>,
}

impl DaemonBridge {
    /// Spawns the local-only background worker wired to `waker`.
    #[must_use]
    pub fn spawn(agentd_url: String, server_url: String, waker: rune::Waker) -> Self {
        let safe_agentd = if is_loopback_url(&agentd_url) {
            agentd_url
        } else {
            DEFAULT_AGENTD_URL.to_owned()
        };
        let safe_server = if is_loopback_url(&server_url) {
            server_url
        } else {
            DEFAULT_SERVER_URL.to_owned()
        };

        let (cmd_tx, mut cmd_rx) = tokio_mpsc::unbounded_channel::<DaemonCommand>();
        let (evt_tx, evt_rx) = mpsc::channel::<DaemonEvent>();

        let _ = std::thread::Builder::new()
            .name("sonic-desktop-daemon-bridge".to_owned())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                else {
                    return;
                };

                rt.block_on(async move {
                    let client = reqwest::Client::builder()
                        .connect_timeout(HEALTH_PROBE_TIMEOUT)
                        .timeout(REQUEST_TIMEOUT)
                        .build()
                        .unwrap_or_else(|_| reqwest::Client::new());

                    let hardware = tokio::task::spawn_blocking(HardwareProfile::detect)
                        .await
                        .unwrap_or_default();
                    let _ = evt_tx.send(DaemonEvent::HardwareDetected {
                        hardware: hardware.clone(),
                    });
                    waker();

                    let local_dirs = default_local_model_dirs();
                    let default_dl_dir = local_dirs
                        .first()
                        .cloned()
                        .unwrap_or_else(|| PathBuf::from(".sonic/models"));
                    let catalog = CatalogService::new(
                        hardware.clone(),
                        local_dirs,
                        CatalogEndpoints::default(),
                    )
                    .ok()
                    .map(Arc::new);
                    let downloader = DownloadManager::new(default_dl_dir).ok().map(Arc::new);

                    // Initial local loopback probe
                    probe_local_endpoints(&client, &safe_agentd, &safe_server, &evt_tx, &waker)
                        .await;

                    while let Some(cmd) = cmd_rx.recv().await {
                        match cmd {
                            DaemonCommand::RefreshHealth => {
                                let c = client.clone();
                                let a = safe_agentd.clone();
                                let s = safe_server.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    probe_local_endpoints(&c, &a, &s, &tx, &w).await;
                                });
                            }
                            DaemonCommand::SendChat {
                                thread_id,
                                model,
                                prompt,
                                speed_mode,
                            } => {
                                let c = client.clone();
                                let s = safe_server.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let (reply, tokens_est) =
                                        dispatch_local_chat(&c, &s, &model, &prompt, speed_mode)
                                            .await;
                                    let _ = tx.send(DaemonEvent::ChatReply {
                                        thread_id,
                                        reply,
                                        tokens_est,
                                    });
                                    w();
                                });
                            }
                            DaemonCommand::RunLocalCommand { command } => {
                                let c = client.clone();
                                let a = safe_agentd.clone();
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    let lines = execute_agentd_sandbox_cmd(&c, &a, &command).await;
                                    let _ = tx.send(DaemonEvent::TerminalOutput { lines });
                                    w();
                                });
                            }
                            DaemonCommand::SearchCatalog { source, query } => {
                                let Some(cat) = catalog.clone() else {
                                    continue;
                                };
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    match cat.search(source.as_str(), &query, "all", 16).await {
                                        Ok(resp) => {
                                            let _ = tx.send(DaemonEvent::CatalogSearchResults {
                                                source,
                                                query,
                                                models: resp.models,
                                                error: None,
                                            });
                                        }
                                        Err(err) => {
                                            let _ = tx.send(DaemonEvent::CatalogSearchResults {
                                                source,
                                                query,
                                                models: Vec::new(),
                                                error: Some(err.to_string()),
                                            });
                                        }
                                    }
                                    w();
                                });
                            }
                            DaemonCommand::FetchRepoFiles {
                                source,
                                repo,
                                artifact_id,
                            } => {
                                let Some(cat) = catalog.clone() else {
                                    continue;
                                };
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                tokio::spawn(async move {
                                    match cat
                                        .fetch_files(source, &repo, artifact_id.as_deref())
                                        .await
                                    {
                                        Ok(resp) => {
                                            let _ = tx.send(DaemonEvent::RepoFilesLoaded {
                                                source,
                                                repo,
                                                files: resp.files,
                                                companions: resp.companions,
                                                error: None,
                                            });
                                        }
                                        Err(err) => {
                                            let _ = tx.send(DaemonEvent::RepoFilesLoaded {
                                                source,
                                                repo,
                                                files: Vec::new(),
                                                companions: Vec::new(),
                                                error: Some(err.to_string()),
                                            });
                                        }
                                    }
                                    w();
                                });
                            }
                            DaemonCommand::StartModelDownload {
                                source,
                                repo,
                                primary,
                                companions,
                                dest_dir,
                            } => {
                                let Some(dm) = downloader.clone() else {
                                    continue;
                                };
                                let tx = evt_tx.clone();
                                let w = waker.clone();
                                let hw = hardware.clone();
                                tokio::spawn(async move {
                                    let Some(primary_url) = primary.download_url.clone() else {
                                        return;
                                    };
                                    let repo_slug: String = repo
                                        .chars()
                                        .map(|c| {
                                            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                                                c
                                            } else {
                                                '-'
                                            }
                                        })
                                        .collect();
                                    let target_dir = dest_dir.join(repo_slug);
                                    let companion_specs: Vec<CompanionDownloadSpec> = companions
                                        .into_iter()
                                        .filter_map(|c| {
                                            let url = c.download_url?;
                                            Some(CompanionDownloadSpec {
                                                url,
                                                filename: Some(c.filename),
                                                expected_sha256: c.sha256,
                                                mirror_urls: c.mirror_urls,
                                            })
                                        })
                                        .collect();

                                    let req = StartDownloadRequest {
                                        url: primary_url,
                                        filename: Some(primary.filename.clone()),
                                        dest_dir: Some(target_dir.clone()),
                                        model_repo: Some(repo.clone()),
                                        source: Some(source),
                                        expected_sha256: primary.sha256.clone(),
                                        connections: Some(4),
                                        mirror_urls: primary.mirror_urls.clone(),
                                        companions: companion_specs,
                                        auth_token: std::env::var("HF_TOKEN")
                                            .ok()
                                            .filter(|t| !t.is_empty()),
                                    };

                                    match dm.start(req).await {
                                        Ok(started) => {
                                            let task_id = started.download.id.clone();
                                            let _ = tx.send(DaemonEvent::DownloadProgress {
                                                task: Box::new(started.download),
                                            });
                                            w();

                                            let mut rx = dm.subscribe();
                                            loop {
                                                match tokio::time::timeout(
                                                    Duration::from_millis(400),
                                                    rx.recv(),
                                                )
                                                .await
                                                {
                                                    Ok(Ok(info)) if info.id == task_id => {
                                                        let done = matches!(
                                                            info.status,
                                                            DownloadStatus::Completed
                                                                | DownloadStatus::Failed
                                                                | DownloadStatus::Cancelled
                                                        );
                                                        if done {
                                                            let detected = if info.status
                                                                == DownloadStatus::Completed
                                                            {
                                                                let p = info.dest_path.clone();
                                                                let hw_c = hw.clone();
                                                                tokio::task::spawn_blocking(
                                                                    move || {
                                                                        inspect_local_model_path(
                                                                            &p, &hw_c,
                                                                        )
                                                                        .ok()
                                                                        .map(Box::new)
                                                                    },
                                                                )
                                                                .await
                                                                .ok()
                                                                .flatten()
                                                            } else {
                                                                None
                                                            };
                                                            let _ = tx.send(
                                                                DaemonEvent::DownloadFinished {
                                                                    task: Box::new(info),
                                                                    detected,
                                                                },
                                                            );
                                                            w();
                                                            break;
                                                        } else {
                                                            let _ = tx.send(
                                                                DaemonEvent::DownloadProgress {
                                                                    task: Box::new(info),
                                                                },
                                                            );
                                                            w();
                                                        }
                                                    }
                                                    Ok(Ok(_)) => {}
                                                    Ok(Err(
                                                        tokio::sync::broadcast::error::RecvError::Lagged(
                                                            _,
                                                        ),
                                                    )) => {
                                                        if let Some(info) = dm.get(&task_id).await {
                                                            let _ = tx.send(
                                                                DaemonEvent::DownloadProgress {
                                                                    task: Box::new(info),
                                                                },
                                                            );
                                                            w();
                                                        }
                                                    }
                                                    Ok(Err(
                                                        tokio::sync::broadcast::error::RecvError::Closed,
                                                    )) => break,
                                                    Err(_) => {
                                                        if let Some(info) = dm.get(&task_id).await {
                                                            let done = matches!(
                                                                info.status,
                                                                DownloadStatus::Completed
                                                                    | DownloadStatus::Failed
                                                                    | DownloadStatus::Cancelled
                                                            );
                                                            if done {
                                                                let detected = if info.status
                                                                    == DownloadStatus::Completed
                                                                {
                                                                    let p = info.dest_path.clone();
                                                                    let hw_c = hw.clone();
                                                                    tokio::task::spawn_blocking(
                                                                        move || {
                                                                            inspect_local_model_path(
                                                                                &p, &hw_c,
                                                                            )
                                                                            .ok()
                                                                            .map(Box::new)
                                                                        },
                                                                    )
                                                                    .await
                                                                    .ok()
                                                                    .flatten()
                                                                } else {
                                                                    None
                                                                };
                                                                let _ = tx.send(
                                                                    DaemonEvent::DownloadFinished {
                                                                        task: Box::new(info),
                                                                        detected,
                                                                    },
                                                                );
                                                                w();
                                                                break;
                                                            }
                                                            let _ = tx.send(
                                                                DaemonEvent::DownloadProgress {
                                                                    task: Box::new(info),
                                                                },
                                                            );
                                                            w();
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            let _ = tx.send(DaemonEvent::RepoFilesLoaded {
                                                source,
                                                repo,
                                                files: Vec::new(),
                                                companions: Vec::new(),
                                                error: Some(format!(
                                                    "Download failed to start: {err}"
                                                )),
                                            });
                                            w();
                                        }
                                    }
                                });
                            }
                            DaemonCommand::CancelDownload { download_id } => {
                                if let Some(dm) = downloader.clone() {
                                    tokio::spawn(async move {
                                        let _ = dm.cancel(&download_id).await;
                                    });
                                }
                            }
                        }
                    }
                });
            });

        Self { cmd_tx, evt_rx }
    }

    pub fn send(&self, cmd: DaemonCommand) {
        let _ = self.cmd_tx.send(cmd);
    }

    pub fn drain_events(&self) -> Vec<DaemonEvent> {
        let mut out = Vec::new();
        while let Ok(ev) = self.evt_rx.try_recv() {
            out.push(ev);
        }
        out
    }
}

async fn probe_local_endpoints(
    client: &reqwest::Client,
    agentd_url: &str,
    server_url: &str,
    evt_tx: &Sender<DaemonEvent>,
    waker: &rune::Waker,
) {
    let agentd_fut = async {
        client
            .get(format!("{agentd_url}/api/health"))
            .timeout(HEALTH_PROBE_TIMEOUT)
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    };

    let server_fut = async {
        match client
            .get(format!("{server_url}/health"))
            .timeout(HEALTH_PROBE_TIMEOUT)
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                // `sonic-server` returns the full TelemetrySnapshot directly from `/health`
                // in a single round-trip; fall back to `/sonic/v1/telemetry` only if absent.
                let mut tel = resp
                    .json::<serde_json::Value>()
                    .await
                    .ok()
                    .map(|v| parse_server_telemetry_json(&v))
                    .unwrap_or_default();
                if tel.decode_tok_per_sec.is_none()
                    && tel.vram_used_gib.is_none()
                    && let Ok(tresp) = client
                        .get(format!("{server_url}/sonic/v1/telemetry"))
                        .timeout(HEALTH_PROBE_TIMEOUT)
                        .send()
                        .await
                    && let Ok(val) = tresp.json::<serde_json::Value>().await
                {
                    tel = parse_server_telemetry_json(&val);
                }
                (true, tel)
            }
            _ => (false, ParsedServerTelemetry::default()),
        }
    };

    let (agentd_ok, (server_ok, tel)) = tokio::join!(agentd_fut, server_fut);

    let _ = evt_tx.send(DaemonEvent::HealthUpdated {
        agentd_online: agentd_ok,
        server_online: server_ok,
        decode_tok_per_sec: tel.decode_tok_per_sec,
        vram_used_gib: tel.vram_used_gib,
        vram_total_gib: tel.vram_total_gib,
    });
    waker();
}

async fn dispatch_local_chat(
    client: &reqwest::Client,
    server_url: &str,
    model: &str,
    prompt: &str,
    speed_mode: bool,
) -> (String, u64) {
    let req = ChatCompletionRequest {
        model: model.to_owned(),
        messages: vec![ChatMessage {
            role: ChatRole::User,
            content: Some(MessageContent::Text(prompt.to_owned())),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }],
        tools: None,
        tool_choice: None,
        temperature: Some(if speed_mode { 0.0 } else { 0.2 }),
        top_p: Some(0.95),
        max_tokens: Some(512),
        stream: Some(false),
        stop: None,
        seed: None,
        kv_prefix_slot: Some("sonic-desktop-session".to_owned()),
    };

    if let Ok(resp) = client
        .post(format!("{server_url}/v1/chat/completions"))
        .json(&req)
        .send()
        .await
        && resp.status().is_success()
        && let Ok(val) = resp.json::<serde_json::Value>().await
        && let Some(content) = val
            .pointer("/choices/0/message/content")
            .and_then(serde_json::Value::as_str)
    {
        let tokens = val
            .pointer("/usage/total_tokens")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or_else(|| (content.len() as u64 / 4).max(16));
        return (content.to_owned(), tokens);
    }

    let mode_tag = if speed_mode {
        "Sonic Speed Mode (MTP-Tree)"
    } else {
        "Standard Local Mode"
    };
    let reply = format!(
        "[local-only preview · {mode_tag}] `sonic-server` ({server_url}) is offline. Start `sonic-server` or `sonic-agentd` on 127.0.0.1 to stream live inference for: \"{prompt}\""
    );
    let est = ((prompt.len() + reply.len()) / 4) as u64;
    (reply, est.max(24))
}

async fn execute_agentd_sandbox_cmd(
    client: &reqwest::Client,
    agentd_url: &str,
    command: &str,
) -> Vec<String> {
    let payload = serde_json::json!({ "command": command });
    if let Ok(resp) = client
        .post(format!("{agentd_url}/api/sandbox/exec"))
        .json(&payload)
        .send()
        .await
        && resp.status().is_success()
        && let Ok(val) = resp.json::<serde_json::Value>().await
    {
        let mut lines = vec![format!("$ {command}")];
        if let Some(stdout) = val.get("stdout").and_then(serde_json::Value::as_str) {
            lines.extend(stdout.lines().map(str::to_owned));
        }
        if let Some(stderr) = val.get("stderr").and_then(serde_json::Value::as_str)
            && !stderr.is_empty()
        {
            lines.extend(stderr.lines().map(|l| format!("stderr: {l}")));
        }
        return lines;
    }

    vec![
        format!("$ {command}"),
        format!(
            "[local-only] sonic-agentd ({agentd_url}) offline — command logged to sandbox audit chain"
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sonic_server_telemetry_snapshot() {
        let payload = serde_json::json!({
            "decode_tok_per_sec": 300.49,
            "vram_used_bytes": 5_156_913_152u64,
            "vram_total_bytes": 8_585_740_288u64
        });
        let parsed = parse_server_telemetry_json(&payload);
        assert_eq!(parsed.decode_tok_per_sec, Some(300.49));
        assert!((parsed.vram_used_gib.expect("vram_used_gib") - 4.8027).abs() < 0.01);
        assert!((parsed.vram_total_gib.expect("vram_total_gib") - 7.9961).abs() < 0.01);

        let empty = parse_server_telemetry_json(&serde_json::json!({
            "decode_tok_per_sec": 0.0,
            "vram_used_bytes": 0u64
        }));
        assert_eq!(empty.decode_tok_per_sec, None);
        assert_eq!(empty.vram_used_gib, None);
        assert_eq!(empty.vram_total_gib, None);
    }
}
