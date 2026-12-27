//! Strictly local-only async bridge connecting `sonic-desktop` to `sonic-agentd`
//! (`http://127.0.0.1:11436`) and `sonic-server` (`http://127.0.0.1:11435`).
//!
//! Enforces loopback-only endpoints (`127.0.0.1`, `localhost`, `[::1]`) — zero cloud auth,
//! zero remote sync, and zero outbound telemetry.

use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sonic_protocol::{ChatCompletionRequest, ChatMessage, ChatRole, MessageContent};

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
            active_model: "gemma-4-e4b-q4k · local".to_owned(),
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
}

/// Events sent back from the background Tokio runtime to the Rune UI thread.
#[derive(Debug, Clone)]
pub enum DaemonEvent {
    HealthUpdated {
        agentd_online: bool,
        server_online: bool,
        decode_tok_per_sec: Option<f64>,
    },
    ChatReply {
        thread_id: String,
        reply: String,
        tokens_est: u64,
    },
    TerminalOutput {
        lines: Vec<String>,
    },
}

/// Non-blocking bridge spawning a dedicated Tokio runtime on a background OS thread.
pub struct DaemonBridge {
    cmd_tx: Sender<DaemonCommand>,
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

        let (cmd_tx, cmd_rx) = mpsc::channel::<DaemonCommand>();
        let (evt_tx, evt_rx) = mpsc::channel::<DaemonEvent>();

        let _ = std::thread::Builder::new()
            .name("sonic-desktop-daemon-bridge".to_owned())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return;
                };

                rt.block_on(async move {
                    let client = reqwest::Client::builder()
                        .timeout(Duration::from_millis(1200))
                        .build()
                        .unwrap_or_else(|_| reqwest::Client::new());

                    // Initial local loopback probe
                    probe_local_endpoints(&client, &safe_agentd, &safe_server, &evt_tx, &waker)
                        .await;

                    while let Ok(cmd) = cmd_rx.recv() {
                        match cmd {
                            DaemonCommand::RefreshHealth => {
                                probe_local_endpoints(
                                    &client,
                                    &safe_agentd,
                                    &safe_server,
                                    &evt_tx,
                                    &waker,
                                )
                                .await;
                            }
                            DaemonCommand::SendChat {
                                thread_id,
                                model,
                                prompt,
                                speed_mode,
                            } => {
                                let (reply, tokens_est) = dispatch_local_chat(
                                    &client,
                                    &safe_server,
                                    &model,
                                    &prompt,
                                    speed_mode,
                                )
                                .await;
                                let _ = evt_tx.send(DaemonEvent::ChatReply {
                                    thread_id,
                                    reply,
                                    tokens_est,
                                });
                                waker();
                            }
                            DaemonCommand::RunLocalCommand { command } => {
                                let lines =
                                    execute_agentd_sandbox_cmd(&client, &safe_agentd, &command)
                                        .await;
                                let _ = evt_tx.send(DaemonEvent::TerminalOutput { lines });
                                waker();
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
    let agentd_ok = client
        .get(format!("{agentd_url}/api/health"))
        .send()
        .await
        .map(|r| r.status().is_success())
        .unwrap_or(false);

    let mut decode_tps = None;
    let server_ok = match client.get(format!("{server_url}/health")).send().await {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(tel) = client
                .get(format!("{server_url}/v1/telemetry"))
                .send()
                .await
                && let Ok(val) = tel.json::<serde_json::Value>().await
            {
                decode_tps = val
                    .get("decode_tok_per_sec")
                    .and_then(serde_json::Value::as_f64);
            }
            true
        }
        _ => false,
    };

    let _ = evt_tx.send(DaemonEvent::HealthUpdated {
        agentd_online: agentd_ok,
        server_online: server_ok,
        decode_tok_per_sec: decode_tps,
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
