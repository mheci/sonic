//! Non-blocking background Tokio bridge to `sonic-server` via `sonic_protocol::EngineClient`.
//!
//! All IPC Named Pipe / Unix socket calls, HTTP/SSE chat streams, model loads, KV persistence,
//! benchmarks, and 60 Hz telemetry polling run strictly on a dedicated background Tokio worker
//! thread and wake Rune's GPU render thread via `rune::Waker` + lock-free channels.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::StreamExt;
use sonic_protocol::{
    BenchRequest, BenchmarkResult, ChatCompletionRequest, ChatMessage, ChatRole, EngineClient,
    EngineClientConfig, KVCacheDType, KvPersistRequest, KvPersistResponse, LoadModelRequest,
    LoadModelResponse, MemoryTierMode, MessageContent, ServerProcess, TelemetrySnapshot,
};

/// Default local Gemma 4 E4B model directory on the reference workstation.
pub const DEFAULT_MODEL_DIR: &str = r"C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat";
pub const DEFAULT_MODEL_GGUF: &str = r"C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf";
pub const DEFAULT_MMPROJ_GGUF: &str =
    r"C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\mmproj-model-bf16.gguf";
pub const DEFAULT_MTP_GGUF: &str =
    r"C:\Users\mah\GUFFs\Huihui-gemma-4-E4B-it-qat\mtp-ggml-model-bf16.gguf";

/// Commands dispatched from the Rune UI thread to the background Tokio engine worker.
#[derive(Debug, Clone)]
pub enum EngineCommand {
    Connect,
    SpawnServer {
        binary: Option<PathBuf>,
        args: Vec<String>,
    },
    ShutdownServer,
    LoadModel(LoadModelRequest),
    UnloadModel,
    KvSave(KvPersistRequest),
    KvLoad(KvPersistRequest),
    RunBenchmark(BenchRequest),
    RunBenchmarkScript {
        workspace_root: PathBuf,
    },
    StreamChat {
        model: String,
        messages: Vec<ChatMessage>,
        kv_prefix_slot: Option<String>,
    },
    SetPollingEnabled(bool),
}

/// Asynchronous events streamed from the background Tokio worker back to Rune's `poll` loop.
#[derive(Debug, Clone)]
pub enum EngineEvent {
    ConnectionState {
        connected: bool,
        ipc_available: bool,
        status: String,
    },
    Telemetry(TelemetrySnapshot),
    ModelLoaded(Result<LoadModelResponse, String>),
    ModelUnloaded(Result<(), String>),
    KvPersist(Result<KvPersistResponse, String>),
    BenchmarkDone(Result<BenchmarkResult, String>),
    BenchmarkScriptDone(Result<String, String>),
    ChatToken {
        delta: String,
    },
    ChatFinished {
        error: Option<String>,
    },
}

/// Non-blocking handle owned by `SonicApp`. Never performs blocking I/O on the UI thread.
pub struct EngineBridge {
    cmd_tx: Option<Sender<EngineCommand>>,
    evt_rx: Option<Receiver<EngineEvent>>,
    waker: Arc<Mutex<Option<rune::Waker>>>,
}

impl EngineBridge {
    /// Creates an inactive bridge for deterministic headless tests (no background threads spawned).
    #[must_use]
    pub fn headless() -> Self {
        Self {
            cmd_tx: None,
            evt_rx: None,
            waker: Arc::new(Mutex::new(None)),
        }
    }

    /// Spawns the dedicated background Tokio worker thread for live IPC + HTTP/SSE communication.
    #[must_use]
    pub fn spawn(config: EngineClientConfig) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<EngineCommand>();
        let (evt_tx, evt_rx) = mpsc::channel::<EngineEvent>();
        let waker: Arc<Mutex<Option<rune::Waker>>> = Arc::new(Mutex::new(None));
        let waker_bg = Arc::clone(&waker);

        let _ = thread::Builder::new()
            .name("sonic-engine-bridge".to_owned())
            .spawn(move || {
                let rt = match tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(2)
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        let _ = evt_tx.send(EngineEvent::ConnectionState {
                            connected: false,
                            ipc_available: false,
                            status: format!("Tokio worker init failed: {err}"),
                        });
                        return;
                    }
                };
                rt.block_on(worker_loop(config, cmd_rx, evt_tx, waker_bg));
            });

        Self {
            cmd_tx: Some(cmd_tx),
            evt_rx: Some(evt_rx),
            waker,
        }
    }

    /// Registers Rune's `Waker` so background telemetry & token streams trigger immediate repaints.
    pub fn attach_waker(&self, waker: rune::Waker) {
        if let Ok(mut slot) = self.waker.lock() {
            *slot = Some(waker);
        }
    }

    /// Enqueues an engine command without blocking.
    pub fn send(&self, cmd: EngineCommand) {
        if let Some(tx) = &self.cmd_tx {
            let _ = tx.send(cmd);
        }
    }

    /// Drains all pending engine events ready for the current frame.
    pub fn drain_events(&self) -> Vec<EngineEvent> {
        let mut out = Vec::new();
        if let Some(rx) = &self.evt_rx {
            while let Ok(evt) = rx.try_recv() {
                out.push(evt);
            }
        }
        out
    }

    /// Builds a default `LoadModelRequest` targeting `Huihui-gemma-4-E4B-it-qat`.
    #[must_use]
    pub fn default_load_request(
        model_path: &str,
        tier_mode: MemoryTierMode,
        kv_dtype: KVCacheDType,
        mmproj_enabled: bool,
        mtp_enabled: bool,
    ) -> LoadModelRequest {
        LoadModelRequest {
            model_path: model_path.to_owned(),
            mmproj_path: mmproj_enabled.then(|| DEFAULT_MMPROJ_GGUF.to_owned()),
            mtp_path: mtp_enabled.then(|| DEFAULT_MTP_GGUF.to_owned()),
            tier_mode,
            kv_dtype,
            context_length: 8192,
            enable_cuda_graphs: true,
        }
    }
}

fn wake_ui(waker: &Arc<Mutex<Option<rune::Waker>>>) {
    if let Ok(guard) = waker.lock()
        && let Some(w) = guard.as_ref()
    {
        w();
    }
}

fn emit(evt_tx: &Sender<EngineEvent>, waker: &Arc<Mutex<Option<rune::Waker>>>, event: EngineEvent) {
    let _ = evt_tx.send(event);
    wake_ui(waker);
}

async fn worker_loop(
    config: EngineClientConfig,
    cmd_rx: Receiver<EngineCommand>,
    evt_tx: Sender<EngineEvent>,
    waker: Arc<Mutex<Option<rune::Waker>>>,
) {
    let client = match EngineClient::new(config) {
        Ok(c) => c,
        Err(err) => {
            emit(
                &evt_tx,
                &waker,
                EngineEvent::ConnectionState {
                    connected: false,
                    ipc_available: false,
                    status: format!("EngineClient error: {err}"),
                },
            );
            return;
        }
    };

    let mut child: Option<ServerProcess> = None;
    let mut connected = false;
    let mut polling_enabled = true;
    // 60 Hz cadence when connected (~16ms), slower health check when offline so we never burn CPU.
    let mut tick = tokio::time::interval(Duration::from_millis(16));
    let mut offline_backoff_ticks: u32 = 0;

    loop {
        tick.tick().await;

        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                EngineCommand::Connect => match client.health().await {
                    Ok(health) => {
                        connected = health.ok;
                        emit(
                            &evt_tx,
                            &waker,
                            EngineEvent::ConnectionState {
                                connected: health.ok,
                                ipc_available: health.ipc_available,
                                status: if health.ipc_available {
                                    "Connected (Binary IPC)".to_owned()
                                } else {
                                    "Connected (HTTP/SSE)".to_owned()
                                },
                            },
                        );
                    }
                    Err(err) => {
                        connected = false;
                        emit(
                            &evt_tx,
                            &waker,
                            EngineEvent::ConnectionState {
                                connected: false,
                                ipc_available: false,
                                status: format!("Offline ({err})"),
                            },
                        );
                    }
                },
                EngineCommand::SpawnServer { binary, args } => {
                    let mut cfg = client.config().clone();
                    if let Some(bin) = binary {
                        cfg.server_binary = Some(bin);
                    }
                    if !args.is_empty() {
                        cfg.server_args = args;
                    }
                    match EngineClient::new(cfg).and_then(|c| c.spawn_server()) {
                        Ok(proc_handle) => {
                            child = Some(proc_handle);
                            emit(
                                &evt_tx,
                                &waker,
                                EngineEvent::ConnectionState {
                                    connected: false,
                                    ipc_available: false,
                                    status: "Spawning sonic-server...".to_owned(),
                                },
                            );
                            match client.wait_for_healthy(Duration::from_secs(5)).await {
                                Ok(health) => {
                                    connected = health.ok;
                                    emit(
                                        &evt_tx,
                                        &waker,
                                        EngineEvent::ConnectionState {
                                            connected: health.ok,
                                            ipc_available: health.ipc_available,
                                            status: "sonic-server online".to_owned(),
                                        },
                                    );
                                }
                                Err(err) => {
                                    emit(
                                        &evt_tx,
                                        &waker,
                                        EngineEvent::ConnectionState {
                                            connected: false,
                                            ipc_available: false,
                                            status: format!("Server startup timeout: {err}"),
                                        },
                                    );
                                }
                            }
                        }
                        Err(err) => {
                            emit(
                                &evt_tx,
                                &waker,
                                EngineEvent::ConnectionState {
                                    connected: false,
                                    ipc_available: false,
                                    status: format!("Spawn failed: {err}"),
                                },
                            );
                        }
                    }
                }
                EngineCommand::ShutdownServer => {
                    if let Some(mut proc_handle) = child.take() {
                        let _ = proc_handle.shutdown().await;
                    }
                    connected = false;
                    emit(
                        &evt_tx,
                        &waker,
                        EngineEvent::ConnectionState {
                            connected: false,
                            ipc_available: false,
                            status: "sonic-server stopped".to_owned(),
                        },
                    );
                }
                EngineCommand::LoadModel(req) => {
                    let res = client.load_model(&req).await.map_err(|e| e.to_string());
                    emit(&evt_tx, &waker, EngineEvent::ModelLoaded(res));
                }
                EngineCommand::UnloadModel => {
                    let res = client.unload_model().await.map_err(|e| e.to_string());
                    emit(&evt_tx, &waker, EngineEvent::ModelUnloaded(res));
                }
                EngineCommand::KvSave(req) => {
                    let res = client.kv_save(&req).await.map_err(|e| e.to_string());
                    emit(&evt_tx, &waker, EngineEvent::KvPersist(res));
                }
                EngineCommand::KvLoad(req) => {
                    let res = client.kv_load(&req).await.map_err(|e| e.to_string());
                    emit(&evt_tx, &waker, EngineEvent::KvPersist(res));
                }
                EngineCommand::RunBenchmark(req) => {
                    let client_bg = client.clone();
                    let tx_bg = evt_tx.clone();
                    let waker_bg = Arc::clone(&waker);
                    tokio::spawn(async move {
                        let res = client_bg
                            .run_benchmark(&req)
                            .await
                            .map_err(|e| e.to_string());
                        emit(&tx_bg, &waker_bg, EngineEvent::BenchmarkDone(res));
                    });
                }
                EngineCommand::RunBenchmarkScript { workspace_root } => {
                    let tx_bg = evt_tx.clone();
                    let waker_bg = Arc::clone(&waker);
                    tokio::spawn(async move {
                        let script = workspace_root.join("scripts").join("run-benchmarks.ps1");
                        let shell = if cfg!(windows) { "powershell" } else { "pwsh" };
                        let out = tokio::process::Command::new(shell)
                            .current_dir(&workspace_root)
                            .args([
                                "-NoProfile",
                                "-ExecutionPolicy",
                                "Bypass",
                                "-File",
                                &script.to_string_lossy(),
                                "-Target",
                                "sonic",
                                "-ReuseLlamaBaseline",
                            ])
                            .output()
                            .await;
                        let result = match out {
                            Ok(output) if output.status.success() => Ok(format!(
                                "scripts/run-benchmarks.ps1 completed cleanly (exit 0, {} bytes output)",
                                output.stdout.len()
                            )),
                            Ok(output) => {
                                let stderr = String::from_utf8_lossy(&output.stderr);
                                let tail = stderr.lines().last().unwrap_or("non-zero exit");
                                Err(format!(
                                    "scripts/run-benchmarks.ps1 exited with {:?}: {tail}",
                                    output.status.code()
                                ))
                            }
                            Err(err) => Err(format!(
                                "failed to invoke scripts/run-benchmarks.ps1: {err}"
                            )),
                        };
                        emit(&tx_bg, &waker_bg, EngineEvent::BenchmarkScriptDone(result));
                    });
                }
                EngineCommand::StreamChat {
                    model,
                    messages,
                    kv_prefix_slot,
                } => {
                    let client_bg = client.clone();
                    let tx_bg = evt_tx.clone();
                    let waker_bg = Arc::clone(&waker);
                    tokio::spawn(async move {
                        let req = ChatCompletionRequest {
                            model,
                            messages,
                            tools: None,
                            tool_choice: None,
                            temperature: Some(0.2),
                            top_p: Some(0.95),
                            max_tokens: Some(1024),
                            stream: Some(true),
                            stop: None,
                            seed: None,
                            kv_prefix_slot,
                        };
                        match client_bg.chat_completions_stream(&req).await {
                            Ok(mut stream) => {
                                while let Some(item) = stream.next().await {
                                    match item {
                                        Ok(chunk) => {
                                            for choice in chunk.choices {
                                                if let Some(content) = choice.delta.content
                                                    && !content.is_empty()
                                                {
                                                    emit(
                                                        &tx_bg,
                                                        &waker_bg,
                                                        EngineEvent::ChatToken { delta: content },
                                                    );
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            emit(
                                                &tx_bg,
                                                &waker_bg,
                                                EngineEvent::ChatFinished {
                                                    error: Some(err.to_string()),
                                                },
                                            );
                                            return;
                                        }
                                    }
                                }
                                emit(&tx_bg, &waker_bg, EngineEvent::ChatFinished { error: None });
                            }
                            Err(err) => {
                                emit(
                                    &tx_bg,
                                    &waker_bg,
                                    EngineEvent::ChatFinished {
                                        error: Some(err.to_string()),
                                    },
                                );
                            }
                        }
                    });
                }
                EngineCommand::SetPollingEnabled(on) => {
                    polling_enabled = on;
                }
            }
        }

        if polling_enabled && connected {
            match client.telemetry().await {
                Ok(snap) => emit(&evt_tx, &waker, EngineEvent::Telemetry(snap)),
                Err(_) => {
                    connected = false;
                    emit(
                        &evt_tx,
                        &waker,
                        EngineEvent::ConnectionState {
                            connected: false,
                            ipc_available: false,
                            status: "Connection lost — local telemetry preview".to_owned(),
                        },
                    );
                }
            }
        } else if polling_enabled {
            offline_backoff_ticks = offline_backoff_ticks.wrapping_add(1);
            if offline_backoff_ticks.is_multiple_of(180)
                && let Ok(health) = client.health().await
                && health.ok
            {
                connected = true;
                emit(
                    &evt_tx,
                    &waker,
                    EngineEvent::ConnectionState {
                        connected: true,
                        ipc_available: health.ipc_available,
                        status: if health.ipc_available {
                            "Connected (Binary IPC)".to_owned()
                        } else {
                            "Connected (HTTP/SSE)".to_owned()
                        },
                    },
                );
            }
        }
    }
}

/// Converts a `sonic_protocol::TelemetrySnapshot` into `sonic_ext::ExtTelemetry` for Rhai/WASM plugins.
#[must_use]
pub fn to_ext_telemetry(
    snap: &TelemetrySnapshot,
    session_tokens_used: u64,
    session_token_budget: u64,
) -> sonic_ext::ExtTelemetry {
    sonic_ext::ExtTelemetry {
        timestamp_us: snap.timestamp_us,
        vram_used_bytes: snap.vram_used_bytes,
        vram_total_bytes: snap.vram_total_bytes,
        ram_cache_bytes: snap.ram_cache_bytes,
        nvme_bytes_read: snap.nvme_bytes_read,
        nvme_read_ops: snap.nvme_read_ops,
        nvme_bandwidth_gbps: snap.nvme_bandwidth_gbps,
        prefill_tok_per_sec: snap.prefill_tok_per_sec,
        decode_tok_per_sec: snap.decode_tok_per_sec,
        mtp_acceptance_rate: snap.mtp_acceptance_rate,
        mtp_speedup: snap.mtp_speedup,
        kv_pages_vram: snap.kv_pages_vram,
        kv_pages_ram: snap.kv_pages_ram,
        kv_pages_nvme: snap.kv_pages_nvme,
        kv_pages_total: snap.kv_pages_total,
        active_sequences: snap.active_sequences,
        cuda_graph_hits: snap.cuda_graph_hits,
        gpu_temp_c: snap.gpu_temp_c,
        gpu_util_pct: snap.gpu_util_pct,
        tier_mode: snap.tier_mode.as_cli_str().to_uppercase(),
        kv_dtype: snap.kv_dtype.as_cli_str().to_uppercase(),
        model_loaded: snap.model_loaded,
        mmproj_loaded: snap.mmproj_loaded,
        mtp_loaded: snap.mtp_loaded,
        session_tokens_used,
        session_token_budget,
    }
}

/// Measured RTX 4060 8 GB + Gemma 4 E4B Q4_K + MTP snapshot from `docs/BENCHMARKS.md`.
#[must_use]
pub fn baseline_rtx4060_telemetry(
    tier_mode: MemoryTierMode,
    kv_dtype: KVCacheDType,
    mmproj_loaded: bool,
    mtp_loaded: bool,
) -> TelemetrySnapshot {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_micros() as u64)
        .unwrap_or(0);
    // Verified measured placement & speeds from docs/BENCHMARKS.md (Section 0 & 0.1)
    let (weight_vram_mib, ram_mib, kv_vram, kv_ram, kv_nvme, nvme_gbps, base_decode) =
        match tier_mode {
            MemoryTierMode::GpuOnly => (5_042u64, 0u64, 192u32, 0u32, 0u32, 0.0, 53.35),
            MemoryTierMode::Auto | MemoryTierMode::GpuRam => (2_837, 2_205, 160, 80, 0, 0.0, 58.62),
            MemoryTierMode::GpuNvme => (2_837, 0, 128, 0, 160, 2.81, 53.51),
            MemoryTierMode::GpuRamNvme => (2_837, 0, 148, 84, 64, 2.96, 56.08),
        };
    let kv_mib = match kv_dtype {
        KVCacheDType::Fp8E4m3 => 70u64,
        KVCacheDType::Q8_0 => 78,
        KVCacheDType::F16 | KVCacheDType::Bf16 => 125,
    };
    let extra_mmproj = if mmproj_loaded { 946 } else { 0 };
    let extra_mtp = if mtp_loaded { 170 } else { 0 };
    let cuda_ctx_mib = 921u64; // CUDA runtime + cuBLAS + desktop baseline delta -> 4,944 MiB w/ MTP
    let total_vram_mib = weight_vram_mib + kv_mib + extra_mmproj + extra_mtp + cuda_ctx_mib;

    let non_mtp_decode = if kv_dtype == KVCacheDType::Fp8E4m3
        && matches!(tier_mode, MemoryTierMode::Auto | MemoryTierMode::GpuRam)
    {
        59.46
    } else {
        base_decode
    };
    let decode = if mtp_loaded { 133.98 } else { non_mtp_decode };
    let mtp_speedup = if mtp_loaded { 2.25 } else { 1.0 };
    let mtp_acc = if mtp_loaded { 0.750 } else { 0.0 };

    TelemetrySnapshot {
        timestamp_us: ts,
        vram_used_bytes: total_vram_mib * 1024 * 1024,
        vram_total_bytes: 8_188 * 1024 * 1024,
        ram_cache_bytes: ram_mib * 1024 * 1024,
        nvme_bytes_read: 64 * 4096 * 1024,
        nvme_read_ops: 1_240,
        nvme_bandwidth_gbps: nvme_gbps,
        prefill_tok_per_sec: 5_848.3,
        decode_tok_per_sec: decode,
        mtp_acceptance_rate: mtp_acc,
        mtp_speedup,
        kv_pages_vram: kv_vram,
        kv_pages_ram: kv_ram,
        kv_pages_nvme: kv_nvme,
        kv_pages_total: kv_vram + kv_ram + kv_nvme,
        active_sequences: 2,
        cuda_graph_hits: 14_820,
        gpu_temp_c: 64,
        gpu_util_pct: 94,
        tier_mode,
        kv_dtype,
        model_loaded: true,
        mmproj_loaded,
        mtp_loaded,
    }
}

/// Helper building a plain user `ChatMessage`.
#[must_use]
pub fn user_chat_message(text: impl Into<String>) -> ChatMessage {
    ChatMessage {
        role: ChatRole::User,
        content: Some(MessageContent::Text(text.into())),
        name: None,
        tool_calls: None,
        tool_call_id: None,
    }
}
