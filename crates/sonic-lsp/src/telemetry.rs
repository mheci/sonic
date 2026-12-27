//! Latency, restart, and memory telemetry for managed language servers.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const LATENCY_WINDOW: usize = 128;

/// Lifecycle state of a managed language server.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ServerState {
    /// Not yet started (lazy initialization pending).
    Stopped,
    /// Process spawned and `initialize` handshake in progress.
    Starting,
    /// Healthy and serving requests.
    Running,
    /// Recovering from a crash with exponential backoff.
    Restarting,
    /// No binary installed; serving requests via lightweight outline fallback.
    FallbackOnly,
    /// Exceeded maximum restart attempts or disabled.
    Failed,
}

/// Immutable telemetry snapshot for a single managed language server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LspTelemetrySnapshot {
    /// Canonical server identifier.
    pub server_id: String,
    /// Current lifecycle state.
    pub state: ServerState,
    /// OS process ID if currently running.
    pub pid: Option<u32>,
    /// Total JSON-RPC requests dispatched.
    pub requests_sent: u64,
    /// Total JSON-RPC requests that returned an error or timed out.
    pub requests_failed: u64,
    /// Total server notifications received (including `publishDiagnostics`).
    pub notifications_received: u64,
    /// Total automatic restarts performed.
    pub restarts: u32,
    /// Most recent request latency in milliseconds.
    pub last_latency_ms: f64,
    /// Moving average request latency in milliseconds.
    pub avg_latency_ms: f64,
    /// 95th-percentile request latency over the recent window in milliseconds.
    pub p95_latency_ms: f64,
    /// Resident set memory in bytes, if sampled.
    pub rss_bytes: Option<u64>,
    /// Milliseconds elapsed since the server entered `Running`.
    pub uptime_ms: u64,
}

#[derive(Debug)]
struct TelemetryInner {
    server_id: String,
    state: ServerState,
    pid: Option<u32>,
    started_at: Option<Instant>,
    requests_sent: u64,
    requests_failed: u64,
    notifications_received: u64,
    restarts: u32,
    latencies_ms: VecDeque<f64>,
    rss_bytes: Option<u64>,
}

/// Thread-safe telemetry tracker for a single language server instance.
#[derive(Debug, Clone)]
pub struct LspTelemetry {
    inner: Arc<Mutex<TelemetryInner>>,
}

impl LspTelemetry {
    /// Creates a new telemetry tracker for `server_id`.
    #[must_use]
    pub fn new(server_id: impl Into<String>) -> Self {
        Self {
            inner: Arc::new(Mutex::new(TelemetryInner {
                server_id: server_id.into(),
                state: ServerState::Stopped,
                pid: None,
                started_at: None,
                requests_sent: 0,
                requests_failed: 0,
                notifications_received: 0,
                restarts: 0,
                latencies_ms: VecDeque::with_capacity(LATENCY_WINDOW),
                rss_bytes: None,
            })),
        }
    }

    /// Updates lifecycle state and optional OS PID.
    pub fn set_state(&self, state: ServerState, pid: Option<u32>) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.state = state;
            guard.pid = pid;
            if state == ServerState::Running {
                guard.started_at = Some(Instant::now());
            } else if matches!(state, ServerState::Stopped | ServerState::Failed) {
                guard.started_at = None;
            }
        }
    }

    /// Records a completed request's latency and whether it succeeded.
    pub fn record_request(&self, latency_ms: f64, succeeded: bool) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.requests_sent += 1;
            if !succeeded {
                guard.requests_failed += 1;
            }
            if guard.latencies_ms.len() == LATENCY_WINDOW {
                guard.latencies_ms.pop_front();
            }
            guard.latencies_ms.push_back(latency_ms);
        }
    }

    /// Records an incoming server notification.
    pub fn record_notification(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.notifications_received += 1;
        }
    }

    /// Increments the restart counter.
    pub fn record_restart(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.restarts += 1;
        }
    }

    /// Records an explicit resident memory measurement in bytes.
    pub fn record_rss_bytes(&self, rss_bytes: u64) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.rss_bytes = Some(rss_bytes);
        }
    }

    /// Refreshes RSS memory telemetry from the OS when a PID is tracked.
    pub fn sample_process_memory(&self) {
        let pid = self.inner.lock().ok().and_then(|g| g.pid);
        if let Some(pid) = pid
            && let Some(bytes) = query_process_rss_bytes(pid)
        {
            self.record_rss_bytes(bytes);
        }
    }

    /// Captures an immutable snapshot of all current telemetry fields.
    #[must_use]
    pub fn snapshot(&self) -> LspTelemetrySnapshot {
        let Ok(guard) = self.inner.lock() else {
            return LspTelemetrySnapshot {
                server_id: String::new(),
                state: ServerState::Failed,
                pid: None,
                requests_sent: 0,
                requests_failed: 0,
                notifications_received: 0,
                restarts: 0,
                last_latency_ms: 0.0,
                avg_latency_ms: 0.0,
                p95_latency_ms: 0.0,
                rss_bytes: None,
                uptime_ms: 0,
            };
        };

        let last_latency_ms = guard.latencies_ms.back().copied().unwrap_or(0.0);
        let avg_latency_ms = if guard.latencies_ms.is_empty() {
            0.0
        } else {
            guard.latencies_ms.iter().sum::<f64>() / (guard.latencies_ms.len() as f64)
        };
        let p95_latency_ms = percentile_95(&guard.latencies_ms);
        let uptime_ms = guard.started_at.map_or(0, |t| {
            u64::try_from(t.elapsed().as_millis()).unwrap_or(u64::MAX)
        });

        LspTelemetrySnapshot {
            server_id: guard.server_id.clone(),
            state: guard.state,
            pid: guard.pid,
            requests_sent: guard.requests_sent,
            requests_failed: guard.requests_failed,
            notifications_received: guard.notifications_received,
            restarts: guard.restarts,
            last_latency_ms,
            avg_latency_ms,
            p95_latency_ms,
            rss_bytes: guard.rss_bytes,
            uptime_ms,
        }
    }
}

#[must_use]
fn percentile_95(samples: &VecDeque<f64>) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = samples.iter().copied().collect();
    sorted.sort_by(f64::total_cmp);
    let idx = ((sorted.len() as f64) * 0.95).ceil() as usize;
    let clamped = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted[clamped]
}

#[cfg(target_os = "linux")]
#[must_use]
fn query_process_rss_bytes(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(not(target_os = "linux"))]
#[must_use]
fn query_process_rss_bytes(_pid: u32) -> Option<u64> {
    None
}
