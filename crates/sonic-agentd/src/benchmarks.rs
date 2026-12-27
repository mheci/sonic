//! Live parser for `docs/BENCHMARKS.md` + `docs/OPTIMIZATION_LOG.md` and async `run-benchmarks.ps1` runner.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::{RwLock, broadcast};
use uuid::Uuid;

use crate::error::{DaemonError, DaemonResult};

const MAX_LOG_LINES: usize = 2000;

/// Single row parsed from the Section 0 Executive Head-to-Head table in `docs/BENCHMARKS.md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeadToHeadBenchmarkRow {
    pub benchmark: String,
    pub llama_default: String,
    pub llama_ple_cpu: String,
    pub sonic_cuda: String,
    pub speedup: String,
    pub notes: String,
    pub sonic_value: Option<f64>,
    pub llama_value: Option<f64>,
    pub unit: String,
}

/// Single row parsed from the 3-Tier Memory Architecture Comparison table in `docs/BENCHMARKS.md`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryTierBenchmarkRow {
    pub tier_mode: String,
    pub pp128_tok_s: Option<f64>,
    pub tg32_tok_s: Option<f64>,
    pub weight_vram_mib: Option<f64>,
    pub pinned_ram_mib: Option<f64>,
    pub nvme_read_mib: Option<f64>,
    pub placement_policy: String,
}

/// Single iteration row parsed from `docs/OPTIMIZATION_LOG.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizationIterationRow {
    pub iter: String,
    pub date: String,
    pub component: String,
    pub change: String,
    pub pp512: String,
    pub tg128: String,
    pub tg128_mtp: String,
    pub vram_mib: String,
    pub notes: String,
}

/// Key/value hardware specification parsed from Section 1.1 of `docs/BENCHMARKS.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareSpecEntry {
    pub component: String,
    pub specification: String,
}

/// Lifecycle state of an asynchronous benchmark run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkRunState {
    Idle,
    Running,
    Completed,
    Failed,
}

/// Live log line or status event emitted over SSE while `run-benchmarks.ps1` executes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkLogEvent {
    pub run_id: String,
    pub stream: String,
    pub line: String,
    pub timestamp: DateTime<Utc>,
    pub finished: bool,
    pub exit_code: Option<i32>,
}

/// Snapshot of the current or most recent benchmark execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkRunSnapshot {
    pub run_id: Option<String>,
    pub state: BenchmarkRunState,
    pub command: Option<String>,
    pub started_at: Option<DateTime<Utc>>,
    pub finished_at: Option<DateTime<Utc>>,
    pub exit_code: Option<i32>,
    pub recent_logs: Vec<BenchmarkLogEvent>,
}

impl Default for BenchmarkRunSnapshot {
    fn default() -> Self {
        Self {
            run_id: None,
            state: BenchmarkRunState::Idle,
            command: None,
            started_at: None,
            finished_at: None,
            exit_code: None,
            recent_logs: Vec::new(),
        }
    }
}

/// Complete response for `GET /api/benchmarks`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub benchmarks_md_path: PathBuf,
    pub optimization_log_path: PathBuf,
    pub hardware: Vec<HardwareSpecEntry>,
    pub head_to_head: Vec<HeadToHeadBenchmarkRow>,
    pub memory_tiers: Vec<MemoryTierBenchmarkRow>,
    pub iterations: Vec<OptimizationIterationRow>,
    pub last_run: BenchmarkRunSnapshot,
}

/// Request body for `POST /api/benchmarks/run`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunBenchmarksRequest {
    #[serde(default = "default_target")]
    pub target: String,
    #[serde(default = "default_true")]
    pub reuse_llama_baseline: bool,
}

fn default_target() -> String {
    "sonic".to_owned()
}

fn default_true() -> bool {
    true
}

/// Manages parsing of benchmark docs and async execution of `scripts/run-benchmarks.ps1`.
pub struct BenchmarkRunner {
    workspace_root: PathBuf,
    state: Arc<RwLock<BenchmarkRunInternal>>,
    event_tx: broadcast::Sender<BenchmarkLogEvent>,
}

struct BenchmarkRunInternal {
    run_id: Option<String>,
    state: BenchmarkRunState,
    command: Option<String>,
    started_at: Option<DateTime<Utc>>,
    finished_at: Option<DateTime<Utc>>,
    exit_code: Option<i32>,
    logs: VecDeque<BenchmarkLogEvent>,
}

impl Default for BenchmarkRunInternal {
    fn default() -> Self {
        Self {
            run_id: None,
            state: BenchmarkRunState::Idle,
            command: None,
            started_at: None,
            finished_at: None,
            exit_code: None,
            logs: VecDeque::with_capacity(MAX_LOG_LINES),
        }
    }
}

impl BenchmarkRunner {
    #[must_use]
    pub fn new(workspace_root: PathBuf) -> Self {
        let (event_tx, _) = broadcast::channel(512);
        Self {
            workspace_root,
            state: Arc::new(RwLock::new(BenchmarkRunInternal::default())),
            event_tx,
        }
    }

    pub fn subscribe(&self) -> broadcast::Receiver<BenchmarkLogEvent> {
        self.event_tx.subscribe()
    }

    /// Reads and parses `docs/BENCHMARKS.md` and `docs/OPTIMIZATION_LOG.md` along with active run status.
    pub async fn load_report(&self) -> DaemonResult<BenchmarkReport> {
        let benchmarks_md_path = self.workspace_root.join("docs").join("BENCHMARKS.md");
        let optimization_log_path = self.workspace_root.join("docs").join("OPTIMIZATION_LOG.md");

        let benchmarks_raw = if benchmarks_md_path.is_file() {
            tokio::fs::read_to_string(&benchmarks_md_path).await?
        } else {
            String::new()
        };
        let opt_raw = if optimization_log_path.is_file() {
            tokio::fs::read_to_string(&optimization_log_path).await?
        } else {
            String::new()
        };

        let (hardware, head_to_head, memory_tiers) = parse_benchmarks_markdown(&benchmarks_raw);
        let iterations = parse_optimization_log_markdown(&opt_raw);
        let last_run = self.snapshot().await;

        Ok(BenchmarkReport {
            benchmarks_md_path,
            optimization_log_path,
            hardware,
            head_to_head,
            memory_tiers,
            iterations,
            last_run,
        })
    }

    pub async fn snapshot(&self) -> BenchmarkRunSnapshot {
        let guard = self.state.read().await;
        BenchmarkRunSnapshot {
            run_id: guard.run_id.clone(),
            state: guard.state,
            command: guard.command.clone(),
            started_at: guard.started_at,
            finished_at: guard.finished_at,
            exit_code: guard.exit_code,
            recent_logs: guard.logs.iter().cloned().collect(),
        }
    }

    /// Spawns `scripts/run-benchmarks.ps1` asynchronously and broadcasts live stdout/stderr log lines.
    pub async fn start_run(&self, req: RunBenchmarksRequest) -> DaemonResult<BenchmarkRunSnapshot> {
        let target = match req.target.to_ascii_lowercase().as_str() {
            "sonic" => "sonic",
            "llama" => "llama",
            "both" => "both",
            other => {
                return Err(DaemonError::BadRequest(format!(
                    "invalid benchmark target '{other}'; expected 'sonic', 'llama', or 'both'"
                )));
            }
        };

        let script_path = self
            .workspace_root
            .join("scripts")
            .join("run-benchmarks.ps1");
        if !script_path.is_file() {
            return Err(DaemonError::NotFound(format!(
                "benchmark script not found at {}",
                script_path.display()
            )));
        }

        let mut args = vec![
            "-NoProfile".to_owned(),
            "-ExecutionPolicy".to_owned(),
            "Bypass".to_owned(),
            "-File".to_owned(),
            script_path.to_string_lossy().into_owned(),
            "-Target".to_owned(),
            target.to_owned(),
        ];
        if req.reuse_llama_baseline && target == "sonic" {
            args.push("-ReuseLlamaBaseline".to_owned());
        }

        let shell_bin = if cfg!(windows) { "powershell" } else { "pwsh" };
        let cmd_display = format!("{shell_bin} {}", args.join(" "));
        let run_id = Uuid::new_v4().to_string();

        {
            let mut guard = self.state.write().await;
            if guard.state == BenchmarkRunState::Running {
                return Err(DaemonError::Conflict(
                    "a benchmark run is already in progress".to_owned(),
                ));
            }
            guard.run_id = Some(run_id.clone());
            guard.state = BenchmarkRunState::Running;
            guard.command = Some(cmd_display.clone());
            guard.started_at = Some(Utc::now());
            guard.finished_at = None;
            guard.exit_code = None;
            guard.logs.clear();
        }

        let mut child = Command::new(shell_bin)
            .current_dir(&self.workspace_root)
            .args(&args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| {
                DaemonError::Internal(format!("failed to spawn benchmark runner: {err}"))
            })?;

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        let state = Arc::clone(&self.state);
        let tx = self.event_tx.clone();
        let run_id_clone = run_id.clone();

        tokio::spawn(async move {
            let stdout_task = stdout.map(|out| {
                let st = Arc::clone(&state);
                let tx_out = tx.clone();
                let rid = run_id_clone.clone();
                tokio::spawn(async move {
                    let mut lines = BufReader::new(out).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        push_log_event(&st, &tx_out, &rid, "stdout", line, false, None).await;
                    }
                })
            });

            let stderr_task = stderr.map(|err_pipe| {
                let st = Arc::clone(&state);
                let tx_err = tx.clone();
                let rid = run_id_clone.clone();
                tokio::spawn(async move {
                    let mut lines = BufReader::new(err_pipe).lines();
                    while let Ok(Some(line)) = lines.next_line().await {
                        push_log_event(&st, &tx_err, &rid, "stderr", line, false, None).await;
                    }
                })
            });

            let status = child.wait().await;
            if let Some(t) = stdout_task {
                let _ = t.await;
            }
            if let Some(t) = stderr_task {
                let _ = t.await;
            }

            let (final_state, exit_code, final_msg) = match status {
                Ok(s) => {
                    let code = s.code();
                    if s.success() {
                        (
                            BenchmarkRunState::Completed,
                            code,
                            "benchmark suite completed successfully".to_owned(),
                        )
                    } else {
                        (
                            BenchmarkRunState::Failed,
                            code,
                            format!("benchmark suite exited with status {:?}", code),
                        )
                    }
                }
                Err(err) => (
                    BenchmarkRunState::Failed,
                    None,
                    format!("benchmark runner wait failed: {err}"),
                ),
            };

            {
                let mut guard = state.write().await;
                guard.state = final_state;
                guard.finished_at = Some(Utc::now());
                guard.exit_code = exit_code;
            }
            push_log_event(
                &state,
                &tx,
                &run_id_clone,
                "system",
                final_msg,
                true,
                exit_code,
            )
            .await;
        });

        Ok(self.snapshot().await)
    }
}

async fn push_log_event(
    state: &Arc<RwLock<BenchmarkRunInternal>>,
    tx: &broadcast::Sender<BenchmarkLogEvent>,
    run_id: &str,
    stream: &str,
    line: String,
    finished: bool,
    exit_code: Option<i32>,
) {
    let ev = BenchmarkLogEvent {
        run_id: run_id.to_owned(),
        stream: stream.to_owned(),
        line,
        timestamp: Utc::now(),
        finished,
        exit_code,
    };
    {
        let mut guard = state.write().await;
        if guard.logs.len() >= MAX_LOG_LINES {
            guard.logs.pop_front();
        }
        guard.logs.push_back(ev.clone());
    }
    let _ = tx.send(ev);
}

/// Pure Markdown parser for `docs/BENCHMARKS.md`.
pub fn parse_benchmarks_markdown(
    markdown: &str,
) -> (
    Vec<HardwareSpecEntry>,
    Vec<HeadToHeadBenchmarkRow>,
    Vec<MemoryTierBenchmarkRow>,
) {
    let mut hardware = Vec::new();
    let mut head_to_head = Vec::new();
    let mut memory_tiers = Vec::new();

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        HeadToHead,
        MemoryTiers,
        Hardware,
    }

    let mut section = Section::None;

    for raw_line in markdown.lines() {
        let line = raw_line.trim();
        if line.starts_with("## 0.") || line.starts_with("## 0 ") {
            section = Section::HeadToHead;
            continue;
        } else if line.starts_with("### 0.1") {
            section = Section::MemoryTiers;
            continue;
        } else if line.starts_with("### 1.1") {
            section = Section::Hardware;
            continue;
        } else if line.starts_with("## ") || line.starts_with("### ") {
            section = Section::None;
            continue;
        }

        if !line.starts_with('|') {
            continue;
        }
        let cells = split_md_row(line);
        if cells.is_empty() || is_separator_row(&cells) {
            continue;
        }

        match section {
            Section::HeadToHead => {
                if cells.len() >= 6 && !cells[0].eq_ignore_ascii_case("benchmark") {
                    let benchmark = strip_md_formatting(&cells[0]);
                    let llama_default = strip_md_formatting(&cells[1]);
                    let llama_ple_cpu = strip_md_formatting(&cells[2]);
                    let sonic_cuda = strip_md_formatting(&cells[3]);
                    let speedup = strip_md_formatting(&cells[4]);
                    let notes = strip_md_formatting(&cells[5]);
                    let unit = infer_unit(&benchmark, &sonic_cuda);
                    let sonic_value = extract_first_number(&sonic_cuda);
                    let llama_value = extract_first_number(&llama_default);
                    head_to_head.push(HeadToHeadBenchmarkRow {
                        benchmark,
                        llama_default,
                        llama_ple_cpu,
                        sonic_cuda,
                        speedup,
                        notes,
                        sonic_value,
                        llama_value,
                        unit,
                    });
                }
            }
            Section::MemoryTiers => {
                if cells.len() >= 7 && !cells[0].to_ascii_lowercase().contains("tier mode") {
                    memory_tiers.push(MemoryTierBenchmarkRow {
                        tier_mode: strip_md_formatting(&cells[0]),
                        pp128_tok_s: extract_first_number(&cells[1]),
                        tg32_tok_s: extract_first_number(&cells[2]),
                        weight_vram_mib: extract_first_number(&cells[3]),
                        pinned_ram_mib: extract_first_number(&cells[4]),
                        nvme_read_mib: extract_first_number(&cells[5]),
                        placement_policy: strip_md_formatting(&cells[6]),
                    });
                }
            }
            Section::Hardware => {
                if cells.len() >= 2 && !cells[0].eq_ignore_ascii_case("component") {
                    hardware.push(HardwareSpecEntry {
                        component: strip_md_formatting(&cells[0]),
                        specification: strip_md_formatting(&cells[1]),
                    });
                }
            }
            Section::None => {}
        }
    }

    (hardware, head_to_head, memory_tiers)
}

/// Pure Markdown parser for `docs/OPTIMIZATION_LOG.md` Iteration History table.
pub fn parse_optimization_log_markdown(markdown: &str) -> Vec<OptimizationIterationRow> {
    let mut rows = Vec::new();
    let mut in_history = false;

    for raw_line in markdown.lines() {
        let line = raw_line.trim();
        if line.starts_with("## Iteration History") {
            in_history = true;
            continue;
        }
        if in_history && line.starts_with("## ") {
            break;
        }
        if !in_history || !line.starts_with('|') {
            continue;
        }
        let cells = split_md_row(line);
        if cells.len() < 9 || is_separator_row(&cells) || cells[0].eq_ignore_ascii_case("iter") {
            continue;
        }
        rows.push(OptimizationIterationRow {
            iter: strip_md_formatting(&cells[0]),
            date: strip_md_formatting(&cells[1]),
            component: strip_md_formatting(&cells[2]),
            change: strip_md_formatting(&cells[3]),
            pp512: strip_md_formatting(&cells[4]),
            tg128: strip_md_formatting(&cells[5]),
            tg128_mtp: strip_md_formatting(&cells[6]),
            vram_mib: strip_md_formatting(&cells[7]),
            notes: strip_md_formatting(&cells[8]),
        });
    }

    rows
}

fn split_md_row(line: &str) -> Vec<String> {
    let trimmed = line.trim().trim_start_matches('|').trim_end_matches('|');
    trimmed
        .split('|')
        .map(|cell| cell.trim().to_owned())
        .collect()
}

fn is_separator_row(cells: &[String]) -> bool {
    cells.iter().all(|c| {
        let s = c.trim();
        !s.is_empty() && s.chars().all(|ch| ch == '-' || ch == ':' || ch == ' ')
    })
}

fn strip_md_formatting(input: &str) -> String {
    input.replace("**", "").replace('`', "").trim().to_owned()
}

fn infer_unit(benchmark: &str, sonic_cell: &str) -> String {
    let lower_b = benchmark.to_ascii_lowercase();
    let lower_s = sonic_cell.to_ascii_lowercase();
    if lower_b.contains("tok/s") || lower_s.contains("tok/s") {
        "tok/s".to_owned()
    } else if lower_s.contains("ms") {
        "ms".to_owned()
    } else if lower_b.contains("mib") || lower_s.contains("mib") {
        "MiB".to_owned()
    } else {
        "value".to_owned()
    }
}

fn extract_first_number(cell: &str) -> Option<f64> {
    let clean = strip_md_formatting(cell);
    let mut buf = String::new();
    let mut started = false;
    for ch in clean.chars() {
        if ch.is_ascii_digit() {
            started = true;
            buf.push(ch);
        } else if started && ch == '.' {
            buf.push(ch);
        } else if started && ch == ',' {
            continue;
        } else if started {
            break;
        }
    }
    if buf.is_empty() {
        None
    } else {
        buf.parse::<f64>().ok()
    }
}

/// Resolves workspace root containing `docs/BENCHMARKS.md` if present.
pub fn benchmark_docs_exist(workspace_root: &Path) -> bool {
    workspace_root.join("docs").join("BENCHMARKS.md").is_file()
}
