//! Resumable Multi-Connection HTTP Range Downloader with `.part` persistence,
//! pause/resume/cancel, SHA-256 verification, mirror fallback, and companion auto-queuing.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use futures::StreamExt;
use reqwest::header::{ACCEPT_RANGES, CONTENT_LENGTH, CONTENT_RANGE, RANGE};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::{RwLock, broadcast, watch};
use uuid::Uuid;

use crate::catalog::CatalogSource;
use crate::error::{DaemonError, DaemonResult};

const DEFAULT_CONNECTIONS: usize = 4;
const DEFAULT_MIN_PARALLEL_BYTES: u64 = 256 * 1024; // 256 KiB

/// Execution state of a managed download task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadStatus {
    Queued,
    Downloading,
    Paused,
    Verifying,
    Completed,
    Failed,
    Cancelled,
}

/// Companion file (e.g. `mmproj` or `mtp`) auto-queued alongside a primary model download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompanionDownloadSpec {
    pub url: String,
    pub filename: Option<String>,
    #[serde(default)]
    pub expected_sha256: Option<String>,
    #[serde(default)]
    pub mirror_urls: Vec<String>,
}

/// Request payload for `POST /api/downloads/start`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StartDownloadRequest {
    pub url: String,
    #[serde(default)]
    pub filename: Option<String>,
    #[serde(default)]
    pub dest_dir: Option<PathBuf>,
    #[serde(default)]
    pub model_repo: Option<String>,
    #[serde(default)]
    pub source: Option<CatalogSource>,
    #[serde(default)]
    pub expected_sha256: Option<String>,
    #[serde(default)]
    pub connections: Option<usize>,
    #[serde(default)]
    pub mirror_urls: Vec<String>,
    #[serde(default)]
    pub companions: Vec<CompanionDownloadSpec>,
    #[serde(default)]
    pub auth_token: Option<String>,
}

/// Live observable state of a single download task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownloadTaskInfo {
    pub id: String,
    pub url: String,
    pub dest_path: PathBuf,
    pub part_path: PathBuf,
    pub model_repo: Option<String>,
    pub source: Option<CatalogSource>,
    pub status: DownloadStatus,
    pub bytes_downloaded: u64,
    pub total_bytes: Option<u64>,
    pub progress_pct: f32,
    pub speed_mbps: f64,
    pub eta_secs: Option<u64>,
    pub connections: usize,
    pub expected_sha256: Option<String>,
    pub actual_sha256: Option<String>,
    pub checksum_verified: Option<bool>,
    pub error: Option<String>,
    pub parent_id: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Response returned from `POST /api/downloads/start`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StartDownloadResponse {
    pub download: DownloadTaskInfo,
    pub companions: Vec<DownloadTaskInfo>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControlSignal {
    Run,
    Pause,
    Cancel,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ChunkState {
    index: usize,
    start: u64,
    end: u64,
    downloaded: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PartMeta {
    url: String,
    total_bytes: u64,
    chunks: Vec<ChunkState>,
}

struct ManagedTask {
    info: DownloadTaskInfo,
    mirror_urls: Vec<String>,
    auth_token: Option<String>,
    control_tx: watch::Sender<ControlSignal>,
}

struct EnqueueParams {
    url: String,
    filename: Option<String>,
    dest_dir: PathBuf,
    model_repo: Option<String>,
    source: Option<CatalogSource>,
    expected_sha256: Option<String>,
    connections: usize,
    mirror_urls: Vec<String>,
    auth_token: Option<String>,
    parent_id: Option<String>,
}

struct RemoteProbe {
    total_bytes: Option<u64>,
    supports_ranges: bool,
}

struct TransferParams<'a> {
    id: &'a str,
    url: &'a str,
    part_path: &'a Path,
    auth_token: Option<&'a str>,
}

/// Thread-safe resumable multi-connection HTTP download manager.
pub struct DownloadManager {
    client: reqwest::Client,
    default_dir: PathBuf,
    min_parallel_bytes: u64,
    tasks: Arc<RwLock<HashMap<String, ManagedTask>>>,
    event_tx: broadcast::Sender<DownloadTaskInfo>,
}

impl DownloadManager {
    pub fn new(default_dir: PathBuf) -> DaemonResult<Self> {
        Self::with_min_parallel_bytes(default_dir, DEFAULT_MIN_PARALLEL_BYTES)
    }

    pub fn with_min_parallel_bytes(
        default_dir: PathBuf,
        min_parallel_bytes: u64,
    ) -> DaemonResult<Self> {
        let client = reqwest::Client::builder()
            .user_agent("sonic-agentd/0.1.0")
            .connect_timeout(Duration::from_secs(10))
            .build()?;
        let (event_tx, _) = broadcast::channel(256);
        Ok(Self {
            client,
            default_dir,
            min_parallel_bytes,
            tasks: Arc::new(RwLock::new(HashMap::new())),
            event_tx,
        })
    }

    pub fn subscribe(&self) -> broadcast::Receiver<DownloadTaskInfo> {
        self.event_tx.subscribe()
    }

    pub async fn list(&self) -> Vec<DownloadTaskInfo> {
        let guard = self.tasks.read().await;
        let mut items: Vec<DownloadTaskInfo> = guard.values().map(|t| t.info.clone()).collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
        items
    }

    pub async fn get(&self, id: &str) -> Option<DownloadTaskInfo> {
        self.tasks.read().await.get(id).map(|t| t.info.clone())
    }

    /// Starts a download (plus any companion `mmproj`/`mtp` specs) and spawns background workers.
    pub async fn start(
        self: &Arc<Self>,
        req: StartDownloadRequest,
    ) -> DaemonResult<StartDownloadResponse> {
        if req.url.trim().is_empty() {
            return Err(DaemonError::BadRequest(
                "download url cannot be empty".to_owned(),
            ));
        }

        let base_dir = req.dest_dir.clone().unwrap_or_else(|| {
            if let Some(ref repo) = req.model_repo {
                self.default_dir.join(sanitize_folder_name(repo))
            } else {
                self.default_dir.clone()
            }
        });
        std::fs::create_dir_all(&base_dir)?;

        let connections = req.connections.unwrap_or(DEFAULT_CONNECTIONS).clamp(1, 16);

        let primary = self
            .enqueue_single(EnqueueParams {
                url: req.url,
                filename: req.filename,
                dest_dir: base_dir.clone(),
                model_repo: req.model_repo.clone(),
                source: req.source,
                expected_sha256: req.expected_sha256,
                connections,
                mirror_urls: req.mirror_urls,
                auth_token: req.auth_token.clone(),
                parent_id: None,
            })
            .await?;

        let mut companions = Vec::new();
        for comp in req.companions {
            let info = self
                .enqueue_single(EnqueueParams {
                    url: comp.url,
                    filename: comp.filename,
                    dest_dir: base_dir.clone(),
                    model_repo: req.model_repo.clone(),
                    source: req.source,
                    expected_sha256: comp.expected_sha256,
                    connections,
                    mirror_urls: comp.mirror_urls,
                    auth_token: req.auth_token.clone(),
                    parent_id: Some(primary.id.clone()),
                })
                .await?;
            companions.push(info);
        }

        Ok(StartDownloadResponse {
            download: primary,
            companions,
        })
    }

    /// Signals an active download to pause, preserving `.part` and `.part.meta.json` on disk.
    pub async fn pause(&self, id: &str) -> DaemonResult<DownloadTaskInfo> {
        let mut guard = self.tasks.write().await;
        let task = guard
            .get_mut(id)
            .ok_or_else(|| DaemonError::NotFound(format!("download '{id}' not found")))?;
        if matches!(
            task.info.status,
            DownloadStatus::Completed | DownloadStatus::Cancelled
        ) {
            return Ok(task.info.clone());
        }
        let _ = task.control_tx.send(ControlSignal::Pause);
        task.info.status = DownloadStatus::Paused;
        task.info.speed_mbps = 0.0;
        task.info.eta_secs = None;
        task.info.updated_at = Utc::now();
        let snap = task.info.clone();
        let _ = self.event_tx.send(snap.clone());
        Ok(snap)
    }

    /// Resumes a paused or failed download from its existing `.part` / `.part.meta.json` progress.
    pub async fn resume(self: &Arc<Self>, id: &str) -> DaemonResult<DownloadTaskInfo> {
        let (snap, control_rx) = {
            let mut guard = self.tasks.write().await;
            let task = guard
                .get_mut(id)
                .ok_or_else(|| DaemonError::NotFound(format!("download '{id}' not found")))?;
            if task.info.status == DownloadStatus::Completed {
                return Ok(task.info.clone());
            }
            if task.info.status == DownloadStatus::Downloading {
                return Ok(task.info.clone());
            }
            let (tx, rx) = watch::channel(ControlSignal::Run);
            task.control_tx = tx;
            task.info.status = DownloadStatus::Downloading;
            task.info.error = None;
            task.info.updated_at = Utc::now();
            (task.info.clone(), rx)
        };

        let _ = self.event_tx.send(snap.clone());
        let mgr = Arc::clone(self);
        let task_id = id.to_owned();
        tokio::spawn(async move {
            mgr.run_task(task_id, control_rx).await;
        });
        Ok(snap)
    }

    /// Cancels a download and cleans up any `.part` and `.part.meta.json` files.
    pub async fn cancel(&self, id: &str) -> DaemonResult<DownloadTaskInfo> {
        let (snap, part_path) = {
            let mut guard = self.tasks.write().await;
            let task = guard
                .get_mut(id)
                .ok_or_else(|| DaemonError::NotFound(format!("download '{id}' not found")))?;
            let _ = task.control_tx.send(ControlSignal::Cancel);
            task.info.status = DownloadStatus::Cancelled;
            task.info.speed_mbps = 0.0;
            task.info.eta_secs = None;
            task.info.updated_at = Utc::now();
            (task.info.clone(), task.info.part_path.clone())
        };
        let _ = std::fs::remove_file(&part_path);
        let _ = std::fs::remove_file(meta_path_for(&part_path));
        let _ = self.event_tx.send(snap.clone());
        Ok(snap)
    }

    async fn enqueue_single(
        self: &Arc<Self>,
        params: EnqueueParams,
    ) -> DaemonResult<DownloadTaskInfo> {
        let filename = params
            .filename
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| infer_filename_from_url(&params.url));
        let dest_path = params.dest_dir.join(&filename);
        let part_path = PathBuf::from(format!("{}.part", dest_path.display()));
        let existing_bytes = std::fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);

        let id = Uuid::new_v4().to_string();
        let now = Utc::now();
        let info = DownloadTaskInfo {
            id: id.clone(),
            url: params.url,
            dest_path,
            part_path,
            model_repo: params.model_repo,
            source: params.source,
            status: DownloadStatus::Queued,
            bytes_downloaded: existing_bytes,
            total_bytes: None,
            progress_pct: 0.0,
            speed_mbps: 0.0,
            eta_secs: None,
            connections: params.connections,
            expected_sha256: params
                .expected_sha256
                .map(|h| h.trim().to_ascii_lowercase())
                .filter(|h| !h.is_empty()),
            actual_sha256: None,
            checksum_verified: None,
            error: None,
            parent_id: params.parent_id,
            created_at: now,
            updated_at: now,
        };

        let (control_tx, control_rx) = watch::channel(ControlSignal::Run);
        {
            let mut guard = self.tasks.write().await;
            guard.insert(
                id.clone(),
                ManagedTask {
                    info: info.clone(),
                    mirror_urls: params.mirror_urls,
                    auth_token: params.auth_token,
                    control_tx,
                },
            );
        }

        let _ = self.event_tx.send(info.clone());
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            mgr.run_task(id, control_rx).await;
        });

        Ok(info)
    }

    async fn run_task(self: Arc<Self>, id: String, control_rx: watch::Receiver<ControlSignal>) {
        let (urls, dest_path, part_path, connections, expected_sha256, explicit_auth) = {
            let mut guard = self.tasks.write().await;
            let Some(task) = guard.get_mut(&id) else {
                return;
            };
            task.info.status = DownloadStatus::Downloading;
            task.info.updated_at = Utc::now();
            let mut candidates = vec![task.info.url.clone()];
            for m in &task.mirror_urls {
                if !candidates.contains(m) {
                    candidates.push(m.clone());
                }
            }
            (
                candidates,
                task.info.dest_path.clone(),
                task.info.part_path.clone(),
                task.info.connections,
                task.info.expected_sha256.clone(),
                task.auth_token.clone(),
            )
        };

        let mut last_error: Option<String> = None;
        let mut downloaded_ok = false;

        for candidate_url in &urls {
            if *control_rx.borrow() != ControlSignal::Run {
                break;
            }
            let auth = resolve_auth_token(candidate_url, explicit_auth.as_deref());
            match self
                .download_from_url(
                    &id,
                    candidate_url,
                    &part_path,
                    connections,
                    auth.as_deref(),
                    control_rx.clone(),
                )
                .await
            {
                Ok(DownloadOutcome::Finished) => {
                    downloaded_ok = true;
                    last_error = None;
                    break;
                }
                Ok(DownloadOutcome::Paused) => {
                    self.mark_status(&id, DownloadStatus::Paused, None).await;
                    return;
                }
                Ok(DownloadOutcome::Cancelled) => {
                    let _ = std::fs::remove_file(&part_path);
                    let _ = std::fs::remove_file(meta_path_for(&part_path));
                    self.mark_status(&id, DownloadStatus::Cancelled, None).await;
                    return;
                }
                Err(err) => {
                    last_error = Some(err.to_string());
                }
            }
        }

        if !downloaded_ok {
            let signal = *control_rx.borrow();
            match signal {
                ControlSignal::Pause => {
                    self.mark_status(&id, DownloadStatus::Paused, None).await;
                }
                ControlSignal::Cancel => {
                    let _ = std::fs::remove_file(&part_path);
                    let _ = std::fs::remove_file(meta_path_for(&part_path));
                    self.mark_status(&id, DownloadStatus::Cancelled, None).await;
                }
                ControlSignal::Run => {
                    self.mark_status(
                        &id,
                        DownloadStatus::Failed,
                        Some(last_error.unwrap_or_else(|| "download failed".to_owned())),
                    )
                    .await;
                }
            }
            return;
        }

        // SHA-256 verification phase
        self.mark_status(&id, DownloadStatus::Verifying, None).await;
        let part_for_hash = part_path.clone();
        let hash_result =
            tokio::task::spawn_blocking(move || compute_file_sha256(&part_for_hash)).await;

        let actual_sha = match hash_result {
            Ok(Ok(digest)) => digest,
            Ok(Err(err)) => {
                self.mark_status(
                    &id,
                    DownloadStatus::Failed,
                    Some(format!("SHA-256 verification read error: {err}")),
                )
                .await;
                return;
            }
            Err(err) => {
                self.mark_status(
                    &id,
                    DownloadStatus::Failed,
                    Some(format!("SHA-256 worker join error: {err}")),
                )
                .await;
                return;
            }
        };

        if let Some(ref expected) = expected_sha256
            && !actual_sha.eq_ignore_ascii_case(expected)
        {
            let mut guard = self.tasks.write().await;
            if let Some(task) = guard.get_mut(&id) {
                task.info.actual_sha256 = Some(actual_sha.clone());
                task.info.checksum_verified = Some(false);
                task.info.status = DownloadStatus::Failed;
                task.info.speed_mbps = 0.0;
                task.info.eta_secs = None;
                task.info.error = Some(format!(
                    "SHA-256 mismatch: expected {expected}, got {actual_sha}"
                ));
                task.info.updated_at = Utc::now();
                let _ = self.event_tx.send(task.info.clone());
            }
            return;
        }

        // Atomically finalize `.part` -> destination path and remove chunk metadata
        if dest_path.exists() {
            let _ = std::fs::remove_file(&dest_path);
        }
        if let Err(err) = std::fs::rename(&part_path, &dest_path) {
            self.mark_status(
                &id,
                DownloadStatus::Failed,
                Some(format!("failed finalizing download file: {err}")),
            )
            .await;
            return;
        }
        let _ = std::fs::remove_file(meta_path_for(&part_path));

        let final_len = std::fs::metadata(&dest_path).map(|m| m.len()).ok();
        let mut guard = self.tasks.write().await;
        if let Some(task) = guard.get_mut(&id) {
            if let Some(len) = final_len {
                task.info.bytes_downloaded = len;
                task.info.total_bytes = Some(len);
            }
            task.info.progress_pct = 100.0;
            task.info.speed_mbps = 0.0;
            task.info.eta_secs = Some(0);
            task.info.actual_sha256 = Some(actual_sha);
            task.info.checksum_verified = Some(expected_sha256.is_some());
            task.info.status = DownloadStatus::Completed;
            task.info.error = None;
            task.info.updated_at = Utc::now();
            let _ = self.event_tx.send(task.info.clone());
        }
    }

    async fn download_from_url(
        &self,
        id: &str,
        url: &str,
        part_path: &Path,
        connections: usize,
        auth_token: Option<&str>,
        control_rx: watch::Receiver<ControlSignal>,
    ) -> DaemonResult<DownloadOutcome> {
        let probe = self.probe_remote(url, auth_token).await?;
        if let Some(total) = probe.total_bytes {
            self.update_total(id, total).await;
        }

        let transfer = TransferParams {
            id,
            url,
            part_path,
            auth_token,
        };

        if connections > 1
            && probe.supports_ranges
            && let Some(total_bytes) = probe.total_bytes
            && total_bytes >= self.min_parallel_bytes
        {
            self.download_parallel_chunks(&transfer, total_bytes, connections, control_rx)
                .await
        } else {
            self.download_single_stream(
                &transfer,
                probe.total_bytes,
                probe.supports_ranges,
                control_rx,
            )
            .await
        }
    }

    async fn probe_remote(&self, url: &str, auth_token: Option<&str>) -> DaemonResult<RemoteProbe> {
        // First try HEAD
        let mut head_req = self.client.head(url);
        if let Some(tok) = auth_token {
            head_req = head_req.bearer_auth(tok);
        }
        if let Ok(resp) = head_req.send().await
            && resp.status().is_success()
        {
            let total_bytes = resp
                .headers()
                .get(CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            let supports_ranges = resp
                .headers()
                .get(ACCEPT_RANGES)
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.eq_ignore_ascii_case("bytes"));
            if total_bytes.is_some() {
                return Ok(RemoteProbe {
                    total_bytes,
                    supports_ranges,
                });
            }
        }

        // Fallback: probe with `Range: bytes=0-0`
        let mut probe_req = self.client.get(url).header(RANGE, "bytes=0-0");
        if let Some(tok) = auth_token {
            probe_req = probe_req.bearer_auth(tok);
        }
        let resp = probe_req.send().await?;
        let status = resp.status();
        if status == reqwest::StatusCode::PARTIAL_CONTENT {
            let total_bytes = resp
                .headers()
                .get(CONTENT_RANGE)
                .and_then(|v| v.to_str().ok())
                .and_then(parse_content_range_total);
            return Ok(RemoteProbe {
                total_bytes,
                supports_ranges: true,
            });
        }
        if status.is_success() {
            let total_bytes = resp
                .headers()
                .get(CONTENT_LENGTH)
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            return Ok(RemoteProbe {
                total_bytes,
                supports_ranges: false,
            });
        }

        Err(DaemonError::Download(format!(
            "remote probe returned HTTP {status} for {url}"
        )))
    }

    async fn download_parallel_chunks(
        &self,
        transfer: &TransferParams<'_>,
        total_bytes: u64,
        connections: usize,
        control_rx: watch::Receiver<ControlSignal>,
    ) -> DaemonResult<DownloadOutcome> {
        let id = transfer.id;
        let url = transfer.url;
        let part_path = transfer.part_path;
        let auth_token = transfer.auth_token;
        let meta_path = meta_path_for(part_path);
        let initial_meta = load_or_create_part_meta(&meta_path, url, total_bytes, connections)?;

        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(part_path)?;
        if file.metadata()?.len() != total_bytes {
            file.set_len(total_bytes)?;
        }
        let shared_file = Arc::new(file);

        let initial_done: u64 = initial_meta.chunks.iter().map(|c| c.downloaded).sum();
        let total_done = Arc::new(AtomicU64::new(initial_done));
        let meta_state = Arc::new(tokio::sync::Mutex::new(initial_meta.clone()));
        let started_at = Instant::now();
        let session_bytes = Arc::new(AtomicU64::new(0));

        self.update_progress(id, initial_done, Some(total_bytes), 0.0, None)
            .await;

        let mut handles = Vec::new();
        for chunk in initial_meta.chunks {
            let chunk_len = chunk.end.saturating_sub(chunk.start).saturating_add(1);
            if chunk.downloaded >= chunk_len {
                continue;
            }
            let client = self.client.clone();
            let url_owned = url.to_owned();
            let auth_owned = auth_token.map(ToOwned::to_owned);
            let file_ref = Arc::clone(&shared_file);
            let total_done_ref = Arc::clone(&total_done);
            let session_bytes_ref = Arc::clone(&session_bytes);
            let meta_ref = Arc::clone(&meta_state);
            let meta_path_owned = meta_path.clone();
            let tasks_ref = Arc::clone(&self.tasks);
            let event_tx = self.event_tx.clone();
            let task_id = id.to_owned();
            let rx = control_rx.clone();

            handles.push(tokio::spawn(async move {
                let mut offset = chunk.start + chunk.downloaded;
                let mut downloaded_in_chunk = chunk.downloaded;

                let mut req = client
                    .get(&url_owned)
                    .header(RANGE, format!("bytes={offset}-{}", chunk.end));
                if let Some(ref tok) = auth_owned {
                    req = req.bearer_auth(tok);
                }

                let resp = req.send().await?;
                let status = resp.status();
                if status != reqwest::StatusCode::PARTIAL_CONTENT && !status.is_success() {
                    return Err(DaemonError::Download(format!(
                        "chunk {} received HTTP {status}",
                        chunk.index
                    )));
                }

                let mut stream = resp.bytes_stream();
                let mut last_flush = Instant::now();

                while let Some(item) = stream.next().await {
                    let sig = *rx.borrow();
                    if sig != ControlSignal::Run {
                        save_chunk_progress(
                            &meta_ref,
                            &meta_path_owned,
                            chunk.index,
                            downloaded_in_chunk,
                        )
                        .await;
                        return Ok(match sig {
                            ControlSignal::Pause => DownloadOutcome::Paused,
                            ControlSignal::Cancel => DownloadOutcome::Cancelled,
                            ControlSignal::Run => DownloadOutcome::Finished,
                        });
                    }

                    let bytes = item?;
                    if bytes.is_empty() {
                        continue;
                    }
                    let remaining = chunk.end.saturating_sub(offset).saturating_add(1) as usize;
                    let slice = if bytes.len() > remaining {
                        &bytes[..remaining]
                    } else {
                        &bytes[..]
                    };
                    write_all_at(&file_ref, offset, slice)?;

                    let n = slice.len() as u64;
                    offset += n;
                    downloaded_in_chunk += n;
                    let done_now = total_done_ref.fetch_add(n, Ordering::Relaxed) + n;
                    let session_now = session_bytes_ref.fetch_add(n, Ordering::Relaxed) + n;

                    if last_flush.elapsed() >= Duration::from_millis(120) {
                        last_flush = Instant::now();
                        save_chunk_progress(
                            &meta_ref,
                            &meta_path_owned,
                            chunk.index,
                            downloaded_in_chunk,
                        )
                        .await;
                        emit_live_progress(
                            &tasks_ref,
                            &event_tx,
                            &task_id,
                            done_now,
                            Some(total_bytes),
                            session_now,
                            started_at,
                        )
                        .await;
                    }

                    if offset > chunk.end {
                        break;
                    }
                }

                save_chunk_progress(
                    &meta_ref,
                    &meta_path_owned,
                    chunk.index,
                    downloaded_in_chunk,
                )
                .await;
                Ok(DownloadOutcome::Finished)
            }));
        }

        let mut outcome = DownloadOutcome::Finished;
        for handle in handles {
            let chunk_res = handle
                .await
                .map_err(|err| DaemonError::Download(format!("chunk task join error: {err}")))??;
            match chunk_res {
                DownloadOutcome::Cancelled => return Ok(DownloadOutcome::Cancelled),
                DownloadOutcome::Paused => outcome = DownloadOutcome::Paused,
                DownloadOutcome::Finished => {}
            }
        }

        let final_done = total_done.load(Ordering::Relaxed);
        emit_live_progress(
            &self.tasks,
            &self.event_tx,
            id,
            final_done,
            Some(total_bytes),
            session_bytes.load(Ordering::Relaxed),
            started_at,
        )
        .await;

        if outcome == DownloadOutcome::Finished && final_done < total_bytes {
            return Err(DaemonError::Download(format!(
                "incomplete parallel download: {final_done} / {total_bytes} bytes"
            )));
        }

        Ok(outcome)
    }

    async fn download_single_stream(
        &self,
        transfer: &TransferParams<'_>,
        total_hint: Option<u64>,
        supports_ranges: bool,
        control_rx: watch::Receiver<ControlSignal>,
    ) -> DaemonResult<DownloadOutcome> {
        let id = transfer.id;
        let url = transfer.url;
        let part_path = transfer.part_path;
        let auth_token = transfer.auth_token;
        let existing_len = std::fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
        if let Some(total) = total_hint
            && existing_len >= total
            && total > 0
        {
            self.update_progress(id, existing_len, Some(total), 0.0, Some(0))
                .await;
            return Ok(DownloadOutcome::Finished);
        }

        let mut req = self.client.get(url);
        if let Some(tok) = auth_token {
            req = req.bearer_auth(tok);
        }
        let requesting_resume = supports_ranges && existing_len > 0;
        if requesting_resume {
            req = req.header(RANGE, format!("bytes={existing_len}-"));
        }

        let resp = req.send().await?;
        let status = resp.status();
        if !status.is_success() {
            return Err(DaemonError::Download(format!(
                "HTTP {status} downloading {url}"
            )));
        }

        let (mut file, mut written, total_bytes) =
            if status == reqwest::StatusCode::PARTIAL_CONTENT && requesting_resume {
                let total = resp
                    .headers()
                    .get(CONTENT_RANGE)
                    .and_then(|v| v.to_str().ok())
                    .and_then(parse_content_range_total)
                    .or(total_hint);
                let f = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(part_path)?;
                (f, existing_len, total)
            } else {
                let total = resp
                    .headers()
                    .get(CONTENT_LENGTH)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok())
                    .or(total_hint);
                let f = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(true)
                    .open(part_path)?;
                (f, 0u64, total)
            };

        if let Some(total) = total_bytes {
            self.update_total(id, total).await;
        }

        let started_at = Instant::now();
        let mut session_bytes = 0u64;
        let mut last_emit = Instant::now();
        let mut stream = resp.bytes_stream();

        while let Some(chunk) = stream.next().await {
            let sig = *control_rx.borrow();
            if sig != ControlSignal::Run {
                file.flush()?;
                return Ok(match sig {
                    ControlSignal::Pause => DownloadOutcome::Paused,
                    ControlSignal::Cancel => DownloadOutcome::Cancelled,
                    ControlSignal::Run => DownloadOutcome::Finished,
                });
            }

            let data = chunk?;
            file.write_all(&data)?;
            let n = data.len() as u64;
            written += n;
            session_bytes += n;

            if last_emit.elapsed() >= Duration::from_millis(120) {
                last_emit = Instant::now();
                emit_live_progress(
                    &self.tasks,
                    &self.event_tx,
                    id,
                    written,
                    total_bytes,
                    session_bytes,
                    started_at,
                )
                .await;
            }
        }

        file.flush()?;
        emit_live_progress(
            &self.tasks,
            &self.event_tx,
            id,
            written,
            total_bytes,
            session_bytes,
            started_at,
        )
        .await;

        Ok(DownloadOutcome::Finished)
    }

    async fn update_total(&self, id: &str, total: u64) {
        let mut guard = self.tasks.write().await;
        if let Some(task) = guard.get_mut(id) {
            task.info.total_bytes = Some(total);
            task.info.updated_at = Utc::now();
        }
    }

    async fn update_progress(
        &self,
        id: &str,
        bytes_downloaded: u64,
        total_bytes: Option<u64>,
        speed_mbps: f64,
        eta_secs: Option<u64>,
    ) {
        let mut guard = self.tasks.write().await;
        if let Some(task) = guard.get_mut(id) {
            task.info.bytes_downloaded = bytes_downloaded;
            if let Some(t) = total_bytes {
                task.info.total_bytes = Some(t);
            }
            task.info.progress_pct = compute_pct(bytes_downloaded, task.info.total_bytes);
            task.info.speed_mbps = speed_mbps;
            task.info.eta_secs = eta_secs;
            task.info.updated_at = Utc::now();
            let _ = self.event_tx.send(task.info.clone());
        }
    }

    async fn mark_status(&self, id: &str, status: DownloadStatus, error: Option<String>) {
        let mut guard = self.tasks.write().await;
        if let Some(task) = guard.get_mut(id) {
            task.info.status = status;
            if error.is_some() {
                task.info.error = error;
            }
            if !matches!(status, DownloadStatus::Downloading) {
                task.info.speed_mbps = 0.0;
                task.info.eta_secs = None;
            }
            task.info.updated_at = Utc::now();
            let _ = self.event_tx.send(task.info.clone());
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DownloadOutcome {
    Finished,
    Paused,
    Cancelled,
}

async fn save_chunk_progress(
    meta: &Arc<tokio::sync::Mutex<PartMeta>>,
    meta_path: &Path,
    chunk_index: usize,
    downloaded: u64,
) {
    let snapshot = {
        let mut guard = meta.lock().await;
        if let Some(chunk) = guard.chunks.iter_mut().find(|c| c.index == chunk_index) {
            chunk.downloaded = downloaded;
        }
        guard.clone()
    };
    if let Ok(serialized) = serde_json::to_vec(&snapshot) {
        let _ = std::fs::write(meta_path, serialized);
    }
}

async fn emit_live_progress(
    tasks: &Arc<RwLock<HashMap<String, ManagedTask>>>,
    event_tx: &broadcast::Sender<DownloadTaskInfo>,
    id: &str,
    bytes_downloaded: u64,
    total_bytes: Option<u64>,
    session_bytes: u64,
    started_at: Instant,
) {
    let elapsed = started_at.elapsed().as_secs_f64().max(0.001);
    let bytes_per_sec = session_bytes as f64 / elapsed;
    let speed_mbps = bytes_per_sec / (1024.0 * 1024.0);
    let eta_secs = total_bytes.and_then(|total| {
        if bytes_per_sec > 1.0 && total > bytes_downloaded {
            Some(((total - bytes_downloaded) as f64 / bytes_per_sec).ceil() as u64)
        } else if total <= bytes_downloaded {
            Some(0)
        } else {
            None
        }
    });

    let mut guard = tasks.write().await;
    if let Some(task) = guard.get_mut(id) {
        task.info.bytes_downloaded = bytes_downloaded;
        if let Some(total) = total_bytes {
            task.info.total_bytes = Some(total);
        }
        task.info.progress_pct = compute_pct(bytes_downloaded, task.info.total_bytes);
        task.info.speed_mbps = (speed_mbps * 100.0).round() / 100.0;
        task.info.eta_secs = eta_secs;
        task.info.updated_at = Utc::now();
        let _ = event_tx.send(task.info.clone());
    }
}

fn load_or_create_part_meta(
    meta_path: &Path,
    url: &str,
    total_bytes: u64,
    connections: usize,
) -> DaemonResult<PartMeta> {
    if meta_path.is_file()
        && let Ok(raw) = std::fs::read_to_string(meta_path)
        && let Ok(existing) = serde_json::from_str::<PartMeta>(&raw)
        && existing.total_bytes == total_bytes
        && !existing.chunks.is_empty()
    {
        return Ok(existing);
    }

    let n = connections.clamp(1, 16) as u64;
    let base_chunk = total_bytes / n;
    let mut chunks = Vec::new();
    let mut cursor = 0u64;
    for i in 0..n {
        if cursor >= total_bytes {
            break;
        }
        let end = if i + 1 == n {
            total_bytes - 1
        } else {
            (cursor + base_chunk).saturating_sub(1).min(total_bytes - 1)
        };
        chunks.push(ChunkState {
            index: i as usize,
            start: cursor,
            end,
            downloaded: 0,
        });
        cursor = end + 1;
    }

    let meta = PartMeta {
        url: url.to_owned(),
        total_bytes,
        chunks,
    };
    std::fs::write(meta_path, serde_json::to_vec(&meta)?)?;
    Ok(meta)
}

fn meta_path_for(part_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.meta.json", part_path.display()))
}

fn compute_pct(downloaded: u64, total: Option<u64>) -> f32 {
    match total {
        Some(t) if t > 0 => ((downloaded as f64 / t as f64) * 100.0).min(100.0) as f32,
        _ => 0.0,
    }
}

fn parse_content_range_total(header_val: &str) -> Option<u64> {
    let (_, total_str) = header_val.split_once('/')?;
    total_str.trim().parse::<u64>().ok()
}

fn resolve_auth_token(url: &str, explicit: Option<&str>) -> Option<String> {
    if let Some(tok) = explicit
        && !tok.trim().is_empty()
    {
        return Some(tok.to_owned());
    }
    if url.contains("huggingface.co") {
        std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty())
    } else {
        None
    }
}

fn infer_filename_from_url(url: &str) -> String {
    let no_query = url.split('?').next().unwrap_or(url);
    let last = no_query
        .rsplit('/')
        .find(|seg| !seg.is_empty())
        .unwrap_or("model.bin");
    sanitize_filename(last)
}

fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            other => other,
        })
        .collect();
    if cleaned.is_empty() {
        "model.bin".to_owned()
    } else {
        cleaned
    }
}

fn sanitize_folder_name(repo: &str) -> String {
    repo.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Computes lowercase hex SHA-256 digest of a file on disk.
pub fn compute_file_sha256(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(encode_hex_lower(&hasher.finalize()))
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(windows)]
fn write_all_at(file: &File, mut offset: u64, mut buf: &[u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "failed to write whole buffer at offset",
            ));
        }
        offset += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn write_all_at(file: &File, mut offset: u64, mut buf: &[u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.write_at(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "failed to write whole buffer at offset",
            ));
        }
        offset += n as u64;
        buf = &buf[n..];
    }
    Ok(())
}
