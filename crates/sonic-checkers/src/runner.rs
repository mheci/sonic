//! Parallel checker/linter/formatter runner with `Semaphore` concurrency control, SHA-256 caching,
//! delta mode, baseline filtering, CI-parity mode, and non-destructive fix-all diff preview.

use crate::baseline::{DeltaFilter, DeltaReport, apply_baseline_delta};
use crate::cache::{CachedResult, CheckerCache, FileContentDigest, hash_file_streaming};
use crate::diagnostic::Diagnostic;
use crate::diff::{FileDiffPreview, build_unified_diff};
use crate::error::CheckerError;
use crate::parsers::parse_checker_output;
use crate::registry::{BuiltCommand, CheckerRegistry, CheckerSpec, CommandContext, RunMode};
use chrono::Utc;
use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::process::Command;
use tokio::sync::{RwLock, Semaphore};

/// Raw output returned by executing a built checker command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    /// Process exit status code.
    pub exit_code: i32,
    /// Captured UTF-8 stdout.
    pub stdout: String,
    /// Captured UTF-8 stderr.
    pub stderr: String,
}

/// Pluggable execution backend for running checker commands (subprocess by default, mockable in tests).
pub trait CheckerExecutor: Send + Sync {
    /// Executes a built command with a bounded timeout.
    fn execute(
        &self,
        cmd: BuiltCommand,
        timeout: Duration,
    ) -> BoxFuture<'static, Result<CommandOutput, CheckerError>>;

    /// Probes a checker binary's version string used for content-hash cache invalidation.
    fn probe_version(
        &self,
        binary: String,
        version_arg: String,
        timeout: Duration,
    ) -> BoxFuture<'static, String>;
}

/// Real OS subprocess executor backed by `tokio::process::Command`.
#[derive(Debug, Default, Clone)]
pub struct ProcessExecutor;

impl CheckerExecutor for ProcessExecutor {
    fn execute(
        &self,
        cmd: BuiltCommand,
        timeout: Duration,
    ) -> BoxFuture<'static, Result<CommandOutput, CheckerError>> {
        Box::pin(async move {
            let mut proc_cmd = Command::new(&cmd.program);
            proc_cmd
                .args(&cmd.args)
                .current_dir(&cmd.cwd)
                .envs(&cmd.env)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());

            let output = tokio::time::timeout(timeout, proc_cmd.output())
                .await
                .map_err(|_| CheckerError::Timeout {
                    checker: cmd.checker_id.clone(),
                    timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                })?
                .map_err(|err| {
                    if err.kind() == std::io::ErrorKind::NotFound {
                        CheckerError::BinaryNotFound {
                            checker: cmd.checker_id.clone(),
                            binary: cmd.program.clone(),
                        }
                    } else {
                        CheckerError::Io(err)
                    }
                })?;

            Ok(CommandOutput {
                exit_code: output.status.code().unwrap_or(-1),
                stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
                stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            })
        })
    }

    fn probe_version(
        &self,
        binary: String,
        version_arg: String,
        timeout: Duration,
    ) -> BoxFuture<'static, String> {
        Box::pin(async move {
            let mut cmd = Command::new(&binary);
            cmd.arg(&version_arg)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            let Ok(Ok(out)) = tokio::time::timeout(timeout, cmd.output()).await else {
                return "unknown".to_owned();
            };
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            stdout
                .lines()
                .chain(stderr.lines())
                .map(str::trim)
                .find(|line| !line.is_empty())
                .unwrap_or("unknown")
                .to_owned()
        })
    }
}

/// Request parameters for executing one or more checkers in parallel.
#[derive(Debug, Clone)]
pub struct RunRequest {
    /// Workspace root directory.
    pub workspace_root: PathBuf,
    /// Target files to check.
    pub files: Vec<PathBuf>,
    /// Explicit checker IDs to run (`empty` auto-selects matching checkers for `files`).
    pub checkers: Vec<String>,
    /// Enforce CI-parity flags (strict mode, bypasses local-only shortcuts, injects `CI=true`).
    pub ci_parity: bool,
    /// Enable SHA-256 content-hash result cache lookup/storage (disabled automatically if `false`).
    pub use_cache: bool,
    /// Optional delta-mode filter (changed files only + baseline suppression with expiry).
    pub delta: Option<DeltaFilter>,
    /// Per-checker execution timeout.
    pub timeout: Duration,
}

impl RunRequest {
    /// Constructs a sensible default `RunRequest` for a workspace and file set.
    #[must_use]
    pub fn new(workspace_root: impl Into<PathBuf>, files: Vec<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            files,
            checkers: Vec::new(),
            ci_parity: false,
            use_cache: true,
            delta: None,
            timeout: Duration::from_secs(60),
        }
    }
}

/// Per-checker execution statistics included in `RunReport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckerRunStats {
    /// Checker identifier.
    pub checker_id: String,
    /// Whether the result came from the SHA-256 content-hash cache.
    pub cache_hit: bool,
    /// Process exit code (0 on clean run).
    pub exit_code: i32,
    /// Number of raw diagnostics parsed before baseline suppression.
    pub diagnostic_count: usize,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Discovered native config file, if any.
    pub discovered_config: Option<PathBuf>,
}

/// Aggregated result returned by `CheckerRunner::run`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunReport {
    /// Active unified diagnostics (post-baseline/delta filtering).
    pub diagnostics: Vec<Diagnostic>,
    /// Per-checker execution stats.
    pub checker_stats: Vec<CheckerRunStats>,
    /// Delta & baseline suppression breakdown when a baseline was supplied.
    pub delta_report: Option<DeltaReport>,
    /// Total wall-clock elapsed time in milliseconds.
    pub total_duration_ms: u64,
    /// Whether CI-parity mode was active.
    pub ci_parity: bool,
}

/// Request for generating a non-destructive fix-all diff preview.
#[derive(Debug, Clone)]
pub struct FixPreviewRequest {
    /// Workspace root directory.
    pub workspace_root: PathBuf,
    /// Checker/formatter ID (must support `fix_args`).
    pub checker_id: String,
    /// Files to preview fixes on.
    pub files: Vec<PathBuf>,
    /// Execution timeout.
    pub timeout: Duration,
}

/// Parallel checker, linter, and formatter runner.
pub struct CheckerRunner {
    registry: Arc<CheckerRegistry>,
    executor: Arc<dyn CheckerExecutor>,
    cache: Arc<CheckerCache>,
    version_cache: Arc<RwLock<HashMap<(String, String), String>>>,
    semaphore: Arc<Semaphore>,
    max_concurrency: usize,
}

impl CheckerRunner {
    /// Creates a new `CheckerRunner` backed by real subprocess execution and an in-memory cache.
    #[must_use]
    pub fn new(registry: CheckerRegistry, max_concurrency: usize) -> Self {
        Self::with_executor_and_cache(
            registry,
            Arc::new(ProcessExecutor),
            Arc::new(CheckerCache::in_memory()),
            max_concurrency,
        )
    }

    /// Creates a `CheckerRunner` with explicit executor and cache instances.
    #[must_use]
    pub fn with_executor_and_cache(
        registry: CheckerRegistry,
        executor: Arc<dyn CheckerExecutor>,
        cache: Arc<CheckerCache>,
        max_concurrency: usize,
    ) -> Self {
        let concurrency = max_concurrency.max(1);
        Self {
            registry: Arc::new(registry),
            executor,
            cache,
            version_cache: Arc::new(RwLock::new(HashMap::new())),
            semaphore: Arc::new(Semaphore::new(concurrency)),
            max_concurrency: concurrency,
        }
    }

    /// Returns a reference to the checker registry.
    #[must_use]
    pub fn registry(&self) -> &CheckerRegistry {
        &self.registry
    }

    /// Returns a reference to the content-hash result cache.
    #[must_use]
    pub fn cache(&self) -> &CheckerCache {
        &self.cache
    }

    /// Returns the configured maximum concurrency limit.
    #[must_use]
    pub const fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Executes all selected checkers concurrently up to `max_concurrency`.
    pub async fn run(&self, request: RunRequest) -> Result<RunReport, CheckerError> {
        let total_started = Instant::now();

        let target_files = match &request.delta {
            Some(delta) => delta.filter_files(&request.files, &request.workspace_root),
            None => request.files.clone(),
        };

        let selected_specs: Vec<CheckerSpec> = if request.checkers.is_empty() {
            self.registry
                .matching_for_files(&target_files)
                .into_iter()
                .cloned()
                .collect()
        } else {
            let mut specs = Vec::with_capacity(request.checkers.len());
            for id in &request.checkers {
                let spec = self
                    .registry
                    .get(id)
                    .ok_or_else(|| CheckerError::UnknownChecker(id.clone()))?;
                specs.push(spec.clone());
            }
            specs
        };

        let mut prepared_tasks: Vec<(CheckerSpec, Vec<PathBuf>, Option<PathBuf>)> =
            Vec::with_capacity(selected_specs.len());
        for spec in selected_specs {
            let matching_files: Vec<PathBuf> = if spec.workspace_wide {
                target_files.clone()
            } else {
                target_files
                    .iter()
                    .filter(|f| spec.matches_path(f))
                    .cloned()
                    .collect()
            };
            if !spec.workspace_wide && matching_files.is_empty() {
                continue;
            }
            let discovered_config = spec.discover_config(&request.workspace_root);
            prepared_tasks.push((spec, matching_files, discovered_config));
        }

        // Pre-hash each unique target + config file ONCE across all checkers using streaming 64 KiB buffers!
        let file_digests: Option<Arc<HashMap<PathBuf, Option<FileContentDigest>>>> =
            if request.use_cache && !prepared_tasks.is_empty() {
                let mut unique_paths: HashSet<PathBuf> = HashSet::new();
                for (_, files, cfg) in &prepared_tasks {
                    if let Some(c) = cfg {
                        unique_paths.insert(c.clone());
                    }
                    for f in files {
                        if f.is_absolute() {
                            unique_paths.insert(f.clone());
                        } else {
                            unique_paths.insert(request.workspace_root.join(f));
                        }
                    }
                }
                let paths_vec: Vec<PathBuf> = unique_paths.into_iter().collect();
                let workers = self.max_concurrency.clamp(1, 8);
                let map = tokio::task::spawn_blocking(move || {
                    if paths_vec.len() < 8 || workers <= 1 {
                        let mut out = HashMap::with_capacity(paths_vec.len());
                        for p in paths_vec {
                            let d = hash_file_streaming(&p);
                            out.insert(p, d);
                        }
                        return out;
                    }
                    let chunk_sz = paths_vec.len().div_ceil(workers);
                    let parts: Vec<Vec<(PathBuf, Option<FileContentDigest>)>> =
                        std::thread::scope(|scope| {
                            let mut hs = Vec::with_capacity(workers);
                            for chunk in paths_vec.chunks(chunk_sz) {
                                hs.push(scope.spawn(move || {
                                    chunk
                                        .iter()
                                        .map(|p| (p.clone(), hash_file_streaming(p)))
                                        .collect()
                                }));
                            }
                            hs.into_iter()
                                .map(|h| h.join().unwrap_or_default())
                                .collect()
                        });
                    let mut out = HashMap::with_capacity(paths_vec.len());
                    for part in parts {
                        out.extend(part);
                    }
                    out
                })
                .await
                .map_err(|err| CheckerError::Agent(format!("file hashing task failed: {err}")))?;
                Some(Arc::new(map))
            } else {
                None
            };

        let mut handles = Vec::with_capacity(prepared_tasks.len());
        for (spec, matching_files, discovered_config) in prepared_tasks {
            let sem = Arc::clone(&self.semaphore);
            let executor = Arc::clone(&self.executor);
            let cache = Arc::clone(&self.cache);
            let version_cache = Arc::clone(&self.version_cache);
            let digests = file_digests.clone();
            let workspace_root = request.workspace_root.clone();
            let ci_parity = request.ci_parity;
            let use_cache = request.use_cache;
            let timeout = request.timeout;

            handles.push(tokio::spawn(async move {
                let _permit = sem.acquire_owned().await.map_err(|_| {
                    CheckerError::Agent("concurrency semaphore closed unexpectedly".to_owned())
                })?;
                run_single_checker(SingleCheckerTask {
                    spec,
                    files: matching_files,
                    discovered_config,
                    workspace_root,
                    ci_parity,
                    use_cache,
                    timeout,
                    executor,
                    cache,
                    version_cache,
                    file_digests: digests,
                })
                .await
            }));
        }

        let mut all_diagnostics = Vec::new();
        let mut checker_stats = Vec::with_capacity(handles.len());

        for handle in handles {
            let (diags, stats) = handle.await.map_err(|err| {
                CheckerError::Agent(format!("checker task panicked or cancelled: {err}"))
            })??;
            all_diagnostics.extend(diags);
            checker_stats.push(stats);
        }

        checker_stats.sort_by(|a, b| a.checker_id.cmp(&b.checker_id));

        let (diagnostics, delta_report) =
            match request.delta.as_ref().and_then(|d| d.baseline.as_ref()) {
                Some(baseline) => {
                    let today = request
                        .delta
                        .as_ref()
                        .and_then(|d| d.reference_date)
                        .unwrap_or_else(|| Utc::now().date_naive());
                    let report = apply_baseline_delta(all_diagnostics, baseline, today);
                    let active = report.active_diagnostics.clone();
                    (active, Some(report))
                }
                None => (all_diagnostics, None),
            };

        Ok(RunReport {
            diagnostics,
            checker_stats,
            delta_report,
            total_duration_ms: u64::try_from(total_started.elapsed().as_millis())
                .unwrap_or(u64::MAX),
            ci_parity: request.ci_parity,
        })
    }

    /// Generates a non-destructive fix-all diff preview by running the fixer in an isolated temporary
    /// mirror of the target files and computing unified diffs without mutating the real workspace.
    pub async fn preview_fix_all(
        &self,
        request: FixPreviewRequest,
    ) -> Result<Vec<FileDiffPreview>, CheckerError> {
        let spec = self
            .registry
            .get(&request.checker_id)
            .ok_or_else(|| CheckerError::UnknownChecker(request.checker_id.clone()))?;
        if !spec.supports_fix_all() {
            return Err(CheckerError::FixNotSupported(request.checker_id));
        }

        let stage_dir = std::env::temp_dir().join(format!(
            "sonic-fix-preview-{}-{}",
            spec.id,
            std::process::id()
        ));
        if stage_dir.exists() {
            let _ = std::fs::remove_dir_all(&stage_dir);
        }
        std::fs::create_dir_all(&stage_dir)?;

        let mut staged_pairs: Vec<(PathBuf, PathBuf, String)> = Vec::new();
        for file in &request.files {
            let abs_orig = if file.is_absolute() {
                file.clone()
            } else {
                request.workspace_root.join(file)
            };
            let rel = abs_orig
                .strip_prefix(&request.workspace_root)
                .unwrap_or(file);
            let staged_path = stage_dir.join(rel);
            if let Some(parent) = staged_path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let original_text = std::fs::read_to_string(&abs_orig)?;
            std::fs::write(&staged_path, &original_text)?;
            staged_pairs.push((rel.to_path_buf(), staged_path, original_text));
        }

        let discovered_config = spec.discover_config(&request.workspace_root);
        let staged_files: Vec<PathBuf> = staged_pairs.iter().map(|(_, p, _)| p.clone()).collect();
        let cmd = spec.build_command(&CommandContext {
            workspace_root: stage_dir.clone(),
            files: staged_files,
            mode: RunMode::FixAll,
            discovered_config,
        })?;

        let exec_res = self.executor.execute(cmd, request.timeout).await;
        let mut previews = Vec::new();

        if exec_res.is_ok() {
            for (rel, staged_path, original_text) in &staged_pairs {
                if let Ok(modified_text) = std::fs::read_to_string(staged_path)
                    && let Some(preview) =
                        build_unified_diff(rel.clone(), &spec.id, original_text, &modified_text)
                {
                    previews.push(preview);
                }
            }
        }

        let _ = std::fs::remove_dir_all(&stage_dir);
        exec_res?;
        Ok(previews)
    }

    /// Runs fix-all directly against workspace files for a checker that supports auto-fixing.
    pub async fn apply_fix_all(
        &self,
        workspace_root: &Path,
        checker_id: &str,
        files: Vec<PathBuf>,
        timeout: Duration,
    ) -> Result<CommandOutput, CheckerError> {
        let spec = self
            .registry
            .get(checker_id)
            .ok_or_else(|| CheckerError::UnknownChecker(checker_id.to_owned()))?;
        let discovered_config = spec.discover_config(workspace_root);
        let cmd = spec.build_command(&CommandContext {
            workspace_root: workspace_root.to_path_buf(),
            files,
            mode: RunMode::FixAll,
            discovered_config,
        })?;
        self.executor.execute(cmd, timeout).await
    }
}

struct SingleCheckerTask {
    spec: CheckerSpec,
    files: Vec<PathBuf>,
    discovered_config: Option<PathBuf>,
    workspace_root: PathBuf,
    ci_parity: bool,
    use_cache: bool,
    timeout: Duration,
    executor: Arc<dyn CheckerExecutor>,
    cache: Arc<CheckerCache>,
    version_cache: Arc<RwLock<HashMap<(String, String), String>>>,
    file_digests: Option<Arc<HashMap<PathBuf, Option<FileContentDigest>>>>,
}

async fn run_single_checker(
    task: SingleCheckerTask,
) -> Result<(Vec<Diagnostic>, CheckerRunStats), CheckerError> {
    let SingleCheckerTask {
        spec,
        files,
        discovered_config,
        workspace_root,
        ci_parity,
        use_cache,
        timeout,
        executor,
        cache,
        version_cache,
        file_digests,
    } = task;
    let started = Instant::now();

    let cache_key = if use_cache {
        let ver_key = (spec.binary.clone(), spec.version_arg.clone());
        let cached_ver = {
            let guard = version_cache.read().await;
            guard.get(&ver_key).cloned()
        };
        let version = match cached_ver {
            Some(v) => v,
            None => {
                let probed = executor
                    .probe_version(
                        spec.binary.clone(),
                        spec.version_arg.clone(),
                        Duration::from_secs(3),
                    )
                    .await;
                let mut guard = version_cache.write().await;
                guard.entry(ver_key).or_insert(probed).clone()
            }
        };
        Some(CheckerCache::compute_key_with_digests(
            &spec.id,
            &version,
            ci_parity,
            discovered_config.as_deref(),
            &workspace_root,
            &files,
            file_digests.as_deref(),
        )?)
    } else {
        None
    };

    if let Some(key) = &cache_key
        && let Some(hit) = cache.get(key)
    {
        let stats = CheckerRunStats {
            checker_id: spec.id,
            cache_hit: true,
            exit_code: hit.exit_code,
            diagnostic_count: hit.diagnostics.len(),
            duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
            discovered_config,
        };
        return Ok((hit.diagnostics, stats));
    }

    let mode = if ci_parity {
        RunMode::CiParity
    } else {
        RunMode::Check
    };
    let cmd = spec.build_command(&CommandContext {
        workspace_root: workspace_root.clone(),
        files,
        mode,
        discovered_config: discovered_config.clone(),
    })?;

    let output = executor.execute(cmd, timeout).await?;
    let diagnostics = parse_checker_output(
        &spec,
        &output.stdout,
        &output.stderr,
        output.exit_code,
        &workspace_root,
    )?;

    if let Some(key) = cache_key {
        cache.insert(
            key,
            CachedResult {
                checker_id: spec.id.clone(),
                exit_code: output.exit_code,
                diagnostics: diagnostics.clone(),
            },
        );
    }

    let stats = CheckerRunStats {
        checker_id: spec.id,
        cache_hit: false,
        exit_code: output.exit_code,
        diagnostic_count: diagnostics.len(),
        duration_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        discovered_config,
    };

    Ok((diagnostics, stats))
}
