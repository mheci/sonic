use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{Mutex, broadcast};
use tokio::task::JoinHandle;

use crate::error::SandboxError;
use crate::os_isolation::IsolationGuard;
use crate::policy::SandboxPolicy;

/// Stream origin for a captured output chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StreamKind {
    Stdout,
    Stderr,
}

/// Real-time streaming output chunk emitted by `CommandSession`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputChunk {
    pub stream: StreamKind,
    pub data: String,
    pub timestamp_ms: u64,
}

/// Specification for spawning or running a sandboxed command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandRequest {
    /// Executable program name/path; when `None`, `shell_command` runs via the OS shell.
    pub program: Option<String>,
    /// Arguments passed to `program`.
    pub args: Vec<String>,
    /// Shell command string (used when `program` is `None`).
    pub shell_command: Option<String>,
    /// Optional working directory (must pass path-jail check; defaults to workspace root).
    pub cwd: Option<PathBuf>,
    /// Additional environment variables.
    pub env: HashMap<String, String>,
    /// Optional execution timeout override in milliseconds.
    pub timeout_ms: Option<u64>,
    /// Virtual terminal columns metadata for PTY-aware tools.
    pub pty_cols: u16,
    /// Virtual terminal rows metadata for PTY-aware tools.
    pub pty_rows: u16,
}

impl CommandRequest {
    /// Creates a shell command request with sensible defaults.
    #[must_use]
    pub fn shell(command: impl Into<String>) -> Self {
        Self {
            program: None,
            args: Vec::new(),
            shell_command: Some(command.into()),
            cwd: None,
            env: HashMap::new(),
            timeout_ms: None,
            pty_cols: 120,
            pty_rows: 40,
        }
    }

    /// Creates a direct executable invocation request.
    #[must_use]
    pub fn exec(program: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            program: Some(program.into()),
            args,
            shell_command: None,
            cwd: None,
            env: HashMap::new(),
            timeout_ms: None,
            pty_cols: 120,
            pty_rows: 40,
        }
    }

    /// Returns a human-readable command summary for policy matching and approval prompts.
    #[must_use]
    pub fn display_command(&self) -> String {
        if let Some(ref shell_cmd) = self.shell_command {
            shell_cmd.clone()
        } else if let Some(ref prog) = self.program {
            if self.args.is_empty() {
                prog.clone()
            } else {
                format!("{prog} {}", self.args.join(" "))
            }
        } else {
            String::new()
        }
    }
}

/// Final result of a completed sandboxed command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommandOutput {
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub timed_out: bool,
    pub duration_ms: u64,
    pub truncated: bool,
    pub peak_memory_bytes: Option<u64>,
}

/// Interactive handle to a running sandboxed command with streaming stdout/stderr and stdin write.
pub struct CommandSession {
    child: Child,
    stdin: Option<ChildStdin>,
    isolation: IsolationGuard,
    output_tx: broadcast::Sender<OutputChunk>,
    stdout_buf: Arc<Mutex<Vec<u8>>>,
    stderr_buf: Arc<Mutex<Vec<u8>>>,
    truncated: Arc<std::sync::atomic::AtomicBool>,
    stdout_task: Option<JoinHandle<()>>,
    stderr_task: Option<JoinHandle<()>>,
    started_at: Instant,
    timeout: Duration,
}

impl CommandSession {
    /// Spawns a child process inside the configured path-jail and OS isolation container.
    pub(crate) fn spawn(
        policy: &SandboxPolicy,
        request: &CommandRequest,
    ) -> Result<Self, SandboxError> {
        let cwd = match request.cwd {
            Some(ref dir) => policy.resolve_and_check_path(dir)?,
            None => policy.workspace_root().to_path_buf(),
        };

        let mut cmd = if let Some(ref prog) = request.program {
            let mut c = Command::new(prog);
            c.args(&request.args);
            c
        } else if let Some(ref shell_cmd) = request.shell_command {
            #[cfg(windows)]
            {
                let mut c = Command::new("cmd.exe");
                c.args(["/C", shell_cmd]);
                c
            }
            #[cfg(not(windows))]
            {
                let has_bash = std::env::var_os("PATH").is_some_and(|paths| {
                    std::env::split_paths(&paths).any(|dir| dir.join("bash").is_file())
                });
                let mut c = if has_bash {
                    Command::new("bash")
                } else {
                    Command::new("sh")
                };
                c.args(["-c", shell_cmd]);
                c
            }
        } else {
            return Err(SandboxError::InvalidConfig(
                "CommandRequest must set either program or shell_command".to_owned(),
            ));
        };

        cmd.current_dir(&cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("COLUMNS", request.pty_cols.to_string())
            .env("LINES", request.pty_rows.to_string())
            .envs(&request.env)
            .kill_on_drop(true);

        let mut child = cmd.spawn()?;
        let isolation = IsolationGuard::attach(&child, policy.limits())?;

        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let (output_tx, _) = broadcast::channel(256);
        let stdout_buf = Arc::new(Mutex::new(Vec::new()));
        let stderr_buf = Arc::new(Mutex::new(Vec::new()));
        let truncated = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let max_output = policy.limits().max_output_bytes;

        let stdout_task = stdout.map(|reader| {
            spawn_stream_reader(
                reader,
                StreamKind::Stdout,
                output_tx.clone(),
                Arc::clone(&stdout_buf),
                Arc::clone(&truncated),
                max_output,
            )
        });
        let stderr_task = stderr.map(|reader| {
            spawn_stream_reader(
                reader,
                StreamKind::Stderr,
                output_tx.clone(),
                Arc::clone(&stderr_buf),
                Arc::clone(&truncated),
                max_output,
            )
        });

        let timeout_ms = request
            .timeout_ms
            .unwrap_or(policy.limits().max_execution_ms)
            .min(policy.limits().max_execution_ms);

        Ok(Self {
            child,
            stdin,
            isolation,
            output_tx,
            stdout_buf,
            stderr_buf,
            truncated,
            stdout_task,
            stderr_task,
            started_at: Instant::now(),
            timeout: Duration::from_millis(timeout_ms),
        })
    }

    /// Subscribes to live stdout/stderr `OutputChunk`s.
    #[must_use]
    pub fn subscribe_output(&self) -> broadcast::Receiver<OutputChunk> {
        self.output_tx.subscribe()
    }

    /// Writes bytes to the running command's standard input.
    pub async fn write_stdin(&mut self, data: &[u8]) -> Result<(), SandboxError> {
        let Some(ref mut stdin) = self.stdin else {
            return Err(SandboxError::InvalidConfig(
                "stdin is already closed".to_owned(),
            ));
        };
        stdin.write_all(data).await?;
        stdin.flush().await?;
        Ok(())
    }

    /// Closes standard input so the child receives EOF.
    pub fn close_stdin(&mut self) {
        self.stdin = None;
    }

    /// Forcefully terminates the running command and its isolated process tree.
    pub async fn kill(&mut self) -> Result<(), SandboxError> {
        let _ = self.isolation.terminate();
        let _ = self.child.kill().await;
        Ok(())
    }

    /// Waits for the command to finish (or enforces its hard timeout), collecting output.
    pub async fn wait(mut self) -> Result<CommandOutput, SandboxError> {
        // Close stdin if caller didn't interact so non-interactive commands don't block on EOF.
        self.stdin = None;

        let mut timed_out = false;
        let exit_code = match tokio::time::timeout(self.timeout, self.child.wait()).await {
            Ok(Ok(status)) => status.code(),
            Ok(Err(err)) => return Err(SandboxError::Io(err)),
            Err(_) => {
                timed_out = true;
                let _ = self.isolation.terminate();
                let _ = self.child.kill().await;
                let _ = self.child.wait().await;
                None
            }
        };

        if let Some(handle) = self.stdout_task.take() {
            let _ = handle.await;
        }
        if let Some(handle) = self.stderr_task.take() {
            let _ = handle.await;
        }

        let stdout = String::from_utf8_lossy(&self.stdout_buf.lock().await).into_owned();
        let stderr = String::from_utf8_lossy(&self.stderr_buf.lock().await).into_owned();
        let duration_ms = u64::try_from(self.started_at.elapsed().as_millis()).unwrap_or(u64::MAX);
        let truncated = self.truncated.load(std::sync::atomic::Ordering::Relaxed);
        let peak_memory_bytes = self.isolation.peak_memory_bytes();

        Ok(CommandOutput {
            exit_code,
            stdout,
            stderr,
            timed_out,
            duration_ms,
            truncated,
            peak_memory_bytes,
        })
    }
}

fn spawn_stream_reader<R: AsyncRead + Unpin + Send + 'static>(
    mut reader: R,
    kind: StreamKind,
    tx: broadcast::Sender<OutputChunk>,
    buffer: Arc<Mutex<Vec<u8>>>,
    truncated: Arc<std::sync::atomic::AtomicBool>,
    max_bytes: usize,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        let mut chunk = [0u8; 4096];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let slice = &chunk[..n];
                    let text = String::from_utf8_lossy(slice).into_owned();
                    let now_ms = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
                        .unwrap_or(0);
                    let _ = tx.send(OutputChunk {
                        stream: kind,
                        data: text,
                        timestamp_ms: now_ms,
                    });

                    let mut guard = buffer.lock().await;
                    let remaining = max_bytes.saturating_sub(guard.len());
                    if remaining == 0 {
                        truncated.store(true, std::sync::atomic::Ordering::Relaxed);
                    } else if slice.len() > remaining {
                        guard.extend_from_slice(&slice[..remaining]);
                        truncated.store(true, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        guard.extend_from_slice(slice);
                    }
                }
            }
        }
    })
}
