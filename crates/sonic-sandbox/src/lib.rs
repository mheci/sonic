//! First-party OS-agnostic (Windows 11 + Linux) sandbox, rule sets, file operations, and PTY runner.

pub mod command;
pub mod error;
pub mod fs_ops;
pub mod os_isolation;
pub mod policy;

use std::path::{Path, PathBuf};

pub use command::{CommandOutput, CommandRequest, CommandSession, OutputChunk, StreamKind};
pub use error::SandboxError;
pub use fs_ops::{
    DirEntryInfo, EditFileResult, GrepMatch, ReadFileResult, WriteFileResult, compute_unified_diff,
};
pub use os_isolation::IsolationGuard;
pub use policy::{
    ApprovalCallback, ApprovalDecision, ApprovalMode, ApprovalRequest, NetworkPolicy,
    PolicyDecision, ResourceLimits, RuleSet, SandboxPolicy,
};

/// Unified first-party sandbox runtime enforcing policy, approvals, path-jail, and OS isolation.
#[derive(Clone)]
pub struct SandboxRuntime {
    policy: SandboxPolicy,
    approval_callback: Option<ApprovalCallback>,
}

impl std::fmt::Debug for SandboxRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxRuntime")
            .field("policy", &self.policy)
            .field("has_approval_callback", &self.approval_callback.is_some())
            .finish()
    }
}

impl SandboxRuntime {
    /// Creates a sandbox runtime from a compiled `SandboxPolicy`.
    #[must_use]
    pub fn new(policy: SandboxPolicy) -> Self {
        Self {
            policy,
            approval_callback: None,
        }
    }

    /// Creates a sandbox runtime for `workspace_root` with default rules and the chosen `ApprovalMode`.
    pub fn for_workspace(
        workspace_root: impl AsRef<Path>,
        approval_mode: ApprovalMode,
    ) -> Result<Self, SandboxError> {
        let policy = SandboxPolicy::new(workspace_root, approval_mode, RuleSet::default())?;
        Ok(Self::new(policy))
    }

    /// Attaches an async approval callback invoked whenever policy returns `RequireApproval`.
    #[must_use]
    pub fn with_approval_callback(mut self, callback: ApprovalCallback) -> Self {
        self.approval_callback = Some(callback);
        self
    }

    #[must_use]
    pub fn policy(&self) -> &SandboxPolicy {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut SandboxPolicy {
        &mut self.policy
    }

    /// Path-jailed read with optional 1-indexed inclusive line range.
    pub fn read_file(
        &self,
        path: impl AsRef<Path>,
        start_line: Option<usize>,
        end_line: Option<usize>,
    ) -> Result<ReadFileResult, SandboxError> {
        fs_ops::read_file(&self.policy, path, start_line, end_line)
    }

    /// Path-jailed atomic write gated by approval policy.
    pub async fn write_file(
        &self,
        path: impl AsRef<Path>,
        content: &str,
        create_dirs: bool,
    ) -> Result<WriteFileResult, SandboxError> {
        let resolved = self.policy.resolve_and_check_path(path.as_ref())?;
        self.enforce_file_write_approval(&resolved, "write_file")
            .await?;
        fs_ops::write_file(&self.policy, &resolved, content, create_dirs)
    }

    /// Path-jailed exact patch edit gated by approval policy, returning a unified diff.
    pub async fn edit_file(
        &self,
        path: impl AsRef<Path>,
        old_text: &str,
        new_text: &str,
        replace_all: bool,
    ) -> Result<EditFileResult, SandboxError> {
        let resolved = self.policy.resolve_and_check_path(path.as_ref())?;
        self.enforce_file_write_approval(&resolved, "edit_file")
            .await?;
        fs_ops::edit_file(&self.policy, &resolved, old_text, new_text, replace_all)
    }

    /// Path-jailed file deletion gated by approval policy.
    pub async fn delete_file(&self, path: impl AsRef<Path>) -> Result<PathBuf, SandboxError> {
        let resolved = self.policy.resolve_and_check_path(path.as_ref())?;
        self.enforce_file_write_approval(&resolved, "delete_file")
            .await?;
        fs_ops::delete_file(&self.policy, &resolved)
    }

    /// Path-jailed directory listing.
    pub fn list_dir(
        &self,
        path: impl AsRef<Path>,
        max_depth: Option<usize>,
    ) -> Result<Vec<DirEntryInfo>, SandboxError> {
        fs_ops::list_dir(&self.policy, path, max_depth)
    }

    /// Path-jailed glob discovery.
    pub fn glob_files(
        &self,
        pattern: &str,
        base_dir: Option<&Path>,
        max_results: usize,
    ) -> Result<Vec<PathBuf>, SandboxError> {
        fs_ops::glob_files(&self.policy, pattern, base_dir, max_results)
    }

    /// Path-jailed regex search across workspace text files.
    pub fn grep_search(
        &self,
        query: &str,
        base_dir: Option<&Path>,
        glob_filter: Option<&str>,
        case_insensitive: bool,
        max_results: usize,
    ) -> Result<Vec<GrepMatch>, SandboxError> {
        fs_ops::grep_search(
            &self.policy,
            query,
            base_dir,
            glob_filter,
            case_insensitive,
            max_results,
        )
    }

    /// Spawns an interactive sandboxed `CommandSession` after checking policy and approvals.
    pub async fn spawn_command(
        &self,
        request: &CommandRequest,
    ) -> Result<CommandSession, SandboxError> {
        let display = request.display_command();
        match self.policy.evaluate_command(&display) {
            PolicyDecision::Allow => {}
            PolicyDecision::Deny { reason } => {
                return Err(SandboxError::CommandDenied { reason });
            }
            PolicyDecision::RequireApproval { reason } => {
                let key = format!("cmd:{}", display.trim());
                self.request_approval("run_command", &display, &reason, &key)
                    .await?;
            }
        }
        CommandSession::spawn(&self.policy, request)
    }

    /// Runs a command to completion inside the sandbox and returns captured output + exit code.
    pub async fn run_command(
        &self,
        request: &CommandRequest,
    ) -> Result<CommandOutput, SandboxError> {
        let session = self.spawn_command(request).await?;
        session.wait().await
    }

    async fn enforce_file_write_approval(
        &self,
        resolved: &Path,
        action: &str,
    ) -> Result<(), SandboxError> {
        match self.policy.evaluate_file_write(resolved) {
            PolicyDecision::Allow => Ok(()),
            PolicyDecision::Deny { reason } => Err(SandboxError::PathDenied {
                path: resolved.to_path_buf(),
                rule: reason,
            }),
            PolicyDecision::RequireApproval { reason } => {
                let target = resolved.display().to_string();
                let key = format!("write:{target}");
                self.request_approval(action, &target, &reason, &key).await
            }
        }
    }

    async fn request_approval(
        &self,
        action: &str,
        target: &str,
        reason: &str,
        session_key: &str,
    ) -> Result<(), SandboxError> {
        let Some(ref cb) = self.approval_callback else {
            return Err(SandboxError::ApprovalDenied {
                reason: format!("no approval callback configured ({reason})"),
            });
        };
        let decision = cb(ApprovalRequest {
            action: action.to_owned(),
            target: target.to_owned(),
            reason: reason.to_owned(),
        })
        .await;

        match decision {
            ApprovalDecision::ApproveOnce => Ok(()),
            ApprovalDecision::ApproveSession => {
                self.policy.remember_session_approval(session_key);
                Ok(())
            }
            ApprovalDecision::Deny(why) => Err(SandboxError::ApprovalDenied { reason: why }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn make_temp_workspace(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sonic_sandbox_test_{}_{}",
            label,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp workspace");
        dir
    }

    #[test]
    fn toml_and_markdown_ruleset_parsing() {
        let toml_src = r#"
            name = "strict"
            description = "Strict coding rules"
            path_allow = ["src/**", "Cargo.toml"]
            path_deny = ["**/.env", "**/secrets/**"]
            command_deny = ["git push"]
            safe_commands = ["^cargo test"]
            [limits]
            max_execution_ms = 15000
            max_memory_bytes = 536870912
        "#;
        let parsed = RuleSet::from_toml_str(toml_src).expect("parse toml rules");
        assert_eq!(parsed.name, "strict");
        assert_eq!(parsed.limits.max_execution_ms, 15_000);

        let md_src = "---\nname: project-rules\npath_deny:\n  - \"**/*.secret\"\n---\n# Rules\n- deny_cmd: curl\n- Always run cargo clippy before committing.\n";
        let md_parsed = RuleSet::from_markdown_str(md_src).expect("parse markdown rules");
        assert_eq!(md_parsed.name, "project-rules");
        assert!(md_parsed.path_deny.iter().any(|p| p == "**/*.secret"));
        assert!(md_parsed.command_deny.iter().any(|c| c == "curl"));
        assert_eq!(md_parsed.instructions.len(), 1);
    }

    #[tokio::test]
    async fn path_jail_blocks_escape_and_denied_globs() {
        let ws = make_temp_workspace("jail");
        let runtime = SandboxRuntime::for_workspace(&ws, ApprovalMode::AutoSafe).expect("runtime");

        // Escape via parent traversal must fail
        assert!(runtime.read_file("../outside.txt", None, None).is_err());

        // Denied `.env` must fail
        assert!(runtime.write_file(".env", "SECRET=1", false).await.is_err());

        // Normal file read/write/edit/glob/grep/delete inside workspace works
        let write_res = runtime
            .write_file(
                "src/demo.rs",
                "fn main() {\n    println!(\"hi\");\n}\n",
                true,
            )
            .await
            .expect("write inside workspace");
        assert!(write_res.created);

        let read_res = runtime
            .read_file("src/demo.rs", Some(1), Some(2))
            .expect("read line range");
        assert_eq!(read_res.total_lines, 3);
        assert!(read_res.content.contains("println!"));

        let edit_res = runtime
            .edit_file(
                "src/demo.rs",
                "println!(\"hi\");",
                "println!(\"sonic\");",
                false,
            )
            .await
            .expect("edit file");
        assert_eq!(edit_res.replacements, 1);
        assert!(edit_res.unified_diff.contains("-    println!(\"hi\");"));
        assert!(edit_res.unified_diff.contains("+    println!(\"sonic\");"));

        let globs = runtime.glob_files("**/*.rs", None, 20).expect("glob files");
        assert_eq!(globs.len(), 1);

        let hits = runtime
            .grep_search("sonic", None, Some("*.rs"), false, 20)
            .expect("grep search");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].line_number, 2);

        runtime.delete_file("src/demo.rs").await.expect("delete");
        assert!(!ws.join("src/demo.rs").exists());

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn command_execution_isolation_and_approval_gate() {
        let ws = make_temp_workspace("cmd");
        let deny_cb: ApprovalCallback = Arc::new(|req| {
            Box::pin(async move {
                if req.target.contains("approved_echo") {
                    ApprovalDecision::ApproveOnce
                } else {
                    ApprovalDecision::Deny("blocked in test".to_owned())
                }
            })
        });

        let runtime = SandboxRuntime::for_workspace(&ws, ApprovalMode::Ask)
            .expect("runtime")
            .with_approval_callback(deny_cb);

        // Denied by command_deny regardless of callback
        let denied = runtime
            .run_command(&CommandRequest::shell("git push origin main"))
            .await;
        assert!(matches!(denied, Err(SandboxError::CommandDenied { .. })));

        // Denied by approval callback
        let rejected = runtime
            .run_command(&CommandRequest::shell("echo blocked_cmd"))
            .await;
        assert!(matches!(rejected, Err(SandboxError::ApprovalDenied { .. })));

        // Approved command runs inside OS Job Object / isolation container and captures stdout
        let ok = runtime
            .run_command(&CommandRequest::shell("echo approved_echo"))
            .await
            .expect("approved echo runs");
        assert_eq!(ok.exit_code, Some(0));
        assert!(!ok.timed_out);
        assert!(ok.stdout.contains("approved_echo"));

        let _ = std::fs::remove_dir_all(&ws);
    }

    #[tokio::test]
    async fn command_timeout_kills_process_tree() {
        let ws = make_temp_workspace("timeout");
        let mut rules = RuleSet::default();
        rules.limits.max_execution_ms = 5_000;
        let policy = SandboxPolicy::new(&ws, ApprovalMode::FullAuto, rules).expect("policy");
        let runtime = SandboxRuntime::new(policy);

        let mut req = if cfg!(windows) {
            CommandRequest::shell("ping -n 10 127.0.0.1")
        } else {
            CommandRequest::shell("sleep 10")
        };
        req.timeout_ms = Some(300);

        let out = runtime.run_command(&req).await.expect("timed out result");
        assert!(out.timed_out);

        let _ = std::fs::remove_dir_all(&ws);
    }
}
