//! First-party OS-agnostic (Windows 11 + Linux + WSL 2) per-session sandbox,
//! profiles, OS confinement, CoW overlay workspaces, secret vaults, security guardrails,
//! and tamper-evident SHA-256 hash-chained audit logging.

pub mod audit;
pub mod command;
pub mod error;
pub mod fs_ops;
pub mod guardrails;
pub mod os_isolation;
pub mod overlay;
pub mod permission_engine;
pub mod policy;
pub mod profiles;
pub mod vault;
pub mod wsl;

use std::path::{Path, PathBuf};

pub use audit::{
    AuditEntry, AuditLog, AuditOutcome, AuditRecord, AuditTamperError, AuditTamperKind,
    AuditVerificationReport, GENESIS_HASH, verify_entries, verify_jsonl_file,
};
pub use command::{CommandOutput, CommandRequest, CommandSession, OutputChunk, StreamKind};
pub use error::SandboxError;
pub use fs_ops::{
    DirEntryInfo, EditFileResult, GrepMatch, ReadFileResult, WriteFileResult, compute_unified_diff,
};
pub use guardrails::{
    EscapeCheckReport, EscapeFinding, EscapeKind, InjectionCategory, InjectionIndicator,
    InjectionScreenResult, PromptInjectionScreener, RedactedSecret, RedactionResult, RiskSeverity,
    SandboxEscapeDetector, SanitizeResult, SecretKind, SecretRedactor, ToolOutputSanitizer,
};
pub use os_isolation::{
    AppContainerCapability, AppContainerConfig, AppContainerSidReport, BubblewrapConfig,
    CgroupV2Config, FirewallAction, FirewallDirection, HyperVLightweightVmConfig, IsolationGuard,
    JobTelemetry, LinuxIsolationCapabilities, SeccompProfile, SeccompSyscallRule,
    WindowsFirewallRuleSpec, WindowsSandboxConfig, WsbMappedFolder,
};
pub use overlay::{
    OverlayChangeKind, OverlayDiffReport, OverlayFileChange, OverlayPromoteReport, OverlayWorkspace,
};
pub use permission_engine::*;
pub use policy::{
    ApprovalCallback, ApprovalDecision, ApprovalMode, ApprovalRequest, NetworkPolicy,
    PolicyDecision, ResourceLimits, RuleSet, SandboxPolicy,
};
pub use profiles::{
    CapabilitiesReport, EnvPassthrough, FilesystemGrants, OsConfinementBackend, PolicyConfigFile,
    ProfileSwitchReceipt, ProfileSwitchRecord, SandboxConfigFile, SandboxProfile,
    SandboxProfileKind, SessionSandboxState, load_policy_toml, load_project_profile,
    load_sandbox_toml, policy_toml_path, sandbox_toml_path, save_policy_toml, save_sandbox_toml,
    write_project_templates,
};
#[cfg(windows)]
pub use vault::WindowsDpapiVault;
pub use vault::{
    EncryptedFileVault, InMemoryVault, LinuxSecretServiceSpec, LinuxSecretServiceVault,
    SecretVault, VaultSecret, default_os_vault,
};
pub use wsl::{
    WslCommandBridge, WslDistroInfo, decode_wsl_output, detect_wsl_distros, parse_wsl_list_output,
    windows_to_wsl_path, wsl_to_windows_path,
};

/// Unified first-party sandbox runtime enforcing profiles, approvals, path-jail,
/// OS isolation, optional CoW overlay workspace, guardrails, and hash-chained audit logging.
#[derive(Clone)]
pub struct SandboxRuntime {
    policy: SandboxPolicy,
    session_state: SessionSandboxState,
    approval_callback: Option<ApprovalCallback>,
    audit_log: Option<AuditLog>,
    overlay: Option<OverlayWorkspace>,
}

impl std::fmt::Debug for SandboxRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxRuntime")
            .field("policy", &self.policy)
            .field("session_state", &self.session_state)
            .field("has_approval_callback", &self.approval_callback.is_some())
            .field("has_audit_log", &self.audit_log.is_some())
            .field("has_overlay", &self.overlay.is_some())
            .finish()
    }
}

impl SandboxRuntime {
    /// Creates a sandbox runtime from a compiled `SandboxPolicy`.
    #[must_use]
    pub fn new(policy: SandboxPolicy) -> Self {
        let mut profile = SandboxProfile::standard();
        profile.approval_mode = policy.approval_mode();
        profile.network = policy.rules().network.clone();
        profile.limits = policy.limits().clone();
        profile.rules = policy.rules().clone();

        let session_state = SessionSandboxState::new(
            uuid::Uuid::new_v4().to_string(),
            policy.workspace_root().to_path_buf(),
            profile,
        );

        Self {
            policy,
            session_state,
            approval_callback: None,
            audit_log: None,
            overlay: None,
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

    /// Creates a per-session sandbox runtime from an explicit `session_id` and `SandboxProfile`.
    pub fn for_session(
        session_id: impl Into<String>,
        workspace_root: impl AsRef<Path>,
        profile: SandboxProfile,
    ) -> Result<Self, SandboxError> {
        let policy = profile.compile_policy(workspace_root)?;
        let session_state =
            SessionSandboxState::new(session_id, policy.workspace_root().to_path_buf(), profile);
        Ok(Self {
            policy,
            session_state,
            approval_callback: None,
            audit_log: None,
            overlay: None,
        })
    }

    /// Attaches an async approval callback invoked whenever policy returns `RequireApproval`.
    #[must_use]
    pub fn with_approval_callback(mut self, callback: ApprovalCallback) -> Self {
        self.approval_callback = Some(callback);
        self
    }

    /// Attaches an immutable SHA-256 hash-chained `AuditLog` to this runtime.
    #[must_use]
    pub fn with_audit_log(mut self, audit_log: AuditLog) -> Self {
        self.audit_log = Some(audit_log);
        self
    }

    /// Attaches a Copy-on-Write `OverlayWorkspace` isolating file mutations for this session.
    #[must_use]
    pub fn with_overlay(mut self, overlay: OverlayWorkspace) -> Self {
        self.session_state
            .set_overlay_root(Some(overlay.overlay_root().to_path_buf()));
        self.overlay = Some(overlay);
        self
    }

    #[must_use]
    pub fn policy(&self) -> &SandboxPolicy {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut SandboxPolicy {
        &mut self.policy
    }

    #[must_use]
    pub fn session_state(&self) -> &SessionSandboxState {
        &self.session_state
    }

    #[must_use]
    pub fn audit_log(&self) -> Option<&AuditLog> {
        self.audit_log.as_ref()
    }

    #[must_use]
    pub fn overlay(&self) -> Option<&OverlayWorkspace> {
        self.overlay.as_ref()
    }

    pub fn overlay_mut(&mut self) -> Option<&mut OverlayWorkspace> {
        self.overlay.as_mut()
    }

    /// Returns a structured `CapabilitiesReport` answering "What can this session do?".
    #[must_use]
    pub fn capabilities_report(&self) -> CapabilitiesReport {
        self.session_state.capabilities_report()
    }

    /// Switches the session's sandbox profile mid-session, bumping the epoch and minting a new
    /// recreation token, recompiling `SandboxPolicy`, and recording an audit entry if enabled.
    pub fn switch_profile(
        &mut self,
        new_profile: SandboxProfile,
        reason: impl Into<String>,
    ) -> Result<ProfileSwitchReceipt, SandboxError> {
        let reason_str = reason.into();
        let receipt = self
            .session_state
            .switch_profile(new_profile, reason_str.clone())?;
        self.policy = self
            .session_state
            .profile()
            .compile_policy(self.policy.workspace_root())?;
        self.record_audit(
            "switch_profile",
            AuditOutcome::Info,
            format!(
                "epoch {} -> {} ({:?} -> {:?}, token={}): {reason_str}",
                receipt.previous_epoch,
                receipt.new_epoch,
                receipt.previous_profile,
                receipt.new_profile,
                receipt.recreation_token
            ),
        );
        Ok(receipt)
    }

    /// Toggles local-only / air-gapped enforcement (zero outbound network), bumping the epoch.
    pub fn set_air_gapped(&mut self, enabled: bool) -> Result<ProfileSwitchReceipt, SandboxError> {
        let receipt = self.session_state.set_air_gapped(enabled);
        self.policy = self
            .session_state
            .profile()
            .compile_policy(self.policy.workspace_root())?;
        self.record_audit(
            "set_air_gapped",
            AuditOutcome::Info,
            format!(
                "air_gapped={enabled} epoch={} token={}",
                receipt.new_epoch, receipt.recreation_token
            ),
        );
        Ok(receipt)
    }

    /// Validates an outbound network target against the active session profile and air-gapped mode.
    #[must_use]
    pub fn check_network_target(&self, target: &str) -> EscapeCheckReport {
        let profile = self.session_state.profile();
        let report = SandboxEscapeDetector::new().check_network_target(
            target,
            &profile.effective_network_policy(),
            profile.air_gapped,
        );
        if report.escaped {
            self.record_audit(
                "network_check",
                AuditOutcome::Blocked,
                format!("blocked network target `{target}`"),
            );
        }
        report
    }

    /// Path-jailed read with optional 1-indexed inclusive line range.
    pub fn read_file(
        &self,
        path: impl AsRef<Path>,
        start_line: Option<usize>,
        end_line: Option<usize>,
    ) -> Result<ReadFileResult, SandboxError> {
        if let Some(ref overlay) = self.overlay {
            return overlay.read_file(path, start_line, end_line);
        }
        fs_ops::read_file(&self.policy, path, start_line, end_line)
    }

    /// Path-jailed atomic write gated by approval policy.
    pub async fn write_file(
        &self,
        path: impl AsRef<Path>,
        content: &str,
        create_dirs: bool,
    ) -> Result<WriteFileResult, SandboxError> {
        if !self.session_state.profile().write_enabled {
            let err = SandboxError::PathDenied {
                path: path.as_ref().to_path_buf(),
                rule: "profile_write_disabled".to_owned(),
            };
            self.record_audit("write_file", AuditOutcome::Denied, err.to_string());
            return Err(err);
        }
        let resolved = self.policy.resolve_and_check_path(path.as_ref())?;
        self.enforce_file_write_approval(&resolved, "write_file")
            .await?;
        let res = fs_ops::write_file(&self.policy, &resolved, content, create_dirs)?;
        self.record_audit(
            "write_file",
            AuditOutcome::Allowed,
            format!(
                "wrote {} bytes to {}",
                res.bytes_written,
                res.path.display()
            ),
        );
        Ok(res)
    }

    /// Path-jailed exact patch edit gated by approval policy, returning a unified diff.
    pub async fn edit_file(
        &self,
        path: impl AsRef<Path>,
        old_text: &str,
        new_text: &str,
        replace_all: bool,
    ) -> Result<EditFileResult, SandboxError> {
        if !self.session_state.profile().write_enabled {
            let err = SandboxError::PathDenied {
                path: path.as_ref().to_path_buf(),
                rule: "profile_write_disabled".to_owned(),
            };
            self.record_audit("edit_file", AuditOutcome::Denied, err.to_string());
            return Err(err);
        }
        let resolved = self.policy.resolve_and_check_path(path.as_ref())?;
        self.enforce_file_write_approval(&resolved, "edit_file")
            .await?;
        let res = fs_ops::edit_file(&self.policy, &resolved, old_text, new_text, replace_all)?;
        self.record_audit(
            "edit_file",
            AuditOutcome::Allowed,
            format!(
                "edited {} ({} replacement(s))",
                res.path.display(),
                res.replacements
            ),
        );
        Ok(res)
    }

    /// Path-jailed file deletion gated by approval policy.
    pub async fn delete_file(&self, path: impl AsRef<Path>) -> Result<PathBuf, SandboxError> {
        if !self.session_state.profile().write_enabled {
            let err = SandboxError::PathDenied {
                path: path.as_ref().to_path_buf(),
                rule: "profile_write_disabled".to_owned(),
            };
            self.record_audit("delete_file", AuditOutcome::Denied, err.to_string());
            return Err(err);
        }
        let resolved = self.policy.resolve_and_check_path(path.as_ref())?;
        self.enforce_file_write_approval(&resolved, "delete_file")
            .await?;
        let deleted = fs_ops::delete_file(&self.policy, &resolved)?;
        self.record_audit(
            "delete_file",
            AuditOutcome::Allowed,
            format!("deleted {}", deleted.display()),
        );
        Ok(deleted)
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
            PolicyDecision::Allow => {
                self.record_audit(
                    "run_command",
                    AuditOutcome::Allowed,
                    format!("cmd={display}"),
                );
            }
            PolicyDecision::Deny { reason } => {
                self.record_audit(
                    "run_command",
                    AuditOutcome::Denied,
                    format!("cmd={display} reason={reason}"),
                );
                return Err(SandboxError::CommandDenied { reason });
            }
            PolicyDecision::RequireApproval { reason } => {
                let key = format!("cmd:{}", display.trim());
                if let Err(err) = self
                    .request_approval("run_command", &display, &reason, &key)
                    .await
                {
                    self.record_audit(
                        "run_command",
                        AuditOutcome::Denied,
                        format!("cmd={display} approval_rejected={err}"),
                    );
                    return Err(err);
                }
                self.record_audit(
                    "run_command",
                    AuditOutcome::Approved,
                    format!("cmd={display}"),
                );
            }
        }
        CommandSession::spawn(&self.policy, request)
    }

    /// Runs a command to completion inside the sandbox and returns captured output + exit code.
    ///
    /// When `secret_redaction` is active on the session profile, known secret tokens are scrubbed
    /// from captured `stdout` and `stderr` before returning to callers or UI.
    pub async fn run_command(
        &self,
        request: &CommandRequest,
    ) -> Result<CommandOutput, SandboxError> {
        let session = self.spawn_command(request).await?;
        let mut output = session.wait().await?;
        if self.session_state.profile().secret_redaction {
            let redactor = SecretRedactor::new();
            output.stdout = redactor.redact_str(&output.stdout);
            output.stderr = redactor.redact_str(&output.stderr);
        }
        Ok(output)
    }

    async fn enforce_file_write_approval(
        &self,
        resolved: &Path,
        action: &str,
    ) -> Result<(), SandboxError> {
        match self.policy.evaluate_file_write(resolved) {
            PolicyDecision::Allow => Ok(()),
            PolicyDecision::Deny { reason } => {
                self.record_audit(
                    action,
                    AuditOutcome::Denied,
                    format!("path={} reason={reason}", resolved.display()),
                );
                Err(SandboxError::PathDenied {
                    path: resolved.to_path_buf(),
                    rule: reason,
                })
            }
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

    fn record_audit(&self, action: &str, outcome: AuditOutcome, detail: String) {
        if !self.session_state.profile().audit_enabled {
            return;
        }
        if let Some(ref log) = self.audit_log {
            let _ = log.append(AuditRecord::new(
                self.session_state.session_id(),
                action,
                self.session_state.profile().kind.as_str(),
                outcome,
                detail,
            ));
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
            uuid::Uuid::new_v4()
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

        assert!(runtime.read_file("../outside.txt", None, None).is_err());
        assert!(runtime.write_file(".env", "SECRET=1", false).await.is_err());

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

        let denied = runtime
            .run_command(&CommandRequest::shell("git push origin main"))
            .await;
        assert!(matches!(denied, Err(SandboxError::CommandDenied { .. })));

        let rejected = runtime
            .run_command(&CommandRequest::shell("echo blocked_cmd"))
            .await;
        assert!(matches!(rejected, Err(SandboxError::ApprovalDenied { .. })));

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
