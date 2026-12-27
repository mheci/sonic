//! Per-session sandbox profiles (`Strict`, `Standard`, `Relaxed`, `Custom`),
//! mid-session profile switching with explicit session re-creation epoch/token,
//! `CapabilitiesReport`, air-gapped mode enforcement, and `.sonic/sandbox.toml` / `.sonic/policy.toml` I/O.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::SandboxError;
use crate::policy::{ApprovalMode, NetworkPolicy, ResourceLimits, RuleSet, SandboxPolicy};

/// First-class sandbox profile kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SandboxProfileKind {
    /// Maximum confinement: AppContainer/bwrap, no network, workspace-only writes, no secrets, overlay on.
    Strict,
    /// Balanced default: AppContainer/Job Object, workspace writes, network allowlist, secret redaction.
    #[default]
    Standard,
    /// Developer-friendly: Job Object, network on (unless air-gapped), env passthrough, still audited.
    Relaxed,
    /// Every capability toggled individually.
    Custom,
}

impl SandboxProfileKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Standard => "standard",
            Self::Relaxed => "relaxed",
            Self::Custom => "custom",
        }
    }
}

/// Environment variable passthrough policy for sandboxed child processes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum EnvPassthrough {
    /// Minimal safe OS baseline only (e.g. `PATH`, `LANG`, `TERM`, `TEMP`).
    #[default]
    Minimal,
    /// Explicit allowlist of variable names (sensitive keys still scrubbed unless vault access permitted).
    AllowList { keys: Vec<String> },
    /// Pass host environment through except explicitly denied variable names.
    Full { blocked_keys: Vec<String> },
}

/// OS confinement backend selected for a sandbox profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsConfinementBackend {
    WindowsAppContainer,
    WindowsJobObject,
    WindowsSandboxWsb,
    HyperVLightweightVm,
    LinuxBubblewrap,
    LinuxSeccompCgroup,
    ProcessGroupFallback,
}

impl OsConfinementBackend {
    /// Default strong confinement backend for the current host OS.
    #[must_use]
    pub const fn default_strict() -> Self {
        if cfg!(windows) {
            Self::WindowsAppContainer
        } else {
            Self::LinuxBubblewrap
        }
    }

    /// Default balanced confinement backend for the current host OS.
    #[must_use]
    pub const fn default_standard() -> Self {
        if cfg!(windows) {
            Self::WindowsAppContainer
        } else {
            Self::LinuxSeccompCgroup
        }
    }

    /// Default relaxed confinement backend for the current host OS.
    #[must_use]
    pub const fn default_relaxed() -> Self {
        if cfg!(windows) {
            Self::WindowsJobObject
        } else {
            Self::ProcessGroupFallback
        }
    }
}

/// Complete, individually toggleable per-session sandbox profile specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SandboxProfile {
    pub kind: SandboxProfileKind,
    pub name: String,
    pub description: String,
    pub approval_mode: ApprovalMode,
    pub write_enabled: bool,
    pub workspace_only_writes: bool,
    pub extra_allowed_roots: Vec<PathBuf>,
    pub network: NetworkPolicy,
    pub air_gapped: bool,
    pub env_passthrough: EnvPassthrough,
    pub secret_redaction: bool,
    pub vault_access_allowed: bool,
    pub overlay_enabled: bool,
    pub audit_enabled: bool,
    pub confinement_backend: OsConfinementBackend,
    pub limits: ResourceLimits,
    pub rules: RuleSet,
}

impl SandboxProfile {
    /// Strict profile: AppContainer/bwrap, no network, workspace-only writes, no secrets, overlay active.
    #[must_use]
    pub fn strict() -> Self {
        let limits = ResourceLimits {
            max_execution_ms: 30_000,
            max_memory_bytes: 512 * 1024 * 1024, // 512 MiB
            max_output_bytes: 512 * 1024,        // 512 KiB
            max_cpu_seconds: Some(30),
            max_file_read_bytes: 2 * 1024 * 1024, // 2 MiB
        };
        let rules = RuleSet {
            name: "strict".to_owned(),
            description: "Strict confinement: no network, no secrets, workspace-only writes"
                .to_owned(),
            network: NetworkPolicy::Disabled,
            limits: limits.clone(),
            ..RuleSet::default()
        };

        Self {
            kind: SandboxProfileKind::Strict,
            name: "strict".to_owned(),
            description: rules.description.clone(),
            approval_mode: ApprovalMode::Ask,
            write_enabled: true,
            workspace_only_writes: true,
            extra_allowed_roots: Vec::new(),
            network: NetworkPolicy::Disabled,
            air_gapped: false,
            env_passthrough: EnvPassthrough::Minimal,
            secret_redaction: true,
            vault_access_allowed: false,
            overlay_enabled: true,
            audit_enabled: true,
            confinement_backend: OsConfinementBackend::default_strict(),
            limits: rules.limits.clone(),
            rules,
        }
    }

    /// Standard profile: AppContainer/Job Object, workspace writes, network allowlist, secret redaction.
    #[must_use]
    pub fn standard() -> Self {
        let allowlist = NetworkPolicy::AllowList {
            hosts: vec![
                "crates.io".to_owned(),
                "*.crates.io".to_owned(),
                "github.com".to_owned(),
                "api.github.com".to_owned(),
                "registry.npmjs.org".to_owned(),
                "pypi.org".to_owned(),
            ],
        };
        let limits = ResourceLimits {
            max_execution_ms: 60_000,
            max_memory_bytes: 2 * 1024 * 1024 * 1024, // 2 GiB
            max_output_bytes: 1024 * 1024,            // 1 MiB
            max_cpu_seconds: Some(60),
            max_file_read_bytes: 4 * 1024 * 1024, // 4 MiB
        };
        let rules = RuleSet {
            name: "standard".to_owned(),
            description:
                "Standard confinement: workspace writes, network allowlist, secret redaction"
                    .to_owned(),
            network: allowlist.clone(),
            limits: limits.clone(),
            ..RuleSet::default()
        };

        Self {
            kind: SandboxProfileKind::Standard,
            name: "standard".to_owned(),
            description: rules.description.clone(),
            approval_mode: ApprovalMode::AutoSafe,
            write_enabled: true,
            workspace_only_writes: true,
            extra_allowed_roots: Vec::new(),
            network: allowlist,
            air_gapped: false,
            env_passthrough: EnvPassthrough::AllowList {
                keys: vec![
                    "PATH".to_owned(),
                    "HOME".to_owned(),
                    "USERPROFILE".to_owned(),
                    "TEMP".to_owned(),
                    "TMP".to_owned(),
                    "CARGO_HOME".to_owned(),
                    "RUSTUP_HOME".to_owned(),
                    "LANG".to_owned(),
                    "TERM".to_owned(),
                ],
            },
            secret_redaction: true,
            vault_access_allowed: false,
            overlay_enabled: false,
            audit_enabled: true,
            confinement_backend: OsConfinementBackend::default_standard(),
            limits: rules.limits.clone(),
            rules,
        }
    }

    /// Relaxed profile: Job Object, network on (unless air-gapped), env passthrough, still audited.
    #[must_use]
    pub fn relaxed() -> Self {
        let limits = ResourceLimits {
            max_execution_ms: 300_000,
            max_memory_bytes: 4 * 1024 * 1024 * 1024, // 4 GiB
            max_output_bytes: 4 * 1024 * 1024,        // 4 MiB
            max_cpu_seconds: Some(300),
            max_file_read_bytes: 8 * 1024 * 1024, // 8 MiB
        };
        let rules = RuleSet {
            name: "relaxed".to_owned(),
            description:
                "Relaxed confinement: Job Object, network enabled, env passthrough, still audited"
                    .to_owned(),
            network: NetworkPolicy::Unrestricted,
            limits: limits.clone(),
            ..RuleSet::default()
        };

        Self {
            kind: SandboxProfileKind::Relaxed,
            name: "relaxed".to_owned(),
            description: rules.description.clone(),
            approval_mode: ApprovalMode::FullAuto,
            write_enabled: true,
            workspace_only_writes: false,
            extra_allowed_roots: Vec::new(),
            network: NetworkPolicy::Unrestricted,
            air_gapped: false,
            env_passthrough: EnvPassthrough::Full {
                blocked_keys: vec![
                    "AWS_SECRET_ACCESS_KEY".to_owned(),
                    "SSH_AUTH_SOCK".to_owned(),
                ],
            },
            secret_redaction: true,
            vault_access_allowed: true,
            overlay_enabled: false,
            audit_enabled: true,
            confinement_backend: OsConfinementBackend::default_relaxed(),
            limits: rules.limits.clone(),
            rules,
        }
    }

    /// Builds a `Custom` profile seeded from `Standard` with `kind = Custom` so every capability can be toggled.
    #[must_use]
    pub fn custom(name: impl Into<String>) -> Self {
        let mut profile = Self::standard();
        profile.kind = SandboxProfileKind::Custom;
        profile.name = name.into();
        profile.description = "Custom per-capability sandbox profile".to_owned();
        profile
    }

    /// Constructs the preset matching `kind`.
    #[must_use]
    pub fn from_kind(kind: SandboxProfileKind) -> Self {
        match kind {
            SandboxProfileKind::Strict => Self::strict(),
            SandboxProfileKind::Standard => Self::standard(),
            SandboxProfileKind::Relaxed => Self::relaxed(),
            SandboxProfileKind::Custom => Self::custom("custom"),
        }
    }

    /// Returns the effective network policy after enforcing `air_gapped`.
    #[must_use]
    pub fn effective_network_policy(&self) -> NetworkPolicy {
        if self.air_gapped {
            NetworkPolicy::Disabled
        } else {
            self.network.clone()
        }
    }

    /// Enables or disables local-only / air-gapped enforcement (zero outbound network).
    pub fn set_air_gapped(&mut self, air_gapped: bool) {
        self.air_gapped = air_gapped;
        if air_gapped {
            self.network = NetworkPolicy::Disabled;
            self.rules.network = NetworkPolicy::Disabled;
        }
    }

    /// Compiles this profile into an enforceable `SandboxPolicy` rooted at `workspace_root`.
    pub fn compile_policy(
        &self,
        workspace_root: impl AsRef<Path>,
    ) -> Result<SandboxPolicy, SandboxError> {
        let mut rules = self.rules.clone();
        rules.network = self.effective_network_policy();
        rules.limits = self.limits.clone();

        let mut policy = SandboxPolicy::new(workspace_root, self.approval_mode, rules)?;
        if !self.workspace_only_writes {
            for extra in &self.extra_allowed_roots {
                if extra.exists() {
                    policy.add_allowed_root(extra)?;
                }
            }
        }
        Ok(policy)
    }

    /// Filters a raw environment map according to `env_passthrough` and `vault_access_allowed`.
    #[must_use]
    pub fn filter_env(&self, host_env: &HashMap<String, String>) -> HashMap<String, String> {
        let minimal_keys = [
            "PATH",
            "LANG",
            "TERM",
            "TEMP",
            "TMP",
            "SYSTEMROOT",
            "COMSPEC",
        ];
        let mut out = HashMap::new();

        match &self.env_passthrough {
            EnvPassthrough::Minimal => {
                for (k, v) in host_env {
                    if minimal_keys.iter().any(|m| m.eq_ignore_ascii_case(k)) {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }
            EnvPassthrough::AllowList { keys } => {
                for (k, v) in host_env {
                    if keys.iter().any(|allowed| allowed.eq_ignore_ascii_case(k))
                        && (self.vault_access_allowed || !is_sensitive_env_name(k))
                    {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }
            EnvPassthrough::Full { blocked_keys } => {
                for (k, v) in host_env {
                    let explicitly_blocked = blocked_keys.iter().any(|b| b.eq_ignore_ascii_case(k));
                    let secret_blocked = !self.vault_access_allowed && is_sensitive_env_name(k);
                    if !explicitly_blocked && !secret_blocked {
                        out.insert(k.clone(), v.clone());
                    }
                }
            }
        }

        out
    }
}

fn is_sensitive_env_name(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.ends_with("_API_KEY")
        || upper.ends_with("_SECRET")
        || upper.ends_with("_PRIVATE_KEY")
        || upper.ends_with("_TOKEN")
        || matches!(
            upper.as_str(),
            "AWS_SECRET_ACCESS_KEY" | "AWS_SESSION_TOKEN" | "SSH_AUTH_SOCK"
        )
}

// ---------------------------------------------------------------------------
// CapabilitiesReport ("What can this session do?")
// ---------------------------------------------------------------------------

/// Filesystem grant summary embedded in `CapabilitiesReport`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilesystemGrants {
    pub workspace_root: PathBuf,
    pub extra_allowed_roots: Vec<PathBuf>,
    pub write_enabled: bool,
    pub workspace_only_writes: bool,
    pub path_allow: Vec<String>,
    pub path_deny: Vec<String>,
}

/// Complete, structured snapshot answering "What can this session do?".
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilitiesReport {
    pub session_id: String,
    pub epoch: u64,
    pub recreation_token: String,
    pub profile_kind: SandboxProfileKind,
    pub profile_name: String,
    pub approval_mode: ApprovalMode,
    pub filesystem_grants: FilesystemGrants,
    pub network_policy: NetworkPolicy,
    pub air_gapped: bool,
    pub env_passthrough: EnvPassthrough,
    pub secret_redaction: bool,
    pub vault_access_allowed: bool,
    pub os_confinement_backend: OsConfinementBackend,
    pub limits: ResourceLimits,
    pub overlay_active: bool,
    pub overlay_root: Option<PathBuf>,
    pub audit_enabled: bool,
    pub summary_lines: Vec<String>,
}

// ---------------------------------------------------------------------------
// Mid-Session Profile Switching & Session Epoch/Token
// ---------------------------------------------------------------------------

/// Recorded audit breadcrumb of a mid-session profile switch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileSwitchRecord {
    pub from_epoch: u64,
    pub to_epoch: u64,
    pub from_profile: SandboxProfileKind,
    pub to_profile: SandboxProfileKind,
    pub recreation_token: String,
    pub reason: String,
    pub switched_at: String,
}

/// Receipt returned whenever a session switches sandbox profile or air-gapped mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileSwitchReceipt {
    pub session_id: String,
    pub previous_epoch: u64,
    pub new_epoch: u64,
    pub recreation_token: String,
    pub previous_profile: SandboxProfileKind,
    pub new_profile: SandboxProfileKind,
    pub requires_process_recreation: bool,
}

/// Mutable per-session sandbox state tracking active profile, epoch, and recreation token.
#[derive(Debug, Clone)]
pub struct SessionSandboxState {
    session_id: String,
    workspace_root: PathBuf,
    epoch: u64,
    recreation_token: String,
    profile: SandboxProfile,
    overlay_root: Option<PathBuf>,
    switch_history: Vec<ProfileSwitchRecord>,
}

impl SessionSandboxState {
    /// Creates a new per-session sandbox state at epoch 1 with a fresh recreation token.
    #[must_use]
    pub fn new(
        session_id: impl Into<String>,
        workspace_root: impl Into<PathBuf>,
        profile: SandboxProfile,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            workspace_root: workspace_root.into(),
            epoch: 1,
            recreation_token: Uuid::new_v4().to_string(),
            profile,
            overlay_root: None,
            switch_history: Vec::new(),
        }
    }

    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[must_use]
    pub fn recreation_token(&self) -> &str {
        &self.recreation_token
    }

    #[must_use]
    pub fn profile(&self) -> &SandboxProfile {
        &self.profile
    }

    #[must_use]
    pub fn switch_history(&self) -> &[ProfileSwitchRecord] {
        &self.switch_history
    }

    pub fn set_overlay_root(&mut self, overlay_root: Option<PathBuf>) {
        self.overlay_root = overlay_root;
    }

    /// Switches to `new_profile` mid-session, bumping the epoch and minting a new recreation token.
    ///
    /// If the session is currently locked into `air_gapped` mode and `new_profile` attempts to
    /// enable outbound network without disabling air-gapped mode explicitly via `set_air_gapped`,
    /// this fails fast with `SandboxError::SecurityViolation`.
    pub fn switch_profile(
        &mut self,
        mut new_profile: SandboxProfile,
        reason: impl Into<String>,
    ) -> Result<ProfileSwitchReceipt, SandboxError> {
        if self.profile.air_gapped
            && !new_profile.air_gapped
            && new_profile.network != NetworkPolicy::Disabled
        {
            return Err(SandboxError::SecurityViolation(
                "cannot switch to a network-enabled profile while session is in air-gapped mode; disable air-gapped mode explicitly first".to_owned(),
            ));
        }
        if self.profile.air_gapped {
            new_profile.set_air_gapped(true);
        }

        let previous_epoch = self.epoch;
        let previous_profile = self.profile.kind;
        let new_epoch = previous_epoch.saturating_add(1);
        let new_token = Uuid::new_v4().to_string();
        let reason_str = reason.into();

        self.epoch = new_epoch;
        self.recreation_token = new_token.clone();
        self.profile = new_profile;

        self.switch_history.push(ProfileSwitchRecord {
            from_epoch: previous_epoch,
            to_epoch: new_epoch,
            from_profile: previous_profile,
            to_profile: self.profile.kind,
            recreation_token: new_token.clone(),
            reason: reason_str,
            switched_at: Utc::now().to_rfc3339(),
        });

        Ok(ProfileSwitchReceipt {
            session_id: self.session_id.clone(),
            previous_epoch,
            new_epoch,
            recreation_token: new_token,
            previous_profile,
            new_profile: self.profile.kind,
            requires_process_recreation: true,
        })
    }

    /// Toggles local-only / air-gapped enforcement, bumping epoch and minting a new recreation token.
    pub fn set_air_gapped(&mut self, enabled: bool) -> ProfileSwitchReceipt {
        let previous_epoch = self.epoch;
        let kind = self.profile.kind;
        let new_epoch = previous_epoch.saturating_add(1);
        let new_token = Uuid::new_v4().to_string();

        self.profile.set_air_gapped(enabled);
        self.epoch = new_epoch;
        self.recreation_token = new_token.clone();

        self.switch_history.push(ProfileSwitchRecord {
            from_epoch: previous_epoch,
            to_epoch: new_epoch,
            from_profile: kind,
            to_profile: kind,
            recreation_token: new_token.clone(),
            reason: if enabled {
                "air-gapped / local-only mode enabled".to_owned()
            } else {
                "air-gapped / local-only mode disabled".to_owned()
            },
            switched_at: Utc::now().to_rfc3339(),
        });

        ProfileSwitchReceipt {
            session_id: self.session_id.clone(),
            previous_epoch,
            new_epoch,
            recreation_token: new_token,
            previous_profile: kind,
            new_profile: kind,
            requires_process_recreation: true,
        }
    }

    /// Produces a single structured `CapabilitiesReport` snapshot for UI, CLI, or diagnostics.
    #[must_use]
    pub fn capabilities_report(&self) -> CapabilitiesReport {
        let effective_net = self.profile.effective_network_policy();
        let overlay_active = self.overlay_root.is_some() || self.profile.overlay_enabled;
        let fs_grants = FilesystemGrants {
            workspace_root: self.workspace_root.clone(),
            extra_allowed_roots: if self.profile.workspace_only_writes {
                Vec::new()
            } else {
                self.profile.extra_allowed_roots.clone()
            },
            write_enabled: self.profile.write_enabled,
            workspace_only_writes: self.profile.workspace_only_writes,
            path_allow: self.profile.rules.path_allow.clone(),
            path_deny: self.profile.rules.path_deny.clone(),
        };

        let summary_lines = vec![
            format!(
                "Profile: {} ({:?}) | Epoch {} | Backend: {:?}",
                self.profile.name, self.profile.kind, self.epoch, self.profile.confinement_backend
            ),
            format!(
                "Filesystem: root={} | writes={} | workspace_only={} | overlay={}",
                self.workspace_root.display(),
                self.profile.write_enabled,
                self.profile.workspace_only_writes,
                overlay_active
            ),
            format!(
                "Network: {:?} | air_gapped={}",
                effective_net, self.profile.air_gapped
            ),
            format!(
                "Secrets: redaction={} | vault_access={} | env={:?}",
                self.profile.secret_redaction,
                self.profile.vault_access_allowed,
                self.profile.env_passthrough
            ),
            format!(
                "Limits: timeout={}ms | ram={}B | cpu={:?}s | audit={}",
                self.profile.limits.max_execution_ms,
                self.profile.limits.max_memory_bytes,
                self.profile.limits.max_cpu_seconds,
                self.profile.audit_enabled
            ),
        ];

        CapabilitiesReport {
            session_id: self.session_id.clone(),
            epoch: self.epoch,
            recreation_token: self.recreation_token.clone(),
            profile_kind: self.profile.kind,
            profile_name: self.profile.name.clone(),
            approval_mode: self.profile.approval_mode,
            filesystem_grants: fs_grants,
            network_policy: effective_net,
            air_gapped: self.profile.air_gapped,
            env_passthrough: self.profile.env_passthrough.clone(),
            secret_redaction: self.profile.secret_redaction,
            vault_access_allowed: self.profile.vault_access_allowed,
            os_confinement_backend: self.profile.confinement_backend,
            limits: self.profile.limits.clone(),
            overlay_active,
            overlay_root: self.overlay_root.clone(),
            audit_enabled: self.profile.audit_enabled,
            summary_lines,
        }
    }
}

// ---------------------------------------------------------------------------
// `.sonic/sandbox.toml` and `.sonic/policy.toml` Project Templates
// ---------------------------------------------------------------------------

/// Serializable project config stored at `<workspace>/.sonic/sandbox.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxConfigFile {
    pub profile: SandboxProfileKind,
    pub name: Option<String>,
    pub air_gapped: bool,
    pub overlay_enabled: Option<bool>,
    pub write_enabled: Option<bool>,
    pub workspace_only_writes: Option<bool>,
    pub extra_allowed_roots: Vec<PathBuf>,
    pub approval_mode: Option<ApprovalMode>,
    pub confinement_backend: Option<OsConfinementBackend>,
    pub env_passthrough: Option<EnvPassthrough>,
    pub secret_redaction: Option<bool>,
    pub vault_access_allowed: Option<bool>,
    pub audit_enabled: Option<bool>,
    pub audit_log_path: Option<PathBuf>,
    pub network: Option<NetworkPolicy>,
    pub limits: Option<ResourceLimits>,
}

impl Default for SandboxConfigFile {
    fn default() -> Self {
        Self::from_profile(&SandboxProfile::standard())
    }
}

impl SandboxConfigFile {
    /// Builds a `.sonic/sandbox.toml` config matching a concrete `SandboxProfile`.
    #[must_use]
    pub fn from_profile(profile: &SandboxProfile) -> Self {
        Self {
            profile: profile.kind,
            name: Some(profile.name.clone()),
            air_gapped: profile.air_gapped,
            overlay_enabled: Some(profile.overlay_enabled),
            write_enabled: Some(profile.write_enabled),
            workspace_only_writes: Some(profile.workspace_only_writes),
            extra_allowed_roots: profile.extra_allowed_roots.clone(),
            approval_mode: Some(profile.approval_mode),
            confinement_backend: Some(profile.confinement_backend),
            env_passthrough: Some(profile.env_passthrough.clone()),
            secret_redaction: Some(profile.secret_redaction),
            vault_access_allowed: Some(profile.vault_access_allowed),
            audit_enabled: Some(profile.audit_enabled),
            audit_log_path: Some(PathBuf::from(".sonic/audit.jsonl")),
            network: Some(profile.effective_network_policy()),
            limits: Some(profile.limits.clone()),
        }
    }

    /// Resolves this TOML config (plus optional `PolicyConfigFile`) into a concrete `SandboxProfile`.
    #[must_use]
    pub fn resolve_profile(&self, policy_file: Option<&PolicyConfigFile>) -> SandboxProfile {
        let mut profile = SandboxProfile::from_kind(self.profile);

        if let Some(ref name) = self.name {
            profile.name = name.clone();
        }
        if let Some(overlay) = self.overlay_enabled {
            profile.overlay_enabled = overlay;
        }
        if let Some(write) = self.write_enabled {
            profile.write_enabled = write;
        }
        if let Some(ws_only) = self.workspace_only_writes {
            profile.workspace_only_writes = ws_only;
        }
        if !self.extra_allowed_roots.is_empty() {
            profile.extra_allowed_roots = self.extra_allowed_roots.clone();
        }
        if let Some(mode) = self.approval_mode {
            profile.approval_mode = mode;
        }
        if let Some(backend) = self.confinement_backend {
            profile.confinement_backend = backend;
        }
        if let Some(ref env) = self.env_passthrough {
            profile.env_passthrough = env.clone();
        }
        if let Some(redact) = self.secret_redaction {
            profile.secret_redaction = redact;
        }
        if let Some(vault) = self.vault_access_allowed {
            profile.vault_access_allowed = vault;
        }
        if let Some(audit) = self.audit_enabled {
            profile.audit_enabled = audit;
        }
        if let Some(ref net) = self.network {
            profile.network = net.clone();
        }
        if let Some(ref limits) = self.limits {
            profile.limits = limits.clone();
        }

        if let Some(pf) = policy_file {
            profile.rules.merge(pf.rules.clone());
            if let Some(mode) = pf.approval_mode {
                profile.approval_mode = mode;
            }
            if pf.air_gapped {
                profile.set_air_gapped(true);
            }
        }

        if self.air_gapped {
            profile.set_air_gapped(true);
        }

        profile
    }

    pub fn from_toml_str(input: &str) -> Result<Self, SandboxError> {
        Ok(toml::from_str(input)?)
    }

    pub fn to_toml_string(&self) -> Result<String, SandboxError> {
        Ok(toml::to_string_pretty(self)?)
    }
}

/// Serializable project policy stored at `<workspace>/.sonic/policy.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct PolicyConfigFile {
    pub approval_mode: Option<ApprovalMode>,
    pub air_gapped: bool,
    pub rules: RuleSet,
}

impl PolicyConfigFile {
    pub fn from_toml_str(input: &str) -> Result<Self, SandboxError> {
        Ok(toml::from_str(input)?)
    }

    pub fn to_toml_string(&self) -> Result<String, SandboxError> {
        Ok(toml::to_string_pretty(self)?)
    }
}

/// Path to `<workspace>/.sonic/sandbox.toml`.
#[must_use]
pub fn sandbox_toml_path(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".sonic").join("sandbox.toml")
}

/// Path to `<workspace>/.sonic/policy.toml`.
#[must_use]
pub fn policy_toml_path(workspace_root: &Path) -> PathBuf {
    workspace_root.join(".sonic").join("policy.toml")
}

/// Loads `<workspace>/.sonic/sandbox.toml`.
pub fn load_sandbox_toml(workspace_root: &Path) -> Result<SandboxConfigFile, SandboxError> {
    let path = sandbox_toml_path(workspace_root);
    let raw = std::fs::read_to_string(path)?;
    SandboxConfigFile::from_toml_str(&raw)
}

/// Saves `<workspace>/.sonic/sandbox.toml`, creating `.sonic/` if missing.
pub fn save_sandbox_toml(
    workspace_root: &Path,
    config: &SandboxConfigFile,
) -> Result<PathBuf, SandboxError> {
    let path = sandbox_toml_path(workspace_root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let rendered = config.to_toml_string()?;
    std::fs::write(&path, rendered)?;
    Ok(path)
}

/// Loads `<workspace>/.sonic/policy.toml`.
pub fn load_policy_toml(workspace_root: &Path) -> Result<PolicyConfigFile, SandboxError> {
    let path = policy_toml_path(workspace_root);
    let raw = std::fs::read_to_string(path)?;
    PolicyConfigFile::from_toml_str(&raw)
}

/// Saves `<workspace>/.sonic/policy.toml`, creating `.sonic/` if missing.
pub fn save_policy_toml(
    workspace_root: &Path,
    config: &PolicyConfigFile,
) -> Result<PathBuf, SandboxError> {
    let path = policy_toml_path(workspace_root);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let rendered = config.to_toml_string()?;
    std::fs::write(&path, rendered)?;
    Ok(path)
}

/// Loads both `.sonic/sandbox.toml` and `.sonic/policy.toml` (when present) into a resolved `SandboxProfile`.
pub fn load_project_profile(workspace_root: &Path) -> Result<SandboxProfile, SandboxError> {
    let sandbox_path = sandbox_toml_path(workspace_root);
    let policy_path = policy_toml_path(workspace_root);

    let sandbox_cfg = if sandbox_path.exists() {
        load_sandbox_toml(workspace_root)?
    } else {
        SandboxConfigFile::default()
    };

    let policy_cfg = if policy_path.exists() {
        Some(load_policy_toml(workspace_root)?)
    } else {
        None
    };

    Ok(sandbox_cfg.resolve_profile(policy_cfg.as_ref()))
}

/// Generates starter `.sonic/sandbox.toml` and `.sonic/policy.toml` project templates for `kind`.
pub fn write_project_templates(
    workspace_root: &Path,
    kind: SandboxProfileKind,
) -> Result<(PathBuf, PathBuf), SandboxError> {
    let profile = SandboxProfile::from_kind(kind);
    let sandbox_cfg = SandboxConfigFile::from_profile(&profile);
    let policy_cfg = PolicyConfigFile {
        approval_mode: Some(profile.approval_mode),
        air_gapped: profile.air_gapped,
        rules: profile.rules.clone(),
    };
    let sandbox_file = save_sandbox_toml(workspace_root, &sandbox_cfg)?;
    let policy_file = save_policy_toml(workspace_root, &policy_cfg)?;
    Ok((sandbox_file, policy_file))
}
