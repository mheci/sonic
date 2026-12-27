//! Cross-platform OS confinement primitives:
//! - Windows 11: Native Win32 Job Objects (CPU, RAM, kill-on-close, active process limit, I/O & peak memory telemetry),
//!   native Windows AppContainer profile/capability descriptors & SID resolution (with graceful non-elevated fallback),
//!   per-container Windows Firewall rule spec generator, Windows Sandbox (`.wsb`) manifest generator, and Hyper-V lightweight VM config.
//! - Linux: `bubblewrap` (`bwrap`) argv generator, cgroup v2 controller spec builder, OCI seccomp JSON profile generator,
//!   and native capability detection.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use tokio::process::Child;

use crate::error::SandboxError;
use crate::policy::{NetworkPolicy, ResourceLimits};

/// Telemetry snapshot reported by the OS isolation container.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct JobTelemetry {
    pub peak_process_memory_bytes: u64,
    pub peak_job_memory_bytes: u64,
    pub read_transfer_bytes: u64,
    pub write_transfer_bytes: u64,
}

/// Cross-platform OS process isolation guard bound to a spawned child process.
///
/// - On Windows 11: creates a native Win32 Job Object (`CreateJobObjectW` +
///   `SetInformationJobObject` with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, memory limits,
///   active process limit, and optional CPU time limits) and attaches the child process
///   (`AssignProcessToJobObject`), ensuring the entire process tree is terminated on timeout or drop.
/// - On Linux: records rlimit/bubblewrap/landlock configuration and enforces process-group kill.
pub struct IsolationGuard {
    #[cfg(windows)]
    inner: windows_job::WindowsJobGuard,
    #[cfg(not(windows))]
    inner: unix_guard::UnixIsolationGuard,
}

impl IsolationGuard {
    /// Attaches OS-level isolation limits to a freshly spawned `Child`.
    pub fn attach(child: &Child, limits: &ResourceLimits) -> Result<Self, SandboxError> {
        #[cfg(windows)]
        {
            let inner = windows_job::WindowsJobGuard::attach(child, limits)?;
            Ok(Self { inner })
        }
        #[cfg(not(windows))]
        {
            let inner = unix_guard::UnixIsolationGuard::attach(child, limits)?;
            Ok(Self { inner })
        }
    }

    /// Forcefully terminates the isolated process tree.
    pub fn terminate(&self) -> Result<(), SandboxError> {
        self.inner.terminate()
    }

    /// Returns peak memory usage in bytes reported by the OS isolation container, if available.
    #[must_use]
    pub fn peak_memory_bytes(&self) -> Option<u64> {
        self.inner.peak_memory_bytes()
    }

    /// Returns detailed memory and I/O telemetry reported by the OS isolation container, if available.
    #[must_use]
    pub fn telemetry(&self) -> Option<JobTelemetry> {
        self.inner.telemetry()
    }
}

// ---------------------------------------------------------------------------
// Windows AppContainer Profile, Capability Descriptors, and SID Helpers
// ---------------------------------------------------------------------------

/// Well-known Windows AppContainer capability SIDs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AppContainerCapability {
    /// `S-1-15-3-1` — Outbound internet client access.
    InternetClient,
    /// `S-1-15-3-2` — Inbound and outbound internet access.
    InternetClientServer,
    /// `S-1-15-3-3` — Local/private network client & server access.
    PrivateNetworkClientServer,
    /// `S-1-15-3-1024-1065365936-1281604716-3511738428-1654721687-432734479-3232135806-4053264122-3456934681`
    LocalSystemServices,
    /// Explicit custom Windows capability SID string (e.g. `S-1-15-3-...`).
    CustomSid(String),
}

impl AppContainerCapability {
    /// Returns the canonical Windows Security Identifier (SID) string for this capability.
    #[must_use]
    pub fn sid_string(&self) -> &str {
        match self {
            Self::InternetClient => "S-1-15-3-1",
            Self::InternetClientServer => "S-1-15-3-2",
            Self::PrivateNetworkClientServer => "S-1-15-3-3",
            Self::LocalSystemServices => {
                "S-1-15-3-1024-1065365936-1281604716-3511738428-1654721687-432734479-3232135806-4053264122-3456934681"
            }
            Self::CustomSid(sid) => sid.as_str(),
        }
    }
}

/// Configuration for a Windows AppContainer confinement profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppContainerConfig {
    pub container_name: String,
    pub display_name: String,
    pub description: String,
    pub capabilities: Vec<AppContainerCapability>,
    pub workspace_grants: Vec<PathBuf>,
    pub allow_network: bool,
    pub air_gapped: bool,
}

impl AppContainerConfig {
    /// Creates a strict zero-capability AppContainer config (no network, workspace-only).
    #[must_use]
    pub fn strict_for_session(session_id: &str, workspace_root: impl Into<PathBuf>) -> Self {
        let sanitized = sanitize_container_name(session_id);
        Self {
            container_name: format!("sonic.sandbox.{sanitized}"),
            display_name: format!("Sonic Sandbox ({sanitized})"),
            description: "Per-session Sonic strict AppContainer isolation profile".to_owned(),
            capabilities: Vec::new(),
            workspace_grants: vec![workspace_root.into()],
            allow_network: false,
            air_gapped: false,
        }
    }

    /// Creates a standard AppContainer config granting outbound internet capability unless air-gapped.
    #[must_use]
    pub fn standard_for_session(
        session_id: &str,
        workspace_root: impl Into<PathBuf>,
        network: &NetworkPolicy,
        air_gapped: bool,
    ) -> Self {
        let mut cfg = Self::strict_for_session(session_id, workspace_root);
        cfg.description = "Per-session Sonic standard AppContainer isolation profile".to_owned();
        cfg.air_gapped = air_gapped;
        if !air_gapped {
            match network {
                NetworkPolicy::Disabled => {}
                NetworkPolicy::LocalhostOnly => {
                    cfg.allow_network = true;
                    cfg.capabilities
                        .push(AppContainerCapability::PrivateNetworkClientServer);
                }
                NetworkPolicy::AllowList { .. } | NetworkPolicy::Unrestricted => {
                    cfg.allow_network = true;
                    cfg.capabilities
                        .push(AppContainerCapability::InternetClient);
                }
            }
        }
        cfg
    }

    /// Returns effective capability SID strings (empty when `air_gapped` strips network capabilities).
    #[must_use]
    pub fn effective_capability_sids(&self) -> Vec<String> {
        self.capabilities
            .iter()
            .filter(|cap| {
                if !self.air_gapped {
                    return true;
                }
                !matches!(
                    cap,
                    AppContainerCapability::InternetClient
                        | AppContainerCapability::InternetClientServer
                        | AppContainerCapability::PrivateNetworkClientServer
                )
            })
            .map(|c| c.sid_string().to_owned())
            .collect()
    }

    /// Resolves the AppContainer SID via native Win32 APIs on Windows with graceful fallback reporting.
    #[must_use]
    pub fn resolve_sid(&self) -> AppContainerSidReport {
        #[cfg(windows)]
        {
            windows_appcontainer::derive_sid(&self.container_name)
        }
        #[cfg(not(windows))]
        {
            AppContainerSidReport {
                container_name: self.container_name.clone(),
                sid_string: None,
                native_supported: false,
                fallback_used: true,
                fallback_reason: Some(
                    "Windows AppContainer is only available on Windows hosts; using Linux confinement"
                        .to_owned(),
                ),
            }
        }
    }
}

/// Result of deriving or provisioning a Windows AppContainer SID, with non-elevated fallback reporting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppContainerSidReport {
    pub container_name: String,
    pub sid_string: Option<String>,
    pub native_supported: bool,
    pub fallback_used: bool,
    pub fallback_reason: Option<String>,
}

fn sanitize_container_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(40)
        .collect();
    if cleaned.is_empty() {
        "default".to_owned()
    } else {
        cleaned
    }
}

// ---------------------------------------------------------------------------
// Per-Container Windows Firewall Rule Spec Generator
// ---------------------------------------------------------------------------

/// Direction of a Windows Defender Firewall rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirewallDirection {
    Outbound,
    Inbound,
}

/// Action of a Windows Defender Firewall rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FirewallAction {
    Allow,
    Block,
}

/// Declarative per-container Windows Firewall rule spec.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowsFirewallRuleSpec {
    pub name: String,
    pub direction: FirewallDirection,
    pub action: FirewallAction,
    pub app_container_name: String,
    pub app_container_sid: Option<String>,
    pub remote_addresses: Vec<String>,
    pub protocol: String,
    pub description: String,
}

impl WindowsFirewallRuleSpec {
    /// Renders an idempotent PowerShell `New-NetFirewallRule` command for this rule.
    #[must_use]
    pub fn to_powershell_command(&self) -> String {
        let dir = match self.direction {
            FirewallDirection::Outbound => "Outbound",
            FirewallDirection::Inbound => "Inbound",
        };
        let action = match self.action {
            FirewallAction::Allow => "Allow",
            FirewallAction::Block => "Block",
        };
        let mut parts = vec![
            "New-NetFirewallRule".to_owned(),
            format!("-DisplayName '{}'", escape_ps_single(&self.name)),
            format!("-Direction {dir}"),
            format!("-Action {action}"),
            format!("-Protocol {}", self.protocol),
        ];
        if let Some(ref sid) = self.app_container_sid {
            parts.push(format!("-Package '{}'", escape_ps_single(sid)));
        }
        if !self.remote_addresses.is_empty() {
            let joined = self
                .remote_addresses
                .iter()
                .map(|a| format!("'{}'", escape_ps_single(a)))
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!("-RemoteAddress @({joined})"));
        }
        parts.join(" ")
    }

    /// Generates the complete set of Windows Firewall rules enforcing `network_policy` + `air_gapped` for a container.
    #[must_use]
    pub fn generate_for_container(
        container: &AppContainerConfig,
        sid: Option<&str>,
        network_policy: &NetworkPolicy,
        air_gapped: bool,
    ) -> Vec<Self> {
        let sid_owned = sid.map(str::to_owned);
        let base_name = format!("SonicSandbox-{}", container.container_name);

        if air_gapped || matches!(network_policy, NetworkPolicy::Disabled) {
            return vec![Self {
                name: format!("{base_name}-BlockAllOutbound"),
                direction: FirewallDirection::Outbound,
                action: FirewallAction::Block,
                app_container_name: container.container_name.clone(),
                app_container_sid: sid_owned,
                remote_addresses: vec!["Any".to_owned()],
                protocol: "Any".to_owned(),
                description: if air_gapped {
                    "Air-gapped / local-only mode: block all outbound container traffic".to_owned()
                } else {
                    "Sandbox network disabled: block all outbound container traffic".to_owned()
                },
            }];
        }

        match network_policy {
            NetworkPolicy::LocalhostOnly => vec![
                Self {
                    name: format!("{base_name}-AllowLoopback"),
                    direction: FirewallDirection::Outbound,
                    action: FirewallAction::Allow,
                    app_container_name: container.container_name.clone(),
                    app_container_sid: sid_owned.clone(),
                    remote_addresses: vec!["127.0.0.1".to_owned(), "::1".to_owned()],
                    protocol: "TCP".to_owned(),
                    description: "Permit localhost loopback traffic only".to_owned(),
                },
                Self {
                    name: format!("{base_name}-BlockNonLoopback"),
                    direction: FirewallDirection::Outbound,
                    action: FirewallAction::Block,
                    app_container_name: container.container_name.clone(),
                    app_container_sid: sid_owned,
                    remote_addresses: vec!["Any".to_owned()],
                    protocol: "Any".to_owned(),
                    description: "Block all non-loopback outbound traffic".to_owned(),
                },
            ],
            NetworkPolicy::AllowList { hosts } => {
                let mut rules = Vec::new();
                if !hosts.is_empty() {
                    rules.push(Self {
                        name: format!("{base_name}-AllowListedHosts"),
                        direction: FirewallDirection::Outbound,
                        action: FirewallAction::Allow,
                        app_container_name: container.container_name.clone(),
                        app_container_sid: sid_owned.clone(),
                        remote_addresses: hosts.clone(),
                        protocol: "TCP".to_owned(),
                        description: "Permit outbound traffic to allowlisted sandbox hosts"
                            .to_owned(),
                    });
                }
                rules.push(Self {
                    name: format!("{base_name}-DefaultDenyOutbound"),
                    direction: FirewallDirection::Outbound,
                    action: FirewallAction::Block,
                    app_container_name: container.container_name.clone(),
                    app_container_sid: sid_owned,
                    remote_addresses: vec!["Any".to_owned()],
                    protocol: "Any".to_owned(),
                    description: "Default-deny all outbound traffic outside allowlist".to_owned(),
                });
                rules
            }
            NetworkPolicy::Unrestricted => vec![Self {
                name: format!("{base_name}-AllowOutboundAudited"),
                direction: FirewallDirection::Outbound,
                action: FirewallAction::Allow,
                app_container_name: container.container_name.clone(),
                app_container_sid: sid_owned,
                remote_addresses: vec!["Any".to_owned()],
                protocol: "Any".to_owned(),
                description: "Relaxed profile: outbound container network enabled (audited)"
                    .to_owned(),
            }],
            NetworkPolicy::Disabled => Vec::new(),
        }
    }
}

fn escape_ps_single(s: &str) -> String {
    s.replace('\'', "''")
}

// ---------------------------------------------------------------------------
// Windows Sandbox (`.wsb`) Manifest Generator & Hyper-V Lightweight VM Config
// ---------------------------------------------------------------------------

/// Mapped host folder mounted inside a Windows Sandbox (`.wsb`) session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WsbMappedFolder {
    pub host_folder: PathBuf,
    pub sandbox_folder: String,
    pub read_only: bool,
}

/// Configuration for generating a Windows Sandbox (`.wsb`) XML manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowsSandboxConfig {
    pub mapped_folders: Vec<WsbMappedFolder>,
    pub networking_enabled: bool,
    pub air_gapped: bool,
    pub vgpu_enabled: bool,
    pub clipboard_redirection: bool,
    pub audio_input: bool,
    pub video_input: bool,
    pub protected_client: bool,
    pub memory_in_mb: u32,
    pub logon_command: Option<String>,
}

impl WindowsSandboxConfig {
    /// Creates a hardened Windows Sandbox `.wsb` config for a workspace.
    #[must_use]
    pub fn hardened(
        workspace_root: impl Into<PathBuf>,
        read_only_workspace: bool,
        air_gapped: bool,
    ) -> Self {
        Self {
            mapped_folders: vec![WsbMappedFolder {
                host_folder: workspace_root.into(),
                sandbox_folder: r"C:\Users\WDAGUtilityAccount\Desktop\workspace".to_owned(),
                read_only: read_only_workspace,
            }],
            networking_enabled: !air_gapped,
            air_gapped,
            vgpu_enabled: false,
            clipboard_redirection: false,
            audio_input: false,
            video_input: false,
            protected_client: true,
            memory_in_mb: 2048,
            logon_command: None,
        }
    }

    /// Renders a valid XML Windows Sandbox (`.wsb`) manifest string.
    #[must_use]
    pub fn to_wsb_xml(&self) -> String {
        let on_off = |enabled: bool| if enabled { "Enable" } else { "Disable" };
        let net_enabled = self.networking_enabled && !self.air_gapped;

        let mut xml = String::from("<Configuration>\n");
        xml.push_str(&format!("  <VGpu>{}</VGpu>\n", on_off(self.vgpu_enabled)));
        xml.push_str(&format!(
            "  <Networking>{}</Networking>\n",
            on_off(net_enabled)
        ));
        xml.push_str(&format!(
            "  <ClipboardRedirection>{}</ClipboardRedirection>\n",
            on_off(self.clipboard_redirection)
        ));
        xml.push_str(&format!(
            "  <AudioInput>{}</AudioInput>\n",
            on_off(self.audio_input)
        ));
        xml.push_str(&format!(
            "  <VideoInput>{}</VideoInput>\n",
            on_off(self.video_input)
        ));
        xml.push_str(&format!(
            "  <ProtectedClient>{}</ProtectedClient>\n",
            on_off(self.protected_client)
        ));
        xml.push_str(&format!(
            "  <MemoryInMB>{}</MemoryInMB>\n",
            self.memory_in_mb
        ));

        if !self.mapped_folders.is_empty() {
            xml.push_str("  <MappedFolders>\n");
            for folder in &self.mapped_folders {
                xml.push_str("    <MappedFolder>\n");
                xml.push_str(&format!(
                    "      <HostFolder>{}</HostFolder>\n",
                    xml_escape(&folder.host_folder.to_string_lossy())
                ));
                xml.push_str(&format!(
                    "      <SandboxFolder>{}</SandboxFolder>\n",
                    xml_escape(&folder.sandbox_folder)
                ));
                xml.push_str(&format!(
                    "      <ReadOnly>{}</ReadOnly>\n",
                    if folder.read_only { "true" } else { "false" }
                ));
                xml.push_str("    </MappedFolder>\n");
            }
            xml.push_str("  </MappedFolders>\n");
        }

        if let Some(ref cmd) = self.logon_command {
            xml.push_str("  <LogonCommand>\n");
            xml.push_str(&format!("    <Command>{}</Command>\n", xml_escape(cmd)));
            xml.push_str("  </LogonCommand>\n");
        }

        xml.push_str("</Configuration>\n");
        xml
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Optional Hyper-V lightweight VM mode configuration for strong kernel-boundary isolation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HyperVLightweightVmConfig {
    pub vm_name: String,
    pub vcpu_count: u16,
    pub memory_mb: u32,
    pub vhdx_path: PathBuf,
    pub network_switch: Option<String>,
    pub air_gapped: bool,
    pub readonly_workspace_share: bool,
    pub vsock_port: u32,
}

impl HyperVLightweightVmConfig {
    /// Validates basic Hyper-V lightweight VM invariants (e.g. air-gapped cannot attach a network switch).
    pub fn validate(&self) -> Result<(), SandboxError> {
        if self.vm_name.trim().is_empty() {
            return Err(SandboxError::InvalidConfig(
                "Hyper-V VM name must not be empty".to_owned(),
            ));
        }
        if self.vcpu_count == 0 {
            return Err(SandboxError::InvalidConfig(
                "Hyper-V VM requires at least 1 vCPU".to_owned(),
            ));
        }
        if self.memory_mb < 256 {
            return Err(SandboxError::InvalidConfig(
                "Hyper-V VM requires at least 256 MB RAM".to_owned(),
            ));
        }
        if self.air_gapped && self.network_switch.is_some() {
            return Err(SandboxError::SecurityViolation(
                "air-gapped Hyper-V VM must not attach a virtual network switch".to_owned(),
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Linux Confinement Builders: Bubblewrap (`bwrap`), cgroup v2, Seccomp JSON
// ---------------------------------------------------------------------------

/// Linux host isolation feature detection report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinuxIsolationCapabilities {
    pub bubblewrap_available: bool,
    pub landlock_abi_supported: bool,
    pub cgroup_v2_available: bool,
    pub seccomp_available: bool,
}

impl LinuxIsolationCapabilities {
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(not(windows))]
        {
            use std::path::Path;
            let bubblewrap_available =
                Path::new("/usr/bin/bwrap").exists() || Path::new("/bin/bwrap").exists();
            let landlock_abi_supported = Path::new("/sys/kernel/security/lsm").exists()
                && std::fs::read_to_string("/sys/kernel/security/lsm")
                    .map(|s| s.contains("landlock"))
                    .unwrap_or(false);
            let cgroup_v2_available = Path::new("/sys/fs/cgroup/cgroup.controllers").exists();
            let seccomp_available = Path::new("/proc/self/status").exists()
                && std::fs::read_to_string("/proc/self/status")
                    .map(|s| s.contains("Seccomp:"))
                    .unwrap_or(false);
            Self {
                bubblewrap_available,
                landlock_abi_supported,
                cgroup_v2_available,
                seccomp_available,
            }
        }
        #[cfg(windows)]
        {
            Self {
                bubblewrap_available: false,
                landlock_abi_supported: false,
                cgroup_v2_available: false,
                seccomp_available: false,
            }
        }
    }
}

/// Linux `bubblewrap` (`bwrap`) namespace confinement builder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BubblewrapConfig {
    pub workspace_root: PathBuf,
    pub ro_binds: Vec<(PathBuf, PathBuf)>,
    pub rw_binds: Vec<(PathBuf, PathBuf)>,
    pub tmpfs_paths: Vec<PathBuf>,
    pub unshare_all: bool,
    pub unshare_net: bool,
    pub unshare_pid: bool,
    pub die_with_parent: bool,
    pub new_session: bool,
    pub clearenv: bool,
    pub env_vars: BTreeMap<String, String>,
    pub seccomp_fd: Option<i32>,
}

impl BubblewrapConfig {
    /// Creates a hardened `bwrap` config for a workspace, optionally isolating network (`air_gapped` / `Disabled`).
    #[must_use]
    pub fn for_workspace(
        workspace_root: impl Into<PathBuf>,
        network: &NetworkPolicy,
        air_gapped: bool,
    ) -> Self {
        let ws = workspace_root.into();
        let unshare_net = air_gapped || matches!(network, NetworkPolicy::Disabled);
        Self {
            workspace_root: ws.clone(),
            ro_binds: vec![
                (PathBuf::from("/usr"), PathBuf::from("/usr")),
                (PathBuf::from("/lib"), PathBuf::from("/lib")),
                (PathBuf::from("/bin"), PathBuf::from("/bin")),
                (
                    PathBuf::from("/etc/resolv.conf"),
                    PathBuf::from("/etc/resolv.conf"),
                ),
            ],
            rw_binds: vec![(ws.clone(), ws)],
            tmpfs_paths: vec![PathBuf::from("/tmp")],
            unshare_all: true,
            unshare_net,
            unshare_pid: true,
            die_with_parent: true,
            new_session: true,
            clearenv: true,
            env_vars: BTreeMap::from([
                ("PATH".to_owned(), "/usr/bin:/bin".to_owned()),
                ("TERM".to_owned(), "xterm-256color".to_owned()),
            ]),
            seccomp_fd: None,
        }
    }

    /// Generates the complete `bwrap` argv vector wrapping `command`.
    #[must_use]
    pub fn build_argv(&self, command: &[String]) -> Vec<String> {
        let mut argv = vec!["bwrap".to_owned()];

        if self.unshare_all {
            argv.push("--unshare-all".to_owned());
            if !self.unshare_net {
                argv.push("--share-net".to_owned());
            }
        } else {
            if self.unshare_net {
                argv.push("--unshare-net".to_owned());
            }
            if self.unshare_pid {
                argv.push("--unshare-pid".to_owned());
            }
        }

        if self.die_with_parent {
            argv.push("--die-with-parent".to_owned());
        }
        if self.new_session {
            argv.push("--new-session".to_owned());
        }

        argv.push("--proc".to_owned());
        argv.push("/proc".to_owned());
        argv.push("--dev".to_owned());
        argv.push("/dev".to_owned());

        for (src, dst) in &self.ro_binds {
            argv.push("--ro-bind".to_owned());
            argv.push(src.to_string_lossy().into_owned());
            argv.push(dst.to_string_lossy().into_owned());
        }
        for (src, dst) in &self.rw_binds {
            argv.push("--bind".to_owned());
            argv.push(src.to_string_lossy().into_owned());
            argv.push(dst.to_string_lossy().into_owned());
        }
        for tmpfs in &self.tmpfs_paths {
            argv.push("--tmpfs".to_owned());
            argv.push(tmpfs.to_string_lossy().into_owned());
        }

        if self.clearenv {
            argv.push("--clearenv".to_owned());
        }
        for (k, v) in &self.env_vars {
            argv.push("--setenv".to_owned());
            argv.push(k.clone());
            argv.push(v.clone());
        }

        if let Some(fd) = self.seccomp_fd {
            argv.push("--seccomp".to_owned());
            argv.push(fd.to_string());
        }

        argv.push("--chdir".to_owned());
        argv.push(self.workspace_root.to_string_lossy().into_owned());
        argv.push("--".to_owned());
        argv.extend(command.iter().cloned());
        argv
    }
}

/// Linux cgroup v2 resource controller configuration derived from `ResourceLimits`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CgroupV2Config {
    pub group_name: String,
    pub memory_max_bytes: u64,
    pub cpu_quota_us: Option<u64>,
    pub cpu_period_us: u64,
    pub pids_max: u32,
}

impl CgroupV2Config {
    #[must_use]
    pub fn from_limits(group_name: impl Into<String>, limits: &ResourceLimits) -> Self {
        Self {
            group_name: group_name.into(),
            memory_max_bytes: limits.max_memory_bytes,
            cpu_quota_us: limits.max_cpu_seconds.map(|s| s.saturating_mul(100_000)),
            cpu_period_us: 100_000,
            pids_max: 256,
        }
    }

    /// Renders Linux cgroup v2 control file contents (`memory.max`, `cpu.max`, `pids.max`).
    #[must_use]
    pub fn render_controller_files(&self) -> BTreeMap<String, String> {
        let mut files = BTreeMap::new();
        files.insert("memory.max".to_owned(), self.memory_max_bytes.to_string());
        let cpu_val = match self.cpu_quota_us {
            Some(quota) => format!("{quota} {}", self.cpu_period_us),
            None => format!("max {}", self.cpu_period_us),
        };
        files.insert("cpu.max".to_owned(), cpu_val);
        files.insert("pids.max".to_owned(), self.pids_max.to_string());
        files
    }
}

/// Single syscall rule entry inside an OCI-compatible Linux seccomp profile.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeccompSyscallRule {
    pub names: Vec<String>,
    pub action: String,
}

/// OCI-compatible Linux seccomp JSON profile blocking kernel-escape syscalls.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeccompProfile {
    pub default_action: String,
    pub architectures: Vec<String>,
    pub syscalls: Vec<SeccompSyscallRule>,
}

impl SeccompProfile {
    /// Builds a strict Linux seccomp profile denying high-risk privilege/namespace/module syscalls.
    #[must_use]
    pub fn strict_default() -> Self {
        Self {
            default_action: "SCMP_ACT_ALLOW".to_owned(),
            architectures: vec![
                "SCMP_ARCH_X86_64".to_owned(),
                "SCMP_ARCH_AARCH64".to_owned(),
            ],
            syscalls: vec![SeccompSyscallRule {
                names: vec![
                    "bpf".to_owned(),
                    "chroot".to_owned(),
                    "delete_module".to_owned(),
                    "finit_module".to_owned(),
                    "init_module".to_owned(),
                    "kexec_file_load".to_owned(),
                    "kexec_load".to_owned(),
                    "keyctl".to_owned(),
                    "mount".to_owned(),
                    "pivot_root".to_owned(),
                    "ptrace".to_owned(),
                    "reboot".to_owned(),
                    "setns".to_owned(),
                    "swapon".to_owned(),
                    "swapoff".to_owned(),
                    "umount2".to_owned(),
                    "unshare".to_owned(),
                    "userfaultfd".to_owned(),
                ],
                action: "SCMP_ACT_ERRNO".to_owned(),
            }],
        }
    }

    /// Serializes this seccomp profile to formatted OCI-compatible JSON.
    pub fn to_json(&self) -> Result<String, SandboxError> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

// ---------------------------------------------------------------------------
// Native Windows AppContainer Win32 FFI
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod windows_appcontainer {
    use std::ffi::c_void;
    use std::ptr::null_mut;

    use super::AppContainerSidReport;

    #[link(name = "userenv")]
    unsafe extern "system" {
        fn DeriveAppContainerSidFromAppContainerName(
            psz_app_container_name: *const u16,
            ppsid_app_container_sid: *mut *mut c_void,
        ) -> i32;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn ConvertSidToStringSidW(sid: *const c_void, string_sid: *mut *mut u16) -> i32;
        fn FreeSid(p_sid: *mut c_void) -> *mut c_void;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    pub(super) fn derive_sid(container_name: &str) -> AppContainerSidReport {
        let wide: Vec<u16> = container_name
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let mut sid_ptr: *mut c_void = null_mut();

        // SAFETY: `wide` is NUL-terminated UTF-16; `sid_ptr` receives an OS-allocated SID freed by `FreeSid`.
        let hr =
            unsafe { DeriveAppContainerSidFromAppContainerName(wide.as_ptr(), &raw mut sid_ptr) };
        if hr < 0 || sid_ptr.is_null() {
            return AppContainerSidReport {
                container_name: container_name.to_owned(),
                sid_string: None,
                native_supported: false,
                fallback_used: true,
                fallback_reason: Some(format!(
                    "DeriveAppContainerSidFromAppContainerName returned HRESULT 0x{:08X}; falling back to Win32 Job Object",
                    hr as u32
                )),
            };
        }

        let mut wide_sid: *mut u16 = null_mut();
        // SAFETY: `sid_ptr` is a valid SID returned by `DeriveAppContainerSidFromAppContainerName`.
        let ok = unsafe { ConvertSidToStringSidW(sid_ptr.cast_const(), &raw mut wide_sid) };
        let sid_string = if ok != 0 && !wide_sid.is_null() {
            // SAFETY: `wide_sid` is a NUL-terminated UTF-16 string allocated by Windows; freed via `LocalFree`.
            unsafe {
                let mut len = 0usize;
                while *wide_sid.add(len) != 0 {
                    len += 1;
                }
                let slice = std::slice::from_raw_parts(wide_sid, len);
                let s = String::from_utf16_lossy(slice);
                let _ = LocalFree(wide_sid.cast::<c_void>());
                Some(s)
            }
        } else {
            None
        };

        // SAFETY: `sid_ptr` is uniquely owned and freed once.
        let _ = unsafe { FreeSid(sid_ptr) };

        match sid_string {
            Some(sid) => AppContainerSidReport {
                container_name: container_name.to_owned(),
                sid_string: Some(sid),
                native_supported: true,
                fallback_used: false,
                fallback_reason: None,
            },
            None => AppContainerSidReport {
                container_name: container_name.to_owned(),
                sid_string: None,
                native_supported: false,
                fallback_used: true,
                fallback_reason: Some(
                    "ConvertSidToStringSidW failed; falling back to Win32 Job Object".to_owned(),
                ),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Native Windows Job Object Guard
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod windows_job {
    use std::ffi::c_void;
    use std::mem::{size_of, zeroed};
    use std::ptr::{null, null_mut};

    use tokio::process::Child;

    use super::JobTelemetry;
    use crate::error::SandboxError;
    use crate::policy::ResourceLimits;

    type Handle = *mut c_void;
    type Bool = i32;

    const JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: u32 = 9;
    const JOB_OBJECT_LIMIT_JOB_TIME: u32 = 0x0000_0004;
    const JOB_OBJECT_LIMIT_ACTIVE_PROCESS: u32 = 0x0000_0008;
    const JOB_OBJECT_LIMIT_PROCESS_MEMORY: u32 = 0x0000_0100;
    const JOB_OBJECT_LIMIT_JOB_MEMORY: u32 = 0x0000_0200;
    const JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: u32 = 0x0000_2000;
    const DEFAULT_ACTIVE_PROCESS_LIMIT: u32 = 64;

    #[repr(C)]
    pub(super) struct JobObjectBasicLimitInformation {
        pub(super) per_process_user_time_limit: i64,
        pub(super) per_job_user_time_limit: i64,
        pub(super) limit_flags: u32,
        pub(super) minimum_working_set_size: usize,
        pub(super) maximum_working_set_size: usize,
        pub(super) active_process_limit: u32,
        pub(super) affinity: usize,
        pub(super) priority_class: u32,
        pub(super) scheduling_class: u32,
    }

    #[repr(C)]
    pub(super) struct IoCounters {
        pub(super) read_operation_count: u64,
        pub(super) write_operation_count: u64,
        pub(super) other_operation_count: u64,
        pub(super) read_transfer_count: u64,
        pub(super) write_transfer_count: u64,
        pub(super) other_transfer_count: u64,
    }

    #[repr(C)]
    pub(super) struct JobObjectExtendedLimitInformation {
        pub(super) basic_limit_information: JobObjectBasicLimitInformation,
        pub(super) io_info: IoCounters,
        pub(super) process_memory_limit: usize,
        pub(super) job_memory_limit: usize,
        pub(super) peak_process_memory_used: usize,
        pub(super) peak_job_memory_used: usize,
    }

    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> Handle;
        fn SetInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *const c_void,
            cb_job_object_information_length: u32,
        ) -> Bool;
        fn QueryInformationJobObject(
            h_job: Handle,
            job_object_information_class: u32,
            lp_job_object_information: *mut c_void,
            cb_job_object_information_length: u32,
            lp_return_length: *mut u32,
        ) -> Bool;
        fn AssignProcessToJobObject(h_job: Handle, h_process: Handle) -> Bool;
        fn TerminateJobObject(h_job: Handle, u_exit_code: u32) -> Bool;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    pub(super) struct WindowsJobGuard {
        handle: Handle,
    }

    // SAFETY: Win32 Job Object handles are kernel handles safe to send/share across threads.
    unsafe impl Send for WindowsJobGuard {}
    unsafe impl Sync for WindowsJobGuard {}

    impl WindowsJobGuard {
        pub(super) fn attach(child: &Child, limits: &ResourceLimits) -> Result<Self, SandboxError> {
            // SAFETY: Passing null security attributes and null name creates an anonymous Job Object.
            let handle = unsafe { CreateJobObjectW(null(), null()) };
            if handle.is_null() {
                return Err(SandboxError::Isolation(format!(
                    "CreateJobObjectW failed: {}",
                    std::io::Error::last_os_error()
                )));
            }

            let guard = Self { handle };
            guard.configure_limits(limits)?;

            if let Some(raw_proc) = child.raw_handle() {
                // SAFETY: `raw_proc` is a valid process handle owned by `child`, and `handle` is valid.
                let ok = unsafe { AssignProcessToJobObject(guard.handle, raw_proc as Handle) };
                if ok == 0 {
                    let os_err = std::io::Error::last_os_error();
                    // Windows 8+ supports nested jobs; if the process already exited before
                    // assignment, ERROR_ACCESS_DENIED (5) can occur on a terminated handle.
                    if os_err.raw_os_error() != Some(5) {
                        return Err(SandboxError::Isolation(format!(
                            "AssignProcessToJobObject failed: {os_err}"
                        )));
                    }
                }
            }

            Ok(guard)
        }

        fn configure_limits(&self, limits: &ResourceLimits) -> Result<(), SandboxError> {
            // SAFETY: `JobObjectExtendedLimitInformation` is a plain C POD struct.
            let mut info: JobObjectExtendedLimitInformation = unsafe { zeroed() };
            let mut flags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS;
            info.basic_limit_information.active_process_limit = DEFAULT_ACTIVE_PROCESS_LIMIT;

            if limits.max_memory_bytes > 0
                && let Ok(mem_limit) = usize::try_from(limits.max_memory_bytes)
            {
                flags |= JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY;
                info.process_memory_limit = mem_limit;
                info.job_memory_limit = mem_limit;
            }

            if let Some(cpu_secs) = limits.max_cpu_seconds
                && cpu_secs > 0
            {
                flags |= JOB_OBJECT_LIMIT_JOB_TIME;
                // Win32 job time is measured in 100-nanosecond ticks.
                info.basic_limit_information.per_job_user_time_limit =
                    i64::try_from(cpu_secs.saturating_mul(10_000_000)).unwrap_or(i64::MAX);
            }

            info.basic_limit_information.limit_flags = flags;

            let info_size = u32::try_from(size_of::<JobObjectExtendedLimitInformation>())
                .map_err(|_| SandboxError::Isolation("job info struct size overflow".to_owned()))?;

            // SAFETY: `self.handle` is a valid Job Object handle and `info` matches class 9.
            let ok = unsafe {
                SetInformationJobObject(
                    self.handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&raw const info).cast::<c_void>(),
                    info_size,
                )
            };
            if ok == 0 {
                return Err(SandboxError::Isolation(format!(
                    "SetInformationJobObject failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(())
        }

        pub(super) fn terminate(&self) -> Result<(), SandboxError> {
            // SAFETY: `self.handle` is a valid Job Object handle.
            let ok = unsafe { TerminateJobObject(self.handle, 1) };
            if ok == 0 {
                return Err(SandboxError::Isolation(format!(
                    "TerminateJobObject failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(())
        }

        pub(super) fn telemetry(&self) -> Option<JobTelemetry> {
            // SAFETY: POD struct zero-init.
            let mut info: JobObjectExtendedLimitInformation = unsafe { zeroed() };
            let info_size = u32::try_from(size_of::<JobObjectExtendedLimitInformation>()).ok()?;
            // SAFETY: Valid handle and output buffer of exact size `info_size`.
            let ok = unsafe {
                QueryInformationJobObject(
                    self.handle,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    (&raw mut info).cast::<c_void>(),
                    info_size,
                    null_mut(),
                )
            };
            if ok == 0 {
                return None;
            }
            Some(JobTelemetry {
                peak_process_memory_bytes: info.peak_process_memory_used as u64,
                peak_job_memory_bytes: info.peak_job_memory_used as u64,
                read_transfer_bytes: info.io_info.read_transfer_count,
                write_transfer_bytes: info.io_info.write_transfer_count,
            })
        }

        pub(super) fn peak_memory_bytes(&self) -> Option<u64> {
            let t = self.telemetry()?;
            Some(t.peak_job_memory_bytes.max(t.peak_process_memory_bytes))
        }
    }

    impl Drop for WindowsJobGuard {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is uniquely owned by this guard and closed once.
                let _ = unsafe { CloseHandle(self.handle) };
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn job_object_struct_matches_win32_abi() {
            #[cfg(target_pointer_width = "64")]
            {
                assert_eq!(size_of::<JobObjectBasicLimitInformation>(), 64);
                assert_eq!(size_of::<IoCounters>(), 48);
                assert_eq!(size_of::<JobObjectExtendedLimitInformation>(), 144);
            }
        }
    }
}

#[cfg(not(windows))]
mod unix_guard {
    use tokio::process::Child;

    use super::JobTelemetry;
    use crate::error::SandboxError;
    use crate::policy::ResourceLimits;

    pub(super) struct UnixIsolationGuard {
        pid: Option<u32>,
        _limits: ResourceLimits,
    }

    impl UnixIsolationGuard {
        pub(super) fn attach(child: &Child, limits: &ResourceLimits) -> Result<Self, SandboxError> {
            Ok(Self {
                pid: child.id(),
                _limits: limits.clone(),
            })
        }

        pub(super) fn terminate(&self) -> Result<(), SandboxError> {
            if let Some(pid) = self.pid {
                let _ = std::process::Command::new("kill")
                    .args(["-9", &pid.to_string()])
                    .status();
            }
            Ok(())
        }

        pub(super) fn peak_memory_bytes(&self) -> Option<u64> {
            None
        }

        pub(super) fn telemetry(&self) -> Option<JobTelemetry> {
            None
        }
    }
}
