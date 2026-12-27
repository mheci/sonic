//! Cross-platform web browser & BrowserOS MCP (`browseros-neo`) auto-detection and bridge.
//!
//! Discovers:
//! 1. **BrowserOS / BrowserClaw (`browseros-neo`)**: reads `.browseros/config.json` (ports
//!    `proxy`, `cdp`, `server` + version metadata), scans existing MCP client configs
//!    (`~/.claude.json`, `~/.cursor/mcp.json`, `.mcp.json`), and probes the loopback
//!    Streamable HTTP MCP endpoint (`http://127.0.0.1:9010/mcp` by default).
//! 2. **Standard desktop web browsers**: Brave, Google Chrome, Microsoft Edge, Mozilla Firefox,
//!    Chromium, Vivaldi, Opera, Zen, and Arc across Windows, Linux, and macOS, plus standard
//!    local CDP remote-debugging port (`9222`).

use std::collections::HashMap;
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::AgentError;
use crate::mcp::{McpClient, McpServerConfig, McpToolApprovalPolicy, McpTransportConfig};

/// Default BrowserOS / BrowserClaw MCP Streamable HTTP proxy port.
pub const DEFAULT_BROWSEROS_MCP_PORT: u16 = 9010;
/// Default BrowserOS / BrowserClaw CDP port.
pub const DEFAULT_BROWSEROS_CDP_PORT: u16 = 9110;
/// Default BrowserOS / BrowserClaw internal server port.
pub const DEFAULT_BROWSEROS_SERVER_PORT: u16 = 9210;
/// Standard Chromium remote debugging port.
pub const DEFAULT_CHROMIUM_CDP_PORT: u16 = 9222;

const PORT_PROBE_TIMEOUT: Duration = Duration::from_millis(150);

/// Classification of a detected desktop or agent web browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrowserKind {
    BrowserOs,
    Chrome,
    Brave,
    Edge,
    Firefox,
    Chromium,
    Vivaldi,
    Opera,
    Zen,
    Arc,
}

impl BrowserKind {
    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::BrowserOs => "BrowserOS (neo)",
            Self::Chrome => "Google Chrome",
            Self::Brave => "Brave",
            Self::Edge => "Microsoft Edge",
            Self::Firefox => "Mozilla Firefox",
            Self::Chromium => "Chromium",
            Self::Vivaldi => "Vivaldi",
            Self::Opera => "Opera",
            Self::Zen => "Zen Browser",
            Self::Arc => "Arc",
        }
    }

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::BrowserOs => "browseros-neo",
            Self::Chrome => "chrome",
            Self::Brave => "brave",
            Self::Edge => "edge",
            Self::Firefox => "firefox",
            Self::Chromium => "chromium",
            Self::Vivaldi => "vivaldi",
            Self::Opera => "opera",
            Self::Zen => "zen",
            Self::Arc => "arc",
        }
    }

    #[must_use]
    pub const fn is_chromium_based(self) -> bool {
        !matches!(self, Self::Firefox | Self::Zen)
    }
}

/// A single web browser detected on the local host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedBrowser {
    pub id: String,
    pub name: String,
    pub kind: BrowserKind,
    pub executable_path: Option<PathBuf>,
    pub version: Option<String>,
    pub is_agent_browser: bool,
    pub cdp_port: Option<u16>,
    pub cdp_reachable: bool,
    pub mcp_url: Option<String>,
    pub mcp_reachable: bool,
    pub mcp_server_name: Option<String>,
    pub config_path: Option<PathBuf>,
    pub source: String,
}

/// Dedicated detection record for BrowserOS / BrowserClaw MCP (`browseros-neo`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserOsMcpDetection {
    pub installed: bool,
    pub running: bool,
    pub mcp_url: String,
    pub cdp_port: u16,
    pub server_port: u16,
    pub browseros_version: Option<String>,
    pub chromium_version: Option<String>,
    pub executable_path: Option<PathBuf>,
    pub config_path: Option<PathBuf>,
    pub mcp_server_name: String,
    pub mcp_server_version: Option<String>,
    pub mcp_tools: Vec<String>,
}

/// Complete local web browser & BrowserOS MCP detection snapshot.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrowserEnvironmentReport {
    pub browseros_mcp: Option<BrowserOsMcpDetection>,
    pub browsers: Vec<DetectedBrowser>,
}

impl BrowserEnvironmentReport {
    /// Builds a ready-to-connect Streamable HTTP `McpServerConfig` for BrowserOS MCP if detected.
    #[must_use]
    pub fn recommended_mcp_config(&self) -> Option<McpServerConfig> {
        let bos = self.browseros_mcp.as_ref()?;
        if !is_loopback_http_url(&bos.mcp_url) {
            return None;
        }
        let mut tool_policies = HashMap::new();
        tool_policies.insert("run".to_owned(), McpToolApprovalPolicy::Ask);
        Some(McpServerConfig {
            name: bos.mcp_server_name.clone(),
            transport: McpTransportConfig::StreamableHttp {
                url: bos.mcp_url.clone(),
                headers: HashMap::new(),
            },
            enabled: true,
            default_tool_policy: McpToolApprovalPolicy::Ask,
            tool_policies,
        })
    }

    /// Concise human-readable status summary for headers and CLI diagnostics.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let total = self.browsers.len();
        if let Some(ref bos) = self.browseros_mcp {
            let state = if bos.running {
                "BrowserOS MCP live"
            } else {
                "BrowserOS MCP standby"
            };
            format!("{state} ({}) · {total} browser(s)", bos.mcp_url)
        } else if total > 0 {
            format!("{total} browser(s) detected · BrowserOS MCP not found")
        } else {
            "No local browsers detected".to_owned()
        }
    }
}

/// Validates that a URL targets local loopback HTTP (`127.0.0.1`, `localhost`, `[::1]`).
#[must_use]
pub fn is_loopback_http_url(url: &str) -> bool {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"));
    let Some(authority_and_path) = rest else {
        return false;
    };
    let authority = authority_and_path.split('/').next().unwrap_or("");
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

/// Probes whether a loopback TCP port is currently accepting connections.
#[must_use]
pub fn probe_loopback_port(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, PORT_PROBE_TIMEOUT).is_ok()
}

/// Parses the port from an HTTP URL (`http://127.0.0.1:9010/mcp` -> `Some(9010)`).
#[must_use]
pub fn parse_url_port(url: &str) -> Option<u16> {
    let rest = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))?;
    let authority = rest.split('/').next()?;
    let port_str = if let Some(after_bracket) = authority.strip_prefix('[') {
        after_bracket.split("]:").nth(1)?
    } else {
        authority.split(':').nth(1)?
    };
    port_str.parse::<u16>().ok()
}

/// Detects installed web browsers and BrowserOS MCP on the current host.
#[must_use]
pub fn detect_browsers() -> BrowserEnvironmentReport {
    let home = dirs::home_dir();
    let local_appdata = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    let program_files = [
        std::env::var_os("ProgramFiles").map(PathBuf::from),
        std::env::var_os("ProgramFiles(x86)").map(PathBuf::from),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    detect_browsers_with_roots(
        home.as_deref(),
        local_appdata.as_deref(),
        &program_files,
        &[],
        true,
    )
}

/// Testable, deterministic browser & BrowserOS MCP detector accepting explicit root directories.
#[must_use]
pub fn detect_browsers_with_roots(
    home: Option<&Path>,
    local_appdata: Option<&Path>,
    program_files: &[PathBuf],
    extra_mcp_configs: &[PathBuf],
    probe_ports: bool,
) -> BrowserEnvironmentReport {
    let mut browsers = Vec::new();

    // 1. Detect BrowserOS / BrowserClaw (`browseros-neo`) via `.browseros/config.json`,
    //    MCP client configs (`~/.claude.json`, `~/.cursor/mcp.json`, etc.), and live port probe.
    let browseros_mcp = detect_browseros_mcp(home, local_appdata, extra_mcp_configs, probe_ports);
    if let Some(ref bos) = browseros_mcp {
        let cdp_reachable = probe_ports && probe_loopback_port(bos.cdp_port);
        browsers.push(DetectedBrowser {
            id: BrowserKind::BrowserOs.id().to_owned(),
            name: BrowserKind::BrowserOs.display_name().to_owned(),
            kind: BrowserKind::BrowserOs,
            executable_path: bos.executable_path.clone(),
            version: bos.browseros_version.clone().or_else(|| {
                bos.chromium_version
                    .as_ref()
                    .map(|c| format!("Chromium {c}"))
            }),
            is_agent_browser: true,
            cdp_port: Some(bos.cdp_port),
            cdp_reachable,
            mcp_url: Some(bos.mcp_url.clone()),
            mcp_reachable: bos.running,
            mcp_server_name: Some(bos.mcp_server_name.clone()),
            config_path: bos.config_path.clone(),
            source: if bos.config_path.is_some() {
                "BrowserOS .browseros/config.json".to_owned()
            } else {
                "MCP client config / loopback probe".to_owned()
            },
        });
    }

    // 2. Detect standard installed desktop browsers (Windows, Linux, macOS)
    let cdp_9222_live = probe_ports && probe_loopback_port(DEFAULT_CHROMIUM_CDP_PORT);
    let specs: &[(BrowserKind, &[&str], &[&str])] = &[
        (
            BrowserKind::Brave,
            &[
                "BraveSoftware/Brave-Browser/Application/brave.exe",
                "Brave Browser.app/Contents/MacOS/Brave Browser",
            ],
            &["brave-browser", "brave"],
        ),
        (
            BrowserKind::Chrome,
            &[
                "Google/Chrome/Application/chrome.exe",
                "Google Chrome.app/Contents/MacOS/Google Chrome",
            ],
            &["google-chrome", "google-chrome-stable"],
        ),
        (
            BrowserKind::Edge,
            &[
                "Microsoft/Edge/Application/msedge.exe",
                "Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            ],
            &["microsoft-edge", "microsoft-edge-stable"],
        ),
        (
            BrowserKind::Firefox,
            &[
                "Mozilla Firefox/firefox.exe",
                "Firefox.app/Contents/MacOS/firefox",
            ],
            &["firefox"],
        ),
        (
            BrowserKind::Chromium,
            &[
                "Chromium/Application/chrome.exe",
                "Chromium.app/Contents/MacOS/Chromium",
            ],
            &["chromium", "chromium-browser"],
        ),
        (
            BrowserKind::Vivaldi,
            &[
                "Vivaldi/Application/vivaldi.exe",
                "Vivaldi.app/Contents/MacOS/Vivaldi",
            ],
            &["vivaldi", "vivaldi-stable"],
        ),
        (
            BrowserKind::Opera,
            &[
                "Opera/opera.exe",
                "Programs/Opera/opera.exe",
                "Opera.app/Contents/MacOS/Opera",
            ],
            &["opera"],
        ),
        (
            BrowserKind::Zen,
            &["Zen Browser/zen.exe", "Zen Browser.app/Contents/MacOS/zen"],
            &["zen-browser", "zen"],
        ),
        (BrowserKind::Arc, &["Arc.app/Contents/MacOS/Arc"], &["arc"]),
    ];

    for (kind, rel_paths, path_bins) in specs {
        let mut found_exe: Option<PathBuf> = None;

        // Check Program Files + LOCALAPPDATA + /Applications
        let mut search_roots: Vec<&Path> = program_files.iter().map(PathBuf::as_path).collect();
        if let Some(la) = local_appdata {
            search_roots.push(la);
        }
        #[cfg(target_os = "macos")]
        {
            search_roots.push(Path::new("/Applications"));
        }

        'outer: for root in &search_roots {
            for rel in *rel_paths {
                let candidate = rel
                    .split('/')
                    .fold(root.to_path_buf(), |p, seg| p.join(seg));
                if candidate.is_file() {
                    found_exe = Some(candidate);
                    break 'outer;
                }
            }
        }

        // Fall back to PATH lookup (covers Linux/NixOS/Fedora + Scoop/Chocolatey/Homebrew)
        if found_exe.is_none() && probe_ports {
            for bin in *path_bins {
                if let Some(found) = find_executable_in_path(bin) {
                    found_exe = Some(found);
                    break;
                }
            }
        }

        if let Some(exe) = found_exe {
            let is_chromium = kind.is_chromium_based();
            browsers.push(DetectedBrowser {
                id: kind.id().to_owned(),
                name: kind.display_name().to_owned(),
                kind: *kind,
                executable_path: Some(exe),
                version: None,
                is_agent_browser: false,
                cdp_port: is_chromium.then_some(DEFAULT_CHROMIUM_CDP_PORT),
                cdp_reachable: is_chromium && cdp_9222_live,
                mcp_url: None,
                mcp_reachable: false,
                mcp_server_name: None,
                config_path: None,
                source: "System install".to_owned(),
            });
        }
    }

    BrowserEnvironmentReport {
        browseros_mcp,
        browsers,
    }
}

fn detect_browseros_mcp(
    home: Option<&Path>,
    local_appdata: Option<&Path>,
    extra_mcp_configs: &[PathBuf],
    probe_ports: bool,
) -> Option<BrowserOsMcpDetection> {
    let mut config_candidates: Vec<PathBuf> = Vec::new();
    let mut exe_candidates: Vec<PathBuf> = Vec::new();

    if let Some(la) = local_appdata {
        for brand in ["BrowserClaw", "BrowserOS"] {
            config_candidates.push(
                la.join(brand)
                    .join("User Data")
                    .join(".browseros")
                    .join("config.json"),
            );
            config_candidates.push(la.join(brand).join(".browseros").join("config.json"));
            exe_candidates.push(la.join(brand).join("Application").join("chrome.exe"));
            exe_candidates.push(la.join(brand).join("Application").join("browseros.exe"));
        }
    }
    if let Some(h) = home {
        for rel in [
            ".config/BrowserClaw/.browseros/config.json",
            ".config/BrowserOS/.browseros/config.json",
            ".browseros/config.json",
            "Library/Application Support/BrowserClaw/User Data/.browseros/config.json",
            "Library/Application Support/BrowserOS/User Data/.browseros/config.json",
        ] {
            config_candidates.push(h.join(rel));
        }
        for rel in [
            ".local/bin/browseros",
            ".local/bin/browserclaw",
            "Applications/BrowserOS.app/Contents/MacOS/BrowserOS",
        ] {
            exe_candidates.push(h.join(rel));
        }
    }

    let found_config = config_candidates.into_iter().find(|p| p.is_file());
    let found_exe = exe_candidates.into_iter().find(|p| p.is_file());

    let mut proxy_port = DEFAULT_BROWSEROS_MCP_PORT;
    let mut cdp_port = DEFAULT_BROWSEROS_CDP_PORT;
    let mut server_port = DEFAULT_BROWSEROS_SERVER_PORT;
    let mut browseros_version: Option<String> = None;
    let mut chromium_version: Option<String> = None;

    if let Some(ref cfg_path) = found_config
        && let Ok(raw) = std::fs::read_to_string(cfg_path)
        && let Ok(val) = serde_json::from_str::<Value>(&raw)
    {
        if let Some(p) = val.pointer("/ports/proxy").and_then(Value::as_u64)
            && let Ok(p16) = u16::try_from(p)
        {
            proxy_port = p16;
        }
        if let Some(p) = val.pointer("/ports/cdp").and_then(Value::as_u64)
            && let Ok(p16) = u16::try_from(p)
        {
            cdp_port = p16;
        }
        if let Some(p) = val.pointer("/ports/server").and_then(Value::as_u64)
            && let Ok(p16) = u16::try_from(p)
        {
            server_port = p16;
        }
        browseros_version = val
            .pointer("/instance/browseros_version")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        chromium_version = val
            .pointer("/instance/chromium_version")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
    }

    // Cross-check MCP client configuration files for an explicit BrowserOS MCP server entry
    let mut mcp_config_candidates: Vec<PathBuf> = extra_mcp_configs.to_vec();
    if let Some(h) = home {
        mcp_config_candidates.push(h.join(".claude.json"));
        mcp_config_candidates.push(h.join(".cursor").join("mcp.json"));
        mcp_config_candidates.push(
            h.join(".config")
                .join("claude")
                .join("claude_desktop_config.json"),
        );
        mcp_config_candidates.push(
            h.join(".gemini")
                .join("antigravity")
                .join("mcp_config.json"),
        );
    }
    if let Some(appdata) = std::env::var_os("APPDATA").map(PathBuf::from)
        && extra_mcp_configs.is_empty()
    {
        mcp_config_candidates.push(appdata.join("Claude").join("claude_desktop_config.json"));
    }

    let mut discovered_mcp: Option<(String, String)> = None;
    for path in mcp_config_candidates {
        if let Some(entry) = scan_mcp_json_for_browseros(&path) {
            discovered_mcp = Some(entry);
            break;
        }
    }

    let (mcp_server_name, mcp_url) = if let Some((name, url)) = discovered_mcp {
        if let Some(p) = parse_url_port(&url) {
            proxy_port = p;
        }
        (name, url)
    } else {
        (
            "browseros-neo".to_owned(),
            format!("http://127.0.0.1:{proxy_port}/mcp"),
        )
    };

    let running = probe_ports && is_loopback_http_url(&mcp_url) && probe_loopback_port(proxy_port);
    let installed = found_config.is_some()
        || found_exe.is_some()
        || running
        || mcp_url != format!("http://127.0.0.1:{DEFAULT_BROWSEROS_MCP_PORT}/mcp");

    if !installed {
        return None;
    }

    Some(BrowserOsMcpDetection {
        installed: true,
        running,
        mcp_url,
        cdp_port,
        server_port,
        browseros_version,
        chromium_version,
        executable_path: found_exe,
        config_path: found_config,
        mcp_server_name,
        mcp_server_version: None,
        mcp_tools: Vec::new(),
    })
}

fn scan_mcp_json_for_browseros(path: &Path) -> Option<(String, String)> {
    let raw = std::fs::read_to_string(path).ok()?;
    let val = serde_json::from_str::<Value>(&raw).ok()?;
    let servers = val.get("mcpServers").and_then(Value::as_object)?;
    for (name, cfg) in servers {
        let lower = name.to_ascii_lowercase();
        let url = cfg
            .get("url")
            .or_else(|| cfg.get("serverUrl"))
            .and_then(Value::as_str);
        let matches_name = lower.contains("browseros") || lower.contains("browserclaw");
        let matches_url = url.is_some_and(|u| u.contains(":9010/mcp"));
        if (matches_name || matches_url)
            && let Some(u) = url
            && is_loopback_http_url(u)
        {
            return Some((name.clone(), u.to_owned()));
        }
    }
    None
}

fn find_executable_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let direct = dir.join(binary);
        if direct.is_file() {
            return Some(direct);
        }
        #[cfg(windows)]
        {
            let with_exe = dir.join(format!("{binary}.exe"));
            if with_exe.is_file() {
                return Some(with_exe);
            }
        }
    }
    None
}

/// Performs an async Streamable HTTP MCP `initialize` + `tools/list` probe against BrowserOS MCP
/// to populate live server info and tool names (e.g. `["run"]`).
pub async fn enrich_browseros_mcp_live(
    mut report: BrowserEnvironmentReport,
) -> BrowserEnvironmentReport {
    let Some(ref mut bos) = report.browseros_mcp else {
        return report;
    };
    if !bos.running || !is_loopback_http_url(&bos.mcp_url) {
        return report;
    }

    let cfg = McpServerConfig {
        name: bos.mcp_server_name.clone(),
        transport: McpTransportConfig::StreamableHttp {
            url: bos.mcp_url.clone(),
            headers: HashMap::new(),
        },
        enabled: true,
        default_tool_policy: McpToolApprovalPolicy::Ask,
        tool_policies: HashMap::new(),
    };

    let client = McpClient::new(cfg);
    if let Ok(init) = client.connect_and_initialize().await {
        if let Some(sname) = init
            .server_info
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            bos.mcp_server_name = sname.to_owned();
        }
        if let Some(sver) = init
            .server_info
            .get("version")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            bos.mcp_server_version = Some(sver.to_owned());
        }
        if let Ok(tools) = client.list_tools().await {
            bos.mcp_tools = tools.into_iter().map(|t| t.name).collect();
        }
        client.disconnect().await;

        if let Some(b) = report
            .browsers
            .iter_mut()
            .find(|b| b.kind == BrowserKind::BrowserOs)
        {
            b.mcp_server_name = Some(bos.mcp_server_name.clone());
        }
    }

    report
}

/// Executes a Playwright script through BrowserOS MCP's `run` tool over loopback Streamable HTTP.
pub async fn invoke_browseros_mcp_run(mcp_url: &str, code: &str) -> Result<Value, AgentError> {
    if !is_loopback_http_url(mcp_url) {
        return Err(AgentError::Mcp(format!(
            "refusing non-loopback BrowserOS MCP URL `{mcp_url}`"
        )));
    }
    let cfg = McpServerConfig {
        name: "browseros-neo".to_owned(),
        transport: McpTransportConfig::StreamableHttp {
            url: mcp_url.to_owned(),
            headers: HashMap::new(),
        },
        enabled: true,
        default_tool_policy: McpToolApprovalPolicy::AlwaysAllow,
        tool_policies: HashMap::new(),
    };
    let client = McpClient::new(cfg);
    client.connect_and_initialize().await?;
    let res = client.call_tool("run", json!({ "code": code })).await;
    client.disconnect().await;
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_browseros_config_mcp_json_and_installed_browsers() {
        let tmp =
            std::env::temp_dir().join(format!("sonic_browser_detect_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let home = tmp.join("home");
        let local_appdata = tmp.join("localappdata");
        let prog_files = tmp.join("progfiles");

        // Create synthetic BrowserClaw .browseros/config.json + chrome.exe
        let bos_cfg_dir = local_appdata
            .join("BrowserClaw")
            .join("User Data")
            .join(".browseros");
        let bos_app_dir = local_appdata.join("BrowserClaw").join("Application");
        std::fs::create_dir_all(&bos_cfg_dir).expect("mkdir bos cfg");
        std::fs::create_dir_all(&bos_app_dir).expect("mkdir bos app");
        std::fs::write(
            bos_cfg_dir.join("config.json"),
            r#"{
              "instance": { "browseros_version": "0.54.0.7", "chromium_version": "158.0.8128.18" },
              "ports": { "cdp": 9110, "proxy": 9010, "server": 9210 }
            }"#,
        )
        .expect("write bos config");
        std::fs::write(bos_app_dir.join("chrome.exe"), b"exe").expect("write bos exe");

        // Create synthetic ~/.claude.json with browseros-neo MCP URL
        std::fs::create_dir_all(&home).expect("mkdir home");
        let claude_json = home.join(".claude.json");
        std::fs::write(
            &claude_json,
            r#"{
              "mcpServers": {
                "browseros-neo": { "url": "http://127.0.0.1:9010/mcp", "type": "http" }
              }
            }"#,
        )
        .expect("write claude.json");

        // Create synthetic Brave + Firefox binaries under Program Files
        let brave_dir = prog_files
            .join("BraveSoftware")
            .join("Brave-Browser")
            .join("Application");
        let ff_dir = prog_files.join("Mozilla Firefox");
        std::fs::create_dir_all(&brave_dir).expect("mkdir brave");
        std::fs::create_dir_all(&ff_dir).expect("mkdir ff");
        std::fs::write(brave_dir.join("brave.exe"), b"exe").expect("write brave");
        std::fs::write(ff_dir.join("firefox.exe"), b"exe").expect("write ff");

        let report = detect_browsers_with_roots(
            Some(&home),
            Some(&local_appdata),
            &[prog_files],
            &[claude_json],
            false,
        );

        let bos = report
            .browseros_mcp
            .as_ref()
            .expect("BrowserOS MCP should be detected");
        assert!(bos.installed);
        assert_eq!(bos.mcp_url, "http://127.0.0.1:9010/mcp");
        assert_eq!(bos.cdp_port, 9110);
        assert_eq!(bos.server_port, 9210);
        assert_eq!(bos.browseros_version.as_deref(), Some("0.54.0.7"));
        assert_eq!(bos.mcp_server_name, "browseros-neo");

        assert!(
            report
                .browsers
                .iter()
                .any(|b| b.kind == BrowserKind::BrowserOs && b.is_agent_browser)
        );
        assert!(report.browsers.iter().any(|b| b.kind == BrowserKind::Brave));
        assert!(
            report
                .browsers
                .iter()
                .any(|b| b.kind == BrowserKind::Firefox)
        );

        let mcp_cfg = report
            .recommended_mcp_config()
            .expect("recommended MCP config");
        assert_eq!(mcp_cfg.name, "browseros-neo");
        assert!(matches!(
            mcp_cfg.transport,
            McpTransportConfig::StreamableHttp { ref url, .. } if url == "http://127.0.0.1:9010/mcp"
        ));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn rejects_non_loopback_browseros_urls() {
        assert!(is_loopback_http_url("http://127.0.0.1:9010/mcp"));
        assert!(is_loopback_http_url("http://localhost:9010/mcp"));
        assert!(is_loopback_http_url("http://[::1]:9010/mcp"));
        assert!(!is_loopback_http_url("https://evil.example.com/mcp"));
        assert_eq!(parse_url_port("http://127.0.0.1:9010/mcp"), Some(9010));
    }
}
