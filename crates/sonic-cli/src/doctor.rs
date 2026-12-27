//! `sonic doctor [--json]` environment, toolchain, LSP, checker, and local runtime diagnostics.

use std::path::Path;
use std::process::Command;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sonic_agent::{
    BrowserOsMcpDetection, DetectedBrowser, SONIC_LOCAL_BASE_URL, detect_browsers,
    enrich_browseros_mcp_live,
};
use sonic_checkers::CheckerRegistry;
use sonic_lsp::{ServerCatalog, find_binary_in_path};

use crate::CliError;

/// Probe result for an essential host toolchain binary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolStatus {
    pub name: String,
    pub installed: bool,
    pub path: Option<String>,
    pub version: Option<String>,
}

/// Probe result for a local inference runtime endpoint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatus {
    pub id: String,
    pub base_url: String,
    pub reachable: bool,
    pub latency_ms: Option<u64>,
}

/// Compact summary row for an LSP server or code checker binary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinaryPresence {
    pub id: String,
    pub binary: String,
    pub installed: bool,
    pub path: Option<String>,
}

/// Complete JSON/table diagnostic report produced by `sonic doctor`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DoctorReport {
    pub version: String,
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub workspace_root: String,
    pub toolchains: Vec<ToolStatus>,
    pub wsl_distros: Vec<String>,
    pub lsp_total: usize,
    pub lsp_installed: usize,
    pub lsp_servers: Vec<BinaryPresence>,
    pub checkers_total: usize,
    pub checkers_installed: usize,
    pub checkers: Vec<BinaryPresence>,
    pub local_runtimes: Vec<RuntimeStatus>,
    pub browseros_mcp: Option<BrowserOsMcpDetection>,
    pub browsers: Vec<DetectedBrowser>,
    pub bottlenecks: Vec<String>,
}

/// Runs all host, toolchain, LSP, checker, and local runtime probes concurrently.
/// Always succeeds even when optional tools are absent (required for clean container smoke tests).
pub async fn collect_doctor_report(workspace_root: &Path) -> DoctorReport {
    let cpu_cores = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);

    let host_probes = tokio::task::spawn_blocking(|| {
        std::thread::scope(|s| {
            let t_git = s.spawn(|| probe_tool("git", "--version"));
            let t_node = s.spawn(|| probe_tool("node", "--version"));
            let t_rustc = s.spawn(|| probe_tool("rustc", "--version"));
            let t_cargo = s.spawn(|| probe_tool("cargo", "--version"));
            let t_dotnet = s.spawn(|| probe_tool("dotnet", "--version"));
            let t_wsl = s.spawn(detect_wsl_names);
            let t_lsp = s.spawn(|| {
                let lsp_catalog = ServerCatalog::new();
                lsp_catalog
                    .all()
                    .iter()
                    .map(|spec| {
                        let found = spec
                            .candidate_binaries()
                            .into_iter()
                            .find_map(find_binary_in_path);
                        BinaryPresence {
                            id: spec.id.to_owned(),
                            binary: spec.binary.to_owned(),
                            installed: found.is_some(),
                            path: found.map(|p| p.display().to_string()),
                        }
                    })
                    .collect::<Vec<_>>()
            });
            let t_checkers = s.spawn(|| {
                let checker_reg = CheckerRegistry::with_builtins();
                checker_reg
                    .all()
                    .into_iter()
                    .map(|spec| {
                        let found = find_binary_in_path(&spec.binary).or_else(|| {
                            spec.fallback_binaries
                                .iter()
                                .find_map(|b| find_binary_in_path(b))
                        });
                        BinaryPresence {
                            id: spec.id.clone(),
                            binary: spec.binary.clone(),
                            installed: found.is_some(),
                            path: found.map(|p| p.display().to_string()),
                        }
                    })
                    .collect::<Vec<_>>()
            });

            let toolchains = [t_git, t_node, t_rustc, t_cargo, t_dotnet]
                .into_iter()
                .filter_map(|h| h.join().ok())
                .collect::<Vec<_>>();
            let wsl_distros = t_wsl.join().unwrap_or_default();
            let lsp_servers = t_lsp.join().unwrap_or_default();
            let checkers = t_checkers.join().unwrap_or_default();
            (toolchains, wsl_distros, lsp_servers, checkers)
        })
    });

    let browser_probe = async {
        let base = tokio::task::spawn_blocking(detect_browsers)
            .await
            .unwrap_or_default();
        enrich_browseros_mcp_live(base).await
    };

    let (host_res, local_runtimes, browser_report) =
        tokio::join!(host_probes, probe_local_runtimes(), browser_probe);
    let (toolchains, wsl_distros, lsp_servers, checkers) = host_res.unwrap_or_default();

    let lsp_total = lsp_servers.len();
    let lsp_installed = lsp_servers.iter().filter(|s| s.installed).count();
    let checkers_total = checkers.len();
    let checkers_installed = checkers.iter().filter(|c| c.installed).count();

    let mut bottlenecks = Vec::new();
    if !toolchains.iter().any(|t| t.name == "git" && t.installed) {
        bottlenecks.push(
            "git not found on PATH: worktree isolation and git diff tools will be unavailable"
                .to_owned(),
        );
    }
    if cpu_cores < 4 {
        bottlenecks.push(format!(
            "low CPU parallelism ({cpu_cores} cores): parallel checkers and multi-agent worktrees will be throttled"
        ));
    }
    if lsp_installed == 0 {
        bottlenecks.push(
            "no managed LSP binaries detected on PATH; Sonic will use built-in fallback outline extraction"
                .to_owned(),
        );
    }
    if checkers_installed == 0 {
        bottlenecks.push("no external linter/formatter binaries detected on PATH".to_owned());
    }
    if !local_runtimes.iter().any(|r| r.reachable) {
        bottlenecks.push(
            "no local inference runtime reachable (checked Sonic 127.0.0.1:11435, Ollama 11434, LM Studio 1234)"
                .to_owned(),
        );
    }

    DoctorReport {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        cpu_cores,
        workspace_root: workspace_root.display().to_string(),
        toolchains,
        wsl_distros,
        lsp_total,
        lsp_installed,
        lsp_servers,
        checkers_total,
        checkers_installed,
        checkers,
        local_runtimes,
        browseros_mcp: browser_report.browseros_mcp,
        browsers: browser_report.browsers,
        bottlenecks,
    }
}

/// Executes `sonic doctor` and writes either JSON or a concise human-readable table.
pub async fn run_doctor(workspace_root: &Path, json_output: bool) -> Result<(), CliError> {
    let report = collect_doctor_report(workspace_root).await;
    if json_output {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Sonic Doctor v{}", report.version);
    println!(
        "Host: {}/{} ({} CPU cores) | Workspace: {}",
        report.os, report.arch, report.cpu_cores, report.workspace_root
    );
    println!("\nToolchains:");
    for tool in &report.toolchains {
        let status = if tool.installed { "OK" } else { "missing" };
        let ver = tool.version.as_deref().unwrap_or("-");
        println!("  {:<10} {:<8} {}", tool.name, status, ver);
    }
    if !report.wsl_distros.is_empty() {
        println!("\nWSL 2 Distros: {}", report.wsl_distros.join(", "));
    }
    println!(
        "\nManaged LSP Servers: {}/{} detected",
        report.lsp_installed, report.lsp_total
    );
    println!(
        "Code Checkers:       {}/{} detected",
        report.checkers_installed, report.checkers_total
    );
    println!("\nLocal Runtimes:");
    for rt in &report.local_runtimes {
        let status = if rt.reachable { "reachable" } else { "offline" };
        let lat = rt
            .latency_ms
            .map(|ms| format!("{ms}ms"))
            .unwrap_or_else(|| "-".to_owned());
        println!("  {:<14} {:<26} {:<10} {}", rt.id, rt.base_url, status, lat);
    }
    println!("\nWeb Browsers & BrowserOS MCP:");
    if let Some(ref bos) = report.browseros_mcp {
        let state = if bos.running { "connected" } else { "standby" };
        let ver = bos.browseros_version.as_deref().unwrap_or("-");
        let tools = if bos.mcp_tools.is_empty() {
            "-".to_owned()
        } else {
            bos.mcp_tools.join(", ")
        };
        println!(
            "  BrowserOS MCP  {:<26} {:<10} v{} (CDP :{}, tools: {})",
            bos.mcp_url, state, ver, bos.cdp_port, tools
        );
    } else {
        println!(
            "  BrowserOS MCP  not detected (checked .browseros/config.json & 127.0.0.1:9010/mcp)"
        );
    }
    for b in &report.browsers {
        let tag = if b.is_agent_browser {
            "agent"
        } else {
            "browser"
        };
        let path = b
            .executable_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "-".to_owned());
        println!("  {:<14} [{:<7}] {}", b.name, tag, path);
    }
    if !report.bottlenecks.is_empty() {
        println!("\nBottlenecks & Notes:");
        for b in &report.bottlenecks {
            println!("  - {b}");
        }
    }
    Ok(())
}

fn probe_tool(binary: &str, version_arg: &str) -> ToolStatus {
    let found = find_binary_in_path(binary);
    let version = found.as_ref().and_then(|path| {
        Command::new(path)
            .arg(version_arg)
            .output()
            .ok()
            .and_then(|out| {
                let s = String::from_utf8_lossy(&out.stdout);
                let e = String::from_utf8_lossy(&out.stderr);
                s.lines()
                    .chain(e.lines())
                    .map(str::trim)
                    .find(|l| !l.is_empty())
                    .map(str::to_owned)
            })
    });
    ToolStatus {
        name: binary.to_owned(),
        installed: found.is_some(),
        path: found.map(|p| p.display().to_string()),
        version,
    }
}

fn detect_wsl_names() -> Vec<String> {
    if cfg!(windows) {
        sonic_sandbox::detect_wsl_distros()
            .map(|list| list.into_iter().map(|d| d.name).collect())
            .unwrap_or_default()
    } else {
        Vec::new()
    }
}

async fn probe_local_runtimes() -> Vec<RuntimeStatus> {
    let targets = [
        ("sonic-local", SONIC_LOCAL_BASE_URL, "/health"),
        ("ollama", "http://127.0.0.1:11434", "/api/tags"),
        ("lm-studio", "http://127.0.0.1:1234", "/v1/models"),
    ];
    let client = reqwest::Client::builder()
        .timeout(Duration::from_millis(180))
        .build()
        .ok();

    let futs = targets.into_iter().map(|(id, base, suffix)| {
        let client = client.clone();
        async move {
            let url = format!("{base}{suffix}");
            let start = std::time::Instant::now();
            let reachable = match client {
                Some(c) => c
                    .get(&url)
                    .send()
                    .await
                    .is_ok_and(|r| r.status().is_success() || r.status().as_u16() == 401),
                None => false,
            };
            RuntimeStatus {
                id: id.to_owned(),
                base_url: base.to_owned(),
                reachable,
                latency_ms: reachable.then(|| start.elapsed().as_millis() as u64),
            }
        }
    });

    futures::future::join_all(futs).await
}
