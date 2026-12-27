//! System binary detection, version probing, and workspace root detection.

use crate::catalog::{ServerCatalog, ServerSpec};
use crate::config::LspProjectConfig;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::process::Command;

/// Common fallback workspace root markers inspected when server-specific markers are absent.
pub const GENERIC_ROOT_MARKERS: &[&str] = &[
    "compile_commands.json",
    "Cargo.toml",
    "go.mod",
    "pyproject.toml",
    "tsconfig.json",
    "package.json",
    ".git",
];

/// Detection result for a single language server binary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedServer {
    /// Canonical server identifier.
    pub server_id: String,
    /// Whether the server is enabled under the active project configuration.
    pub enabled: bool,
    /// Resolved executable path, if found.
    pub binary_path: Option<PathBuf>,
    /// Detected version string from running `<binary> <version_arg>`, if probed.
    pub version: Option<String>,
    /// Recommended install command from the built-in catalog.
    pub install_cmd: String,
}

/// Scans `PATH` (or resolves an explicit path) to locate an executable binary.
#[must_use]
pub fn find_binary_in_path(binary: &str) -> Option<PathBuf> {
    let candidate = Path::new(binary);
    if candidate.is_absolute() || binary.contains(std::path::MAIN_SEPARATOR) || binary.contains('/')
    {
        return resolve_executable_candidate(candidate);
    }

    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        if let Some(found) = resolve_executable_candidate(&dir.join(binary)) {
            return Some(found);
        }
    }
    None
}

/// Resolves a candidate file path, accounting for Windows `PATHEXT` extensions.
#[must_use]
fn resolve_executable_candidate(candidate: &Path) -> Option<PathBuf> {
    if is_executable_file(candidate) {
        return Some(candidate.to_path_buf());
    }

    #[cfg(windows)]
    {
        if candidate.extension().is_none() {
            let pathext =
                std::env::var("PATHEXT").unwrap_or_else(|_| ".EXE;.CMD;.BAT;.COM".to_owned());
            for ext in pathext.split(';').filter(|e| !e.is_empty()) {
                let mut with_ext = candidate.as_os_str().to_os_string();
                with_ext.push(ext.to_ascii_lowercase());
                let path_lower = PathBuf::from(&with_ext);
                if is_executable_file(&path_lower) {
                    return Some(path_lower);
                }
                let mut with_ext_orig = candidate.as_os_str().to_os_string();
                with_ext_orig.push(ext);
                let path_orig = PathBuf::from(&with_ext_orig);
                if is_executable_file(&path_orig) {
                    return Some(path_orig);
                }
            }
        }
    }

    None
}

#[must_use]
fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}

/// Probes an executable's version string with a bounded timeout.
pub async fn probe_binary_version(
    binary: &Path,
    version_arg: &str,
    timeout: Duration,
) -> Option<String> {
    let mut cmd = Command::new(binary);
    cmd.arg(version_arg)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());

    let output = tokio::time::timeout(timeout, cmd.output())
        .await
        .ok()?
        .ok()?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    extract_version_line(&stdout).or_else(|| extract_version_line(&stderr))
}

#[must_use]
fn extract_version_line(raw: &str) -> Option<String> {
    raw.lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(str::to_owned)
}

/// Detects a single server binary on the host and optionally probes its version.
pub async fn detect_server(
    spec: &ServerSpec,
    config: &LspProjectConfig,
    probe_version: bool,
) -> DetectedServer {
    let resolved = config.resolve_spec(spec);
    let binary_path = if resolved.enabled {
        resolved
            .candidate_binaries
            .iter()
            .find_map(|bin| find_binary_in_path(bin))
    } else {
        None
    };

    let version = match (&binary_path, probe_version) {
        (Some(path), true) => {
            probe_binary_version(path, spec.version_arg, Duration::from_secs(3)).await
        }
        _ => None,
    };

    DetectedServer {
        server_id: spec.id.to_owned(),
        enabled: resolved.enabled,
        binary_path,
        version,
        install_cmd: spec.install_cmd.to_owned(),
    }
}

/// Scans all built-in catalog servers on the host.
pub async fn detect_all_servers(
    catalog: &ServerCatalog,
    config: &LspProjectConfig,
    probe_versions: bool,
) -> Vec<DetectedServer> {
    let mut results = Vec::with_capacity(catalog.all().len());
    for spec in catalog.all() {
        results.push(detect_server(spec, config, probe_versions).await);
    }
    results
}

/// Detects the workspace root for a file path by walking ancestors for marker files/extensions.
///
/// Markers starting with `.` that represent extensions (such as `.sln` or `.csproj`) match any
/// directory entry ending with that suffix; all other markers match exact file/directory names.
#[must_use]
pub fn detect_workspace_root(file_or_dir: &Path, markers: &[String]) -> PathBuf {
    let start_dir = if file_or_dir.is_dir() {
        file_or_dir.to_path_buf()
    } else {
        file_or_dir
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| file_or_dir.to_path_buf())
    };

    if let Some(root) = walk_for_markers(&start_dir, markers) {
        return root;
    }

    let generic: Vec<String> = GENERIC_ROOT_MARKERS
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    if let Some(root) = walk_for_markers(&start_dir, &generic) {
        return root;
    }

    start_dir
}

#[must_use]
fn walk_for_markers(start_dir: &Path, markers: &[String]) -> Option<PathBuf> {
    let mut current = Some(start_dir);
    while let Some(dir) = current {
        for marker in markers {
            if dir_has_marker(dir, marker) {
                return Some(dir.to_path_buf());
            }
        }
        current = dir.parent();
    }
    None
}

#[must_use]
fn dir_has_marker(dir: &Path, marker: &str) -> bool {
    if dir.join(marker).exists() {
        return true;
    }
    // Support extension-style markers like ".sln" or ".csproj".
    if marker.starts_with('.')
        && !matches!(
            marker,
            ".git"
                | ".clangd"
                | ".luarc.json"
                | ".luarc.jsonc"
                | ".stylua.toml"
                | ".shellcheckrc"
                | ".yamllint"
                | ".yamllint.yaml"
                | ".latexmkrc"
                | ".texlabroot"
                | ".terraform"
                | ".terraform.lock.hcl"
        )
        && let Ok(entries) = std::fs::read_dir(dir)
    {
        for entry in entries.flatten() {
            if entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.ends_with(marker))
            {
                return true;
            }
        }
    }
    false
}
