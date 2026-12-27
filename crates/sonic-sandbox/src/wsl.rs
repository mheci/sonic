//! WSL 2 bridge: bidirectional Windows↔WSL path translation, WSL distro detection,
//! and bridged `CommandRequest` wrapper.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::command::CommandRequest;
use crate::error::SandboxError;

/// Metadata for an installed WSL 2 distribution returned by `wsl.exe --list --verbose`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WslDistroInfo {
    pub name: String,
    pub is_default: bool,
    pub state: String,
    pub wsl_version: u8,
}

/// Translates a Windows path (`C:\Users\mah\Projects\sonic`, `\\?\C:\...`, `\\wsl.localhost\Ubuntu\...`)
/// into its canonical WSL Linux path (`/mnt/c/Users/mah/Projects/sonic` or `/...`).
pub fn windows_to_wsl_path(win_path: &str) -> Result<String, SandboxError> {
    let trimmed = win_path.trim();
    if trimmed.is_empty() {
        return Err(SandboxError::InvalidConfig(
            "empty path cannot be translated to WSL".to_owned(),
        ));
    }

    // Strip Win32 extended-length verbatim prefix (`\\?\` or `\\?\UNC\`).
    let stripped = if let Some(unc) = trimmed.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
        rest.to_owned()
    } else {
        trimmed.to_owned()
    };

    // Handle WSL UNC shares: `\\wsl$\<distro>\path` or `\\wsl.localhost\<distro>\path`.
    let lower = stripped.to_ascii_lowercase();
    for prefix in [r"\\wsl.localhost\", r"\\wsl$\"] {
        if lower.starts_with(prefix) {
            let after_prefix = &stripped[prefix.len()..];
            let mut parts = after_prefix.splitn(2, ['\\', '/']);
            let _distro = parts.next().filter(|d| !d.is_empty()).ok_or_else(|| {
                SandboxError::InvalidConfig(format!(
                    "missing distro name in WSL UNC path: {win_path}"
                ))
            })?;
            let rest = parts.next().unwrap_or("");
            let posix = rest.replace('\\', "/");
            let trimmed_rel = posix.trim_matches('/');
            return if trimmed_rel.is_empty() {
                Ok("/".to_owned())
            } else {
                Ok(format!("/{trimmed_rel}"))
            };
        }
    }

    // Handle standard Windows drive paths: `C:\foo\bar`, `C:/foo/bar`, `C:`, `C:\`.
    let bytes = stripped.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = (bytes[0] as char).to_ascii_lowercase();
        let rest = &stripped[2..];
        if !rest.is_empty() && !rest.starts_with('\\') && !rest.starts_with('/') {
            return Err(SandboxError::InvalidConfig(format!(
                "drive-relative Windows path is not supported for WSL translation: {win_path}"
            )));
        }
        let posix = rest.replace('\\', "/");
        let trimmed_rel = posix.trim_matches('/');
        return if trimmed_rel.is_empty() {
            Ok(format!("/mnt/{drive}"))
        } else {
            Ok(format!("/mnt/{drive}/{trimmed_rel}"))
        };
    }

    Err(SandboxError::InvalidConfig(format!(
        "unsupported Windows path format for WSL translation: {win_path}"
    )))
}

/// Translates a WSL Linux path (`/mnt/c/Users/...` or `/home/user/...`) into a Windows path.
///
/// For native Linux paths outside `/mnt/<drive>`, `distro` must be supplied to produce
/// `\\wsl.localhost\<distro>\...`.
pub fn wsl_to_windows_path(wsl_path: &str, distro: Option<&str>) -> Result<String, SandboxError> {
    let trimmed = wsl_path.trim();
    if !trimmed.starts_with('/') {
        return Err(SandboxError::InvalidConfig(format!(
            "WSL path must be absolute (start with '/'): {wsl_path}"
        )));
    }

    // Check `/mnt/<single-ascii-letter>` or `/mnt/<single-ascii-letter>/...`.
    if let Some(after_mnt) = trimmed.strip_prefix("/mnt/") {
        let mut chars = after_mnt.chars();
        if let Some(drive) = chars.next()
            && drive.is_ascii_alphabetic()
        {
            let rest = chars.as_str();
            if rest.is_empty() || rest == "/" {
                return Ok(format!("{}:\\", drive.to_ascii_uppercase()));
            }
            if let Some(rel) = rest.strip_prefix('/') {
                let win_rel = rel.trim_end_matches('/').replace('/', "\\");
                if win_rel.is_empty() {
                    return Ok(format!("{}:\\", drive.to_ascii_uppercase()));
                }
                return Ok(format!("{}:\\{win_rel}", drive.to_ascii_uppercase()));
            }
        }
    }

    let distro_name = distro.filter(|d| !d.trim().is_empty()).ok_or_else(|| {
        SandboxError::InvalidConfig(format!(
            "cannot translate native WSL path `{wsl_path}` to Windows without a distro name"
        ))
    })?;

    let rel = trimmed.trim_matches('/').replace('/', "\\");
    if rel.is_empty() {
        Ok(format!(r"\\wsl.localhost\{distro_name}"))
    } else {
        Ok(format!(r"\\wsl.localhost\{distro_name}\{rel}"))
    }
}

/// Parses the textual output of `wsl.exe --list --verbose` into structured `WslDistroInfo` rows.
#[must_use]
pub fn parse_wsl_list_output(raw: &str) -> Vec<WslDistroInfo> {
    let cleaned = raw.replace(['\0', '\u{feff}'], "");
    let mut distros = Vec::new();

    for (idx, line) in cleaned.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Skip header row (`NAME STATE VERSION`).
        if idx == 0
            && trimmed.to_ascii_uppercase().contains("NAME")
            && trimmed.to_ascii_uppercase().contains("VERSION")
        {
            continue;
        }

        let (is_default, rest) = if let Some(after_star) = trimmed.strip_prefix('*') {
            (true, after_star.trim())
        } else {
            (false, trimmed)
        };

        let cols: Vec<&str> = rest.split_whitespace().collect();
        if cols.len() < 3 {
            continue;
        }
        let Ok(version) = cols[cols.len() - 1].parse::<u8>() else {
            continue;
        };
        let state = cols[cols.len() - 2].to_owned();
        let name = cols[..cols.len() - 2].join(" ");
        if !name.is_empty() {
            distros.push(WslDistroInfo {
                name,
                is_default,
                state,
                wsl_version: version,
            });
        }
    }

    distros
}

/// Decodes raw bytes from `wsl.exe` (which emits UTF-16LE on Windows) into UTF-8 text.
#[must_use]
pub fn decode_wsl_output(bytes: &[u8]) -> String {
    let looks_utf16le = bytes.len() >= 2
        && bytes.len().is_multiple_of(2)
        && bytes
            .iter()
            .skip(1)
            .step_by(2)
            .take(16)
            .filter(|&&b| b == 0)
            .count()
            >= 4;

    if looks_utf16le {
        let words: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&chunk| u16::from_le_bytes(chunk))
            .collect();
        String::from_utf16_lossy(&words)
    } else {
        String::from_utf8_lossy(bytes).into_owned()
    }
}

/// Queries the host for installed WSL 2 distributions via `wsl.exe --list --verbose`.
pub fn detect_wsl_distros() -> Result<Vec<WslDistroInfo>, SandboxError> {
    #[cfg(windows)]
    {
        let output = std::process::Command::new("wsl.exe")
            .args(["--list", "--verbose"])
            .output()
            .map_err(|err| SandboxError::Isolation(format!("failed to invoke wsl.exe: {err}")))?;
        if !output.status.success() {
            let stderr = decode_wsl_output(&output.stderr);
            return Err(SandboxError::Isolation(format!(
                "wsl.exe --list --verbose exited with {:?}: {}",
                output.status.code(),
                stderr.trim()
            )));
        }
        let decoded = decode_wsl_output(&output.stdout);
        Ok(parse_wsl_list_output(&decoded))
    }
    #[cfg(not(windows))]
    {
        Ok(Vec::new())
    }
}

/// Configuration for bridging sandboxed commands into a WSL 2 distribution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WslCommandBridge {
    pub distro: Option<String>,
    pub user: Option<String>,
    pub shell: String,
    pub forward_env_keys: Vec<String>,
}

impl Default for WslCommandBridge {
    fn default() -> Self {
        Self {
            distro: None,
            user: None,
            shell: "bash".to_owned(),
            forward_env_keys: Vec::new(),
        }
    }
}

impl WslCommandBridge {
    #[must_use]
    pub fn for_distro(distro: impl Into<String>) -> Self {
        Self {
            distro: Some(distro.into()),
            ..Self::default()
        }
    }

    /// Wraps a command + Windows working directory into a bridged `wsl.exe` `CommandRequest`.
    pub fn wrap_command(
        &self,
        command: &str,
        windows_cwd: &Path,
        extra_env: &HashMap<String, String>,
    ) -> Result<CommandRequest, SandboxError> {
        let wsl_cwd = windows_to_wsl_path(&windows_cwd.to_string_lossy())?;
        let mut args = Vec::new();

        if let Some(ref distro) = self.distro {
            args.push("-d".to_owned());
            args.push(distro.clone());
        }
        if let Some(ref user) = self.user {
            args.push("-u".to_owned());
            args.push(user.clone());
        }
        args.push("--cd".to_owned());
        args.push(wsl_cwd);
        args.push("--".to_owned());
        args.push(self.shell.clone());
        args.push("-lc".to_owned());
        args.push(command.to_owned());

        let mut req = CommandRequest::exec("wsl.exe", args);
        req.cwd = Some(windows_cwd.to_path_buf());
        req.env = extra_env.clone();

        // Populate WSLENV so Windows forwards explicitly permitted environment variables into WSL 2.
        let mut wslenv_entries: Vec<String> = self.forward_env_keys.clone();
        for key in extra_env.keys() {
            if !wslenv_entries.iter().any(|k| k.eq_ignore_ascii_case(key)) {
                wslenv_entries.push(key.clone());
            }
        }
        if !wslenv_entries.is_empty() {
            req.env
                .insert("WSLENV".to_owned(), wslenv_entries.join(":"));
        }

        Ok(req)
    }
}
