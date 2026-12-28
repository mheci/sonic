//! Universal MCP App-Driving Hub + Media Forensics, Reverse Image/Video Lookup,
//! and Primary-Source Attribution Research Engine for Sonic.
//!
//! Capabilities exposed to the local LLM inside `sandbox_tools`:
//! - **Universal MCP App Driving**: auto-discovers MCP servers across `~/.sonic/config.toml`,
//!   `~/.sonic/mcp.json`, `<workspace>/.sonic/mcp.json`, `<workspace>/.mcp.json`,
//!   `~/.gemini/antigravity/mcp_config.json`, `~/.cursor/mcp.json`, `~/.claude.json`,
//!   Claude Desktop config, and live BrowserOS MCP (`browseros-neo`), maintaining a pooled
//!   `McpClient` connection cache for `mcp_list_servers`, `mcp_list_tools`, `mcp_call_tool`,
//!   `mcp_list_resources`, and `mcp_read_resource`.
//! - **Forensic Media & Metadata Inspection (`media_inspect_metadata`)**: zero-dependency binary
//!   JPEG (SOF/EXIF/GPS/XMP/IPTC/COM), PNG (`IHDR`/`tEXt`/`iTXt`/`eXIf`/SD/ComfyUI/C2PA), WebP,
//!   and MP4/MOV atom parser + `ffprobe` deep stream/chapter metadata + SHA-256 + 64-bit dHash.
//! - **Video Keyframe & Subtitle Extraction (`video_extract_frames`)**: `ffmpeg`/`ffprobe` keyframe
//!   extraction to `~/.sonic/tmp/research_frames/` + embedded subtitle extraction.
//! - **Reverse Image / Video Frame Search (`reverse_image_search`)**: combines local forensics,
//!   live BrowserOS MCP Playwright visual search (Yandex Images, TinEye, SauceNAO, Google Lens
//!   with strict CAPTCHA/bot-gate bailout — never bypassing CAPTCHAs), direct `api.trace.moe`
//!   video/anime frame matching, Wikimedia Commons & web cross-checking, and local copy staging
//!   for crisp GPU timeline rendering.
//! - **Web Page Metadata & Wayback Forensics (`web_fetch_metadata`)**: extracts canonical URL,
//!   OpenGraph, Twitter Cards, JSON-LD (`schema.org`), embedded `<img>`/`<video>` URLs, Wayback
//!   Machine archive snapshots, and clean readable text.
//! - **Authoritative Content Identification (`content_identify`)**: parallel fan-out to Wikipedia,
//!   Wikidata, Crossref, arXiv, OpenAlex, MusicBrainz, AniList, GitHub, and ranked web search.
//! - **Timeline Media Copy Helper (`download_media_copy`)**: downloads/copies verified images into
//!   `~/.sonic/tmp/timeline_media/` so Sonic Desktop renders them directly in the chat timeline.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sonic_agent::{
    McpClient, McpServerConfig, McpToolApprovalPolicy, McpTransportConfig, detect_browsers,
    enrich_browseros_mcp_live, invoke_browseros_mcp_run,
};
use tokio::sync::Mutex;

use crate::inbox::{ThreadNetworkPolicy, ThreadSandboxPolicy};
use crate::opencode_parity::{McpServerConfig as DesktopMcpServerConfig, run_sandboxed_web_search};
use crate::sandbox_tools::{
    ParsedToolCall, ToolExecutionContext, ToolExecutionOutcome, check_network_host_allowed,
    check_path_allowed,
};

/// Converts Sonic Desktop's saved `Settings -> MCP` entries into runtime `sonic_agent::McpServerConfig`.
#[must_use]
pub fn convert_desktop_mcp_configs(desktop: &[DesktopMcpServerConfig]) -> Vec<McpServerConfig> {
    desktop
        .iter()
        .filter_map(|d| {
            let ep = d.endpoint_or_cmd.trim();
            if d.name.trim().is_empty() || ep.is_empty() {
                return None;
            }
            let transport = if d.transport.eq_ignore_ascii_case("stdio") {
                McpTransportConfig::Stdio {
                    command: ep.to_owned(),
                    args: d.args.clone(),
                    env: HashMap::new(),
                    cwd: None,
                }
            } else {
                McpTransportConfig::StreamableHttp {
                    url: ep.to_owned(),
                    headers: HashMap::new(),
                }
            };
            Some(McpServerConfig {
                name: d.name.trim().to_owned(),
                transport,
                enabled: d.enabled,
                default_tool_policy: McpToolApprovalPolicy::Inherit,
                tool_policies: HashMap::new(),
            })
        })
        .collect()
}

/// Pooled live MCP client connections shared across turns inside `DaemonBridge`.
#[derive(Default)]
pub struct McpSessionPool {
    clients: Mutex<HashMap<String, Arc<McpClient>>>,
}

impl std::fmt::Debug for McpSessionPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpSessionPool").finish()
    }
}

impl McpSessionPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a connected `McpClient` for `cfg`, connecting and initializing on first use.
    pub async fn get_or_connect(&self, cfg: &McpServerConfig) -> Result<Arc<McpClient>, String> {
        let key = format!("{}::{:?}", cfg.name, cfg.transport);
        {
            let guard = self.clients.lock().await;
            if let Some(existing) = guard.get(&key)
                && matches!(
                    existing.health().await,
                    sonic_agent::McpServerHealth::Healthy
                )
            {
                return Ok(Arc::clone(existing));
            }
        }
        let client = Arc::new(McpClient::new(cfg.clone()));
        client
            .connect_and_initialize()
            .await
            .map_err(|e| format!("Failed to connect to MCP server `{}`: {e}", cfg.name))?;
        let mut guard = self.clients.lock().await;
        guard.insert(key, Arc::clone(&client));
        Ok(client)
    }

    /// Evicts a broken connection so the next call reconnects cleanly.
    pub async fn invalidate(&self, cfg: &McpServerConfig) {
        let key = format!("{}::{:?}", cfg.name, cfg.transport);
        let removed = self.clients.lock().await.remove(&key);
        if let Some(c) = removed {
            c.disconnect().await;
        }
    }
}

/// Discovered MCP server record with origin source for display & prompt context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredMcpServer {
    pub config: McpServerConfig,
    pub source: String,
}

/// Merges Sonic's configured `mcp_servers` with external MCP client configs on the host
/// (`~/.sonic/mcp.json`, `<workspace>/.sonic/mcp.json`, `<workspace>/.mcp.json`,
/// `~/.gemini/antigravity/mcp_config.json`, `~/.cursor/mcp.json`, `~/.claude.json`,
/// Claude Desktop config, and detected BrowserOS MCP).
#[must_use]
pub fn discover_all_mcp_servers(
    configured: &[McpServerConfig],
    workspace_root: &Path,
    browseros_url: Option<&str>,
    browseros_enabled: bool,
) -> Vec<DiscoveredMcpServer> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // 1. Sonic's explicit user configuration always takes highest precedence.
    for srv in configured {
        let key = srv.name.to_ascii_lowercase();
        if seen.insert(key) {
            out.push(DiscoveredMcpServer {
                config: srv.clone(),
                source: "sonic-config".to_owned(),
            });
        }
    }

    // 2. Live/detected BrowserOS MCP (`browseros-neo`).
    if browseros_enabled {
        let url = browseros_url
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| {
                let det = detect_browsers();
                det.browseros_mcp
                    .filter(|b| b.installed || b.running)
                    .map(|b| b.mcp_url)
            });
        if let Some(url) = url
            && seen.insert("browseros-neo".to_owned())
        {
            out.push(DiscoveredMcpServer {
                config: McpServerConfig {
                    name: "browseros-neo".to_owned(),
                    transport: McpTransportConfig::StreamableHttp {
                        url,
                        headers: HashMap::new(),
                    },
                    enabled: true,
                    default_tool_policy: McpToolApprovalPolicy::Inherit,
                    tool_policies: HashMap::new(),
                },
                source: "browseros-auto".to_owned(),
            });
        }
    }

    // 3. Workspace and user-level external MCP JSON registries.
    let mut candidates: Vec<(PathBuf, &'static str)> = Vec::new();
    if !workspace_root.as_os_str().is_empty() && workspace_root != Path::new(".") {
        candidates.push((
            workspace_root.join(".sonic").join("mcp.json"),
            "workspace-.sonic",
        ));
        candidates.push((workspace_root.join(".mcp.json"), "workspace-.mcp"));
    }
    if let Some(home) = dirs::home_dir() {
        candidates.push((home.join(".sonic").join("mcp.json"), "user-.sonic"));
        candidates.push((
            home.join(".gemini")
                .join("antigravity")
                .join("mcp_config.json"),
            "antigravity",
        ));
        candidates.push((home.join(".cursor").join("mcp.json"), "cursor"));
        candidates.push((home.join(".claude.json"), "claude-code"));
    }
    if let Some(cfg_dir) = dirs::config_dir() {
        candidates.push((
            cfg_dir.join("Claude").join("claude_desktop_config.json"),
            "claude-desktop",
        ));
    }

    for (path, label) in candidates {
        if !path.is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        for srv in parse_mcp_json_servers(&raw) {
            let key = srv.name.to_ascii_lowercase();
            if seen.insert(key) {
                out.push(DiscoveredMcpServer {
                    config: srv,
                    source: label.to_owned(),
                });
            }
        }
    }

    out
}

/// Parses standard `mcpServers` / `servers` JSON objects (Antigravity, Claude, Cursor, `.mcp.json`).
#[must_use]
pub fn parse_mcp_json_servers(raw: &str) -> Vec<McpServerConfig> {
    let Ok(root) = serde_json::from_str::<Value>(raw) else {
        return Vec::new();
    };
    let map = root
        .get("mcpServers")
        .or_else(|| root.get("servers"))
        .and_then(Value::as_object);
    let Some(map) = map else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (name, val) in map {
        let Some(obj) = val.as_object() else {
            continue;
        };
        let disabled = obj
            .get("disabled")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let enabled = obj
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(!disabled);

        let transport = if let Some(url) = obj
            .get("url")
            .or_else(|| obj.get("serverUrl"))
            .or_else(|| obj.get("httpUrl"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let headers = obj
                .get("headers")
                .and_then(Value::as_object)
                .map(|hm| {
                    hm.iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
                        .collect()
                })
                .unwrap_or_default();
            McpTransportConfig::StreamableHttp {
                url: url.to_owned(),
                headers,
            }
        } else if let Some(command) = obj
            .get("command")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let args = obj
                .get("args")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let env = obj
                .get("env")
                .and_then(Value::as_object)
                .map(|em| {
                    em.iter()
                        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
                        .collect()
                })
                .unwrap_or_default();
            let cwd = obj.get("cwd").and_then(Value::as_str).map(PathBuf::from);
            McpTransportConfig::Stdio {
                command: command.to_owned(),
                args,
                env,
                cwd,
            }
        } else {
            continue;
        };

        out.push(McpServerConfig {
            name: name.clone(),
            transport,
            enabled,
            default_tool_policy: McpToolApprovalPolicy::Inherit,
            tool_policies: HashMap::new(),
        });
    }
    out
}

/// Formats compact one-line summaries of discovered MCP servers for system prompt injection.
#[must_use]
pub fn summarize_mcp_servers_for_prompt(servers: &[DiscoveredMcpServer]) -> Vec<String> {
    servers
        .iter()
        .filter(|s| s.config.enabled)
        .map(|s| {
            let endpoint = match &s.config.transport {
                McpTransportConfig::StreamableHttp { url, .. } => format!("http:{url}"),
                McpTransportConfig::Stdio { command, args, .. } => {
                    if args.is_empty() {
                        format!("stdio:{command}")
                    } else {
                        format!("stdio:{command} {}", args.join(" "))
                    }
                }
            };
            format!("{} [{}] ({})", s.config.name, s.source, endpoint)
        })
        .collect()
}

/// Detects whether a user prompt is asking for reverse lookup, source attribution,
/// media/metadata forensics, content identification, or driving external apps via MCP.
#[must_use]
pub fn detect_research_or_identification_intent(prompt: &str, has_media: bool) -> bool {
    if has_media {
        return true;
    }
    let lower = prompt.to_ascii_lowercase();
    const TRIGGERS: &[&str] = &[
        "reverse image",
        "reverse search",
        "reverse lookup",
        "find the source",
        "find source",
        "what is the source",
        "where is this from",
        "where did this come from",
        "who made this",
        "who drew",
        "who painted",
        "identify this",
        "identify the",
        "what anime",
        "what movie",
        "what show",
        "what song",
        "what game",
        "what artwork",
        "artist name",
        "original source",
        "original image",
        "original video",
        "metadata",
        "exif",
        "provenance",
        "c2pa",
        "fact check",
        "verify source",
        "cite sources",
        "lookup",
        "mcp",
        "drive ",
        "browseros",
        "sauce",
        "tineye",
        "google lens",
        "yandex",
        "similar image",
        "similar photo",
        "similar art",
        "similar style",
        "images like",
        "pictures like",
        "photos like",
        "art like",
        "show me image",
        "show me photo",
        "show me picture",
        "show image",
        "find image",
        "find photo",
        "find picture",
        "search image",
        "visual reference",
        "moodboard",
        "look up this image",
        "look up the image",
        "lookup this image",
    ];
    if TRIGGERS.iter().any(|k| lower.contains(k)) {
        return true;
    }
    !extract_media_paths_from_text(prompt).is_empty()
}

/// Detects when the user specifically wants Sonic to find/show visual images or images
/// similar in style/content directly inside the chat timeline.
#[must_use]
pub fn detect_similar_images_intent(prompt: &str, has_media: bool) -> bool {
    let lower = prompt.to_ascii_lowercase();
    const DIRECT_TRIGGERS: &[&str] = &[
        "similar image",
        "similar photo",
        "similar picture",
        "similar art",
        "similar style",
        "images similar",
        "photos similar",
        "pictures similar",
        "art similar",
        "images of a similar",
        "images in a similar",
        "images like this",
        "images like the",
        "pictures like this",
        "photos like this",
        "more like this",
        "show me similar",
        "show similar",
        "find similar",
        "show me image",
        "show me photo",
        "show me picture",
        "show images",
        "show some images",
        "find images of",
        "search for images",
        "search images",
        "visual reference",
        "moodboard",
    ];
    if DIRECT_TRIGGERS.iter().any(|k| lower.contains(k)) {
        return true;
    }
    has_media
        && (lower.contains("similar")
            || lower.contains("same style")
            || lower.contains("like this")
            || lower.contains("like it")
            || lower.contains("same vibe")
            || lower.contains("same aesthetic"))
}

/// Extracts local image/video/audio file paths explicitly referenced in user prompt text
/// (e.g. `"D:\images\f175004920.jpg"` or `/home/user/clip.mp4`).
#[must_use]
pub fn extract_media_paths_from_text(text: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let re = Regex::new(
        r#"(?i)(?:"([A-Za-z]:\\[^"\r\n]+?\.(?:png|jpe?g|webp|gif|bmp|tiff?|avif|heic|mp4|mov|mkv|webm|avi|m4v|wav|mp3|flac|m4a|ogg))"|([A-Za-z]:\\[^\s"'<>|]+?\.(?:png|jpe?g|webp|gif|bmp|tiff?|avif|heic|mp4|mov|mkv|webm|avi|m4v|wav|mp3|flac|m4a|ogg))|"(/[^"\r\n]+?\.(?:png|jpe?g|webp|gif|bmp|tiff?|avif|heic|mp4|mov|mkv|webm|avi|m4v|wav|mp3|flac|m4a|ogg))"|(/[^\s"'<>|]+?\.(?:png|jpe?g|webp|gif|bmp|tiff?|avif|heic|mp4|mov|mkv|webm|avi|m4v|wav|mp3|flac|m4a|ogg)))"#,
    );
    let Ok(re) = re else {
        return out;
    };
    for caps in re.captures_iter(text) {
        let raw = caps
            .get(1)
            .or_else(|| caps.get(2))
            .or_else(|| caps.get(3))
            .or_else(|| caps.get(4))
            .map(|m| m.as_str().trim());
        let Some(raw) = raw else { continue };
        let clean = raw.trim_end_matches(&['.', ',', ';', ')', ']', '!'][..]);
        let path = PathBuf::from(clean);
        let key = clean.to_ascii_lowercase();
        if path.is_file() && seen.insert(key) {
            out.push(path);
        }
    }
    out
}

/// Parsed inline image reference extracted from an assistant Markdown reply (`![alt](target)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkdownImageEmbed {
    pub alt: String,
    pub path: PathBuf,
    pub source_url: Option<String>,
}

/// Sidecar metadata stored next to downloaded/staged timeline images (`<file>.meta.json`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineMediaSidecar {
    pub title: Option<String>,
    pub source_url: Option<String>,
    pub image_url: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub format: Option<String>,
    pub sha256_short: Option<String>,
}

/// Quick synchronous metadata summary used by the timeline gallery and built-in Image Viewer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QuickImageInfo {
    pub filename: String,
    pub format: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub size_bytes: u64,
    pub sha256_short: Option<String>,
    pub source_url: Option<String>,
    pub image_url: Option<String>,
}

fn sidecar_path_for(img_path: &Path) -> PathBuf {
    let mut os = img_path.as_os_str().to_os_string();
    os.push(".meta.json");
    PathBuf::from(os)
}

/// Reads optional `.meta.json` sidecar next to a staged timeline image.
#[must_use]
pub fn read_timeline_media_sidecar(img_path: &Path) -> Option<TimelineMediaSidecar> {
    let raw = std::fs::read_to_string(sidecar_path_for(img_path)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Writes optional `.meta.json` sidecar next to a staged timeline image.
pub fn write_timeline_media_sidecar(img_path: &Path, meta: &TimelineMediaSidecar) {
    if let Ok(json) = serde_json::to_string_pretty(meta) {
        let _ = std::fs::write(sidecar_path_for(img_path), json);
    }
}

/// Synchronously inspects image dimensions, format, file size, SHA-256 prefix, and sidecar source URL
/// for fast display inside Sonic's built-in Image Viewer inspector.
#[must_use]
pub fn inspect_image_quick_info(path: &Path) -> QuickImageInfo {
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("image")
        .to_owned();
    let size_bytes = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let sidecar = read_timeline_media_sidecar(path);
    let mut format = sidecar
        .as_ref()
        .and_then(|s| s.format.clone())
        .unwrap_or_default();
    let mut width = sidecar.as_ref().and_then(|s| s.width);
    let mut height = sidecar.as_ref().and_then(|s| s.height);
    let mut sha256_short = sidecar.as_ref().and_then(|s| s.sha256_short.clone());

    if (width.is_none() || height.is_none() || format.is_empty() || sha256_short.is_none())
        && size_bytes <= 32 * 1024 * 1024
        && let Ok(bytes) = std::fs::read(path)
    {
        if format.is_empty() {
            format = detect_magic_format(&bytes, path);
        }
        if sha256_short.is_none() {
            sha256_short = Some(sha256_hex(&bytes)[..16].to_owned());
        }
        if width.is_none() || height.is_none() {
            let mut rep = ForensicMediaReport {
                path: path.display().to_string(),
                size_bytes,
                format: format.clone(),
                ..ForensicMediaReport::default()
            };
            match format.as_str() {
                "JPEG" => parse_jpeg_metadata(&bytes, &mut rep),
                "PNG" => parse_png_metadata(&bytes, &mut rep),
                "WebP" => parse_webp_metadata(&bytes, &mut rep),
                "GIF" if bytes.len() >= 10 => {
                    rep.width = Some(u32::from(u16::from_le_bytes([bytes[6], bytes[7]])));
                    rep.height = Some(u32::from(u16::from_le_bytes([bytes[8], bytes[9]])));
                }
                _ => {}
            }
            if width.is_none() {
                width = rep.width;
            }
            if height.is_none() {
                height = rep.height;
            }
        }
    }

    QuickImageInfo {
        filename,
        format: if format.is_empty() {
            "Image".to_owned()
        } else {
            format
        },
        width,
        height,
        size_bytes,
        sha256_short,
        source_url: sidecar.as_ref().and_then(|s| s.source_url.clone()),
        image_url: sidecar.as_ref().and_then(|s| s.image_url.clone()),
    }
}

/// Extracts existing local image paths referenced by `![alt](target)` inside Markdown text
/// (supporting Windows paths, POSIX paths, and `file:///` URIs) for native GPU timeline display.
#[must_use]
pub fn extract_markdown_image_embeds(markdown: &str) -> Vec<MarkdownImageEmbed> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let Ok(re) = Regex::new(r#"!\[([^\]]*)\]\(([^)\r\n]+)\)"#) else {
        return out;
    };
    for caps in re.captures_iter(markdown) {
        let alt = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
        let target = caps
            .get(2)
            .map(|m| {
                m.as_str()
                    .trim()
                    .trim_matches('<')
                    .trim_matches('>')
                    .trim_matches('"')
            })
            .unwrap_or("");
        if target.is_empty() || target.starts_with("http://") || target.starts_with("https://") {
            continue;
        }
        let resolved = if let Some(rest) = target.strip_prefix("file:///") {
            let decoded = percent_decode(rest);
            #[cfg(windows)]
            {
                PathBuf::from(decoded.replace('/', "\\"))
            }
            #[cfg(not(windows))]
            {
                PathBuf::from(format!("/{decoded}"))
            }
        } else {
            PathBuf::from(target)
        };
        if resolved.is_file() {
            let key = resolved.to_string_lossy().to_ascii_lowercase();
            if seen.insert(key) {
                let sidecar = read_timeline_media_sidecar(&resolved);
                let source_url = sidecar.as_ref().and_then(|s| s.source_url.clone());
                let resolved_alt = if !alt.is_empty() {
                    alt.to_owned()
                } else if let Some(t) = sidecar.and_then(|s| s.title)
                    && !t.trim().is_empty()
                {
                    t
                } else {
                    resolved
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("image")
                        .to_owned()
                };
                out.push(MarkdownImageEmbed {
                    alt: resolved_alt,
                    path: resolved,
                    source_url,
                });
            }
        }
    }
    out
}

/// Strips local-file `![alt](<path>)` embeds from Markdown prose when Sonic renders them as
/// dedicated full-color GPU image cards below the text, avoiding broken placeholder icons.
#[must_use]
pub fn strip_local_markdown_image_embeds(markdown: &str) -> String {
    let Ok(re) = Regex::new(r#"!\[[^\]]*\]\(([^)\r\n]+)\)"#) else {
        return markdown.to_owned();
    };
    let mut lines = Vec::new();
    for line in markdown.lines() {
        let mut modified = line.to_owned();
        for caps in re.captures_iter(line) {
            let full = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            let target = caps
                .get(1)
                .map(|m| {
                    m.as_str()
                        .trim()
                        .trim_matches('<')
                        .trim_matches('>')
                        .trim_matches('"')
                })
                .unwrap_or("");
            if !target.starts_with("http://") && !target.starts_with("https://") {
                let p = if let Some(rest) = target.strip_prefix("file:///") {
                    #[cfg(windows)]
                    {
                        PathBuf::from(percent_decode(rest).replace('/', "\\"))
                    }
                    #[cfg(not(windows))]
                    {
                        PathBuf::from(format!("/{}", percent_decode(rest)))
                    }
                } else {
                    PathBuf::from(target)
                };
                if p.is_file() {
                    modified = modified.replace(full, "");
                }
            }
        }
        let trimmed = modified.trim();
        if trimmed == "*" || trimmed == "-" || trimmed.ends_with("**Image Copy:**") {
            continue;
        }
        lines.push(modified);
    }
    lines.join("\n").trim().to_owned()
}

/// Extracts clickable HTTP/HTTPS links (`[label](https://...)` or bare `https://...`) from Markdown.
#[must_use]
pub fn extract_markdown_http_links(markdown: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    if let Ok(re_md) = Regex::new(r#"\[([^\]]+)\]\((https?://[^\s)\r\n]+)\)"#) {
        for caps in re_md.captures_iter(markdown) {
            let label = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
            let url = caps
                .get(2)
                .map(|m| m.as_str().trim_end_matches(&['.', ',', ';'][..]))
                .unwrap_or("");
            if !url.is_empty() && seen.insert(url.to_owned()) {
                let title = if label.is_empty() { url } else { label };
                out.push((title.to_owned(), url.to_owned()));
            }
        }
    }
    if let Ok(re_bare) = Regex::new(r#"https?://[^\s<>()\[\]"\r\n]+"#) {
        for m in re_bare.find_iter(markdown) {
            let url = m
                .as_str()
                .trim_end_matches(&['.', ',', ';', ')', ']', '!'][..]);
            if !url.is_empty() && seen.insert(url.to_owned()) {
                let label = url::Url::parse(url)
                    .ok()
                    .and_then(|u| u.host_str().map(ToOwned::to_owned))
                    .unwrap_or_else(|| url.to_owned());
                out.push((label, url.to_owned()));
            }
        }
    }
    out.truncate(12);
    out
}

// ============================================================================
// Tool Dispatch Entry Point
// ============================================================================

/// Returns true if `name` is handled by `mcp_research`.
#[must_use]
pub fn is_mcp_or_research_tool(name: &str) -> bool {
    matches!(
        name,
        "mcp_list_servers"
            | "mcp_list_tools"
            | "mcp_call_tool"
            | "mcp_list_resources"
            | "mcp_read_resource"
            | "media_inspect_metadata"
            | "video_extract_frames"
            | "reverse_image_search"
            | "find_similar_images"
            | "search_images"
            | "web_fetch_metadata"
            | "content_identify"
            | "download_media_copy"
    )
}

/// Dispatches any MCP app-driving or media/source research tool.
pub async fn execute_mcp_or_research_tool(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    http: &reqwest::Client,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    match call.name.as_str() {
        "mcp_list_servers" => exec_mcp_list_servers(workspace_root, ctx, t0),
        "mcp_list_tools" => exec_mcp_list_tools(call, policy, workspace_root, ctx, t0).await,
        "mcp_call_tool" => exec_mcp_call_tool(call, policy, workspace_root, ctx, t0).await,
        "mcp_list_resources" => {
            exec_mcp_list_resources(call, policy, workspace_root, ctx, t0).await
        }
        "mcp_read_resource" => exec_mcp_read_resource(call, policy, workspace_root, ctx, t0).await,
        "media_inspect_metadata" => {
            exec_media_inspect_metadata(call, policy, workspace_root, ctx, t0).await
        }
        "video_extract_frames" => exec_video_extract_frames(call, policy, workspace_root, ctx, t0),
        "reverse_image_search" => {
            exec_reverse_image_search(call, policy, workspace_root, http, ctx, t0).await
        }
        "find_similar_images" | "search_images" => {
            exec_find_similar_images(call, policy, workspace_root, http, ctx, t0).await
        }
        "web_fetch_metadata" => exec_web_fetch_metadata(call, policy, http, t0).await,
        "content_identify" => exec_content_identify(call, policy, http, t0).await,
        "download_media_copy" => {
            exec_download_media_copy(call, policy, workspace_root, http, ctx, t0).await
        }
        _ => ToolExecutionOutcome {
            tool_name: call.name.clone(),
            target: call.name.clone(),
            allowed: false,
            exit_ok: false,
            output: format!("Unknown MCP/research tool `{}`.", call.name),
            duration_ms: t0.elapsed().as_millis() as u64,
        },
    }
}

// ============================================================================
// Part A: Universal MCP App-Driving Tools
// ============================================================================

fn resolve_discovered_servers(
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
) -> Vec<DiscoveredMcpServer> {
    discover_all_mcp_servers(
        &ctx.mcp_servers,
        workspace_root,
        ctx.browseros_mcp_url.as_deref(),
        ctx.browseros_mcp_enabled,
    )
}

fn find_server_by_name<'a>(
    servers: &'a [DiscoveredMcpServer],
    name: &str,
) -> Option<&'a DiscoveredMcpServer> {
    let needle = name.trim().to_ascii_lowercase();
    servers
        .iter()
        .find(|s| s.config.name.to_ascii_lowercase() == needle)
        .or_else(|| {
            servers
                .iter()
                .find(|s| s.config.name.to_ascii_lowercase().contains(&needle))
        })
}

fn check_mcp_transport_network_policy(
    cfg: &McpServerConfig,
    policy: &ThreadSandboxPolicy,
) -> Result<(), String> {
    if let McpTransportConfig::StreamableHttp { url, .. } = &cfg.transport
        && let Ok(parsed) = url::Url::parse(url)
        && let Some(host) = parsed.host_str()
    {
        check_network_host_allowed(host, policy)?;
    }
    Ok(())
}

fn exec_mcp_list_servers(
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let servers = resolve_discovered_servers(workspace_root, ctx);
    if servers.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "mcp_list_servers".to_owned(),
            target: "mcp".to_owned(),
            allowed: true,
            exit_ok: true,
            output: "No MCP servers configured or auto-discovered yet. Add servers in Settings -> MCP, `.sonic/mcp.json`, or `~/.sonic/mcp.json`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }
    let mut lines = vec![format!(
        "Discovered {} MCP server(s) ready to drive:",
        servers.len()
    )];
    for s in &servers {
        let transport = match &s.config.transport {
            McpTransportConfig::StreamableHttp { url, .. } => format!("http -> {url}"),
            McpTransportConfig::Stdio { command, args, .. } => {
                format!("stdio -> {command} {}", args.join(" "))
            }
        };
        lines.push(format!(
            "- {} [source: {}, enabled: {}]: {}",
            s.config.name, s.source, s.config.enabled, transport
        ));
    }
    ToolExecutionOutcome {
        tool_name: "mcp_list_servers".to_owned(),
        target: format!("{} servers", servers.len()),
        allowed: true,
        exit_ok: true,
        output: lines.join("\n"),
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

async fn exec_mcp_list_tools(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let servers = resolve_discovered_servers(workspace_root, ctx);
    let requested = call
        .arguments
        .get("server")
        .or_else(|| call.arguments.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let targets: Vec<&DiscoveredMcpServer> = if let Some(name) = requested {
        match find_server_by_name(&servers, name) {
            Some(s) => vec![s],
            None => {
                let avail: Vec<&str> = servers.iter().map(|s| s.config.name.as_str()).collect();
                return ToolExecutionOutcome {
                    tool_name: "mcp_list_tools".to_owned(),
                    target: name.to_owned(),
                    allowed: true,
                    exit_ok: false,
                    output: format!(
                        "MCP server `{name}` not found. Available: {}",
                        if avail.is_empty() {
                            "(none)".to_owned()
                        } else {
                            avail.join(", ")
                        }
                    ),
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }
        }
    } else {
        servers.iter().filter(|s| s.config.enabled).collect()
    };

    if targets.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "mcp_list_tools".to_owned(),
            target: "all".to_owned(),
            allowed: true,
            exit_ok: false,
            output: "No enabled MCP servers available.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mut sections = Vec::new();
    let mut any_ok = false;
    for srv in targets {
        if !srv.config.enabled {
            sections.push(format!("## {} (disabled)", srv.config.name));
            continue;
        }
        if let Err(denied) = check_mcp_transport_network_policy(&srv.config, policy) {
            sections.push(format!("## {}: {denied}", srv.config.name));
            continue;
        }
        match tokio::time::timeout(
            Duration::from_secs(15),
            ctx.mcp_pool.get_or_connect(&srv.config),
        )
        .await
        {
            Ok(Ok(client)) => {
                match tokio::time::timeout(Duration::from_secs(15), client.list_tools()).await {
                    Ok(Ok(tools)) => {
                        any_ok = true;
                        let mut block = format!(
                            "## {} ({} tool(s), source: {})",
                            srv.config.name,
                            tools.len(),
                            srv.source
                        );
                        for tool in tools.iter().take(40) {
                            let desc = tool
                                .description
                                .as_deref()
                                .unwrap_or("")
                                .lines()
                                .next()
                                .unwrap_or("")
                                .chars()
                                .take(180)
                                .collect::<String>();
                            let schema_keys = tool
                                .input_schema
                                .get("properties")
                                .and_then(Value::as_object)
                                .map(|o| o.keys().cloned().collect::<Vec<_>>().join(", "))
                                .unwrap_or_default();
                            block.push_str(&format!(
                                "\n- `{}` (args: [{}]) — {}",
                                tool.name, schema_keys, desc
                            ));
                        }
                        sections.push(block);
                    }
                    Ok(Err(e)) => {
                        ctx.mcp_pool.invalidate(&srv.config).await;
                        sections.push(format!("## {}: tools/list failed: {e}", srv.config.name));
                    }
                    Err(_) => {
                        ctx.mcp_pool.invalidate(&srv.config).await;
                        sections.push(format!("## {}: tools/list timed out", srv.config.name));
                    }
                }
            }
            Ok(Err(e)) => sections.push(format!("## {}: {e}", srv.config.name)),
            Err(_) => sections.push(format!("## {}: connection timed out", srv.config.name)),
        }
    }

    ToolExecutionOutcome {
        tool_name: "mcp_list_tools".to_owned(),
        target: requested.unwrap_or("all").to_owned(),
        allowed: true,
        exit_ok: any_ok,
        output: sections.join("\n\n"),
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

async fn exec_mcp_call_tool(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let server_name = call
        .arguments
        .get("server")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let tool_name = call
        .arguments
        .get("tool")
        .or_else(|| call.arguments.get("name"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let args = call
        .arguments
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let target = format!("{server_name}:{tool_name}");

    if server_name.is_empty() || tool_name.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "mcp_call_tool".to_owned(),
            target,
            allowed: false,
            exit_ok: false,
            output: "Missing `server` or `tool` argument for `mcp_call_tool`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let servers = resolve_discovered_servers(workspace_root, ctx);
    let Some(srv) = find_server_by_name(&servers, server_name) else {
        let avail: Vec<&str> = servers.iter().map(|s| s.config.name.as_str()).collect();
        return ToolExecutionOutcome {
            tool_name: "mcp_call_tool".to_owned(),
            target,
            allowed: false,
            exit_ok: false,
            output: format!(
                "MCP server `{server_name}` not found. Available: {}",
                avail.join(", ")
            ),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    };

    if !srv.config.enabled {
        return ToolExecutionOutcome {
            tool_name: "mcp_call_tool".to_owned(),
            target,
            allowed: false,
            exit_ok: false,
            output: format!("MCP server `{}` is currently disabled.", srv.config.name),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    if let Err(denied) = check_mcp_transport_network_policy(&srv.config, policy) {
        return ToolExecutionOutcome {
            tool_name: "mcp_call_tool".to_owned(),
            target,
            allowed: false,
            exit_ok: false,
            output: denied,
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let client = match tokio::time::timeout(
        Duration::from_secs(20),
        ctx.mcp_pool.get_or_connect(&srv.config),
    )
    .await
    {
        Ok(Ok(c)) => c,
        Ok(Err(e)) => {
            return ToolExecutionOutcome {
                tool_name: "mcp_call_tool".to_owned(),
                target,
                allowed: true,
                exit_ok: false,
                output: e,
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
        Err(_) => {
            return ToolExecutionOutcome {
                tool_name: "mcp_call_tool".to_owned(),
                target,
                allowed: true,
                exit_ok: false,
                output: format!("Timed out connecting to MCP server `{}`.", srv.config.name),
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };

    match tokio::time::timeout(Duration::from_secs(60), client.call_tool(tool_name, args)).await {
        Ok(Ok(val)) => {
            let rendered = format_mcp_tool_result(&val);
            ToolExecutionOutcome {
                tool_name: "mcp_call_tool".to_owned(),
                target,
                allowed: true,
                exit_ok: !val.get("isError").and_then(Value::as_bool).unwrap_or(false),
                output: clip_output(&rendered, 14_000),
                duration_ms: t0.elapsed().as_millis() as u64,
            }
        }
        Ok(Err(e)) => {
            ctx.mcp_pool.invalidate(&srv.config).await;
            ToolExecutionOutcome {
                tool_name: "mcp_call_tool".to_owned(),
                target: target.clone(),
                allowed: true,
                exit_ok: false,
                output: format!("MCP tool `{target}` failed: {e}"),
                duration_ms: t0.elapsed().as_millis() as u64,
            }
        }
        Err(_) => {
            ctx.mcp_pool.invalidate(&srv.config).await;
            ToolExecutionOutcome {
                tool_name: "mcp_call_tool".to_owned(),
                target: target.clone(),
                allowed: true,
                exit_ok: false,
                output: format!("MCP tool `{target}` timed out after 60s."),
                duration_ms: t0.elapsed().as_millis() as u64,
            }
        }
    }
}

async fn exec_mcp_list_resources(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let server_name = call
        .arguments
        .get("server")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if server_name.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "mcp_list_resources".to_owned(),
            target: "<empty>".to_owned(),
            allowed: false,
            exit_ok: false,
            output: "Missing `server` argument for `mcp_list_resources`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }
    let servers = resolve_discovered_servers(workspace_root, ctx);
    let Some(srv) = find_server_by_name(&servers, server_name) else {
        return ToolExecutionOutcome {
            tool_name: "mcp_list_resources".to_owned(),
            target: server_name.to_owned(),
            allowed: false,
            exit_ok: false,
            output: format!("MCP server `{server_name}` not found."),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    };
    if let Err(denied) = check_mcp_transport_network_policy(&srv.config, policy) {
        return ToolExecutionOutcome {
            tool_name: "mcp_list_resources".to_owned(),
            target: server_name.to_owned(),
            allowed: false,
            exit_ok: false,
            output: denied,
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }
    match ctx.mcp_pool.get_or_connect(&srv.config).await {
        Ok(client) => match client.list_resources().await {
            Ok(resources) => {
                let mut lines = vec![format!(
                    "{} resource(s) on `{}`:",
                    resources.len(),
                    srv.config.name
                )];
                for r in resources.iter().take(40) {
                    lines.push(format!(
                        "- {} (`{}`{}) {}",
                        r.name,
                        r.uri,
                        r.mime_type
                            .as_deref()
                            .map(|m| format!(", {m}"))
                            .unwrap_or_default(),
                        r.description.as_deref().unwrap_or("")
                    ));
                }
                ToolExecutionOutcome {
                    tool_name: "mcp_list_resources".to_owned(),
                    target: srv.config.name.clone(),
                    allowed: true,
                    exit_ok: true,
                    output: lines.join("\n"),
                    duration_ms: t0.elapsed().as_millis() as u64,
                }
            }
            Err(e) => ToolExecutionOutcome {
                tool_name: "mcp_list_resources".to_owned(),
                target: srv.config.name.clone(),
                allowed: true,
                exit_ok: false,
                output: format!("resources/list failed: {e}"),
                duration_ms: t0.elapsed().as_millis() as u64,
            },
        },
        Err(e) => ToolExecutionOutcome {
            tool_name: "mcp_list_resources".to_owned(),
            target: srv.config.name.clone(),
            allowed: true,
            exit_ok: false,
            output: e,
            duration_ms: t0.elapsed().as_millis() as u64,
        },
    }
}

async fn exec_mcp_read_resource(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let server_name = call
        .arguments
        .get("server")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let uri = call
        .arguments
        .get("uri")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let target = format!("{server_name}:{uri}");
    if server_name.is_empty() || uri.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "mcp_read_resource".to_owned(),
            target,
            allowed: false,
            exit_ok: false,
            output: "Missing `server` or `uri` argument for `mcp_read_resource`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }
    let servers = resolve_discovered_servers(workspace_root, ctx);
    let Some(srv) = find_server_by_name(&servers, server_name) else {
        return ToolExecutionOutcome {
            tool_name: "mcp_read_resource".to_owned(),
            target,
            allowed: false,
            exit_ok: false,
            output: format!("MCP server `{server_name}` not found."),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    };
    if let Err(denied) = check_mcp_transport_network_policy(&srv.config, policy) {
        return ToolExecutionOutcome {
            tool_name: "mcp_read_resource".to_owned(),
            target,
            allowed: false,
            exit_ok: false,
            output: denied,
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }
    match ctx.mcp_pool.get_or_connect(&srv.config).await {
        Ok(client) => match client.read_resource(uri).await {
            Ok(val) => ToolExecutionOutcome {
                tool_name: "mcp_read_resource".to_owned(),
                target,
                allowed: true,
                exit_ok: true,
                output: clip_output(&format_mcp_tool_result(&val), 14_000),
                duration_ms: t0.elapsed().as_millis() as u64,
            },
            Err(e) => ToolExecutionOutcome {
                tool_name: "mcp_read_resource".to_owned(),
                target,
                allowed: true,
                exit_ok: false,
                output: format!("resources/read failed: {e}"),
                duration_ms: t0.elapsed().as_millis() as u64,
            },
        },
        Err(e) => ToolExecutionOutcome {
            tool_name: "mcp_read_resource".to_owned(),
            target,
            allowed: true,
            exit_ok: false,
            output: e,
            duration_ms: t0.elapsed().as_millis() as u64,
        },
    }
}

/// Executes a Playwright script against BrowserOS MCP (`http://127.0.0.1:9010/mcp`) using the
/// persistent `McpSessionPool` so tabs, `page`, `task`, scroll position, and `ariaSnapshot` deltas
/// survive across multi-step browser tool calls. Automatically reconnects once if a session expires.
pub async fn call_browseros_persistent(
    pool: &McpSessionPool,
    mcp_url: &str,
    code: &str,
) -> Result<Value, String> {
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

    for attempt in 0..=1u8 {
        let client = tokio::time::timeout(Duration::from_secs(20), pool.get_or_connect(&cfg))
            .await
            .map_err(|_| format!("Timed out connecting to BrowserOS MCP at `{mcp_url}`."))??;

        match tokio::time::timeout(
            Duration::from_secs(60),
            client.call_tool("run", json!({ "code": code })),
        )
        .await
        {
            Ok(Ok(val)) => return Ok(val),
            Ok(Err(e)) => {
                let msg = e.to_string();
                pool.invalidate(&cfg).await;
                if attempt == 0
                    && (msg.contains("404")
                        || msg.to_ascii_lowercase().contains("session")
                        || msg.to_ascii_lowercase().contains("closed"))
                {
                    continue;
                }
                return Err(format!("BrowserOS MCP call failed: {msg}"));
            }
            Err(_) => {
                pool.invalidate(&cfg).await;
                return Err("BrowserOS MCP `run` timed out after 60s.".to_owned());
            }
        }
    }
    Err("BrowserOS MCP call failed after reconnect retry.".to_owned())
}

/// Formats an MCP `tools/call` JSON result into clean text, saving any returned `type: "image"`
/// buffers (e.g. `page.screenshot()` / `neo.annotatedScreenshot()`) into Sonic's local timeline
/// media cache so both the user timeline AND the vision model can see them.
#[must_use]
pub fn format_mcp_tool_result(val: &Value) -> String {
    if let Some(arr) = val.get("content").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(txt) = item.get("text").and_then(Value::as_str) {
                parts.push(txt.to_owned());
            } else if item.get("type").and_then(Value::as_str) == Some("image") {
                let mime = item
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("image/png");
                if let Some(b64) = item.get("data").and_then(Value::as_str)
                    && let Some(saved) = save_base64_image_to_timeline_tmp(b64, mime)
                {
                    parts.push(format!(
                        "[MCP returned image saved locally: {}]\n![MCP Image]({})",
                        saved.display(),
                        saved.display()
                    ));
                } else {
                    parts.push(format!("[MCP image payload ({mime})]"));
                }
            } else {
                parts.push(item.to_string());
            }
        }
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    if let Some(arr) = val.get("contents").and_then(Value::as_array) {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(txt) = item.get("text").and_then(Value::as_str) {
                parts.push(txt.to_owned());
            } else {
                parts.push(item.to_string());
            }
        }
        if !parts.is_empty() {
            return parts.join("\n");
        }
    }
    serde_json::to_string_pretty(val).unwrap_or_else(|_| val.to_string())
}

// ============================================================================
// Part B: Forensic Media Metadata Inspector (JPEG/EXIF/GPS/XMP, PNG, WebP, MP4/ffprobe)
// ============================================================================

/// Checks whether a local media file is permitted for read-only forensic inspection:
/// allowed if it matches the thread sandbox OR is explicitly attached/mentioned in the current turn
/// OR lives inside `~/.sonic/tmp/`.
fn check_media_read_allowed(
    raw_path: &str,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim().trim_matches('"').trim_matches('\'');
    if trimmed.is_empty() {
        return Err("Missing `path` argument.".to_owned());
    }
    let p = PathBuf::from(trimmed);
    let candidate = if p.is_absolute() {
        p
    } else {
        workspace_root.join(p)
    };
    let clean = canonicalize_clean(&candidate);

    // 1. Explicitly attached or user-referenced media file in this turn is always inspectable.
    for att in &ctx.attached_media_paths {
        let att_clean = canonicalize_clean(att);
        if paths_equal_ci(&clean, &att_clean) {
            return Ok(clean);
        }
    }

    // 2. Sonic's own extracted frame / timeline media scratch folder is always inspectable.
    let sonic_tmp = timeline_media_root()
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(timeline_media_root);
    let sonic_tmp_clean = canonicalize_clean(&sonic_tmp);
    if path_starts_with_ci(&clean, &sonic_tmp_clean) {
        return Ok(clean);
    }

    // 3. Otherwise enforce the thread's folder sandbox cleanly.
    check_path_allowed(&clean, false, policy, workspace_root)?;
    Ok(clean)
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ForensicMediaReport {
    pub path: String,
    pub filename: String,
    pub format: String,
    pub size_bytes: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub sha256: String,
    pub dhash64: Option<String>,
    pub exif: BTreeMap<String, String>,
    pub xmp: BTreeMap<String, String>,
    pub text_chunks: BTreeMap<String, String>,
    pub gps: Option<(f64, f64)>,
    pub container_tags: BTreeMap<String, String>,
    pub streams: Vec<String>,
    pub clues: Vec<String>,
}

/// Inspects a local image/video/audio file natively (plus `ffprobe` when available).
pub async fn inspect_media_forensics(path: &Path) -> Result<ForensicMediaReport, String> {
    let meta =
        std::fs::metadata(path).map_err(|e| format!("Cannot read `{}`: {e}", path.display()))?;
    let size_bytes = meta.len();
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_owned();

    // Read up to 16 MiB for full-file hashing and binary header parsing; stream-hash larger videos.
    let raw_bytes = if size_bytes <= 16 * 1024 * 1024 {
        std::fs::read(path).map_err(|e| format!("Failed reading `{}`: {e}", path.display()))?
    } else {
        use std::io::Read;
        let mut f = std::fs::File::open(path)
            .map_err(|e| format!("Failed opening `{}`: {e}", path.display()))?;
        let mut buf = vec![0u8; 2 * 1024 * 1024];
        let n = f.read(&mut buf).unwrap_or(0);
        buf.truncate(n);
        buf
    };

    let sha256 = if size_bytes <= 16 * 1024 * 1024 {
        sha256_hex(&raw_bytes)
    } else {
        sha256_file_hex(path).unwrap_or_else(|_| sha256_hex(&raw_bytes))
    };

    let format = detect_magic_format(&raw_bytes, path);
    let mut report = ForensicMediaReport {
        path: path.display().to_string(),
        filename,
        format: format.clone(),
        size_bytes,
        sha256,
        ..ForensicMediaReport::default()
    };

    match format.as_str() {
        "JPEG" => parse_jpeg_metadata(&raw_bytes, &mut report),
        "PNG" => parse_png_metadata(&raw_bytes, &mut report),
        "WebP" => parse_webp_metadata(&raw_bytes, &mut report),
        "MP4/MOV" => parse_mp4_atoms(&raw_bytes, &mut report),
        _ => {}
    }

    // Compute 64-bit perceptual difference hash (dHash) & fallback dimensions via Rune decoder.
    if matches!(format.as_str(), "JPEG" | "PNG" | "WebP" | "GIF" | "BMP")
        && size_bytes <= 32 * 1024 * 1024
    {
        if let Ok(info) = rune::probe_raster(&raw_bytes, rune::ImageLimits::new())
            && let Some([w, h]) = info.upright_size
        {
            if report.width.is_none() {
                report.width = Some(w);
            }
            if report.height.is_none() {
                report.height = Some(h);
            }
        }
        if let Some(dh) = compute_dhash64(&raw_bytes).await {
            report.dhash64 = Some(format!("{dh:016x}"));
        }
    }

    // Run `ffprobe` for video/audio/container metadata (and fallback image metadata) when installed.
    if matches!(
        format.as_str(),
        "MP4/MOV" | "MKV/WebM" | "AVI" | "MP3" | "WAV" | "FLAC" | "OGG" | "Unknown"
    ) || report.width.is_none()
    {
        enrich_with_ffprobe(path, &mut report);
    }

    // Synthesize actionable provenance/attribution clues for the LLM.
    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
        if stem.chars().all(|c| c.is_ascii_digit()) && stem.len() >= 6 {
            report.clues.push(format!(
                "Numeric ID filename `{stem}` (often Pixiv/ArtStation/Booru/social media ID)"
            ));
        } else if stem.starts_with("f")
            && stem.len() >= 7
            && stem[1..].chars().all(|c| c.is_ascii_digit())
        {
            report.clues.push(format!(
                "Prefixed numeric ID `{stem}` (common on image boards/wallpaper mirrors/Telegram/CDNs)"
            ));
        }
    }
    for (k, v) in &report.exif {
        if matches!(
            k.as_str(),
            "Artist"
                | "Copyright"
                | "Software"
                | "ImageDescription"
                | "DateTimeOriginal"
                | "Make"
                | "Model"
        ) {
            report.clues.push(format!("EXIF {k}: {v}"));
        }
    }
    for (k, v) in &report.xmp {
        report.clues.push(format!("XMP {k}: {v}"));
    }
    for (k, v) in &report.text_chunks {
        let preview: String = v.chars().take(180).collect();
        report.clues.push(format!("Chunk `{k}`: {preview}"));
    }
    if let Some((lat, lon)) = report.gps {
        report
            .clues
            .push(format!("GPS coordinates: {lat:.6}, {lon:.6}"));
    }

    Ok(report)
}

async fn exec_media_inspect_metadata(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let raw_path = call
        .arguments
        .get("path")
        .or_else(|| call.arguments.get("file_path"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let path = match check_media_read_allowed(raw_path, policy, workspace_root, ctx) {
        Ok(p) => p,
        Err(msg) => {
            return ToolExecutionOutcome {
                tool_name: "media_inspect_metadata".to_owned(),
                target: raw_path.to_owned(),
                allowed: false,
                exit_ok: false,
                output: msg,
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };

    match inspect_media_forensics(&path).await {
        Ok(rep) => {
            let mut out = format!(
                "Media Forensic Report for `{}`\n\
                 - Format: {} | Size: {} bytes | Dimensions: {}\n\
                 - SHA-256: {}\n\
                 - Perceptual dHash-64: {}",
                rep.path,
                rep.format,
                rep.size_bytes,
                match (rep.width, rep.height) {
                    (Some(w), Some(h)) => format!("{w}x{h}"),
                    _ => "unknown".to_owned(),
                },
                rep.sha256,
                rep.dhash64.as_deref().unwrap_or("n/a"),
            );
            if let Some((lat, lon)) = rep.gps {
                out.push_str(&format!("\n- GPS: {lat:.6}, {lon:.6}"));
            }
            if !rep.exif.is_empty() {
                out.push_str("\n\nEXIF Tags:");
                for (k, v) in &rep.exif {
                    out.push_str(&format!("\n  - {k}: {v}"));
                }
            }
            if !rep.xmp.is_empty() {
                out.push_str("\n\nXMP / Provenance:");
                for (k, v) in &rep.xmp {
                    out.push_str(&format!("\n  - {k}: {v}"));
                }
            }
            if !rep.text_chunks.is_empty() {
                out.push_str("\n\nEmbedded Text/AI Chunks:");
                for (k, v) in &rep.text_chunks {
                    out.push_str(&format!("\n  - {k}: {}", clip_output(v, 500)));
                }
            }
            if !rep.container_tags.is_empty() {
                out.push_str("\n\nContainer Tags:");
                for (k, v) in &rep.container_tags {
                    out.push_str(&format!("\n  - {k}: {v}"));
                }
            }
            if !rep.streams.is_empty() {
                out.push_str("\n\nStreams:");
                for s in &rep.streams {
                    out.push_str(&format!("\n  - {s}"));
                }
            }
            if !rep.clues.is_empty() {
                out.push_str("\n\nAttribution Clues:");
                for c in &rep.clues {
                    out.push_str(&format!("\n  - {c}"));
                }
            }
            ToolExecutionOutcome {
                tool_name: "media_inspect_metadata".to_owned(),
                target: path.display().to_string(),
                allowed: true,
                exit_ok: true,
                output: clip_output(&out, 10_000),
                duration_ms: t0.elapsed().as_millis() as u64,
            }
        }
        Err(e) => ToolExecutionOutcome {
            tool_name: "media_inspect_metadata".to_owned(),
            target: path.display().to_string(),
            allowed: true,
            exit_ok: false,
            output: e,
            duration_ms: t0.elapsed().as_millis() as u64,
        },
    }
}

// ============================================================================
// Part C: Video Keyframe & Subtitle Extractor (`video_extract_frames`)
// ============================================================================

fn exec_video_extract_frames(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let raw_path = call
        .arguments
        .get("path")
        .or_else(|| call.arguments.get("file_path"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let path = match check_media_read_allowed(raw_path, policy, workspace_root, ctx) {
        Ok(p) => p,
        Err(msg) => {
            return ToolExecutionOutcome {
                tool_name: "video_extract_frames".to_owned(),
                target: raw_path.to_owned(),
                allowed: false,
                exit_ok: false,
                output: msg,
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };

    let count = call
        .arguments
        .get("count")
        .and_then(Value::as_u64)
        .unwrap_or(6)
        .clamp(1, 12) as usize;
    let timestamps: Vec<String> = call
        .arguments
        .get("timestamps")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .take(12)
                .collect()
        })
        .unwrap_or_default();
    let extract_subs = call
        .arguments
        .get("extract_subtitles")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let out_dir = research_frames_root().join(format!(
        "vid-{}",
        &uuid::Uuid::new_v4().simple().to_string()[..8]
    ));
    if let Err(e) = std::fs::create_dir_all(&out_dir) {
        return ToolExecutionOutcome {
            tool_name: "video_extract_frames".to_owned(),
            target: path.display().to_string(),
            allowed: true,
            exit_ok: false,
            output: format!("Failed to create frame directory: {e}"),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mut extracted = Vec::new();
    if !timestamps.is_empty() {
        for (idx, ts) in timestamps.iter().enumerate() {
            let dst = out_dir.join(format!("frame_{:02}.png", idx + 1));
            let ok = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    ts,
                    "-i",
                    &path.to_string_lossy(),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale='min(1280,iw)':-2",
                    &dst.to_string_lossy(),
                ])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok && dst.is_file() {
                extracted.push((ts.clone(), dst));
            }
        }
    } else {
        // Probe duration via ffprobe and sample evenly across [5%..95%] of the video.
        let dur_sec = probe_video_duration_secs(&path).unwrap_or(30.0);
        for i in 0..count {
            let frac = if count == 1 {
                0.25
            } else {
                0.05 + 0.90 * (i as f64 / (count - 1) as f64)
            };
            let sec = (dur_sec * frac).max(0.0);
            let ts = format!("{sec:.2}");
            let dst = out_dir.join(format!("frame_{:02}.png", i + 1));
            let ok = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-ss",
                    &ts,
                    "-i",
                    &path.to_string_lossy(),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale='min(1280,iw)':-2",
                    &dst.to_string_lossy(),
                ])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if ok && dst.is_file() {
                extracted.push((format!("{sec:.1}s"), dst));
            }
        }
    }

    let mut sub_preview = String::new();
    if extract_subs {
        let srt = out_dir.join("subtitles.srt");
        let ok = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                &path.to_string_lossy(),
                "-map",
                "0:s:0",
                &srt.to_string_lossy(),
            ])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok && let Ok(txt) = std::fs::read_to_string(&srt) {
            sub_preview = clip_output(txt.trim(), 2000);
        }
    }

    if extracted.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "video_extract_frames".to_owned(),
            target: path.display().to_string(),
            allowed: true,
            exit_ok: false,
            output: "Could not extract video frames (ensure `ffmpeg` is installed and the file is a valid video).".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mut out = format!(
        "Extracted {} keyframe(s) from `{}` (ready for `reverse_image_search` or timeline embed):",
        extracted.len(),
        path.display()
    );
    for (ts, fp) in &extracted {
        out.push_str(&format!("\n- @{ts}: {}", fp.display()));
    }
    if !sub_preview.is_empty() {
        out.push_str(&format!("\n\nEmbedded subtitle excerpt:\n{sub_preview}"));
    }

    ToolExecutionOutcome {
        tool_name: "video_extract_frames".to_owned(),
        target: path.display().to_string(),
        allowed: true,
        exit_ok: true,
        output: out,
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

// ============================================================================
// Part D: Live Multi-Engine Reverse Image & Video Lookup (`reverse_image_search`)
// ============================================================================

async fn exec_reverse_image_search(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    http: &reqwest::Client,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let raw_path = call
        .arguments
        .get("path")
        .or_else(|| call.arguments.get("image_path"))
        .or_else(|| call.arguments.get("file_path"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let raw_url = call
        .arguments
        .get("url")
        .or_else(|| call.arguments.get("image_url"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let hint_query = call
        .arguments
        .get("hint_query")
        .or_else(|| call.arguments.get("query"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let requested_engines: Vec<String> = call
        .arguments
        .get("engines")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .collect()
        })
        .unwrap_or_default();

    let use_all = requested_engines.is_empty() || requested_engines.iter().any(|e| e == "all");
    let want_engine = |name: &str| use_all || requested_engines.iter().any(|e| e == name);

    if raw_path.is_none() && raw_url.is_none() {
        return ToolExecutionOutcome {
            tool_name: "reverse_image_search".to_owned(),
            target: "<empty>".to_owned(),
            allowed: false,
            exit_ok: false,
            output: "Provide either `path` (local image/video frame) or `url` (public image URL) for `reverse_image_search`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mut sections: Vec<String> = Vec::new();
    let mut local_path: Option<PathBuf> = None;
    let mut timeline_copy: Option<PathBuf> = None;
    let mut forensic_clues: Vec<String> = Vec::new();

    if let Some(p_str) = raw_path {
        let checked = match check_media_read_allowed(p_str, policy, workspace_root, ctx) {
            Ok(p) => p,
            Err(denied) => {
                return ToolExecutionOutcome {
                    tool_name: "reverse_image_search".to_owned(),
                    target: p_str.to_owned(),
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }
        };
        if let Ok(rep) = inspect_media_forensics(&checked).await {
            forensic_clues.extend(rep.clues.clone());
            sections.push(format!(
                "Local Forensics: {} | {}x{} | {} bytes | SHA-256: {} | dHash: {}{}",
                rep.format,
                rep.width.unwrap_or(0),
                rep.height.unwrap_or(0),
                rep.size_bytes,
                &rep.sha256[..16],
                rep.dhash64.as_deref().unwrap_or("n/a"),
                if rep.clues.is_empty() {
                    String::new()
                } else {
                    format!("\nClues: {}", rep.clues.join(" | "))
                }
            ));
        }
        if let Ok(copied) = stage_local_timeline_copy(&checked) {
            timeline_copy = Some(copied);
        }
        local_path = Some(checked);
    }

    let target_label = raw_path.or(raw_url).unwrap_or("image").to_owned();

    // Respect thread internet policy before making any outbound network/browser reverse-search calls.
    if matches!(policy.network, ThreadNetworkPolicy::Blocked) {
        let mut msg = format!(
            "SANDBOX BLOCKED: Internet access is 'No internet' for this thread, so online reverse image search could not run.\n\
             Enable 'Full internet' in the top header pill to run live Yandex / TinEye / SauceNAO / Google Lens / Trace.moe visual lookup.\n\n{}",
            sections.join("\n\n")
        );
        if let Some(ref copy) = timeline_copy {
            msg.push_str(&format!(
                "\n\nLocal timeline copy ready: `{}`\nEmbed with: `![Queried image]({})`",
                copy.display(),
                copy.display()
            ));
        }
        return ToolExecutionOutcome {
            tool_name: "reverse_image_search".to_owned(),
            target: target_label,
            allowed: false,
            exit_ok: false,
            output: msg,
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    // Prepare compact <= 900px JPEG bytes for fast visual search uploads (JSON-RPC & HTTP safe).
    let query_jpeg: Option<Vec<u8>> = if let Some(ref lp) = local_path {
        prepare_compact_query_jpeg(lp).await
    } else if let Some(u) = raw_url
        && let Ok(parsed) = url::Url::parse(u)
        && parsed
            .host_str()
            .is_some_and(|h| check_network_host_allowed(h, policy).is_ok())
        && let Ok(resp) = http.get(u).timeout(Duration::from_secs(15)).send().await
        && resp.status().is_success()
        && let Ok(bytes) = resp.bytes().await
    {
        if timeline_copy.is_none() {
            timeline_copy = save_raw_image_to_timeline_tmp(&bytes, "jpg");
        }
        Some(
            downscale_jpeg_bytes(&bytes)
                .await
                .unwrap_or_else(|| bytes.to_vec()),
        )
    } else {
        None
    };

    let mut found_any_live_match = false;

    // 1. Live BrowserOS MCP (`browseros-neo`) Visual Reverse Search!
    // Drives Yandex Images, TinEye, SauceNAO, and Google Lens directly via Playwright `setInputFiles`
    // (or URL search) — detecting and cleanly skipping any CAPTCHA/bot gate without bypassing it.
    let browseros_url = resolve_live_browseros_url(ctx).await;
    if let Some(ref bos_url) = browseros_url
        && (want_engine("yandex")
            || want_engine("tineye")
            || want_engine("saucenao")
            || want_engine("lens"))
    {
        let bos_engines: Vec<&str> = ["lens", "saucenao", "yandex", "tineye"]
            .into_iter()
            .filter(|e| want_engine(e))
            .collect();
        if let Some(report) = run_browseros_reverse_image_search(
            bos_url,
            query_jpeg.as_deref(),
            raw_url,
            &bos_engines,
        )
        .await
        {
            if report.contains("http://") || report.contains("https://") {
                found_any_live_match = true;
            }
            sections.push(report);
        }
    }

    // 2. Direct HTTP Trace.moe Anime / Video Frame Lookup (zero API key, exact frame+timestamp match!)
    if want_engine("trace_moe")
        && check_network_host_allowed("api.trace.moe", policy).is_ok()
        && let Some(ref jpeg) = query_jpeg
        && let Some(tm_res) = query_trace_moe(http, jpeg).await
    {
        if tm_res.contains("similarity=") {
            found_any_live_match = true;
        }
        sections.push(tm_res);
    }

    // 3. Direct HTTP Web/Filename/Hint Cross-Search (uses hint_query + filename ID/EXIF clues!)
    let mut search_terms = Vec::new();
    if let Some(h) = hint_query {
        search_terms.push(h.to_owned());
    }
    if let Some(ref lp) = local_path
        && let Some(stem) = lp.file_stem().and_then(|s| s.to_str())
        && stem.len() >= 5
    {
        search_terms.push(format!("\"{stem}\""));
    }
    for term in search_terms.into_iter().take(2) {
        if let Ok(web_res) = run_sandboxed_web_search(&term, 5, policy, http).await
            && !web_res.contains("No web search results found")
        {
            sections.push(format!("Web Cross-Check (`{term}`):\n{web_res}"));
        }
    }

    // 4. Direct clickable reverse-search links when a public URL was provided.
    if let Some(u) = raw_url {
        let enc = percent_encode_url(u);
        sections.push(format!(
            "Direct Reverse-Lookup Links:\n\
             - Google Lens: https://lens.google.com/uploadbyurl?url={enc}\n\
             - Yandex Images: https://yandex.com/images/search?rpt=imageview&url={enc}\n\
             - TinEye: https://tineye.com/search?url={enc}\n\
             - SauceNAO: https://saucenao.com/search.php?url={enc}\n\
             - Bing Visual Search: https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:{enc}"
        ));
    }

    // 5. Always provide the local timeline copy path so the model can print a copy right in chat!
    if let Some(ref copy) = timeline_copy {
        sections.push(format!(
            "Timeline Image Copy Ready:\n\
             - Local copy path: `{}`\n\
             - Include this exact Markdown line in your final reply to display the image directly in the timeline chat:\n\
               ![Image copy]({})",
            copy.display(),
            copy.display()
        ));
    }

    if !found_any_live_match && browseros_url.is_none() {
        sections.push(
            "Note: BrowserOS MCP (`browseros-neo`) was not reachable for automated visual upload; you can also call `web_search` / `content_identify` with visual details or open BrowserOS for direct visual reverse lookup."
                .to_owned(),
        );
    }

    ToolExecutionOutcome {
        tool_name: "reverse_image_search".to_owned(),
        target: target_label,
        allowed: true,
        exit_ok: true,
        output: clip_output(&sections.join("\n\n"), 14_000),
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

async fn resolve_live_browseros_url(ctx: &ToolExecutionContext) -> Option<String> {
    if !ctx.browseros_mcp_enabled {
        return None;
    }
    if let Some(ref u) = ctx.browseros_mcp_url
        && !u.trim().is_empty()
    {
        return Some(u.clone());
    }
    let det = enrich_browseros_mcp_live(detect_browsers()).await;
    det.browseros_mcp.filter(|b| b.running).map(|b| b.mcp_url)
}

async fn run_browseros_reverse_image_search(
    mcp_url: &str,
    query_jpeg: Option<&[u8]>,
    public_url: Option<&str>,
    engines: &[&str],
) -> Option<String> {
    let b64 = query_jpeg.map(base64_encode).unwrap_or_default();
    let pub_url_json =
        serde_json::to_string(public_url.unwrap_or("")).unwrap_or_else(|_| "\"\"".to_owned());
    let engines_json = serde_json::to_string(engines)
        .unwrap_or_else(|_| "[\"yandex\",\"saucenao\",\"tineye\",\"lens\"]".to_owned());

    // Playwright script executed inside live BrowserOS neo (`browseros-neo`).
    // Strictly obeys anti-CAPTCHA policy: if any engine displays a CAPTCHA or bot-verification page,
    // immediately marks it `captcha_blocked` and moves on without attempting to solve/bypass it.
    let js = format!(
        r#"
const b64 = "{b64}";
const publicUrl = {pub_url_json};
const engines = {engines_json};
const imgBuf = b64 ? Buffer.from(b64, 'base64') : null;
const results = [];

const isBotGate = async (p) => {{
  const u = (p.url() || '').toLowerCase();
  if (u.includes('captcha') || u.includes('sorry/index') || u.includes('challenge')) return true;
  const txt = await p.evaluate(() => (document.body?.innerText || '').slice(0, 1200).toLowerCase()).catch(() => '');
  return txt.includes('are not a robot') || txt.includes('verify you are human') || txt.includes('smartcaptcha') || txt.includes('turnstile');
}};

const cleanLinks = (arr) => {{
  const seen = new Set();
  const out = [];
  for (const item of arr || []) {{
    if (!item || !item.url) continue;
    const u = String(item.url).trim();
    if (!u.startsWith('http://') && !u.startsWith('https://')) continue;
    if (seen.has(u)) continue;
    seen.add(u);
    out.push({{ title: String(item.title || '').trim().slice(0, 140), url: u.slice(0, 320), domain: String(item.domain || '').trim().slice(0, 80) }});
    if (out.length >= 8) break;
  }}
  return out;
}};

const task = await neo.createTask('sonic-reverse-image-search');
const page = await task.newPage();

try {{
  for (const eng of engines) {{
    if (eng === 'yandex') {{
      try {{
        if (publicUrl && !imgBuf) {{
          await page.goto('https://yandex.com/images/search?rpt=imageview&url=' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
        }} else if (imgBuf) {{
          await page.goto('https://yandex.com/images/', {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
          await page.waitForTimeout(1200);
          if (await isBotGate(page)) {{ results.push({{ engine: 'yandex', status: 'captcha_blocked' }}); continue; }}
          const camBtn = page.locator('button[aria-label*="image" i], button[aria-label*="Search by image" i], .input__cbir-button, .cbir-icon, [data-testid*="cbir"]').first();
          if (await camBtn.count() > 0) {{ await camBtn.click({{ timeout: 5000 }}).catch(() => {{}}); await page.waitForTimeout(900); }}
          const fileInput = page.locator('input[type="file"]').first();
          if (await fileInput.count() > 0) {{
            await fileInput.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
            await page.waitForTimeout(4500);
          }}
        }}
        if (await isBotGate(page)) {{ results.push({{ engine: 'yandex', status: 'captcha_blocked' }}); continue; }}
        const data = await page.evaluate(() => {{
          const tags = Array.from(document.querySelectorAll('.CbirTags a, .Tags-Item, [class*="CbirObject"] a, .CbirSection a'))
            .map(a => (a.innerText || '').trim()).filter(t => t.length > 1 && t.length < 80).slice(0, 10);
          const sites = Array.from(document.querySelectorAll('.CbirSites-Item, .other-sites__item, [class*="CbirSites"] a, a[href^="http"]'))
            .map(el => {{
              const a = el.tagName === 'A' ? el : el.querySelector('a[href^="http"]');
              if (!a) return null;
              const href = a.href || '';
              if (!href || href.includes('yandex.') || href.includes('ya.ru')) return null;
              const title = (el.querySelector('.CbirSites-ItemTitle, .other-sites__title-link')?.innerText || a.innerText || '').trim();
              const domain = (el.querySelector('.CbirSites-ItemDomain, .other-sites__outer-link')?.innerText || '').trim();
              return {{ title, url: href, domain }};
            }}).filter(Boolean);
          const snippet = (document.body?.innerText || '').replace(/\s+/g, ' ').slice(0, 700);
          return {{ url: location.href, tags, sites, snippet }};
        }});
        const links = cleanLinks(data.sites);
        results.push({{ engine: 'yandex', status: links.length > 0 ? 'ok' : 'partial', pageUrl: data.url, tags: data.tags, matches: links, snippet: data.snippet }});
        if (links.length >= 3) break;
      }} catch (e) {{
        results.push({{ engine: 'yandex', status: 'error', error: String(e).slice(0, 180) }});
      }}
    }}

    if (eng === 'saucenao') {{
      try {{
        await page.goto('https://saucenao.com/', {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
        await page.waitForTimeout(900);
        if (await isBotGate(page)) {{ results.push({{ engine: 'saucenao', status: 'captcha_blocked' }}); continue; }}
        if (imgBuf) {{
          const fi = page.locator('input[type="file"]#fileInput, input[type="file"]').first();
          await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
          const btn = page.locator('input[type="submit"], button[type="submit"], #searchButton').first();
          await btn.click({{ timeout: 6000 }});
          await page.waitForTimeout(4500);
        }} else if (publicUrl) {{
          await page.locator('input#urlInput, input[name="url"]').first().fill(publicUrl);
          await page.locator('input[type="submit"], #searchButton').first().click({{ timeout: 6000 }});
          await page.waitForTimeout(4500);
        }}
        if (await isBotGate(page)) {{ results.push({{ engine: 'saucenao', status: 'captcha_blocked' }}); continue; }}
        const data = await page.evaluate(() => {{
          const rows = Array.from(document.querySelectorAll('.result:not(.hidden)')).slice(0, 6).map(r => {{
            const sim = (r.querySelector('.resultsimilarityinfo')?.innerText || '').trim();
            const title = (r.querySelector('.resulttitle')?.innerText || '').trim();
            const info = (r.querySelector('.resultcontentcolumn')?.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 260);
            const links = Array.from(r.querySelectorAll('a[href^="http"]')).map(a => ({{ title: (a.innerText || title).trim(), url: a.href }})).filter(l => !l.url.includes('saucenao.com'));
            return {{ sim, title, info, links }};
          }}).filter(x => x.sim || x.links.length > 0);
          return {{ url: location.href, rows }};
        }});
        const flat = [];
        for (const row of data.rows) {{
          for (const l of row.links) {{
            flat.push({{ title: `${{row.sim}} ${{row.title}} — ${{row.info}}`.trim(), url: l.url, domain: '' }});
          }}
        }}
        const links = cleanLinks(flat);
        results.push({{ engine: 'saucenao', status: links.length > 0 ? 'ok' : 'no_match', matches: links, rows: data.rows }});
        if (links.length >= 2) break;
      }} catch (e) {{
        results.push({{ engine: 'saucenao', status: 'error', error: String(e).slice(0, 180) }});
      }}
    }}

    if (eng === 'tineye') {{
      try {{
        await page.goto('https://tineye.com/', {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
        await page.waitForTimeout(1000);
        if (await isBotGate(page)) {{ results.push({{ engine: 'tineye', status: 'captcha_blocked' }}); continue; }}
        if (imgBuf) {{
          const fi = page.locator('input[type="file"]#upload_box, input[type="file"]').first();
          if (await fi.count() > 0) {{
            await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
            await page.waitForTimeout(4500);
          }}
        }} else if (publicUrl) {{
          await page.goto('https://tineye.com/search?url=' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
          await page.waitForTimeout(4000);
        }}
        if (await isBotGate(page)) {{ results.push({{ engine: 'tineye', status: 'captcha_blocked' }}); continue; }}
        const data = await page.evaluate(() => {{
          const matches = Array.from(document.querySelectorAll('.match, .match-row, [class*="match"]')).slice(0, 8).map(m => {{
            const a = m.querySelector('a[href^="http"]');
            if (!a || a.href.includes('tineye.com')) return null;
            return {{ title: (m.innerText || a.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 140), url: a.href, domain: '' }};
          }}).filter(Boolean);
          const heading = (document.querySelector('h1, h2, .results-summary')?.innerText || '').trim();
          return {{ url: location.href, heading, matches }};
        }});
        const links = cleanLinks(data.matches);
        results.push({{ engine: 'tineye', status: links.length > 0 ? 'ok' : 'no_match', heading: data.heading, matches: links }});
        if (links.length >= 2) break;
      }} catch (e) {{
        results.push({{ engine: 'tineye', status: 'error', error: String(e).slice(0, 180) }});
      }}
    }}

    if (eng === 'lens') {{
      try {{
        if (publicUrl && !imgBuf) {{
          await page.goto('https://lens.google.com/uploadbyurl?url=' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
          await page.waitForTimeout(4000);
        }} else if (imgBuf) {{
          await page.goto('https://www.google.com/imghp?hl=en', {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
          await page.waitForTimeout(1000);
          if (await isBotGate(page)) {{ results.push({{ engine: 'lens', status: 'captcha_blocked' }}); continue; }}
          const lensBtn = page.locator('[aria-label*="Search by image" i], [data-base-lens-url], div[role="button"][aria-label*="image" i]').first();
          if (await lensBtn.count() > 0) {{ await lensBtn.click({{ timeout: 5000 }}).catch(() => {{}}); await page.waitForTimeout(900); }}
          const fi = page.locator('input[type="file"]').first();
          if (await fi.count() > 0) {{
            await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
            await page.waitForTimeout(5000);
          }}
        }}
        if (await isBotGate(page)) {{ results.push({{ engine: 'lens', status: 'captcha_blocked' }}); continue; }}
        const grabLensLinks = async () => await page.evaluate(() => {{
          const links = Array.from(document.querySelectorAll('a[href^="http"]')).map(a => {{
            const u = a.href || '';
            if (!u || u.includes('google.com') || u.includes('about.google') || u.includes('policies.google') || u.includes('support.google') || u.includes('gstatic.com') || u.includes('googleusercontent.com') || u.includes('accounts.google')) return null;
            const t = (a.innerText || a.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
            if (!t || t.length < 3) return null;
            return {{ title: t, url: u, domain: '' }};
          }}).filter(Boolean);
          const snippet = (document.body?.innerText || '').replace(/\s+/g, ' ').slice(0, 700);
          return {{ url: location.href, links, snippet }};
        }});
        const visualData = await grabLensLinks();
        let exactLinks = [];
        const exactTab = page.locator('a:has-text("Exact matches"), [role="tab"]:has-text("Exact matches"), button:has-text("Exact matches")').first();
        if (await exactTab.count() > 0) {{
          await exactTab.click({{ timeout: 4000 }}).catch(() => {{}});
          await page.waitForTimeout(2800);
          if (!(await isBotGate(page))) {{
            const exData = await grabLensLinks();
            exactLinks = exData.links || [];
          }}
        }}
        const combined = [...exactLinks, ...(visualData.links || [])];
        const links = cleanLinks(combined);
        results.push({{ engine: 'lens', status: links.length > 0 ? 'ok' : 'partial', matches: links, snippet: visualData.snippet }});
        if (links.length >= 2) break;
      }} catch (e) {{
        results.push({{ engine: 'lens', status: 'error', error: String(e).slice(0, 180) }});
      }}
    }}
  }}
}} finally {{
  await page.close().catch(() => {{}});
}}
return results;
"#
    );

    match tokio::time::timeout(
        Duration::from_secs(65),
        invoke_browseros_mcp_run(mcp_url, &js),
    )
    .await
    {
        Ok(Ok(raw)) => Some(format_browseros_reverse_results(&raw)),
        Ok(Err(e)) => Some(format!("BrowserOS visual search error: {e}")),
        Err(_) => Some("BrowserOS visual search timed out after 65s.".to_owned()),
    }
}

fn format_browseros_reverse_results(raw_val: &Value) -> String {
    // BrowserOS MCP returns `{ "content": [ { "type": "text", "text": "[...]" }, { "type": "text", "text": "session: ..." } ] }`.
    let parsed_inner: Option<Value> = raw_val
        .get("content")
        .and_then(Value::as_array)
        .and_then(|items| {
            items.iter().find_map(|item| {
                let txt = item.get("text").and_then(Value::as_str)?.trim();
                serde_json::from_str::<Value>(txt)
                    .ok()
                    .filter(Value::is_array)
            })
        })
        .or_else(|| {
            let text_payload = format_mcp_tool_result(raw_val);
            serde_json::from_str::<Value>(text_payload.trim())
                .ok()
                .filter(Value::is_array)
        });
    let arr_opt = parsed_inner
        .as_ref()
        .and_then(Value::as_array)
        .or_else(|| raw_val.as_array());
    let Some(arr) = arr_opt else {
        let text_payload = format_mcp_tool_result(raw_val);
        return format!(
            "BrowserOS Reverse Image Search:\n{}",
            clip_output(&text_payload, 4000)
        );
    };

    let source_priority = |url: &str| -> u8 {
        let u = url.to_ascii_lowercase();
        // Demote generic "more like this" / search / footer pages below actual creator & image pages.
        if u.contains("/morelikethis/")
            || u.contains("about.google")
            || u.contains("policies.google")
            || u.contains("support.google")
        {
            return 4;
        }
        if u.contains("artstation.com")
            || u.contains("pixiv.net")
            || u.contains("deviantart.com")
            || u.contains("behance.net")
            || u.contains("cara.app")
            || u.contains("vimeo.com")
            || u.contains("youtube.com")
            || u.contains("flickr.com")
            || u.contains("unsplash.com")
            || u.contains("wikimedia.org")
            || u.contains("wikipedia.org")
            || u.contains("github.com")
            || u.contains("imdb.com")
            || u.contains("anilist.co")
        {
            0
        } else if u.contains("facebook.com")
            || u.contains("instagram.com")
            || u.contains("twitter.com")
            || u.contains("x.com")
            || u.contains("reddit.com")
            || u.contains("tumblr.com")
        {
            1
        } else if u.contains("alphacoders.com")
            || u.contains("wallpapers")
            || u.contains("wallhere.com")
            || u.contains("pinterest.")
            || u.contains("zerochan.net")
        {
            3
        } else {
            2
        }
    };

    let mut out = vec![
        "BrowserOS Visual Reverse-Search Results (include exact `[Title](URL)` Markdown links in your final answer!):".to_owned(),
    ];
    for item in arr {
        let eng = item
            .get("engine")
            .and_then(Value::as_str)
            .unwrap_or("engine");
        let status = item
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown");
        out.push(format!("\n### Engine: {eng} (status: {status})"));
        if let Some(tags) = item.get("tags").and_then(Value::as_array) {
            let tlist: Vec<&str> = tags.iter().filter_map(Value::as_str).take(8).collect();
            if !tlist.is_empty() {
                out.push(format!("Detected tags: {}", tlist.join(", ")));
            }
        }
        if let Some(matches) = item.get("matches").and_then(Value::as_array) {
            let mut ranked: Vec<(u8, String, String)> = matches
                .iter()
                .filter_map(|m| {
                    let url = m.get("url").and_then(Value::as_str)?.trim().to_owned();
                    if url.is_empty() {
                        return None;
                    }
                    let title = m
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("Source Match")
                        .replace(['[', ']'], "")
                        .trim()
                        .to_owned();
                    Some((source_priority(&url), title, url))
                })
                .collect();
            ranked.sort_by_key(|(prio, _, _)| *prio);
            for (idx, (_, title, url)) in ranked.into_iter().take(8).enumerate() {
                out.push(format!("  {}. [{}]({})", idx + 1, title, url));
            }
        }
        if let Some(err) = item.get("error").and_then(Value::as_str) {
            out.push(format!("  Error: {err}"));
        }
    }
    out.join("\n")
}

async fn query_trace_moe(http: &reqwest::Client, jpeg: &[u8]) -> Option<String> {
    let resp = http
        .post("https://api.trace.moe/search?anilistInfo")
        .header("Content-Type", "image/jpeg")
        .body(jpeg.to_vec())
        .timeout(Duration::from_secs(12))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    let results = val.get("result")?.as_array()?;
    let mut lines = Vec::new();
    for item in results.iter().take(3) {
        let sim = item
            .get("similarity")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        if sim < 0.85 {
            continue;
        }
        let anilist = item.get("anilist");
        let title = anilist
            .and_then(|a| a.get("title"))
            .and_then(|t| {
                t.get("english")
                    .and_then(Value::as_str)
                    .or_else(|| t.get("romaji").and_then(Value::as_str))
                    .or_else(|| t.get("native").and_then(Value::as_str))
            })
            .unwrap_or("Unknown");
        let id = anilist.and_then(|a| a.get("id")).and_then(Value::as_u64);
        let ep = item
            .get("episode")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_owned());
        let from = item.get("from").and_then(Value::as_f64).unwrap_or(0.0);
        let url = id
            .map(|i| format!("https://anilist.co/anime/{i}"))
            .unwrap_or_default();
        lines.push(format!(
            "- {title} (ep {ep} @ {from:.1}s, similarity={:.1}%) {url}",
            sim * 100.0
        ));
    }
    if lines.is_empty() {
        None
    } else {
        Some(format!(
            "Trace.moe Video/Anime Frame Matches (>=85%):\n{}",
            lines.join("\n")
        ))
    }
}

// ============================================================================
// Part E: Web Page Metadata & Wayback Forensics (`web_fetch_metadata`)
// ============================================================================

async fn exec_web_fetch_metadata(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    http: &reqwest::Client,
    t0: Instant,
) -> ToolExecutionOutcome {
    let raw_url = call
        .arguments
        .get("url")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let include_wayback = call
        .arguments
        .get("include_wayback")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let max_chars = call
        .arguments
        .get("max_chars")
        .and_then(Value::as_u64)
        .unwrap_or(6000)
        .clamp(500, 16_000) as usize;

    let parsed = match url::Url::parse(raw_url) {
        Ok(u) if matches!(u.scheme(), "http" | "https") => u,
        _ => {
            return ToolExecutionOutcome {
                tool_name: "web_fetch_metadata".to_owned(),
                target: raw_url.to_owned(),
                allowed: false,
                exit_ok: false,
                output: "Invalid `url` (must start with http:// or https://).".to_owned(),
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };
    let host = parsed.host_str().unwrap_or("");
    if let Err(denied) = check_network_host_allowed(host, policy) {
        return ToolExecutionOutcome {
            tool_name: "web_fetch_metadata".to_owned(),
            target: raw_url.to_owned(),
            allowed: false,
            exit_ok: false,
            output: denied,
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let resp = match http
        .get(raw_url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SonicResearch/1.0",
        )
        .timeout(Duration::from_secs(18))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            return ToolExecutionOutcome {
                tool_name: "web_fetch_metadata".to_owned(),
                target: raw_url.to_owned(),
                allowed: true,
                exit_ok: false,
                output: format!("HTTP fetch failed for `{raw_url}`: {e}"),
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };

    let status = resp.status();
    let final_url = resp.url().to_string();
    let ctype = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let body = resp.text().await.unwrap_or_default();

    let mut report =
        extract_html_page_metadata(&final_url, status.as_u16(), &ctype, &body, max_chars);

    if include_wayback && check_network_host_allowed("archive.org", policy).is_ok() {
        let wb_url = format!(
            "https://archive.org/wayback/available?url={}",
            percent_encode_url(&final_url)
        );
        if let Ok(wb_resp) = http
            .get(&wb_url)
            .timeout(Duration::from_secs(8))
            .send()
            .await
            && let Ok(val) = wb_resp.json::<Value>().await
            && let Some(closest) = val.pointer("/archived_snapshots/closest")
            && closest.get("available").and_then(Value::as_bool) == Some(true)
        {
            let snap_url = closest.get("url").and_then(Value::as_str).unwrap_or("");
            let ts = closest
                .get("timestamp")
                .and_then(Value::as_str)
                .unwrap_or("");
            report.push_str(&format!(
                "\n\nWayback Machine Snapshot:\n- timestamp: {ts}\n- url: {snap_url}"
            ));
        }
    }

    ToolExecutionOutcome {
        tool_name: "web_fetch_metadata".to_owned(),
        target: final_url,
        allowed: true,
        exit_ok: status.is_success(),
        output: report,
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

/// Pure structured HTML metadata extractor (title, canonical, OpenGraph, Twitter, JSON-LD, media URLs, text).
#[must_use]
pub fn extract_html_page_metadata(
    final_url: &str,
    status: u16,
    content_type: &str,
    html: &str,
    max_text_chars: usize,
) -> String {
    let mut out =
        format!("Page Metadata for {final_url}\n- HTTP: {status} | Content-Type: {content_type}");

    if let Ok(re_title) = Regex::new(r#"(?is)<title[^>]*>(.*?)</title>"#)
        && let Some(c) = re_title.captures(html)
    {
        let title = decode_html_entities(&collapse_ws(c.get(1).map(|m| m.as_str()).unwrap_or("")));
        if !title.is_empty() {
            out.push_str(&format!("\n- Title: {title}"));
        }
    }

    if let Ok(re_canon) =
        Regex::new(r#"(?is)<link[^>]+rel=["']canonical["'][^>]+href=["']([^"']+)["']"#)
        && let Some(c) = re_canon.captures(html)
    {
        out.push_str(&format!(
            "\n- Canonical: {}",
            c.get(1).map(|m| m.as_str()).unwrap_or("")
        ));
    }

    // Meta tags (OpenGraph, Twitter, author, description)
    let mut meta_map: BTreeMap<String, String> = BTreeMap::new();
    if let Ok(re_meta) = Regex::new(r#"(?is)<meta\s+([^>]+)>"#) {
        let re_prop = Regex::new(r#"(?i)(?:property|name)=["']([^"']+)["']"#).ok();
        let re_cont = Regex::new(r#"(?i)content=["']([^"']*)["']"#).ok();
        for caps in re_meta.captures_iter(html) {
            let attrs = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            let key = re_prop
                .as_ref()
                .and_then(|r| r.captures(attrs))
                .and_then(|c| c.get(1))
                .map(|m| m.as_str().to_ascii_lowercase());
            let val = re_cont
                .as_ref()
                .and_then(|r| r.captures(attrs))
                .and_then(|c| c.get(1))
                .map(|m| decode_html_entities(m.as_str().trim()));
            if let (Some(k), Some(v)) = (key, val)
                && !v.is_empty()
                && (k.starts_with("og:")
                    || k.starts_with("twitter:")
                    || k.starts_with("article:")
                    || matches!(
                        k.as_str(),
                        "author"
                            | "description"
                            | "creator"
                            | "date"
                            | "citation_author"
                            | "citation_title"
                            | "citation_doi"
                    ))
            {
                meta_map.entry(k).or_insert(v);
            }
        }
    }
    if !meta_map.is_empty() {
        out.push_str("\n\nOpenGraph / Meta Tags:");
        for (k, v) in &meta_map {
            out.push_str(&format!("\n  - {k}: {}", clip_output(v, 280)));
        }
    }

    // JSON-LD schema.org attribution
    if let Ok(re_ld) =
        Regex::new(r#"(?is)<script[^>]+type=["']application/ld\+json["'][^>]*>(.*?)</script>"#)
    {
        let mut ld_items = Vec::new();
        for caps in re_ld.captures_iter(html).take(3) {
            let raw = caps.get(1).map(|m| m.as_str().trim()).unwrap_or("");
            if let Ok(v) = serde_json::from_str::<Value>(raw) {
                let mut summary = Vec::new();
                for field in [
                    "@type",
                    "headline",
                    "name",
                    "author",
                    "creator",
                    "datePublished",
                    "publisher",
                    "url",
                ] {
                    if let Some(fv) = v.get(field) {
                        let s = match fv {
                            Value::String(s) => s.clone(),
                            Value::Object(o) => o
                                .get("name")
                                .and_then(Value::as_str)
                                .map(ToOwned::to_owned)
                                .unwrap_or_else(|| fv.to_string()),
                            _ => fv.to_string(),
                        };
                        summary.push(format!("{field}={}", clip_output(&s, 140)));
                    }
                }
                if !summary.is_empty() {
                    ld_items.push(summary.join(" | "));
                }
            }
        }
        if !ld_items.is_empty() {
            out.push_str("\n\nJSON-LD Structured Attribution:");
            for item in ld_items {
                out.push_str(&format!("\n  - {item}"));
            }
        }
    }

    // Embedded media URLs (top <img> / <video> / og:image)
    let mut media_urls = Vec::new();
    let mut seen_media = HashSet::new();
    if let Some(og_img) = meta_map.get("og:image")
        && seen_media.insert(og_img.clone())
    {
        media_urls.push(og_img.clone());
    }
    if let Ok(re_img) = Regex::new(r#"(?i)<(?:img|video|source)[^>]+src=["'](https?://[^"']+)["']"#)
    {
        for caps in re_img.captures_iter(html) {
            if let Some(u) = caps.get(1).map(|m| m.as_str().to_owned())
                && seen_media.insert(u.clone())
            {
                media_urls.push(u);
                if media_urls.len() >= 8 {
                    break;
                }
            }
        }
    }
    if !media_urls.is_empty() {
        out.push_str("\n\nEmbedded Media URLs:");
        for u in &media_urls {
            out.push_str(&format!("\n  - {u}"));
        }
    }

    // Readable text excerpt
    let clean_text = strip_html_to_text(html);
    if !clean_text.is_empty() {
        out.push_str(&format!(
            "\n\nReadable Page Excerpt:\n{}",
            clip_output(&clean_text, max_text_chars)
        ));
    }
    out
}

// ============================================================================
// Part F: Multi-Source Authoritative Content Identifier (`content_identify`)
// ============================================================================

async fn exec_content_identify(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    http: &reqwest::Client,
    t0: Instant,
) -> ToolExecutionOutcome {
    let query = call
        .arguments
        .get("query")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let kind = call
        .arguments
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();

    if query.is_empty() {
        return ToolExecutionOutcome {
            tool_name: "content_identify".to_owned(),
            target: "<empty>".to_owned(),
            allowed: false,
            exit_ok: false,
            output: "Missing `query` argument for `content_identify`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    if matches!(policy.network, ThreadNetworkPolicy::Blocked) {
        return ToolExecutionOutcome {
            tool_name: "content_identify".to_owned(),
            target: query.to_owned(),
            allowed: false,
            exit_ok: false,
            output: "SANDBOX BLOCKED: Internet access is 'No internet' for this thread. Allow internet access in the header pill to run authoritative source identification.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let enc = percent_encode_url(query);
    let mut sections = Vec::new();

    // 1. Wikipedia opensearch + summary
    if matches!(kind.as_str(), "auto" | "general" | "media")
        && check_network_host_allowed("en.wikipedia.org", policy).is_ok()
        && let Ok(resp) = http
            .get(format!(
                "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={enc}&srlimit=3&format=json"
            ))
            .header("User-Agent", "SonicResearch/1.0")
            .timeout(Duration::from_secs(10))
            .send()
            .await
        && let Ok(v) = resp.json::<Value>().await
        && let Some(arr) = v.pointer("/query/search").and_then(Value::as_array)
        && !arr.is_empty()
    {
        let mut lines = vec!["Wikipedia Matches:".to_owned()];
        for item in arr {
            let title = item.get("title").and_then(Value::as_str).unwrap_or("");
            let snip = strip_html_to_text(item.get("snippet").and_then(Value::as_str).unwrap_or(""));
            let slug = title.replace(' ', "_");
            lines.push(format!("- {title} — https://en.wikipedia.org/wiki/{slug}\n  {snip}"));
        }
        sections.push(lines.join("\n"));
    }

    // 2. Academic papers (Crossref)
    if matches!(kind.as_str(), "auto" | "academic")
        && check_network_host_allowed("api.crossref.org", policy).is_ok()
        && let Ok(resp) = http
            .get(format!("https://api.crossref.org/works?query={enc}&rows=3"))
            .header("User-Agent", "SonicResearch/1.0")
            .timeout(Duration::from_secs(10))
            .send()
            .await
        && let Ok(v) = resp.json::<Value>().await
        && let Some(arr) = v.pointer("/message/items").and_then(Value::as_array)
        && !arr.is_empty()
    {
        let mut lines = vec!["Crossref Academic Sources:".to_owned()];
        for item in arr {
            let title = item
                .pointer("/title/0")
                .and_then(Value::as_str)
                .unwrap_or("(untitled)");
            let doi = item.get("DOI").and_then(Value::as_str).unwrap_or("");
            let year = item
                .pointer("/issued/date-parts/0/0")
                .and_then(Value::as_i64)
                .map(|y| y.to_string())
                .unwrap_or_else(|| "?".to_owned());
            if !doi.is_empty() {
                lines.push(format!("- [{year}] {title} — https://doi.org/{doi}"));
            }
        }
        if lines.len() > 1 {
            sections.push(lines.join("\n"));
        }
    }

    // 3. MusicBrainz (songs/recordings)
    if matches!(kind.as_str(), "music")
        && check_network_host_allowed("musicbrainz.org", policy).is_ok()
        && let Ok(resp) = http
            .get(format!(
                "https://musicbrainz.org/ws/2/recording/?query={enc}&limit=4&fmt=json"
            ))
            .header("User-Agent", "SonicResearch/1.0 (local-desktop)")
            .timeout(Duration::from_secs(10))
            .send()
            .await
        && let Ok(v) = resp.json::<Value>().await
        && let Some(arr) = v.get("recordings").and_then(Value::as_array)
        && !arr.is_empty()
    {
        let mut lines = vec!["MusicBrainz Recordings:".to_owned()];
        for r in arr {
            let title = r.get("title").and_then(Value::as_str).unwrap_or("");
            let artist = r
                .pointer("/artist-credit/0/name")
                .and_then(Value::as_str)
                .unwrap_or("Unknown");
            let id = r.get("id").and_then(Value::as_str).unwrap_or("");
            lines.push(format!(
                "- {artist} — {title} (https://musicbrainz.org/recording/{id})"
            ));
        }
        sections.push(lines.join("\n"));
    }

    // 4. AniList GraphQL (anime/manga/characters)
    if matches!(kind.as_str(), "media")
        && check_network_host_allowed("graphql.anilist.co", policy).is_ok()
    {
        let gql = json!({
            "query": "query ($s: String) { Page(perPage: 4) { media(search: $s) { id type title { english romaji } startDate { year } siteUrl } } }",
            "variables": { "s": query }
        });
        if let Ok(resp) = http
            .post("https://graphql.anilist.co")
            .json(&gql)
            .timeout(Duration::from_secs(10))
            .send()
            .await
            && let Ok(v) = resp.json::<Value>().await
            && let Some(arr) = v.pointer("/data/Page/media").and_then(Value::as_array)
            && !arr.is_empty()
        {
            let mut lines = vec!["AniList Media Matches:".to_owned()];
            for m in arr {
                let title = m
                    .pointer("/title/english")
                    .and_then(Value::as_str)
                    .or_else(|| m.pointer("/title/romaji").and_then(Value::as_str))
                    .unwrap_or("");
                let url = m.get("siteUrl").and_then(Value::as_str).unwrap_or("");
                let yr = m
                    .pointer("/startDate/year")
                    .and_then(Value::as_i64)
                    .map(|y| y.to_string())
                    .unwrap_or_else(|| "?".to_owned());
                lines.push(format!("- [{yr}] {title} — {url}"));
            }
            sections.push(lines.join("\n"));
        }
    }

    // 5. Ranked Web Search cross-verification
    if let Ok(web) = run_sandboxed_web_search(query, 5, policy, http).await {
        sections.push(format!("Web Search Sources:\n{web}"));
    }

    ToolExecutionOutcome {
        tool_name: "content_identify".to_owned(),
        target: query.to_owned(),
        allowed: true,
        exit_ok: !sections.is_empty(),
        output: if sections.is_empty() {
            format!("No authoritative matches found for `{query}`.")
        } else {
            clip_output(&sections.join("\n\n"), 12_000)
        },
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

// ============================================================================
// Part G: Timeline Media Copy Helper (`download_media_copy`)
// ============================================================================

async fn exec_download_media_copy(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    http: &reqwest::Client,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let raw_url = call
        .arguments
        .get("url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let raw_path = call
        .arguments
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let caption = call
        .arguments
        .get("caption")
        .and_then(Value::as_str)
        .unwrap_or("Source image copy")
        .trim();

    if let Some(p_str) = raw_path {
        let src = match check_media_read_allowed(p_str, policy, workspace_root, ctx) {
            Ok(p) => p,
            Err(denied) => {
                return ToolExecutionOutcome {
                    tool_name: "download_media_copy".to_owned(),
                    target: p_str.to_owned(),
                    allowed: false,
                    exit_ok: false,
                    output: denied,
                    duration_ms: t0.elapsed().as_millis() as u64,
                };
            }
        };
        return match stage_local_timeline_copy(&src) {
            Ok(dst) => ToolExecutionOutcome {
                tool_name: "download_media_copy".to_owned(),
                target: dst.display().to_string(),
                allowed: true,
                exit_ok: true,
                output: format!(
                    "Saved local timeline copy at `{}`.\nEmbed directly in your reply with:\n![{caption}]({})",
                    dst.display(),
                    dst.display()
                ),
                duration_ms: t0.elapsed().as_millis() as u64,
            },
            Err(e) => ToolExecutionOutcome {
                tool_name: "download_media_copy".to_owned(),
                target: src.display().to_string(),
                allowed: true,
                exit_ok: false,
                output: e,
                duration_ms: t0.elapsed().as_millis() as u64,
            },
        };
    }

    let Some(u) = raw_url else {
        return ToolExecutionOutcome {
            tool_name: "download_media_copy".to_owned(),
            target: "<empty>".to_owned(),
            allowed: false,
            exit_ok: false,
            output: "Provide `url` or `path` for `download_media_copy`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    };

    let parsed = match url::Url::parse(u) {
        Ok(p) if matches!(p.scheme(), "http" | "https") => p,
        _ => {
            return ToolExecutionOutcome {
                tool_name: "download_media_copy".to_owned(),
                target: u.to_owned(),
                allowed: false,
                exit_ok: false,
                output: "Invalid image URL.".to_owned(),
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };
    if let Err(denied) = check_network_host_allowed(parsed.host_str().unwrap_or(""), policy) {
        return ToolExecutionOutcome {
            tool_name: "download_media_copy".to_owned(),
            target: u.to_owned(),
            allowed: false,
            exit_ok: false,
            output: denied,
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    match http
        .get(u)
        .header(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SonicResearch/1.0",
        )
        .timeout(Duration::from_secs(20))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => {
            let ext = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .map(|ct| {
                    if ct.contains("png") {
                        "png"
                    } else if ct.contains("webp") {
                        "webp"
                    } else if ct.contains("gif") {
                        "gif"
                    } else {
                        "jpg"
                    }
                })
                .unwrap_or("jpg");
            match resp.bytes().await {
                Ok(bytes) if bytes.len() <= 24 * 1024 * 1024 => {
                    let Some((magic_ext, magic_fmt)) = detect_raster_image_magic(&bytes) else {
                        return ToolExecutionOutcome {
                            tool_name: "download_media_copy".to_owned(),
                            target: u.to_owned(),
                            allowed: true,
                            exit_ok: false,
                            output: format!(
                                "Downloaded body from `{u}` is not a valid image file (got {} bytes, likely HTML or redirect).",
                                bytes.len()
                            ),
                            duration_ms: t0.elapsed().as_millis() as u64,
                        };
                    };
                    let final_ext = if magic_ext.is_empty() { ext } else { magic_ext };
                    if let Some(dst) = save_raw_image_to_timeline_tmp(&bytes, final_ext) {
                        let source_page = call
                            .arguments
                            .get("source_url")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
                            .unwrap_or(u);
                        write_timeline_media_sidecar(
                            &dst,
                            &TimelineMediaSidecar {
                                title: Some(caption.to_owned()),
                                source_url: Some(source_page.to_owned()),
                                image_url: Some(u.to_owned()),
                                width: None,
                                height: None,
                                format: Some(magic_fmt.to_owned()),
                                sha256_short: Some(sha256_hex(&bytes)[..16].to_owned()),
                            },
                        );
                        ToolExecutionOutcome {
                            tool_name: "download_media_copy".to_owned(),
                            target: dst.display().to_string(),
                            allowed: true,
                            exit_ok: true,
                            output: format!(
                                "Downloaded {} bytes ({magic_fmt}) to `{}`.\nEmbed directly in your reply with:\n![{caption}]({})\nSource: [{caption}]({source_page})",
                                bytes.len(),
                                dst.display(),
                                dst.display()
                            ),
                            duration_ms: t0.elapsed().as_millis() as u64,
                        }
                    } else {
                        ToolExecutionOutcome {
                            tool_name: "download_media_copy".to_owned(),
                            target: u.to_owned(),
                            allowed: true,
                            exit_ok: false,
                            output: "Failed to write downloaded image to local timeline cache."
                                .to_owned(),
                            duration_ms: t0.elapsed().as_millis() as u64,
                        }
                    }
                }
                Ok(_) => ToolExecutionOutcome {
                    tool_name: "download_media_copy".to_owned(),
                    target: u.to_owned(),
                    allowed: true,
                    exit_ok: false,
                    output: "Image exceeds 24 MiB safety limit.".to_owned(),
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
                Err(e) => ToolExecutionOutcome {
                    tool_name: "download_media_copy".to_owned(),
                    target: u.to_owned(),
                    allowed: true,
                    exit_ok: false,
                    output: format!("Failed reading image body: {e}"),
                    duration_ms: t0.elapsed().as_millis() as u64,
                },
            }
        }
        Ok(resp) => ToolExecutionOutcome {
            tool_name: "download_media_copy".to_owned(),
            target: u.to_owned(),
            allowed: true,
            exit_ok: false,
            output: format!("Image URL returned HTTP {}", resp.status()),
            duration_ms: t0.elapsed().as_millis() as u64,
        },
        Err(e) => ToolExecutionOutcome {
            tool_name: "download_media_copy".to_owned(),
            target: u.to_owned(),
            allowed: true,
            exit_ok: false,
            output: format!("Image download failed: {e}"),
            duration_ms: t0.elapsed().as_millis() as u64,
        },
    }
}

// ============================================================================
// Part H: Visual Similarity & Style Image Search (`find_similar_images` / `search_images`)
// ============================================================================

/// Candidate image discovered from visual similarity or web image search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimilarImageCandidate {
    pub title: String,
    pub image_url: String,
    pub source_url: String,
    pub engine: String,
}

/// Verified image downloaded to Sonic's local timeline media cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedSimilarImage {
    pub title: String,
    pub local_path: PathBuf,
    pub source_url: String,
    pub image_url: String,
    pub format: String,
    pub size_bytes: usize,
    pub engine: String,
}

fn detect_raster_image_magic(data: &[u8]) -> Option<(&'static str, &'static str)> {
    if data.len() >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
        return Some(("jpg", "JPEG"));
    }
    if data.len() >= 8 && &data[0..8] == b"\x89PNG\r\n\x1a\n" {
        return Some(("png", "PNG"));
    }
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        return Some(("webp", "WebP"));
    }
    if data.len() >= 6 && (&data[0..6] == b"GIF87a" || &data[0..6] == b"GIF89a") {
        return Some(("gif", "GIF"));
    }
    None
}

async fn exec_find_similar_images(
    call: &ParsedToolCall,
    policy: &ThreadSandboxPolicy,
    workspace_root: &Path,
    http: &reqwest::Client,
    ctx: &ToolExecutionContext,
    t0: Instant,
) -> ToolExecutionOutcome {
    let raw_path = call
        .arguments
        .get("path")
        .or_else(|| call.arguments.get("image_path"))
        .or_else(|| call.arguments.get("file_path"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let raw_url = call
        .arguments
        .get("url")
        .or_else(|| call.arguments.get("image_url"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let raw_query = call
        .arguments
        .get("query")
        .or_else(|| call.arguments.get("style"))
        .or_else(|| call.arguments.get("prompt"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let desired_count = call
        .arguments
        .get("count")
        .or_else(|| call.arguments.get("limit"))
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, 12) as usize)
        .unwrap_or(6);

    // If neither path, url, nor query was supplied, auto-use the latest attached image if any!
    let fallback_attached: Option<String> =
        if raw_path.is_none() && raw_url.is_none() && raw_query.is_none() {
            ctx.attached_media_paths
                .first()
                .map(|p| p.to_string_lossy().into_owned())
        } else {
            None
        };
    let effective_path = raw_path.or(fallback_attached.as_deref());

    if effective_path.is_none() && raw_url.is_none() && raw_query.is_none() {
        return ToolExecutionOutcome {
            tool_name: call.name.clone(),
            target: "<empty>".to_owned(),
            allowed: false,
            exit_ok: false,
            output: "Provide `query` (style/subject description), `path` (local image), or `url` for `find_similar_images`.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let target_label = raw_query
        .or(effective_path)
        .or(raw_url)
        .unwrap_or("similar images")
        .to_owned();

    if matches!(policy.network, ThreadNetworkPolicy::Blocked) {
        return ToolExecutionOutcome {
            tool_name: call.name.clone(),
            target: target_label,
            allowed: false,
            exit_ok: false,
            output: "SANDBOX BLOCKED: Internet access is set to 'No internet' for this thread. Switch the thread network rule in the top header pill to 'Full internet' to search and display visually similar images in the timeline.".to_owned(),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mut local_path: Option<PathBuf> = None;
    let mut query_terms: Vec<String> = Vec::new();
    let mut discovered_tags: Vec<String> = Vec::new();
    let mut candidates: Vec<SimilarImageCandidate> = Vec::new();
    let mut notes: Vec<String> = Vec::new();

    if let Some(q) = raw_query {
        query_terms.push(q.to_owned());
    }

    if let Some(p_str) = effective_path {
        match check_media_read_allowed(p_str, policy, workspace_root, ctx) {
            Ok(checked) => {
                if let Ok(rep) = inspect_media_forensics(&checked).await {
                    for clue in rep.clues.iter().take(3) {
                        if let Some(clean) = clue.split(':').nth(1).map(str::trim)
                            && clean.len() >= 4
                            && clean.len() <= 80
                        {
                            discovered_tags.push(clean.to_owned());
                        }
                    }
                }
                local_path = Some(checked);
            }
            Err(denied) => {
                notes.push(denied);
            }
        }
    }

    // 1. Visual similarity search via live BrowserOS MCP (Google Lens Visual Matches + Yandex Similar Images)
    if local_path.is_some() || raw_url.is_some() {
        let query_jpeg: Option<Vec<u8>> = if let Some(ref lp) = local_path {
            prepare_compact_query_jpeg(lp).await
        } else if let Some(u) = raw_url
            && let Ok(parsed) = url::Url::parse(u)
            && parsed
                .host_str()
                .is_some_and(|h| check_network_host_allowed(h, policy).is_ok())
            && let Ok(resp) = http.get(u).timeout(Duration::from_secs(12)).send().await
            && resp.status().is_success()
            && let Ok(bytes) = resp.bytes().await
        {
            Some(
                downscale_jpeg_bytes(&bytes)
                    .await
                    .unwrap_or_else(|| bytes.to_vec()),
            )
        } else {
            None
        };

        if let Some(bos_url) = resolve_live_browseros_url(ctx).await {
            let (bos_candidates, bos_tags) =
                run_browseros_similar_images(&bos_url, query_jpeg.as_deref(), raw_url).await;
            discovered_tags.extend(bos_tags);
            candidates.extend(bos_candidates);
        }
    }

    // Build fallback text queries from visual tags / filename if needed
    if query_terms.is_empty() && !discovered_tags.is_empty() {
        let joined = discovered_tags
            .iter()
            .take(4)
            .cloned()
            .collect::<Vec<_>>()
            .join(" ");
        if !joined.trim().is_empty() {
            query_terms.push(joined);
        }
    }
    if query_terms.is_empty()
        && let Some(ref lp) = local_path
        && let Some(stem) = lp.file_stem().and_then(|s| s.to_str())
    {
        let clean_stem = stem.replace(['_', '-'], " ");
        if clean_stem.chars().any(|c| c.is_ascii_alphabetic()) {
            query_terms.push(clean_stem);
        }
    }

    // 2. Direct zero-key HTTP image searches (Bing Images, DuckDuckGo Images, Openverse, Wikimedia Commons)
    for q in query_terms.iter().take(2) {
        if candidates.len() >= desired_count.saturating_mul(3) {
            break;
        }
        if check_network_host_allowed("www.bing.com", policy).is_ok() {
            let bing = fetch_bing_image_candidates(http, q, desired_count.saturating_mul(2)).await;
            candidates.extend(bing);
        }
        if candidates.len() < desired_count.saturating_mul(2)
            && check_network_host_allowed("duckduckgo.com", policy).is_ok()
        {
            let ddg = fetch_ddg_image_candidates(http, q, desired_count.saturating_mul(2)).await;
            candidates.extend(ddg);
        }
        if candidates.len() < desired_count.saturating_mul(2)
            && check_network_host_allowed("api.openverse.org", policy).is_ok()
        {
            let ov = fetch_openverse_image_candidates(http, q, desired_count).await;
            candidates.extend(ov);
        }
        if candidates.len() < desired_count
            && check_network_host_allowed("commons.wikimedia.org", policy).is_ok()
        {
            let wm = fetch_wikimedia_image_candidates(http, q, desired_count).await;
            candidates.extend(wm);
        }
    }

    // Deduplicate candidate image URLs while preserving order
    let mut seen_urls: HashSet<String> = HashSet::new();
    candidates.retain(|c| {
        let key = c.image_url.trim().to_ascii_lowercase();
        !key.is_empty()
            && (key.starts_with("http://") || key.starts_with("https://"))
            && !key.contains("favicon")
            && !key.contains("logo")
            && !key.ends_with(".svg")
            && seen_urls.insert(key)
    });

    // 3. Download verified real raster images in parallel and stage into timeline media cache!
    let download_pool: Vec<SimilarImageCandidate> = candidates
        .into_iter()
        .take(desired_count.saturating_mul(3).max(12))
        .collect();

    let futs = download_pool.into_iter().map(|cand| {
        let http_c = http.clone();
        let policy_c = policy.clone();
        async move { download_and_stage_candidate(&http_c, &policy_c, cand).await }
    });
    let downloaded_all: Vec<Option<StagedSimilarImage>> = futures::future::join_all(futs).await;
    let mut staged: Vec<StagedSimilarImage> = Vec::new();
    let mut seen_paths: HashSet<String> = HashSet::new();
    for item in downloaded_all.into_iter().flatten() {
        let pkey = item.local_path.to_string_lossy().to_ascii_lowercase();
        if seen_paths.insert(pkey) {
            staged.push(item);
            if staged.len() >= desired_count {
                break;
            }
        }
    }

    if staged.is_empty() {
        let extra = if notes.is_empty() {
            String::new()
        } else {
            format!("\nNotes: {}", notes.join(" | "))
        };
        return ToolExecutionOutcome {
            tool_name: call.name.clone(),
            target: target_label,
            allowed: true,
            exit_ok: false,
            output: format!(
                "Could not download verified similar images for `{}` (checked visual search + Bing/DuckDuckGo/Openverse/Wikimedia). Try calling `find_similar_images` again with a more descriptive style/subject `query` (e.g. art medium, lighting, color palette, subject).{extra}",
                raw_query
                    .or(effective_path)
                    .or(raw_url)
                    .unwrap_or("request")
            ),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    let mut out = Vec::new();
    out.push(format!(
        "Found and staged {} visually similar image(s) directly into Sonic's timeline gallery:",
        staged.len()
    ));
    if !discovered_tags.is_empty() {
        out.push(format!(
            "Visual style/subject tags detected: {}",
            discovered_tags
                .iter()
                .take(8)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    out.push(String::new());
    out.push(
        "IMPORTANT: Include ALL of the Markdown image lines and clickable source links below verbatim in your reply so Sonic displays the full interactive image gallery and Image Viewer in the timeline:".to_owned(),
    );
    for (idx, item) in staged.iter().enumerate() {
        let clean_title = item
            .title
            .replace(['[', ']', '\n', '\r'], " ")
            .trim()
            .to_owned();
        let display_title = if clean_title.is_empty() {
            format!("Similar image {}", idx + 1)
        } else {
            clean_title.chars().take(72).collect()
        };
        out.push(format!(
            "{}. ![{}]({})\n   Source: [{}]({}) ({} · {} KiB · via {})",
            idx + 1,
            display_title,
            item.local_path.display(),
            display_title,
            item.source_url,
            item.format,
            (item.size_bytes / 1024).max(1),
            item.engine
        ));
    }

    ToolExecutionOutcome {
        tool_name: call.name.clone(),
        target: target_label,
        allowed: true,
        exit_ok: true,
        output: clip_output(&out.join("\n"), 14_000),
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

async fn download_and_stage_candidate(
    http: &reqwest::Client,
    policy: &ThreadSandboxPolicy,
    cand: SimilarImageCandidate,
) -> Option<StagedSimilarImage> {
    let parsed = url::Url::parse(&cand.image_url).ok()?;
    let host = parsed.host_str()?;
    check_network_host_allowed(host, policy).ok()?;

    let resp = http
        .get(&cand.image_url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
        )
        .header("Accept", "image/avif,image/webp,image/apng,image/*,*/*;q=0.8")
        .timeout(Duration::from_secs(12))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = resp.bytes().await.ok()?;
    // Reject tiny icons / tracking pixels (< 4 KiB) or oversized files (> 16 MiB)
    if bytes.len() < 4_096 || bytes.len() > 16 * 1024 * 1024 {
        return None;
    }
    let (ext, fmt) = detect_raster_image_magic(&bytes)?;
    let dst = save_raw_image_to_timeline_tmp(&bytes, ext)?;
    let info = inspect_image_quick_info(&dst);
    // Skip tiny avatars/icons under 120px on either axis when dimensions are known
    if let (Some(w), Some(h)) = (info.width, info.height)
        && (w < 120 || h < 120)
    {
        return None;
    }
    let source_url =
        if cand.source_url.starts_with("http://") || cand.source_url.starts_with("https://") {
            cand.source_url.clone()
        } else {
            cand.image_url.clone()
        };
    write_timeline_media_sidecar(
        &dst,
        &TimelineMediaSidecar {
            title: Some(cand.title.clone()),
            source_url: Some(source_url.clone()),
            image_url: Some(cand.image_url.clone()),
            width: info.width,
            height: info.height,
            format: Some(fmt.to_owned()),
            sha256_short: Some(sha256_hex(&bytes)[..16].to_owned()),
        },
    );
    Some(StagedSimilarImage {
        title: cand.title,
        local_path: dst,
        source_url,
        image_url: cand.image_url,
        format: fmt.to_owned(),
        size_bytes: bytes.len(),
        engine: cand.engine,
    })
}

async fn run_browseros_similar_images(
    mcp_url: &str,
    query_jpeg: Option<&[u8]>,
    public_url: Option<&str>,
) -> (Vec<SimilarImageCandidate>, Vec<String>) {
    let b64 = query_jpeg.map(base64_encode).unwrap_or_default();
    let pub_url_json =
        serde_json::to_string(public_url.unwrap_or("")).unwrap_or_else(|_| "\"\"".to_owned());
    let js = format!(
        r#"
const b64 = "{b64}";
const publicUrl = {pub_url_json};
const imgBuf = b64 ? Buffer.from(b64, 'base64') : null;
const out = {{ tags: [], items: [] }};

const isBotGate = async (p) => {{
  const u = (p.url() || '').toLowerCase();
  if (u.includes('captcha') || u.includes('sorry/index') || u.includes('challenge')) return true;
  const txt = await p.evaluate(() => (document.body?.innerText || '').slice(0, 1000).toLowerCase()).catch(() => '');
  return txt.includes('are not a robot') || txt.includes('verify you are human') || txt.includes('smartcaptcha') || txt.includes('turnstile');
}};

const task = await neo.createTask('sonic-similar-images');
const page = await task.newPage();

try {{
  // 1. Google Lens Visual Matches (high-res similar artwork/photo thumbnails + source links)
  try {{
    if (publicUrl && !imgBuf) {{
      await page.goto('https://lens.google.com/uploadbyurl?url=' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
      await page.waitForTimeout(3800);
    }} else if (imgBuf) {{
      await page.goto('https://www.google.com/imghp?hl=en', {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
      await page.waitForTimeout(900);
      if (!(await isBotGate(page))) {{
        const lensBtn = page.locator('[aria-label*="Search by image" i], [data-base-lens-url], div[role="button"][aria-label*="image" i]').first();
        if (await lensBtn.count() > 0) {{ await lensBtn.click({{ timeout: 5000 }}).catch(() => {{}}); await page.waitForTimeout(800); }}
        const fi = page.locator('input[type="file"]').first();
        if (await fi.count() > 0) {{
          await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
          await page.waitForTimeout(4800);
        }}
      }}
    }}
    if (!(await isBotGate(page))) {{
      const lensData = await page.evaluate(() => {{
        const items = [];
        const tags = [];
        for (const el of document.querySelectorAll('h1, h2, [role="heading"], [data-entityname]')) {{
          const t = (el.innerText || '').trim();
          if (t.length > 2 && t.length < 70 && !t.toLowerCase().includes('google') && !t.toLowerCase().includes('visual match')) tags.push(t);
        }}
        for (const a of document.querySelectorAll('a[href^="http"]')) {{
          const href = a.href || '';
          if (!href || href.includes('google.com') || href.includes('gstatic.com')) continue;
          const img = a.querySelector('img');
          if (!img) continue;
          const src = img.currentSrc || img.src || img.getAttribute('data-src') || '';
          if (!src.startsWith('http://') && !src.startsWith('https://')) continue;
          if ((img.naturalWidth || 0) > 0 && img.naturalWidth < 120) continue;
          const title = (a.innerText || img.alt || a.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
          items.push({{ title: title.slice(0, 120), imageUrl: src, sourceUrl: href, engine: 'Google Lens' }});
          if (items.length >= 12) break;
        }}
        return {{ tags: tags.slice(0, 8), items }};
      }});
      out.tags.push(...(lensData.tags || []));
      out.items.push(...(lensData.items || []));
    }}
  }} catch (_) {{}}

  // 2. Yandex Images Similar Images if we still want more visual matches
  if (out.items.length < 6) {{
    try {{
      if (publicUrl && !imgBuf) {{
        await page.goto('https://yandex.com/images/search?rpt=imageview&url=' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
        await page.waitForTimeout(3500);
      }} else if (imgBuf) {{
        await page.goto('https://yandex.com/images/', {{ waitUntil: 'domcontentloaded', timeout: 20000 }});
        await page.waitForTimeout(1000);
        if (!(await isBotGate(page))) {{
          const camBtn = page.locator('button[aria-label*="image" i], .input__cbir-button, .cbir-icon').first();
          if (await camBtn.count() > 0) {{ await camBtn.click({{ timeout: 4000 }}).catch(() => {{}}); await page.waitForTimeout(800); }}
          const fi = page.locator('input[type="file"]').first();
          if (await fi.count() > 0) {{
            await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
            await page.waitForTimeout(4200);
          }}
        }}
      }}
      if (!(await isBotGate(page))) {{
        const yData = await page.evaluate(() => {{
          const tags = Array.from(document.querySelectorAll('.CbirTags a, .Tags-Item, [class*="CbirObject"] a'))
            .map(a => (a.innerText || '').trim()).filter(t => t.length > 1 && t.length < 70).slice(0, 8);
          const items = [];
          for (const card of document.querySelectorAll('.CbirSimilar-Thumb, .CbirSimilar a, .serp-item, [class*="Similar"] a')) {{
            const a = card.tagName === 'A' ? card : card.querySelector('a[href]');
            const img = card.querySelector('img');
            if (!img) continue;
            const src = img.currentSrc || img.src || '';
            if (!src.startsWith('http://') && !src.startsWith('https://')) continue;
            const href = (a && a.href && a.href.startsWith('http')) ? a.href : src;
            const title = (img.alt || card.innerText || '').replace(/\s+/g, ' ').trim();
            items.push({{ title: title.slice(0, 120), imageUrl: src, sourceUrl: href, engine: 'Yandex Similar' }});
            if (items.length >= 12) break;
          }}
          return {{ tags, items }};
        }});
        out.tags.push(...(yData.tags || []));
        out.items.push(...(yData.items || []));
      }}
    }} catch (_) {{}}
  }}
}} finally {{
  await page.close().catch(() => {{}});
}}
return out;
"#
    );

    let Ok(Ok(raw_val)) = tokio::time::timeout(
        Duration::from_secs(55),
        invoke_browseros_mcp_run(mcp_url, &js),
    )
    .await
    else {
        return (Vec::new(), Vec::new());
    };

    let parsed_obj: Option<Value> = raw_val
        .get("content")
        .and_then(Value::as_array)
        .and_then(|items| {
            items.iter().find_map(|item| {
                let txt = item.get("text").and_then(Value::as_str)?.trim();
                serde_json::from_str::<Value>(txt)
                    .ok()
                    .filter(Value::is_object)
            })
        })
        .or_else(|| raw_val.is_object().then_some(raw_val));

    let Some(obj) = parsed_obj else {
        return (Vec::new(), Vec::new());
    };
    let tags = obj
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let items = obj
        .get("items")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| {
                    let image_url = v.get("imageUrl").and_then(Value::as_str)?.trim().to_owned();
                    let source_url = v
                        .get("sourceUrl")
                        .and_then(Value::as_str)
                        .unwrap_or(&image_url)
                        .trim()
                        .to_owned();
                    let title = v
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("Visual match")
                        .trim()
                        .to_owned();
                    let engine = v
                        .get("engine")
                        .and_then(Value::as_str)
                        .unwrap_or("Visual Search")
                        .to_owned();
                    Some(SimilarImageCandidate {
                        title,
                        image_url,
                        source_url,
                        engine,
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    (items, tags)
}

/// Parses Bing Images HTML embedded `m="{&quot;murl&quot;:...}"` JSON blobs into image candidates.
#[must_use]
pub fn parse_bing_image_candidates(html: &str, max_items: usize) -> Vec<SimilarImageCandidate> {
    let mut out = Vec::new();
    let Ok(re) = Regex::new(r#"\bm="(\{[^"]*?murl[^"]*?\})""#) else {
        return out;
    };
    for caps in re.captures_iter(html) {
        let Some(raw) = caps.get(1).map(|m| m.as_str()) else {
            continue;
        };
        let unescaped = decode_html_entities(raw);
        let Ok(val) = serde_json::from_str::<Value>(&unescaped) else {
            continue;
        };
        let Some(murl) = val.get("murl").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        if !murl.starts_with("http://") && !murl.starts_with("https://") {
            continue;
        }
        let purl = val
            .get("purl")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| s.starts_with("http://") || s.starts_with("https://"))
            .unwrap_or(murl);
        let title = val
            .get("t")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Similar image");
        out.push(SimilarImageCandidate {
            title: title.to_owned(),
            image_url: murl.to_owned(),
            source_url: purl.to_owned(),
            engine: "Bing Images".to_owned(),
        });
        if out.len() >= max_items {
            break;
        }
    }
    out
}

async fn fetch_bing_image_candidates(
    http: &reqwest::Client,
    query: &str,
    max_items: usize,
) -> Vec<SimilarImageCandidate> {
    let url = format!(
        "https://www.bing.com/images/search?q={}&form=HDRSC3&first=1",
        percent_encode_url(query)
    );
    let Ok(resp) = http
        .get(&url)
        .header(
            "User-Agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36",
        )
        .header("Accept-Language", "en-US,en;q=0.9")
        .timeout(Duration::from_secs(12))
        .send()
        .await
    else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(html) = resp.text().await else {
        return Vec::new();
    };
    parse_bing_image_candidates(&html, max_items)
}

async fn fetch_ddg_image_candidates(
    http: &reqwest::Client,
    query: &str,
    max_items: usize,
) -> Vec<SimilarImageCandidate> {
    let landing = format!(
        "https://duckduckgo.com/?q={}&iax=images&ia=images",
        percent_encode_url(query)
    );
    let ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36";
    let Ok(resp) = http
        .get(&landing)
        .header("User-Agent", ua)
        .timeout(Duration::from_secs(10))
        .send()
        .await
    else {
        return Vec::new();
    };
    let Ok(html) = resp.text().await else {
        return Vec::new();
    };
    let vqd = Regex::new(r#"vqd=(?:'|")?([0-9a-zA-Z_-]+)"#)
        .ok()
        .and_then(|re| re.captures(&html))
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_owned());
    let Some(vqd) = vqd else {
        return Vec::new();
    };
    let api_url = format!(
        "https://duckduckgo.com/i.js?l=us-en&o=json&q={}&vqd={}&f=,,,&p=1",
        percent_encode_url(query),
        percent_encode_url(&vqd)
    );
    let Ok(api_resp) = http
        .get(&api_url)
        .header("User-Agent", ua)
        .header("Referer", "https://duckduckgo.com/")
        .timeout(Duration::from_secs(10))
        .send()
        .await
    else {
        return Vec::new();
    };
    let Ok(val) = api_resp.json::<Value>().await else {
        return Vec::new();
    };
    val.get("results")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    let image_url = item.get("image").and_then(Value::as_str)?.trim().to_owned();
                    let source_url = item
                        .get("url")
                        .and_then(Value::as_str)
                        .unwrap_or(&image_url)
                        .trim()
                        .to_owned();
                    let title = item
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("Similar image")
                        .trim()
                        .to_owned();
                    Some(SimilarImageCandidate {
                        title,
                        image_url,
                        source_url,
                        engine: "DuckDuckGo Images".to_owned(),
                    })
                })
                .take(max_items)
                .collect()
        })
        .unwrap_or_default()
}

/// Parses Openverse REST JSON into image candidates.
#[must_use]
pub fn parse_openverse_image_candidates(
    val: &Value,
    max_items: usize,
) -> Vec<SimilarImageCandidate> {
    val.get("results")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    let image_url = item.get("url").and_then(Value::as_str)?.trim().to_owned();
                    let source_url = item
                        .get("foreign_landing_url")
                        .and_then(Value::as_str)
                        .unwrap_or(&image_url)
                        .trim()
                        .to_owned();
                    let title = item
                        .get("title")
                        .and_then(Value::as_str)
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or("Openverse image")
                        .trim()
                        .to_owned();
                    Some(SimilarImageCandidate {
                        title,
                        image_url,
                        source_url,
                        engine: "Openverse".to_owned(),
                    })
                })
                .take(max_items)
                .collect()
        })
        .unwrap_or_default()
}

async fn fetch_openverse_image_candidates(
    http: &reqwest::Client,
    query: &str,
    max_items: usize,
) -> Vec<SimilarImageCandidate> {
    let url = format!(
        "https://api.openverse.org/v1/images/?q={}&page_size={}",
        percent_encode_url(query),
        max_items.clamp(4, 20)
    );
    let Ok(resp) = http
        .get(&url)
        .header(
            "User-Agent",
            "SonicResearch/1.0 (https://github.com/mheci/sonic)",
        )
        .timeout(Duration::from_secs(10))
        .send()
        .await
    else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(val) = resp.json::<Value>().await else {
        return Vec::new();
    };
    parse_openverse_image_candidates(&val, max_items)
}

/// Parses Wikimedia Commons API JSON into image candidates.
#[must_use]
pub fn parse_wikimedia_image_candidates(
    val: &Value,
    max_items: usize,
) -> Vec<SimilarImageCandidate> {
    let Some(pages) = val.pointer("/query/pages").and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for page in pages.values() {
        let title = page
            .get("title")
            .and_then(Value::as_str)
            .unwrap_or("Wikimedia image")
            .trim_start_matches("File:")
            .to_owned();
        let Some(info) = page
            .get("imageinfo")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        else {
            continue;
        };
        let mime = info.get("mime").and_then(Value::as_str).unwrap_or("");
        if !matches!(
            mime,
            "image/jpeg" | "image/png" | "image/webp" | "image/gif"
        ) {
            continue;
        }
        let Some(image_url) = info.get("url").and_then(Value::as_str).map(str::trim) else {
            continue;
        };
        let source_url = info
            .get("descriptionurl")
            .and_then(Value::as_str)
            .unwrap_or(image_url)
            .trim();
        out.push(SimilarImageCandidate {
            title,
            image_url: image_url.to_owned(),
            source_url: source_url.to_owned(),
            engine: "Wikimedia Commons".to_owned(),
        });
        if out.len() >= max_items {
            break;
        }
    }
    out
}

async fn fetch_wikimedia_image_candidates(
    http: &reqwest::Client,
    query: &str,
    max_items: usize,
) -> Vec<SimilarImageCandidate> {
    let url = format!(
        "https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrnamespace=6&gsrsearch={}&gsrlimit={}&prop=imageinfo&iiprop=url|size|mime&format=json",
        percent_encode_url(query),
        max_items.clamp(4, 15)
    );
    let Ok(resp) = http
        .get(&url)
        .header(
            "User-Agent",
            "SonicResearch/1.0 (https://github.com/mheci/sonic)",
        )
        .timeout(Duration::from_secs(10))
        .send()
        .await
    else {
        return Vec::new();
    };
    if !resp.status().is_success() {
        return Vec::new();
    }
    let Ok(val) = resp.json::<Value>().await else {
        return Vec::new();
    };
    parse_wikimedia_image_candidates(&val, max_items)
}

// ============================================================================
// Binary Forensic Parsers (JPEG/EXIF/GPS/XMP, PNG, WebP, MP4, dHash, SHA-256)
// ============================================================================

fn detect_magic_format(data: &[u8], path: &Path) -> String {
    if data.len() >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF {
        return "JPEG".to_owned();
    }
    if data.len() >= 8 && &data[0..8] == b"\x89PNG\r\n\x1a\n" {
        return "PNG".to_owned();
    }
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        return "WebP".to_owned();
    }
    if data.len() >= 6 && (&data[0..6] == b"GIF87a" || &data[0..6] == b"GIF89a") {
        return "GIF".to_owned();
    }
    if data.len() >= 2 && &data[0..2] == b"BM" {
        return "BMP".to_owned();
    }
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        return "MP4/MOV".to_owned();
    }
    if data.len() >= 4 && data[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return "MKV/WebM".to_owned();
    }
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"AVI " {
        return "AVI".to_owned();
    }
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE" {
        return "WAV".to_owned();
    }
    if data.len() >= 4 && &data[0..4] == b"fLaC" {
        return "FLAC".to_owned();
    }
    if data.len() >= 4 && &data[0..4] == b"OggS" {
        return "OGG".to_owned();
    }
    if data.len() >= 3 && (&data[0..3] == b"ID3" || (data[0] == 0xFF && (data[1] & 0xE0) == 0xE0)) {
        return "MP3".to_owned();
    }
    path.extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_uppercase())
        .unwrap_or_else(|| "Unknown".to_owned())
}

fn parse_jpeg_metadata(data: &[u8], report: &mut ForensicMediaReport) {
    let mut pos = 2usize;
    while pos + 4 <= data.len() {
        if data[pos] != 0xFF {
            break;
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let marker = data[pos];
        pos += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if pos + 2 > data.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > data.len() {
            break;
        }
        let payload = &data[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB => {
                if payload.len() >= 5 {
                    report.height = Some(u32::from(u16::from_be_bytes([payload[1], payload[2]])));
                    report.width = Some(u32::from(u16::from_be_bytes([payload[3], payload[4]])));
                }
            }
            0xE1 => {
                if payload.starts_with(b"Exif\0\0") {
                    parse_tiff_exif(&payload[6..], report);
                } else if let Some(rest) = payload.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0") {
                    parse_xmp_xml(rest, report);
                }
            }
            0xFE => {
                let txt = String::from_utf8_lossy(payload).trim().to_owned();
                if !txt.is_empty() {
                    report.text_chunks.insert("JPEG_COM".to_owned(), txt);
                }
            }
            _ => {}
        }
    }
}

fn parse_png_metadata(data: &[u8], report: &mut ForensicMediaReport) {
    let mut pos = 8usize;
    while pos + 12 <= data.len() {
        let len =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ctype = &data[pos + 4..pos + 8];
        if pos + 12 + len > data.len() {
            break;
        }
        let payload = &data[pos + 8..pos + 8 + len];
        pos += 12 + len;

        match ctype {
            b"IHDR" if payload.len() >= 8 => {
                report.width = Some(u32::from_be_bytes([
                    payload[0], payload[1], payload[2], payload[3],
                ]));
                report.height = Some(u32::from_be_bytes([
                    payload[4], payload[5], payload[6], payload[7],
                ]));
            }
            b"tEXt" => {
                if let Some(nul) = payload.iter().position(|&b| b == 0) {
                    let key = String::from_utf8_lossy(&payload[..nul]).trim().to_owned();
                    let val = String::from_utf8_lossy(&payload[nul + 1..])
                        .trim()
                        .to_owned();
                    if !key.is_empty() && !val.is_empty() {
                        if key.eq_ignore_ascii_case("XML:com.adobe.xmp") {
                            parse_xmp_xml(val.as_bytes(), report);
                        } else {
                            report.text_chunks.insert(key, val);
                        }
                    }
                }
            }
            b"iTXt" => {
                if let Some(nul) = payload.iter().position(|&b| b == 0) {
                    let key = String::from_utf8_lossy(&payload[..nul]).trim().to_owned();
                    let rest = &payload[nul + 1..];
                    if rest.len() >= 2 && rest[0] == 0 {
                        // Uncompressed iTXt: skip compression flag, method, language\0, translated\0
                        let mut idx = 2;
                        for _ in 0..2 {
                            if let Some(z) = rest[idx..].iter().position(|&b| b == 0) {
                                idx += z + 1;
                            }
                        }
                        let val = String::from_utf8_lossy(&rest[idx..]).trim().to_owned();
                        if !key.is_empty() && !val.is_empty() {
                            if key.eq_ignore_ascii_case("XML:com.adobe.xmp") {
                                parse_xmp_xml(val.as_bytes(), report);
                            } else {
                                report.text_chunks.insert(key, val);
                            }
                        }
                    }
                }
            }
            b"eXIf" => {
                parse_tiff_exif(payload, report);
            }
            b"IEND" => break,
            _ => {}
        }
    }
}

fn parse_webp_metadata(data: &[u8], report: &mut ForensicMediaReport) {
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let fourcc = &data[pos..pos + 4];
        let len = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        if pos + 8 + len > data.len() {
            break;
        }
        let payload = &data[pos + 8..pos + 8 + len];
        pos += 8 + len + (len & 1);

        match fourcc {
            b"VP8X" if payload.len() >= 10 => {
                let w = 1
                    + (u32::from(payload[4])
                        | (u32::from(payload[5]) << 8)
                        | (u32::from(payload[6]) << 16));
                let h = 1
                    + (u32::from(payload[7])
                        | (u32::from(payload[8]) << 8)
                        | (u32::from(payload[9]) << 16));
                report.width = Some(w);
                report.height = Some(h);
            }
            b"EXIF" => {
                let slice = payload.strip_prefix(b"Exif\0\0").unwrap_or(payload);
                parse_tiff_exif(slice, report);
            }
            b"XMP " => parse_xmp_xml(payload, report),
            _ => {}
        }
    }
}

fn parse_mp4_atoms(data: &[u8], report: &mut ForensicMediaReport) {
    if data.len() >= 12 && &data[4..8] == b"ftyp" {
        let brand = String::from_utf8_lossy(&data[8..12]).trim().to_owned();
        if !brand.is_empty() {
            report
                .container_tags
                .insert("major_brand".to_owned(), brand);
        }
    }
}

fn parse_tiff_exif(tiff: &[u8], report: &mut ForensicMediaReport) {
    if tiff.len() < 8 {
        return;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return,
    };
    let r16 = |o: usize| -> Option<u16> {
        let s = tiff.get(o..o + 2)?;
        Some(if le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let r32 = |o: usize| -> Option<u32> {
        let s = tiff.get(o..o + 4)?;
        Some(if le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };

    let Some(ifd0) = r32(4).map(|v| v as usize) else {
        return;
    };
    let mut exif_ifd: Option<usize> = None;
    let mut gps_ifd: Option<usize> = None;

    let read_ascii = |cnt: usize, val_off: usize, raw_entry_off: usize| -> Option<String> {
        let start = if cnt <= 4 { raw_entry_off } else { val_off };
        let bytes = tiff.get(start..start + cnt)?;
        let s = String::from_utf8_lossy(bytes)
            .trim_end_matches('\0')
            .trim()
            .to_owned();
        (!s.is_empty()).then_some(s)
    };

    let parse_ifd = |offset: usize,
                     is_exif: bool,
                     exif_ptr: &mut Option<usize>,
                     gps_ptr: &mut Option<usize>,
                     out: &mut BTreeMap<String, String>| {
        let Some(num) = r16(offset).map(usize::from) else {
            return;
        };
        for i in 0..num.min(128) {
            let e = offset + 2 + i * 12;
            let (Some(tag), Some(dtype), Some(cnt), Some(val)) =
                (r16(e), r16(e + 2), r32(e + 4), r32(e + 8))
            else {
                break;
            };
            if !is_exif && tag == 0x8769 {
                *exif_ptr = Some(val as usize);
                continue;
            }
            if !is_exif && tag == 0x8825 {
                *gps_ptr = Some(val as usize);
                continue;
            }
            let name = match (is_exif, tag) {
                (false, 0x010E) => "ImageDescription",
                (false, 0x010F) => "Make",
                (false, 0x0110) => "Model",
                (false, 0x0131) => "Software",
                (false, 0x0132) => "DateTime",
                (false, 0x013B) => "Artist",
                (false, 0x8298) => "Copyright",
                (true, 0x9003) => "DateTimeOriginal",
                (true, 0x9004) => "DateTimeDigitized",
                (true, 0xA434) => "LensModel",
                (true, 0x8827) => "ISO",
                (true, 0x9286) => "UserComment",
                _ => continue,
            };
            if dtype == 2 {
                if let Some(s) = read_ascii(cnt as usize, val as usize, e + 8) {
                    out.insert(name.to_owned(), s);
                }
            } else if dtype == 3 && cnt == 1 {
                if let Some(n) = r16(e + 8) {
                    out.insert(name.to_owned(), n.to_string());
                }
            } else if dtype == 7 && tag == 0x9286 && cnt > 8 {
                let start = val as usize;
                if let Some(bytes) = tiff.get(start..start + (cnt as usize).min(512)) {
                    let body = bytes.strip_prefix(b"ASCII\0\0\0").unwrap_or(bytes);
                    let txt = String::from_utf8_lossy(body)
                        .trim_end_matches('\0')
                        .trim()
                        .to_owned();
                    if !txt.is_empty() {
                        out.insert(name.to_owned(), txt);
                    }
                }
            }
        }
    };

    parse_ifd(ifd0, false, &mut exif_ifd, &mut gps_ifd, &mut report.exif);
    if let Some(eo) = exif_ifd {
        let mut dummy1 = None;
        let mut dummy2 = None;
        parse_ifd(eo, true, &mut dummy1, &mut dummy2, &mut report.exif);
    }

    if let Some(go) = gps_ifd
        && let Some(num) = r16(go).map(usize::from)
    {
        let mut lat_ref = 'N';
        let mut lon_ref = 'E';
        let mut lat_deg: Option<f64> = None;
        let mut lon_deg: Option<f64> = None;
        let read_dms = |off: usize| -> Option<f64> {
            let d = f64::from(r32(off)?) / f64::from(r32(off + 4)?.max(1));
            let m = f64::from(r32(off + 8)?) / f64::from(r32(off + 12)?.max(1));
            let s = f64::from(r32(off + 16)?) / f64::from(r32(off + 20)?.max(1));
            Some(d + m / 60.0 + s / 3600.0)
        };
        for i in 0..num.min(32) {
            let e = go + 2 + i * 12;
            let (Some(tag), Some(val)) = (r16(e), r32(e + 8)) else {
                break;
            };
            match tag {
                1 => {
                    if let Some(&b) = tiff.get(e + 8) {
                        lat_ref = char::from(b);
                    }
                }
                2 => lat_deg = read_dms(val as usize),
                3 => {
                    if let Some(&b) = tiff.get(e + 8) {
                        lon_ref = char::from(b);
                    }
                }
                4 => lon_deg = read_dms(val as usize),
                _ => {}
            }
        }
        if let (Some(mut lat), Some(mut lon)) = (lat_deg, lon_deg) {
            if lat_ref == 'S' {
                lat = -lat;
            }
            if lon_ref == 'W' {
                lon = -lon;
            }
            if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
                report.gps = Some((lat, lon));
            }
        }
    }
}

fn parse_xmp_xml(bytes: &[u8], report: &mut ForensicMediaReport) {
    let xml = String::from_utf8_lossy(bytes);
    for (label, pat) in [
        ("CreatorTool", r#"xmp:CreatorTool=["']([^"']+)["']"#),
        ("CreateDate", r#"xmp:CreateDate=["']([^"']+)["']"#),
        ("Credit", r#"photoshop:Credit=["']([^"']+)["']"#),
        ("Source", r#"photoshop:Source=["']([^"']+)["']"#),
        (
            "Creator",
            r#"(?is)<dc:creator>.*?<rdf:li[^>]*>([^<]+)</rdf:li>"#,
        ),
        (
            "Title",
            r#"(?is)<dc:title>.*?<rdf:li[^>]*>([^<]+)</rdf:li>"#,
        ),
        (
            "Description",
            r#"(?is)<dc:description>.*?<rdf:li[^>]*>([^<]+)</rdf:li>"#,
        ),
        (
            "Rights",
            r#"(?is)<dc:rights>.*?<rdf:li[^>]*>([^<]+)</rdf:li>"#,
        ),
    ] {
        if let Ok(re) = Regex::new(pat)
            && let Some(c) = re.captures(&xml)
            && let Some(val) = c.get(1).map(|m| decode_html_entities(m.as_str().trim()))
            && !val.is_empty()
        {
            report.xmp.insert(label.to_owned(), val);
        }
    }
    if xml.contains("c2pa") || xml.contains("ContentCredentials") {
        report
            .xmp
            .insert("C2PA".to_owned(), "Content Credentials present".to_owned());
    }
}

fn enrich_with_ffprobe(path: &Path, report: &mut ForensicMediaReport) {
    let Ok(output) = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            "-show_chapters",
            &path.to_string_lossy(),
        ])
        .output()
    else {
        return;
    };
    if !output.status.success() {
        return;
    }
    let Ok(val) = serde_json::from_slice::<Value>(&output.stdout) else {
        return;
    };
    if let Some(fmt) = val.get("format") {
        if let Some(dur) = fmt.get("duration").and_then(Value::as_str) {
            report
                .container_tags
                .insert("duration_sec".to_owned(), dur.to_owned());
        }
        if let Some(br) = fmt.get("bit_rate").and_then(Value::as_str) {
            report
                .container_tags
                .insert("bit_rate".to_owned(), br.to_owned());
        }
        if let Some(tags) = fmt.get("tags").and_then(Value::as_object) {
            for (k, v) in tags {
                if let Some(s) = v.as_str()
                    && !s.trim().is_empty()
                {
                    report.container_tags.insert(k.clone(), s.trim().to_owned());
                }
            }
        }
    }
    if let Some(streams) = val.get("streams").and_then(Value::as_array) {
        for s in streams.iter().take(6) {
            let stype = s.get("codec_type").and_then(Value::as_str).unwrap_or("?");
            let codec = s.get("codec_name").and_then(Value::as_str).unwrap_or("?");
            let w = s.get("width").and_then(Value::as_u64);
            let h = s.get("height").and_then(Value::as_u64);
            if let (Some(wv), Some(hv)) = (w, h) {
                if report.width.is_none() {
                    report.width = Some(wv as u32);
                }
                if report.height.is_none() {
                    report.height = Some(hv as u32);
                }
                let fps = s
                    .get("avg_frame_rate")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                report
                    .streams
                    .push(format!("{stype}: {codec} {wv}x{hv} ({fps} fps)"));
            } else {
                let sr = s.get("sample_rate").and_then(Value::as_str).unwrap_or("");
                report.streams.push(format!("{stype}: {codec} {sr}"));
            }
        }
    }
}

fn probe_video_duration_secs(path: &Path) -> Option<f64> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            &path.to_string_lossy(),
        ])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|d| d.is_finite() && *d > 0.1)
}

/// Computes a 64-bit perceptual difference hash (`dHash`, 9x8 grayscale horizontal gradient).
pub async fn compute_dhash64(raw_image_bytes: &[u8]) -> Option<u64> {
    let (w, h, rgba) =
        rune::decode_rgba_scaled(raw_image_bytes.to_vec(), 64, rune::ImageLimits::new())
            .await
            .ok()?;
    if w == 0 || h == 0 || rgba.len() < (w as usize * h as usize * 4) {
        return None;
    }
    let mut lum = [[0u32; 9]; 8];
    for (y, row) in lum.iter_mut().enumerate() {
        let sy = ((y * h as usize) / 8).min(h as usize - 1);
        for (x, slot) in row.iter_mut().enumerate() {
            let sx = ((x * w as usize) / 9).min(w as usize - 1);
            let idx = (sy * w as usize + sx) * 4;
            *slot = 299 * u32::from(rgba[idx])
                + 587 * u32::from(rgba[idx + 1])
                + 114 * u32::from(rgba[idx + 2]);
        }
    }
    let mut hash = 0u64;
    let mut bit = 0u32;
    for row in &lum {
        for x in 0..8usize {
            if row[x] > row[x + 1] {
                hash |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    Some(hash)
}

async fn prepare_compact_query_jpeg(path: &Path) -> Option<Vec<u8>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() <= 140 * 1024 && bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some(bytes);
    }
    downscale_jpeg_bytes(&bytes).await.or(Some(bytes))
}

async fn downscale_jpeg_bytes(raw: &[u8]) -> Option<Vec<u8>> {
    let (w, h, rgba) = rune::decode_rgba_scaled(raw.to_vec(), 800, rune::ImageLimits::new())
        .await
        .ok()?;
    if w == 0 || h == 0 {
        return None;
    }
    let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
    }
    rune::encode_jpeg_rgb8(w, h, &rgb, 82).ok()
}

// ============================================================================
// Local Timeline Media Cache Helpers
// ============================================================================

#[must_use]
pub fn timeline_media_root() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".sonic")
        .join("tmp")
        .join("timeline_media")
}

#[must_use]
pub fn research_frames_root() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".sonic")
        .join("tmp")
        .join("research_frames")
}

/// Copies a local image into `~/.sonic/tmp/timeline_media/` with a content-addressed filename.
pub fn stage_local_timeline_copy(src: &Path) -> Result<PathBuf, String> {
    let dir = timeline_media_root();
    std::fs::create_dir_all(&dir).map_err(|e| format!("Failed creating timeline cache: {e}"))?;
    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image")
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(36)
        .collect::<String>();
    let ext = src
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("jpg")
        .to_ascii_lowercase();
    let bytes =
        std::fs::read(src).map_err(|e| format!("Failed reading `{}`: {e}", src.display()))?;
    let hash = &sha256_hex(&bytes)[..10];
    let dst = dir.join(format!("{stem}-{hash}.{ext}"));
    if !dst.is_file() {
        std::fs::write(&dst, &bytes).map_err(|e| format!("Failed writing copy: {e}"))?;
    }
    Ok(dst)
}

fn save_raw_image_to_timeline_tmp(bytes: &[u8], ext: &str) -> Option<PathBuf> {
    let dir = timeline_media_root();
    std::fs::create_dir_all(&dir).ok()?;
    let hash = &sha256_hex(bytes)[..12];
    let dst = dir.join(format!("media-{hash}.{ext}"));
    if !dst.is_file() {
        std::fs::write(&dst, bytes).ok()?;
    }
    Some(dst)
}

fn save_base64_image_to_timeline_tmp(b64: &str, mime: &str) -> Option<PathBuf> {
    let decoded = base64_decode(b64)?;
    let ext = if mime.contains("jpeg") || mime.contains("jpg") {
        "jpg"
    } else if mime.contains("webp") {
        "webp"
    } else {
        "png"
    };
    save_raw_image_to_timeline_tmp(&decoded, ext)
}

// ============================================================================
// Pure Utility Helpers (Zero-Dependency SHA-256, Base64, HTML, Path, URL)
// ============================================================================

fn canonicalize_clean(path: &Path) -> PathBuf {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let raw = abs.to_string_lossy().into_owned();
    PathBuf::from(raw.strip_prefix(r"\\?\").unwrap_or(&raw))
}

fn paths_equal_ci(a: &Path, b: &Path) -> bool {
    #[cfg(windows)]
    {
        a.to_string_lossy()
            .eq_ignore_ascii_case(&b.to_string_lossy())
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

fn path_starts_with_ci(path: &Path, prefix: &Path) -> bool {
    #[cfg(windows)]
    {
        path.to_string_lossy()
            .to_ascii_lowercase()
            .starts_with(&prefix.to_string_lossy().to_ascii_lowercase())
    }
    #[cfg(not(windows))]
    {
        path.starts_with(prefix)
    }
}

fn clip_output(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push_str("\n...[truncated]");
        out
    }
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
}

fn strip_html_to_text(html: &str) -> String {
    let mut cleaned = html.to_owned();
    for pat in [
        r#"(?is)<script[^>]*>.*?</script>"#,
        r#"(?is)<style[^>]*>.*?</style>"#,
        r#"(?is)<noscript[^>]*>.*?</noscript>"#,
        r#"(?is)<[^>]+>"#,
    ] {
        if let Ok(re) = Regex::new(pat) {
            cleaned = re.replace_all(&cleaned, " ").into_owned();
        }
    }
    decode_html_entities(&collapse_ws(&cleaned))
}

fn percent_encode_url(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(char::from(TABLE[((n >> 18) & 63) as usize]));
        out.push(char::from(TABLE[((n >> 12) & 63) as usize]));
        out.push(if chunk.len() > 1 {
            char::from(TABLE[((n >> 6) & 63) as usize])
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            char::from(TABLE[(n & 63) as usize])
        } else {
            '='
        });
    }
    out
}

fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return None;
    }
    let val = |b: u8| -> Option<u32> {
        match b {
            b'A'..=b'Z' => Some(u32::from(b - b'A')),
            b'a'..=b'z' => Some(u32::from(b - b'a' + 26)),
            b'0'..=b'9' => Some(u32::from(b - b'0' + 52)),
            b'+' => Some(62),
            b'/' => Some(63),
            b'=' => Some(0),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for ch in clean.as_chunks::<4>().0 {
        let n = (val(ch[0])? << 18) | (val(ch[1])? << 12) | (val(ch[2])? << 6) | val(ch[3])?;
        out.push(((n >> 16) & 0xFF) as u8);
        if ch[2] != b'=' {
            out.push(((n >> 8) & 0xFF) as u8);
        }
        if ch[3] != b'=' {
            out.push((n & 0xFF) as u8);
        }
    }
    Some(out)
}

fn sha256_file_hex(path: &Path) -> Result<String, std::io::Error> {
    let data = std::fs::read(path)?;
    Ok(sha256_hex(&data))
}

/// Pure FIPS 180-4 SHA-256 hex digest (zero extra crate dependencies).
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_standard_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn parses_external_mcp_configs_stdio_and_http() {
        let sample = r#"{
            "mcpServers": {
                "blender": { "command": "uvx", "args": ["blender-mcp"], "env": {"PORT": "9876"} },
                "browseros": { "serverUrl": "http://127.0.0.1:9010/mcp", "headers": {"X-Test": "1"} },
                "disabled-srv": { "command": "foo", "disabled": true }
            }
        }"#;
        let parsed = parse_mcp_json_servers(sample);
        assert_eq!(parsed.len(), 3);
        let blender = parsed
            .iter()
            .find(|s| s.name == "blender")
            .expect("blender");
        assert!(blender.enabled);
        assert!(matches!(
            blender.transport,
            McpTransportConfig::Stdio { .. }
        ));
        let bos = parsed
            .iter()
            .find(|s| s.name == "browseros")
            .expect("browseros");
        assert!(matches!(
            bos.transport,
            McpTransportConfig::StreamableHttp { .. }
        ));
        let dis = parsed
            .iter()
            .find(|s| s.name == "disabled-srv")
            .expect("disabled");
        assert!(!dis.enabled);
    }

    #[tokio::test]
    async fn extracts_png_chunks_and_dimensions_and_dhash() {
        let tmp = std::env::temp_dir().join(format!(
            "sonic_forensic_test_{}.png",
            uuid::Uuid::new_v4().simple()
        ));
        let mut rgba = vec![0u8; 16 * 16 * 4];
        for y in 0..16 {
            for x in 0..16 {
                let i = (y * 16 + x) * 4;
                rgba[i] = (x * 16) as u8;
                rgba[i + 1] = (y * 16) as u8;
                rgba[i + 2] = 128;
                rgba[i + 3] = 255;
            }
        }
        let mut png = rune::encode_png_rgba8(16, 16, &rgba).expect("encode png");
        // Inject a spec-compliant tEXt chunk (with valid IEEE CRC32) before IEND
        let iend_pos = png.len() - 12;
        let payload = b"parameters\0masterpiece forest cabin";
        let mut crc_input = Vec::with_capacity(4 + payload.len());
        crc_input.extend_from_slice(b"tEXt");
        crc_input.extend_from_slice(payload);
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in &crc_input {
            crc ^= u32::from(b);
            for _ in 0..8 {
                if (crc & 1) != 0 {
                    crc = (crc >> 1) ^ 0xEDB8_8320;
                } else {
                    crc >>= 1;
                }
            }
        }
        crc ^= 0xFFFF_FFFF;
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        chunk.extend_from_slice(&crc_input);
        chunk.extend_from_slice(&crc.to_be_bytes());
        png.splice(iend_pos..iend_pos, chunk);
        std::fs::write(&tmp, &png).expect("write");

        let rep = inspect_media_forensics(&tmp).await.expect("inspect");
        assert_eq!(rep.format, "PNG");
        assert_eq!(rep.width, Some(16));
        assert_eq!(rep.height, Some(16));
        assert!(rep.dhash64.is_some());
        assert_eq!(
            rep.text_chunks.get("parameters").map(String::as_str),
            Some("masterpiece forest cabin")
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn extracts_html_og_jsonld_and_media_urls() {
        let html = r#"
            <html><head>
              <title>Forest Cabin — ArtStation</title>
              <link rel="canonical" href="https://www.artstation.com/artwork/abc123" />
              <meta property="og:title" content="Forest Cabin by Jane Artist" />
              <meta property="og:image" content="https://cdna.artstation.com/p/assets/images/cabin.jpg" />
              <script type="application/ld+json">{"@type":"VisualArtwork","name":"Forest Cabin","creator":{"name":"Jane Artist"},"datePublished":"2021-07-06"}</script>
            </head><body><main><h1>Forest Cabin</h1><p>Painted in 2021.</p></main></body></html>
        "#;
        let rep = extract_html_page_metadata(
            "https://www.artstation.com/artwork/abc123",
            200,
            "text/html",
            html,
            2000,
        );
        assert!(rep.contains("Forest Cabin — ArtStation"));
        assert!(rep.contains("https://www.artstation.com/artwork/abc123"));
        assert!(rep.contains("Jane Artist"));
        assert!(rep.contains("https://cdna.artstation.com/p/assets/images/cabin.jpg"));
    }

    #[test]
    fn detects_research_intent_and_markdown_embeds_and_links() {
        assert!(detect_research_or_identification_intent(
            "reverse image search this painting and find the source",
            false
        ));
        assert!(detect_research_or_identification_intent(
            "drive Blender via MCP to rotate the cube",
            false
        ));
        let tmp =
            std::env::temp_dir().join(format!("sonic_embed_{}.jpg", uuid::Uuid::new_v4().simple()));
        std::fs::write(&tmp, b"fake").expect("write");
        let md = format!(
            "Found source: [ArtStation Original](https://www.artstation.com/artwork/xyz)\n\n![Copy]({})",
            tmp.display()
        );
        let embeds = extract_markdown_image_embeds(&md);
        assert_eq!(embeds.len(), 1);
        assert_eq!(embeds[0].alt, "Copy");
        let links = extract_markdown_http_links(&md);
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].1, "https://www.artstation.com/artwork/xyz");
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn parses_similar_image_sources_and_anti_stall_loop_heuristics() {
        // 1. Similar images intent detection
        assert!(detect_similar_images_intent(
            "Look up this image and show me images similar to the one I gave you",
            true
        ));
        assert!(detect_similar_images_intent(
            "Show me images of a similar cyberpunk watercolor style",
            false
        ));
        assert!(!detect_similar_images_intent(
            "Explain how Rust lifetimes work",
            false
        ));

        // 2. Bing HTML murl/purl parser
        let bing_html = r#"<a class="iusc" m="{&quot;murl&quot;:&quot;https://cdn.example.com/art1.jpg&quot;,&quot;purl&quot;:&quot;https://artstation.com/artwork/1&quot;,&quot;t&quot;:&quot;Crimson Knight&quot;}"></a>"#;
        let bing_items = parse_bing_image_candidates(bing_html, 5);
        assert_eq!(bing_items.len(), 1);
        assert_eq!(bing_items[0].title, "Crimson Knight");
        assert_eq!(bing_items[0].image_url, "https://cdn.example.com/art1.jpg");
        assert_eq!(bing_items[0].source_url, "https://artstation.com/artwork/1");

        // 3. Openverse JSON parser
        let ov_json = serde_json::json!({
            "results": [{
                "title": "Oil Sunset",
                "url": "https://img.example.org/sunset.jpg",
                "foreign_landing_url": "https://flickr.com/photos/sunset"
            }]
        });
        let ov_items = parse_openverse_image_candidates(&ov_json, 5);
        assert_eq!(ov_items.len(), 1);
        assert_eq!(ov_items[0].title, "Oil Sunset");
        assert_eq!(ov_items[0].source_url, "https://flickr.com/photos/sunset");

        // 4. Wikimedia Commons JSON parser
        let wm_json = serde_json::json!({
            "query": {
                "pages": {
                    "101": {
                        "title": "File:Starry_Night.jpg",
                        "imageinfo": [{
                            "url": "https://upload.wikimedia.org/Starry_Night.jpg",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Starry_Night.jpg",
                            "mime": "image/jpeg"
                        }]
                    }
                }
            }
        });
        let wm_items = parse_wikimedia_image_candidates(&wm_json, 5);
        assert_eq!(wm_items.len(), 1);
        assert_eq!(wm_items[0].title, "Starry_Night.jpg");

        // 5. Sidecar metadata round-trip + embed source_url attachment
        let tmp = std::env::temp_dir().join(format!(
            "sonic_sidecar_{}.jpg",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::write(&tmp, b"\xFF\xD8\xFF\xE0fake").expect("write");
        write_timeline_media_sidecar(
            &tmp,
            &TimelineMediaSidecar {
                title: Some("Red Witch Study".to_owned()),
                source_url: Some("https://www.artstation.com/artwork/lVY1zG".to_owned()),
                image_url: Some("https://cdna.artstation.com/red.jpg".to_owned()),
                width: Some(1920),
                height: Some(1080),
                format: Some("JPEG".to_owned()),
                sha256_short: Some("abcdef0123456789".to_owned()),
            },
        );
        let embeds = extract_markdown_image_embeds(&format!("![]({})", tmp.display()));
        assert_eq!(embeds.len(), 1);
        assert_eq!(embeds[0].alt, "Red Witch Study");
        assert_eq!(
            embeds[0].source_url.as_deref(),
            Some("https://www.artstation.com/artwork/lVY1zG")
        );
        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(sidecar_path_for(&tmp));

        // 6. Anti-stall narration detection & multi-format tool-call parser
        let stall = crate::daemon_client::detect_stalled_tool_intent(
            "I can use the web tool and find_similar_images to look up visually similar paintings for you.",
            "look up this image and show me similar images",
            0,
            true,
        );
        assert!(
            stall.is_some(),
            "Expected stall detection on narrated tool plan"
        );

        let clean = crate::daemon_client::detect_stalled_tool_intent(
            "Rust ownership guarantees memory safety at compile time through three core rules...",
            "explain rust ownership",
            0,
            false,
        );
        assert!(clean.is_none());

        let fenced = crate::opencode_parity::parse_all_tool_calls(
            "```json\n{\"name\": \"find_similar_images\", \"arguments\": {\"query\": \"dark fantasy oil portrait\", \"count\": 6}}\n```",
        );
        assert_eq!(fenced.len(), 1);
        assert_eq!(fenced[0].name, "find_similar_images");

        let bare = crate::opencode_parity::parse_all_tool_calls(
            "call:find_similar_images{\"query\": \"moody watercolor forest\", \"count\": 4}",
        );
        assert_eq!(bare.len(), 1);
        assert_eq!(bare[0].name, "find_similar_images");
    }

    #[tokio::test]
    async fn timeline_renders_inline_image_copy_and_live_reverse_search_e2e() {
        use crate::inbox::{TimelineEntry, TimelineEntryKind};
        use crate::sandbox_tools::{
            TurnPromptContext, build_thread_chat_messages_with_context,
            execute_sandboxed_tool_with_context,
        };
        use crate::state::SonicLinuxApp;
        use crate::views::workbench_view;
        use rune::{Env, Runtime};

        // 1. Always verify deterministic timeline rendering of inline GPU image + clickable source link.
        let tmp_img = std::env::temp_dir().join(format!(
            "sonic_tl_img_{}.png",
            uuid::Uuid::new_v4().simple()
        ));
        let rgba = vec![80u8; 32 * 32 * 4];
        let png = rune::encode_png_rgba8(32, 32, &rgba).expect("encode");
        std::fs::write(&tmp_img, &png).expect("write");

        let ws = std::env::temp_dir();
        let mut app = SonicLinuxApp::new_headless(ws.clone());
        app.home_landing = false;
        if let Some(thr) = app.inbox.selected_mut() {
            thr.timeline.push(TimelineEntry {
                id: "tl-img-test".to_owned(),
                timestamp: "01:55".to_owned(),
                kind: TimelineEntryKind::AssistantReply {
                    tok_per_sec_tenths: Some(925),
                },
                body: format!(
                    "Source verified: [Original Artwork](https://www.artstation.com/artwork/example)\n\n![Verified Copy]({})",
                    tmp_img.display()
                ),
                collapsed: false,
                attachments: Vec::new(),
            });
        }
        let mut rt = Runtime::new(app, workbench_view, (1440.0, 900.0), Env::new(true, 1.0));
        rt.frame(0.0);
        assert!(rt.presented("a-img-tl-img-test-0").is_some());
        assert!(rt.presented("a-link-tl-img-test-0").is_some());
        assert!(rt.presented("a-link-tl-img-test-open-0").is_some());
        assert!(rt.presented("a-link-tl-img-test-copy-0").is_some());

        // Click the inline timeline image card just like a real user to open the GPU Image Viewer!
        let (ix, iy) = rt
            .find("a-img-hit-tl-img-test-0")
            .expect("timeline image click target should be present");
        rt.pointer_down(ix, iy);
        rt.pointer_up(ix, iy);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.image_viewer.open);
        assert!(rt.presented("sonic-image-viewer-shell").is_some());

        // Exercise zoom, rotate, flip, inspector drawer, and close inside the Image Viewer
        rt.state.viewer_zoom_in();
        rt.state.viewer_rotate_cw();
        rt.state.viewer_toggle_flip_h();
        rt.state.viewer_toggle_inspector();
        rt.invalidate();
        rt.frame(1.0 / 60.0);
        assert!(rt.presented("imgv-inspector-pane").is_some());
        assert!(rt.presented("imgv-act-open-source").is_some());
        assert!(rt.presented("imgv-act-find-similar").is_some());
        // Click the real Close button inside the Image Viewer and verify it unmounts cleanly
        let (cx, cy) = rt
            .find("imgv-close")
            .expect("image viewer close button should be present");
        rt.pointer_down(cx, cy);
        rt.pointer_up(cx, cy);
        rt.frame(1.0 / 60.0);
        rt.frame(0.5);
        assert!(!rt.state.image_viewer.open);
        assert!(rt.find("sonic-image-viewer-shell").is_none());
        let _ = std::fs::remove_file(&tmp_img);

        // 2. Optional live E2E test against real local sonic-server + live BrowserOS MCP when requested.
        let Ok(target_img) = std::env::var("SONIC_LIVE_REVERSE_IMAGE") else {
            return;
        };
        let target_path = PathBuf::from(&target_img);
        assert!(
            target_path.is_file(),
            "SONIC_LIVE_REVERSE_IMAGE file does not exist: {}",
            target_path.display()
        );

        let policy = ThreadSandboxPolicy {
            network: ThreadNetworkPolicy::FullInternet,
            ..ThreadSandboxPolicy::default()
        };
        let http = reqwest::Client::new();
        let prompt = format!(
            "Reverse image search \"{}\" — find the original source, include a clickable link to the source, and print a copy of the image in the timeline chat.",
            target_path.display()
        );
        let media_paths = extract_media_paths_from_text(&prompt);
        assert!(
            !media_paths.is_empty(),
            "Expected media path extracted from prompt"
        );
        let bos_det = enrich_browseros_mcp_live(detect_browsers()).await;
        let bos_url = bos_det
            .browseros_mcp
            .as_ref()
            .filter(|b| b.running)
            .map(|b| b.mcp_url.clone());

        let tool_ctx = ToolExecutionContext {
            browseros_mcp_url: bos_url.clone(),
            browseros_mcp_enabled: true,
            attached_media_paths: media_paths.clone(),
            ..ToolExecutionContext::default()
        };
        let discovered = discover_all_mcp_servers(&[], &ws, bos_url.as_deref(), true);
        let turn_ctx = TurnPromptContext {
            enable_thinking: false,
            browseros_mcp_status: bos_url
                .as_ref()
                .map(|u| format!("BrowserOS running at {u}")),
            mcp_servers_summary: summarize_mcp_servers_for_prompt(&discovered),
            research_intent_detected: detect_research_or_identification_intent(&prompt, true),
            media_paths_hint: media_paths
                .iter()
                .map(|p| p.display().to_string())
                .collect(),
            ..TurnPromptContext::default()
        };

        let user_timeline = vec![TimelineEntry {
            id: "u-live".to_owned(),
            timestamp: "02:00".to_owned(),
            kind: TimelineEntryKind::UserPrompt,
            body: prompt.clone(),
            collapsed: false,
            attachments: Vec::new(),
        }];
        let mut messages =
            build_thread_chat_messages_with_context(&user_timeline, &policy, &ws, &turn_ctx);

        // Query live local sonic-server model list
        let models_resp: Value = http
            .get("http://127.0.0.1:11435/v1/models")
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .expect("sonic-server reachable")
            .json()
            .await
            .expect("models json");
        let model_id = models_resp
            .pointer("/data/0/id")
            .and_then(Value::as_str)
            .unwrap_or("local")
            .to_owned();

        let mut final_reply = String::new();
        let mut tools_called = Vec::new();
        for _step in 0..8 {
            let req = sonic_protocol::ChatCompletionRequest {
                model: model_id.clone(),
                messages: messages.clone(),
                tools: None,
                tool_choice: None,
                temperature: Some(0.0),
                top_p: Some(0.95),
                max_tokens: Some(1536),
                stream: Some(false),
                stop: None,
                seed: Some(42),
                kv_prefix_slot: None,
                enable_thinking: Some(false),
            };
            let resp: Value = http
                .post("http://127.0.0.1:11435/v1/chat/completions")
                .timeout(Duration::from_secs(120))
                .json(&req)
                .send()
                .await
                .expect("chat completion ok")
                .json()
                .await
                .expect("chat json");
            let content = resp
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let calls = crate::opencode_parity::parse_all_tool_calls(&content);
            if calls.is_empty() {
                final_reply = content;
                break;
            }
            messages.push(sonic_protocol::ChatMessage {
                role: sonic_protocol::ChatRole::Assistant,
                content: Some(sonic_protocol::MessageContent::Text(content)),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            });
            let mut results_block = String::new();
            for call in calls {
                tools_called.push(call.name.clone());
                let outcome =
                    execute_sandboxed_tool_with_context(&call, &policy, &ws, &http, &tool_ctx)
                        .await;
                eprintln!(
                    "[LIVE_TOOL] {} ({}) ok={} {}ms:\n{}\n",
                    outcome.tool_name,
                    outcome.target,
                    outcome.exit_ok,
                    outcome.duration_ms,
                    clip_output(&outcome.output, 1500)
                );
                results_block.push_str(&format!(
                    "<tool_result name=\"{}\" ok=\"{}\">\n{}\n</tool_result>\n",
                    outcome.tool_name, outcome.exit_ok, outcome.output
                ));
            }
            messages.push(sonic_protocol::ChatMessage {
                role: sonic_protocol::ChatRole::User,
                content: Some(sonic_protocol::MessageContent::Text(results_block)),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            });
        }

        eprintln!("[LIVE_MODEL_TOOLS] {:?}", tools_called);
        eprintln!("[LIVE_MODEL_FINAL_REPLY]\n{}\n", final_reply);
        assert!(
            !tools_called.is_empty(),
            "Model should have invoked research tools!"
        );
        let links = extract_markdown_http_links(&final_reply);
        let embeds = extract_markdown_image_embeds(&final_reply);
        eprintln!("[LIVE_LINKS] {:?}", links);
        eprintln!("[LIVE_EMBEDS] {:?}", embeds);
        assert!(!links.is_empty(), "Final reply must include a source link!");
        assert!(
            !embeds.is_empty(),
            "Final reply must embed an image copy in timeline chat!"
        );

        // Render live timeline screenshot if requested!
        if let Ok(shot_path) = std::env::var("SONIC_LIVE_REVERSE_PNG") {
            let mut live_app = SonicLinuxApp::new_headless(ws.clone());
            live_app.home_landing = false;
            if let Some(thr) = live_app.inbox.selected_mut() {
                thr.title = "Reverse Image Lookup — f175004920.jpg".to_owned();
                thr.timeline.clear();
                thr.timeline.push(TimelineEntry {
                    id: "u-1".to_owned(),
                    timestamp: "02:00".to_owned(),
                    kind: TimelineEntryKind::UserPrompt,
                    body: prompt,
                    collapsed: false,
                    attachments: vec![crate::sandbox_tools::prepare_turn_attachment(&target_path)],
                });
                thr.timeline.push(TimelineEntry {
                    id: "a-1".to_owned(),
                    timestamp: "02:00".to_owned(),
                    kind: TimelineEntryKind::AssistantReply {
                        tok_per_sec_tenths: Some(1120),
                    },
                    body: final_reply,
                    collapsed: false,
                    attachments: Vec::new(),
                });
            }
            // Pre-decode and strongly retain embedded timeline images so the GPU frame paints them immediately!
            let att_img = live_app.load_timeline_image(&target_path, 260.0);
            let _ = att_img.wait();
            for emb in &embeds {
                let img = live_app.load_timeline_image(&emb.path, 460.0);
                let _ = img.wait();
            }
            let _ = crate::render_app_screenshot(live_app, Path::new(&shot_path));
        }
    }

    /// Live behavioral monitor exercising Sonic's exact MCP integration against BrowserOS
    /// (`http://127.0.0.1:9010/mcp`): discovery, persistent session reuse, browsing,
    /// seeing (`page.screenshot` + `neo.annotatedScreenshot` + `ariaSnapshot` + `readMarkdown`),
    /// scrolling (`mouse.wheel`), and full interaction (fill, click, navigation, back, cleanup).
    #[tokio::test]
    async fn live_browseros_mcp_full_behavior_monitor() {
        if std::env::var("SONIC_LIVE_BROWSEROS").is_err() {
            return;
        }
        use crate::sandbox_tools::{ParsedToolCall, execute_sandboxed_tool_with_context};

        let ws = std::env::temp_dir();
        let http = reqwest::Client::new();
        let policy = ThreadSandboxPolicy {
            network: ThreadNetworkPolicy::FullInternet,
            ..ThreadSandboxPolicy::default()
        };
        let pool = std::sync::Arc::new(McpSessionPool::new());
        let tool_ctx = ToolExecutionContext {
            browseros_mcp_url: Some("http://127.0.0.1:9010/mcp".to_owned()),
            browseros_mcp_enabled: true,
            mcp_pool: pool,
            ..ToolExecutionContext::default()
        };

        let run_tool = |name: &str, args: Value| {
            let call = ParsedToolCall {
                name: name.to_owned(),
                arguments: args,
                raw_block: String::new(),
            };
            let policy_c = policy.clone();
            let ws_c = ws.clone();
            let http_c = http.clone();
            let ctx_c = tool_ctx.clone();
            async move {
                execute_sandboxed_tool_with_context(&call, &policy_c, &ws_c, &http_c, &ctx_c).await
            }
        };

        // 1. Discover & list tools via Sonic's MCP client
        let srv_out = run_tool("mcp_list_servers", json!({})).await;
        eprintln!(
            "[BOS_MON 1/7 mcp_list_servers] ok={} {}ms\n{}\n",
            srv_out.exit_ok, srv_out.duration_ms, srv_out.output
        );
        assert!(srv_out.exit_ok);
        assert!(srv_out.output.contains("browseros-neo"));

        let tools_out = run_tool("mcp_list_tools", json!({ "server": "browseros-neo" })).await;
        eprintln!(
            "[BOS_MON 2/7 mcp_list_tools] ok={} {}ms\n{}\n",
            tools_out.exit_ok,
            tools_out.duration_ms,
            clip_output(&tools_out.output, 1600)
        );
        assert!(tools_out.exit_ok);
        assert!(tools_out.output.contains("run"));

        // 2. Browse: create named task, open Wikipedia Rust page, read title + ariaSnapshot + markdown
        let browse_code = r#"
const task = await neo.createTask('sonic-mcp-monitor');
const page = await task.newPage();
await page.goto('https://en.wikipedia.org/wiki/Rust_(programming_language)', { waitUntil: 'domcontentloaded', timeout: 25000 });
await page.waitForTimeout(800);
const title = await page.title();
const url = page.url();
const scrollBefore = await page.evaluate(() => ({ y: window.scrollY, docH: document.documentElement.scrollHeight, vpH: window.innerHeight }));
const aria = await page.ariaSnapshot({ urls: true });
const md = await neo.readMarkdown({ page });
return {
  taskId: task.id,
  tabId: page.tabId,
  title,
  url,
  scrollBefore,
  ariaChars: String(aria || '').length,
  ariaSample: String(aria || '').slice(0, 400),
  mdChars: typeof md === 'string' ? md.length : JSON.stringify(md || '').length
};
"#;
        let browse_out = run_tool("browseros_run", json!({ "code": browse_code })).await;
        eprintln!(
            "[BOS_MON 3/7 browse+aria+markdown] ok={} {}ms\n{}\n",
            browse_out.exit_ok, browse_out.duration_ms, browse_out.output
        );
        assert!(browse_out.exit_ok, "browse failed: {}", browse_out.output);
        assert!(browse_out.output.contains("Rust (programming language)"));

        // 3. See: capture raw page.screenshot() AND neo.annotatedScreenshot({ page }) on SAME persistent session!
        let shot_out = run_tool(
            "browseros_run",
            json!({ "code": "return await page.screenshot();" }),
        )
        .await;
        eprintln!(
            "[BOS_MON 4/7 see:page.screenshot] ok={} {}ms\n{}\n",
            shot_out.exit_ok, shot_out.duration_ms, shot_out.output
        );
        assert!(shot_out.exit_ok, "screenshot failed: {}", shot_out.output);
        let shot_embeds = extract_markdown_image_embeds(&shot_out.output);
        assert!(
            !shot_embeds.is_empty(),
            "Expected saved PNG screenshot from browseros_run, got: {}",
            shot_out.output
        );
        let shot_info = inspect_image_quick_info(&shot_embeds[0].path);
        eprintln!(
            "[BOS_MON 4/7 screenshot_meta] path={} fmt={} dims={:?}x{:?} bytes={}",
            shot_embeds[0].path.display(),
            shot_info.format,
            shot_info.width,
            shot_info.height,
            shot_info.size_bytes
        );
        assert!(shot_info.size_bytes > 5_000);

        let ann_out = run_tool(
            "browseros_run",
            json!({ "code": "return await neo.annotatedScreenshot({ page });" }),
        )
        .await;
        eprintln!(
            "[BOS_MON 5/7 see:annotatedScreenshot] ok={} {}ms\n{}\n",
            ann_out.exit_ok,
            ann_out.duration_ms,
            clip_output(&ann_out.output, 1200)
        );
        assert!(
            ann_out.exit_ok,
            "annotatedScreenshot failed: {}",
            ann_out.output
        );
        let ann_embeds = extract_markdown_image_embeds(&ann_out.output);
        assert!(
            !ann_embeds.is_empty(),
            "Expected saved annotated screenshot image"
        );

        // 4. Scroll: mouse.wheel(0, 900) on the SAME persistent tab, verify scrollY moved + delta snapshot + screenshot!
        let scroll_code = r#"
const beforeY = await page.evaluate(() => window.scrollY);
await page.mouse.wheel(0, 900);
await page.waitForTimeout(600);
const afterWheelY = await page.evaluate(() => window.scrollY);
if (afterWheelY === beforeY) {
  await page.evaluate(() => window.scrollBy(0, 900));
  await page.waitForTimeout(300);
}
const finalY = await page.evaluate(() => window.scrollY);
const deltaAria = await page.ariaSnapshot({ delta: true });
return { url: page.url(), beforeY, afterWheelY, finalY, deltaChars: String(deltaAria || '').length };
"#;
        let scroll_out = run_tool("browseros_run", json!({ "code": scroll_code })).await;
        eprintln!(
            "[BOS_MON 6/7 scroll+delta] ok={} {}ms\n{}\n",
            scroll_out.exit_ok, scroll_out.duration_ms, scroll_out.output
        );
        assert!(scroll_out.exit_ok, "scroll failed: {}", scroll_out.output);

        let post_scroll_shot = run_tool(
            "browseros_run",
            json!({ "code": "return await page.screenshot();" }),
        )
        .await;
        let post_scroll_embeds = extract_markdown_image_embeds(&post_scroll_shot.output);
        eprintln!(
            "[BOS_MON 6/7 post_scroll_shot] ok={} embeds={:?}",
            post_scroll_shot.exit_ok,
            post_scroll_embeds
                .iter()
                .map(|e| e.path.display().to_string())
                .collect::<Vec<_>>()
        );

        // 5. Interact in full: reveal & fill Wikipedia's responsive search input, press Enter,
        //    verify navigation to WebAssembly, goBack() to Rust, and cleanly close the test tab!
        let interact_code = r#"
const startUrl = page.url();
await page.evaluate(() => window.scrollTo(0, 0));
await page.waitForTimeout(250);
let interactionMode = 'search_toggle_fill_and_enter';
const searchToggle = page.locator('a.search-toggle, a[title*="Search Wikipedia"], button[aria-label*="Search"]').first();
if (await searchToggle.count() > 0 && await searchToggle.isVisible().catch(() => false)) {
  await searchToggle.click({ timeout: 5000 });
  await page.waitForTimeout(400);
}
const searchInput = page.locator('input[name="search"]:visible, #searchInput:visible').first();
if (await searchInput.count() > 0) {
  await searchInput.fill('WebAssembly', { timeout: 6000 });
  await page.waitForTimeout(300);
  await page.keyboard.press('Enter');
  await page.waitForTimeout(2400);
} else {
  interactionMode = 'link_click';
  const link = page.locator('#mw-content-text a[href^="/wiki/"]:visible').first();
  await link.click({ timeout: 6000 });
  await page.waitForTimeout(2000);
}
const navigatedUrl = page.url();
const navigatedTitle = await page.title();
await page.goBack({ waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {});
await page.waitForTimeout(700);
const backUrl = page.url();
const backTitle = await page.title();
const groups = await neo.listTabGroups().catch(() => []);
await page.close().catch(() => {});
return { interactionMode, startUrl, navigatedUrl, navigatedTitle, backUrl, backTitle, tabGroupsCount: Array.isArray(groups) ? groups.length : 0 };
"#;
        let interact_out = run_tool("browseros_run", json!({ "code": interact_code })).await;
        eprintln!(
            "[BOS_MON 7/7 interact+nav+back+close] ok={} {}ms\n{}\n",
            interact_out.exit_ok, interact_out.duration_ms, interact_out.output
        );
        assert!(
            interact_out.exit_ok,
            "interaction failed: {}",
            interact_out.output
        );
        assert!(
            interact_out.output.contains("WebAssembly"),
            "Expected navigation to WebAssembly after typing into search box + Enter"
        );
    }
}
