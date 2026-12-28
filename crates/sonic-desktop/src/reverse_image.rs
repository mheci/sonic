//! 1000X Parallel Multi-Engine Reverse Image Search & Perceptual Verification Engine.
//!
//! Replaces sequential single-tab lookups with a 4-stage parallel forensic pipeline:
//! 1. **Instant Forensics & Smart Provenance (<15ms)**: SHA-256, dual 64-bit perceptual dHash
//!    (normal + horizontally mirrored), EXIF/XMP/PNG/SD/ComfyUI/C2PA inspection, smart filename
//!    ID extraction (Pixiv/DeviantArt/MD5), and 24h SHA-256 disk result cache.
//! 2. **8-Engine True Parallel Visual Fan-Out**:
//!    - BrowserOS Multi-Tab `Promise.all` (persistent `McpSessionPool`, anti-CAPTCHA compliant):
//!      **Google Lens** (Exact + Visual matches + entity heading), **Yandex Images** (Sites +
//!      Other sizes + Tags + Similar), **Bing Visual Search** (Pages + Best guess + Similar),
//!      and **TinEye** (Exact matches + earliest crawl date).
//!    - Concurrent Direct HTTP Visual Engines (work even without BrowserOS!):
//!      **SauceNAO** (zero-key multipart upload or `SAUCENAO_API_KEY` JSON API),
//!      **Trace.moe** (anime/video frame + timestamp), **IQDB** (booru multipart upload),
//!      and **Deep Web Search** (Exa + Brave + Bing cross-check on clues/hints).
//! 3. **Cross-Engine Consensus Fusion + Perceptual dHash Verification**:
//!    - Canonicalizes & deduplicates URLs across all 8 engines.
//!    - Enriches top 3 candidates in parallel (`og:title`, `og:image`, JSON-LD creator/date).
//!    - Downloads candidate preview images and computes 64-bit perceptual dHash Hamming distance
//!      against normal & mirrored query hashes to mathematically verify exact visual matches.
//!    - Scores candidates 0–100 combining exact-match signals, cross-engine consensus, creator
//!      authority tier (ArtStation/Pixiv/DeviantArt/Cara/Behance/Wikimedia > social > mirrors),
//!      similarity %, and perceptual dHash verification.
//! 4. **Timeline & Image Viewer Gallery Staging**:
//!    - Writes `.meta.json` sidecar linking the staged image directly to the verified primary
//!      source URL, and optionally stages top visually similar matches into Sonic's timeline.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::inbox::{ThreadNetworkPolicy, ThreadSandboxPolicy};
use crate::mcp_research::{
    SimilarImageCandidate, TimelineMediaSidecar, base64_encode, call_browseros_persistent,
    check_media_read_allowed, clip_output, compute_dhash64, decode_html_entities,
    download_and_stage_candidate, downscale_jpeg_bytes, format_mcp_tool_result,
    inspect_media_forensics, percent_encode_url, prepare_compact_query_jpeg,
    resolve_live_browseros_url, save_raw_image_to_timeline_tmp, sha256_hex,
    stage_local_timeline_copy, write_timeline_media_sidecar,
};
use crate::opencode_parity::run_sandboxed_web_search;
use crate::sandbox_tools::{
    ParsedToolCall, ToolExecutionContext, ToolExecutionOutcome, check_network_host_allowed,
};
use crate::web_search::decode_bing_redirect_url;

const BROWSER_UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36";

/// Raw match emitted by any single reverse-search engine before consensus fusion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineMatch {
    pub engine: String,
    pub url: String,
    pub title: String,
    pub is_exact: bool,
    pub similarity_pct: Option<f32>,
    pub image_url: Option<String>,
    pub creator: Option<String>,
    pub date_hint: Option<String>,
}

/// Per-engine telemetry recorded during a reverse image search run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineTelemetry {
    pub engine: String,
    pub status: String,
    pub match_count: usize,
    pub elapsed_ms: u64,
}

/// Perceptual visual verification verdict comparing a candidate page's image to the query image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisualMatchVerdict {
    ExactVerified,
    CropOrReencodeVerified,
    NearVisualMatch,
    DifferentVisual,
    Unverified,
}

impl VisualMatchVerdict {
    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::ExactVerified => "VERIFIED EXACT VISUAL MATCH",
            Self::CropOrReencodeVerified => "VERIFIED VISUAL MATCH (crop/re-encode)",
            Self::NearVisualMatch => "NEAR VISUAL MATCH",
            Self::DifferentVisual => "DIFFERENT VISUAL / CROP",
            Self::Unverified => "unverified thumbnail",
        }
    }

    #[must_use]
    pub const fn score_delta(self) -> i32 {
        match self {
            Self::ExactVerified => 28,
            Self::CropOrReencodeVerified => 16,
            Self::NearVisualMatch => 5,
            Self::DifferentVisual => -8,
            Self::Unverified => 0,
        }
    }
}

/// Cross-engine fused & scored candidate source.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FusedReverseMatch {
    pub url: String,
    pub title: String,
    pub engines: Vec<String>,
    pub is_exact: bool,
    pub similarity_pct: Option<f32>,
    pub creator: Option<String>,
    pub published_date: Option<String>,
    pub image_url: Option<String>,
    pub authority_tier: u8,
    pub dhash_distance: Option<u32>,
    pub visual_verdict: VisualMatchVerdict,
    pub confidence_score: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedReverseReport {
    cached_at_unix: u64,
    report: String,
}

/// Resolved reference-image input (either an existing local file or a validated `http(s)://` URL).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResolvedImageInput {
    LocalPath(String),
    PublicUrl(String),
}

fn is_valid_http_image_url(s: &str) -> bool {
    let trimmed = s.trim();
    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        return false;
    }
    url::Url::parse(trimmed)
        .ok()
        .and_then(|u| u.host_str().map(|h| !h.is_empty() && h.contains('.')))
        .unwrap_or(false)
}

fn newest_existing_attached_media(ctx: &ToolExecutionContext) -> Option<String> {
    ctx.attached_media_paths
        .iter()
        .find(|p| p.is_file())
        .map(|p| p.to_string_lossy().into_owned())
}

/// Validates and resolves `path` / `url` arguments for image lookup tools.
///
/// - Rejects hallucinated non-URL placeholders like `"image.jpg"` when passed in `url` or `path`.
/// - Automatically resolves missing or placeholder paths to the latest attached media file in the
///   session (`ctx.attached_media_paths`), preventing bogus `url=image.jpg` browser lookups.
pub(crate) fn resolve_reference_image_input(
    raw_path: Option<&str>,
    raw_url: Option<&str>,
    workspace_root: &Path,
    ctx: &ToolExecutionContext,
) -> Result<ResolvedImageInput, String> {
    // 1. Valid explicit http(s):// URL takes priority when no local path was given.
    if let Some(u) = raw_url
        && is_valid_http_image_url(u)
    {
        return Ok(ResolvedImageInput::PublicUrl(u.trim().to_owned()));
    }
    if let Some(p) = raw_path
        && is_valid_http_image_url(p)
    {
        return Ok(ResolvedImageInput::PublicUrl(p.trim().to_owned()));
    }

    // 2. Explicit local path candidate (also catches models passing a local path or filename inside `url`).
    let path_cand = raw_path
        .or(raw_url)
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(p) = path_cand {
        let pb = Path::new(p);
        if pb.is_file() {
            return Ok(ResolvedImageInput::LocalPath(p.to_owned()));
        }
        let joined = workspace_root.join(pb);
        if joined.is_file() {
            return Ok(ResolvedImageInput::LocalPath(
                joined.to_string_lossy().into_owned(),
            ));
        }
        // Check if `p` matches the filename of an attached media file in this session.
        let p_fname = pb.file_name().and_then(|n| n.to_str());
        if let Some(fname) = p_fname
            && let Some(matched) = ctx.attached_media_paths.iter().find(|att| {
                att.is_file()
                    && att
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.eq_ignore_ascii_case(fname))
            })
        {
            return Ok(ResolvedImageInput::LocalPath(
                matched.to_string_lossy().into_owned(),
            ));
        }
        // Hallucinated placeholder like "image.jpg" / "attached_image.png" -> auto-bind session attachment!
        if let Some(attached) = newest_existing_attached_media(ctx) {
            return Ok(ResolvedImageInput::LocalPath(attached));
        }
        return Err(format!(
            "No reference image file found for `{p}` (it does not exist on disk, is not a valid `http(s)://` URL, and no image is attached to this session yet). Do NOT retry with guessed filenames like `image.jpg` — ask the user to attach the image using the `+` button, `Ctrl+V`, or `Ctrl+Shift+V`."
        ));
    }

    // 3. Neither path nor url provided -> auto-use latest attached media in session.
    if let Some(attached) = newest_existing_attached_media(ctx) {
        return Ok(ResolvedImageInput::LocalPath(attached));
    }

    Err(
        "No image is attached to this session and neither `path` nor a valid `http(s)://` `url` was provided. Ask the user to attach the reference image using the `+` button, `Ctrl+V`, or `Ctrl+Shift+V`."
            .to_owned(),
    )
}

/// Main entry point for Sonic's upgraded 1000X `reverse_image_search` tool.
pub async fn exec_reverse_image_search_1000x(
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
    let refresh_cache = call
        .arguments
        .get("refresh")
        .or_else(|| call.arguments.get("no_cache"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let include_similar = call
        .arguments
        .get("include_similar")
        .and_then(Value::as_bool)
        .unwrap_or(true);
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

    let resolved = match resolve_reference_image_input(raw_path, raw_url, workspace_root, ctx) {
        Ok(r) => r,
        Err(msg) => {
            return ToolExecutionOutcome {
                tool_name: "reverse_image_search".to_owned(),
                target: raw_path.or(raw_url).unwrap_or("<no image>").to_owned(),
                allowed: false,
                exit_ok: false,
                output: msg,
                duration_ms: t0.elapsed().as_millis() as u64,
            };
        }
    };
    let (effective_path_owned, effective_url_owned): (Option<String>, Option<String>) =
        match resolved {
            ResolvedImageInput::LocalPath(p) => (Some(p), None),
            ResolvedImageInput::PublicUrl(u) => (None, Some(u)),
        };
    let effective_path = effective_path_owned.as_deref();
    let raw_url = effective_url_owned.as_deref();

    let use_all = requested_engines.is_empty() || requested_engines.iter().any(|e| e == "all");
    let want_engine = |name: &str| use_all || requested_engines.iter().any(|e| e == name);

    let target_label = effective_path.or(raw_url).unwrap_or("image").to_owned();
    let mut local_path: Option<PathBuf> = None;
    let mut timeline_copy: Option<PathBuf> = None;
    let mut raw_image_bytes: Option<Vec<u8>> = None;
    let mut sha256_full = String::new();
    let mut forensic_summary = String::new();
    let mut forensic_clues: Vec<String> = Vec::new();
    let mut direct_id_matches: Vec<EngineMatch> = Vec::new();

    // ---- Stage 1: Instant Forensics & Smart Provenance ----
    if let Some(p_str) = effective_path {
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
        if let Ok(bytes) = std::fs::read(&checked) {
            sha256_full = sha256_hex(&bytes);
            raw_image_bytes = Some(bytes);
        }
        if let Ok(rep) = inspect_media_forensics(&checked).await {
            if sha256_full.is_empty() {
                sha256_full = rep.sha256.clone();
            }
            forensic_clues.extend(rep.clues.clone());
            forensic_summary = format!(
                "{} | {}×{} | {} bytes | SHA-256: {} | dHash: {}{}",
                rep.format,
                rep.width.unwrap_or(0),
                rep.height.unwrap_or(0),
                rep.size_bytes,
                &rep.sha256[..16.min(rep.sha256.len())],
                rep.dhash64.as_deref().unwrap_or("n/a"),
                if rep.clues.is_empty() {
                    String::new()
                } else {
                    format!("\nForensic Clues: {}", rep.clues.join(" | "))
                }
            );
        }
        if let Some(fname) = checked.file_name().and_then(|n| n.to_str()) {
            direct_id_matches.extend(decode_filename_provenance_hints(fname));
        }
        if let Ok(copied) = stage_local_timeline_copy(&checked) {
            timeline_copy = Some(copied);
        }
        local_path = Some(checked);
    }

    // Check 24-hour SHA-256 local disk cache for instant repeat hits!
    if !refresh_cache
        && !sha256_full.is_empty()
        && hint_query.is_none()
        && use_all
        && let Some(cached) = load_cached_reverse_report(&sha256_full)
    {
        return ToolExecutionOutcome {
            tool_name: "reverse_image_search".to_owned(),
            target: target_label,
            allowed: true,
            exit_ok: true,
            output: format!(
                "{cached}\n\n*(Served from 24h SHA-256 reverse-search cache in {}ms — pass `\"refresh\": true` to force a fresh 8-engine scan.)*",
                t0.elapsed().as_millis()
            ),
            duration_ms: t0.elapsed().as_millis() as u64,
        };
    }

    // Enforce thread network policy before any outbound lookup
    if matches!(policy.network, ThreadNetworkPolicy::Blocked) {
        let mut msg = format!(
            "SANDBOX BLOCKED: Internet access is 'No internet' for this thread, so online reverse image search could not run.\n\
             Enable 'Full internet' in the top header pill to run live 8-engine visual reverse search.\n\nLocal Forensics: {forensic_summary}"
        );
        if let Some(ref copy) = timeline_copy {
            msg.push_str(&format!(
                "\n\nLocal timeline copy ready: `{}`\n![Queried image]({})",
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

    // Prepare compact high-quality query JPEG + compute dual perceptual dHashes (normal + mirrored)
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
        sha256_full = sha256_hex(&bytes);
        if timeline_copy.is_none() {
            timeline_copy = save_raw_image_to_timeline_tmp(&bytes, "jpg");
        }
        let down = downscale_jpeg_bytes(&bytes)
            .await
            .unwrap_or_else(|| bytes.to_vec());
        raw_image_bytes = Some(bytes.to_vec());
        Some(down)
    } else {
        None
    };

    let query_hashes = match raw_image_bytes.as_deref().or(query_jpeg.as_deref()) {
        Some(bytes) => compute_dhash64_pair(bytes).await,
        None => None,
    };

    // ---- Stage 2: 8-Engine True Parallel Visual Fan-Out ----
    let browseros_url = resolve_live_browseros_url(ctx).await;

    let bos_fut = async {
        let bt0 = Instant::now();
        let Some(ref bos_u) = browseros_url else {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        };
        let bos_engines: Vec<&str> = ["lens", "yandex", "bing", "tineye"]
            .into_iter()
            .filter(|e| want_engine(e))
            .collect();
        if bos_engines.is_empty() {
            return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        run_browseros_parallel_multitab(
            &ctx.mcp_pool,
            bos_u,
            query_jpeg.as_deref(),
            raw_url,
            &bos_engines,
            bt0,
        )
        .await
    };

    let saucenao_fut = async {
        let st0 = Instant::now();
        if !want_engine("saucenao") || check_network_host_allowed("saucenao.com", policy).is_err() {
            return (Vec::new(), None);
        }
        let Some(ref jpeg) = query_jpeg else {
            return (Vec::new(), None);
        };
        let (matches, status) = query_saucenao_direct(http, jpeg).await;
        let tel = EngineTelemetry {
            engine: "saucenao".to_owned(),
            status,
            match_count: matches.len(),
            elapsed_ms: st0.elapsed().as_millis() as u64,
        };
        (matches, Some(tel))
    };

    let tracemoe_fut = async {
        let tt0 = Instant::now();
        if !want_engine("trace_moe") || check_network_host_allowed("api.trace.moe", policy).is_err()
        {
            return (Vec::new(), None);
        }
        let Some(ref jpeg) = query_jpeg else {
            return (Vec::new(), None);
        };
        let matches = query_trace_moe_structured(http, jpeg).await;
        let tel = EngineTelemetry {
            engine: "trace_moe".to_owned(),
            status: if matches.is_empty() {
                "no_match".to_owned()
            } else {
                "ok".to_owned()
            },
            match_count: matches.len(),
            elapsed_ms: tt0.elapsed().as_millis() as u64,
        };
        (matches, Some(tel))
    };

    let iqdb_fut = async {
        let it0 = Instant::now();
        if !want_engine("iqdb") || check_network_host_allowed("iqdb.org", policy).is_err() {
            return (Vec::new(), None);
        }
        let Some(ref jpeg) = query_jpeg else {
            return (Vec::new(), None);
        };
        let (matches, status) = query_iqdb_direct(http, jpeg).await;
        let tel = EngineTelemetry {
            engine: "iqdb".to_owned(),
            status,
            match_count: matches.len(),
            elapsed_ms: it0.elapsed().as_millis() as u64,
        };
        (matches, Some(tel))
    };

    let web_hint_fut = async {
        let mut web_notes = Vec::new();
        let mut terms = Vec::new();
        if let Some(h) = hint_query {
            terms.push(h.to_owned());
        }
        if let Some(ref lp) = local_path
            && let Some(stem) = lp.file_stem().and_then(|s| s.to_str())
            && stem.len() >= 6
            && !looks_like_random_hex_stem(stem)
        {
            terms.push(format!("\"{stem}\""));
        }
        for term in terms.into_iter().take(2) {
            if let Ok(res) = run_sandboxed_web_search(&term, 4, policy, http).await
                && !res.contains("No web search results found")
            {
                web_notes.push(format!("Web Cross-Check (`{term}`):\n{res}"));
            }
        }
        web_notes
    };

    let (
        (bos_matches, bos_similar, bos_tags, bos_telemetry),
        (sn_matches, sn_tel),
        (tm_matches, tm_tel),
        (iq_matches, iq_tel),
        web_notes,
    ) = tokio::join!(bos_fut, saucenao_fut, tracemoe_fut, iqdb_fut, web_hint_fut);

    let mut all_matches: Vec<EngineMatch> = Vec::new();
    all_matches.extend(direct_id_matches);
    all_matches.extend(bos_matches);
    all_matches.extend(sn_matches);
    all_matches.extend(tm_matches);
    all_matches.extend(iq_matches);

    let mut telemetry = bos_telemetry;
    if let Some(t) = sn_tel {
        telemetry.push(t);
    }
    if let Some(t) = tm_tel {
        telemetry.push(t);
    }
    if let Some(t) = iq_tel {
        telemetry.push(t);
    }

    // ---- Stage 3: Cross-Engine Consensus Fusion + Perceptual dHash Verification ----
    let mut fused = fuse_reverse_matches(all_matches);

    // Enrich & perceptually verify the top 3 primary source candidates in parallel!
    let verify_count = fused.len().min(3);
    if verify_count > 0 {
        let verify_futs = (0..verify_count).map(|idx| {
            let cand_url = fused[idx].url.clone();
            let cand_img = fused[idx].image_url.clone();
            let http_c = http.clone();
            let policy_c = policy.clone();
            async move {
                verify_and_enrich_candidate(
                    &http_c,
                    &policy_c,
                    &cand_url,
                    cand_img.as_deref(),
                    query_hashes,
                )
                .await
            }
        });
        let verifications = futures::future::join_all(verify_futs).await;
        for (idx, ver) in verifications.into_iter().enumerate() {
            let item = &mut fused[idx];
            if let Some(t) = ver.page_title
                && (item.title.len() < 8
                    || item.title.eq_ignore_ascii_case("Source Match")
                    || item.title.starts_with("http"))
            {
                item.title = t;
            }
            if item.creator.is_none() {
                item.creator = ver.creator;
            }
            if item.published_date.is_none() {
                item.published_date = ver.published_date;
            }
            if item.image_url.is_none() {
                item.image_url = ver.og_image_url;
            }
            if let Some(dist) = ver.dhash_distance {
                item.dhash_distance = Some(dist);
                item.visual_verdict = classify_dhash_distance(dist);
                let adjusted = (i32::from(item.confidence_score)
                    + item.visual_verdict.score_delta())
                .clamp(5, 99) as u8;
                item.confidence_score = adjusted;
            }
        }
        // Re-sort after perceptual dHash verification so mathematically verified exact matches
        // always claim #1!
        fused.sort_by(|a, b| {
            b.confidence_score
                .cmp(&a.confidence_score)
                .then_with(|| a.authority_tier.cmp(&b.authority_tier))
                .then_with(|| b.engines.len().cmp(&a.engines.len()))
        });
    }

    // ---- Stage 4: Stage Verified Source Sidecar + Visually Similar Gallery ----
    let top_match = fused.first().cloned();
    if let Some(ref copy) = timeline_copy {
        let sidecar = TimelineMediaSidecar {
            title: top_match
                .as_ref()
                .map(|m| m.title.clone())
                .or_else(|| Some("Queried image".to_owned())),
            source_url: top_match.as_ref().map(|m| m.url.clone()),
            image_url: top_match.as_ref().and_then(|m| m.image_url.clone()),
            width: None,
            height: None,
            format: None,
            sha256_short: (!sha256_full.is_empty())
                .then(|| sha256_full[..16.min(sha256_full.len())].to_owned()),
        };
        write_timeline_media_sidecar(copy, &sidecar);
    }

    // Stage up to 4 visually similar images in parallel so the user sees them right in chat!
    // Pulls from both engine visual-similar candidates AND verified og:images of secondary matches.
    let mut staged_similar = Vec::new();
    if include_similar {
        let mut combined_sim = bos_similar;
        for m in fused.iter().skip(1).take(6) {
            if let Some(ref img_u) = m.image_url {
                combined_sim.push(SimilarImageCandidate {
                    title: m.title.clone(),
                    image_url: img_u.clone(),
                    source_url: m.url.clone(),
                    engine: m.engines.join("+"),
                });
            }
        }
        let mut seen_sim = HashSet::new();
        let pool_cands: Vec<SimilarImageCandidate> = combined_sim
            .into_iter()
            .filter(|c| seen_sim.insert(c.image_url.to_ascii_lowercase()))
            .take(8)
            .collect();
        let sim_futs = pool_cands.into_iter().map(|c| {
            let http_c = http.clone();
            let policy_c = policy.clone();
            async move { download_and_stage_candidate(&http_c, &policy_c, c).await }
        });
        for item in futures::future::join_all(sim_futs)
            .await
            .into_iter()
            .flatten()
        {
            staged_similar.push(item);
            if staged_similar.len() >= 4 {
                break;
            }
        }
    }

    // Build clean, rich report
    let mut sections: Vec<String> = Vec::new();

    if !forensic_summary.is_empty() {
        sections.push(format!("### 1. Local Forensics\n{forensic_summary}"));
    }

    // Engine telemetry strip
    if !telemetry.is_empty() {
        let tel_line = telemetry
            .iter()
            .map(|t| {
                format!(
                    "{}: {} ({} hits, {}ms)",
                    t.engine, t.status, t.match_count, t.elapsed_ms
                )
            })
            .collect::<Vec<_>>()
            .join(" | ");
        sections.push(format!(
            "### 2. 8-Engine Parallel Telemetry (total {}ms)\n{tel_line}",
            t0.elapsed().as_millis()
        ));
    }

    // Top verified source verdict
    if let Some(ref top) = top_match {
        let mut verdict_lines = vec![format!(
            "**Top Verified Source ({}% confidence):** [{}]({})",
            top.confidence_score,
            top.title.replace(['[', ']'], ""),
            top.url
        )];
        if let Some(ref creator) = top.creator {
            verdict_lines.push(format!("- Creator / Artist: `{creator}`"));
        }
        if let Some(ref date) = top.published_date {
            verdict_lines.push(format!("- Published / Earliest Date: `{date}`"));
        }
        verdict_lines.push(format!(
            "- Consensus Engines: `{}` ({} independent engine(s))",
            top.engines.join(" + "),
            top.engines.len()
        ));
        if let Some(dist) = top.dhash_distance {
            verdict_lines.push(format!(
                "- Perceptual dHash Verification: **{}** (Hamming distance `{dist}/64`)",
                top.visual_verdict.badge()
            ));
        }
        sections.push(format!(
            "### 3. Primary Source Verdict\n{}",
            verdict_lines.join("\n")
        ));
    }

    // Ranked consensus table
    if !fused.is_empty() {
        let mut lines = vec![
            "### 4. Ranked Cross-Engine Matches (include exact `[Title](URL)` Markdown links in your reply):"
                .to_owned(),
        ];
        for (idx, m) in fused.iter().take(10).enumerate() {
            let mut tags = vec![format!("{}%", m.confidence_score), m.engines.join("+")];
            if m.is_exact {
                tags.push("EXACT".to_owned());
            }
            if let Some(sim) = m.similarity_pct {
                tags.push(format!("sim={sim:.1}%"));
            }
            if let Some(dist) = m.dhash_distance {
                tags.push(format!("dHash={dist}/64"));
            }
            if let Some(ref c) = m.creator {
                tags.push(format!("by {c}"));
            }
            lines.push(format!(
                "{}. [{}]({}) ({})",
                idx + 1,
                m.title.replace(['[', ']'], ""),
                m.url,
                tags.join(" · ")
            ));
        }
        sections.push(lines.join("\n"));
    }

    if !bos_tags.is_empty() {
        let mut uniq_tags = Vec::new();
        let mut seen_t = HashSet::new();
        for t in bos_tags {
            if seen_t.insert(t.to_ascii_lowercase()) {
                uniq_tags.push(t);
            }
        }
        sections.push(format!(
            "### 5. Detected Visual Entities & Style Tags\n{}",
            uniq_tags
                .into_iter()
                .take(12)
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }

    if !web_notes.is_empty() {
        sections.push(web_notes.join("\n\n"));
    }

    // Direct lookup links if public URL was supplied
    if let Some(u) = raw_url {
        let enc = percent_encode_url(u);
        sections.push(format!(
            "Direct Reverse-Lookup Links:\n\
             - [Google Lens](https://lens.google.com/uploadbyurl?url={enc})\n\
             - [Yandex Images](https://yandex.com/images/search?rpt=imageview&url={enc})\n\
             - [Bing Visual Search](https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:{enc})\n\
             - [TinEye](https://tineye.com/search?url={enc})\n\
             - [SauceNAO](https://saucenao.com/search.php?url={enc})"
        ));
    }

    // Timeline embeds (query copy + visually similar images!)
    let mut embed_lines = Vec::new();
    if let Some(ref copy) = timeline_copy {
        let cap = top_match
            .as_ref()
            .map(|m| m.title.replace(['[', ']'], ""))
            .unwrap_or_else(|| "Verified image copy".to_owned());
        embed_lines.push(format!("![{cap}]({})", copy.display()));
    }
    for (idx, sim) in staged_similar.iter().enumerate() {
        let title = sim
            .title
            .replace(['[', ']', '\n', '\r'], " ")
            .trim()
            .to_owned();
        let label = if title.is_empty() {
            format!("Similar match {}", idx + 1)
        } else {
            title.chars().take(64).collect()
        };
        embed_lines.push(format!(
            "![{}]({})\nSource: [{}]({}) ({})",
            label,
            sim.local_path.display(),
            label,
            sim.source_url,
            sim.engine
        ));
    }
    if !embed_lines.is_empty() {
        sections.push(format!(
            "### 6. Timeline Image Gallery Ready (include verbatim in your reply so Sonic displays them inline + in the Image Viewer):\n{}",
            embed_lines.join("\n")
        ));
    }

    let report = clip_output(&sections.join("\n\n"), 15_000);
    if !sha256_full.is_empty() && !fused.is_empty() && use_all && hint_query.is_none() {
        save_cached_reverse_report(&sha256_full, &report);
    }

    ToolExecutionOutcome {
        tool_name: "reverse_image_search".to_owned(),
        target: target_label,
        allowed: true,
        exit_ok: true,
        output: report,
        duration_ms: t0.elapsed().as_millis() as u64,
    }
}

// ============================================================================
// Stage 1 Helpers: Dual Perceptual dHash (Normal + Mirrored) & Smart Filename IDs
// ============================================================================

/// Computes `(normal_dhash, horizontally_mirrored_dhash)` so flipped reposts still verify!
pub async fn compute_dhash64_pair(raw_image_bytes: &[u8]) -> Option<(u64, u64)> {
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
    let mut normal = 0u64;
    let mut mirrored = 0u64;
    let mut bit = 0u32;
    for row in &lum {
        for x in 0..8usize {
            if row[x] > row[x + 1] {
                normal |= 1u64 << bit;
            }
            let mx = 8 - x;
            if row[mx] > row[mx - 1] {
                mirrored |= 1u64 << bit;
            }
            bit += 1;
        }
    }
    Some((normal, mirrored))
}

/// Computes minimum Hamming distance against both normal and horizontally mirrored query hashes.
#[must_use]
pub fn min_dhash_distance(candidate_hash: u64, query_pair: (u64, u64)) -> u32 {
    let d1 = (candidate_hash ^ query_pair.0).count_ones();
    let d2 = (candidate_hash ^ query_pair.1).count_ones();
    d1.min(d2)
}

#[must_use]
pub const fn classify_dhash_distance(dist: u32) -> VisualMatchVerdict {
    match dist {
        0..=6 => VisualMatchVerdict::ExactVerified,
        7..=13 => VisualMatchVerdict::CropOrReencodeVerified,
        14..=20 => VisualMatchVerdict::NearVisualMatch,
        _ => VisualMatchVerdict::DifferentVisual,
    }
}

/// Decodes well-known artwork platform IDs embedded directly in filenames (Pixiv, DeviantArt).
#[must_use]
pub fn decode_filename_provenance_hints(filename: &str) -> Vec<EngineMatch> {
    let mut out = Vec::new();
    // Pixiv pattern: `123456789_p0.png` or `123456789_p0_master1200.jpg`
    if let Ok(re_pixiv) = Regex::new(r"(?i)^(\d{6,10})_p\d+")
        && let Some(cap) = re_pixiv.captures(filename)
        && let Some(id) = cap.get(1)
    {
        let id_s = id.as_str();
        out.push(EngineMatch {
            engine: "FilenameForensics".to_owned(),
            url: format!("https://www.pixiv.net/artworks/{id_s}"),
            title: format!("Pixiv Artwork #{id_s}"),
            is_exact: true,
            similarity_pct: Some(98.0),
            image_url: None,
            creator: None,
            date_hint: None,
        });
    }
    // DeviantArt pattern: `artwork_title_by_artistname-d8x9abc.jpg`
    if let Ok(re_da) = Regex::new(r"(?i)_by_([a-z0-9_-]{2,40})[-_](d[a-z0-9]{5,9})\.")
        && let Some(cap) = re_da.captures(filename)
        && let (Some(artist), Some(code)) = (cap.get(1), cap.get(2))
    {
        out.push(EngineMatch {
            engine: "FilenameForensics".to_owned(),
            url: format!(
                "https://www.deviantart.com/{}/art/{}",
                artist.as_str(),
                code.as_str()
            ),
            title: format!("DeviantArt by {}", artist.as_str()),
            is_exact: true,
            similarity_pct: Some(95.0),
            image_url: None,
            creator: Some(artist.as_str().to_owned()),
            date_hint: None,
        });
    }
    out
}

fn looks_like_random_hex_stem(stem: &str) -> bool {
    let hex_chars = stem.chars().filter(|c| c.is_ascii_hexdigit()).count();
    stem.len() >= 10 && hex_chars * 10 >= stem.len() * 8
}

// ============================================================================
// Stage 2A: BrowserOS Parallel Multi-Tab Orchestrator (Lens + Yandex + Bing + TinEye)
// ============================================================================

async fn run_browseros_parallel_multitab(
    pool: &crate::mcp_research::McpSessionPool,
    mcp_url: &str,
    query_jpeg: Option<&[u8]>,
    public_url: Option<&str>,
    engines: &[&str],
    t0: Instant,
) -> (
    Vec<EngineMatch>,
    Vec<SimilarImageCandidate>,
    Vec<String>,
    Vec<EngineTelemetry>,
) {
    let b64 = query_jpeg.map(base64_encode).unwrap_or_default();
    let pub_url_json =
        serde_json::to_string(public_url.unwrap_or("")).unwrap_or_else(|_| "\"\"".to_owned());
    let engines_json = serde_json::to_string(engines)
        .unwrap_or_else(|_| "[\"lens\",\"yandex\",\"bing\",\"tineye\"]".to_owned());

    // Runs ALL browser visual engines IN PARALLEL via Promise.all across isolated tabs in ONE
    // BrowserOS task — zero premature `break`, strict anti-CAPTCHA compliance, closes all tabs cleanly!
    let js = format!(
        r#"
const b64 = "{b64}";
const publicUrl = {pub_url_json};
const engines = {engines_json};
const imgBuf = b64 ? Buffer.from(b64, 'base64') : null;

const isBotGate = async (p) => {{
  const u = (p.url() || '').toLowerCase();
  if (u.includes('captcha') || u.includes('sorry/index') || u.includes('challenge')) return true;
  const txt = await p.evaluate(() => (document.body?.innerText || '').slice(0, 1100).toLowerCase()).catch(() => '');
  return txt.includes('are not a robot') || txt.includes('verify you are human') || txt.includes('smartcaptcha') || txt.includes('turnstile');
}};

const task = await neo.createTask('sonic-reverse-1000x');

const runOne = async (eng) => {{
  const tStart = Date.now();
  const page = await task.newPage();
  const out = {{ engine: eng, status: 'no_match', matches: [], similar: [], tags: [], elapsedMs: 0 }};
  try {{
    if (eng === 'lens') {{
      if (publicUrl && !imgBuf) {{
        await page.goto('https://lens.google.com/uploadbyurl?url=' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 18000 }});
        await page.waitForTimeout(3500);
      }} else if (imgBuf) {{
        await page.goto('https://www.google.com/imghp?hl=en', {{ waitUntil: 'domcontentloaded', timeout: 18000 }});
        await page.waitForTimeout(800);
        if (await isBotGate(page)) {{ out.status = 'captcha_blocked'; return out; }}
        const lensBtn = page.locator('[aria-label*="Search by image" i], [data-base-lens-url], div[role="button"][aria-label*="image" i]').first();
        if (await lensBtn.count() > 0) {{ await lensBtn.click({{ timeout: 4000 }}).catch(() => {{}}); await page.waitForTimeout(700); }}
        const fi = page.locator('input[type="file"]').first();
        if (await fi.count() > 0) {{
          await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
          await page.waitForTimeout(4200);
        }}
      }}
      if (await isBotGate(page)) {{ out.status = 'captcha_blocked'; return out; }}
      const grab = async (isExact) => await page.evaluate((ex) => {{
        const items = [];
        const similar = [];
        const tags = [];
        const ignoreTag = (s) => {{
          const l = s.toLowerCase();
          return l.includes('google') || l.includes('visual match') || l.includes('exact match')
            || l.includes('feedback') || l.includes('search results') || l.includes('date range')
            || l.includes('ai mode') || l.includes('ai overview') || l.includes('notable visual')
            || l === 'shared' || l.includes('filters') || l.includes('sign in') || l.includes('accessibility')
            || l.includes('something went wrong') || l.includes('footer links') || l.includes('my ad centre')
            || l.includes('choose what you');
        }};
        for (const h of document.querySelectorAll('h1, h2, [role="heading"], [data-entityname]')) {{
          const t = (h.innerText || '').trim();
          if (t.length > 2 && t.length < 72 && !ignoreTag(t)) tags.push(t);
        }}
        const seen = new Set();
        for (const a of document.querySelectorAll('a[href^="http"]')) {{
          const u = a.href || '';
          if (!u || u.includes('google.com') || u.includes('about.google') || u.includes('policies.google') || u.includes('support.google') || u.includes('gstatic.com') || u.includes('googleusercontent.com') || u.includes('accounts.google')) continue;
          if (seen.has(u)) continue;
          seen.add(u);
          const img = a.querySelector('img') || a.closest('div')?.querySelector('img');
          const imgSrc = img ? (img.currentSrc || img.src || img.getAttribute('data-src') || '') : '';
          const isHttpImg = imgSrc.startsWith('http');
          const title = (a.innerText || img?.alt || a.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
          if (title.length < 2) continue;
          items.push({{ title: title.slice(0, 140), url: u.slice(0, 360), isExact: ex, imageUrl: isHttpImg ? imgSrc : null }});
          if (!ex && isHttpImg && (!img?.naturalWidth || img.naturalWidth >= 100)) {{
            similar.push({{ title: title.slice(0, 100), imageUrl: imgSrc, sourceUrl: u.slice(0, 360), engine: 'Google Lens' }});
          }}
          if (items.length >= 16) break;
        }}
        return {{ items, similar: similar.slice(0, 8), tags: tags.slice(0, 8) }};
      }}, isExact);
      await page.mouse.wheel(0, 450).catch(() => {{}});
      await page.waitForTimeout(700);
      const vis = await grab(false);
      out.tags.push(...vis.tags);
      out.similar.push(...vis.similar);
      let exItems = [];
      const exactTab = page.locator('a:has-text("Exact matches"), [role="tab"]:has-text("Exact matches"), button:has-text("Exact matches")').first();
      if (await exactTab.count() > 0) {{
        await exactTab.click({{ timeout: 3500 }}).catch(() => {{}});
        await page.waitForTimeout(2500);
        if (!(await isBotGate(page))) {{
          const ex = await grab(true);
          exItems = ex.items || [];
        }}
      }}
      out.matches = [...exItems, ...vis.items].slice(0, 16);
      out.status = out.matches.length > 0 ? 'ok' : 'no_match';
    }} else if (eng === 'yandex') {{
      if (publicUrl && !imgBuf) {{
        await page.goto('https://yandex.com/images/search?rpt=imageview&url=' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 18000 }});
        await page.waitForTimeout(3500);
      }} else if (imgBuf) {{
        await page.goto('https://yandex.com/images/', {{ waitUntil: 'domcontentloaded', timeout: 18000 }});
        await page.waitForTimeout(1000);
        if (await isBotGate(page)) {{ out.status = 'captcha_blocked'; return out; }}
        const camBtn = page.locator('button[aria-label*="image" i], button[aria-label*="Search by image" i], .input__cbir-button, .cbir-icon, [data-testid*="cbir"]').first();
        if (await camBtn.count() > 0) {{ await camBtn.click({{ timeout: 4000 }}).catch(() => {{}}); await page.waitForTimeout(800); }}
        const fi = page.locator('input[type="file"]').first();
        if (await fi.count() > 0) {{
          await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
          await page.waitForTimeout(4200);
        }}
      }}
      if (await isBotGate(page)) {{ out.status = 'captcha_blocked'; return out; }}
      const yData = await page.evaluate(() => {{
        const tags = Array.from(document.querySelectorAll('.CbirTags a, .Tags-Item, [class*="CbirObject"] a, .CbirSection a'))
          .map(a => (a.innerText || '').trim()).filter(t => t.length > 1 && t.length < 70).slice(0, 10);
        const matches = [];
        const seen = new Set();
        for (const el of document.querySelectorAll('.CbirSites-Item, .other-sites__item, [class*="CbirSites"] a, a[href^="http"]')) {{
          const a = el.tagName === 'A' ? el : el.querySelector('a[href^="http"]');
          if (!a) continue;
          const u = a.href || '';
          if (!u || u.includes('yandex.') || u.includes('ya.ru') || seen.has(u)) continue;
          seen.add(u);
          const title = (el.querySelector('.CbirSites-ItemTitle, .other-sites__title-link')?.innerText || a.innerText || '').replace(/\s+/g, ' ').trim();
          const img = el.querySelector('img');
          const imgSrc = img ? (img.currentSrc || img.src || '') : '';
          if (title.length >= 2) matches.push({{ title: title.slice(0, 140), url: u.slice(0, 360), isExact: true, imageUrl: imgSrc.startsWith('http') ? imgSrc : null }});
          if (matches.length >= 12) break;
        }}
        const similar = [];
        for (const card of document.querySelectorAll('.CbirSimilar-Thumb, .CbirSimilar a, [class*="Similar"] a')) {{
          const a = card.tagName === 'A' ? card : card.querySelector('a[href]');
          const img = card.querySelector('img');
          if (!img) continue;
          const src = img.currentSrc || img.src || '';
          if (!src.startsWith('http')) continue;
          const href = (a && a.href && a.href.startsWith('http') && !a.href.includes('yandex.')) ? a.href : src;
          similar.push({{ title: (img.alt || card.innerText || 'Yandex similar').replace(/\s+/g, ' ').trim().slice(0, 100), imageUrl: src, sourceUrl: href, engine: 'Yandex Similar' }});
          if (similar.length >= 8) break;
        }}
        return {{ tags, matches, similar }};
      }});
      out.tags = yData.tags || [];
      out.matches = yData.matches || [];
      out.similar = yData.similar || [];
      out.status = out.matches.length > 0 || out.similar.length > 0 ? 'ok' : 'no_match';
    }} else if (eng === 'bing') {{
      if (publicUrl && !imgBuf) {{
        await page.goto('https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 18000 }});
        await page.waitForTimeout(3500);
      }} else if (imgBuf) {{
        await page.goto('https://www.bing.com/visualsearch', {{ waitUntil: 'domcontentloaded', timeout: 18000 }});
        await page.waitForTimeout(900);
        if (await isBotGate(page)) {{ out.status = 'captcha_blocked'; return out; }}
        const fi = page.locator('input[type="file"]').first();
        if (await fi.count() > 0) {{
          await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
          await page.waitForTimeout(4200);
        }}
      }}
      if (await isBotGate(page)) {{ out.status = 'captcha_blocked'; return out; }}
      const bData = await page.evaluate(() => {{
        const matches = [];
        const similar = [];
        const tags = [];
        const seen = new Set();
        for (const h of document.querySelectorAll('.b_entityTitle, .ent_title, .vsk_title')) {{
          const t = (h.innerText || '').trim();
          if (t.length > 2 && t.length < 70) tags.push(t);
        }}
        for (const a of document.querySelectorAll('a[href^="http"]')) {{
          const u = a.href || '';
          if (!u || u.includes('bing.com') || u.includes('microsoft.com') || u.includes('msn.com') || seen.has(u)) continue;
          seen.add(u);
          const title = (a.innerText || a.getAttribute('title') || a.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
          const img = a.querySelector('img');
          const imgSrc = img ? (img.currentSrc || img.src || '') : '';
          if (title.length >= 3) matches.push({{ title: title.slice(0, 140), url: u.slice(0, 360), isExact: false, imageUrl: imgSrc.startsWith('http') ? imgSrc : null }});
          if (imgSrc.startsWith('http')) similar.push({{ title: (title || 'Bing visual match').slice(0, 100), imageUrl: imgSrc, sourceUrl: u.slice(0, 360), engine: 'Bing Visual' }});
          if (matches.length >= 12) break;
        }}
        return {{ tags: tags.slice(0, 8), matches, similar: similar.slice(0, 6) }};
      }});
      out.tags = bData.tags || [];
      out.matches = bData.matches || [];
      out.similar = bData.similar || [];
      out.status = out.matches.length > 0 ? 'ok' : 'no_match';
    }} else if (eng === 'tineye') {{
      if (publicUrl && !imgBuf) {{
        await page.goto('https://tineye.com/search?url=' + encodeURIComponent(publicUrl), {{ waitUntil: 'domcontentloaded', timeout: 18000 }});
        await page.waitForTimeout(3500);
      }} else if (imgBuf) {{
        await page.goto('https://tineye.com/', {{ waitUntil: 'domcontentloaded', timeout: 18000 }});
        await page.waitForTimeout(900);
        if (await isBotGate(page)) {{ out.status = 'captcha_blocked'; return out; }}
        const fi = page.locator('input[type="file"]#upload_box, input[type="file"]').first();
        if (await fi.count() > 0) {{
          await fi.setInputFiles({{ name: 'query.jpg', mimeType: 'image/jpeg', buffer: imgBuf }});
          await page.waitForTimeout(4000);
        }}
      }}
      if (await isBotGate(page)) {{ out.status = 'captcha_blocked'; return out; }}
      const tData = await page.evaluate(() => {{
        const matches = [];
        const seen = new Set();
        for (const m of document.querySelectorAll('.match, .match-row, [class*="match"]')) {{
          const a = m.querySelector('a[href^="http"]');
          if (!a || a.href.includes('tineye.com') || seen.has(a.href)) continue;
          seen.add(a.href);
          const txt = (m.innerText || a.innerText || '').replace(/\s+/g, ' ').trim();
          const dateM = txt.match(/\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{{1,2}},\s+\d{{4}}\b/i);
          matches.push({{ title: txt.slice(0, 140), url: a.href.slice(0, 360), isExact: true, dateHint: dateM ? dateM[0] : null }});
          if (matches.length >= 8) break;
        }}
        return matches;
      }});
      out.matches = tData || [];
      out.status = out.matches.length > 0 ? 'ok' : 'no_match';
    }}
  }} catch (e) {{
    out.status = 'error: ' + String(e).slice(0, 100);
  }} finally {{
    out.elapsedMs = Date.now() - tStart;
    await page.close().catch(() => {{}});
  }}
  return out;
}};

const settled = await Promise.all(engines.map(e => runOne(e)));
return settled;
"#
    );

    let Ok(Ok(raw_val)) = tokio::time::timeout(
        Duration::from_secs(48),
        call_browseros_persistent(pool, mcp_url, &js),
    )
    .await
    else {
        return (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![EngineTelemetry {
                engine: "browseros".to_owned(),
                status: "timeout".to_owned(),
                match_count: 0,
                elapsed_ms: t0.elapsed().as_millis() as u64,
            }],
        );
    };

    let arr_val: Option<Value> = raw_val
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
            let txt = format_mcp_tool_result(&raw_val);
            serde_json::from_str::<Value>(txt.trim())
                .ok()
                .filter(Value::is_array)
        });

    let Some(arr) = arr_val.as_ref().and_then(Value::as_array) else {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    };

    let mut matches = Vec::new();
    let mut similar = Vec::new();
    let mut tags = Vec::new();
    let mut telemetry = Vec::new();

    for entry in arr {
        let eng = entry
            .get("engine")
            .and_then(Value::as_str)
            .unwrap_or("browseros")
            .to_owned();
        let status = entry
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let elapsed_ms = entry
            .get("elapsedMs")
            .and_then(Value::as_u64)
            .unwrap_or(t0.elapsed().as_millis() as u64);

        if let Some(t_arr) = entry.get("tags").and_then(Value::as_array) {
            for tv in t_arr {
                if let Some(ts) = tv.as_str()
                    && !ts.trim().is_empty()
                {
                    tags.push(ts.trim().to_owned());
                }
            }
        }
        let mut eng_hits = 0usize;
        if let Some(m_arr) = entry.get("matches").and_then(Value::as_array) {
            for mv in m_arr {
                let Some(url) = mv.get("url").and_then(Value::as_str).map(str::trim) else {
                    continue;
                };
                if !url.starts_with("http://") && !url.starts_with("https://") {
                    continue;
                }
                let title = mv
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("Source Match")
                    .trim()
                    .to_owned();
                let is_exact = mv.get("isExact").and_then(Value::as_bool).unwrap_or(false);
                let image_url = mv
                    .get("imageUrl")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| s.starts_with("http"))
                    .map(ToOwned::to_owned);
                let date_hint = mv
                    .get("dateHint")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned);
                eng_hits += 1;
                matches.push(EngineMatch {
                    engine: eng.clone(),
                    url: decode_bing_redirect_url(url),
                    title,
                    is_exact,
                    similarity_pct: None,
                    image_url,
                    creator: None,
                    date_hint,
                });
            }
        }
        if let Some(s_arr) = entry.get("similar").and_then(Value::as_array) {
            for sv in s_arr {
                let Some(image_url) = sv.get("imageUrl").and_then(Value::as_str).map(str::trim)
                else {
                    continue;
                };
                if !image_url.starts_with("http") {
                    continue;
                }
                let source_url = sv
                    .get("sourceUrl")
                    .and_then(Value::as_str)
                    .unwrap_or(image_url)
                    .trim()
                    .to_owned();
                let title = sv
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("Similar image")
                    .trim()
                    .to_owned();
                let sim_eng = sv
                    .get("engine")
                    .and_then(Value::as_str)
                    .unwrap_or(&eng)
                    .to_owned();
                similar.push(SimilarImageCandidate {
                    title,
                    image_url: image_url.to_owned(),
                    source_url,
                    engine: sim_eng,
                });
            }
        }
        telemetry.push(EngineTelemetry {
            engine: eng,
            status,
            match_count: eng_hits,
            elapsed_ms,
        });
    }

    (matches, similar, tags, telemetry)
}

// ============================================================================
// Stage 2B: Direct Zero-Browser Parallel HTTP Visual Engines (SauceNAO, IQDB, Trace.moe)
// ============================================================================

fn build_multipart_image_body(field_name: &str, filename: &str, jpeg: &[u8]) -> (String, Vec<u8>) {
    let boundary = "----SonicReverseImageBoundary7e9a2c4f";
    let mut body = Vec::with_capacity(jpeg.len() + 256);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"; filename=\"{filename}\"\r\nContent-Type: image/jpeg\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(jpeg);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

async fn query_saucenao_direct(http: &reqwest::Client, jpeg: &[u8]) -> (Vec<EngineMatch>, String) {
    let (ct, body) = build_multipart_image_body("file", "query.jpg", jpeg);

    // Optional JSON API mode when user has SAUCENAO_API_KEY configured
    if let Ok(api_key) = std::env::var("SAUCENAO_API_KEY")
        && !api_key.trim().is_empty()
    {
        let url = format!(
            "https://saucenao.com/search.php?output_type=2&numres=8&api_key={}",
            percent_encode_url(api_key.trim())
        );
        if let Ok(resp) = http
            .post(&url)
            .header("Content-Type", &ct)
            .header("User-Agent", BROWSER_UA)
            .body(body.clone())
            .timeout(Duration::from_secs(12))
            .send()
            .await
            && resp.status().is_success()
            && let Ok(val) = resp.json::<Value>().await
        {
            let matches = parse_saucenao_json(&val);
            let status = if matches.is_empty() { "no_match" } else { "ok" }.to_owned();
            return (matches, status);
        }
    }

    // Zero-key direct HTML multipart upload (works without API key and without browser!)
    match http
        .post("https://saucenao.com/search.php")
        .header("Content-Type", ct)
        .header("User-Agent", BROWSER_UA)
        .body(body)
        .timeout(Duration::from_secs(12))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.text().await {
            Ok(html) => {
                let matches = parse_saucenao_html(&html);
                let status = if matches.is_empty() { "no_match" } else { "ok" }.to_owned();
                (matches, status)
            }
            Err(_) => (Vec::new(), "read_error".to_owned()),
        },
        Ok(resp) => (Vec::new(), format!("http_{}", resp.status().as_u16())),
        Err(_) => (Vec::new(), "network_error".to_owned()),
    }
}

/// Parses SauceNAO JSON API results (`output_type=2`).
#[must_use]
pub fn parse_saucenao_json(val: &Value) -> Vec<EngineMatch> {
    let mut out = Vec::new();
    let Some(arr) = val.get("results").and_then(Value::as_array) else {
        return out;
    };
    for item in arr.iter().take(8) {
        let sim = item
            .pointer("/header/similarity")
            .and_then(|v| {
                v.as_str()
                    .and_then(|s| s.parse::<f32>().ok())
                    .or_else(|| v.as_f64().map(|f| f as f32))
            })
            .unwrap_or(0.0);
        if sim < 55.0 {
            continue;
        }
        let thumb = item
            .pointer("/header/thumbnail")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let data = item.get("data");
        let title = data
            .and_then(|d| {
                d.get("title")
                    .or_else(|| d.get("source"))
                    .or_else(|| d.get("material"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("SauceNAO match")
            .trim()
            .to_owned();
        let creator = data
            .and_then(|d| {
                d.get("member_name")
                    .or_else(|| d.get("creator"))
                    .or_else(|| d.get("author_name"))
                    .and_then(Value::as_str)
            })
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());
        if let Some(urls) = data
            .and_then(|d| d.get("ext_urls"))
            .and_then(Value::as_array)
        {
            for u in urls.iter().filter_map(Value::as_str).take(2) {
                out.push(EngineMatch {
                    engine: "SauceNAO".to_owned(),
                    url: u.trim().to_owned(),
                    title: title.clone(),
                    is_exact: sim >= 78.0,
                    similarity_pct: Some(sim),
                    image_url: thumb.clone(),
                    creator: creator.clone(),
                    date_hint: None,
                });
            }
        }
    }
    out
}

/// Parses zero-key SauceNAO HTML results (`resultsimilarityinfo`, `resulttitle`, external links).
#[must_use]
pub fn parse_saucenao_html(html: &str) -> Vec<EngineMatch> {
    let mut out = Vec::new();
    let Ok(block_re) = Regex::new(r#"(?s)<div class="result"[^>]*>(.*?)</td></tr></table></div>"#)
    else {
        return out;
    };
    let sim_re = Regex::new(r#"resultsimilarityinfo">([0-9.]+)%"#).ok();
    let title_re = Regex::new(r#"(?s)class="resulttitle"[^>]*>(.*?)</div>"#).ok();
    let link_re = Regex::new(r#"href="(https?://[^"]+)""#).ok();
    let img_re = Regex::new(r#"<img[^>]*src="(https?://[^"]+)""#).ok();
    let creator_re =
        Regex::new(r#"(?i)(?:Member|Creator|Author|Artist):\s*</strong>\s*([^<\r\n]+)"#).ok();

    for cap in block_re.captures_iter(html).take(8) {
        let block = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let sim = sim_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .and_then(|c| c.get(1))
            .and_then(|m| m.as_str().parse::<f32>().ok())
            .unwrap_or(0.0);
        if sim < 55.0 {
            continue;
        }
        let title = title_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .and_then(|c| c.get(1))
            .map(|m| strip_tags_clean(m.as_str()))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "SauceNAO Match".to_owned());
        let creator = creator_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .and_then(|c| c.get(1))
            .map(|m| strip_tags_clean(m.as_str()))
            .filter(|s| !s.is_empty());
        let thumb = img_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .and_then(|c| c.get(1))
            .map(|m| decode_html_entities(m.as_str()));

        if let Some(ref lre) = link_re {
            let mut pushed = 0;
            for lcap in lre.captures_iter(block) {
                let u = decode_html_entities(lcap.get(1).map(|m| m.as_str()).unwrap_or(""));
                if u.contains("saucenao.com") || !u.starts_with("http") {
                    continue;
                }
                out.push(EngineMatch {
                    engine: "SauceNAO".to_owned(),
                    url: u,
                    title: title.clone(),
                    is_exact: sim >= 78.0,
                    similarity_pct: Some(sim),
                    image_url: thumb.clone(),
                    creator: creator.clone(),
                    date_hint: None,
                });
                pushed += 1;
                if pushed >= 2 {
                    break;
                }
            }
        }
    }
    out
}

async fn query_iqdb_direct(http: &reqwest::Client, jpeg: &[u8]) -> (Vec<EngineMatch>, String) {
    let (ct, body) = build_multipart_image_body("file", "query.jpg", jpeg);
    match http
        .post("https://iqdb.org/")
        .header("Content-Type", ct)
        .header("User-Agent", BROWSER_UA)
        .body(body)
        .timeout(Duration::from_secs(12))
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.text().await {
            Ok(html) => {
                let matches = parse_iqdb_html(&html);
                let status = if matches.is_empty() { "no_match" } else { "ok" }.to_owned();
                (matches, status)
            }
            Err(_) => (Vec::new(), "read_error".to_owned()),
        },
        Ok(resp) => (Vec::new(), format!("http_{}", resp.status().as_u16())),
        Err(_) => (Vec::new(), "network_error".to_owned()),
    }
}

/// Parses IQDB HTML result tables (`Best match` / `Additional match` + similarity %).
#[must_use]
pub fn parse_iqdb_html(html: &str) -> Vec<EngineMatch> {
    let mut out = Vec::new();
    let Ok(tbl_re) = Regex::new(r#"(?s)<table>(.*?)</table>"#) else {
        return out;
    };
    let sim_re = Regex::new(r"(\d{2,3})%\s+similarity").ok();
    let href_re = Regex::new(r#"href="((?:https?:)?//[^"]+)""#).ok();

    for cap in tbl_re.captures_iter(html) {
        let block = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let is_best = block.contains("Best match");
        let is_add = block.contains("Additional match");
        if !is_best && !is_add {
            continue;
        }
        let sim = sim_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .and_then(|c| c.get(1))
            .and_then(|m| m.as_str().parse::<f32>().ok())
            .unwrap_or(if is_best { 90.0 } else { 75.0 });
        if sim < 65.0 {
            continue;
        }
        if let Some(ref hre) = href_re
            && let Some(hcap) = hre.captures(block)
            && let Some(raw_u) = hcap.get(1)
        {
            let mut url = decode_html_entities(raw_u.as_str());
            if url.starts_with("//") {
                url = format!("https:{url}");
            }
            if url.contains("iqdb.org") {
                continue;
            }
            out.push(EngineMatch {
                engine: "IQDB".to_owned(),
                url,
                title: if is_best {
                    "IQDB Best Match".to_owned()
                } else {
                    "IQDB Match".to_owned()
                },
                is_exact: is_best || sim >= 85.0,
                similarity_pct: Some(sim),
                image_url: None,
                creator: None,
                date_hint: None,
            });
        }
    }
    out
}

async fn query_trace_moe_structured(http: &reqwest::Client, jpeg: &[u8]) -> Vec<EngineMatch> {
    let Ok(resp) = http
        .post("https://api.trace.moe/search?anilistInfo")
        .header("Content-Type", "image/jpeg")
        .body(jpeg.to_vec())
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
    let Some(results) = val.get("result").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in results.iter().take(3) {
        let sim = item
            .get("similarity")
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32
            * 100.0;
        if sim < 85.0 {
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
            .unwrap_or("Anime Frame");
        let id = anilist.and_then(|a| a.get("id")).and_then(Value::as_u64);
        let ep = item
            .get("episode")
            .map(|v| v.to_string())
            .unwrap_or_else(|| "?".to_owned());
        let from = item.get("from").and_then(Value::as_f64).unwrap_or(0.0);
        let Some(id_num) = id else {
            continue;
        };
        let thumb = item
            .get("image")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        out.push(EngineMatch {
            engine: "Trace.moe".to_owned(),
            url: format!("https://anilist.co/anime/{id_num}"),
            title: format!("{title} (ep {ep} @ {from:.1}s)"),
            is_exact: sim >= 88.0,
            similarity_pct: Some(sim),
            image_url: thumb,
            creator: None,
            date_hint: None,
        });
    }
    out
}

// ============================================================================
// Stage 3: Cross-Engine Consensus Fusion, Confidence Scoring & dHash Verification
// ============================================================================

/// Assigns source authority tier (`0` = primary artist/creator platform, `3` = wallpaper mirror).
#[must_use]
pub fn classify_source_authority(url: &str) -> u8 {
    let u = url.to_ascii_lowercase();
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
        || u.contains("flickr.com")
        || u.contains("unsplash.com")
        || u.contains("500px.com")
        || u.contains("wikimedia.org")
        || u.contains("wikipedia.org")
        || u.contains("github.com")
        || u.contains("imdb.com")
        || u.contains("anilist.co")
        || u.contains("youtube.com")
        || u.contains("vimeo.com")
    {
        0
    } else if u.contains("x.com")
        || u.contains("twitter.com")
        || u.contains("instagram.com")
        || u.contains("bsky.app")
        || u.contains("facebook.com")
        || u.contains("reddit.com")
        || u.contains("tumblr.com")
        || u.contains("danbooru.donmai.us")
        || u.contains("gelbooru.com")
    {
        1
    } else if u.contains("alphacoders.com")
        || u.contains("wallhere.com")
        || u.contains("wallhaven.cc")
        || u.contains("wallpaper")
        || u.contains("pinterest.")
        || u.contains("zerochan.net")
        || u.contains("peakpx.com")
        || u.contains("uhdpaper.com")
        || u.contains("hdqwalls.com")
    {
        3
    } else {
        2
    }
}

/// Canonicalizes a URL (strips tracking query params like `utm_*`, `fbclid`, `ref`) for deduplication.
#[must_use]
pub fn canonicalize_source_url(raw: &str) -> String {
    let Ok(mut parsed) = url::Url::parse(raw.trim()) else {
        return raw.trim().to_owned();
    };
    let kept: Vec<(String, String)> = parsed
        .query_pairs()
        .filter(|(k, _)| {
            let low = k.to_ascii_lowercase();
            !low.starts_with("utm_")
                && !matches!(
                    low.as_str(),
                    "fbclid" | "gclid" | "ref" | "ref_src" | "si" | "mc_cid" | "mc_eid"
                )
        })
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    if kept.is_empty() {
        parsed.set_query(None);
    } else {
        parsed.query_pairs_mut().clear().extend_pairs(kept);
    }
    parsed.set_fragment(None);
    let s = parsed.to_string();
    s.trim_end_matches('/').to_owned()
}

/// Fuses raw matches across all 8 engines into consensus-ranked, confidence-scored candidates.
#[must_use]
pub fn fuse_reverse_matches(raw_matches: Vec<EngineMatch>) -> Vec<FusedReverseMatch> {
    let mut map: HashMap<String, FusedReverseMatch> = HashMap::new();

    for m in raw_matches {
        let canon = canonicalize_source_url(&m.url);
        let key = canon
            .trim_start_matches("https://")
            .trim_start_matches("http://")
            .trim_start_matches("www.")
            .to_ascii_lowercase();
        if key.is_empty() {
            continue;
        }
        let tier = classify_source_authority(&canon);
        if tier >= 4 {
            continue;
        }

        match map.get_mut(&key) {
            Some(existing) => {
                if !existing
                    .engines
                    .iter()
                    .any(|e| e.eq_ignore_ascii_case(&m.engine))
                {
                    existing.engines.push(m.engine);
                }
                existing.is_exact |= m.is_exact;
                if let Some(sim) = m.similarity_pct {
                    existing.similarity_pct =
                        Some(existing.similarity_pct.map_or(sim, |c| c.max(sim)));
                }
                if m.title.len() > existing.title.len() && !m.title.starts_with("http") {
                    existing.title = m.title;
                }
                if existing.creator.is_none() {
                    existing.creator = m.creator;
                }
                if existing.published_date.is_none() {
                    existing.published_date = m.date_hint;
                }
                if existing.image_url.is_none() {
                    existing.image_url = m.image_url;
                }
            }
            None => {
                map.insert(
                    key,
                    FusedReverseMatch {
                        url: canon,
                        title: m.title,
                        engines: vec![m.engine],
                        is_exact: m.is_exact,
                        similarity_pct: m.similarity_pct,
                        creator: m.creator,
                        published_date: m.date_hint,
                        image_url: m.image_url,
                        authority_tier: tier,
                        dhash_distance: None,
                        visual_verdict: VisualMatchVerdict::Unverified,
                        confidence_score: 0,
                    },
                );
            }
        }
    }

    let mut out: Vec<FusedReverseMatch> = map
        .into_values()
        .map(|mut item| {
            let mut score: i32 = 34;
            if item.is_exact {
                score += 24;
            }
            // Cross-engine consensus bonus (+20 per additional agreeing engine, up to +40)
            let extra_engines = item.engines.len().saturating_sub(1) as i32;
            score += (extra_engines * 20).min(40);
            // Primary creator authority tier bonus/penalty
            score += match item.authority_tier {
                0 => 18,
                1 => 10,
                2 => 0,
                _ => -18,
            };
            if let Some(sim) = item.similarity_pct {
                if sim >= 90.0 {
                    score += 18;
                } else if sim >= 80.0 {
                    score += 10;
                }
            }
            item.confidence_score = score.clamp(5, 98) as u8;
            item
        })
        .collect();

    out.sort_by(|a, b| {
        b.confidence_score
            .cmp(&a.confidence_score)
            .then_with(|| a.authority_tier.cmp(&b.authority_tier))
            .then_with(|| b.engines.len().cmp(&a.engines.len()))
    });
    out
}

struct CandidateVerification {
    page_title: Option<String>,
    creator: Option<String>,
    published_date: Option<String>,
    og_image_url: Option<String>,
    dhash_distance: Option<u32>,
}

async fn verify_and_enrich_candidate(
    http: &reqwest::Client,
    policy: &ThreadSandboxPolicy,
    page_url: &str,
    known_image_url: Option<&str>,
    query_hashes: Option<(u64, u64)>,
) -> CandidateVerification {
    let mut res = CandidateVerification {
        page_title: None,
        creator: None,
        published_date: None,
        og_image_url: known_image_url.map(ToOwned::to_owned),
        dhash_distance: None,
    };

    // 1. Fetch candidate page HTML to extract OpenGraph / JSON-LD title, creator, date & og:image
    if let Ok(parsed) = url::Url::parse(page_url)
        && let Some(host) = parsed.host_str()
        && check_network_host_allowed(host, policy).is_ok()
        && let Ok(resp) = http
            .get(page_url)
            .header("User-Agent", BROWSER_UA)
            .header("Accept", "text/html,application/xhtml+xml")
            .timeout(Duration::from_secs(6))
            .send()
            .await
        && resp.status().is_success()
        && let Ok(html) = resp.text().await
    {
        let head_slice: String = html.chars().take(64_000).collect();
        res.page_title = extract_meta_tag(&head_slice, "og:title")
            .or_else(|| extract_meta_tag(&head_slice, "twitter:title"))
            .or_else(|| extract_html_title(&head_slice));
        res.creator = extract_meta_tag(&head_slice, "author")
            .or_else(|| extract_meta_tag(&head_slice, "twitter:creator"))
            .or_else(|| extract_jsonld_author(&head_slice));
        res.published_date = extract_meta_tag(&head_slice, "article:published_time")
            .or_else(|| extract_jsonld_field(&head_slice, "datePublished"));
        if let Some(og_img) = extract_meta_tag(&head_slice, "og:image")
            && og_img.starts_with("http")
        {
            res.og_image_url = Some(og_img);
        }
    }

    // 2. Perceptual dHash verification: download candidate image & compute Hamming distance!
    if let (Some(q_pair), Some(img_url)) = (query_hashes, res.og_image_url.as_deref())
        && let Ok(parsed) = url::Url::parse(img_url)
        && let Some(host) = parsed.host_str()
        && check_network_host_allowed(host, policy).is_ok()
        && let Ok(resp) = http
            .get(img_url)
            .header("User-Agent", BROWSER_UA)
            .timeout(Duration::from_secs(6))
            .send()
            .await
        && resp.status().is_success()
        && let Ok(bytes) = resp.bytes().await
        && bytes.len() >= 1024
        && bytes.len() <= 12 * 1024 * 1024
        && let Some(cand_hash) = compute_dhash64(&bytes).await
    {
        res.dhash_distance = Some(min_dhash_distance(cand_hash, q_pair));
    }

    res
}

fn extract_meta_tag(html: &str, name: &str) -> Option<String> {
    let escaped = regex::escape(name);
    let pat1 = format!(
        r#"(?is)<meta[^>]+(?:property|name)=["']{escaped}["'][^>]+content=["']([^"']+)["']"#
    );
    let pat2 = format!(
        r#"(?is)<meta[^>]+content=["']([^"']+)["'][^>]+(?:property|name)=["']{escaped}["']"#
    );
    for pat in [pat1, pat2] {
        if let Ok(re) = Regex::new(&pat)
            && let Some(cap) = re.captures(html)
            && let Some(m) = cap.get(1)
        {
            let val = decode_html_entities(m.as_str()).trim().to_owned();
            if !val.is_empty() {
                return Some(val);
            }
        }
    }
    None
}

fn extract_html_title(html: &str) -> Option<String> {
    Regex::new(r"(?is)<title[^>]*>(.*?)</title>")
        .ok()?
        .captures(html)?
        .get(1)
        .map(|m| strip_tags_clean(m.as_str()))
        .filter(|s| !s.is_empty())
}

fn extract_jsonld_author(html: &str) -> Option<String> {
    let re = Regex::new(
        r#"(?is)"(?:author|creator)"\s*:\s*(?:\{[^}]{0,240}"name"\s*:\s*"([^"]{2,80})"|"([^"]{2,80})")"#,
    )
    .ok()?;
    let cap = re.captures(html)?;
    cap.get(1)
        .or_else(|| cap.get(2))
        .map(|m| decode_html_entities(m.as_str()).trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn extract_jsonld_field(html: &str, field: &str) -> Option<String> {
    let pat = format!(r#""{}"\s*:\s*"([^"]{{4,40}})""#, regex::escape(field));
    Regex::new(&pat)
        .ok()?
        .captures(html)?
        .get(1)
        .map(|m| m.as_str().trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn strip_tags_clean(raw: &str) -> String {
    let s = Regex::new(r"<[^>]+>")
        .map(|re| re.replace_all(raw, " ").into_owned())
        .unwrap_or_else(|_| raw.to_owned());
    decode_html_entities(&s)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

// ============================================================================
// Persistent 24-Hour SHA-256 Reverse-Search Cache
// ============================================================================

fn reverse_cache_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".sonic")
        .join("tmp")
        .join("reverse_cache")
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn load_cached_reverse_report(sha256: &str) -> Option<String> {
    let path = reverse_cache_dir().join(format!("{}.json", &sha256[..24.min(sha256.len())]));
    let raw = std::fs::read_to_string(path).ok()?;
    let entry: CachedReverseReport = serde_json::from_str(&raw).ok()?;
    if unix_now_secs().saturating_sub(entry.cached_at_unix) <= 24 * 3600 {
        Some(entry.report)
    } else {
        None
    }
}

fn save_cached_reverse_report(sha256: &str, report: &str) {
    let dir = reverse_cache_dir();
    if std::fs::create_dir_all(&dir).is_ok() {
        let path = dir.join(format!("{}.json", &sha256[..24.min(sha256.len())]));
        let entry = CachedReverseReport {
            cached_at_unix: unix_now_secs(),
            report: report.to_owned(),
        };
        if let Ok(json) = serde_json::to_string(&entry) {
            let _ = std::fs::write(path, json);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_pixiv_and_deviantart_filenames_and_canonicalizes_urls() {
        let pix = decode_filename_provenance_hints("98765432_p0_master1200.jpg");
        assert_eq!(pix.len(), 1);
        assert_eq!(pix[0].url, "https://www.pixiv.net/artworks/98765432");
        assert!(pix[0].is_exact);

        let da = decode_filename_provenance_hints("forest_shrine_by_vsalesv-d9k2abc.png");
        assert_eq!(da.len(), 1);
        assert!(da[0].url.contains("deviantart.com/vsalesv/art/d9k2abc"));
        assert_eq!(da[0].creator.as_deref(), Some("vsalesv"));

        assert_eq!(
            canonicalize_source_url(
                "https://www.artstation.com/artwork/lVY1zG/?utm_source=twitter&fbclid=123#top"
            ),
            "https://www.artstation.com/artwork/lVY1zG"
        );
    }

    #[test]
    fn consensus_fusion_ranks_multi_engine_primary_artist_above_wallpaper_mirror() {
        let matches = vec![
            EngineMatch {
                engine: "lens".to_owned(),
                url: "https://wall.alphacoders.com/big.php?i=999".to_owned(),
                title: "Forest Wallpaper".to_owned(),
                is_exact: true,
                similarity_pct: None,
                image_url: None,
                creator: None,
                date_hint: None,
            },
            EngineMatch {
                engine: "lens".to_owned(),
                url: "https://www.artstation.com/artwork/lVY1zG?utm_medium=share".to_owned(),
                title: "ArtStation".to_owned(),
                is_exact: true,
                similarity_pct: None,
                image_url: None,
                creator: None,
                date_hint: None,
            },
            EngineMatch {
                engine: "yandex".to_owned(),
                url: "https://www.artstation.com/artwork/lVY1zG".to_owned(),
                title: "The Red Witch — Victor Sales".to_owned(),
                is_exact: true,
                similarity_pct: None,
                image_url: None,
                creator: Some("Victor Sales".to_owned()),
                date_hint: None,
            },
            EngineMatch {
                engine: "SauceNAO".to_owned(),
                url: "https://www.artstation.com/artwork/lVY1zG".to_owned(),
                title: "The Red Witch".to_owned(),
                is_exact: true,
                similarity_pct: Some(96.4),
                image_url: None,
                creator: Some("Victor Sales".to_owned()),
                date_hint: None,
            },
        ];

        let fused = fuse_reverse_matches(matches);
        assert_eq!(fused.len(), 2);
        assert_eq!(fused[0].url, "https://www.artstation.com/artwork/lVY1zG");
        assert_eq!(fused[0].engines.len(), 3);
        assert!(fused[0].confidence_score >= 90);
        assert!(fused[0].confidence_score > fused[1].confidence_score + 30);
    }

    #[test]
    fn parses_saucenao_html_and_iqdb_html_and_dhash_verdicts() {
        let sn_html = r#"<div class="result"><table class="resulttable"><tr><td class="resulttableimage"><img src="https://img3.saucenao.com/thumb.jpg"/></td><td class="resulttablecontent"><div class="resultmatchinfo"><div class="resultsimilarityinfo">94.82%</div></div><div class="resulttitle"><strong>Crimson Forest</strong></div><div class="resultcontentcolumn"><strong>Creator:</strong> Victor Sales <a href="https://www.artstation.com/artwork/lVY1zG">ArtStation</a></div></td></tr></table></div>"#;
        let sn = parse_saucenao_html(sn_html);
        assert_eq!(sn.len(), 1);
        assert!(sn[0].is_exact);
        assert_eq!(sn[0].url, "https://www.artstation.com/artwork/lVY1zG");
        assert_eq!(sn[0].title, "Crimson Forest");

        let iqdb_html = r#"<table><tr><th>Best match</th></tr><tr><td><a href="//danbooru.donmai.us/posts/12345">link</a></td></tr><tr><td>92% similarity</td></tr></table>"#;
        let iq = parse_iqdb_html(iqdb_html);
        assert_eq!(iq.len(), 1);
        assert_eq!(iq[0].url, "https://danbooru.donmai.us/posts/12345");
        assert!(iq[0].is_exact);

        assert_eq!(
            classify_dhash_distance(3),
            VisualMatchVerdict::ExactVerified
        );
        assert_eq!(
            classify_dhash_distance(10),
            VisualMatchVerdict::CropOrReencodeVerified
        );
        assert_eq!(
            min_dhash_distance(0b1010_1100, (0b1111_0000, 0b1010_1101)),
            1
        );
    }

    #[test]
    fn rejects_placeholder_image_names_and_auto_resolves_session_attachments() {
        let ws = std::env::temp_dir();
        let empty_ctx = ToolExecutionContext::default();

        // Bogus placeholder like "image.jpg" in `url` or `path` with no attachment must fail fast!
        assert!(resolve_reference_image_input(None, Some("image.jpg"), &ws, &empty_ctx).is_err());
        assert!(resolve_reference_image_input(Some("image.jpg"), None, &ws, &empty_ctx).is_err());
        assert!(resolve_reference_image_input(None, None, &ws, &empty_ctx).is_err());

        // Real https URL succeeds directly.
        assert_eq!(
            resolve_reference_image_input(
                None,
                Some("https://example.com/photo.jpg"),
                &ws,
                &empty_ctx
            )
            .expect("valid https url"),
            ResolvedImageInput::PublicUrl("https://example.com/photo.jpg".to_owned())
        );

        // With an attached file in session context, hallucinated "image.jpg" OR omitted args
        // transparently bind to the real attached reference image!
        let tmp_img = ws.join("sonic_test_ref_img.jpg");
        std::fs::write(&tmp_img, b"\xFF\xD8\xFF\xE0test").expect("write temp file");
        let attached_ctx = ToolExecutionContext {
            attached_media_paths: vec![tmp_img.clone()],
            ..ToolExecutionContext::default()
        };
        let expected = ResolvedImageInput::LocalPath(tmp_img.to_string_lossy().into_owned());
        assert_eq!(
            resolve_reference_image_input(None, Some("image.jpg"), &ws, &attached_ctx)
                .expect("auto-resolve bogus url to attachment"),
            expected
        );
        assert_eq!(
            resolve_reference_image_input(Some("image.jpg"), None, &ws, &attached_ctx)
                .expect("auto-resolve bogus path to attachment"),
            expected
        );
        assert_eq!(
            resolve_reference_image_input(None, None, &ws, &attached_ctx)
                .expect("auto-resolve omitted args to attachment"),
            expected
        );
        let _ = std::fs::remove_file(&tmp_img);

        // Referential meta-query classifier prevents searching Bing for literal words.
        assert!(crate::mcp_research::is_referential_image_query(
            "visually similar to the provided image"
        ));
        assert!(crate::mcp_research::is_referential_image_query(
            "more pictures of this person"
        ));
        assert!(!crate::mcp_research::is_referential_image_query(
            "dark fantasy oil painting portrait"
        ));
    }

    /// Live benchmark of Sonic's 1000X parallel 8-engine reverse image search!
    #[tokio::test]
    async fn live_reverse_image_search_1000x_benchmark() {
        if std::env::var("SONIC_LIVE_REVERSE_1000X").is_err() {
            return;
        }
        let target = std::env::var("SONIC_LIVE_REVERSE_1000X")
            .ok()
            .filter(|s| s != "1" && Path::new(s).is_file())
            .unwrap_or_else(|| r"D:\images\f175004920.jpg".to_owned());
        if !Path::new(&target).is_file() {
            return;
        }

        let ws = std::env::temp_dir();
        let http = reqwest::Client::new();
        let policy = ThreadSandboxPolicy {
            network: ThreadNetworkPolicy::FullInternet,
            ..ThreadSandboxPolicy::default()
        };
        let pool = std::sync::Arc::new(crate::mcp_research::McpSessionPool::new());
        let ctx = ToolExecutionContext {
            browseros_mcp_url: Some("http://127.0.0.1:9010/mcp".to_owned()),
            browseros_mcp_enabled: true,
            mcp_pool: pool,
            attached_media_paths: vec![PathBuf::from(&target)],
            ..ToolExecutionContext::default()
        };
        let call = ParsedToolCall {
            name: "reverse_image_search".to_owned(),
            arguments: serde_json::json!({
                "path": target,
                "refresh": true,
                "include_similar": true
            }),
            raw_block: String::new(),
        };
        let t0 = Instant::now();
        let out = exec_reverse_image_search_1000x(&call, &policy, &ws, &http, &ctx, t0).await;
        eprintln!(
            "[REVERSE_1000X_LIVE] ok={} {}ms\n{}\n",
            out.exit_ok, out.duration_ms, out.output
        );
        assert!(out.exit_ok);
        assert!(out.output.contains("8-Engine Parallel Telemetry"));
        assert!(out.output.contains("Primary Source Verdict"));
    }
}
