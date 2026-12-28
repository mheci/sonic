//! Free, keyless, EXA-grade deep web search & content extraction for Sonic.
//!
//! Combines four zero-API-key backends in parallel with Reciprocal Rank Fusion (RRF),
//! unfiltered explicit-lookup support (`safe_search: "off"` by default), rich operators
//! (`site:`, `-site:`, `"exact phrase"`, `include_domains`, `exclude_domains`, `freshness`,
//! `category`, `objective`), and Exa-style clean Markdown content extraction:
//! 1. **Exa Free Keyless MCP (`https://mcp.exa.ai/mcp`)** — `web_search_exa` neural search
//!    with ready-to-use Markdown highlights & `web_fetch_exa` clean page reading (zero key).
//! 2. **Local / Custom SearXNG JSON API** (`SONIC_SEARXNG_URL` or auto-detected
//!    `http://127.0.0.1:8080/search?format=json&safesearch=0`) — unlimited self-hosted metasearch.
//! 3. **Brave Search (`search.brave.com`, `safesearch=off`)** — unfiltered exact/keyword web index.
//! 4. **Bing Web (`www.bing.com`, `adlt=off`)** — unfiltered exact/keyword web index with direct
//!    `u=a1<base64url>` canonical URL decoding.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::inbox::{ThreadNetworkPolicy, ThreadSandboxPolicy};
use crate::sandbox_tools::check_network_host_allowed;

const EXA_MCP_ENDPOINT: &str = "https://mcp.exa.ai/mcp";
const BROWSER_UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36";

/// Safe-search filtering mode (defaults to `Off` so explicit/unfiltered lookups work cleanly).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SafeSearchLevel {
    #[default]
    Off,
    Moderate,
    Strict,
}

impl SafeSearchLevel {
    #[must_use]
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("strict" | "high" | "on") => Self::Strict,
            Some("moderate" | "medium") => Self::Moderate,
            _ => Self::Off,
        }
    }

    #[must_use]
    pub const fn brave_param(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Moderate => "moderate",
            Self::Strict => "strict",
        }
    }

    #[must_use]
    pub const fn bing_param(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Moderate => "demote",
            Self::Strict => "strict",
        }
    }

    #[must_use]
    pub const fn searxng_param(self) -> &'static str {
        match self {
            Self::Off => "0",
            Self::Moderate => "1",
            Self::Strict => "2",
        }
    }
}

/// Optional search backend selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SearchEngineChoice {
    /// Parallel fusion of Exa MCP + Brave + Bing (+ local SearXNG if available),
    /// with automatic BrowserOS live unfiltered search fallback when HTTP engines rate-limit.
    #[default]
    Auto,
    Exa,
    Brave,
    Bing,
    Searxng,
    BrowserOs,
    All,
}

impl SearchEngineChoice {
    #[must_use]
    pub fn from_str_opt(s: Option<&str>) -> Self {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("exa" | "exa_mcp") => Self::Exa,
            Some("brave") => Self::Brave,
            Some("bing") => Self::Bing,
            Some("searxng" | "searx") => Self::Searxng,
            Some("browseros" | "browser" | "neo") => Self::BrowserOs,
            Some("all" | "fusion" | "multi") => Self::All,
            _ => Self::Auto,
        }
    }
}

/// Full EXA-grade search request passed into `run_deep_web_search`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebSearchRequest {
    pub query: String,
    pub objective: Option<String>,
    pub max_results: usize,
    pub engine: SearchEngineChoice,
    pub include_domains: Vec<String>,
    pub exclude_domains: Vec<String>,
    pub category: Option<String>,
    pub safe_search: SafeSearchLevel,
    pub freshness: Option<String>,
    pub extract_content: bool,
    pub exact: bool,
    /// Optional loopback BrowserOS MCP URL (e.g. `http://127.0.0.1:9010/mcp`) used for
    /// real-browser unfiltered search fallback when HTTP engines rate-limit.
    pub browseros_mcp_url: Option<String>,
}

impl WebSearchRequest {
    #[must_use]
    pub fn simple(query: impl Into<String>, max_results: usize) -> Self {
        Self {
            query: query.into(),
            objective: None,
            max_results: max_results.clamp(1, 15),
            engine: SearchEngineChoice::Auto,
            include_domains: Vec::new(),
            exclude_domains: Vec::new(),
            category: None,
            safe_search: SafeSearchLevel::Off,
            freshness: None,
            extract_content: true,
            exact: false,
            browseros_mcp_url: None,
        }
    }

    /// Parses rich Exa-style JSON arguments from a `web_search` tool call.
    #[must_use]
    pub fn from_tool_args(args: &Value) -> Self {
        let query = args
            .get("query")
            .or_else(|| args.get("q"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let objective = args
            .get("objective")
            .or_else(|| args.get("goal"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        let max_results = args
            .get("max_results")
            .or_else(|| args.get("num_results"))
            .or_else(|| args.get("numResults"))
            .or_else(|| args.get("limit"))
            .and_then(Value::as_u64)
            .unwrap_or(8)
            .clamp(1, 15) as usize;
        let engine = SearchEngineChoice::from_str_opt(args.get("engine").and_then(Value::as_str));
        let include_domains = parse_string_list(
            args.get("include_domains")
                .or_else(|| args.get("domains"))
                .or_else(|| args.get("site")),
        );
        let exclude_domains = parse_string_list(args.get("exclude_domains"));
        let category = args
            .get("category")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        let safe_search = SafeSearchLevel::from_str_opt(
            args.get("safe_search")
                .or_else(|| args.get("safesearch"))
                .and_then(Value::as_str),
        );
        let freshness = args
            .get("freshness")
            .or_else(|| args.get("time_range"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        let extract_content = args
            .get("extract_content")
            .or_else(|| args.get("include_text"))
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let exact = args
            .get("exact")
            .or_else(|| args.get("exact_match"))
            .and_then(Value::as_bool)
            .unwrap_or(false);

        Self {
            query,
            objective,
            max_results,
            engine,
            include_domains,
            exclude_domains,
            category,
            safe_search,
            freshness,
            extract_content,
            exact,
            browseros_mcp_url: None,
        }
    }

    /// Builds the operator-enriched query string (`"..."`, `site:`, `-site:`) for keyword engines.
    #[must_use]
    pub fn build_operator_query(&self) -> String {
        let mut parts = Vec::new();
        let base = self.query.trim();
        if self.exact && !base.starts_with('"') && !base.contains("site:") {
            parts.push(format!("\"{base}\""));
        } else {
            parts.push(base.to_owned());
        }
        if !self.include_domains.is_empty() {
            if self.include_domains.len() == 1 {
                parts.push(format!("site:{}", clean_domain(&self.include_domains[0])));
            } else {
                let ors = self
                    .include_domains
                    .iter()
                    .map(|d| format!("site:{}", clean_domain(d)))
                    .collect::<Vec<_>>()
                    .join(" OR ");
                parts.push(format!("({ors})"));
            }
        }
        for d in &self.exclude_domains {
            let cd = clean_domain(d);
            if !cd.is_empty() {
                parts.push(format!("-site:{cd}"));
            }
        }
        parts.join(" ")
    }

    /// Builds the Exa neural query (adding `category:people` / `category:company` / domain hints).
    #[must_use]
    pub fn build_exa_query(&self) -> String {
        let mut q = self.build_operator_query();
        if let Some(ref cat) = self.category {
            match cat.as_str() {
                "people" | "person" => q = format!("category:people {q}"),
                "company" | "companies" => q = format!("category:company {q}"),
                _ => {}
            }
        }
        q
    }
}

/// Normalized search hit returned by any backend before Reciprocal Rank Fusion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchHit {
    pub title: String,
    pub url: String,
    pub snippet: String,
    pub highlights: Option<String>,
    pub published: Option<String>,
    pub author: Option<String>,
    pub engine: String,
}

/// Backward-compatible wrapper used across `sandbox_tools` and `mcp_research`.
pub async fn run_sandboxed_web_search(
    query: &str,
    max_results: usize,
    policy: &ThreadSandboxPolicy,
    http: &reqwest::Client,
) -> Result<String, String> {
    let req = WebSearchRequest::simple(query, max_results);
    run_deep_web_search(&req, policy, http).await
}

/// Executes EXA-grade multi-engine deep web search subject to `ThreadSandboxPolicy`.
pub async fn run_deep_web_search(
    req: &WebSearchRequest,
    policy: &ThreadSandboxPolicy,
    http: &reqwest::Client,
) -> Result<String, String> {
    let q = req.query.trim();
    if q.is_empty() {
        return Err("web_search requires a non-empty `query`.".to_owned());
    }
    if matches!(policy.network, ThreadNetworkPolicy::Blocked) {
        return Err(
            "SANDBOX BLOCKED: Internet access is set to 'No internet' for this thread. Switch the thread network rule in the top header pill to 'Full internet' to run web_search."
                .to_owned(),
        );
    }

    let op_query = req.build_operator_query();
    let exa_query = req.build_exa_query();
    let per_engine_limit = req.max_results.clamp(3, 12);

    let want_exa = matches!(
        req.engine,
        SearchEngineChoice::Auto | SearchEngineChoice::Exa | SearchEngineChoice::All
    ) && check_network_host_allowed("mcp.exa.ai", policy).is_ok();
    let want_brave = matches!(
        req.engine,
        SearchEngineChoice::Auto | SearchEngineChoice::Brave | SearchEngineChoice::All
    ) && check_network_host_allowed("search.brave.com", policy).is_ok();
    let want_bing = matches!(
        req.engine,
        SearchEngineChoice::Auto | SearchEngineChoice::Bing | SearchEngineChoice::All
    ) && check_network_host_allowed("www.bing.com", policy).is_ok();
    let want_searxng = matches!(
        req.engine,
        SearchEngineChoice::Auto | SearchEngineChoice::Searxng | SearchEngineChoice::All
    );

    if !want_exa && !want_brave && !want_bing && !want_searxng {
        return Err(
            "SANDBOX BLOCKED: None of the search engine hosts (`mcp.exa.ai`, `search.brave.com`, `www.bing.com`) are permitted under this thread's allowed-sites policy."
                .to_owned(),
        );
    }

    // Run all selected free backends concurrently!
    let exa_fut = async {
        if want_exa {
            search_exa_mcp(http, &exa_query, req.objective.as_deref(), per_engine_limit).await
        } else {
            Err("skipped".to_owned())
        }
    };
    let brave_fut = async {
        if want_brave {
            search_brave_web(
                http,
                &op_query,
                per_engine_limit,
                req.safe_search,
                req.freshness.as_deref(),
            )
            .await
        } else {
            Err("skipped".to_owned())
        }
    };
    let bing_fut = async {
        if want_bing {
            search_bing_web(
                http,
                &op_query,
                per_engine_limit,
                req.safe_search,
                req.freshness.as_deref(),
            )
            .await
        } else {
            Err("skipped".to_owned())
        }
    };
    let searx_fut = async {
        if want_searxng {
            search_searxng_if_available(
                http,
                &op_query,
                per_engine_limit,
                req.safe_search,
                req.freshness.as_deref(),
                req.category.as_deref(),
                policy,
            )
            .await
        } else {
            Err("skipped".to_owned())
        }
    };

    let (exa_res, brave_res, bing_res, searx_res) =
        tokio::join!(exa_fut, brave_fut, bing_fut, searx_fut);

    let mut ranked_lists: Vec<(&str, f64, Vec<SearchHit>)> = Vec::new();
    let mut active_engines: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();

    // Weight Exa slightly higher when neural/content-rich, and Brave/Bing/SearXNG high for
    // exact/explicit unfiltered coverage!
    let exact_bias = req.exact || q.contains('"') || q.contains("site:") || q.contains("inurl:");
    let exa_weight = if exact_bias { 1.10 } else { 1.35 };

    match exa_res {
        Ok(hits) if !hits.is_empty() => {
            active_engines.push(format!("Exa ({})", hits.len()));
            ranked_lists.push(("Exa", exa_weight, hits));
        }
        Err(e) if e != "skipped" => errors.push(format!("Exa: {e}")),
        _ => {}
    }

    if let Ok(hits) = searx_res
        && !hits.is_empty()
    {
        active_engines.push(format!("SearXNG ({})", hits.len()));
        ranked_lists.push(("SearXNG", 1.25, hits));
    }

    match brave_res {
        Ok(hits) if !hits.is_empty() => {
            active_engines.push(format!("Brave ({})", hits.len()));
            ranked_lists.push(("Brave", if exact_bias { 1.30 } else { 1.10 }, hits));
        }
        Err(e) if e != "skipped" => errors.push(format!("Brave: {e}")),
        _ => {}
    }

    match bing_res {
        Ok(hits) if !hits.is_empty() => {
            active_engines.push(format!("Bing ({})", hits.len()));
            ranked_lists.push(("Bing", if exact_bias { 1.20 } else { 1.0 }, hits));
        }
        Err(e) if e != "skipped" => errors.push(format!("Bing: {e}")),
        _ => {}
    }

    let mut fused = fuse_results_rrf(
        ranked_lists,
        &req.include_domains,
        &req.exclude_domains,
        req.max_results,
    );

    // Backend 5: Live BrowserOS real-browser unfiltered search (DuckDuckGo kp=-2 / Bing adlt=off)
    // Used explicitly when `engine: "browseros"` OR automatically whenever HTTP engines rate-limit
    // or return empty results!
    let want_browseros = matches!(req.engine, SearchEngineChoice::BrowserOs)
        || (fused.is_empty()
            && matches!(
                req.engine,
                SearchEngineChoice::Auto | SearchEngineChoice::All
            ));
    if want_browseros {
        let bos_url = req.browseros_mcp_url.clone().or_else(|| {
            let det = sonic_agent::detect_browsers();
            det.browseros_mcp
                .filter(|b| b.installed || b.running)
                .map(|b| b.mcp_url)
        });
        if let Some(ref mcp_url) = bos_url {
            match search_via_browseros(mcp_url, &op_query, per_engine_limit, req.safe_search).await
            {
                Ok(hits) if !hits.is_empty() => {
                    active_engines.push(format!("BrowserOS ({})", hits.len()));
                    let bos_fused = fuse_results_rrf(
                        vec![("BrowserOS", 1.3, hits)],
                        &req.include_domains,
                        &req.exclude_domains,
                        req.max_results,
                    );
                    if !bos_fused.is_empty() {
                        fused = bos_fused;
                    }
                }
                Err(e) => errors.push(format!("BrowserOS: {e}")),
                _ => {}
            }
        }
    }

    if fused.is_empty() {
        let diag = if errors.is_empty() {
            String::new()
        } else {
            format!(" ({})", errors.join("; "))
        };
        return Ok(format!(
            "No web search results found for `{op_query}`{diag}."
        ));
    }

    // EXA-style deep content extraction: for top 3 hits that lack full highlights (e.g. came
    // from Brave/Bing/SearXNG when Exa didn't cover that exact/explicit URL), extract clean
    // readable page passages in parallel!
    if req.extract_content {
        let need_extract_indices: Vec<usize> = fused
            .iter()
            .enumerate()
            .filter(|(_, h)| h.highlights.as_deref().map(str::len).unwrap_or(0) < 180)
            .map(|(i, _)| i)
            .take(3)
            .collect();

        if !need_extract_indices.is_empty() {
            let urls_to_fetch: Vec<(usize, String)> = need_extract_indices
                .into_iter()
                .map(|i| (i, fused[i].url.clone()))
                .collect();

            // Fetch pages directly in parallel (respecting thread network policy)
            let extract_futs = urls_to_fetch.iter().map(|(idx, u)| {
                let http_c = http.clone();
                let policy_c = policy.clone();
                let q_c = q.to_owned();
                let u_c = u.clone();
                let i = *idx;
                async move {
                    let excerpt =
                        fetch_and_extract_page_excerpt(&http_c, &u_c, &q_c, &policy_c).await;
                    (i, excerpt)
                }
            });
            for (idx, excerpt_opt) in futures::future::join_all(extract_futs).await {
                if let Some(excerpt) = excerpt_opt
                    && !excerpt.is_empty()
                {
                    fused[idx].highlights = Some(excerpt);
                }
            }
        }
    }

    let mut out = format!(
        "Deep Web Search results for `{op_query}` [engines: {} | safe_search: {}]:\n\n",
        active_engines.join(" + "),
        req.safe_search.brave_param()
    );
    for (idx, hit) in fused.into_iter().enumerate() {
        let mut meta_bits = vec![hit.engine.clone()];
        if let Some(ref pub_d) = hit.published
            && !pub_d.is_empty()
            && pub_d != "N/A"
        {
            meta_bits.push(pub_d.clone());
        }
        if let Some(ref auth) = hit.author
            && !auth.is_empty()
            && auth != "N/A"
        {
            meta_bits.push(format!("by {auth}"));
        }
        out.push_str(&format!(
            "{}. [{}]({}) ({})\n",
            idx + 1,
            hit.title.replace(['[', ']'], ""),
            hit.url,
            meta_bits.join(" · ")
        ));
        if !hit.snippet.trim().is_empty() {
            out.push_str(&format!("   Summary: {}\n", hit.snippet.trim()));
        }
        if let Some(ref hl) = hit.highlights
            && !hl.trim().is_empty()
        {
            let clipped: String = hl.trim().chars().take(1200).collect();
            out.push_str(&format!(
                "   Content Excerpt:\n   {}\n",
                clipped.replace('\n', "\n   ")
            ));
        }
        out.push('\n');
    }
    Ok(out)
}

// ============================================================================
// Backend 1: Exa Free Keyless MCP (`https://mcp.exa.ai/mcp`)
// ============================================================================

async fn search_exa_mcp(
    http: &reqwest::Client,
    query: &str,
    objective: Option<&str>,
    num_results: usize,
) -> Result<Vec<SearchHit>, String> {
    let eff_objective = objective
        .filter(|s| !s.trim().is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            format!(
                "Find authoritative, exact, and directly relevant pages for: {query}. Pull key facts, details, and clean excerpts."
            )
        });
    let payload = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "web_search_exa",
            "arguments": {
                "query": query,
                "objective": eff_objective,
                "numResults": num_results.clamp(1, 10)
            }
        }
    });

    let mut req_builder = http
        .post(EXA_MCP_ENDPOINT)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json, text/event-stream")
        .timeout(Duration::from_secs(12));
    if let Ok(key) = std::env::var("EXA_API_KEY")
        && !key.trim().is_empty()
    {
        req_builder = req_builder.header("x-api-key", key.trim());
    }
    let resp = req_builder
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("request error: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let body = resp.text().await.map_err(|e| format!("read error: {e}"))?;
    let text_blob = extract_mcp_sse_or_json_text(&body).ok_or_else(|| {
        let preview: String = body.chars().take(220).collect();
        format!("empty MCP payload ({} bytes: {preview})", body.len())
    })?;
    let hits = parse_exa_mcp_text_results(&text_blob, num_results);
    if hits.is_empty() {
        let preview: String = text_blob.chars().take(220).collect();
        return Err(format!(
            "0 parsed hits ({} chars: {preview})",
            text_blob.len()
        ));
    }
    Ok(hits)
}

/// Extracts the `result.content[0].text` payload from either raw JSON or `event: message / data: {...}` SSE.
#[must_use]
pub fn extract_mcp_sse_or_json_text(raw: &str) -> Option<String> {
    let parse_rpc = |s: &str| -> Option<String> {
        let v: Value = serde_json::from_str(s.trim()).ok()?;
        let items = v.pointer("/result/content")?.as_array()?;
        let mut parts = Vec::new();
        for item in items {
            if let Some(txt) = item.get("text").and_then(Value::as_str)
                && !txt.trim().is_empty()
            {
                parts.push(txt.to_owned());
            }
        }
        (!parts.is_empty()).then(|| parts.join("\n"))
    };

    if let Some(direct) = parse_rpc(raw) {
        return Some(direct);
    }
    for line in raw.lines() {
        if let Some(data) = line.trim().strip_prefix("data:")
            && let Some(parsed) = parse_rpc(data)
        {
            return Some(parsed);
        }
    }
    None
}

/// Parses Exa MCP's `Title: ... / URL: ... / Published: ... / Author: ... / Highlights: ...` blocks.
#[must_use]
pub fn parse_exa_mcp_text_results(raw: &str, limit: usize) -> Vec<SearchHit> {
    let mut out = Vec::new();
    let mut cur_title = String::new();
    let mut cur_url = String::new();
    let mut cur_pub: Option<String> = None;
    let mut cur_author: Option<String> = None;
    let mut cur_hl = String::new();
    let mut in_hl = false;

    let flush = |out: &mut Vec<SearchHit>,
                 title: &mut String,
                 url: &mut String,
                 pub_d: &mut Option<String>,
                 author: &mut Option<String>,
                 hl: &mut String,
                 in_hl_flag: &mut bool| {
        if !url.is_empty() && (url.starts_with("http://") || url.starts_with("https://")) {
            let clean_hl = hl.trim().to_owned();
            let snippet = clean_hl
                .lines()
                .find(|l| {
                    let t = l.trim();
                    t.len() >= 25 && !t.starts_with('#') && !t.starts_with("```")
                })
                .map(|l| l.trim().chars().take(240).collect::<String>())
                .unwrap_or_default();
            out.push(SearchHit {
                title: if title.trim().is_empty() {
                    url.clone()
                } else {
                    title.trim().to_owned()
                },
                url: url.trim().to_owned(),
                snippet,
                highlights: (!clean_hl.is_empty()).then_some(clean_hl),
                published: pub_d.take(),
                author: author.take(),
                engine: "Exa".to_owned(),
            });
        }
        title.clear();
        url.clear();
        *pub_d = None;
        *author = None;
        hl.clear();
        *in_hl_flag = false;
    };

    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Title:") {
            flush(
                &mut out,
                &mut cur_title,
                &mut cur_url,
                &mut cur_pub,
                &mut cur_author,
                &mut cur_hl,
                &mut in_hl,
            );
            if out.len() >= limit {
                break;
            }
            cur_title = rest.trim().to_owned();
        } else if let Some(rest) = trimmed.strip_prefix("URL:") {
            cur_url = rest.trim().to_owned();
        } else if let Some(rest) = trimmed.strip_prefix("Published:") {
            let val = rest.trim();
            if !val.is_empty() && val != "N/A" {
                cur_pub = Some(val.to_owned());
            }
        } else if let Some(rest) = trimmed.strip_prefix("Author:") {
            let val = rest.trim();
            if !val.is_empty() && val != "N/A" {
                cur_author = Some(val.to_owned());
            }
        } else if trimmed.starts_with("Highlights:") || trimmed.starts_with("Text:") {
            in_hl = true;
            if let Some((_, after)) = trimmed.split_once(':')
                && !after.trim().is_empty()
            {
                cur_hl.push_str(after.trim());
                cur_hl.push('\n');
            }
        } else if trimmed == "---" && !cur_url.is_empty() {
            flush(
                &mut out,
                &mut cur_title,
                &mut cur_url,
                &mut cur_pub,
                &mut cur_author,
                &mut cur_hl,
                &mut in_hl,
            );
            if out.len() >= limit {
                break;
            }
        } else if in_hl && cur_hl.len() < 1800 {
            cur_hl.push_str(line);
            cur_hl.push('\n');
        }
    }
    if out.len() < limit {
        flush(
            &mut out,
            &mut cur_title,
            &mut cur_url,
            &mut cur_pub,
            &mut cur_author,
            &mut cur_hl,
            &mut in_hl,
        );
    }
    out.truncate(limit);
    out
}

// ============================================================================
// Backend 2: Local / Custom SearXNG JSON API (100% Unfiltered & Unlimited)
// ============================================================================

async fn search_searxng_if_available(
    http: &reqwest::Client,
    query: &str,
    limit: usize,
    safe: SafeSearchLevel,
    freshness: Option<&str>,
    category: Option<&str>,
    policy: &ThreadSandboxPolicy,
) -> Result<Vec<SearchHit>, String> {
    let base_url = std::env::var("SONIC_SEARXNG_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "http://127.0.0.1:8080".to_owned());

    let parsed = url::Url::parse(&base_url).map_err(|_| "invalid SearXNG URL".to_owned())?;
    check_network_host_allowed(parsed.host_str().unwrap_or(""), policy)?;

    let encoded: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();
    let mut url = format!(
        "{base_url}/search?q={encoded}&format=json&safesearch={}",
        safe.searxng_param()
    );
    if let Some(f) = freshness
        && matches!(f, "day" | "week" | "month" | "year")
    {
        url.push_str(&format!("&time_range={f}"));
    }
    if let Some(cat) = category {
        let sx_cat = match cat {
            "research" | "academic" => Some("science"),
            "code" => Some("it"),
            "news" => Some("news"),
            "media" | "images" => Some("images"),
            _ => None,
        };
        if let Some(c) = sx_cat {
            url.push_str(&format!("&categories={c}"));
        }
    }

    let timeout = if base_url.contains("127.0.0.1") || base_url.contains("localhost") {
        Duration::from_millis(1200)
    } else {
        Duration::from_secs(8)
    };
    let resp = http
        .get(&url)
        .header("Accept", "application/json")
        .timeout(timeout)
        .send()
        .await
        .map_err(|_| "skipped".to_owned())?;
    if !resp.status().is_success() {
        return Err("skipped".to_owned());
    }
    let val: Value = resp.json().await.map_err(|_| "skipped".to_owned())?;
    Ok(parse_searxng_json_results(&val, limit))
}

/// Parses SearXNG `/search?format=json` results into normalized `SearchHit`s.
#[must_use]
pub fn parse_searxng_json_results(val: &Value, limit: usize) -> Vec<SearchHit> {
    val.get("results")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    let url = item.get("url").and_then(Value::as_str)?.trim().to_owned();
                    if !url.starts_with("http://") && !url.starts_with("https://") {
                        return None;
                    }
                    let title = item
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or(&url)
                        .trim()
                        .to_owned();
                    let snippet = item
                        .get("content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_owned();
                    let published = item
                        .get("publishedDate")
                        .and_then(Value::as_str)
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty());
                    let engine = item
                        .get("engine")
                        .and_then(Value::as_str)
                        .map(|e| format!("SearXNG/{e}"))
                        .unwrap_or_else(|| "SearXNG".to_owned());
                    Some(SearchHit {
                        title,
                        url,
                        snippet,
                        highlights: None,
                        published,
                        author: None,
                        engine,
                    })
                })
                .take(limit)
                .collect()
        })
        .unwrap_or_default()
}

// ============================================================================
// Backend 3: Brave Search (`safesearch=off`, Unfiltered Exact/Keyword Index)
// ============================================================================

async fn search_brave_web(
    http: &reqwest::Client,
    query: &str,
    limit: usize,
    safe: SafeSearchLevel,
    freshness: Option<&str>,
) -> Result<Vec<SearchHit>, String> {
    let encoded: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();
    let mut url = format!(
        "https://search.brave.com/search?q={encoded}&safesearch={}",
        safe.brave_param()
    );
    if let Some(f) = freshness {
        let tf = match f {
            "day" | "24h" => Some("pd"),
            "week" | "7d" => Some("pw"),
            "month" | "30d" => Some("pm"),
            "year" | "1y" => Some("py"),
            _ => None,
        };
        if let Some(t) = tf {
            url.push_str(&format!("&tf={t}"));
        }
    }

    let resp = http
        .get(&url)
        .header("User-Agent", BROWSER_UA)
        .header("Accept", "text/html,application/xhtml+xml")
        .header("Accept-Language", "en-US,en;q=0.9")
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| format!("request error: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let html = resp.text().await.map_err(|e| format!("read error: {e}"))?;
    Ok(parse_brave_web_results(&html, limit))
}

/// Parses Brave Search's embedded `{title:"...",url:"https://...",...}` results and HTML snippets.
#[must_use]
pub fn parse_brave_web_results(html: &str, limit: usize) -> Vec<SearchHit> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    // Extract structured Svelte result objects: {title:"...",url:"https://...",...description:"..."}
    let Ok(obj_re) =
        Regex::new(r#"\{title:"([^"\\]*(?:\\.[^"\\]*)*)",url:"(https?://[^"\\]+)"([^}]{0,700})"#)
    else {
        return out;
    };
    let desc_re = Regex::new(r#"description:"([^"\\]*(?:\\.[^"\\]*)*)""#).ok();

    for caps in obj_re.captures_iter(html) {
        let raw_title = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let raw_url = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        let tail = caps.get(3).map(|m| m.as_str()).unwrap_or("");

        if raw_url.contains("search.brave.com")
            || raw_url.contains("imgs.search.brave.com")
            || raw_url.contains("cdn.search.brave.com")
        {
            continue;
        }
        let clean_url = unescape_js_string(raw_url);
        let key = canonical_url_key(&clean_url);
        if !seen.insert(key) {
            continue;
        }
        let title = strip_html_tags(&unescape_js_string(raw_title));
        if title.len() < 2 {
            continue;
        }
        let snippet = desc_re
            .as_ref()
            .and_then(|re| re.captures(tail))
            .and_then(|c| c.get(1))
            .map(|m| strip_html_tags(&unescape_js_string(m.as_str())))
            .unwrap_or_default();

        out.push(SearchHit {
            title,
            url: clean_url,
            snippet,
            highlights: None,
            published: None,
            author: None,
            engine: "Brave".to_owned(),
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

// ============================================================================
// Backend 4: Bing Web (`adlt=off`, Unfiltered Exact/Keyword + Base64URL Decode)
// ============================================================================

async fn search_bing_web(
    http: &reqwest::Client,
    query: &str,
    limit: usize,
    safe: SafeSearchLevel,
    freshness: Option<&str>,
) -> Result<Vec<SearchHit>, String> {
    let encoded: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();
    let mut url = format!(
        "https://www.bing.com/search?q={encoded}&adlt={}&cc=US&setlang=en-US",
        safe.bing_param()
    );
    if let Some(f) = freshness {
        let filt = match f {
            "day" | "24h" => Some("ex1%3a%22ez1%22"),
            "week" | "7d" => Some("ex1%3a%22ez2%22"),
            "month" | "30d" => Some("ex1%3a%22ez3%22"),
            _ => None,
        };
        if let Some(v) = filt {
            url.push_str(&format!("&filters={v}"));
        }
    }

    let resp = http
        .get(&url)
        .header("User-Agent", BROWSER_UA)
        .header("Accept", "text/html,application/xhtml+xml")
        .header("Accept-Language", "en-US,en;q=0.9")
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| format!("request error: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("HTTP {}", resp.status()));
    }
    let html = resp.text().await.map_err(|e| format!("read error: {e}"))?;
    Ok(parse_bing_web_results(&html, limit))
}

/// Parses Bing `<li class="b_algo">` results, decoding `u=a1<base64url>` straight to direct URLs.
#[must_use]
pub fn parse_bing_web_results(html: &str, limit: usize) -> Vec<SearchHit> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let Ok(block_re) = Regex::new(r#"(?s)<li[^>]*class="[^"]*b_algo[^"]*"[^>]*>(.*?)</li>"#) else {
        return out;
    };
    let Ok(link_re) = Regex::new(r#"(?s)<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#) else {
        return out;
    };
    let snippet_re = Regex::new(r#"(?s)<p[^>]*>(.*?)</p>"#).ok();

    for cap in block_re.captures_iter(html) {
        let block = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let Some(lcap) = link_re.captures(block) else {
            continue;
        };
        let raw_href = decode_basic_entities(lcap.get(1).map(|m| m.as_str()).unwrap_or(""));
        let url = decode_bing_redirect_url(&raw_href);
        if !url.starts_with("http://") && !url.starts_with("https://") {
            continue;
        }
        if !seen.insert(canonical_url_key(&url)) {
            continue;
        }
        let title = strip_html_tags(lcap.get(2).map(|m| m.as_str()).unwrap_or(""));
        if title.is_empty() {
            continue;
        }
        let snippet = snippet_re
            .as_ref()
            .and_then(|re| re.captures(block))
            .and_then(|c| c.get(1))
            .map(|m| strip_html_tags(m.as_str()))
            .unwrap_or_default();

        out.push(SearchHit {
            title,
            url,
            snippet,
            highlights: None,
            published: None,
            author: None,
            engine: "Bing".to_owned(),
        });
        if out.len() >= limit {
            break;
        }
    }
    out
}

/// Decodes Bing's `https://www.bing.com/ck/a?...&u=a1<base64url>` tracking redirect to the raw URL.
#[must_use]
pub fn decode_bing_redirect_url(raw: &str) -> String {
    if let Ok(parsed) = url::Url::parse(raw)
        && parsed.host_str().is_some_and(|h| h.ends_with("bing.com"))
    {
        for (k, v) in parsed.query_pairs() {
            if k == "u"
                && let Some(b64) = v.strip_prefix("a1")
                && let Some(decoded_bytes) = decode_base64url(b64)
                && let Ok(decoded_url) = String::from_utf8(decoded_bytes)
                && (decoded_url.starts_with("http://") || decoded_url.starts_with("https://"))
            {
                return decoded_url;
            }
        }
    }
    raw.to_owned()
}

// ============================================================================
// Backend 5: BrowserOS Live Unfiltered Search (Real Browser Fallback, Anti-CAPTCHA Safe)
// ============================================================================

async fn search_via_browseros(
    mcp_url: &str,
    query: &str,
    limit: usize,
    safe: SafeSearchLevel,
) -> Result<Vec<SearchHit>, String> {
    let q_enc: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();
    let ddg_kp = match safe {
        SafeSearchLevel::Off => "-2",
        SafeSearchLevel::Moderate => "-1",
        SafeSearchLevel::Strict => "1",
    };
    let bing_adlt = safe.bing_param();
    let ddg_url_json = serde_json::to_string(&format!(
        "https://duckduckgo.com/?q={q_enc}&kp={ddg_kp}&ia=web"
    ))
    .unwrap_or_else(|_| "\"\"".to_owned());
    let bing_url_json = serde_json::to_string(&format!(
        "https://www.bing.com/search?q={q_enc}&adlt={bing_adlt}&cc=US&setlang=en-US"
    ))
    .unwrap_or_else(|_| "\"\"".to_owned());

    let js = format!(
        r#"
const ddgUrl = {ddg_url_json};
const bingUrl = {bing_url_json};
const maxItems = {limit};

const isBotGate = async (p) => {{
  const u = (p.url() || '').toLowerCase();
  if (u.includes('captcha') || u.includes('sorry/index') || u.includes('challenge')) return true;
  const txt = await p.evaluate(() => (document.body?.innerText || '').slice(0, 900).toLowerCase()).catch(() => '');
  return txt.includes('are not a robot') || txt.includes('verify you are human') || txt.includes('turnstile');
}};

const task = await neo.createTask('sonic-web-search');
const page = await task.newPage();
let items = [];

try {{
  // 1. DuckDuckGo live browser search (kp=-2 unfiltered)
  try {{
    await page.goto(ddgUrl, {{ waitUntil: 'domcontentloaded', timeout: 15000 }});
    await page.waitForTimeout(1800);
    if (!(await isBotGate(page))) {{
      items = await page.evaluate((lim) => {{
        const out = [];
        const seen = new Set();
        const cards = document.querySelectorAll('article[data-testid="result"], li[data-layout="organic"], .result');
        for (const c of cards) {{
          const a = c.querySelector('a[data-testid="result-title-a"], h2 a[href^="http"], a.result__a[href^="http"]');
          if (!a) continue;
          const href = a.href || '';
          if (!href.startsWith('http') || href.includes('duckduckgo.com')) continue;
          if (seen.has(href)) continue;
          seen.add(href);
          const title = (a.innerText || '').trim();
          const sn = (c.querySelector('[data-result="snippet"], .OgdwYG6KE2qthn9XQWFC, .result__snippet')?.innerText || '').trim();
          if (title) out.push({{ title, url: href, snippet: sn.slice(0, 320), engine: 'BrowserOS/DDG' }});
          if (out.length >= lim) break;
        }}
        return out;
      }}, maxItems);
    }}
  }} catch (_) {{}}

  // 2. Fallback to Bing live browser search (adlt=off unfiltered) if DDG returned empty
  if (items.length === 0) {{
    try {{
      await page.goto(bingUrl, {{ waitUntil: 'domcontentloaded', timeout: 15000 }});
      await page.waitForTimeout(1500);
      if (!(await isBotGate(page))) {{
        items = await page.evaluate((lim) => {{
          const out = [];
          const seen = new Set();
          for (const li of document.querySelectorAll('li.b_algo')) {{
            const a = li.querySelector('h2 a[href^="http"]');
            if (!a) continue;
            const href = a.href || '';
            if (!href.startsWith('http') || seen.has(href)) continue;
            seen.add(href);
            const title = (a.innerText || '').trim();
            const sn = (li.querySelector('.b_caption p, p')?.innerText || '').trim();
            if (title) out.push({{ title, url: href, snippet: sn.slice(0, 320), engine: 'BrowserOS/Bing' }});
            if (out.length >= lim) break;
          }}
          return out;
        }}, maxItems);
      }}
    }} catch (_) {{}}
  }}
}} finally {{
  await page.close().catch(() => {{}});
}}
return items;
"#
    );

    let raw = tokio::time::timeout(
        Duration::from_secs(30),
        sonic_agent::invoke_browseros_mcp_run(mcp_url, &js),
    )
    .await
    .map_err(|_| "BrowserOS search timed out".to_owned())?
    .map_err(|e| format!("BrowserOS search error: {e}"))?;

    let arr_val: Option<Value> = raw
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
        .or_else(|| raw.is_array().then_some(raw));

    let Some(arr) = arr_val.as_ref().and_then(Value::as_array) else {
        return Ok(Vec::new());
    };
    Ok(arr
        .iter()
        .filter_map(|v| {
            let raw_url = v.get("url").and_then(Value::as_str)?.trim();
            let url = decode_bing_redirect_url(raw_url);
            if !url.starts_with("http://") && !url.starts_with("https://") {
                return None;
            }
            let title = v
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or(&url)
                .trim()
                .to_owned();
            let snippet = v
                .get("snippet")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let engine = v
                .get("engine")
                .and_then(Value::as_str)
                .unwrap_or("BrowserOS")
                .to_owned();
            Some(SearchHit {
                title,
                url,
                snippet,
                highlights: None,
                published: None,
                author: None,
                engine,
            })
        })
        .take(limit)
        .collect())
}

// ============================================================================
// Reciprocal Rank Fusion (RRF) + Domain Filtering
// ============================================================================

fn fuse_results_rrf(
    ranked_lists: Vec<(&str, f64, Vec<SearchHit>)>,
    include_domains: &[String],
    exclude_domains: &[String],
    max_results: usize,
) -> Vec<SearchHit> {
    const RRF_K: f64 = 45.0;
    let inc: Vec<String> = include_domains
        .iter()
        .map(|d| clean_domain(d))
        .filter(|d| !d.is_empty())
        .collect();
    let exc: Vec<String> = exclude_domains
        .iter()
        .map(|d| clean_domain(d))
        .filter(|d| !d.is_empty())
        .collect();

    let mut scores: HashMap<String, f64> = HashMap::new();
    let mut best_hit: HashMap<String, SearchHit> = HashMap::new();
    let mut sources: HashMap<String, Vec<String>> = HashMap::new();

    for (eng_name, weight, hits) in ranked_lists {
        for (rank, hit) in hits.into_iter().enumerate() {
            let host = url::Url::parse(&hit.url)
                .ok()
                .and_then(|u| u.host_str().map(|h| h.to_ascii_lowercase()))
                .unwrap_or_default();
            if !inc.is_empty()
                && !inc
                    .iter()
                    .any(|d| host == *d || host.ends_with(&format!(".{d}")))
            {
                continue;
            }
            if exc
                .iter()
                .any(|d| host == *d || host.ends_with(&format!(".{d}")))
            {
                continue;
            }

            let key = canonical_url_key(&hit.url);
            let add_score = weight / (RRF_K + (rank as f64) + 1.0);
            *scores.entry(key.clone()).or_insert(0.0) += add_score;
            let src_list = sources.entry(key.clone()).or_default();
            if !src_list.iter().any(|s| s == eng_name) {
                src_list.push(eng_name.to_owned());
            }

            match best_hit.get_mut(&key) {
                Some(existing) => {
                    // Merge richer highlights/metadata if the new hit has better content
                    let new_hl_len = hit.highlights.as_deref().map(str::len).unwrap_or(0);
                    let cur_hl_len = existing.highlights.as_deref().map(str::len).unwrap_or(0);
                    if new_hl_len > cur_hl_len {
                        existing.highlights = hit.highlights;
                    }
                    if hit.snippet.len() > existing.snippet.len() {
                        existing.snippet = hit.snippet;
                    }
                    if existing.published.is_none() {
                        existing.published = hit.published;
                    }
                    if existing.author.is_none() {
                        existing.author = hit.author;
                    }
                }
                None => {
                    best_hit.insert(key, hit);
                }
            }
        }
    }

    let mut items: Vec<(f64, SearchHit)> = best_hit
        .into_iter()
        .map(|(k, mut hit)| {
            let score = scores.get(&k).copied().unwrap_or(0.0);
            if let Some(srcs) = sources.get(&k)
                && srcs.len() > 1
            {
                hit.engine = srcs.join("+");
            }
            (score, hit)
        })
        .collect();
    items.sort_by(|a, b| b.0.total_cmp(&a.0));
    items
        .into_iter()
        .take(max_results)
        .map(|(_, h)| h)
        .collect()
}

// ============================================================================
// EXA-Style Parallel Deep Content Extraction
// ============================================================================

async fn fetch_and_extract_page_excerpt(
    http: &reqwest::Client,
    page_url: &str,
    query: &str,
    policy: &ThreadSandboxPolicy,
) -> Option<String> {
    let parsed = url::Url::parse(page_url).ok()?;
    let host = parsed.host_str()?;
    check_network_host_allowed(host, policy).ok()?;

    let resp = http
        .get(page_url)
        .header("User-Agent", BROWSER_UA)
        .header("Accept", "text/html,application/xhtml+xml,text/plain;q=0.9")
        .timeout(Duration::from_secs(6))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let ct = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    if !ct.is_empty() && !ct.contains("text") && !ct.contains("html") && !ct.contains("json") {
        return None;
    }
    let body = resp.text().await.ok()?;
    let capped: String = body.chars().take(160_000).collect();
    let clean = extract_readable_page_text(&capped, query, 950);
    (!clean.is_empty()).then_some(clean)
}

/// Strips `<script>`, `<style>`, `<nav>`, `<header>`, `<footer>` and extracts the most
/// query-relevant clean paragraphs from an HTML document.
#[must_use]
pub fn extract_readable_page_text(html: &str, query: &str, max_chars: usize) -> String {
    let mut cleaned = html.to_owned();
    for pat in [
        r"(?is)<script\b[^>]*>.*?</script>",
        r"(?is)<style\b[^>]*>.*?</style>",
        r"(?is)<noscript\b[^>]*>.*?</noscript>",
        r"(?is)<svg\b[^>]*>.*?</svg>",
        r"(?is)<nav\b[^>]*>.*?</nav>",
        r"(?is)<footer\b[^>]*>.*?</footer>",
    ] {
        if let Ok(re) = Regex::new(pat) {
            cleaned = re.replace_all(&cleaned, " ").into_owned();
        }
    }

    // Prefer <article> or <main> body when present
    if let Ok(main_re) = Regex::new(r"(?is)<(?:article|main)\b[^>]*>(.*?)</(?:article|main)>")
        && let Some(cap) = main_re.captures(&cleaned)
        && let Some(inner) = cap.get(1)
        && inner.as_str().len() > 200
    {
        cleaned = inner.as_str().to_owned();
    }

    // Break block tags into newlines so paragraphs stay readable
    if let Ok(block_re) = Regex::new(r"(?i)</?(?:p|div|h[1-6]|li|tr|br|section|blockquote)[^>]*>") {
        cleaned = block_re.replace_all(&cleaned, "\n").into_owned();
    }
    let plain = strip_html_tags_preserve_lines(&cleaned);

    let terms: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| s.len() >= 3)
        .collect();

    let paragraphs: Vec<String> = plain
        .lines()
        .map(str::trim)
        .filter(|l| l.len() >= 40)
        .map(ToOwned::to_owned)
        .collect();

    if paragraphs.is_empty() {
        return plain.chars().take(max_chars).collect();
    }

    // Score paragraphs by query term hits (keeping intro paragraph + highest-matching passages)
    let mut scored: Vec<(usize, usize)> = paragraphs
        .iter()
        .enumerate()
        .map(|(idx, p)| {
            let low = p.to_ascii_lowercase();
            let hits = terms.iter().filter(|t| low.contains(t.as_str())).count();
            let intro_bonus = usize::from(idx == 0);
            (idx, hits * 3 + intro_bonus)
        })
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut chosen_indices: Vec<usize> = scored.into_iter().take(6).map(|(i, _)| i).collect();
    chosen_indices.sort_unstable();

    let mut out = String::new();
    for idx in chosen_indices {
        let p = &paragraphs[idx];
        if !out.is_empty() {
            out.push('\n');
        }
        if out.len() + p.len() > max_chars {
            let rem = max_chars.saturating_sub(out.len());
            if rem > 30 {
                out.extend(p.chars().take(rem));
                out.push('…');
            }
            break;
        }
        out.push_str(p);
    }
    out
}

// ============================================================================
// Pure Utility Helpers
// ============================================================================

fn parse_string_list(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(Value::as_str)
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .collect(),
        Some(Value::String(s)) => s
            .split([',', ' '])
            .map(|x| x.trim().to_owned())
            .filter(|x| !x.is_empty())
            .collect(),
        _ => Vec::new(),
    }
}

fn clean_domain(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_start_matches("www.")
        .trim_end_matches('/');
    trimmed.split('/').next().unwrap_or("").to_ascii_lowercase()
}

fn canonical_url_key(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    trimmed
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_start_matches("www.")
        .to_ascii_lowercase()
}

fn decode_basic_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
}

fn strip_html_tags(raw: &str) -> String {
    let stripped = Regex::new(r"<[^>]+>")
        .map(|re| re.replace_all(raw, " ").into_owned())
        .unwrap_or_else(|_| raw.to_owned());
    decode_basic_entities(&stripped)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn strip_html_tags_preserve_lines(raw: &str) -> String {
    let stripped = Regex::new(r"<[^>]+>")
        .map(|re| re.replace_all(raw, " ").into_owned())
        .unwrap_or_else(|_| raw.to_owned());
    decode_basic_entities(&stripped)
        .lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn unescape_js_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some('n') => out.push(' '),
                Some('t') => out.push(' '),
                Some('u') => {
                    let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16)
                        && let Some(ch) = char::from_u32(code)
                    {
                        out.push(ch);
                    }
                }
                Some(other) => out.push(other),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    decode_basic_entities(&out)
}

fn decode_base64url(input: &str) -> Option<Vec<u8>> {
    let val_of = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'-' | b'+' => Some(62),
            b'_' | b'/' => Some(63),
            _ => None,
        }
    };
    let clean: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace() && *b != b'=')
        .collect();
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    let mut i = 0;
    while i + 1 < clean.len() {
        let a = val_of(clean[i])?;
        let b = val_of(clean[i + 1])?;
        out.push((a << 2) | (b >> 4));
        if i + 2 < clean.len() {
            let c = val_of(clean[i + 2])?;
            out.push((b << 4) | (c >> 2));
            if i + 3 < clean.len() {
                let d = val_of(clean[i + 3])?;
                out.push((c << 6) | d);
            }
        }
        i += 4;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_explicit_and_domain_operator_queries() {
        let req = WebSearchRequest::from_tool_args(&json!({
            "query": "Victor Sales Red Witch",
            "exact": true,
            "include_domains": ["artstation.com", "cara.app"],
            "exclude_domains": ["pinterest.com"],
            "safe_search": "off",
            "max_results": 6
        }));
        assert_eq!(req.safe_search, SafeSearchLevel::Off);
        assert_eq!(
            req.build_operator_query(),
            "\"Victor Sales Red Witch\" (site:artstation.com OR site:cara.app) -site:pinterest.com"
        );
    }

    #[test]
    fn parses_exa_mcp_sse_response_with_highlights() {
        let sse = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"content\":[{\"type\":\"text\",\"text\":\"Title: Tokio Oneshot\\nURL: https://docs.rs/tokio/latest/tokio/sync/oneshot/\\nPublished: 2026-01-12\\nAuthor: Tokio Team\\nHighlights:\\nA one-shot channel sends a single value between async tasks.\\n---\\nTitle: Rust Async Book\\nURL: https://rust-lang.github.io/async-book/\\nPublished: N/A\\nAuthor: N/A\\nHighlights:\\nAsynchronous programming in Rust using futures and async/await.\"}]}}";
        let blob = extract_mcp_sse_or_json_text(sse).expect("sse text");
        let hits = parse_exa_mcp_text_results(&blob, 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "Tokio Oneshot");
        assert_eq!(
            hits[0].url,
            "https://docs.rs/tokio/latest/tokio/sync/oneshot/"
        );
        assert_eq!(hits[0].published.as_deref(), Some("2026-01-12"));
        assert!(
            hits[0]
                .highlights
                .as_deref()
                .unwrap_or("")
                .contains("one-shot channel")
        );
    }

    #[test]
    fn decodes_bing_base64url_and_parses_brave_and_searxng_and_rrf() {
        let bing_href =
            "https://www.bing.com/ck/a?!&&p=123&u=a1aHR0cHM6Ly9ydXN0LWxhbmcub3JnLw&ntb=1";
        assert_eq!(
            decode_bing_redirect_url(bing_href),
            "https://rust-lang.org/"
        );

        let bing_html = format!(
            r#"<li class="b_algo"><h2><a href="{bing_href}"><strong>Rust</strong> Programming Language</a></h2><div class="b_caption"><p>Blazingly fast systems language.</p></div></li>"#
        );
        let bing_hits = parse_bing_web_results(&bing_html, 5);
        assert_eq!(bing_hits.len(), 1);
        assert_eq!(bing_hits[0].url, "https://rust-lang.org/");
        assert_eq!(bing_hits[0].title, "Rust Programming Language");

        let brave_html = r#"{title:"Rust Lang",url:"https://rust-lang.org/",is_source_local:false,description:"Empowering everyone to build reliable software.",family_friendly:true}"#;
        let brave_hits = parse_brave_web_results(brave_html, 5);
        assert_eq!(brave_hits.len(), 1);
        assert_eq!(brave_hits[0].url, "https://rust-lang.org/");
        assert!(brave_hits[0].snippet.contains("reliable software"));

        let sx_json = json!({
            "results": [{
                "title": "Tokio Runtime",
                "url": "https://tokio.rs/",
                "content": "An asynchronous Rust runtime.",
                "engine": "qwant"
            }]
        });
        let sx_hits = parse_searxng_json_results(&sx_json, 5);
        assert_eq!(sx_hits.len(), 1);
        assert_eq!(sx_hits[0].engine, "SearXNG/qwant");

        // RRF boosts URLs confirmed by multiple engines and enforces exclude_domains
        let fused = fuse_results_rrf(
            vec![
                ("Brave", 1.1, brave_hits),
                ("Bing", 1.0, bing_hits),
                ("SearXNG", 1.2, sx_hits),
            ],
            &[],
            &["tokio.rs".to_owned()],
            5,
        );
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].url, "https://rust-lang.org/");
        assert_eq!(fused[0].engine, "Brave+Bing");
    }

    #[test]
    fn extracts_readable_page_text_stripping_scripts_and_nav() {
        let html = r#"
        <html><head><style>.x{color:red}</style><script>alert(1)</script></head>
        <body>
            <nav>Home About Contact</nav>
            <article>
                <h1>Deep Search Guide</h1>
                <p>This article explains how Reciprocal Rank Fusion merges Exa neural search results with unfiltered Brave and Bing exact lookups cleanly.</p>
                <p>Unrelated boilerplate text that does not mention anything useful about the target query.</p>
            </article>
            <footer>Copyright 2026</footer>
        </body></html>"#;
        let text = extract_readable_page_text(html, "Reciprocal Rank Fusion Exa Brave", 400);
        assert!(text.contains("Reciprocal Rank Fusion"));
        assert!(!text.contains("alert(1)"));
        assert!(!text.contains("Copyright 2026"));
    }

    #[tokio::test]
    async fn live_multi_engine_exa_brave_bing_search_when_enabled() {
        if std::env::var("SONIC_LIVE_WEB_SEARCH").is_err() {
            return;
        }
        let http = reqwest::Client::new();
        let policy = ThreadSandboxPolicy {
            network: ThreadNetworkPolicy::FullInternet,
            ..ThreadSandboxPolicy::default()
        };
        let mut req = WebSearchRequest::from_tool_args(&json!({
            "query": "tokio::sync::oneshot",
            "include_domains": ["docs.rs"],
            "safe_search": "off",
            "max_results": 4,
            "extract_content": true
        }));
        req.browseros_mcp_url = Some("http://127.0.0.1:9010/mcp".to_owned());
        let out = run_deep_web_search(&req, &policy, &http)
            .await
            .expect("live search succeeds");
        eprintln!("[LIVE_WEB_SEARCH]\n{out}");
        assert!(out.contains("docs.rs"));
        assert!(out.contains("Content Excerpt:"));
    }
}
