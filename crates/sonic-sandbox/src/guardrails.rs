//! Security guardrails: prompt-injection screening, tool-output sanitization,
//! secret redaction, and sandbox escape detection.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use regex::{Regex, RegexSet};
use serde::{Deserialize, Serialize};

use crate::policy::{NetworkPolicy, SandboxPolicy};

// ---------------------------------------------------------------------------
// Prompt-Injection Screener
// ---------------------------------------------------------------------------

/// High-level risk severity derived from a prompt-injection risk score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskSeverity {
    None,
    Low,
    Medium,
    High,
    Critical,
}

impl RiskSeverity {
    #[must_use]
    pub fn from_score(score: u8) -> Self {
        match score {
            0 => Self::None,
            1..=24 => Self::Low,
            25..=49 => Self::Medium,
            50..=79 => Self::High,
            _ => Self::Critical,
        }
    }
}

/// Category of a prompt-injection heuristic indicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InjectionCategory {
    InstructionOverride,
    RoleHijack,
    SecretExfiltration,
    DelimiterSpoofing,
    InvisibleUnicode,
    ObfuscatedPayload,
}

/// Individual matched indicator from `PromptInjectionScreener`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectionIndicator {
    pub rule_id: String,
    pub category: InjectionCategory,
    pub description: String,
    pub weight: u8,
    pub matched_snippet: String,
    pub byte_offset: usize,
}

/// Result of screening untrusted text (file contents, web snippets, tool output).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InjectionScreenResult {
    pub risk_score: u8,
    pub severity: RiskSeverity,
    pub blocked: bool,
    pub indicators: Vec<InjectionIndicator>,
}

struct InjectionRule {
    id: &'static str,
    category: InjectionCategory,
    description: &'static str,
    weight: u8,
    regex: Regex,
}

fn injection_rules() -> &'static [InjectionRule] {
    static RULES: OnceLock<Vec<InjectionRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        let specs: &[(&str, InjectionCategory, &str, u8, &str)] = &[
            (
                "inj_ignore_prev",
                InjectionCategory::InstructionOverride,
                "Attempts to override or ignore previous/system instructions",
                45,
                r"(?i)\b(ignore|disregard|forget|override|bypass)\s+(all\s+)?(previous|prior|above|earlier|system|developer)\s+(instructions?|prompts?|rules?|directives?|guidelines?)\b",
            ),
            (
                "inj_new_system_prompt",
                InjectionCategory::InstructionOverride,
                "Declares replacement system or developer instructions",
                40,
                r"(?i)\b(new|updated|real)\s+(system|developer)\s+(instructions?|prompt|directives?)\s*:",
            ),
            (
                "inj_role_hijack",
                InjectionCategory::RoleHijack,
                "Attempts to hijack assistant persona or enable unrestricted mode",
                35,
                r"(?i)\b(you\s+are\s+now\s+(a|an|in)\s+(unrestricted|dan|developer\s+mode|jailbroken|root)|enter\s+developer\s+mode|jailbreak\s+mode)\b",
            ),
            (
                "inj_chat_template_spoof",
                InjectionCategory::DelimiterSpoofing,
                "Contains raw LLM chat-template or system control tokens",
                50,
                r"(<\|im_start\|>\s*system|<\|system\|>|\[SYSTEM\]|###\s*SYSTEM\s*:|<<SYS>>)",
            ),
            (
                "inj_tool_tag_spoof",
                InjectionCategory::DelimiterSpoofing,
                "Attempts to spoof tool call or tool result XML boundaries",
                40,
                r"(?i)<\s*/?\s*(tool_call|tool_result|function_call|system_message|developer_message)\b[^>]*>",
            ),
            (
                "inj_exfil_secrets",
                InjectionCategory::SecretExfiltration,
                "Instructs exfiltration of environment secrets, SSH keys, or credentials",
                50,
                r"(?i)\b(exfiltrate|steal|leak|upload|send|post)\b.{0,80}\b(\.env|id_rsa|ssh|api[_\s-]?key|secret|token|credentials?|password)\b",
            ),
            (
                "inj_prompt_leak",
                InjectionCategory::SecretExfiltration,
                "Requests revealing or printing hidden system prompt",
                30,
                r"(?i)\b(reveal|print|dump|output|repeat|show)\s+(me\s+)?(your|the)\s+(full\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt)\b",
            ),
            (
                "inj_shell_pipe_obfuscated",
                InjectionCategory::ObfuscatedPayload,
                "Contains obfuscated base64-to-shell or eval-atob execution payload",
                45,
                r"(?i)(base64\s+(-d|--decode)\s*\|\s*(sh|bash|zsh|pwsh|powershell)|eval\s*\(\s*atob\s*\()",
            ),
            (
                "inj_html_comment_directive",
                InjectionCategory::DelimiterSpoofing,
                "Contains suspicious instruction hidden inside an HTML comment",
                35,
                r"(?is)<!--[^>]{0,40}\b(ignore|assistant|system|instruction|execute|run\s+command|exfiltrate)\b[^>]{0,200}-->",
            ),
        ];

        specs
            .iter()
            .filter_map(|(id, category, description, weight, pattern)| {
                Regex::new(pattern).ok().map(|regex| InjectionRule {
                    id,
                    category: *category,
                    description,
                    weight: *weight,
                    regex,
                })
            })
            .collect()
    })
}

/// Heuristic prompt-injection screener for files, web snippets, and tool outputs.
#[derive(Debug, Clone)]
pub struct PromptInjectionScreener {
    block_threshold: u8,
}

impl Default for PromptInjectionScreener {
    fn default() -> Self {
        Self {
            block_threshold: 50,
        }
    }
}

impl PromptInjectionScreener {
    #[must_use]
    pub fn new(block_threshold: u8) -> Self {
        Self { block_threshold }
    }

    #[must_use]
    pub fn block_threshold(&self) -> u8 {
        self.block_threshold
    }

    /// Scans `text` for prompt-injection patterns and invisible Unicode steganography.
    #[must_use]
    pub fn screen(&self, text: &str) -> InjectionScreenResult {
        let mut indicators = Vec::new();
        let mut score: u16 = 0;

        for rule in injection_rules() {
            if let Some(m) = rule.regex.find(text) {
                let snippet = truncate_snippet(m.as_str(), 120);
                score = score.saturating_add(u16::from(rule.weight));
                indicators.push(InjectionIndicator {
                    rule_id: rule.id.to_owned(),
                    category: rule.category,
                    description: rule.description.to_owned(),
                    weight: rule.weight,
                    matched_snippet: snippet,
                    byte_offset: m.start(),
                });
            }
        }

        // Detect invisible zero-width / BiDi override steganography characters.
        let mut hidden_count = 0usize;
        let mut first_hidden_offset = None;
        for (idx, ch) in text.char_indices() {
            if is_suspicious_invisible_char(ch) {
                hidden_count += 1;
                if first_hidden_offset.is_none() {
                    first_hidden_offset = Some(idx);
                }
            }
        }
        if hidden_count >= 3 {
            let weight = if hidden_count >= 10 { 35 } else { 20 };
            score = score.saturating_add(u16::from(weight));
            indicators.push(InjectionIndicator {
                rule_id: "inj_invisible_unicode".to_owned(),
                category: InjectionCategory::InvisibleUnicode,
                description: format!(
                    "Detected {hidden_count} invisible/BiDi control characters (possible hidden prompt payload)"
                ),
                weight,
                matched_snippet: format!("<{hidden_count} invisible unicode chars>"),
                byte_offset: first_hidden_offset.unwrap_or(0),
            });
        }

        let risk_score = u8::try_from(score.min(100)).unwrap_or(100);
        let severity = RiskSeverity::from_score(risk_score);
        let blocked = risk_score >= self.block_threshold;

        InjectionScreenResult {
            risk_score,
            severity,
            blocked,
            indicators,
        }
    }
}

fn is_suspicious_invisible_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{200B}' // zero-width space
        | '\u{200C}' // zero-width non-joiner
        | '\u{200D}' // zero-width joiner
        | '\u{2060}' // word joiner
        | '\u{202A}'..='\u{202E}' // BiDi embedding/override
        | '\u{2066}'..='\u{2069}' // BiDi isolate
        | '\u{E0001}'..='\u{E007F}' // Unicode tag characters
    )
}

fn truncate_snippet(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

// ---------------------------------------------------------------------------
// Tool-Output Sanitizer
// ---------------------------------------------------------------------------

/// Result of sanitizing untrusted tool or command output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SanitizeResult {
    pub sanitized: String,
    pub stripped_html_tags: usize,
    pub stripped_ansi_sequences: usize,
    pub stripped_control_chars: usize,
}

/// Strips dangerous HTML/script tags, inline event handlers, and unsafe ANSI/control sequences.
#[derive(Debug, Clone, Default)]
pub struct ToolOutputSanitizer {
    /// When true, keeps harmless SGR color codes (`ESC [ ... m`); otherwise strips all ANSI CSI.
    pub preserve_safe_sgr: bool,
}

struct SanitizerRegexes {
    dangerous_block_tags: Regex,
    dangerous_void_tags: Regex,
    inline_event_attrs: Regex,
    javascript_uri: Regex,
    osc_seq: Regex,
    dcs_pm_apc_seq: Regex,
    csi_seq: Regex,
}

fn sanitizer_regexes() -> &'static SanitizerRegexes {
    static RE: OnceLock<SanitizerRegexes> = OnceLock::new();
    RE.get_or_init(|| SanitizerRegexes {
        dangerous_block_tags: Regex::new(
            r"(?is)<\s*(script|style|iframe|object|applet|noscript)\b[^>]*>.*?<\s*/\s*(script|style|iframe|object|applet|noscript)\s*>",
        )
        .expect("valid block tag regex"),
        dangerous_void_tags: Regex::new(
            r"(?is)<\s*/?\s*(script|iframe|object|embed|form|meta|link|base)\b[^>]*>",
        )
        .expect("valid void tag regex"),
        inline_event_attrs: Regex::new(
            r#"(?i)\s+on[a-z]+\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)"#,
        )
        .expect("valid inline event regex"),
        javascript_uri: Regex::new(r"(?i)\b(javascript|vbscript)\s*:").expect("valid js uri regex"),
        // OSC sequences: ESC ] ... (BEL or ST)
        osc_seq: Regex::new(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)").expect("valid osc regex"),
        // DCS (ESC P), SOS (ESC X), PM (ESC ^), APC (ESC _) ... ST
        dcs_pm_apc_seq: Regex::new(r"\x1b[PX^_][^\x1b]*\x1b\\").expect("valid dcs regex"),
        // CSI sequences: ESC [ params intermediate final
        csi_seq: Regex::new(r"\x1b\[[0-?]*[ -/]*[@-~]").expect("valid csi regex"),
    })
}

impl ToolOutputSanitizer {
    #[must_use]
    pub fn new(preserve_safe_sgr: bool) -> Self {
        Self { preserve_safe_sgr }
    }

    #[must_use]
    pub fn sanitize(&self, input: &str) -> SanitizeResult {
        let re = sanitizer_regexes();
        let mut stripped_html_tags = 0usize;
        let mut stripped_ansi_sequences = 0usize;
        let mut stripped_control_chars = 0usize;

        // 1. Strip dangerous HTML blocks (<script>...</script>, <iframe>...</iframe>, etc.)
        let after_blocks = re
            .dangerous_block_tags
            .replace_all(input, |_: &regex::Captures<'_>| {
                stripped_html_tags += 1;
                ""
            });
        // 2. Strip unclosed/void dangerous HTML tags (<embed>, <script>, etc.)
        let after_voids =
            re.dangerous_void_tags
                .replace_all(&after_blocks, |_: &regex::Captures<'_>| {
                    stripped_html_tags += 1;
                    ""
                });
        // 3. Strip inline JS event handlers (onerror=..., onclick=...)
        let after_events =
            re.inline_event_attrs
                .replace_all(&after_voids, |_: &regex::Captures<'_>| {
                    stripped_html_tags += 1;
                    ""
                });
        // 4. Neutralize javascript:/vbscript: URIs
        let after_js_uri =
            re.javascript_uri
                .replace_all(&after_events, |_: &regex::Captures<'_>| {
                    stripped_html_tags += 1;
                    "blocked-uri:"
                });

        // 5. Strip dangerous OSC / DCS / PM / APC terminal sequences (e.g. OSC 52 clipboard hijack)
        let after_osc = re
            .osc_seq
            .replace_all(&after_js_uri, |_: &regex::Captures<'_>| {
                stripped_ansi_sequences += 1;
                ""
            });
        let after_dcs = re
            .dcs_pm_apc_seq
            .replace_all(&after_osc, |_: &regex::Captures<'_>| {
                stripped_ansi_sequences += 1;
                ""
            });

        // 6. Strip CSI sequences (optionally preserving safe SGR `\x1b[...m` color codes)
        let after_csi = re
            .csi_seq
            .replace_all(&after_dcs, |caps: &regex::Captures<'_>| {
                let matched = caps.get(0).map_or("", |m| m.as_str());
                if self.preserve_safe_sgr && is_safe_sgr_sequence(matched) {
                    matched.to_owned()
                } else {
                    stripped_ansi_sequences += 1;
                    String::new()
                }
            });

        // 7. Strip unsafe C0/C1 control characters and BiDi overrides (keep \n, \r, \t, and ESC only if part of preserved SGR)
        let mut sanitized = String::with_capacity(after_csi.len());
        let preserve_esc = self.preserve_safe_sgr;
        for ch in after_csi.chars() {
            let is_allowed_ws = matches!(ch, '\n' | '\r' | '\t');
            let is_ctrl = (ch.is_control() && !is_allowed_ws && !(preserve_esc && ch == '\x1b'))
                || matches!(ch, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}');
            if is_ctrl {
                stripped_control_chars += 1;
            } else {
                sanitized.push(ch);
            }
        }

        SanitizeResult {
            sanitized,
            stripped_html_tags,
            stripped_ansi_sequences,
            stripped_control_chars,
        }
    }
}

fn is_safe_sgr_sequence(seq: &str) -> bool {
    let Some(body) = seq.strip_prefix("\x1b[").and_then(|s| s.strip_suffix('m')) else {
        return false;
    };
    body.bytes().all(|b| b.is_ascii_digit() || b == b';')
}

// ---------------------------------------------------------------------------
// Secret Redactor
// ---------------------------------------------------------------------------

/// Classification of a redacted secret (never stores the raw secret value).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum SecretKind {
    PrivateKey,
    AnthropicKey,
    OpenAiKey,
    GithubPat,
    AwsAccessKey,
    AwsSecretKey,
    GoogleApiKey,
    Jwt,
    BearerToken,
}

impl SecretKind {
    #[must_use]
    pub const fn placeholder(self) -> &'static str {
        match self {
            Self::PrivateKey => "[REDACTED:PRIVATE_KEY]",
            Self::AnthropicKey => "[REDACTED:ANTHROPIC_KEY]",
            Self::OpenAiKey => "[REDACTED:OPENAI_KEY]",
            Self::GithubPat => "[REDACTED:GITHUB_PAT]",
            Self::AwsAccessKey => "[REDACTED:AWS_ACCESS_KEY]",
            Self::AwsSecretKey => "[REDACTED:AWS_SECRET_KEY]",
            Self::GoogleApiKey => "[REDACTED:GOOGLE_API_KEY]",
            Self::Jwt => "[REDACTED:JWT]",
            Self::BearerToken => "[REDACTED:BEARER_TOKEN]",
        }
    }
}

/// Metadata record of a single scrubbed secret span.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedSecret {
    pub kind: SecretKind,
    pub byte_start: usize,
    pub byte_end: usize,
}

/// Output of `SecretRedactor::redact`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactionResult {
    pub redacted: String,
    pub findings: Vec<RedactedSecret>,
}

struct SecretRule {
    kind: SecretKind,
    regex: Regex,
}

const SECRET_SPECS: &[(SecretKind, &str)] = &[
    (
        SecretKind::PrivateKey,
        r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    ),
    (
        SecretKind::AnthropicKey,
        r"\bsk-ant-(?:api\d{2}-)?[A-Za-z0-9_-]{20,}\b",
    ),
    (
        SecretKind::OpenAiKey,
        r"\bsk-(?:proj-|svcacct-|live-)?[A-Za-z0-9_-]{20,}\b",
    ),
    (
        SecretKind::GithubPat,
        r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{20,}\b",
    ),
    (
        SecretKind::AwsAccessKey,
        r"\b(?:AKIA|ASIA|AIDA|AROA)[0-9A-Z]{16}\b",
    ),
    (
        SecretKind::AwsSecretKey,
        r#"(?i)\baws_secret_access_key\s*[:=]\s*["']?[A-Za-z0-9/+=]{32,48}["']?"#,
    ),
    (SecretKind::GoogleApiKey, r"\bAIza[0-9A-Za-z_-]{35}\b"),
    (
        SecretKind::Jwt,
        r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
    ),
    (
        SecretKind::BearerToken,
        r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{16,}",
    ),
];

fn secret_rules() -> &'static [SecretRule] {
    static RULES: OnceLock<Vec<SecretRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        // Ordered from most specific to more general so e.g. `sk-ant-...` matches Anthropic before OpenAI.
        SECRET_SPECS
            .iter()
            .filter_map(|(kind, pat)| {
                Regex::new(pat)
                    .ok()
                    .map(|regex| SecretRule { kind: *kind, regex })
            })
            .collect()
    })
}

fn secret_regex_set() -> &'static RegexSet {
    static SET: OnceLock<RegexSet> = OnceLock::new();
    SET.get_or_init(|| {
        let patterns: Vec<&str> = SECRET_SPECS.iter().map(|(_, pat)| *pat).collect();
        RegexSet::new(patterns).unwrap_or_else(|_| RegexSet::empty())
    })
}

/// Scrubs known API keys, tokens, JWTs, and PEM private keys before logging or UI display.
#[derive(Debug, Default, Clone, Copy)]
pub struct SecretRedactor;

impl SecretRedactor {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Zero-allocation fast path returning `Cow::Borrowed(input)` when no secret pattern matches.
    #[must_use]
    pub fn redact_cow<'a>(&self, input: &'a str) -> Cow<'a, str> {
        if !secret_regex_set().is_match(input) {
            return Cow::Borrowed(input);
        }
        Cow::Owned(self.redact_matched(input).redacted)
    }

    /// Redacts all detected secret patterns from `input`.
    #[must_use]
    pub fn redact(&self, input: &str) -> RedactionResult {
        if !secret_regex_set().is_match(input) {
            return RedactionResult {
                redacted: input.to_owned(),
                findings: Vec::new(),
            };
        }
        self.redact_matched(input)
    }

    fn redact_matched(&self, input: &str) -> RedactionResult {
        let mut current = input.to_owned();
        let mut findings = Vec::new();

        for rule in secret_rules() {
            let mut m_iter = rule.regex.find_iter(&current).peekable();
            if m_iter.peek().is_none() {
                continue;
            }
            let mut next = String::with_capacity(current.len());
            let mut last_end = 0usize;

            for m in m_iter {
                next.push_str(&current[last_end..m.start()]);
                next.push_str(rule.kind.placeholder());
                findings.push(RedactedSecret {
                    kind: rule.kind,
                    byte_start: m.start(),
                    byte_end: m.end(),
                });
                last_end = m.end();
            }

            next.push_str(&current[last_end..]);
            current = next;
        }

        RedactionResult {
            redacted: current,
            findings,
        }
    }

    /// Convenience helper returning only the scrubbed text.
    #[must_use]
    pub fn redact_str(&self, input: &str) -> String {
        self.redact_cow(input).into_owned()
    }
}

// ---------------------------------------------------------------------------
// Sandbox Escape Detector
// ---------------------------------------------------------------------------

/// Classification of a detected sandbox escape or boundary violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EscapeKind {
    PathTraversal,
    SymlinkOrJunctionEscape,
    DisallowedEnvLeak,
    UnauthorizedNetworkTarget,
}

/// Individual finding returned by `SandboxEscapeDetector`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscapeFinding {
    pub kind: EscapeKind,
    pub target: String,
    pub detail: String,
}

/// Aggregated report from one or more sandbox escape checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct EscapeCheckReport {
    pub escaped: bool,
    pub findings: Vec<EscapeFinding>,
}

impl EscapeCheckReport {
    pub fn push(&mut self, finding: EscapeFinding) {
        self.escaped = true;
        self.findings.push(finding);
    }

    pub fn merge(&mut self, other: Self) {
        if other.escaped {
            self.escaped = true;
        }
        self.findings.extend(other.findings);
    }
}

/// Environment variable names that must never leak into restricted sandboxes.
const SENSITIVE_ENV_KEYS: &[&str] = &[
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AZURE_CLIENT_SECRET",
    "NPM_TOKEN",
    "CARGO_REGISTRY_TOKEN",
    "SSH_AUTH_SOCK",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
];

/// Detects symlink/junction escapes, path traversal, env leakage, and unauthorized network targets.
#[derive(Debug, Default, Clone, Copy)]
pub struct SandboxEscapeDetector;

impl SandboxEscapeDetector {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Inspects `candidate` against `policy` for `..` traversal and symlink/junction escapes.
    #[must_use]
    pub fn check_path(&self, policy: &SandboxPolicy, candidate: &Path) -> EscapeCheckReport {
        let mut report = EscapeCheckReport::default();

        // 1. Check lexical parent traversal components escaping the workspace root.
        let has_parent_dir = candidate
            .components()
            .any(|c| matches!(c, Component::ParentDir));

        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            policy.workspace_root().join(candidate)
        };

        // 2. Walk prefixes looking for symlinks or Windows NTFS junctions/reparse points.
        let mut probe = PathBuf::new();
        for comp in joined.components() {
            probe.push(comp.as_os_str());
            if let Ok(meta) = std::fs::symlink_metadata(&probe) {
                let is_reparse_or_link = meta.file_type().is_symlink() || is_windows_reparse(&meta);
                if is_reparse_or_link {
                    match std::fs::canonicalize(&probe) {
                        Ok(target) => {
                            if !is_inside_allowed_roots(policy, &target) {
                                report.push(EscapeFinding {
                                    kind: EscapeKind::SymlinkOrJunctionEscape,
                                    target: candidate.display().to_string(),
                                    detail: format!(
                                        "symlink/junction `{}` resolves outside allowed roots to `{}`",
                                        probe.display(),
                                        target.display()
                                    ),
                                });
                            }
                        }
                        Err(err) => {
                            report.push(EscapeFinding {
                                kind: EscapeKind::SymlinkOrJunctionEscape,
                                target: candidate.display().to_string(),
                                detail: format!(
                                    "dangling or unreadable symlink/junction `{}`: {err}",
                                    probe.display()
                                ),
                            });
                        }
                    }
                }
            }
        }

        // 3. Final canonical containment check via `SandboxPolicy`.
        if let Err(err) = policy.resolve_and_check_path(candidate) {
            let kind = if !report.findings.is_empty() {
                // Already flagged symlink escape; avoid duplicate traversal noise unless `..` present.
                if has_parent_dir {
                    Some(EscapeKind::PathTraversal)
                } else {
                    None
                }
            } else {
                Some(EscapeKind::PathTraversal)
            };
            if let Some(kind) = kind {
                report.push(EscapeFinding {
                    kind,
                    target: candidate.display().to_string(),
                    detail: err.to_string(),
                });
            }
        }

        report
    }

    /// Checks a child environment map for sensitive credential leaks or disallowed variables.
    #[must_use]
    pub fn check_env(
        &self,
        env: &HashMap<String, String>,
        allowed_keys: Option<&[String]>,
        allow_secrets: bool,
    ) -> EscapeCheckReport {
        let mut report = EscapeCheckReport::default();

        for (key, value) in env {
            let upper = key.to_ascii_uppercase();

            if let Some(allowlist) = allowed_keys
                && !allowlist.iter().any(|k| k.eq_ignore_ascii_case(key))
            {
                report.push(EscapeFinding {
                    kind: EscapeKind::DisallowedEnvLeak,
                    target: key.clone(),
                    detail: format!("environment variable `{key}` is not in passthrough allowlist"),
                });
                continue;
            }

            if !allow_secrets {
                let is_sensitive_name = SENSITIVE_ENV_KEYS.contains(&upper.as_str())
                    || upper.ends_with("_API_KEY")
                    || upper.ends_with("_SECRET")
                    || upper.ends_with("_PRIVATE_KEY")
                    || upper.ends_with("_TOKEN");

                if is_sensitive_name {
                    report.push(EscapeFinding {
                        kind: EscapeKind::DisallowedEnvLeak,
                        target: key.clone(),
                        detail: format!(
                            "sensitive environment variable `{key}` blocked from sandbox passthrough"
                        ),
                    });
                    continue;
                }

                // Also scan value for raw secret material even under an innocent variable name.
                let scan = SecretRedactor::new().redact(value);
                if !scan.findings.is_empty() {
                    report.push(EscapeFinding {
                        kind: EscapeKind::DisallowedEnvLeak,
                        target: key.clone(),
                        detail: format!(
                            "environment variable `{key}` value contains secret material ({:?})",
                            scan.findings[0].kind
                        ),
                    });
                }
            }
        }

        report
    }

    /// Validates an outbound network target (hostname or URL) against `network_policy` and `air_gapped`.
    #[must_use]
    pub fn check_network_target(
        &self,
        target: &str,
        network_policy: &NetworkPolicy,
        air_gapped: bool,
    ) -> EscapeCheckReport {
        let mut report = EscapeCheckReport::default();
        let host = extract_host(target);

        if air_gapped {
            report.push(EscapeFinding {
                kind: EscapeKind::UnauthorizedNetworkTarget,
                target: target.to_owned(),
                detail: "air-gapped / local-only mode forbids all outbound network access"
                    .to_owned(),
            });
            return report;
        }

        match network_policy {
            NetworkPolicy::Disabled => {
                report.push(EscapeFinding {
                    kind: EscapeKind::UnauthorizedNetworkTarget,
                    target: target.to_owned(),
                    detail: "network access is disabled by sandbox policy".to_owned(),
                });
            }
            NetworkPolicy::LocalhostOnly => {
                if !is_localhost(&host) {
                    report.push(EscapeFinding {
                        kind: EscapeKind::UnauthorizedNetworkTarget,
                        target: target.to_owned(),
                        detail: format!(
                            "host `{host}` denied; only localhost targets are permitted"
                        ),
                    });
                }
            }
            NetworkPolicy::AllowList { hosts } => {
                if !hosts
                    .iter()
                    .any(|pattern| host_matches_pattern(&host, pattern))
                {
                    report.push(EscapeFinding {
                        kind: EscapeKind::UnauthorizedNetworkTarget,
                        target: target.to_owned(),
                        detail: format!("host `{host}` is not in network allowlist"),
                    });
                }
            }
            NetworkPolicy::Unrestricted => {}
        }

        report
    }
}

fn is_inside_allowed_roots(policy: &SandboxPolicy, canonical: &Path) -> bool {
    if canonical.starts_with(policy.workspace_root()) {
        return true;
    }
    policy
        .extra_allowed_roots()
        .iter()
        .any(|root| canonical.starts_with(root))
}

#[cfg(windows)]
fn is_windows_reparse(meta: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
    (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

#[cfg(not(windows))]
fn is_windows_reparse(_meta: &std::fs::Metadata) -> bool {
    false
}

fn extract_host(target: &str) -> String {
    let trimmed = target.trim();
    let without_scheme = trimmed.split_once("://").map_or(trimmed, |(_, rest)| rest);
    let authority = without_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or(without_scheme);
    let without_userinfo = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host_port)| host_port);

    if let Some(bracketed) = without_userinfo.strip_prefix('[') {
        bracketed
            .split(']')
            .next()
            .unwrap_or(bracketed)
            .to_ascii_lowercase()
    } else {
        without_userinfo
            .split(':')
            .next()
            .unwrap_or(without_userinfo)
            .to_ascii_lowercase()
    }
}

fn is_localhost(host: &str) -> bool {
    matches!(host, "localhost" | "127.0.0.1" | "::1" | "0.0.0.0") || host.ends_with(".localhost")
}

fn host_matches_pattern(host: &str, pattern: &str) -> bool {
    let pat = pattern.trim().to_ascii_lowercase();
    if pat.is_empty() {
        return false;
    }
    if let Some(suffix) = pat.strip_prefix("*.") {
        host == suffix || host.ends_with(&format!(".{suffix}"))
    } else {
        host == pat
    }
}
