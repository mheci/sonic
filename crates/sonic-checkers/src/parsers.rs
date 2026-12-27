//! Output parsers converting SARIF 2.1.0, JSON dialects, GNU-line, regex plain text, and
//! formatter check outputs into unified `Diagnostic` records.

use crate::diagnostic::{Diagnostic, Severity};
use crate::error::CheckerError;
use crate::registry::{CheckerSpec, JsonDialect, OutputFormat};
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// Parses stdout/stderr emitted by a checker according to its declared `OutputFormat`.
pub fn parse_checker_output(
    spec: &CheckerSpec,
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    workspace_root: &Path,
) -> Result<Vec<Diagnostic>, CheckerError> {
    let raw = if stdout.trim().is_empty() {
        stderr
    } else {
        stdout
    };

    let mut diagnostics = match &spec.output_format {
        OutputFormat::Sarif => parse_sarif(&spec.id, raw)?,
        OutputFormat::Json { dialect } => parse_json(&spec.id, *dialect, raw)?,
        OutputFormat::GnuLine => {
            let mut combined = String::with_capacity(stdout.len() + stderr.len() + 1);
            combined.push_str(stdout);
            if !stderr.is_empty() {
                combined.push('\n');
                combined.push_str(stderr);
            }
            parse_gnu_line(&spec.id, &combined)
        }
        OutputFormat::PlainRegex { pattern } => parse_plain_regex(&spec.id, pattern, raw)?,
        OutputFormat::FormatterDiff => parse_formatter_check(
            &spec.id,
            stdout,
            stderr,
            exit_code,
            spec.default_fix_hint.as_deref(),
        ),
    };

    for diag in &mut diagnostics {
        if diag.fix_hint.is_none() {
            diag.fix_hint = spec.default_fix_hint.clone();
        }
        if let Ok(rel) = diag.file.strip_prefix(workspace_root) {
            diag.file = rel.to_path_buf();
        }
    }

    Ok(diagnostics)
}

#[derive(Deserialize)]
struct SarifDoc<'a> {
    #[serde(borrow, default)]
    runs: Option<Vec<SarifRun<'a>>>,
}

#[derive(Deserialize)]
struct SarifRun<'a> {
    #[serde(borrow, default)]
    results: Option<Vec<SarifResult<'a>>>,
}

#[derive(Deserialize)]
struct SarifResult<'a> {
    #[serde(borrow, rename = "ruleId", default)]
    rule_id: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    level: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    message: Option<SarifMessage<'a>>,
    #[serde(borrow, default)]
    locations: Option<Vec<SarifLocation<'a>>>,
    #[serde(borrow, default)]
    fixes: Option<Vec<SarifFix<'a>>>,
}

#[derive(Deserialize)]
struct SarifMessage<'a> {
    #[serde(borrow, default)]
    text: Option<Cow<'a, str>>,
    #[serde(borrow, default)]
    markdown: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct SarifFix<'a> {
    #[serde(borrow, default)]
    description: Option<SarifMessage<'a>>,
}

#[derive(Deserialize)]
struct SarifLocation<'a> {
    #[serde(borrow, rename = "physicalLocation", default)]
    physical_location: Option<SarifPhysicalLocation<'a>>,
}

#[derive(Deserialize)]
struct SarifPhysicalLocation<'a> {
    #[serde(borrow, rename = "artifactLocation", default)]
    artifact_location: Option<SarifArtifactLocation<'a>>,
    #[serde(default)]
    region: Option<SarifRegion>,
}

#[derive(Deserialize)]
struct SarifArtifactLocation<'a> {
    #[serde(borrow, default)]
    uri: Option<Cow<'a, str>>,
}

#[derive(Deserialize)]
struct SarifRegion {
    #[serde(rename = "startLine", default)]
    start_line: Option<u32>,
    #[serde(rename = "startColumn", default)]
    start_column: Option<u32>,
}

/// Parses OASIS SARIF 2.1.0 JSON reports into unified `Diagnostic` entries using zero-DOM borrowed deserialization.
pub fn parse_sarif(checker_id: &str, raw: &str) -> Result<Vec<Diagnostic>, CheckerError> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    let root: SarifDoc<'_> =
        serde_json::from_str(raw).map_err(|err| CheckerError::ParseOutput {
            checker: checker_id.to_owned(),
            format: "SARIF 2.1.0".to_owned(),
            reason: err.to_string(),
        })?;

    let Some(runs) = root.runs else {
        return Ok(Vec::new());
    };

    let total_cap: usize = runs
        .iter()
        .map(|r| r.results.as_ref().map_or(0, Vec::len))
        .sum();
    let mut out = Vec::with_capacity(total_cap);

    for run in runs {
        let Some(results) = run.results else {
            continue;
        };
        for item in results {
            let message = item
                .message
                .and_then(|m| m.text.or(m.markdown))
                .map_or_else(|| "diagnostic reported".to_owned(), Cow::into_owned);
            let code = item.rule_id.map(Cow::into_owned);
            let severity = match item.level.as_deref() {
                Some("error") => Severity::Error,
                Some("warning") | None => Severity::Warning,
                Some("note") => Severity::Info,
                Some("none") => Severity::Hint,
                Some(other) => Severity::from_token(other),
            };
            let fix_hint = item
                .fixes
                .and_then(|mut f| (!f.is_empty()).then(|| f.swap_remove(0)))
                .and_then(|f| f.description)
                .and_then(|d| d.text)
                .map(Cow::into_owned);

            let (file, line, col) = match item
                .locations
                .and_then(|mut locs| (!locs.is_empty()).then(|| locs.swap_remove(0)))
                .and_then(|loc| loc.physical_location)
            {
                Some(phys) => {
                    let uri = phys
                        .artifact_location
                        .as_ref()
                        .and_then(|a| a.uri.as_deref())
                        .unwrap_or("");
                    let cleaned = uri
                        .strip_prefix("file:///")
                        .or_else(|| uri.strip_prefix("file://"))
                        .unwrap_or(uri);
                    let (ln, cl) = phys.region.map_or((0, 0), |reg| {
                        (reg.start_line.unwrap_or(0), reg.start_column.unwrap_or(0))
                    });
                    (PathBuf::from(cleaned), ln, cl)
                }
                None => (PathBuf::new(), 0, 0),
            };

            out.push(Diagnostic {
                file,
                line,
                col,
                severity,
                code,
                checker: checker_id.to_owned(),
                message,
                fix_hint,
            });
        }
    }
    Ok(out)
}

/// Parses checker-specific JSON or NDJSON reports.
pub fn parse_json(
    checker_id: &str,
    dialect: JsonDialect,
    raw: &str,
) -> Result<Vec<Diagnostic>, CheckerError> {
    if raw.trim().is_empty() {
        return Ok(Vec::new());
    }
    if dialect == JsonDialect::Clippy {
        return Ok(parse_clippy_ndjson(checker_id, raw));
    }
    let root: Value = serde_json::from_str(raw).map_err(|err| CheckerError::ParseOutput {
        checker: checker_id.to_owned(),
        format: format!("JSON ({dialect:?})"),
        reason: err.to_string(),
    })?;

    let diags = match dialect {
        JsonDialect::Generic => parse_generic_json(checker_id, &root),
        JsonDialect::Eslint => parse_eslint_json(checker_id, &root),
        JsonDialect::Biome => parse_biome_json(checker_id, &root),
        JsonDialect::Ruff => parse_ruff_json(checker_id, &root),
        JsonDialect::Pylint => parse_pylint_json(checker_id, &root),
        JsonDialect::Pyright => parse_pyright_json(checker_id, &root),
        JsonDialect::Shellcheck => parse_shellcheck_json(checker_id, &root),
        JsonDialect::Hadolint => parse_hadolint_json(checker_id, &root),
        JsonDialect::Actionlint => parse_actionlint_json(checker_id, &root),
        JsonDialect::Rubocop => parse_rubocop_json(checker_id, &root),
        JsonDialect::Phpstan => parse_phpstan_json(checker_id, &root),
        JsonDialect::Semgrep => parse_semgrep_json(checker_id, &root),
        JsonDialect::Trivy => parse_trivy_json(checker_id, &root),
        JsonDialect::Gitleaks => parse_gitleaks_json(checker_id, &root),
        JsonDialect::Clippy => Vec::new(),
    };
    Ok(diags)
}

fn u32_at(v: &Value, ptr: &str) -> u32 {
    v.pointer(ptr)
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0)
}

fn parse_generic_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let items = root
        .as_array()
        .or_else(|| root.get("diagnostics").and_then(Value::as_array));
    let Some(arr) = items else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| {
            let file = item
                .get("file")
                .or_else(|| item.get("path"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let line = item
                .get("line")
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(0);
            let col = item
                .get("col")
                .or_else(|| item.get("column"))
                .and_then(Value::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .unwrap_or(0);
            let severity = item
                .get("severity")
                .and_then(Value::as_str)
                .map_or(Severity::Warning, Severity::from_token);
            let code = item.get("code").and_then(Value::as_str).map(str::to_owned);
            let message = item
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let fix_hint = item
                .get("fix_hint")
                .and_then(Value::as_str)
                .map(str::to_owned);
            Diagnostic::new(file, line, col, severity, checker_id, message)
                .with_code(code)
                .with_fix_hint(fix_hint)
        })
        .collect()
}

fn parse_eslint_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let Some(files) = root.as_array() else {
        return out;
    };
    for file_entry in files {
        let path = file_entry
            .get("filePath")
            .and_then(Value::as_str)
            .unwrap_or("");
        let Some(messages) = file_entry.get("messages").and_then(Value::as_array) else {
            continue;
        };
        for m in messages {
            let sev = match m.get("severity").and_then(Value::as_u64) {
                Some(2) => Severity::Error,
                _ => Severity::Warning,
            };
            let fix_hint = if m.get("fix").is_some() {
                Some("Autofix available via `eslint --fix`".to_owned())
            } else {
                None
            };
            out.push(
                Diagnostic::new(
                    path,
                    u32_at(m, "/line"),
                    u32_at(m, "/column"),
                    sev,
                    checker_id,
                    m.get("message").and_then(Value::as_str).unwrap_or(""),
                )
                .with_code(m.get("ruleId").and_then(Value::as_str).map(str::to_owned))
                .with_fix_hint(fix_hint),
            );
        }
    }
    out
}

fn parse_biome_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let Some(diags) = root.get("diagnostics").and_then(Value::as_array) else {
        return out;
    };
    for d in diags {
        let path = d
            .pointer("/location/path/file")
            .or_else(|| d.pointer("/location/path"))
            .and_then(Value::as_str)
            .unwrap_or("");
        let severity = d
            .get("severity")
            .and_then(Value::as_str)
            .map_or(Severity::Warning, Severity::from_token);
        let code = d.get("category").and_then(Value::as_str).map(str::to_owned);
        let message = d
            .get("description")
            .or_else(|| d.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        out.push(
            Diagnostic::new(
                path,
                u32_at(d, "/location/span/0"),
                0,
                severity,
                checker_id,
                message,
            )
            .with_code(code),
        );
    }
    out
}

fn parse_ruff_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let Some(items) = root.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            let file = item.get("filename").and_then(Value::as_str).unwrap_or("");
            let code = item.get("code").and_then(Value::as_str).map(str::to_owned);
            let message = item.get("message").and_then(Value::as_str).unwrap_or("");
            let fix_hint = item
                .pointer("/fix/message")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let severity = code.as_deref().map_or(Severity::Warning, |c| {
                if c.starts_with('E') || c.starts_with('F') {
                    Severity::Error
                } else {
                    Severity::Warning
                }
            });
            Diagnostic::new(
                file,
                u32_at(item, "/location/row"),
                u32_at(item, "/location/column"),
                severity,
                checker_id,
                message,
            )
            .with_code(code)
            .with_fix_hint(fix_hint)
        })
        .collect()
}

fn parse_pylint_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let Some(items) = root.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            let sev = item
                .get("type")
                .and_then(Value::as_str)
                .map_or(Severity::Warning, Severity::from_token);
            Diagnostic::new(
                item.get("path").and_then(Value::as_str).unwrap_or(""),
                u32_at(item, "/line"),
                u32_at(item, "/column"),
                sev,
                checker_id,
                item.get("message").and_then(Value::as_str).unwrap_or(""),
            )
            .with_code(
                item.get("message-id")
                    .or_else(|| item.get("symbol"))
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            )
        })
        .collect()
}

fn parse_pyright_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let Some(items) = root.get("generalDiagnostics").and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            let sev = item
                .get("severity")
                .and_then(Value::as_str)
                .map_or(Severity::Error, Severity::from_token);
            Diagnostic::new(
                item.get("file").and_then(Value::as_str).unwrap_or(""),
                u32_at(item, "/range/start/line").saturating_add(1),
                u32_at(item, "/range/start/character").saturating_add(1),
                sev,
                checker_id,
                item.get("message").and_then(Value::as_str).unwrap_or(""),
            )
            .with_code(item.get("rule").and_then(Value::as_str).map(str::to_owned))
        })
        .collect()
}

fn parse_clippy_ndjson(checker_id: &str, raw: &str) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.starts_with('{') {
            continue;
        }
        let Ok(val) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if val.get("reason").and_then(Value::as_str) != Some("compiler-message") {
            continue;
        }
        let Some(msg) = val.get("message") else {
            continue;
        };
        let level = msg
            .get("level")
            .and_then(Value::as_str)
            .unwrap_or("warning");
        let text = msg.get("message").and_then(Value::as_str).unwrap_or("");
        let code = msg
            .pointer("/code/code")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let primary_span = msg
            .get("spans")
            .and_then(Value::as_array)
            .and_then(|spans| {
                spans
                    .iter()
                    .find(|s| s.get("is_primary").and_then(Value::as_bool) == Some(true))
                    .or_else(|| spans.first())
            });
        let Some(span) = primary_span else {
            continue;
        };
        let file = span.get("file_name").and_then(Value::as_str).unwrap_or("");
        let fix_hint = span
            .get("suggested_replacement")
            .and_then(Value::as_str)
            .map(|rep| format!("Replace with `{rep}`"));
        out.push(
            Diagnostic::new(
                file,
                u32_at(span, "/line_start"),
                u32_at(span, "/column_start"),
                Severity::from_token(level),
                checker_id,
                text,
            )
            .with_code(code)
            .with_fix_hint(fix_hint),
        );
    }
    out
}

fn parse_shellcheck_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let Some(items) = root.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            let code = item
                .get("code")
                .and_then(Value::as_u64)
                .map(|c| format!("SC{c}"));
            let sev = item
                .get("level")
                .and_then(Value::as_str)
                .map_or(Severity::Warning, Severity::from_token);
            Diagnostic::new(
                item.get("file").and_then(Value::as_str).unwrap_or(""),
                u32_at(item, "/line"),
                u32_at(item, "/column"),
                sev,
                checker_id,
                item.get("message").and_then(Value::as_str).unwrap_or(""),
            )
            .with_code(code)
        })
        .collect()
}

fn parse_hadolint_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let Some(items) = root.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            let sev = item
                .get("level")
                .and_then(Value::as_str)
                .map_or(Severity::Warning, Severity::from_token);
            Diagnostic::new(
                item.get("file")
                    .and_then(Value::as_str)
                    .unwrap_or("Dockerfile"),
                u32_at(item, "/line"),
                u32_at(item, "/column"),
                sev,
                checker_id,
                item.get("message").and_then(Value::as_str).unwrap_or(""),
            )
            .with_code(item.get("code").and_then(Value::as_str).map(str::to_owned))
        })
        .collect()
}

fn parse_actionlint_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let Some(items) = root.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            Diagnostic::new(
                item.get("filepath").and_then(Value::as_str).unwrap_or(""),
                u32_at(item, "/line"),
                u32_at(item, "/column"),
                Severity::Error,
                checker_id,
                item.get("message").and_then(Value::as_str).unwrap_or(""),
            )
            .with_code(item.get("kind").and_then(Value::as_str).map(str::to_owned))
        })
        .collect()
}

fn parse_rubocop_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let Some(files) = root.get("files").and_then(Value::as_array) else {
        return out;
    };
    for file in files {
        let path = file.get("path").and_then(Value::as_str).unwrap_or("");
        let Some(offenses) = file.get("offenses").and_then(Value::as_array) else {
            continue;
        };
        for off in offenses {
            let sev = off
                .get("severity")
                .and_then(Value::as_str)
                .map_or(Severity::Warning, Severity::from_token);
            let fix_hint = if off.get("correctable").and_then(Value::as_bool) == Some(true) {
                Some("Autocorrectable via `rubocop -A`".to_owned())
            } else {
                None
            };
            out.push(
                Diagnostic::new(
                    path,
                    u32_at(off, "/location/start_line"),
                    u32_at(off, "/location/start_column"),
                    sev,
                    checker_id,
                    off.get("message").and_then(Value::as_str).unwrap_or(""),
                )
                .with_code(
                    off.get("cop_name")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                )
                .with_fix_hint(fix_hint),
            );
        }
    }
    out
}

fn parse_phpstan_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let Some(files) = root.get("files").and_then(Value::as_object) else {
        return out;
    };
    for (path, entry) in files {
        let Some(messages) = entry.get("messages").and_then(Value::as_array) else {
            continue;
        };
        for m in messages {
            out.push(
                Diagnostic::new(
                    path,
                    u32_at(m, "/line"),
                    0,
                    Severity::Error,
                    checker_id,
                    m.get("message").and_then(Value::as_str).unwrap_or(""),
                )
                .with_code(
                    m.get("identifier")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                ),
            );
        }
    }
    out
}

fn parse_semgrep_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let Some(results) = root.get("results").and_then(Value::as_array) else {
        return Vec::new();
    };
    results
        .iter()
        .map(|item| {
            let sev = item
                .pointer("/extra/severity")
                .and_then(Value::as_str)
                .map_or(Severity::Warning, Severity::from_token);
            let fix_hint = item
                .pointer("/extra/fix")
                .and_then(Value::as_str)
                .map(|f| format!("Suggested fix: {f}"));
            Diagnostic::new(
                item.get("path").and_then(Value::as_str).unwrap_or(""),
                u32_at(item, "/start/line"),
                u32_at(item, "/start/col"),
                sev,
                checker_id,
                item.pointer("/extra/message")
                    .and_then(Value::as_str)
                    .unwrap_or(""),
            )
            .with_code(
                item.get("check_id")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            )
            .with_fix_hint(fix_hint)
        })
        .collect()
}

fn parse_trivy_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let Some(results) = root.get("Results").and_then(Value::as_array) else {
        return out;
    };
    for res in results {
        let target = res.get("Target").and_then(Value::as_str).unwrap_or("");
        if let Some(misconfigs) = res.get("Misconfigurations").and_then(Value::as_array) {
            for m in misconfigs {
                let sev = m
                    .get("Severity")
                    .and_then(Value::as_str)
                    .map_or(Severity::Warning, Severity::from_token);
                out.push(
                    Diagnostic::new(
                        target,
                        u32_at(m, "/CauseMetadata/StartLine"),
                        0,
                        sev,
                        checker_id,
                        m.get("Message")
                            .or_else(|| m.get("Title"))
                            .and_then(Value::as_str)
                            .unwrap_or(""),
                    )
                    .with_code(m.get("ID").and_then(Value::as_str).map(str::to_owned))
                    .with_fix_hint(
                        m.get("Resolution")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    ),
                );
            }
        }
        if let Some(vulns) = res.get("Vulnerabilities").and_then(Value::as_array) {
            for v in vulns {
                let sev = v
                    .get("Severity")
                    .and_then(Value::as_str)
                    .map_or(Severity::Error, Severity::from_token);
                let fix_hint = v
                    .get("FixedVersion")
                    .and_then(Value::as_str)
                    .map(|ver| format!("Upgrade dependency to {ver}"));
                out.push(
                    Diagnostic::new(
                        target,
                        0,
                        0,
                        sev,
                        checker_id,
                        v.get("Title")
                            .or_else(|| v.get("Description"))
                            .and_then(Value::as_str)
                            .unwrap_or("vulnerability detected"),
                    )
                    .with_code(
                        v.get("VulnerabilityID")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                    )
                    .with_fix_hint(fix_hint),
                );
            }
        }
    }
    out
}

fn parse_gitleaks_json(checker_id: &str, root: &Value) -> Vec<Diagnostic> {
    let Some(items) = root.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .map(|item| {
            Diagnostic::new(
                item.get("File").and_then(Value::as_str).unwrap_or(""),
                u32_at(item, "/StartLine"),
                u32_at(item, "/StartColumn"),
                Severity::Error,
                checker_id,
                item.get("Description")
                    .and_then(Value::as_str)
                    .unwrap_or("hardcoded secret detected"),
            )
            .with_code(
                item.get("RuleID")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            )
            .with_fix_hint(Some(
                "Remove the secret from source control and rotate the credential".to_owned(),
            ))
        })
        .collect()
}

// Handles both POSIX (`src/a.cpp:10:5: warning: ... [code]`) and Windows (`C:\src\a.cpp:10:5: ...`).
static GNU_LINE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?P<file>(?:[A-Za-z]:)?[^:\r\n]+):(?P<line>\d+)(?::(?P<col>\d+))?:\s*(?:(?P<severity>error|warning|note|info|hint|style|performance|portability)\s*:\s*)?(?P<message>.+?)(?:\s+\[(?P<code>[^\]]+)\])?$",
    )
    .expect("GNU-line regex must compile")
});

/// Parses standard GNU `file:line[:col]: [severity:] message [code]` lines.
#[must_use]
pub fn parse_gnu_line(checker_id: &str, raw: &str) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(caps) = GNU_LINE_RE.captures(trimmed) {
            let file = caps.name("file").map_or("", |m| m.as_str()).trim();
            let line_num = caps
                .name("line")
                .and_then(|m| m.as_str().parse::<u32>().ok())
                .unwrap_or(0);
            let col_num = caps
                .name("col")
                .and_then(|m| m.as_str().parse::<u32>().ok())
                .unwrap_or(0);
            let severity = caps
                .name("severity")
                .map_or(Severity::Warning, |m| Severity::from_token(m.as_str()));
            let message = caps
                .name("message")
                .map_or("", |m| m.as_str())
                .trim()
                .to_owned();
            let code = caps.name("code").map(|m| m.as_str().trim().to_owned());
            out.push(
                Diagnostic::new(file, line_num, col_num, severity, checker_id, message)
                    .with_code(code),
            );
        }
    }
    out
}

/// Parses plain-text checker output using a custom regex with named capture groups.
///
/// Recognized group names: `file`, `line`, `col`, `severity`, `code`, `message`, `fix_hint`.
pub fn parse_plain_regex(
    checker_id: &str,
    pattern: &str,
    raw: &str,
) -> Result<Vec<Diagnostic>, CheckerError> {
    let re = Regex::new(pattern).map_err(|source| CheckerError::InvalidRegex {
        checker: checker_id.to_owned(),
        source,
    })?;
    let mut out = Vec::new();
    for line in raw.lines() {
        if let Some(caps) = re.captures(line) {
            let file = caps.name("file").map_or("", |m| m.as_str()).trim();
            let line_num = caps
                .name("line")
                .and_then(|m| m.as_str().parse::<u32>().ok())
                .unwrap_or(0);
            let col_num = caps
                .name("col")
                .and_then(|m| m.as_str().parse::<u32>().ok())
                .unwrap_or(0);
            let severity = caps
                .name("severity")
                .map_or(Severity::Warning, |m| Severity::from_token(m.as_str()));
            let code = caps.name("code").map(|m| m.as_str().trim().to_owned());
            let message = caps
                .name("message")
                .map_or(line.trim(), |m| m.as_str().trim())
                .to_owned();
            let fix_hint = caps.name("fix_hint").map(|m| m.as_str().trim().to_owned());
            out.push(
                Diagnostic::new(file, line_num, col_num, severity, checker_id, message)
                    .with_code(code)
                    .with_fix_hint(fix_hint),
            );
        }
    }
    Ok(out)
}

/// Parses formatter `--check` / `-l` output listing unformatted files or diff headers.
#[must_use]
pub fn parse_formatter_check(
    checker_id: &str,
    stdout: &str,
    stderr: &str,
    exit_code: i32,
    default_fix_hint: Option<&str>,
) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let combined = format!("{stdout}\n{stderr}");
    for line in combined.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // rustfmt `--check` prints "Diff in <path> at line <n>:"
        if let Some(rest) = trimmed.strip_prefix("Diff in ")
            && let Some((file_part, line_part)) = rest.split_once(" at line ")
        {
            let line_num = line_part.trim_end_matches(':').parse::<u32>().unwrap_or(1);
            out.push(
                Diagnostic::new(
                    file_part.trim(),
                    line_num,
                    1,
                    Severity::Warning,
                    checker_id,
                    format!("Formatting diff detected by {checker_id}"),
                )
                .with_code(Some("format".to_owned()))
                .with_fix_hint(default_fix_hint.map(str::to_owned)),
            );
            continue;
        }
        // black `--check` prints "would reformat <path>"
        if let Some(file_part) = trimmed.strip_prefix("would reformat ") {
            out.push(
                Diagnostic::new(
                    file_part.trim(),
                    1,
                    1,
                    Severity::Warning,
                    checker_id,
                    format!("File needs reformatting by {checker_id}"),
                )
                .with_code(Some("format".to_owned()))
                .with_fix_hint(default_fix_hint.map(str::to_owned)),
            );
            continue;
        }
        // gofmt -l / shfmt -l / prettier --list-different print bare file paths on non-zero/non-empty output.
        if !trimmed.starts_with("Checking ")
            && !trimmed.starts_with("All matched")
            && !trimmed.starts_with('[')
            && !trimmed.contains(' ')
        {
            out.push(
                Diagnostic::new(
                    trimmed,
                    1,
                    1,
                    Severity::Warning,
                    checker_id,
                    format!("File is not formatted according to {checker_id}"),
                )
                .with_code(Some("format".to_owned()))
                .with_fix_hint(default_fix_hint.map(str::to_owned)),
            );
        }
    }

    if out.is_empty() && exit_code != 0 {
        out.push(
            Diagnostic::new(
                ".",
                0,
                0,
                Severity::Warning,
                checker_id,
                format!("{checker_id} reported formatting differences (exit code {exit_code})"),
            )
            .with_code(Some("format".to_owned()))
            .with_fix_hint(default_fix_hint.map(str::to_owned)),
        );
    }

    out
}
