//! Registry of all 32 built-in code checkers, linters, formatters, and security scanners,
//! plus custom checker registration, native config discovery, and command builders.

use crate::error::CheckerError;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Functional category of a registered checker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CheckerCategory {
    /// Static linter checking style/correctness rules.
    Linter,
    /// Code formatter verifying or rewriting whitespace/layout.
    Formatter,
    /// Static type checker.
    TypeChecker,
    /// Security, secrets, or IaC vulnerability scanner.
    Security,
    /// Deep static analysis / SAST quality scanner.
    StaticAnalysis,
}

/// Dialect used when parsing JSON checker output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum JsonDialect {
    /// Generic array of `{file, line, col, severity, code, message, fix_hint}`.
    Generic,
    /// ESLint `--format json`.
    Eslint,
    /// Biome `--reporter json`.
    Biome,
    /// Ruff `--output-format json`.
    Ruff,
    /// Pylint `--output-format json`.
    Pylint,
    /// Pyright `--outputjson`.
    Pyright,
    /// Cargo Clippy `--message-format=json` (NDJSON lines).
    Clippy,
    /// ShellCheck `--format=json`.
    Shellcheck,
    /// Hadolint `--format json`.
    Hadolint,
    /// Actionlint `-format '{{json .}}'`.
    Actionlint,
    /// RuboCop `--format json`.
    Rubocop,
    /// PHPStan `--error-format=json`.
    Phpstan,
    /// Semgrep `--json`.
    Semgrep,
    /// Trivy `--format json`.
    Trivy,
    /// Gitleaks `--report-format json`.
    Gitleaks,
}

/// Output wire format emitted by a checker executable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "kebab-case")]
pub enum OutputFormat {
    /// OASIS SARIF 2.1.0 JSON report.
    Sarif,
    /// Checker-specific or generic JSON format.
    Json {
        /// JSON schema dialect.
        dialect: JsonDialect,
    },
    /// Standard GNU `file:line:col: severity: message [code]` lines.
    GnuLine,
    /// Plain text parsed via a regex with named groups (`file`, `line`, optional `col`, `severity`, `code`, `message`).
    PlainRegex {
        /// Regular expression pattern.
        pattern: String,
    },
    /// Formatter check mode listing unformatted file paths or diff markers.
    FormatterDiff,
}

/// Execution mode for building a checker command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    /// Read-only diagnostic check.
    Check,
    /// Automatic fix-all / format-in-place mode.
    FixAll,
    /// Strict CI-parity check (no local bypasses, warnings-as-errors where supported).
    CiParity,
}

/// Context passed into `CheckerSpec::build_command`.
#[derive(Debug, Clone)]
pub struct CommandContext {
    /// Workspace root directory.
    pub workspace_root: PathBuf,
    /// Target files to check/fix (empty implies workspace-wide invocation).
    pub files: Vec<PathBuf>,
    /// Execution mode (`Check`, `FixAll`, or `CiParity`).
    pub mode: RunMode,
    /// Optional discovered native config file.
    pub discovered_config: Option<PathBuf>,
}

/// Concrete subprocess invocation produced by a checker's command builder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltCommand {
    /// Canonical checker ID.
    pub checker_id: String,
    /// Executable program name or path.
    pub program: String,
    /// Command-line arguments.
    pub args: Vec<String>,
    /// Working directory.
    pub cwd: PathBuf,
    /// Extra environment variables.
    pub env: BTreeMap<String, String>,
}

/// Specification for a built-in or user-registered custom checker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckerSpec {
    /// Canonical unique checker ID (e.g. `"ruff"`, `"clang-tidy"`, `"gitleaks"`).
    pub id: String,
    /// Ecosystem or language group (e.g. `"c-cpp"`, `"python"`, `"security"`).
    pub ecosystem: String,
    /// Category of the tool.
    pub category: CheckerCategory,
    /// Primary executable name.
    pub binary: String,
    /// Fallback executable names if primary is absent.
    pub fallback_binaries: Vec<String>,
    /// File extensions (lowercase, without leading dot) handled by this checker.
    pub extensions: Vec<String>,
    /// Exact filenames or path globs handled by this checker (e.g. `"Dockerfile"`, `".github/workflows"`).
    pub filenames: Vec<String>,
    /// Native project config filenames searched in the workspace root.
    pub config_files: Vec<String>,
    /// Base arguments for `RunMode::Check`.
    pub check_args: Vec<String>,
    /// Optional arguments for `RunMode::FixAll`.
    pub fix_args: Option<Vec<String>>,
    /// Additional arguments appended in `RunMode::CiParity`.
    pub ci_extra_args: Vec<String>,
    /// Output parser format.
    pub output_format: OutputFormat,
    /// Whether the checker operates on the entire workspace rather than per-file arguments.
    pub workspace_wide: bool,
    /// Argument used to query the installed checker version for cache keying.
    pub version_arg: String,
    /// Human-readable fix hint attached to diagnostics when tool output omits one.
    pub default_fix_hint: Option<String>,
}

impl CheckerSpec {
    /// Discovers the first native project configuration file present in `workspace_root`.
    #[must_use]
    pub fn discover_config(&self, workspace_root: &Path) -> Option<PathBuf> {
        for candidate in &self.config_files {
            let full = workspace_root.join(candidate);
            if full.exists() {
                return Some(full);
            }
        }
        None
    }

    /// Returns whether this checker applies to `path`.
    #[must_use]
    pub fn matches_path(&self, path: &Path) -> bool {
        let normalized = path.to_string_lossy().replace('\\', "/");
        if self.extensions.is_empty() && self.filenames.is_empty() {
            return true;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            for pattern in &self.filenames {
                if pattern.contains('/') {
                    if normalized.contains(pattern.as_str()) {
                        return true;
                    }
                } else if name == pattern
                    || name.starts_with(&format!("{pattern}."))
                    || name.ends_with(&format!(".{pattern}"))
                {
                    return true;
                }
            }
        }
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            let lower = ext.to_ascii_lowercase();
            return self.extensions.iter().any(|e| e == &lower);
        }
        false
    }

    /// Returns whether this checker supports automatic fix-all mode.
    #[must_use]
    pub fn supports_fix_all(&self) -> bool {
        self.fix_args.is_some()
    }

    /// Builds a concrete subprocess invocation for the requested `CommandContext`.
    pub fn build_command(&self, ctx: &CommandContext) -> Result<BuiltCommand, CheckerError> {
        let mut args = match ctx.mode {
            RunMode::Check => self.check_args.clone(),
            RunMode::FixAll => self
                .fix_args
                .clone()
                .ok_or_else(|| CheckerError::FixNotSupported(self.id.clone()))?,
            RunMode::CiParity => {
                let mut combined = self.check_args.clone();
                combined.extend(self.ci_extra_args.iter().cloned());
                combined
            }
        };

        if !self.workspace_wide {
            for file in &ctx.files {
                args.push(file.to_string_lossy().into_owned());
            }
        }

        let mut env = BTreeMap::new();
        if ctx.mode == RunMode::CiParity {
            env.insert("CI".to_owned(), "true".to_owned());
        }
        if let Some(cfg) = &ctx.discovered_config {
            env.insert(
                "SONIC_CHECKER_CONFIG".to_owned(),
                cfg.to_string_lossy().into_owned(),
            );
        }

        Ok(BuiltCommand {
            checker_id: self.id.clone(),
            program: self.binary.clone(),
            args,
            cwd: ctx.workspace_root.clone(),
            env,
        })
    }
}

/// Custom checker registration descriptor for user-defined executables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomCheckerSpec {
    /// Unique identifier for the custom checker.
    pub id: String,
    /// Executable name or absolute path.
    pub binary: String,
    /// File extensions handled (empty matches all files).
    pub extensions: Vec<String>,
    /// Native config files to include in cache keys.
    pub config_files: Vec<String>,
    /// Arguments passed in check mode.
    pub check_args: Vec<String>,
    /// Optional arguments passed in fix-all mode.
    pub fix_args: Option<Vec<String>>,
    /// Output format (`Sarif`, `Json`, `GnuLine`, `PlainRegex`, `FormatterDiff`).
    pub output_format: OutputFormat,
    /// Whether the checker runs once on the workspace rather than taking file paths.
    pub workspace_wide: bool,
}

impl From<CustomCheckerSpec> for CheckerSpec {
    fn from(custom: CustomCheckerSpec) -> Self {
        Self {
            id: custom.id,
            ecosystem: "custom".to_owned(),
            category: CheckerCategory::Linter,
            binary: custom.binary,
            fallback_binaries: Vec::new(),
            extensions: custom.extensions,
            filenames: Vec::new(),
            config_files: custom.config_files,
            check_args: custom.check_args,
            fix_args: custom.fix_args,
            ci_extra_args: Vec::new(),
            output_format: custom.output_format,
            workspace_wide: custom.workspace_wide,
            version_arg: "--version".to_owned(),
            default_fix_hint: None,
        }
    }
}

/// Registry holding all 32 built-in checkers/formatters plus any user-registered custom checkers.
#[derive(Debug, Clone)]
pub struct CheckerRegistry {
    specs: BTreeMap<String, CheckerSpec>,
}

impl Default for CheckerRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl CheckerRegistry {
    /// Creates an empty registry.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            specs: BTreeMap::new(),
        }
    }

    /// Creates a registry pre-populated with all 32 built-in Sonic checkers and formatters.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut reg = Self::empty();
        for spec in builtin_checker_specs() {
            reg.specs.insert(spec.id.clone(), spec);
        }
        reg
    }

    /// Registers a custom checker (validating regex patterns up front when `PlainRegex` is used).
    pub fn register_custom(&mut self, custom: CustomCheckerSpec) -> Result<(), CheckerError> {
        if let OutputFormat::PlainRegex { pattern } = &custom.output_format {
            regex::Regex::new(pattern).map_err(|source| CheckerError::InvalidRegex {
                checker: custom.id.clone(),
                source,
            })?;
        }
        let spec: CheckerSpec = custom.into();
        self.specs.insert(spec.id.clone(), spec);
        Ok(())
    }

    /// Looks up a checker by canonical ID.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&CheckerSpec> {
        self.specs.get(id)
    }

    /// Returns all registered checker specifications sorted by ID.
    #[must_use]
    pub fn all(&self) -> Vec<&CheckerSpec> {
        self.specs.values().collect()
    }

    /// Returns the number of registered checkers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.specs.len()
    }

    /// Returns whether the registry is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// Selects all checkers applicable to a set of file paths.
    #[must_use]
    pub fn matching_for_files(&self, files: &[PathBuf]) -> Vec<&CheckerSpec> {
        self.specs
            .values()
            .filter(|spec| files.iter().any(|f| spec.matches_path(f)))
            .collect()
    }
}

fn s(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).to_owned()).collect()
}

struct BuiltinDef<'a> {
    id: &'a str,
    ecosystem: &'a str,
    category: CheckerCategory,
    binary: &'a str,
    fallbacks: &'a [&'a str],
    extensions: &'a [&'a str],
    filenames: &'a [&'a str],
    configs: &'a [&'a str],
    check_args: &'a [&'a str],
    fix_args: Option<&'a [&'a str]>,
    ci_args: &'a [&'a str],
    output_format: OutputFormat,
    workspace_wide: bool,
    version_arg: &'a str,
    fix_hint: Option<&'a str>,
}

fn to_spec(d: BuiltinDef<'_>) -> CheckerSpec {
    CheckerSpec {
        id: d.id.to_owned(),
        ecosystem: d.ecosystem.to_owned(),
        category: d.category,
        binary: d.binary.to_owned(),
        fallback_binaries: s(d.fallbacks),
        extensions: s(d.extensions),
        filenames: s(d.filenames),
        config_files: s(d.configs),
        check_args: s(d.check_args),
        fix_args: d.fix_args.map(s),
        ci_extra_args: s(d.ci_args),
        output_format: d.output_format,
        workspace_wide: d.workspace_wide,
        version_arg: d.version_arg.to_owned(),
        default_fix_hint: d.fix_hint.map(str::to_owned),
    }
}

/// Builds the full list of all 32 built-in checker and formatter specifications.
#[must_use]
pub fn builtin_checker_specs() -> Vec<CheckerSpec> {
    let mut specs = Vec::with_capacity(32);
    specs.extend(cpp_and_js_specs());
    specs.extend(python_and_rust_specs());
    specs.extend(go_shell_and_ops_specs());
    specs.extend(jvm_ruby_php_and_security_specs());
    specs
}

fn cpp_and_js_specs() -> Vec<CheckerSpec> {
    vec![
        to_spec(BuiltinDef {
            id: "clang-format",
            ecosystem: "c-cpp",
            category: CheckerCategory::Formatter,
            binary: "clang-format",
            fallbacks: &[],
            extensions: &[
                "c", "h", "cc", "cpp", "cxx", "hh", "hpp", "hxx", "cu", "cuh",
            ],
            filenames: &[],
            configs: &[".clang-format", "_clang-format"],
            check_args: &["--dry-run", "--Werror"],
            fix_args: Some(&["-i"]),
            ci_args: &["--style=file"],
            output_format: OutputFormat::GnuLine,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `clang-format -i` to apply formatting"),
        }),
        to_spec(BuiltinDef {
            id: "clang-tidy",
            ecosystem: "c-cpp",
            category: CheckerCategory::Linter,
            binary: "clang-tidy",
            fallbacks: &[],
            extensions: &["c", "cc", "cpp", "cxx", "cu"],
            filenames: &[],
            configs: &[".clang-tidy", "compile_commands.json"],
            check_args: &["--quiet"],
            fix_args: Some(&["--fix", "--fix-errors"]),
            ci_args: &["--warnings-as-errors=*"],
            output_format: OutputFormat::GnuLine,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `clang-tidy --fix` to apply suggested cleanups"),
        }),
        to_spec(BuiltinDef {
            id: "cppcheck",
            ecosystem: "c-cpp",
            category: CheckerCategory::StaticAnalysis,
            binary: "cppcheck",
            fallbacks: &[],
            extensions: &["c", "h", "cc", "cpp", "cxx", "hpp", "hxx"],
            filenames: &[],
            configs: &["cppcheck.cfg", ".cppcheck", "compile_commands.json"],
            check_args: &[
                "--enable=warning,style,performance,portability",
                "--template={file}:{line}:{column}: {severity}: {message} [{id}]",
            ],
            fix_args: None,
            ci_args: &["--error-exitcode=1"],
            output_format: OutputFormat::GnuLine,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "cpplint",
            ecosystem: "c-cpp",
            category: CheckerCategory::Linter,
            binary: "cpplint",
            fallbacks: &[],
            extensions: &["c", "h", "cc", "cpp", "cxx", "hpp", "hxx"],
            filenames: &[],
            configs: &["CPPLINT.cfg"],
            check_args: &["--output=emacs"],
            fix_args: None,
            ci_args: &["--quiet"],
            output_format: OutputFormat::GnuLine,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "eslint",
            ecosystem: "js-ts",
            category: CheckerCategory::Linter,
            binary: "eslint",
            fallbacks: &["bunx"],
            extensions: &["js", "jsx", "mjs", "cjs", "ts", "tsx", "mts", "cts"],
            filenames: &[],
            configs: &[
                "eslint.config.js",
                "eslint.config.mjs",
                "eslint.config.ts",
                ".eslintrc.json",
                ".eslintrc.js",
            ],
            check_args: &["--format", "json"],
            fix_args: Some(&["--fix"]),
            ci_args: &["--max-warnings=0"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Eslint,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `eslint --fix` to apply auto-fixes"),
        }),
        to_spec(BuiltinDef {
            id: "biome",
            ecosystem: "js-ts",
            category: CheckerCategory::Linter,
            binary: "biome",
            fallbacks: &[],
            extensions: &["js", "jsx", "ts", "tsx", "json", "jsonc", "css"],
            filenames: &[],
            configs: &["biome.json", "biome.jsonc"],
            check_args: &["check", "--reporter=json"],
            fix_args: Some(&["check", "--write"]),
            ci_args: &["--error-on-warnings"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Biome,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `biome check --write` to apply safe fixes and formatting"),
        }),
        to_spec(BuiltinDef {
            id: "prettier",
            ecosystem: "js-ts",
            category: CheckerCategory::Formatter,
            binary: "prettier",
            fallbacks: &[],
            extensions: &[
                "js", "jsx", "ts", "tsx", "json", "css", "scss", "html", "md", "yaml", "yml",
            ],
            filenames: &[],
            configs: &[
                ".prettierrc",
                ".prettierrc.json",
                ".prettierrc.yaml",
                "prettier.config.js",
                "prettier.config.mjs",
            ],
            check_args: &["--list-different"],
            fix_args: Some(&["--write"]),
            ci_args: &["--check"],
            output_format: OutputFormat::FormatterDiff,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `prettier --write` to format the file"),
        }),
    ]
}

fn python_and_rust_specs() -> Vec<CheckerSpec> {
    vec![
        to_spec(BuiltinDef {
            id: "ruff",
            ecosystem: "python",
            category: CheckerCategory::Linter,
            binary: "ruff",
            fallbacks: &[],
            extensions: &["py", "pyi"],
            filenames: &[],
            configs: &["ruff.toml", ".ruff.toml", "pyproject.toml"],
            check_args: &["check", "--output-format=json"],
            fix_args: Some(&["check", "--fix"]),
            ci_args: &["--no-cache"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Ruff,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `ruff check --fix` to apply safe fixes"),
        }),
        to_spec(BuiltinDef {
            id: "pylint",
            ecosystem: "python",
            category: CheckerCategory::Linter,
            binary: "pylint",
            fallbacks: &[],
            extensions: &["py"],
            filenames: &[],
            configs: &[".pylintrc", "pylintrc", "pyproject.toml"],
            check_args: &["--output-format=json"],
            fix_args: None,
            ci_args: &["--fail-under=10.0"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Pylint,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "mypy",
            ecosystem: "python",
            category: CheckerCategory::TypeChecker,
            binary: "mypy",
            fallbacks: &[],
            extensions: &["py", "pyi"],
            filenames: &[],
            configs: &["mypy.ini", ".mypy.ini", "pyproject.toml", "setup.cfg"],
            check_args: &[
                "--show-column-numbers",
                "--show-error-codes",
                "--no-color-output",
            ],
            fix_args: None,
            ci_args: &["--strict", "--no-incremental"],
            output_format: OutputFormat::GnuLine,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "pyright-strict",
            ecosystem: "python",
            category: CheckerCategory::TypeChecker,
            binary: "pyright",
            fallbacks: &["basedpyright"],
            extensions: &["py", "pyi"],
            filenames: &[],
            configs: &["pyrightconfig.json", "pyproject.toml"],
            check_args: &["--outputjson", "--level", "error"],
            fix_args: None,
            ci_args: &["--warnings"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Pyright,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "black",
            ecosystem: "python",
            category: CheckerCategory::Formatter,
            binary: "black",
            fallbacks: &[],
            extensions: &["py", "pyi"],
            filenames: &[],
            configs: &["pyproject.toml"],
            check_args: &["--check", "--quiet"],
            fix_args: Some(&[]),
            ci_args: &["--diff"],
            output_format: OutputFormat::FormatterDiff,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `black` to reformat Python files"),
        }),
        to_spec(BuiltinDef {
            id: "isort",
            ecosystem: "python",
            category: CheckerCategory::Formatter,
            binary: "isort",
            fallbacks: &[],
            extensions: &["py", "pyi"],
            filenames: &[],
            configs: &[".isort.cfg", "pyproject.toml", "setup.cfg"],
            check_args: &["--check-only", "--quiet"],
            fix_args: Some(&[]),
            ci_args: &["--diff"],
            output_format: OutputFormat::FormatterDiff,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `isort` to sort Python imports"),
        }),
        to_spec(BuiltinDef {
            id: "rustfmt",
            ecosystem: "rust",
            category: CheckerCategory::Formatter,
            binary: "rustfmt",
            fallbacks: &["cargo"],
            extensions: &["rs"],
            filenames: &[],
            configs: &["rustfmt.toml", ".rustfmt.toml", "Cargo.toml"],
            check_args: &["--edition", "2024", "--check"],
            fix_args: Some(&["--edition", "2024"]),
            ci_args: &["--files-with-diff"],
            output_format: OutputFormat::FormatterDiff,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `cargo fmt` or `rustfmt` to format Rust code"),
        }),
        to_spec(BuiltinDef {
            id: "clippy",
            ecosystem: "rust",
            category: CheckerCategory::Linter,
            binary: "cargo",
            fallbacks: &[],
            extensions: &["rs"],
            filenames: &["Cargo.toml"],
            configs: &["clippy.toml", ".clippy.toml", "Cargo.toml"],
            check_args: &["clippy", "--all-targets", "--message-format=json"],
            fix_args: Some(&["clippy", "--fix", "--allow-dirty", "--allow-staged"]),
            ci_args: &["--", "-D", "warnings"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Clippy,
            },
            workspace_wide: true,
            version_arg: "--version",
            fix_hint: Some("Run `cargo clippy --fix` or resolve the lint warning"),
        }),
    ]
}

fn go_shell_and_ops_specs() -> Vec<CheckerSpec> {
    vec![
        to_spec(BuiltinDef {
            id: "gofmt",
            ecosystem: "go",
            category: CheckerCategory::Formatter,
            binary: "gofmt",
            fallbacks: &[],
            extensions: &["go"],
            filenames: &[],
            configs: &["go.mod"],
            check_args: &["-l"],
            fix_args: Some(&["-w"]),
            ci_args: &["-s"],
            output_format: OutputFormat::FormatterDiff,
            workspace_wide: false,
            version_arg: "-h",
            fix_hint: Some("Run `gofmt -w` to format Go source files"),
        }),
        to_spec(BuiltinDef {
            id: "go-vet",
            ecosystem: "go",
            category: CheckerCategory::StaticAnalysis,
            binary: "go",
            fallbacks: &[],
            extensions: &["go"],
            filenames: &["go.mod"],
            configs: &["go.mod", "go.work"],
            check_args: &["vet", "./..."],
            fix_args: None,
            ci_args: &[],
            output_format: OutputFormat::GnuLine,
            workspace_wide: true,
            version_arg: "version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "staticcheck",
            ecosystem: "go",
            category: CheckerCategory::Linter,
            binary: "staticcheck",
            fallbacks: &[],
            extensions: &["go"],
            filenames: &["go.mod"],
            configs: &["staticcheck.conf", "go.mod"],
            check_args: &["-f", "text", "./..."],
            fix_args: None,
            ci_args: &["-fail", "all"],
            output_format: OutputFormat::GnuLine,
            workspace_wide: true,
            version_arg: "-version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "shellcheck",
            ecosystem: "shell",
            category: CheckerCategory::Linter,
            binary: "shellcheck",
            fallbacks: &[],
            extensions: &["sh", "bash", "ksh"],
            filenames: &[],
            configs: &[".shellcheckrc"],
            check_args: &["--format=json"],
            fix_args: None,
            ci_args: &["--severity=style"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Shellcheck,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "shfmt",
            ecosystem: "shell",
            category: CheckerCategory::Formatter,
            binary: "shfmt",
            fallbacks: &[],
            extensions: &["sh", "bash", "mksh"],
            filenames: &[],
            configs: &[".editorconfig"],
            check_args: &["-l"],
            fix_args: Some(&["-w"]),
            ci_args: &["-d"],
            output_format: OutputFormat::FormatterDiff,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `shfmt -w` to format shell scripts"),
        }),
        to_spec(BuiltinDef {
            id: "hadolint",
            ecosystem: "docker-config",
            category: CheckerCategory::Linter,
            binary: "hadolint",
            fallbacks: &[],
            extensions: &["dockerfile"],
            filenames: &["Dockerfile", "Containerfile"],
            configs: &[".hadolint.yaml", ".hadolint.yml"],
            check_args: &["--format", "json"],
            fix_args: None,
            ci_args: &["--failure-threshold", "warning"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Hadolint,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "markdownlint",
            ecosystem: "docker-config",
            category: CheckerCategory::Linter,
            binary: "markdownlint",
            fallbacks: &["markdownlint-cli2"],
            extensions: &["md", "markdown"],
            filenames: &[],
            configs: &[
                ".markdownlint.json",
                ".markdownlint.yaml",
                ".markdownlint.yml",
                ".markdownlint-cli2.jsonc",
            ],
            check_args: &[],
            fix_args: Some(&["--fix"]),
            ci_args: &[],
            output_format: OutputFormat::GnuLine,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `markdownlint --fix` to repair markdown style issues"),
        }),
        to_spec(BuiltinDef {
            id: "yamllint",
            ecosystem: "docker-config",
            category: CheckerCategory::Linter,
            binary: "yamllint",
            fallbacks: &[],
            extensions: &["yaml", "yml"],
            filenames: &[],
            configs: &[".yamllint", ".yamllint.yaml", ".yamllint.yml"],
            check_args: &["-f", "parsable"],
            fix_args: None,
            ci_args: &["--strict"],
            output_format: OutputFormat::GnuLine,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "actionlint",
            ecosystem: "docker-config",
            category: CheckerCategory::Linter,
            binary: "actionlint",
            fallbacks: &[],
            extensions: &[],
            filenames: &[".github/workflows"],
            configs: &[".github/actionlint.yaml"],
            check_args: &["-format", "{{json .}}"],
            fix_args: None,
            ci_args: &["-pyflakes", ""],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Actionlint,
            },
            workspace_wide: false,
            version_arg: "-version",
            fix_hint: None,
        }),
    ]
}

fn jvm_ruby_php_and_security_specs() -> Vec<CheckerSpec> {
    vec![
        to_spec(BuiltinDef {
            id: "ktlint",
            ecosystem: "kotlin-ruby-php",
            category: CheckerCategory::Formatter,
            binary: "ktlint",
            fallbacks: &[],
            extensions: &["kt", "kts"],
            filenames: &[],
            configs: &[".editorconfig"],
            check_args: &["--reporter=sarif"],
            fix_args: Some(&["--format"]),
            ci_args: &[],
            output_format: OutputFormat::Sarif,
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `ktlint --format` to auto-format Kotlin files"),
        }),
        to_spec(BuiltinDef {
            id: "detekt",
            ecosystem: "kotlin-ruby-php",
            category: CheckerCategory::StaticAnalysis,
            binary: "detekt-cli",
            fallbacks: &["detekt"],
            extensions: &["kt", "kts"],
            filenames: &[],
            configs: &["detekt.yml", "config/detekt/detekt.yml"],
            check_args: &["--report", "sarif:stdout"],
            fix_args: Some(&["--auto-correct"]),
            ci_args: &["--build-upon-default-config"],
            output_format: OutputFormat::Sarif,
            workspace_wide: true,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "rubocop",
            ecosystem: "kotlin-ruby-php",
            category: CheckerCategory::Linter,
            binary: "rubocop",
            fallbacks: &[],
            extensions: &["rb", "rake", "gemspec"],
            filenames: &["Gemfile", "Rakefile"],
            configs: &[".rubocop.yml"],
            check_args: &["--format", "json"],
            fix_args: Some(&["-A"]),
            ci_args: &["--fail-level", "warning"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Rubocop,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: Some("Run `rubocop -A` to autocorrect Ruby offenses"),
        }),
        to_spec(BuiltinDef {
            id: "phpstan",
            ecosystem: "kotlin-ruby-php",
            category: CheckerCategory::StaticAnalysis,
            binary: "phpstan",
            fallbacks: &["vendor/bin/phpstan"],
            extensions: &["php"],
            filenames: &[],
            configs: &["phpstan.neon", "phpstan.neon.dist"],
            check_args: &["analyse", "--error-format=json", "--no-progress"],
            fix_args: None,
            ci_args: &["--level=max"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Phpstan,
            },
            workspace_wide: false,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "semgrep",
            ecosystem: "security",
            category: CheckerCategory::Security,
            binary: "semgrep",
            fallbacks: &[],
            extensions: &[],
            filenames: &[],
            configs: &[".semgrep.yml", ".semgrep.yaml", ".semgrepignore"],
            check_args: &["scan", "--json", "--quiet"],
            fix_args: Some(&["scan", "--autofix"]),
            ci_args: &["--error", "--metrics=off"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Semgrep,
            },
            workspace_wide: true,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "trivy",
            ecosystem: "security",
            category: CheckerCategory::Security,
            binary: "trivy",
            fallbacks: &[],
            extensions: &[],
            filenames: &[],
            configs: &["trivy.yaml", ".trivyignore"],
            check_args: &["fs", "--format", "json", "--quiet", "."],
            fix_args: None,
            ci_args: &["--exit-code", "1", "--severity", "HIGH,CRITICAL"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Trivy,
            },
            workspace_wide: true,
            version_arg: "--version",
            fix_hint: None,
        }),
        to_spec(BuiltinDef {
            id: "gitleaks",
            ecosystem: "security",
            category: CheckerCategory::Security,
            binary: "gitleaks",
            fallbacks: &[],
            extensions: &[],
            filenames: &[],
            configs: &[".gitleaks.toml"],
            check_args: &[
                "detect",
                "--no-git",
                "--report-format",
                "json",
                "--report-path",
                "-",
            ],
            fix_args: None,
            ci_args: &["--redact"],
            output_format: OutputFormat::Json {
                dialect: JsonDialect::Gitleaks,
            },
            workspace_wide: true,
            version_arg: "version",
            fix_hint: Some("Remove the hardcoded secret and rotate the exposed credential"),
        }),
        to_spec(BuiltinDef {
            id: "sonarlint-local",
            ecosystem: "security",
            category: CheckerCategory::StaticAnalysis,
            binary: "sonarlint",
            fallbacks: &["sonar-scanner"],
            extensions: &[],
            filenames: &[],
            configs: &["sonar-project.properties", ".sonarlint"],
            check_args: &["--sarif"],
            fix_args: None,
            ci_args: &["--strict"],
            output_format: OutputFormat::Sarif,
            workspace_wide: true,
            version_arg: "--version",
            fix_hint: None,
        }),
    ]
}
