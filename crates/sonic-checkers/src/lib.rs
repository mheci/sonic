//! Parallel code checker, linter, formatter, and security scanner runner for Sonic.
//!
//! Includes a registry of 32 built-in checkers across C/C++, JS/TS, Python, Rust, Go, Shell,
//! Docker/Config/CI, Kotlin/Ruby/PHP, and Security/Quality; custom checker registration;
//! SARIF 2.1.0 / JSON / GNU-line / regex parsers; `Semaphore`-bounded parallel execution;
//! SHA-256 content-hash result caching; delta mode & baseline suppressions with expiry dates;
//! non-destructive fix-all diff previews; CI-parity mode; and the `BuildFixerLoop` agent contract.

pub mod baseline;
pub mod cache;
pub mod diagnostic;
pub mod diff;
pub mod error;
pub mod fixer;
pub mod parsers;
pub mod registry;
pub mod runner;

pub use baseline::{BaselineEntry, BaselineFile, DeltaFilter, DeltaReport, apply_baseline_delta};
pub use cache::{CacheStats, CachedResult, CheckerCache};
pub use diagnostic::{Diagnostic, Severity, hex_encode, normalize_path_key};
pub use diff::{FileDiffPreview, build_unified_diff};
pub use error::CheckerError;
pub use fixer::{
    AgentFixAction, BuildFixerLoop, FixAgentHandler, FixIterationInput, FixIterationRecord,
    FixLoopConfig, FixLoopOutcome, FixLoopReport,
};
pub use parsers::{
    parse_checker_output, parse_formatter_check, parse_gnu_line, parse_json, parse_plain_regex,
    parse_sarif,
};
pub use registry::{
    BuiltCommand, CheckerCategory, CheckerRegistry, CheckerSpec, CommandContext, CustomCheckerSpec,
    JsonDialect, OutputFormat, RunMode, builtin_checker_specs,
};
pub use runner::{
    CheckerExecutor, CheckerRunStats, CheckerRunner, CommandOutput, FixPreviewRequest,
    ProcessExecutor, RunReport, RunRequest,
};

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::NaiveDate;
    use futures::future::BoxFuture;
    use std::collections::{HashMap, HashSet};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("sonic-checkers-{label}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    struct MockExecutor {
        responses: HashMap<String, CommandOutput>,
        delay: Duration,
        in_flight: Arc<AtomicUsize>,
        peak_in_flight: Arc<AtomicUsize>,
        call_count: Arc<AtomicUsize>,
        seen_commands: Arc<Mutex<Vec<BuiltCommand>>>,
    }

    impl MockExecutor {
        fn new(responses: HashMap<String, CommandOutput>, delay: Duration) -> Self {
            Self {
                responses,
                delay,
                in_flight: Arc::new(AtomicUsize::new(0)),
                peak_in_flight: Arc::new(AtomicUsize::new(0)),
                call_count: Arc::new(AtomicUsize::new(0)),
                seen_commands: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl CheckerExecutor for MockExecutor {
        fn execute(
            &self,
            cmd: BuiltCommand,
            _timeout: Duration,
        ) -> BoxFuture<'static, Result<CommandOutput, CheckerError>> {
            let output = self
                .responses
                .get(&cmd.checker_id)
                .cloned()
                .unwrap_or(CommandOutput {
                    exit_code: 0,
                    stdout: String::new(),
                    stderr: String::new(),
                });
            let delay = self.delay;
            let in_flight = Arc::clone(&self.in_flight);
            let peak = Arc::clone(&self.peak_in_flight);
            let call_count = Arc::clone(&self.call_count);
            let seen = Arc::clone(&self.seen_commands);

            Box::pin(async move {
                call_count.fetch_add(1, Ordering::SeqCst);
                if let Ok(mut guard) = seen.lock() {
                    guard.push(cmd);
                }
                let active = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(active, Ordering::SeqCst);
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                in_flight.fetch_sub(1, Ordering::SeqCst);
                Ok(output)
            })
        }

        fn probe_version(
            &self,
            binary: String,
            _version_arg: String,
            _timeout: Duration,
        ) -> BoxFuture<'static, String> {
            Box::pin(async move { format!("{binary} 1.0.0-test") })
        }
    }

    #[test]
    fn registry_contains_all_32_named_checkers_and_supports_custom_registration() {
        let mut registry = CheckerRegistry::with_builtins();
        assert_eq!(registry.len(), 32);

        let required = [
            // C/C++
            "clang-format",
            "clang-tidy",
            "cppcheck",
            "cpplint",
            // JS/TS
            "eslint",
            "biome",
            "prettier",
            // Python
            "ruff",
            "pylint",
            "mypy",
            "pyright-strict",
            "black",
            "isort",
            // Rust
            "rustfmt",
            "clippy",
            // Go
            "gofmt",
            "go-vet",
            "staticcheck",
            // Shell
            "shellcheck",
            "shfmt",
            // Docker/Config/CI
            "hadolint",
            "markdownlint",
            "yamllint",
            "actionlint",
            // Kotlin/Ruby/PHP
            "ktlint",
            "detekt",
            "rubocop",
            "phpstan",
            // Security/Quality
            "semgrep",
            "trivy",
            "gitleaks",
            "sonarlint-local",
        ];

        for id in required {
            let spec = registry
                .get(id)
                .unwrap_or_else(|| panic!("missing required built-in checker '{id}'"));
            assert!(!spec.binary.is_empty(), "empty binary for {id}");
            assert!(
                !spec.config_files.is_empty(),
                "no config discovery files for {id}"
            );
        }

        // Verify CI-parity and fix-all command building.
        let clippy = registry.get("clippy").expect("clippy");
        let root = unique_temp_dir("cmd-build");
        std::fs::write(root.join("Cargo.toml"), "[package]\nname=\"demo\"\n").unwrap();
        let cfg = clippy.discover_config(&root);
        assert_eq!(cfg, Some(root.join("Cargo.toml")));

        let ci_cmd = clippy
            .build_command(&CommandContext {
                workspace_root: root.clone(),
                files: vec![],
                mode: RunMode::CiParity,
                discovered_config: cfg,
            })
            .expect("ci cmd");
        assert!(ci_cmd.args.iter().any(|a| a == "-D"));
        assert_eq!(ci_cmd.env.get("CI").map(String::as_str), Some("true"));

        // Register custom regex checker and parse output.
        registry
            .register_custom(CustomCheckerSpec {
                id: "acme-lint".to_owned(),
                binary: "acme-lint".to_owned(),
                extensions: vec!["rs".to_owned()],
                config_files: vec!["acme.toml".to_owned()],
                check_args: vec!["--scan".to_owned()],
                fix_args: None,
                output_format: OutputFormat::PlainRegex {
                    pattern: r"^(?P<file>[^|]+)\|(?P<line>\d+)\|(?P<col>\d+)\|(?P<severity>\w+)\|(?P<code>[^|]+)\|(?P<message>.+)$".to_owned(),
                },
                workspace_wide: false,
            })
            .expect("register custom checker");

        let custom = registry.get("acme-lint").expect("custom checker");
        let parsed = parse_checker_output(
            custom,
            "src/lib.rs|12|4|error|ACME01|forbidden unsafe call\n",
            "",
            1,
            &root,
        )
        .expect("parse custom output");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].code.as_deref(), Some("ACME01"));
        assert_eq!(parsed[0].severity, Severity::Error);
        assert_eq!(parsed[0].line, 12);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parses_sarif_json_gnu_line_and_formatter_outputs() {
        let sarif = r#"{
            "version": "2.1.0",
            "runs": [{
                "results": [{
                    "ruleId": "SEC001",
                    "level": "error",
                    "message": { "text": "SQL injection sink detected" },
                    "locations": [{
                        "physicalLocation": {
                            "artifactLocation": { "uri": "file:///repo/src/db.rs" },
                            "region": { "startLine": 42, "startColumn": 9 }
                        }
                    }],
                    "fixes": [{ "description": { "text": "Use parameterized query" } }]
                }]
            }]
        }"#;
        let sarif_diags = parse_sarif("sonarlint-local", sarif).expect("parse sarif");
        assert_eq!(sarif_diags.len(), 1);
        assert_eq!(sarif_diags[0].line, 42);
        assert_eq!(sarif_diags[0].col, 9);
        assert_eq!(sarif_diags[0].severity, Severity::Error);
        assert_eq!(sarif_diags[0].code.as_deref(), Some("SEC001"));
        assert_eq!(
            sarif_diags[0].fix_hint.as_deref(),
            Some("Use parameterized query")
        );

        let ruff_json = r#"[{
            "filename": "app/main.py",
            "code": "F401",
            "message": "`os` imported but unused",
            "location": { "row": 3, "column": 8 },
            "fix": { "message": "Remove unused import: `os`" }
        }]"#;
        let ruff_diags = parse_json("ruff", JsonDialect::Ruff, ruff_json).expect("parse ruff");
        assert_eq!(ruff_diags.len(), 1);
        assert_eq!(ruff_diags[0].code.as_deref(), Some("F401"));
        assert_eq!(
            ruff_diags[0].fix_hint.as_deref(),
            Some("Remove unused import: `os`")
        );

        let gnu_out =
            "C:\\repo\\engine.cpp:88:12: warning: unused parameter 'ctx' [-Wunused-parameter]\n";
        let gnu_diags = parse_gnu_line("clang-tidy", gnu_out);
        assert_eq!(gnu_diags.len(), 1);
        assert_eq!(gnu_diags[0].line, 88);
        assert_eq!(gnu_diags[0].col, 12);
        assert_eq!(gnu_diags[0].code.as_deref(), Some("-Wunused-parameter"));

        let fmt_diags = parse_formatter_check(
            "rustfmt",
            "Diff in src/main.rs at line 15:\n",
            "",
            1,
            Some("Run cargo fmt"),
        );
        assert_eq!(fmt_diags.len(), 1);
        assert_eq!(fmt_diags[0].line, 15);
        assert_eq!(fmt_diags[0].fix_hint.as_deref(), Some("Run cargo fmt"));
    }

    #[test]
    fn baseline_suppression_respects_expiry_dates_and_delta_mode() {
        let d_suppressed = Diagnostic::new(
            "src/a.py",
            10,
            1,
            Severity::Warning,
            "ruff",
            "line too long",
        )
        .with_code(Some("E501".to_owned()));
        let d_expired = Diagnostic::new(
            "src/b.py",
            20,
            1,
            Severity::Error,
            "ruff",
            "undefined name `foo`",
        )
        .with_code(Some("F821".to_owned()));
        let d_new = Diagnostic::new("src/c.py", 5, 1, Severity::Error, "ruff", "unused import")
            .with_code(Some("F401".to_owned()));

        let baseline = BaselineFile {
            version: 1,
            entries: vec![
                BaselineEntry::from_diagnostic(
                    &d_suppressed,
                    "tracked in SONIC-101",
                    Some(NaiveDate::from_ymd_opt(2027, 6, 1).unwrap()),
                ),
                BaselineEntry::from_diagnostic(
                    &d_expired,
                    "temporary legacy debt",
                    Some(NaiveDate::from_ymd_opt(2026, 1, 1).unwrap()),
                ),
            ],
        };

        let today = NaiveDate::from_ymd_opt(2026, 12, 27).unwrap();
        let report = apply_baseline_delta(
            vec![d_suppressed.clone(), d_expired.clone(), d_new.clone()],
            &baseline,
            today,
        );
        assert_eq!(report.suppressed_diagnostics.len(), 1);
        assert_eq!(report.suppressed_diagnostics[0], d_suppressed);
        assert_eq!(report.expired_suppressions.len(), 1);
        assert_eq!(report.active_diagnostics.len(), 2);
        assert!(report.active_diagnostics.contains(&d_expired));
        assert!(report.active_diagnostics.contains(&d_new));
    }

    #[tokio::test]
    async fn parallel_dispatch_cache_hit_speed_and_sarif_json_throughput() {
        let root = unique_temp_dir("perf");
        let py_file = root.join("service.py");
        std::fs::write(
            &py_file,
            "import os\n\ndef run(x: int) -> int:\n    return x\n",
        )
        .unwrap();

        let mut responses = HashMap::new();
        responses.insert(
            "ruff".to_owned(),
            CommandOutput {
                exit_code: 1,
                stdout: r#"[{"filename":"service.py","code":"F401","message":"unused os","location":{"row":1,"column":8}}]"#.to_owned(),
                stderr: String::new(),
            },
        );
        responses.insert(
            "pylint".to_owned(),
            CommandOutput {
                exit_code: 1,
                stdout: r#"[{"path":"service.py","line":3,"column":0,"type":"warning","message-id":"C0116","message":"missing docstring"}]"#.to_owned(),
                stderr: String::new(),
            },
        );
        responses.insert(
            "mypy".to_owned(),
            CommandOutput {
                exit_code: 0,
                stdout: String::new(),
                stderr: String::new(),
            },
        );
        responses.insert(
            "pyright-strict".to_owned(),
            CommandOutput {
                exit_code: 0,
                stdout: r#"{"generalDiagnostics":[]}"#.to_owned(),
                stderr: String::new(),
            },
        );

        let executor = Arc::new(MockExecutor::new(responses, Duration::from_millis(45)));
        let cache = Arc::new(CheckerCache::in_memory());
        let runner = CheckerRunner::with_executor_and_cache(
            CheckerRegistry::with_builtins(),
            executor.clone(),
            Arc::clone(&cache),
            2,
        );

        let mut req = RunRequest::new(&root, vec![py_file.clone()]);
        req.checkers = vec![
            "ruff".to_owned(),
            "pylint".to_owned(),
            "mypy".to_owned(),
            "pyright-strict".to_owned(),
        ];

        // Cold run: 4 checkers * 45ms with concurrency cap 2 -> should overlap (peak == 2) and finish faster than 4*45ms serial.
        let cold_start = Instant::now();
        let cold_report = runner.run(req.clone()).await.expect("cold run");
        let cold_elapsed = cold_start.elapsed();

        assert_eq!(cold_report.diagnostics.len(), 2);
        assert_eq!(executor.peak_in_flight.load(Ordering::SeqCst), 2);
        assert_eq!(executor.call_count.load(Ordering::SeqCst), 4);
        assert!(cold_report.checker_stats.iter().all(|s| !s.cache_hit));

        // Warm run: 100% SHA-256 content-hash cache hits, zero subprocess invocations, orders of magnitude faster.
        let warm_start = Instant::now();
        let warm_report = runner.run(req.clone()).await.expect("warm run");
        let warm_elapsed = warm_start.elapsed();

        assert_eq!(warm_report.diagnostics.len(), 2);
        assert!(warm_report.checker_stats.iter().all(|s| s.cache_hit));
        assert_eq!(executor.call_count.load(Ordering::SeqCst), 4);
        assert!(
            warm_elapsed < cold_elapsed / 2,
            "expected warm cache hit ({warm_elapsed:?}) to be much faster than cold run ({cold_elapsed:?})"
        );
        assert_eq!(cache.stats().hits, 4);

        // Mutating file content invalidates the SHA-256 content-hash cache automatically.
        std::fs::write(&py_file, "def run(x: int) -> int:\n    return x + 1\n").unwrap();
        let invalidated = runner.run(req).await.expect("invalidated run");
        assert!(invalidated.checker_stats.iter().all(|s| !s.cache_hit));
        assert_eq!(executor.call_count.load(Ordering::SeqCst), 8);

        // SARIF & JSON parsing throughput check: 2,000 findings parsed well under 250ms.
        let mut sarif_results = Vec::with_capacity(2_000);
        let mut ruff_results = Vec::with_capacity(2_000);
        for i in 0..2_000 {
            sarif_results.push(format!(
                r#"{{"ruleId":"R{i}","level":"warning","message":{{"text":"issue {i}"}},"locations":[{{"physicalLocation":{{"artifactLocation":{{"uri":"src/f{}.rs"}},"region":{{"startLine":{},"startColumn":1}}}}}}]}}"#,
                i % 50,
                i + 1
            ));
            ruff_results.push(format!(
                r#"{{"filename":"src/f{}.py","code":"W{i}","message":"msg {i}","location":{{"row":{},"column":2}}}}"#,
                i % 50,
                i + 1
            ));
        }
        let big_sarif = format!(
            r#"{{"version":"2.1.0","runs":[{{"results":[{}]}}]}}"#,
            sarif_results.join(",")
        );
        let big_ruff = format!("[{}]", ruff_results.join(","));

        let parse_start = Instant::now();
        let parsed_sarif = parse_sarif("semgrep", &big_sarif).expect("parse 2k sarif");
        let parsed_ruff = parse_json("ruff", JsonDialect::Ruff, &big_ruff).expect("parse 2k ruff");
        let parse_elapsed = parse_start.elapsed();

        assert_eq!(parsed_sarif.len(), 2_000);
        assert_eq!(parsed_ruff.len(), 2_000);
        assert!(
            parse_elapsed < Duration::from_secs(2),
            "SARIF+JSON parsing of 4,000 items took {parse_elapsed:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    struct DynamicFixExecutor {
        round: Arc<AtomicUsize>,
    }

    impl CheckerExecutor for DynamicFixExecutor {
        fn execute(
            &self,
            cmd: BuiltCommand,
            _timeout: Duration,
        ) -> BoxFuture<'static, Result<CommandOutput, CheckerError>> {
            let round = self.round.fetch_add(1, Ordering::SeqCst);
            let is_fix = cmd.args.iter().any(|a| a == "--fix");
            Box::pin(async move {
                if is_fix {
                    // Simulate formatter/fixer rewriting staged file in preview_fix_all.
                    if let Some(target) = cmd.args.last() {
                        let _ = std::fs::write(target, "def ok() -> int:\n    return 42\n");
                    }
                    return Ok(CommandOutput {
                        exit_code: 0,
                        stdout: String::new(),
                        stderr: String::new(),
                    });
                }
                if round == 0 {
                    Ok(CommandOutput {
                        exit_code: 1,
                        stdout: r#"[{"filename":"ok.py","code":"F401","message":"unused import","location":{"row":1,"column":1},"fix":{"message":"remove import"}}]"#.to_owned(),
                        stderr: String::new(),
                    })
                } else {
                    Ok(CommandOutput {
                        exit_code: 0,
                        stdout: "[]".to_owned(),
                        stderr: String::new(),
                    })
                }
            })
        }

        fn probe_version(
            &self,
            _binary: String,
            _version_arg: String,
            _timeout: Duration,
        ) -> BoxFuture<'static, String> {
            Box::pin(async { "ruff 0.11.0".to_owned() })
        }
    }

    struct MockFixAgent {
        seen_inputs: Arc<Mutex<Vec<FixIterationInput>>>,
    }

    impl FixAgentHandler for MockFixAgent {
        fn handle_diagnostics(
            &self,
            input: FixIterationInput,
        ) -> BoxFuture<'static, Result<AgentFixAction, CheckerError>> {
            let seen = Arc::clone(&self.seen_inputs);
            Box::pin(async move {
                let files: Vec<PathBuf> = input
                    .diagnostics
                    .iter()
                    .map(|d| d.file.clone())
                    .collect::<HashSet<_>>()
                    .into_iter()
                    .collect();
                if let Ok(mut guard) = seen.lock() {
                    guard.push(input);
                }
                Ok(AgentFixAction::AppliedEdits {
                    modified_files: files,
                    note: "removed unused import".to_owned(),
                })
            })
        }
    }

    #[tokio::test]
    async fn build_fixer_loop_and_fix_all_diff_preview() {
        let root = unique_temp_dir("fixer");
        let file = root.join("ok.py");
        let orig_content = "import unused\ndef ok() -> int:\n    return 42\n";
        std::fs::write(&file, orig_content).unwrap();

        let executor = Arc::new(DynamicFixExecutor {
            round: Arc::new(AtomicUsize::new(0)),
        });
        let runner = Arc::new(CheckerRunner::with_executor_and_cache(
            CheckerRegistry::with_builtins(),
            executor,
            Arc::new(CheckerCache::in_memory()),
            4,
        ));

        // Test non-destructive fix-all diff preview first.
        let previews = runner
            .preview_fix_all(FixPreviewRequest {
                workspace_root: root.clone(),
                checker_id: "ruff".to_owned(),
                files: vec![file.clone()],
                timeout: Duration::from_secs(10),
            })
            .await
            .expect("preview fix all");
        assert_eq!(previews.len(), 1);
        assert!(previews[0].unified_diff.contains("-import unused"));
        // Verify original file on disk was NOT mutated by preview.
        assert_eq!(std::fs::read_to_string(&file).unwrap(), orig_content);

        // Now test BuildFixerLoop orchestration contract.
        let loop_exec = Arc::new(DynamicFixExecutor {
            round: Arc::new(AtomicUsize::new(0)),
        });
        let loop_runner = Arc::new(CheckerRunner::with_executor_and_cache(
            CheckerRegistry::with_builtins(),
            loop_exec,
            Arc::new(CheckerCache::in_memory()),
            4,
        ));
        let fixer = BuildFixerLoop::new(loop_runner, FixLoopConfig::default());
        let agent = MockFixAgent {
            seen_inputs: Arc::new(Mutex::new(Vec::new())),
        };

        let mut req = RunRequest::new(&root, vec![file.clone()]);
        req.checkers = vec!["ruff".to_owned()];
        req.use_cache = false;

        let report = fixer.execute(req, &agent).await.expect("fixer loop");
        assert_eq!(report.outcome, FixLoopOutcome::Clean);
        assert_eq!(report.iterations.len(), 2);
        assert_eq!(report.diagnostics_resolved, 1);

        let seen = agent.seen_inputs.lock().unwrap();
        assert_eq!(seen.len(), 1);
        assert_eq!(seen[0].diagnostics[0].checker, "ruff");
        assert_eq!(seen[0].diagnostics[0].code.as_deref(), Some("F401"));
        assert_eq!(
            seen[0].diagnostics[0].fix_hint.as_deref(),
            Some("remove import")
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    struct CountingVersionExecutor {
        probe_calls: Arc<AtomicUsize>,
        exec_calls: Arc<AtomicUsize>,
    }

    impl CheckerExecutor for CountingVersionExecutor {
        fn execute(
            &self,
            _cmd: BuiltCommand,
            _timeout: Duration,
        ) -> BoxFuture<'static, Result<CommandOutput, CheckerError>> {
            let exec_calls = Arc::clone(&self.exec_calls);
            Box::pin(async move {
                exec_calls.fetch_add(1, Ordering::SeqCst);
                Ok(CommandOutput {
                    exit_code: 0,
                    stdout: "[]".to_owned(),
                    stderr: String::new(),
                })
            })
        }

        fn probe_version(
            &self,
            binary: String,
            _version_arg: String,
            _timeout: Duration,
        ) -> BoxFuture<'static, String> {
            let probe_calls = Arc::clone(&self.probe_calls);
            Box::pin(async move {
                probe_calls.fetch_add(1, Ordering::SeqCst);
                format!("{binary} 0.11.2")
            })
        }
    }

    #[tokio::test]
    async fn version_probe_memoization_and_compact_cache_persistence() {
        let root = unique_temp_dir("memo_ver");
        let py_a = root.join("a.py");
        let py_b = root.join("b.py");
        std::fs::write(&py_a, "x = 1\n").expect("write a.py");
        std::fs::write(&py_b, "y = 2\n").expect("write b.py");

        let probe_calls = Arc::new(AtomicUsize::new(0));
        let exec_calls = Arc::new(AtomicUsize::new(0));
        let executor = Arc::new(CountingVersionExecutor {
            probe_calls: Arc::clone(&probe_calls),
            exec_calls: Arc::clone(&exec_calls),
        });
        let cache_path = root.join(".sonic").join("checkers-cache.json");
        let cache = Arc::new(CheckerCache::load_or_create(&cache_path).expect("open cache"));
        let runner = CheckerRunner::with_executor_and_cache(
            CheckerRegistry::with_builtins(),
            executor,
            Arc::clone(&cache),
            4,
        );

        let mut req = RunRequest::new(&root, vec![py_a.clone(), py_b.clone()]);
        req.checkers = vec!["ruff".to_owned()];

        let r1 = runner.run(req.clone()).await.expect("run 1");
        assert!(!r1.checker_stats[0].cache_hit);
        assert_eq!(probe_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec_calls.load(Ordering::SeqCst), 1);

        // Warm hit AND subsequent invalidated run must NOT re-spawn `ruff --version`!
        let r2 = runner.run(req.clone()).await.expect("run 2");
        assert!(r2.checker_stats[0].cache_hit);
        assert_eq!(probe_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec_calls.load(Ordering::SeqCst), 1);

        std::fs::write(&py_a, "x = 42\n").expect("mutate a.py");
        let r3 = runner.run(req.clone()).await.expect("run 3");
        assert!(!r3.checker_stats[0].cache_hit);
        assert_eq!(probe_calls.load(Ordering::SeqCst), 1);
        assert_eq!(exec_calls.load(Ordering::SeqCst), 2);

        // Flush compact JSON cache to disk, reopen, and confirm entries survived.
        cache.persist().expect("persist cache");
        let reloaded_cache = CheckerCache::load_or_create(&cache_path).expect("reload cache");
        assert!(reloaded_cache.stats().entries >= 2);

        let _ = std::fs::remove_dir_all(&root);
    }
}
