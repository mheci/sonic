//! `sonic bench [--json] [--check-budgets]` real harness micro-benchmark suite & CI budget gate.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use chrono::{Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sonic_agent::{
    DEFAULT_AUTO_SETTLE_DAYS, InboxStatus, InboxStore, LockedSkillEntry, NewInboxThread,
    NewTimelineMessage, ProviderRegistry, SkillScope, SkillsLockFile, SubAgentRoster,
    TimelineItemKind, compute_skill_dir_sha256, parse_agent_skill_md, validate_skill_dir,
    verify_lockfile,
};
use sonic_checkers::{CheckerRegistry, parse_sarif};
use sonic_lsp::ServerCatalog;
use sonic_sandbox::{AuditLog, AuditOutcome, AuditRecord, SandboxProfile, SessionSandboxState};

use crate::CliError;

/// Individual benchmark measurement compared against its performance budget.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetric {
    pub name: String,
    pub elapsed_ms: f64,
    pub budget_ms: f64,
    pub passed: bool,
    pub detail: String,
}

/// Complete JSON report emitted by `sonic bench`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub version: String,
    pub os: String,
    pub arch: String,
    pub all_passed: bool,
    pub total_ms: f64,
    pub benchmarks: Vec<BenchmarkMetric>,
}

/// Executes all 5 harness micro-benchmarks and returns structured results.
pub fn execute_benchmarks() -> Result<BenchmarkReport, CliError> {
    let suite_start = Instant::now();
    let benchmarks = vec![
        bench_cold_init(),
        bench_inbox_sqlite_1000_ops()?,
        bench_skill_parse_and_lock()?,
        bench_audit_chain_1000_entries()?,
        bench_sarif_diagnostics_parse()?,
    ];
    let all_passed = benchmarks.iter().all(|b| b.passed);
    let total_ms = suite_start.elapsed().as_secs_f64() * 1000.0;

    Ok(BenchmarkReport {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        all_passed,
        total_ms: round_ms(total_ms),
        benchmarks,
    })
}

/// Runs `sonic bench`, printing JSON or a table, and failing with non-zero exit if `--check-budgets` fails.
pub fn run_bench(json_output: bool, check_budgets: bool) -> Result<(), CliError> {
    let report = execute_benchmarks()?;
    if json_output {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("Sonic Harness Micro-Benchmarks v{}", report.version);
        println!(
            "{:<30} {:>10} {:>10} {:>8}",
            "Benchmark", "Elapsed", "Budget", "Status"
        );
        for m in &report.benchmarks {
            let status = if m.passed { "PASS" } else { "FAIL" };
            println!(
                "{:<30} {:>8.2}ms {:>8.0}ms {:>8}",
                m.name, m.elapsed_ms, m.budget_ms, status
            );
        }
        println!("\nTotal: {:.2}ms", report.total_ms);
    }

    if check_budgets && !report.all_passed {
        let failed: Vec<String> = report
            .benchmarks
            .iter()
            .filter(|b| !b.passed)
            .map(|b| format!("{} ({:.2}ms >= {:.0}ms)", b.name, b.elapsed_ms, b.budget_ms))
            .collect();
        return Err(CliError::BudgetExceeded(failed.join(", ")));
    }

    Ok(())
}

fn bench_cold_init() -> BenchmarkMetric {
    const BUDGET_MS: f64 = 250.0;
    let start = Instant::now();
    let lsp = ServerCatalog::new();
    let checkers = CheckerRegistry::with_builtins();
    let roster = SubAgentRoster::with_builtins();
    let providers = ProviderRegistry::with_defaults();
    let state = SessionSandboxState::new(
        "bench-session",
        std::env::temp_dir(),
        SandboxProfile::standard(),
    );
    let caps = state.capabilities_report();
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    BenchmarkMetric {
        name: "cold_init_ms".to_owned(),
        elapsed_ms: round_ms(elapsed_ms),
        budget_ms: BUDGET_MS,
        passed: elapsed_ms < BUDGET_MS,
        detail: format!(
            "{} LSPs, {} checkers, {} sub-agents, {} providers, profile={:?}",
            lsp.all().len(),
            checkers.len(),
            roster.len(),
            providers.list_providers().len(),
            caps.profile_kind
        ),
    }
}

fn bench_inbox_sqlite_1000_ops() -> Result<BenchmarkMetric, CliError> {
    const BUDGET_MS: f64 = 2000.0;
    let dir = temp_bench_dir("inbox");
    let start = Instant::now();

    let store = InboxStore::open(&dir)?;
    let now = Utc::now();
    let old_ts = now - Duration::days(5);
    let mut thread_ids = Vec::with_capacity(200);

    // 200 thread inserts + 400 message appends + 200 FTS5 searches + 200 status/sweep ops = 1,000 ops
    for i in 0..200usize {
        let created_at = if i % 4 == 0 { old_ts } else { now };
        let t = store.create_thread(NewInboxThread {
            project: "sonic".to_owned(),
            title: format!("Kernel optimization thread #{i}"),
            status: InboxStatus::Idle,
            model: "gemma-4-e4b".to_owned(),
            sandbox_profile: "standard".to_owned(),
            tags: vec!["perf".to_owned(), "cuda".to_owned()],
            summary: format!("Tuning warp scheduler batch {i}"),
            created_at: Some(created_at),
            ..NewInboxThread::default()
        })?;
        thread_ids.push(t.id);
    }

    for (idx, tid) in thread_ids.iter().enumerate() {
        store.append_message(
            tid,
            NewTimelineMessage {
                kind: TimelineItemKind::User,
                content: format!("Inspect latency metric sample {idx}"),
                metadata: json!({"sample": idx}),
                created_at: Some(if idx % 4 == 0 { old_ts } else { now }),
            },
        )?;
        store.append_message(
            tid,
            NewTimelineMessage {
                kind: TimelineItemKind::Assistant,
                content: format!("Verified benchmark sample {idx}"),
                metadata: json!({"ok": true}),
                created_at: Some(if idx % 4 == 0 { old_ts } else { now }),
            },
        )?;
    }

    let mut total_hits = 0usize;
    for i in 0..200usize {
        let query = if i % 2 == 0 {
            "optimization"
        } else {
            "latency"
        };
        total_hits += store.search(query, 5)?.len();
    }

    let mut settled_total = 0usize;
    for _ in 0..200usize {
        settled_total += store
            .auto_settle_sweep(DEFAULT_AUTO_SETTLE_DAYS, now)?
            .len();
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let _ = std::fs::remove_dir_all(&dir);

    Ok(BenchmarkMetric {
        name: "inbox_sqlite_1000_ops_ms".to_owned(),
        elapsed_ms: round_ms(elapsed_ms),
        budget_ms: BUDGET_MS,
        passed: elapsed_ms < BUDGET_MS,
        detail: format!(
            "200 threads + 400 messages + 200 FTS5 searches ({total_hits} hits) + 200 sweeps ({settled_total} settled)"
        ),
    })
}

fn bench_skill_parse_and_lock() -> Result<BenchmarkMetric, CliError> {
    const BUDGET_MS: f64 = 500.0;
    let dir = temp_bench_dir("skills");
    let skills_root = dir.join(".sonic").join("skills");
    let skill_dir = skills_root.join("bench-skill");
    std::fs::create_dir_all(skill_dir.join("scripts"))?;
    let raw_skill = "\
---
name: bench-skill
description: High-speed benchmark validation skill for Sonic harness lockfile verification.
license: MIT
compatibility: Sonic 0.1+
metadata:
  author: sonic
  version: \"1.0.0\"
allowed-tools: fs.read_file fs.grep_search
tags:
  - bench
  - perf
---

# Bench Skill

Validate parsing and SHA-256 lockfile verification speed.
";
    std::fs::write(skill_dir.join("SKILL.md"), raw_skill)?;
    std::fs::write(
        skill_dir.join("scripts").join("noop.sh"),
        "#!/usr/bin/env bash\necho bench\n",
    )?;

    let start = Instant::now();
    for _ in 0..100 {
        let (fm, _) = parse_agent_skill_md(raw_skill, "bench-skill")?;
        debug_assert_eq!(fm.name, "bench-skill");
    }
    let val = validate_skill_dir(&skill_dir)?;
    if !val.valid {
        return Err(CliError::Message(
            "benchmark skill unexpectedly failed validation".to_owned(),
        ));
    }
    let hash = compute_skill_dir_sha256(&skill_dir)?;
    let mut skills_map = BTreeMap::new();
    skills_map.insert(
        "bench-skill".to_owned(),
        LockedSkillEntry {
            source: "./bench-skill".to_owned(),
            source_type: "local".to_owned(),
            computed_hash: hash,
            resolved_ref: None,
            installed_at: Utc::now(),
            scope: SkillScope::Workspace,
        },
    );
    let lock = SkillsLockFile {
        version: 1,
        skills: skills_map,
    };
    let lock_path = dir.join("skills-lock.json");
    lock.save(&lock_path)?;
    let verified = verify_lockfile(&lock_path, &skills_root, true)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let _ = std::fs::remove_dir_all(&dir);

    Ok(BenchmarkMetric {
        name: "skill_parse_and_lock_ms".to_owned(),
        elapsed_ms: round_ms(elapsed_ms),
        budget_ms: BUDGET_MS,
        passed: elapsed_ms < BUDGET_MS && verified.valid,
        detail: "100 SKILL.md parses + dir validation + SHA-256 lockfile verification".to_owned(),
    })
}

fn bench_audit_chain_1000_entries() -> Result<BenchmarkMetric, CliError> {
    const BUDGET_MS: f64 = 1500.0;
    let dir = temp_bench_dir("audit");
    let audit_path = dir.join("audit.jsonl");

    let start = Instant::now();
    let log = AuditLog::open(&audit_path)?;
    for i in 0..1_000usize {
        log.append(AuditRecord::new(
            "bench-session",
            "fs.read_file",
            "standard",
            AuditOutcome::Allowed,
            format!("read workspace file #{i}"),
        ))?;
    }
    let report = log.verify_chain()?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let _ = std::fs::remove_dir_all(&dir);

    Ok(BenchmarkMetric {
        name: "audit_chain_1000_entries_ms".to_owned(),
        elapsed_ms: round_ms(elapsed_ms),
        budget_ms: BUDGET_MS,
        passed: elapsed_ms < BUDGET_MS && report.valid && report.verified_entries == 1_000,
        detail: format!(
            "{} entries appended and SHA-256 verified",
            report.verified_entries
        ),
    })
}

fn bench_sarif_diagnostics_parse() -> Result<BenchmarkMetric, CliError> {
    const BUDGET_MS: f64 = 500.0;
    let mut results = Vec::with_capacity(1_000);
    for i in 0..1_000usize {
        results.push(json!({
            "ruleId": format!("SONIC{:04}", i % 50),
            "level": if i % 5 == 0 { "error" } else { "warning" },
            "message": { "text": format!("Synthetic diagnostic finding #{i}") },
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": { "uri": format!("src/mod_{}.rs", i % 25) },
                    "region": { "startLine": (i % 400) + 1, "startColumn": 5 }
                }
            }]
        }));
    }
    let sarif_doc = json!({
        "version": "2.1.0",
        "runs": [{
            "tool": { "driver": { "name": "sonic-bench-scanner" } },
            "results": results
        }]
    })
    .to_string();

    let start = Instant::now();
    let parsed = parse_sarif("bench-sarif", &sarif_doc)?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(BenchmarkMetric {
        name: "sarif_diagnostics_parse_ms".to_owned(),
        elapsed_ms: round_ms(elapsed_ms),
        budget_ms: BUDGET_MS,
        passed: elapsed_ms < BUDGET_MS && parsed.len() == 1_000,
        detail: format!("parsed {} SARIF 2.1.0 findings", parsed.len()),
    })
}

fn temp_bench_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sonic_cli_bench_{label}_{}",
        uuid::Uuid::new_v4().simple()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn round_ms(ms: f64) -> f64 {
    (ms * 100.0).round() / 100.0
}
