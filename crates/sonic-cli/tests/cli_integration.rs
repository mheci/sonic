use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;
use sonic_sandbox::{AuditLog, AuditOutcome, AuditRecord};

fn sonic_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_sonic"))
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sonic_cli_int_{label}_{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn run_sonic(args: &[&str]) -> Output {
    Command::new(sonic_bin())
        .args(args)
        .output()
        .expect("spawn sonic binary")
}

fn parse_stdout_json(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "sonic failed: stdout={}, stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "invalid JSON stdout ({e}): {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

#[test]
fn cli_version_prints_sonic_0_1_0() {
    for flag in ["--version", "-V"] {
        let out = run_sonic(&[flag]);
        assert!(out.status.success());
        let text = String::from_utf8_lossy(&out.stdout);
        assert_eq!(text.trim(), "sonic 0.1.0");
    }
}

#[test]
fn cli_doctor_json_reports_host_lsps_and_checkers() {
    let ws = temp_dir("doctor");
    let ws_str = ws.display().to_string();
    let out = run_sonic(&["--workspace", &ws_str, "doctor", "--json"]);
    let json = parse_stdout_json(&out);

    assert_eq!(json["version"], "0.1.0");
    assert!(json["cpu_cores"].as_u64().unwrap_or(0) >= 1);
    assert!(json["lsp_total"].as_u64().unwrap_or(0) >= 20);
    assert!(json["checkers_total"].as_u64().unwrap_or(0) >= 32);
    assert!(
        json["local_runtimes"]
            .as_array()
            .is_some_and(|a| a.len() == 3)
    );

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn cli_bench_json_check_budgets_passes_all_five_benchmarks() {
    let out = run_sonic(&["bench", "--json", "--check-budgets"]);
    let json = parse_stdout_json(&out);

    assert_eq!(json["all_passed"], true);
    let benches = json["benchmarks"].as_array().expect("benchmarks array");
    assert_eq!(benches.len(), 5);
    let names: Vec<&str> = benches.iter().filter_map(|b| b["name"].as_str()).collect();
    assert_eq!(
        names,
        vec![
            "cold_init_ms",
            "inbox_sqlite_1000_ops_ms",
            "skill_parse_and_lock_ms",
            "audit_chain_1000_entries_ms",
            "sarif_diagnostics_parse_ms",
        ]
    );
    for b in benches {
        assert_eq!(b["passed"], true, "benchmark failed: {b}");
    }
}

#[test]
fn cli_skills_full_lifecycle_and_frozen_lockfile() {
    let ws = temp_dir("skills_ws");
    let home = temp_dir("skills_home");
    let src_parent = temp_dir("skills_src");
    let ws_str = ws.display().to_string();
    let home_str = home.display().to_string();
    let src_parent_str = src_parent.display().to_string();

    // `skills find` offline with `--owner`
    let find_out = run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "skills",
        "find",
        "react",
        "--owner",
        "vercel-labs",
        "--offline",
        "--json",
    ]);
    let found = parse_stdout_json(&find_out);
    assert_eq!(found.as_array().map(Vec::len), Some(1));

    // `skills init`
    let init_out = run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "skills",
        "init",
        "cli-demo",
        "--dir",
        &src_parent_str,
        "--json",
    ]);
    let init_json = parse_stdout_json(&init_out);
    let skill_src_path = init_json["path"].as_str().expect("init path");
    assert!(Path::new(skill_src_path).join("SKILL.md").is_file());

    // `skills use` (ephemeral)
    let use_out = run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "skills",
        "use",
        skill_src_path,
        "--json",
    ]);
    let use_json = parse_stdout_json(&use_out);
    assert_eq!(use_json["skill_name"], "cli-demo");

    // `skills add --copy --yes`
    let add_out = run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "skills",
        "add",
        skill_src_path,
        "--copy",
        "--yes",
        "--json",
    ]);
    let add_json = parse_stdout_json(&add_out);
    assert_eq!(add_json["installed"].as_array().map(Vec::len), Some(1));

    // `skills list --json`
    let list_out = run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "skills",
        "list",
        "--project",
        "--json",
    ]);
    let list_json = parse_stdout_json(&list_out);
    assert!(
        list_json
            .as_array()
            .is_some_and(|arr| arr.iter().any(|s| s["id"] == "cli-demo"))
    );

    // `skills install --frozen-lockfile --json`
    let inst_out = run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "skills",
        "install",
        "--frozen-lockfile",
        "--json",
    ]);
    let inst_json = parse_stdout_json(&inst_out);
    assert_eq!(inst_json["valid"], true);

    // `skills remove`
    let rm_out = run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "skills",
        "remove",
        "cli-demo",
        "--json",
    ]);
    let rm_json = parse_stdout_json(&rm_out);
    assert_eq!(rm_json["removed"], true);

    let _ = std::fs::remove_dir_all(&ws);
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&src_parent);
}

#[test]
fn cli_swarm_lsp_sandbox_and_sessions_end_to_end() {
    let ws = temp_dir("e2e");
    let ws_str = ws.display().to_string();

    // `swarm roster` & `swarm presets` & `swarm debate`
    let roster_json = parse_stdout_json(&run_sonic(&["swarm", "roster", "--json"]));
    assert_eq!(roster_json.as_array().map(Vec::len), Some(15));
    let presets_json = parse_stdout_json(&run_sonic(&["swarm", "presets", "--json"]));
    assert!(presets_json.as_array().is_some_and(|a| a.len() >= 5));
    let debate_json = parse_stdout_json(&run_sonic(&[
        "swarm",
        "debate",
        "Use WAL for inbox.db",
        "--rounds",
        "1",
        "--json",
    ]));
    assert_eq!(debate_json["rounds"].as_array().map(Vec::len), Some(1));

    // `lsp list` & `lsp outline`
    let lsp_json = parse_stdout_json(&run_sonic(&["lsp", "list", "--json"]));
    assert!(lsp_json.as_array().is_some_and(|a| a.len() >= 20));
    let sample_rs = ws.join("sample.rs");
    std::fs::write(&sample_rs, "pub struct Engine {}\npub fn run_all() {}\n").expect("write rs");
    let outline_json = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "lsp",
        "outline",
        "sample.rs",
        "--json",
    ]));
    assert!(outline_json.as_array().is_some_and(|a| a.len() >= 2));

    // `sandbox capabilities` & `sandbox audit-verify`
    let caps_json = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "sandbox",
        "capabilities",
        "--profile",
        "strict",
        "--json",
    ]));
    assert_eq!(caps_json["profile_kind"], "strict");

    let audit_path = ws.join("audit.jsonl");
    let log = AuditLog::open(&audit_path).expect("open audit");
    log.append(AuditRecord::new(
        "s1",
        "fs.read_file",
        "strict",
        AuditOutcome::Allowed,
        "ok",
    ))
    .expect("append");
    let audit_str = audit_path.display().to_string();
    let audit_json = parse_stdout_json(&run_sonic(&[
        "sandbox",
        "audit-verify",
        &audit_str,
        "--json",
    ]));
    assert_eq!(audit_json["valid"], true);

    // `sessions new`, `list`, `settle`, `unsettle`, `snooze`, `search`, `export`
    let db_path = ws.join("inbox.db");
    let db_str = db_path.display().to_string();
    let created = parse_stdout_json(&run_sonic(&[
        "--inbox-db",
        &db_str,
        "sessions",
        "new",
        "Wire sonic CLI",
        "--project",
        "sonic",
        "--json",
    ]));
    let tid = created["id"].as_str().expect("thread id").to_owned();

    let listed = parse_stdout_json(&run_sonic(&[
        "--inbox-db",
        &db_str,
        "sessions",
        "list",
        "--json",
    ]));
    assert_eq!(listed.as_array().map(Vec::len), Some(1));

    let settled = parse_stdout_json(&run_sonic(&[
        "--inbox-db",
        &db_str,
        "sessions",
        "settle",
        &tid,
        "--json",
    ]));
    assert_eq!(settled["status"], "settled");

    let unsettled = parse_stdout_json(&run_sonic(&[
        "--inbox-db",
        &db_str,
        "sessions",
        "unsettle",
        &tid,
        "--message",
        "Wake up thread",
        "--json",
    ]));
    assert_eq!(unsettled["status"], "idle");

    let search = parse_stdout_json(&run_sonic(&[
        "--inbox-db",
        &db_str,
        "sessions",
        "search",
        "Wire sonic",
        "--json",
    ]));
    assert_eq!(search.as_array().map(Vec::len), Some(1));

    let exp_out = run_sonic(&[
        "--inbox-db",
        &db_str,
        "sessions",
        "export",
        &tid,
        "--format",
        "markdown",
    ]);
    assert!(exp_out.status.success());
    assert!(String::from_utf8_lossy(&exp_out.stdout).contains("Wire sonic CLI"));

    // `run` headless turn (offline summary or live)
    let run_json = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "run",
        "Check workspace status",
        "--json",
    ]));
    assert!(run_json["mode"].as_str().is_some());

    let _ = std::fs::remove_dir_all(&ws);
}

#[test]
fn cli_config_and_projects_roundtrip() {
    let ws = temp_dir("cfg-ws");
    let home = temp_dir("cfg-home");
    let ws_str = ws.display().to_string();
    let home_str = home.display().to_string();

    let set_json = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "config",
        "set",
        "engine.kv_quant",
        "Q8_0",
        "--json",
    ]));
    assert_eq!(set_json["value"], "Q8_0");

    let show_json = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "config",
        "show",
        "--json",
    ]));
    assert_eq!(show_json["config"]["engine"]["kv_quant"], "Q8_0");

    let extra_dir = ws.join("local-cuda-app");
    let extra_str = extra_dir.display().to_string();
    let added = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "projects",
        "add",
        &extra_str,
        "--sandbox",
        "Strict",
        "--json",
    ]));
    assert_eq!(added["name"], "local-cuda-app");
    assert_eq!(added["sandbox_override"], "Strict");

    let listed = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "projects",
        "list",
        "--json",
    ]));
    assert!(
        listed
            .as_array()
            .is_some_and(|arr| arr.iter().any(|p| p["name"] == "local-cuda-app"))
    );

    let removed = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "projects",
        "remove",
        "local-cuda-app",
        "--json",
    ]));
    assert_eq!(removed["removed"], "local-cuda-app");

    let _ = std::fs::remove_dir_all(&ws);
    let _ = std::fs::remove_dir_all(&home);
}

#[test]
fn cli_unified_binary_desktop_check_plain_models_and_default_repl() {
    let ws = temp_dir("unified-ws");
    let home = temp_dir("unified-home");
    let ws_str = ws.display().to_string();
    let home_str = home.display().to_string();

    // 1. Unified `sonic desktop --check`
    let desk_json = parse_stdout_json(&run_sonic(&["desktop", "--check"]));
    assert_eq!(desk_json["status"], "ok");

    // 2. Plain-English `sonic models` lifecycle: find -> install -> load -> swap -> memory -> unload -> remove
    let found = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "models",
        "find",
        "llama",
        "--json",
    ]));
    assert!(found.as_array().is_some_and(|a| !a.is_empty()));

    let installed = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "models",
        "install",
        "llama-3.3-8b-q4k",
        "--json",
    ]));
    assert_eq!(installed["installed"], "llama-3.3-8b-q4k");

    let loaded = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "models",
        "load",
        "llama-3.3-8b-q4k",
        "--json",
    ]));
    assert_eq!(loaded["loaded"], "llama-3.3-8b-q4k");

    let swapped = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "models",
        "swap",
        "gemma-4-e4b-q4k",
        "--json",
    ]));
    assert_eq!(swapped["loaded"], "gemma-4-e4b-q4k");

    let mem = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "models",
        "memory",
        "smart",
        "--json",
    ]));
    assert_eq!(mem["gpu_offload"], "RamGpu");
    assert_eq!(mem["engine_tier"], "gpu_ram");

    // Verify all 4 explicit offload tiers via CLI
    for (cli_arg, expected_cfg, expected_tier) in [
        ("cuda-only", "CudaOnly", "gpu_only"),
        ("ram-gpu", "RamGpu", "gpu_ram"),
        ("gpu-nvme", "GpuNvme", "gpu_nvme"),
        ("gpu-ram-nvme", "GpuRamNvme", "gpu_ram_nvme"),
    ] {
        let tier_json = parse_stdout_json(&run_sonic(&[
            "--workspace",
            &ws_str,
            "--home",
            &home_str,
            "models",
            "memory",
            cli_arg,
            "--json",
        ]));
        assert_eq!(tier_json["gpu_offload"], expected_cfg);
        assert_eq!(tier_json["engine_tier"], expected_tier);
    }

    // Verify thinking defaults to OFF and respects --thinking / --no-thinking
    let run_default = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "run",
        "Ping",
        "--json",
    ]));
    assert_eq!(run_default["enable_thinking"], false);

    let run_think_on = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "run",
        "Ping",
        "--thinking",
        "--json",
    ]));
    assert_eq!(run_think_on["enable_thinking"], true);

    let run_think_off = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "run",
        "Ping",
        "--no-thinking",
        "--json",
    ]));
    assert_eq!(run_think_off["enable_thinking"], false);

    let unloaded = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "models",
        "unload",
        "--json",
    ]));
    assert!(unloaded["loaded"].is_null());

    // 3. Plain-English `sonic settings set`
    let fast_off = parse_stdout_json(&run_sonic(&[
        "--workspace",
        &ws_str,
        "--home",
        &home_str,
        "settings",
        "set",
        "fast-mode",
        "off",
        "--json",
    ]));
    assert_eq!(fast_off["updated"], "fast-mode");

    // 4. Plain-English `sonic benchmark --json`
    let bench_json = parse_stdout_json(&run_sonic(&["benchmark", "--json"]));
    assert!(bench_json["benchmarks"].as_array().is_some());

    // 5. Default bare `sonic` runs interactive CLI engine cleanly on piped input
    let mut child = Command::new(sonic_bin())
        .args(["--workspace", &ws_str, "--home", &home_str])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .expect("spawn default sonic CLI engine");
    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().expect("stdin");
        writeln!(stdin, "/help").expect("write /help");
        writeln!(stdin, "/exit").expect("write /exit");
    }
    let out = child.wait_with_output().expect("wait default sonic");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Local CLI Engine"));
    assert!(stdout.contains("/swap <name>"));

    let _ = std::fs::remove_dir_all(&ws);
    let _ = std::fs::remove_dir_all(&home);
}
