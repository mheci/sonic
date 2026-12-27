//! Wave 2 integration tests for `sonic-agentd`:
//! - `--version`, `-V`, and `--help` CLI flags on the compiled `sonic-agentd` binary.
//! - End-to-end HTTP tests over `spawn_ephemeral_server` for all new harness routes:
//!   Inbox Thread Store, Skills.sh & Lockfile, Sub-Agent Swarm, Managed LSP,
//!   Code Checkers, Per-Session Sandbox & Audit, and Multi-Provider Router.

use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use reqwest::StatusCode;
use serde_json::{Value, json};
use sonic_agentd::{
    CatalogEndpoints, DaemonConfig, DaemonState, HardwareProfile, spawn_ephemeral_server,
};
use sonic_sandbox::ApprovalMode;

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sonic_agentd_wave2_{label}_{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn binary_handles_version_and_help_flags_and_exits_zero() {
    let bin = env!("CARGO_BIN_EXE_sonic-agentd");

    for flag in ["--version", "-V"] {
        let out = Command::new(bin)
            .arg(flag)
            .output()
            .expect("invoke sonic-agentd --version");
        assert!(out.status.success(), "expected exit 0 for {flag}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(
            stdout.trim(),
            format!("sonic-agentd {}", env!("CARGO_PKG_VERSION"))
        );
    }

    let help = Command::new(bin)
        .arg("--help")
        .output()
        .expect("invoke sonic-agentd --help");
    assert!(help.status.success(), "expected exit 0 for --help");
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("USAGE:"));
    assert!(help_out.contains("--version"));
}

#[tokio::test]
async fn wave2_harness_endpoints_work_end_to_end() {
    let ws = temp_dir("ws");
    let data_dir = temp_dir("data");

    // Seed a workspace Rust file for LSP outline & a local skill directory for trust preview
    std::fs::create_dir_all(ws.join("src")).expect("mkdir src");
    std::fs::write(
        ws.join("src/sample.rs"),
        "pub struct Widget {\n    pub id: u32,\n}\n\npub fn build_widget(id: u32) -> Widget {\n    Widget { id }\n}\n",
    )
    .expect("write sample.rs");

    let skill_dir = ws.join("local-skill-src").join("demo-skill");
    std::fs::create_dir_all(&skill_dir).expect("mkdir demo-skill");
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: demo-skill\ndescription: Demo local skill for daemon trust check\n---\n# Demo Skill\nRun safe checks.\n",
    )
    .expect("write SKILL.md");

    let config = DaemonConfig {
        workspace_root: ws.clone(),
        data_dir: data_dir.clone(),
        local_model_dirs: Vec::new(),
        catalog_endpoints: CatalogEndpoints::default(),
        hardware: HardwareProfile::default(),
        enable_hot_reload: false,
        enable_cron_loop: false,
        default_approval_mode: ApprovalMode::FullAuto,
    };

    let state = DaemonState::initialize(config).expect("initialize daemon state");
    let (addr, server_handle) = spawn_ephemeral_server(Arc::clone(&state))
        .await
        .expect("spawn ephemeral server");
    let base = format!("http://{addr}");
    let http = reqwest::Client::new();

    // 1. Inbox Thread Store endpoints
    let created_thread: Value = http
        .post(format!("{base}/api/inbox/threads"))
        .json(&json!({
            "project": "sonic",
            "title": "Fix WinUI Mica backdrop",
            "tags": ["ui", "winui"],
            "summary": "Investigate Mica backdrop refresh"
        }))
        .send()
        .await
        .expect("create thread")
        .json()
        .await
        .expect("thread json");
    let thread_id = created_thread["id"].as_str().expect("thread id").to_owned();
    assert_eq!(created_thread["status"], "idle");

    let listed_threads: Value = http
        .get(format!(
            "{base}/api/inbox/threads?filter=active&sort=recent"
        ))
        .send()
        .await
        .expect("list threads")
        .json()
        .await
        .expect("list threads json");
    assert_eq!(listed_threads["count"], 1);

    let settled: Value = http
        .post(format!("{base}/api/inbox/threads/{thread_id}/settle"))
        .send()
        .await
        .expect("settle thread")
        .json()
        .await
        .expect("settle json");
    assert_eq!(settled["status"], "settled");

    let unsettled: Value = http
        .post(format!("{base}/api/inbox/threads/{thread_id}/unsettle"))
        .send()
        .await
        .expect("unsettle thread")
        .json()
        .await
        .expect("unsettle json");
    assert_eq!(unsettled["status"], "idle");

    let snoozed: Value = http
        .post(format!("{base}/api/inbox/threads/{thread_id}/snooze"))
        .json(&json!({ "preset": "one_hour" }))
        .send()
        .await
        .expect("snooze thread")
        .json()
        .await
        .expect("snooze json");
    assert!(snoozed["snoozed_until"].as_str().is_some());

    let auto_settle: Value = http
        .post(format!("{base}/api/inbox/auto-settle"))
        .json(&json!({ "inactive_days": 3 }))
        .send()
        .await
        .expect("auto settle")
        .json()
        .await
        .expect("auto settle json");
    assert!(auto_settle["settled_ids"].is_array());

    let search: Value = http
        .get(format!("{base}/api/inbox/search?q=Mica"))
        .send()
        .await
        .expect("search inbox")
        .json()
        .await
        .expect("search json");
    assert!(search["count"].as_u64().unwrap_or(0) >= 1);

    // 2. Skills.sh & Lockfile endpoints
    let found_skills: Value = http
        .get(format!("{base}/api/skills/find?q=rust"))
        .send()
        .await
        .expect("skills find")
        .json()
        .await
        .expect("skills find json");
    assert!(found_skills["results"].is_array());

    let trust_resp: Value = http
        .post(format!("{base}/api/skills/trust"))
        .json(&json!({ "source": skill_dir.to_string_lossy() }))
        .send()
        .await
        .expect("skills trust")
        .json()
        .await
        .expect("skills trust json");
    assert_eq!(trust_resp["count"], 1);
    assert_eq!(trust_resp["reports"][0]["skill_name"], "demo-skill");

    let lock_verify: Value = http
        .get(format!("{base}/api/skills/lock/verify"))
        .send()
        .await
        .expect("skills lock verify")
        .json()
        .await
        .expect("skills lock verify json");
    assert_eq!(lock_verify["report"]["valid"], true);

    let interop: Value = http
        .get(format!("{base}/api/skills/interop"))
        .send()
        .await
        .expect("skills interop")
        .json()
        .await
        .expect("skills interop json");
    assert!(interop["count"].as_u64().unwrap_or(0) >= 6);

    // 3. Sub-Agent Swarm endpoints
    let roster: Value = http
        .get(format!("{base}/api/swarm/roster"))
        .send()
        .await
        .expect("swarm roster")
        .json()
        .await
        .expect("roster json");
    assert_eq!(roster["count"], 15);

    let presets: Value = http
        .get(format!("{base}/api/swarm/presets"))
        .send()
        .await
        .expect("swarm presets")
        .json()
        .await
        .expect("presets json");
    assert!(presets["count"].as_u64().unwrap_or(0) >= 3);

    // 4. Managed LSP endpoints
    let lsp_servers: Value = http
        .get(format!("{base}/api/lsp/servers"))
        .send()
        .await
        .expect("lsp servers")
        .json()
        .await
        .expect("lsp servers json");
    assert!(lsp_servers["count"].as_u64().unwrap_or(0) >= 20);

    let outline: Value = http
        .post(format!("{base}/api/lsp/outline"))
        .json(&json!({ "path": "src/sample.rs" }))
        .send()
        .await
        .expect("lsp outline")
        .json()
        .await
        .expect("outline json");
    assert!(outline["count"].as_u64().unwrap_or(0) >= 2);
    let sym_names: Vec<&str> = outline["symbols"]
        .as_array()
        .expect("symbols array")
        .iter()
        .filter_map(|s| s["name"].as_str())
        .collect();
    assert!(sym_names.contains(&"Widget"));
    assert!(sym_names.contains(&"build_widget"));

    // 5. Code Checkers endpoints
    let checkers_list: Value = http
        .get(format!("{base}/api/checkers/list"))
        .send()
        .await
        .expect("checkers list")
        .json()
        .await
        .expect("checkers list json");
    assert_eq!(checkers_list["count"], 32);

    let checkers_run_resp = http
        .post(format!("{base}/api/checkers/run"))
        .json(&json!({ "files": [], "checkers": [] }))
        .send()
        .await
        .expect("checkers run");
    assert_eq!(checkers_run_resp.status(), StatusCode::OK);
    let checkers_run: Value = checkers_run_resp.json().await.expect("checkers run json");
    assert_eq!(
        checkers_run["diagnostics"].as_array().expect("diags").len(),
        0
    );

    // 6. Per-Session Sandbox & Audit endpoints
    let profiles: Value = http
        .get(format!("{base}/api/sandbox/profiles"))
        .send()
        .await
        .expect("sandbox profiles")
        .json()
        .await
        .expect("profiles json");
    assert_eq!(profiles["count"], 4);

    let caps: Value = http
        .get(format!("{base}/api/sandbox/capabilities"))
        .send()
        .await
        .expect("sandbox capabilities")
        .json()
        .await
        .expect("caps json");
    assert_eq!(caps["profile_kind"], "standard");
    assert_eq!(caps["audit_enabled"], true);

    let audit_verify: Value = http
        .post(format!("{base}/api/sandbox/audit/verify"))
        .json(&json!({}))
        .send()
        .await
        .expect("sandbox audit verify")
        .json()
        .await
        .expect("audit verify json");
    assert_eq!(audit_verify["report"]["valid"], true);
    assert!(
        audit_verify["report"]["verified_entries"]
            .as_u64()
            .unwrap_or(0)
            >= 1
    );

    // 7. Multi-Provider Router endpoints
    let providers: Value = http
        .get(format!("{base}/api/providers"))
        .send()
        .await
        .expect("providers list")
        .json()
        .await
        .expect("providers json");
    assert_eq!(providers["count"], 13);

    let routed: Value = http
        .post(format!("{base}/api/providers/route"))
        .json(&json!({
            "policy": { "policy": "cheapest" },
            "requirements": { "prefer_local": true }
        }))
        .send()
        .await
        .expect("providers route")
        .json()
        .await
        .expect("route json");
    assert!(routed["primary"].is_object());
    assert!(routed["count"].as_u64().unwrap_or(0) >= 1);

    server_handle.abort();
    state.shutdown().await;
    let _ = std::fs::remove_dir_all(&ws);
    let _ = std::fs::remove_dir_all(&data_dir);
}
