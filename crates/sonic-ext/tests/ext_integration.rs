//! Comprehensive integration & security tests for `sonic-ext` (Layers 1, 2, and 3).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use serde_json::json;
use sonic_ext::{
    ActionEffect, BindingContext, ExtError, ExtEvent, ExtTelemetry, ExtensionManager,
    ExtensionPaths, LayoutConfig, PanelSlot, PanelSourceKind, PluginCapability, RhaiHost,
    RhaiLimits, ThemeSheet, ToneToken, UiController, UiDensity, UiNodeSpec, WasmHost, WasmLimits,
};

fn worktree_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/sonic-ext lives two levels below workspace root")
        .to_path_buf()
}

fn make_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sonic-ext-test-{label}-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[test]
fn loads_all_builtin_presets_and_renders_all_three_plugin_layers() {
    let root = worktree_root();
    let presets_dir = root.join("presets");
    let temp_user = make_temp_dir("presets");

    // Verify the sample WASM plugin on disk is a genuine WebAssembly binary (\0asm v1).
    let wasm_path = presets_dir
        .join("plugins")
        .join("token-budget-wasm")
        .join("plugin.wasm");
    let wasm_bytes = fs::read(&wasm_path).expect("read token-budget-wasm/plugin.wasm");
    assert!(
        wasm_bytes.starts_with(b"\0asm\x01\x00\x00\x00"),
        "plugin.wasm must be a real WebAssembly v1 binary"
    );

    let mut mgr = ExtensionManager::new(ExtensionPaths {
        presets_dir: Some(presets_dir),
        user_dir: Some(temp_user.clone()),
        workspace_dir: Some(root),
    })
    .expect("initialize ExtensionManager from presets/");

    // 3 preset themes
    for theme_id in ["obsidian-dark", "alabaster-light", "phosphor-amber"] {
        let sheet = mgr
            .get_theme(theme_id)
            .unwrap_or_else(|| panic!("missing preset theme {theme_id}"));
        sheet.validate().expect("preset theme validates");
    }

    // Default rule set
    let default_rules = mgr
        .rule_sets()
        .get("default")
        .expect("default.toml rule set loaded");
    assert_eq!(default_rules.approval_mode, "auto_safe");
    assert!(!default_rules.paths.deny.is_empty());
    assert!(!default_rules.commands.deny.is_empty());

    // 3 starter skills
    for skill_name in ["code-review", "cuda-profiling", "git-worktree-flow"] {
        let skill = mgr
            .skills()
            .get(skill_name)
            .unwrap_or_else(|| panic!("missing starter skill {skill_name}"));
        assert!(!skill.description.is_empty());
        assert!(!skill.tags.is_empty());
        assert!(skill.markdown_body.contains("## Workflow"));
    }

    // 3 preset plugins (Rhai + Declarative + WASM)
    let plugins = mgr.plugins();
    assert_eq!(plugins.len(), 3);

    // Feed live RTX 4060 3-tier telemetry and verify reactive rendering across all 3 layers
    let tel = ExtTelemetry {
        vram_used_bytes: 5_798_205_849, // ~5.40 GiB
        vram_total_bytes: 8 * 1024 * 1024 * 1024,
        decode_tok_per_sec: 114.8,
        prefill_tok_per_sec: 1420.0,
        mtp_acceptance_rate: 0.78,
        mtp_speedup: 1.65,
        kv_pages_vram: 512,
        kv_pages_ram: 128,
        kv_pages_nvme: 64,
        kv_pages_total: 704,
        gpu_temp_c: 66,
        gpu_util_pct: 94,
        tier_mode: "gpu_ram".to_string(),
        kv_dtype: "fp8_e4m3".to_string(),
        model_loaded: true,
        mtp_loaded: true,
        session_tokens_used: 8_192,
        session_token_budget: 32_768,
        ..ExtTelemetry::default()
    };
    mgr.update_telemetry(tel).expect("update telemetry");
    mgr.notify_session_start("sess-42")
        .expect("notify session start");
    mgr.notify_token("Hello", 8_192).expect("notify token");

    let panels = mgr.render_panels();
    assert_eq!(panels.len(), 3);

    let rhai_panel = panels
        .iter()
        .find(|p| p.panel_id == "vram-sparkline")
        .expect("vram-sparkline panel rendered");
    assert_eq!(rhai_panel.source_kind, PanelSourceKind::RhaiPlugin);
    let rhai_json = rhai_panel
        .root
        .to_json_string()
        .expect("serialize rhai tree");
    assert!(rhai_json.contains("114.8"));
    assert!(rhai_json.contains("gpu_ram"));
    assert!(rhai_json.contains("Tokens: 8192"));

    let decl_panel = panels
        .iter()
        .find(|p| p.panel_id == "quick-prompts")
        .expect("quick-prompts panel rendered");
    assert_eq!(decl_panel.source_kind, PanelSourceKind::DeclarativePlugin);
    let decl_json = decl_panel
        .root
        .to_json_string()
        .expect("serialize decl tree");
    assert!(decl_json.contains("Active skin: Obsidian Dark"));
    assert!(decl_json.contains("crates/sonic-ext"));

    let wasm_panel = panels
        .iter()
        .find(|p| p.panel_id == "token-budget-wasm")
        .expect("token-budget-wasm panel rendered");
    assert_eq!(wasm_panel.source_kind, PanelSourceKind::WasmPlugin);
    let wasm_json = wasm_panel
        .root
        .to_json_string()
        .expect("serialize wasm tree");
    assert!(wasm_json.contains("Standard 32k"));
    assert!(wasm_json.contains("8192"));

    // Dispatch declarative button action and verify prompt emission + reactive badge update
    let outcome = mgr
        .dispatch_action("quick-prompts", "launch_code_review", None)
        .expect("dispatch quick-prompts button");
    assert!(outcome.effects.iter().any(|e| matches!(
        e,
        ActionEffect::EmitPrompt { prompt } if prompt.contains("code-review")
    )));
    let updated_decl = mgr
        .render_panels()
        .into_iter()
        .find(|p| p.panel_id == "quick-prompts")
        .expect("quick-prompts re-rendered");
    assert!(
        updated_decl
            .root
            .to_json_string()
            .expect("json")
            .contains("Code Review")
    );

    let _ = fs::remove_dir_all(&temp_user);
}

#[test]
fn all_sixteen_dsl_components_roundtrip_and_resolve_bindings() {
    let raw_json = json!({
        "kind": "card",
        "title": "Workbench {{theme.id}}",
        "subtitle": "Decode {{telemetry.decode_tok_per_sec}} tok/s",
        "elevated": true,
        "children": [
            {
                "kind": "scroll",
                "max_height": 320.0,
                "children": [
                    {
                        "kind": "col",
                        "gap": "md",
                        "children": [
                            {
                                "kind": "row",
                                "gap": "sm",
                                "children": [
                                    { "kind": "badge", "label": "{{state.status}}", "tone": "success" },
                                    { "kind": "spacer", "flex": 1.0 },
                                    { "kind": "text", "text": "Fallback", "bind": "state.note", "monospace": true }
                                ]
                            },
                            { "kind": "metric", "label": "VRAM", "value": "0", "unit": "GiB", "bind": "telemetry.vram_used_gb" },
                            { "kind": "progress_bar", "label": "VRAM %", "value": 0.0, "max": 100.0, "bind": "telemetry.vram_pct" },
                            { "kind": "sparkline", "label": "Trend", "points": [], "bind": "state.series" },
                            { "kind": "divider" },
                            { "kind": "input", "placeholder": "Filter...", "value": "", "action_id": "edit_q", "bind": "state.query" },
                            { "kind": "toggle", "label": "MTP Drafter", "checked": false, "action_id": "flip_mtp", "bind": "state.mtp_on" },
                            { "kind": "button", "label": "Run {{state.target}}", "action_id": "run_btn", "variant": "primary" },
                            { "kind": "code_block", "code": "fn main() {}", "language": "rust", "show_line_numbers": true },
                            { "kind": "table", "headers": ["Layer", "KV"], "rows": [["23", "Global"]] },
                            {
                                "kind": "text",
                                "text": "Hidden Debug Secret",
                                "style": { "visible_bind": "state.show_secret" }
                            }
                        ]
                    }
                ]
            }
        ]
    });

    let spec = UiNodeSpec::from_json_str(&raw_json.to_string()).expect("parse all 16 DSL variants");
    spec.validate().expect("validate 16-variant tree");
    assert_eq!(spec.node_count(), 17);
    assert_eq!(
        spec.collect_action_ids(),
        vec!["edit_q", "flip_mtp", "run_btn"]
    );

    // Also verify TOML deserialization for UiNodeSpec
    let toml_spec = UiNodeSpec::from_toml_str(
        r#"
        kind = "badge"
        label = "TOML OK"
        tone = "accent"
        "#,
    )
    .expect("parse TOML UiNodeSpec");
    assert_eq!(toml_spec, UiNodeSpec::badge("TOML OK", ToneToken::Accent));

    let tel = ExtTelemetry {
        vram_used_bytes: 4 * 1024 * 1024 * 1024,
        vram_total_bytes: 8 * 1024 * 1024 * 1024,
        decode_tok_per_sec: 99.5,
        ..ExtTelemetry::default()
    };
    let mut state = std::collections::BTreeMap::new();
    state.insert("status".into(), json!("LIVE"));
    state.insert("note".into(), json!("sm_89 graph active"));
    state.insert("series".into(), json!([10.0, 20.5, 31.25]));
    state.insert("query".into(), json!("kernels_quant"));
    state.insert("mtp_on".into(), json!(true));
    state.insert("target".into(), json!("bench"));
    state.insert("show_secret".into(), json!(false));

    let theme = ThemeSheet::obsidian_dark();
    let ctx = BindingContext::new(&tel, &state, &theme);
    let resolved = spec.resolve(&ctx);
    // Secret text node was hidden because state.show_secret == false!
    assert_eq!(resolved.node_count(), 16);

    let out_json = resolved.to_json_string().expect("serialize resolved tree");
    assert!(out_json.contains("Workbench obsidian-dark"));
    assert!(out_json.contains("sm_89 graph active"));
    assert!(out_json.contains("kernels_quant"));
    assert!(out_json.contains("Run bench"));
    assert!(!out_json.contains("Hidden Debug Secret"));
}

#[test]
fn all_eleven_ui_agent_control_tools_and_schemas_work_end_to_end() {
    let defs = UiController::tool_definitions();
    assert_eq!(defs.len(), 11);
    for expected in UiController::TOOL_NAMES {
        assert!(
            defs.iter().any(|d| d.name == expected),
            "missing tool schema for {expected}"
        );
    }

    let openai = UiController::openai_tools_json();
    assert_eq!(openai.as_array().expect("openai array").len(), 11);
    assert_eq!(openai[0]["type"], "function");

    let anthropic = UiController::anthropic_tools_json();
    assert_eq!(anthropic.as_array().expect("anthropic array").len(), 11);
    assert!(anthropic[0].get("input_schema").is_some());

    let temp_user = make_temp_dir("ui-tools");
    let mut mgr = ExtensionManager::new(ExtensionPaths {
        presets_dir: None,
        user_dir: Some(temp_user.clone()),
        workspace_dir: None,
    })
    .expect("create manager");

    // 1. ui.set_theme
    mgr.execute_ui_tool("ui.set_theme", json!({ "theme_id": "phosphor-amber" }))
        .expect("ui.set_theme");
    assert_eq!(mgr.active_theme_id(), "phosphor-amber");

    // 2. ui.create_theme (persisted to temp_user/themes/cyber-emerald.toml)
    mgr.execute_ui_tool(
        "ui.create_theme",
        json!({
            "id": "cyber-emerald",
            "name": "Cyber Emerald",
            "base_theme_id": "obsidian-dark",
            "palette": { "accent": "#10B981", "accent_secondary": "#34D399" },
            "glow_intensity": 0.35,
            "activate": true,
            "persist": true
        }),
    )
    .expect("ui.create_theme");
    assert_eq!(mgr.active_theme_id(), "cyber-emerald");
    assert!(
        temp_user
            .join("themes")
            .join("cyber-emerald.toml")
            .is_file()
    );

    // 3. ui.set_layout
    mgr.execute_ui_tool(
        "ui.set_layout",
        json!({
            "sidebar_width": 310.0,
            "density": "compact",
            "font_scale": 1.1,
            "keybindings": { "run_bench": "Ctrl+Shift+B" }
        }),
    )
    .expect("ui.set_layout");
    assert_eq!(mgr.layout().sidebar_width, 310.0);
    assert_eq!(mgr.layout().density, UiDensity::Compact);
    assert_eq!(
        mgr.layout()
            .keybindings
            .get("run_bench")
            .map(String::as_str),
        Some("Ctrl+Shift+B")
    );

    // 4. ui.navigate
    mgr.execute_ui_tool(
        "ui.navigate",
        json!({
            "route": "worktrees",
            "right_inspector_tab": "diff",
            "bottom_dock_visible": true
        }),
    )
    .expect("ui.navigate");
    assert_eq!(mgr.layout().active_route, "worktrees");
    assert_eq!(mgr.layout().right_inspector_tab, "diff");
    assert!(mgr.layout().bottom_dock_visible);

    // 5. ui.register_panel
    mgr.execute_ui_tool(
        "ui.register_panel",
        json!({
            "panel_id": "agent-status",
            "title": "Agent Loop",
            "slot": "inspector",
            "order": 5,
            "initial_state": { "step": "prefill" },
            "root": {
                "kind": "card",
                "title": "Step: {{state.step}}",
                "children": [
                    { "kind": "button", "label": "Next", "action_id": "step_next" }
                ]
            }
        }),
    )
    .expect("ui.register_panel");

    // 6. ui.update_panel
    mgr.execute_ui_tool(
        "ui.update_panel",
        json!({
            "panel_id": "agent-status",
            "state_patch": { "step": "decode_cuda_graph" }
        }),
    )
    .expect("ui.update_panel");

    // 7. ui.install_plugin (inline Rhai)
    mgr.execute_ui_tool(
        "ui.install_plugin",
        json!({
            "plugin_id": "inline-clock",
            "name": "Inline Rhai Counter",
            "kind": "rhai",
            "slot": "sidebar",
            "source": "fn render(tel, theme) { card(\"Inline\", [badge(theme.id, \"accent\")]) }"
        }),
    )
    .expect("ui.install_plugin");

    // 8. ui.run_script (mounts a live panel directly from Rhai builders)
    mgr.execute_ui_tool(
        "ui.run_script",
        json!({
            "panel_id": "scripted-card",
            "panel_title": "Scripted Card",
            "slot": "bottom_dock",
            "state": { "label": "NVMe Tier Ready" },
            "script": "card(\"DMA Stream\", [metric(\"Status\", state.label), progress(\"Pool\", 75, 100)])"
        }),
    )
    .expect("ui.run_script");

    // 9. ui.inspect_tree
    let inspected = mgr
        .execute_ui_tool("ui.inspect_tree", json!({ "include_nodes": true }))
        .expect("ui.inspect_tree");
    assert_eq!(
        inspected.data["panels"].as_array().expect("panels").len(),
        3
    );
    let tree_dump = inspected.data.to_string();
    assert!(tree_dump.contains("Step: decode_cuda_graph"));
    assert!(tree_dump.contains("NVMe Tier Ready"));

    // 10. ui.toggle_plugin
    mgr.execute_ui_tool(
        "ui.toggle_plugin",
        json!({ "plugin_id": "inline-clock", "enabled": false }),
    )
    .expect("ui.toggle_plugin");
    assert_eq!(mgr.render_panels_for_slot(PanelSlot::Sidebar).len(), 0);

    // 11. ui.remove_panel
    mgr.execute_ui_tool("ui.remove_panel", json!({ "panel_id": "agent-status" }))
        .expect("ui.remove_panel");
    assert_eq!(mgr.render_panels().len(), 1); // only scripted-card remains enabled

    let _ = fs::remove_dir_all(&temp_user);
}

#[test]
fn rhai_sandbox_blocks_infinite_loops_and_eval_and_persists_hook_mutations() {
    let host = RhaiHost::new(RhaiLimits {
        max_operations: 2_000,
        ..RhaiLimits::default()
    });
    let tel = ExtTelemetry::default();
    let theme = ThemeSheet::obsidian_dark();

    // Infinite loop cannot hang the GUI
    let err = host
        .eval_adhoc(
            "let x = 0; loop { x += 1; }",
            &Default::default(),
            &tel,
            &theme,
        )
        .expect_err("runaway Rhai loop must be terminated by max_operations");
    assert!(matches!(err, ExtError::RhaiError { .. }));

    // Dynamic eval() is disabled
    let eval_err = host
        .eval_adhoc("eval(\"40 + 2\")", &Default::default(), &tel, &theme)
        .expect_err("eval symbol must be disabled in sandboxed Rhai");
    assert!(matches!(eval_err, ExtError::RhaiError { .. }));

    // Interactive action hook mutates `this` state across renders
    let mut plugin = host
        .compile_plugin(
            "counter-widget",
            r#"
            fn on_action(action_id, payload) {
                if action_id == "inc" {
                    this.clicks += 1;
                }
            }
            fn render() {
                card("Clicks", [
                    metric("Count", this.clicks),
                    button("+1", "inc")
                ])
            }
            "#,
            [("clicks".to_string(), json!(0))].into_iter().collect(),
        )
        .expect("compile counter-widget");

    host.dispatch_action(&mut plugin, "inc", None)
        .expect("click 1");
    host.dispatch_action(&mut plugin, "inc", None)
        .expect("click 2");
    let tree = host
        .render_plugin(&mut plugin, &tel, &theme)
        .expect("render updated counter");
    assert!(
        tree.to_json_string()
            .expect("json")
            .contains("\"value\": \"2\"")
    );
}

#[test]
fn wasm_plugin_enforces_capabilities_persists_kv_and_meters_fuel() {
    let wasm_path = worktree_root()
        .join("presets")
        .join("plugins")
        .join("token-budget-wasm")
        .join("plugin.wasm");
    let wasm_bytes = fs::read(&wasm_path).expect("read plugin.wasm");
    let host = WasmHost::new(WasmLimits::default()).expect("init WasmHost");
    let tel = ExtTelemetry {
        session_tokens_used: 12_000,
        session_token_budget: 32_000,
        ..ExtTelemetry::default()
    };

    // Full capability grant: manifest, render, KV mutation via invoke_tool, and re-render
    let full_caps: BTreeSet<PluginCapability> = [
        PluginCapability::UiRender,
        PluginCapability::ReadTelemetry,
        PluginCapability::RegisterTool,
        PluginCapability::Storage,
    ]
    .into_iter()
    .collect();

    let mut inst = host
        .load_plugin("token-budget-wasm", &wasm_bytes, full_caps, None)
        .expect("load token-budget-wasm");
    assert_eq!(inst.abi_manifest().name, "Token Budget Guard (WASM)");
    assert!(
        inst.abi_manifest()
            .tools
            .contains(&"token_budget.set_limit".to_string())
    );

    let initial_spec = inst.render_panel(&tel).expect("initial WASM render");
    assert!(
        initial_spec
            .to_json_string()
            .expect("json")
            .contains("Standard 32k")
    );
    assert!(!inst.logs().is_empty(), "host_log captured guest log entry");

    // Invoke tool to switch to strict 16k mode (writes "strict" via sonic::host_kv_set)
    let resp = inst
        .invoke_tool("token_budget.set_limit", &json!({ "limit": 16384 }))
        .expect("invoke token_budget.set_limit");
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["mode"], "strict");
    assert_eq!(
        inst.kv_snapshot().get("budget_mode").map(Vec::as_slice),
        Some(b"strict".as_slice())
    );

    // Subsequent render reads "strict" via sonic::host_kv_get and switches UI card!
    let strict_spec = inst.render_panel(&tel).expect("strict WASM render");
    assert!(
        strict_spec
            .to_json_string()
            .expect("json")
            .contains("Strict 16k")
    );

    // Reset via panel action dispatch
    let reset_resp = inst
        .dispatch_panel_action("reset_budget", None)
        .expect("reset_budget action");
    assert_eq!(reset_resp["mode"], "standard");
    let reset_spec = inst.render_panel(&tel).expect("post-reset WASM render");
    assert!(
        reset_spec
            .to_json_string()
            .expect("json")
            .contains("Standard 32k")
    );

    // Capability denial 1: missing ReadTelemetry traps inside sonic::host_get_telemetry
    let no_tel_caps: BTreeSet<PluginCapability> =
        [PluginCapability::UiRender, PluginCapability::Storage]
            .into_iter()
            .collect();
    let mut no_tel_inst = host
        .load_plugin("unpriv-no-tel", &wasm_bytes, no_tel_caps, None)
        .expect("load unpriv-no-tel");
    let err = no_tel_inst
        .render_panel(&tel)
        .expect_err("render without ReadTelemetry must fail");
    assert!(matches!(
        err,
        ExtError::CapabilityDenied { ref capability, .. } if capability == "read_telemetry"
    ));

    // Capability denial 2: missing Storage traps inside sonic::host_kv_set
    let no_storage_caps: BTreeSet<PluginCapability> =
        [PluginCapability::RegisterTool].into_iter().collect();
    let mut no_storage_inst = host
        .load_plugin("unpriv-no-storage", &wasm_bytes, no_storage_caps, None)
        .expect("load unpriv-no-storage");
    let err = no_storage_inst
        .invoke_tool("token_budget.set_limit", &json!({}))
        .expect_err("invoke_tool without Storage must fail");
    assert!(matches!(
        err,
        ExtError::CapabilityDenied { ref capability, .. } if capability == "storage"
    ));

    // Fuel exhaustion test: minimal valid WASM binary with infinite loop inside render_panel()
    let runaway_wat = r#"
        (module
            (memory (export "memory") 1)
            (func (export "alloc") (param i32) (result i32) i32.const 1024)
            (func (export "plugin_manifest") (result i64)
                i64.const 137438953474)
            (func (export "render_panel") (result i64)
                (loop $spin br $spin)
                i64.const 0)
            (func (export "invoke_tool") (param i32 i32) (result i64)
                i64.const 0)
            (data (i32.const 32) "{}"))
    "#;
    let tight_host = WasmHost::new(WasmLimits {
        fuel_per_call: 10_000,
        ..WasmLimits::default()
    })
    .expect("init tight fuel WasmHost");
    let mut runaway = tight_host
        .load_plugin(
            "runaway-wasm",
            runaway_wat.as_bytes(),
            [PluginCapability::UiRender].into_iter().collect(),
            None,
        )
        .expect("load runaway-wasm");
    let fuel_err = runaway
        .render_panel(&tel)
        .expect_err("infinite WASM loop must trap on fuel exhaustion");
    assert!(matches!(fuel_err, ExtError::WasmError { .. }));
}

#[tokio::test]
async fn live_filesystem_hot_reloader_broadcasts_theme_and_layout_updates() {
    let temp_user = make_temp_dir("watcher");
    for sub in ["themes", "plugins", "layouts", "rules"] {
        fs::create_dir_all(temp_user.join(sub)).expect("create user subdirs");
    }

    let mgr = Arc::new(RwLock::new(
        ExtensionManager::new(ExtensionPaths {
            presets_dir: None,
            user_dir: Some(temp_user.clone()),
            workspace_dir: None,
        })
        .expect("init manager"),
    ));

    let mut rx = mgr.read().expect("read lock").subscribe_events();
    let _watcher =
        ExtensionManager::start_hot_reload(Arc::clone(&mgr)).expect("start notify watcher");

    // Write a brand-new theme TOML into ~/.sonic/themes/ and verify automatic hot-reload
    let mut custom_theme = ThemeSheet::obsidian_dark();
    custom_theme.id = "hot-solar".to_string();
    custom_theme.name = "Hot Solar".to_string();
    custom_theme.palette.accent = "#F59E0B".to_string();
    let theme_file = temp_user.join("themes").join("hot-solar.toml");
    fs::write(
        &theme_file,
        custom_theme.to_toml_string().expect("serialize theme"),
    )
    .expect("write hot-solar.toml");

    let mut saw_theme_reload = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Ok(evt)) = tokio::time::timeout(Duration::from_millis(250), rx.recv()).await
            && matches!(&evt, ExtEvent::ThemeReloaded { theme_id, .. } if theme_id == "hot-solar")
        {
            saw_theme_reload = true;
            break;
        }
    }
    assert!(
        saw_theme_reload,
        "expected ExtEvent::ThemeReloaded for hot-solar.toml"
    );
    assert!(
        mgr.read()
            .expect("read lock")
            .get_theme("hot-solar")
            .is_some()
    );

    // Write a layout update into ~/.sonic/layouts/workspace.toml
    let layout = LayoutConfig {
        sidebar_width: 340.0,
        density: UiDensity::Spacious,
        ..LayoutConfig::default()
    };
    let layout_file = temp_user.join("layouts").join("workspace.toml");
    fs::write(
        &layout_file,
        layout.to_toml_string().expect("serialize layout"),
    )
    .expect("write workspace.toml");

    let mut saw_layout_reload = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Ok(evt)) = tokio::time::timeout(Duration::from_millis(250), rx.recv()).await
            && matches!(evt, ExtEvent::LayoutReloaded { .. })
        {
            saw_layout_reload = true;
            break;
        }
    }
    assert!(
        saw_layout_reload,
        "expected ExtEvent::LayoutReloaded for workspace.toml"
    );
    assert_eq!(mgr.read().expect("read lock").layout().sidebar_width, 340.0);

    let _ = fs::remove_dir_all(&temp_user);
}

#[test]
fn theme_layout_validation_and_wasm_workspace_path_jail_enforcement() {
    // Hex RGBA parsing (#RGB, #RGBA, #RRGGBB, #RRGGBBAA) and validation rejection
    assert_eq!(
        sonic_ext::parse_hex_rgba("#0AF"),
        Ok([0x00, 0xAA, 0xFF, 0xFF])
    );
    assert_eq!(
        sonic_ext::parse_hex_rgba("#12345680"),
        Ok([0x12, 0x34, 0x56, 0x80])
    );

    let mut invalid_theme = ThemeSheet::obsidian_dark();
    invalid_theme.palette.accent = "not-a-hex-color".into();
    assert!(invalid_theme.validate().is_err());

    let bad_layout = LayoutConfig {
        font_scale: 9.0,
        ..LayoutConfig::default()
    };
    assert!(bad_layout.validate().is_err());

    // WASM ReadWorkspace capability + canonicalized path-jail enforcement
    let ws_dir = make_temp_dir("wasm-jail");
    fs::write(ws_dir.join("hello.txt"), b"inside-jail").expect("write hello.txt");

    let reader_wat = r#"
        (module
            (import "sonic" "host_read_workspace" (func $read_ws (param i32 i32 i32 i32) (result i32)))
            (memory (export "memory") 1)
            (func (export "alloc") (param i32) (result i32) i32.const 1024)
            (func (export "plugin_manifest") (result i64) i64.const 137438953474)
            (func (export "render_panel") (result i64) i64.const 0)
            (func (export "invoke_tool") (param $ptr i32) (param $len i32) (result i64)
                ;; Check if request contains "escape" ('e' at offset + first char check via length > 40)
                (if (result i64) (i32.gt_s (local.get $len) (i32.const 45))
                    (then
                        ;; Attempt "../outside.txt" traversal (14 bytes at offset 64)
                        (if (result i64)
                            (i32.lt_s (call $read_ws (i32.const 64) (i32.const 14) (i32.const 512) (i32.const 128)) (i32.const 0))
                            (then i64.const 549755813905)  ;; ptr=128, len=17 -> {"blocked":true}
                            (else i64.const 687194767378)  ;; ptr=160, len=18 -> {"blocked":false}
                        )
                    )
                    (else
                        ;; Legitimate read of "hello.txt" (9 bytes at offset 40)
                        (if (result i64)
                            (i32.eq (call $read_ws (i32.const 40) (i32.const 9) (i32.const 512) (i32.const 128)) (i32.const 11))
                            (then i64.const 824633720846)  ;; ptr=192, len=14 -> {"read":"ok"}
                            (else i64.const 687194767378)
                        )
                    )
                )
            )
            (data (i32.const 32) "{}")
            (data (i32.const 40) "hello.txt")
            (data (i32.const 64) "../outside.txt")
            (data (i32.const 128) "{\"blocked\":true} ")
            (data (i32.const 160) "{\"blocked\":false} ")
            (data (i32.const 192) "{\"read\":\"ok\"} ")
        )
    "#;

    let host = WasmHost::new(WasmLimits::default()).expect("init WasmHost");

    // Without ReadWorkspace capability -> CapabilityDenied
    let mut denied_inst = host
        .load_plugin(
            "ws-denied",
            reader_wat.as_bytes(),
            [PluginCapability::RegisterTool].into_iter().collect(),
            Some(ws_dir.clone()),
        )
        .expect("load ws-denied");
    let err = denied_inst
        .invoke_tool("read", &json!({}))
        .expect_err("must deny ReadWorkspace");
    assert!(matches!(
        err,
        ExtError::CapabilityDenied { ref capability, .. } if capability == "read_workspace"
    ));

    // With ReadWorkspace capability -> inside-jail succeeds, "../outside.txt" traversal blocked!
    let mut allowed_inst = host
        .load_plugin(
            "ws-allowed",
            reader_wat.as_bytes(),
            [
                PluginCapability::RegisterTool,
                PluginCapability::ReadWorkspace,
            ]
            .into_iter()
            .collect(),
            Some(ws_dir.clone()),
        )
        .expect("load ws-allowed");

    let ok_val = allowed_inst
        .invoke_tool("read", &json!({}))
        .expect("read hello.txt");
    assert_eq!(ok_val["read"], "ok");

    let blocked_val = allowed_inst
        .invoke_tool("read", &json!({ "attempt": "parent-directory-traversal" }))
        .expect("attempt parent traversal");
    assert_eq!(blocked_val["blocked"], true);

    let _ = fs::remove_dir_all(&ws_dir);
}

#[test]
fn theme_and_60hz_ui_dsl_resolution_microbenchmark() {
    let base_toml = ThemeSheet::obsidian_dark()
        .to_toml_string()
        .expect("serialize theme toml");
    let tel = ExtTelemetry {
        decode_tok_per_sec: 168.42,
        vram_used_bytes: 3 * 1024 * 1024 * 1024,
        model_loaded: true,
        mtp_loaded: true,
        ..ExtTelemetry::default()
    };

    let tree = UiNodeSpec::card(
        "Engine {{theme.name}} ({{theme.palette.accent}})",
        vec![
            UiNodeSpec::row(vec![
                UiNodeSpec::metric("Decode", "{{telemetry.decode_tok_per_sec}} tok/s"),
                UiNodeSpec::metric("VRAM", "{{telemetry.vram_pct}}%"),
                UiNodeSpec::badge("{{state.phase}}", ToneToken::Success),
            ]),
            UiNodeSpec::ProgressBar {
                label: Some("VRAM {{telemetry.vram_used_gb}} GiB".into()),
                value: 0.0,
                max: 100.0,
                tone: Some(ToneToken::Accent),
                show_percentage: true,
                bind: Some("telemetry.vram_pct".into()),
                style: sonic_ext::StyleSpec::default(),
            },
            UiNodeSpec::Toggle {
                label: "MTP Speculative".into(),
                checked: false,
                action_id: "toggle_mtp".into(),
                bind: Some("telemetry.mtp_loaded".into()),
                disabled: false,
                style: sonic_ext::StyleSpec::default(),
            },
            UiNodeSpec::Text {
                text: "Hidden when unloaded".into(),
                size: None,
                tone: None,
                weight: None,
                monospace: true,
                bind: Some("state.detail".into()),
                style: sonic_ext::StyleSpec {
                    visible_bind: Some("telemetry.model_loaded".into()),
                    ..sonic_ext::StyleSpec::default()
                },
            },
        ],
    );

    let mut state = std::collections::BTreeMap::new();
    state.insert("phase".to_owned(), json!("CUDA_GRAPH"));
    state.insert("detail".to_owned(), json!("14/14 greedy exact"));

    let started = std::time::Instant::now();
    let mut parsed_theme = ThemeSheet::obsidian_dark();
    for _ in 0..200 {
        parsed_theme = ThemeSheet::from_toml_str(&base_toml).expect("parse theme toml");
    }
    let mut resolved = tree.clone();
    for _ in 0..2_000 {
        let ctx = BindingContext::new(&tel, &state, &parsed_theme);
        resolved = tree.resolve(&ctx);
    }
    let elapsed = started.elapsed();

    let rendered = resolved.to_json_string().expect("resolved json");
    assert!(rendered.contains("168.42 tok/s"));
    assert!(rendered.contains("#38BDF8"));
    assert!(rendered.contains("14/14 greedy exact"));
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "200 TOML theme parses + 2,000 60Hz DSL frame resolutions took {elapsed:?}"
    );
}
