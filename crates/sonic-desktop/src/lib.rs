//! `sonic-desktop` — Unified native GPU-rendered desktop shell for Sonic powered by `anomalyco/rune`.
//!
//! Combines `opencode-desktop`'s minimalist 3-pane obsidian workstation aesthetic with T3 Code's
//! Inbox Sidebar V2 and Sonic's complete local-only agentic coding harness (15-role Sub-Agent
//! Swarm, 18 LSPs + 32 Checkers Unified Diagnostics, Per-Session OS Sandbox with SHA-256
//! hash-chained audit log, Skills Manager, PTY Terminal, Worktrees/Split Diff, EN/AR RTL locale,
//! and strictly loopback `127.0.0.1` daemon connectivity) across Windows 11 and Linux.

pub mod config;
pub mod daemon_client;
pub mod harness;
pub mod hermes_bridge;
pub mod inbox;
pub mod mcp_research;
pub mod opencode_parity;
pub mod reverse_image;
pub mod sandbox_tools;
pub mod soul;
pub mod state;
pub mod theme;
pub mod views;
pub mod web_search;

use chrono::Utc;
use rune::{AppSpec, Env, Key, KeyEvent, Runtime, Tx};
use serde::{Deserialize, Serialize};

use crate::daemon_client::{DEFAULT_AGENTD_URL, DEFAULT_SERVER_URL, is_loopback_url};
use crate::state::{CenterView, DrawerTab, SonicLinuxApp, SplitPaneKind, detect_workspace_root};
use crate::theme::{
    Locale, OPENCODE_CANVAS, OPENCODE_CARD, OPENCODE_HAIRLINE, OPENCODE_SIDEBAR,
    SONIC_BRAND_CHARCOAL, SONIC_BRAND_DEEP_BLUE, SONIC_BRAND_ELECTRIC_CYAN, SonicTokens, ThemeMode,
};
use crate::views::workbench_view;

/// Default desktop window dimensions tuned for crisp 1440p / 2K displays (`1600x980`).
pub const DEFAULT_WINDOW_SIZE: (f32, f32) = (1600.0, 980.0);

fn on_setup(s: &mut SonicLinuxApp, waker: rune::Waker) {
    s.on_setup(waker);
}

fn on_poll(s: &mut SonicLinuxApp, _secs: f64, _tx: &mut Tx) -> bool {
    s.on_poll()
}

fn on_key(s: &mut SonicLinuxApp, ev: &KeyEvent, tx: &mut Tx) -> bool {
    // When the full-screen native GPU Image Viewer is open, route viewer shortcuts first.
    if s.image_viewer.open {
        match &ev.key {
            Key::Escape => {
                s.close_image_viewer();
                return true;
            }
            Key::Left => {
                s.viewer_step(-1);
                return true;
            }
            Key::Right => {
                s.viewer_step(1);
                return true;
            }
            Key::Text(ch) if !ev.mods.ctrl => match ch.as_str() {
                "+" | "=" => {
                    s.viewer_zoom_in();
                    return true;
                }
                "-" | "_" => {
                    s.viewer_zoom_out();
                    return true;
                }
                "0" => {
                    s.viewer_reset_transform();
                    return true;
                }
                "1" => {
                    s.viewer_set_zoom(1.0);
                    return true;
                }
                "r" => {
                    s.viewer_rotate_cw();
                    return true;
                }
                "R" => {
                    s.viewer_rotate_ccw();
                    return true;
                }
                "h" | "H" => {
                    s.viewer_toggle_flip_h();
                    return true;
                }
                "v" | "V" => {
                    s.viewer_toggle_flip_v();
                    return true;
                }
                "i" | "I" => {
                    s.viewer_toggle_inspector();
                    return true;
                }
                _ => {}
            },
            _ => {}
        }
        return false;
    }

    match &ev.key {
        Key::Escape => {
            if s.palette_open
                || s.capabilities_popover_open
                || s.model_picker_open
                || s.context_popover_open
                || s.project_picker_open
                || s.thread_menu_id.is_some()
                || s.renaming_thread_id.is_some()
                || s.search_bar_open
                || s.session_find_open
                || s.btw_banner.is_some()
                || s.onboarding.open
                || s.active_composer_completions().is_some()
            {
                s.palette_open = false;
                s.capabilities_popover_open = false;
                s.model_picker_open = false;
                s.context_popover_open = false;
                s.project_picker_open = false;
                s.thread_menu_id = None;
                s.renaming_thread_id = None;
                s.search_bar_open = false;
                s.session_find_open = false;
                s.btw_banner = None;
                s.completion_dismissed = true;
                if s.onboarding.open {
                    s.skip_onboarding();
                }
                return true;
            }
            false
        }
        Key::Up if s.active_composer_completions().is_some() => s.step_composer_completion(-1),
        Key::Down if s.active_composer_completions().is_some() => s.step_composer_completion(1),
        Key::Up
            if s.center_view == CenterView::Session
                && !s.palette_open
                && !s.onboarding.open
                && !s.session_find_open
                && !s.search_bar_open =>
        {
            s.recall_prompt_history(-1)
        }
        Key::Down
            if s.center_view == CenterView::Session
                && !s.palette_open
                && !s.onboarding.open
                && !s.session_find_open
                && !s.search_bar_open =>
        {
            s.recall_prompt_history(1)
        }
        Key::Tab if s.active_composer_completions().is_some() => {
            let idx = s.completion_selected_idx;
            s.accept_composer_completion(idx)
        }
        Key::Text(ch) => {
            if ev.mods.ctrl && ev.mods.shift && ch.eq_ignore_ascii_case("v") {
                s.paste_clipboard_image();
                return true;
            }
            if ev.mods.ctrl
                && !ev.mods.shift
                && ch.eq_ignore_ascii_case("v")
                && s.center_view == CenterView::Session
                && !s.palette_open
                && !s.onboarding.open
                && !s.session_find_open
                && !s.search_bar_open
                && s.try_paste_clipboard_media(false)
            {
                return true;
            }
            if ev.mods.ctrl && ev.mods.shift && ch.eq_ignore_ascii_case("s") {
                let kind = s.split_pane.unwrap_or(SplitPaneKind::Files);
                if s.center_view != CenterView::Session {
                    s.set_center_view(CenterView::Session);
                }
                s.toggle_split_pane(kind);
                return true;
            }
            if ev.mods.ctrl && !ev.mods.shift && ch.eq_ignore_ascii_case("f") {
                if s.center_view == CenterView::Session && !s.home_landing {
                    s.session_find_open = true;
                    tx.focus_when_shown("session-find-input", false);
                } else {
                    s.search_bar_open = true;
                    tx.focus_when_shown("sidebar-inline-search", false);
                }
                return true;
            }
            let handled = s.handle_key_shortcut(ch, ev.mods.ctrl, ev.mods.shift);
            if handled && !ev.mods.ctrl && ch == "/" {
                tx.focus_when_shown("sidebar-inline-search", false);
            }
            handled
        }
        _ => false,
    }
}

fn scene_reference(app: &mut SonicLinuxApp) {
    app.select_thread("thr-desktop-shell");
    app.open_drawer_tab(DrawerTab::Swarm);
}

fn scene_settings(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Settings);
    app.settings_section = crate::config::SettingsSection::LocalLlm;
}

fn scene_settings_sandbox(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Settings);
    app.settings_section = crate::config::SettingsSection::Sandbox;
}

fn scene_settings_projects(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Settings);
    app.settings_section = crate::config::SettingsSection::Projects;
}

fn scene_session(app: &mut SonicLinuxApp) {
    app.select_thread("thr-desktop-shell");
}

fn scene_approval(app: &mut SonicLinuxApp) {
    app.select_thread("thr-seccomp-audit");
    app.open_drawer_tab(DrawerTab::Sandbox);
}

fn scene_drawer(app: &mut SonicLinuxApp) {
    app.select_thread("thr-desktop-shell");
    app.open_drawer_tab(DrawerTab::Diff);
}

fn scene_palette(app: &mut SonicLinuxApp) {
    app.select_thread("thr-desktop-shell");
    app.palette_open = true;
}

fn scene_swarm(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Swarm);
}

fn scene_diagnostics(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Diagnostics);
}

fn scene_worktrees(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Worktrees);
}

fn scene_light(app: &mut SonicLinuxApp) {
    app.set_theme(ThemeMode::Light);
    app.select_thread("thr-desktop-shell");
    app.open_drawer_tab(DrawerTab::Swarm);
}

fn scene_onboarding_local(app: &mut SonicLinuxApp) {
    use sonic_agentd::{CompanionKind, DetectedLocalModel, DetectedModule, compute_hardware_fit};
    use std::path::PathBuf;

    app.select_thread("thr-desktop-shell");
    app.open_drawer_tab(DrawerTab::Swarm);
    app.onboarding.open = true;
    app.onboarding.tab = crate::state::OnboardingTab::LocalPath;
    let base_dir = PathBuf::from("~/models/gemma-4-E4B-it-qat");
    let base_path = base_dir.join("gemma-4-E4B-it-Q4_K_M.gguf");
    let size_bytes = 4_920_000_000;
    app.onboarding.local_path_input.text = base_dir.display().to_string();
    app.onboarding.detected_local = Some(DetectedLocalModel {
        display_name: "gemma-4-E4B-it-Q4_K_M".to_owned(),
        base_path: base_path.clone(),
        directory: base_dir.clone(),
        format: "gguf".to_owned(),
        quant: Some("Q4_K_M".to_owned()),
        size_bytes,
        fit: compute_hardware_fit(size_bytes, &app.hardware),
        vision_modules: vec![DetectedModule {
            kind: CompanionKind::Vision,
            path: base_dir.join("mmproj-gemma-4-bf16.gguf"),
            filename: "mmproj-gemma-4-bf16.gguf".to_owned(),
            size_bytes: 890_000_000,
            quant: Some("BF16".to_owned()),
            enabled: true,
        }],
        mtp_modules: vec![DetectedModule {
            kind: CompanionKind::Mtp,
            path: base_dir.join("mtp-gemma-4-draft-bf16.gguf"),
            filename: "mtp-gemma-4-draft-bf16.gguf".to_owned(),
            size_bytes: 172_000_000,
            quant: Some("BF16".to_owned()),
            enabled: true,
        }],
        lora_modules: vec![DetectedModule {
            kind: CompanionKind::Lora,
            path: base_dir.join("lora/rust-systems-lora-f16.gguf"),
            filename: "rust-systems-lora-f16.gguf".to_owned(),
            size_bytes: 94_000_000,
            quant: Some("F16".to_owned()),
            enabled: true,
        }],
        alternative_weights: vec![base_dir.join("gemma-4-E4B-it-Q8_0.gguf")],
        builtin_vision_config: false,
    });
}

fn scene_onboarding_download(app: &mut SonicLinuxApp) {
    use sonic_agentd::{CatalogModel, CatalogSource, compute_hardware_fit};

    app.select_thread("thr-desktop-shell");
    app.open_drawer_tab(DrawerTab::Swarm);
    app.onboarding.open = true;
    app.onboarding.tab = crate::state::OnboardingTab::Download;
    app.onboarding.platform = CatalogSource::HuggingFace;
    app.onboarding.search_input.text = "gemma-4 gguf".to_owned();
    let hw = app.hardware.clone();
    app.onboarding.search_results = vec![
        CatalogModel {
            id: "huggingface:unsloth/gemma-4-E4B-it-GGUF".to_owned(),
            source: CatalogSource::HuggingFace,
            repo: "unsloth/gemma-4-E4B-it-GGUF".to_owned(),
            owner: "unsloth".to_owned(),
            name: "gemma-4-E4B-it-GGUF".to_owned(),
            artifact_id: None,
            revision: Some("main".to_owned()),
            task: Some("text-generation".to_owned()),
            summary: None,
            license: Some("gemma".to_owned()),
            tags: vec!["gguf".to_owned()],
            formats: vec!["gguf".to_owned()],
            downloads: 142_800,
            likes: 920,
            size_bytes: 4_920_000_000,
            min_quant_bytes: Some(4_920_000_000),
            seeder_count: None,
            leecher_count: None,
            swarm_health: None,
            verified_org: Some(true),
            verification_status: None,
            scan_status: None,
            magnet_uri: None,
            infohash: None,
            webseeds: Vec::new(),
            mirrors: Vec::new(),
            web_url: None,
            updated_at: None,
            files: Vec::new(),
            companions: Vec::new(),
            fit: compute_hardware_fit(4_920_000_000, &hw),
        },
        CatalogModel {
            id: "huggingface:bartowski/Qwen3-Coder-30B-A3B-GGUF".to_owned(),
            source: CatalogSource::HuggingFace,
            repo: "bartowski/Qwen3-Coder-30B-A3B-GGUF".to_owned(),
            owner: "bartowski".to_owned(),
            name: "Qwen3-Coder-30B-A3B-GGUF".to_owned(),
            artifact_id: None,
            revision: Some("main".to_owned()),
            task: Some("text-generation".to_owned()),
            summary: None,
            license: Some("apache-2.0".to_owned()),
            tags: vec!["gguf".to_owned()],
            formats: vec!["gguf".to_owned()],
            downloads: 89_400,
            likes: 640,
            size_bytes: 17_200_000_000,
            min_quant_bytes: Some(17_200_000_000),
            seeder_count: None,
            leecher_count: None,
            swarm_health: None,
            verified_org: Some(true),
            verification_status: None,
            scan_status: None,
            magnet_uri: None,
            infohash: None,
            webseeds: Vec::new(),
            mirrors: Vec::new(),
            web_url: None,
            updated_at: None,
            files: Vec::new(),
            companions: Vec::new(),
            fit: compute_hardware_fit(17_200_000_000, &hw),
        },
    ];
}

fn scene_long_model_home(app: &mut SonicLinuxApp) {
    app.inbox = crate::inbox::InboxState::empty(&app.workspace_root, Utc::now());
    app.home_landing = true;
    app.drawer_open = false;
    app.config
        .local_models
        .push(crate::config::ConfiguredLocalModel {
            name: "Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K".to_owned(),
            path: "D:/models/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf"
                .to_owned(),
            format: "gguf".to_owned(),
            quant: Some("Q4_K".to_owned()),
            size_bytes: 4_920_000_000,
            vision_path: Some("D:/models/mmproj-bf16.gguf".to_owned()),
            mtp_path: Some("D:/models/mtp-bf16.gguf".to_owned()),
            eagle_path: None,
            lora_paths: Vec::new(),
        });
    app.available_models =
        vec!["Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K".to_owned()];
    app.active_model_idx = 0;
    app.model_loaded = true;
    app.capabilities_popover_open = true;
}

fn scene_engine_loading(app: &mut SonicLinuxApp) {
    app.inbox = crate::inbox::InboxState::empty(&app.workspace_root, Utc::now());
    app.harness = crate::harness::HarnessState::initialize_live(&app.workspace_root);
    app.runtime = crate::daemon_client::LocalRuntimeStatus::offline();
    app.drawer_open = false;
    app.config
        .local_models
        .push(crate::config::ConfiguredLocalModel {
            name: "Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K".to_owned(),
            path: "D:/models/Huihui-gemma-4-E4B-it-qat.gguf".to_owned(),
            format: "gguf".to_owned(),
            quant: Some("Q4_K".to_owned()),
            size_bytes: 4_920_000_000,
            vision_path: Some("D:/models/mmproj-bf16.gguf".to_owned()),
            mtp_path: Some("D:/models/mtp-bf16.gguf".to_owned()),
            eagle_path: None,
            lora_paths: Vec::new(),
        });
    app.available_models =
        vec!["Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K".to_owned()];
    app.active_model_idx = 0;
    app.model_loaded = true;
    app.composer.text = "Analyze how Sonic's 3-tier memory streams weights to GPU".to_owned();
    app.submit_composer();
    app.engine_load = crate::daemon_client::EngineLoadProgress {
        phase: crate::daemon_client::EngineLoadPhase::LoadingCompanions,
        progress_pct: 62.0,
        model_name: "Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K".to_owned(),
        detail: "[sonic-server] Loading mmproj-bf16.gguf + mtp-bf16.gguf into GPU VRAM..."
            .to_owned(),
        elapsed_ms: 2_840,
        vram_used_mib: Some(4_915.0),
        vram_total_mib: Some(8_188.0),
        error: None,
    };
}

fn scene_skills_manager(app: &mut SonicLinuxApp) {
    app.rescan_skills();
    app.set_center_view(CenterView::Skills);
}

fn scene_soul_editor(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Soul);
}

fn scene_session_history(app: &mut SonicLinuxApp) {
    app.inspector_session_id = Some("thr-seccomp-audit".to_owned());
    app.set_center_view(CenterView::History);
}

fn scene_slash_autocomplete(app: &mut SonicLinuxApp) {
    app.rescan_skills();
    app.select_thread("thr-desktop-shell");
    app.composer.text = "/".to_owned();
    app.composer.focus = 1;
    app.composer.anchor = 1;
    app.completion_dismissed = false;
    app.thread_menu_id = Some("thr-desktop-shell".to_owned());
}

fn scene_files(app: &mut SonicLinuxApp) {
    if let Some(first) = app.workspace_files.first().cloned() {
        app.open_workspace_file(&first);
    }
    app.set_center_view(CenterView::Files);
}

fn scene_automations(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Automations);
}

fn scene_stats(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Stats);
}

fn scene_settings_mcp(app: &mut SonicLinuxApp) {
    app.set_center_view(CenterView::Settings);
    app.settings_section = crate::config::SettingsSection::Mcp;
}

fn scene_image_viewer(app: &mut SonicLinuxApp) {
    app.select_thread("thr-desktop-shell");
    let demo_img = std::path::PathBuf::from(r"D:\images\f175004920.jpg");
    let items = if demo_img.is_file() {
        vec![
            crate::state::ViewerImageItem {
                path: demo_img.clone(),
                title: "The Red Witch — Victor Sales".to_owned(),
                source_url: Some("https://www.artstation.com/artwork/lVY1zG".to_owned()),
            },
            crate::state::ViewerImageItem {
                path: demo_img,
                title: "Dark Fantasy Oil Study".to_owned(),
                source_url: Some("https://www.artstation.com/vsalesv".to_owned()),
            },
        ]
    } else {
        Vec::new()
    };
    if !items.is_empty() {
        for it in &items {
            let _ = app.load_viewer_image(&it.path).wait();
            let _ = app.load_timeline_image(&it.path, 96.0).wait();
        }
        app.open_image_viewer(items, 0);
        app.image_viewer.inspector_open = true;
    }
}

type SceneInit = fn(&mut SonicLinuxApp);

const HEADLESS_SCENES: &[(&str, SceneInit)] = &[
    ("reference", scene_reference),
    ("settings", scene_settings),
    ("settings-sandbox", scene_settings_sandbox),
    ("settings-projects", scene_settings_projects),
    ("settings-mcp", scene_settings_mcp),
    ("image-viewer", scene_image_viewer),
    ("session", scene_session),
    ("approval", scene_approval),
    ("drawer", scene_drawer),
    ("palette", scene_palette),
    ("swarm", scene_swarm),
    ("diagnostics", scene_diagnostics),
    ("worktrees", scene_worktrees),
    ("files", scene_files),
    ("automations", scene_automations),
    ("stats", scene_stats),
    ("light", scene_light),
    ("onboarding-local", scene_onboarding_local),
    ("onboarding-download", scene_onboarding_download),
    ("long-model-home", scene_long_model_home),
    ("engine-loading", scene_engine_loading),
    ("skills", scene_skills_manager),
    ("soul", scene_soul_editor),
    ("history", scene_session_history),
    ("slash-autocomplete", scene_slash_autocomplete),
];

/// Launches the interactive GPU-rendered Sonic Desktop GUI window.
pub fn launch_desktop_gui() {
    #[cfg(windows)]
    unsafe extern "system" {
        fn FreeConsole() -> i32;
    }

    #[cfg(windows)]
    if std::env::var_os("SONIC_KEEP_CONSOLE").is_none() {
        // SAFETY: FreeConsole is a standard Win32 no-arg FFI call that safely detaches
        // the calling process from its console (no-op returning 0 if not attached).
        unsafe {
            let _ = FreeConsole();
        }
    }

    rune::App::new(build_app_spec())
        .titlebar(rune::Titlebar::new(44.0).own_frame(true))
        .run();
}

/// Builds the live interactive `AppSpec<SonicLinuxApp>` for `sonic-desktop`.
#[must_use]
pub fn build_app_spec() -> AppSpec<SonicLinuxApp> {
    AppSpec {
        min_size: Some((1080.0, 680.0)),
        fonts: rune_theme_opencode::FONTS,
        families: rune_theme_opencode::FAMILIES,
        setup: Some(on_setup),
        poll: Some(on_poll),
        on_key: Some(on_key),
        ..AppSpec::new(
            "Sonic — Desktop Harness",
            DEFAULT_WINDOW_SIZE,
            SonicLinuxApp::new_live,
            workbench_view,
        )
    }
}

static PENDING_SCREENSHOT_APP: std::sync::Mutex<Option<SonicLinuxApp>> =
    std::sync::Mutex::new(None);

fn take_pending_screenshot_app() -> SonicLinuxApp {
    PENDING_SCREENSHOT_APP
        .lock()
        .ok()
        .and_then(|mut g| g.take())
        .unwrap_or_else(|| SonicLinuxApp::new_headless(detect_workspace_root()))
}

/// Renders a 1440x900 headless PNG screenshot of a custom `SonicLinuxApp` state.
pub fn render_app_screenshot(
    app: SonicLinuxApp,
    output_path: &std::path::Path,
) -> Result<(), String> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create screenshot directory: {e}"))?;
    }
    if let Ok(mut guard) = PENDING_SCREENSHOT_APP.lock() {
        *guard = Some(app);
    }
    let spec = AppSpec {
        min_size: Some((1080.0, 680.0)),
        fonts: rune_theme_opencode::FONTS,
        families: rune_theme_opencode::FAMILIES,
        on_key: Some(on_key),
        ..AppSpec::new(
            "Sonic — Verification",
            (1440.0, 900.0),
            take_pending_screenshot_app,
            workbench_view,
        )
    };
    let args = vec![
        "--size".to_owned(),
        "1440x900".to_owned(),
        "--scale".to_owned(),
        "1".to_owned(),
        "--frames".to_owned(),
        "8".to_owned(),
        "--snap".to_owned(),
        output_path.to_string_lossy().into_owned(),
    ];
    rune::App::new(spec)
        .args(args)
        .try_run_report()
        .map(|_| ())
        .map_err(|e| format!("rune headless screenshot render failed: {e}"))
}

/// Renders a 1440x900 headless PNG screenshot of `sonic-desktop` via `rune-headless`.
pub fn render_headless_screenshot(output_path: &std::path::Path) -> Result<(), String> {
    render_headless_screenshot_scene(output_path, None)
}

/// Renders a 1440x900 headless PNG screenshot of a named scene via `rune-headless`.
pub fn render_headless_screenshot_scene(
    output_path: &std::path::Path,
    scene: Option<&str>,
) -> Result<(), String> {
    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create screenshot directory: {e}"))?;
    }
    let mut args = vec![
        "--size".to_owned(),
        "1440x900".to_owned(),
        "--scale".to_owned(),
        "1".to_owned(),
        "--snap".to_owned(),
        output_path.to_string_lossy().into_owned(),
    ];
    if let Some(scene_name) = scene {
        args.push("--scene".to_owned());
        args.push(scene_name.to_owned());
    }
    rune::App::new(build_headless_app_spec())
        .args(args)
        .try_run_report()
        .map(|_| ())
        .map_err(|e| format!("rune headless screenshot render failed: {e}"))
}

/// Builds a deterministic headless `AppSpec<SonicLinuxApp>` with zero background network threads.
#[must_use]
pub fn build_headless_app_spec() -> AppSpec<SonicLinuxApp> {
    AppSpec {
        min_size: Some((1080.0, 680.0)),
        fonts: rune_theme_opencode::FONTS,
        families: rune_theme_opencode::FAMILIES,
        scenes: HEADLESS_SCENES,
        on_key: Some(on_key),
        ..AppSpec::new(
            "Sonic — Headless Verification",
            DEFAULT_WINDOW_SIZE,
            || SonicLinuxApp::new_headless(detect_workspace_root()),
            workbench_view,
        )
    }
}

/// Structured summary returned by `--headless-check` for CI container smoke tests
/// (clean `debian:stable` and `fedora:latest` containers with no GPU/Wayland display).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadlessCheckReport {
    pub status: String,
    pub version: String,
    pub themes_verified: usize,
    pub views_verified: usize,
    pub drawer_tabs_verified: usize,
    pub inbox_threads: usize,
    pub swarm_roles: usize,
    pub lsp_servers: usize,
    pub checkers: usize,
    pub audit_chain_valid: bool,
    pub local_only_enforced: bool,
    pub rtl_verified: bool,
}

/// Executes the full headless UI & state validation without requiring a GPU, Wayland, or X11 display.
pub fn run_headless_check() -> Result<HeadlessCheckReport, String> {
    // 1. Validate Sonic brand & opencode-desktop tokens across all 3 themes
    for mode in ThemeMode::ALL {
        let tok = SonicTokens::for_mode(mode);
        if tok.hex.brand_charcoal != SONIC_BRAND_CHARCOAL
            || tok.hex.accent.is_empty()
            || tok.hex.canvas.is_empty()
        {
            return Err(format!("invalid tokens for theme {}", mode.id()));
        }
    }
    let obsidian = SonicTokens::for_mode(ThemeMode::OpenCodeObsidian);
    if obsidian.hex.canvas != OPENCODE_CANVAS
        || obsidian.hex.sidebar != OPENCODE_SIDEBAR
        || obsidian.hex.card != OPENCODE_CARD
        || obsidian.hex.hairline != OPENCODE_HAIRLINE
        || obsidian.hex.accent != SONIC_BRAND_ELECTRIC_CYAN
        || obsidian.hex.deep_blue != SONIC_BRAND_DEEP_BLUE
    {
        return Err(
            "obsidian theme tokens drifted from opencode-desktop + Sonic brand spec".to_owned(),
        );
    }

    // 2. Validate strict local-only loopback guard
    if !is_loopback_url(DEFAULT_AGENTD_URL)
        || !is_loopback_url(DEFAULT_SERVER_URL)
        || is_loopback_url("https://cloud.example.com")
    {
        return Err("local-only loopback URL guard failed".to_owned());
    }

    // 3. Initialize full Rune headless Runtime (pure CPU layout, zero GPU/display dependency)
    let state = SonicLinuxApp::new_headless(detect_workspace_root());
    if state.harness.swarm.len() != 15 {
        return Err(format!(
            "expected 15 swarm roles, found {}",
            state.harness.swarm.len()
        ));
    }
    if state.harness.lsp_servers.len() != 18 {
        return Err(format!(
            "expected 18 LSP servers, found {}",
            state.harness.lsp_servers.len()
        ));
    }
    if state.harness.checkers.len() < 30 {
        return Err(format!(
            "expected >=30 checkers, found {}",
            state.harness.checkers.len()
        ));
    }
    if !state.harness.audit_log.verify_chain() {
        return Err("sandbox SHA-256 hash-chained audit log verification failed".to_owned());
    }

    let env = Env::new(true, 1.0);
    let mut rt = Runtime::new(state, workbench_view, DEFAULT_WINDOW_SIZE, env);
    rt.frame(0.0);

    for required_key in [
        "sonic-desktop-root",
        "sonic-left-sidebar",
        "sonic-center-pane",
        "sonic-top-header",
        "sonic-pixel-wordmark",
        "sonic-composer-dock",
    ] {
        let Some((rect, _)) = rt.presented(required_key) else {
            return Err(format!("missing laid-out root region `{required_key}`"));
        };
        if rect[2] <= 0.0 || rect[3] <= 0.0 {
            return Err(format!(
                "region `{required_key}` has zero geometry: {rect:?}"
            ));
        }
    }

    // Exercise clicking an inbox thread -> active timeline view, and toggling the right drawer
    let first_tid = rt.state.inbox.selected_id.clone();
    let card_key = format!("inbox-card-{first_tid}");
    let Some((tx, ty)) = rt.find(&card_key) else {
        return Err(format!("missing inbox thread row `{card_key}`"));
    };
    rt.pointer_down(tx, ty);
    rt.pointer_up(tx, ty);
    rt.frame(1.0 / 60.0);
    if rt.presented("session-timeline-scroll").is_none() {
        return Err("missing active thread `session-timeline-scroll`".to_owned());
    }

    let Some((dx, dy)) = rt.find("hdr-toggle-drawer") else {
        return Err("missing `hdr-toggle-drawer` button".to_owned());
    };
    rt.pointer_down(dx, dy);
    rt.pointer_up(dx, dy);
    rt.frame(1.0 / 60.0);
    let Some((drect, _)) = rt.presented("sonic-right-drawer") else {
        return Err("missing `sonic-right-drawer` after toggle".to_owned());
    };
    if drect[2] <= 0.0 || drect[3] <= 0.0 {
        return Err(format!("`sonic-right-drawer` has zero geometry: {drect:?}"));
    }

    // Exercise all 8 center views, all 6 drawer tabs, all 3 themes, and EN/AR RTL layout
    for view in CenterView::ALL {
        rt.state.set_center_view(view);
        rt.frame(1.0 / 60.0);
    }
    rt.state.set_center_view(CenterView::Session);
    for tab in DrawerTab::ALL {
        rt.state.open_drawer_tab(tab);
        rt.frame(1.0 / 60.0);
    }
    for mode in ThemeMode::ALL {
        rt.state.set_theme(mode);
        rt.frame(1.0 / 60.0);
    }
    rt.state.locale = Locale::Ar;
    rt.frame(1.0 / 60.0);
    let rtl_ok =
        rt.presented("sonic-left-sidebar").is_some() && rt.presented("sonic-center-pane").is_some();
    rt.state.locale = Locale::En;
    rt.frame(1.0 / 60.0);

    // Quick Inbox V2 state check (settle + reversible unsettle)
    let target_id = rt.state.inbox.selected_id.clone();
    let now = Utc::now();
    if !rt.state.inbox.settle_thread(&target_id, now)
        || !rt.state.inbox.unsettle_thread(&target_id, now)
    {
        return Err("inbox settle/unsettle roundtrip failed".to_owned());
    }

    Ok(HeadlessCheckReport {
        status: "ok".to_owned(),
        version: env!("CARGO_PKG_VERSION").to_owned(),
        themes_verified: ThemeMode::ALL.len(),
        views_verified: CenterView::ALL.len(),
        drawer_tabs_verified: DrawerTab::ALL.len(),
        inbox_threads: rt.state.inbox.threads.len(),
        swarm_roles: rt.state.harness.swarm.len(),
        lsp_servers: rt.state.harness.lsp_servers.len(),
        checkers: rt.state.harness.checkers.len(),
        audit_chain_valid: rt.state.harness.audit_log.verify_chain(),
        local_only_enforced: true,
        rtl_verified: rtl_ok,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Duration, TimeZone, Timelike, Weekday};

    use crate::harness::{HashChainedAuditLog, sha256_hex};
    use crate::inbox::{
        InboxFilter, InboxState, PrBadge, SandboxProfile, SettledReason, SnoozePreset,
        ThreadStatus, fuzzy_score,
    };

    #[test]
    fn theme_tokens_match_opencode_obsidian_and_sonic_brand() {
        let obs = SonicTokens::for_mode(ThemeMode::OpenCodeObsidian);
        assert_eq!(obs.hex.canvas, "#0E0E10");
        assert_eq!(obs.hex.sidebar, "#131316");
        assert_eq!(obs.hex.card, "#18181C");
        assert_eq!(obs.hex.hairline, "#2E3340");
        assert_eq!(obs.hex.hover, "#232734");
        assert_eq!(obs.hex.accent, "#00D4FF");
        assert_eq!(obs.hex.brand_charcoal, "#0B0F17");
        assert_eq!(obs.hex.deep_blue, "#0A1628");

        let light = SonicTokens::for_mode(ThemeMode::Light);
        assert_ne!(light.hex.canvas, obs.hex.canvas);
        assert_eq!(light.hex.brand_charcoal, "#0B0F17");

        let hc = SonicTokens::for_mode(ThemeMode::HighContrast);
        assert_eq!(hc.hex.canvas, "#000000");
        assert!(hc.hairline_width > obs.hairline_width);
    }

    #[test]
    fn inbox_auto_settle_unsettle_snooze_filters_search_and_keyboard_nav() {
        let base = Utc.with_ymd_and_hms(2026, 12, 24, 14, 0, 0).unwrap(); // Thursday
        let mut inbox = InboxState::seeded(base);

        // PR merged and 5-day idle threads must have auto-settled automatically
        let merged = inbox
            .threads
            .iter()
            .find(|t| t.id == "thr-pr-merged")
            .expect("merged thread");
        assert_eq!(merged.status, ThreadStatus::Settled);
        assert_eq!(merged.settled_reason, Some(SettledReason::PrMerged));

        let idle = inbox
            .threads
            .iter()
            .find(|t| t.id == "thr-old-idle")
            .expect("idle thread");
        assert_eq!(idle.status, ThreadStatus::Settled);
        assert_eq!(idle.settled_reason, Some(SettledReason::Inactivity3Days));

        // Reversible unsettle restores thread to active inbox
        assert!(inbox.unsettle_thread("thr-old-idle", base));
        let restored = inbox
            .threads
            .iter()
            .find(|t| t.id == "thr-old-idle")
            .expect("restored thread");
        assert_eq!(restored.status, ThreadStatus::Completed);
        assert!(restored.settled_at.is_none());

        // Snooze presets compute exact timestamps (1h, tomorrow 09:00, next Monday 09:00)
        let wake_1h = inbox
            .snooze_thread("thr-seccomp-audit", SnoozePreset::OneHour, base)
            .expect("snooze 1h");
        assert_eq!(wake_1h, base + Duration::hours(1));

        let wake_tom = SnoozePreset::TomorrowNineAm.wake_at(base);
        assert_eq!(wake_tom.hour(), 9);
        assert_eq!(wake_tom.date_naive(), base.date_naive() + Duration::days(1));

        let wake_mon = SnoozePreset::NextMondayNineAm.wake_at(base);
        assert_eq!(wake_mon.hour(), 9);
        assert_eq!(chrono::Datelike::weekday(&wake_mon), Weekday::Mon);

        // Waking due snoozes transitions back to NeedsMe
        assert_eq!(inbox.wake_due_snoozes(base + Duration::minutes(30)), 0);
        assert_eq!(inbox.wake_due_snoozes(base + Duration::hours(2)), 1);
        let woken = inbox
            .threads
            .iter()
            .find(|t| t.id == "thr-seccomp-audit")
            .expect("woken");
        assert_eq!(woken.status, ThreadStatus::NeedsMe);

        // Filters partition cleanly
        inbox.filter = InboxFilter::Failed;
        let (active_failed, _) = inbox.visible_split();
        assert_eq!(active_failed.len(), 1);
        assert_eq!(active_failed[0].id, "thr-mtp-kernel");

        inbox.filter = InboxFilter::Starred;
        let (starred, _) = inbox.visible_split();
        assert!(starred.iter().all(|t| t.starred));
        assert!(!starred.is_empty());

        // Fuzzy search + palette
        inbox.filter = InboxFilter::All;
        inbox.search_query = "seccomp".to_owned();
        let (found, _) = inbox.visible_split();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "thr-seccomp-audit");
        assert!(fuzzy_score("snd", "sonic-desktop").is_some());
        assert!(fuzzy_score("zzz", "sonic-desktop").is_none());

        let pal = inbox.palette_items("swarm");
        assert!(pal.iter().any(|p| p.id == "view:swarm"));

        // Keyboard navigation (j/k, /, N, S, U, Ctrl+K)
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        let first_id = app.inbox.selected_id.clone();
        assert!(app.handle_key_shortcut("j", false, false));
        assert_ne!(app.inbox.selected_id, first_id);
        assert!(app.handle_key_shortcut("k", false, false));
        assert_eq!(app.inbox.selected_id, first_id);

        assert!(app.handle_key_shortcut("/", false, false));
        assert!(app.search_bar_open);

        assert!(app.handle_key_shortcut("k", true, false));
        assert!(app.palette_open);

        let before_count = app.inbox.threads.len();
        assert!(app.handle_key_shortcut("N", false, false));
        assert_eq!(app.inbox.threads.len(), before_count + 1);

        let new_id = app.inbox.selected_id.clone();
        assert!(app.handle_key_shortcut("S", false, false));
        assert_eq!(
            app.inbox
                .threads
                .iter()
                .find(|t| t.id == new_id)
                .unwrap()
                .status,
            ThreadStatus::Settled
        );
        assert!(app.handle_key_shortcut("U", false, false));
        assert_ne!(
            app.inbox
                .threads
                .iter()
                .find(|t| t.id == new_id)
                .unwrap()
                .status,
            ThreadStatus::Settled
        );

        // Verify PR badge helper & cross-platform sandbox badge
        assert!(PrBadge::Merged { number: 12 }.is_merged());
        assert_eq!(SandboxProfile::Strict.short_badge(), "sandbox:strict");

        // Verify T3 Code Inbox buckets, bulk triage, and non-blocking inline approval resolution
        inbox.search_query.clear();
        let (pinned, active, _snoozed, settled) = inbox.visible_buckets();
        assert!(!pinned.is_empty());
        assert!(!active.is_empty());
        assert!(!settled.is_empty());
        assert!(inbox.resolve_approval("thr-seccomp-audit", true, true));
        inbox.bulk_mode = true;
        inbox.bulk_toggle("thr-nix-flake");
        assert_eq!(inbox.bulk_selected_count(), 1);
        assert_eq!(inbox.bulk_settle(base), 1);
        assert!(!inbox.bulk_mode);
    }

    #[test]
    fn harness_swarm_roster_diagnostics_and_sha256_audit_chain() {
        // Verify NIST SHA-256 test vector ("abc")
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        assert_eq!(app.harness.swarm.len(), 15);
        assert_eq!(app.harness.lsp_servers.len(), 18);
        assert!(app.harness.checkers.len() >= 30);

        // Fix-All clears open fixable warnings and appends to hash-chained audit log
        let before_audit = app.harness.audit_log.entries().len();
        let fixed = app.harness.fix_all_diagnostics();
        assert!(fixed >= 2);
        assert_eq!(app.harness.open_diagnostic_count(), 0);
        assert_eq!(app.harness.audit_log.entries().len(), before_audit + 1);
        assert!(app.harness.audit_log.verify_chain());

        // Standalone tamper detection
        let mut log = HashChainedAuditLog::new_seeded();
        assert!(log.verify_chain());
        log.append("fs.write", "src/lib.rs", "ALLOW");
        assert!(log.verify_chain());

        // Strict local-only loopback check
        assert!(is_loopback_url("http://127.0.0.1:11436"));
        assert!(is_loopback_url("http://localhost:11435"));
        assert!(is_loopback_url("http://[::1]:11436"));
        assert!(!is_loopback_url("https://api.openai.com/v1"));
        assert!(!is_loopback_url("http://10.0.0.5:11436"));
    }

    #[test]
    fn headless_check_smoke_path_passes_without_display() {
        let report = run_headless_check().expect("headless check must pass");
        assert_eq!(report.status, "ok");
        assert_eq!(report.themes_verified, ThemeMode::ALL.len());
        assert_eq!(report.views_verified, CenterView::ALL.len());
        assert_eq!(report.drawer_tabs_verified, 7);
        assert_eq!(report.swarm_roles, 15);
        assert_eq!(report.lsp_servers, 18);
        assert!(report.checkers >= 30);
        assert!(report.audit_chain_valid);
        assert!(report.local_only_enforced);
        assert!(report.rtl_verified);
    }

    #[test]
    fn composer_slash_commands_capabilities_and_interactive_rune_navigation() {
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());

        // Verify all 4 Linux sandbox profiles produce distinct capability sets
        for prof in SandboxProfile::ALL {
            app.set_sandbox_profile(prof);
            let caps = app.active_capabilities();
            assert_eq!(caps.profile, prof);
            assert!(caps.bwrap_cmd.contains("bwrap"));
        }

        // Verify composer slash commands (/speed, /rtl, /fix-all, /swarm)
        let prev_speed = app.speed_mode;
        app.composer.text = "/speed".to_owned();
        app.submit_composer();
        assert_eq!(app.speed_mode, !prev_speed);

        app.composer.text = "/rtl".to_owned();
        app.submit_composer();
        assert_eq!(app.locale, Locale::Ar);
        app.composer.text = "/rtl".to_owned();
        app.submit_composer();
        assert_eq!(app.locale, Locale::En);

        app.composer.text = "/fix-all".to_owned();
        app.submit_composer();
        assert_eq!(app.harness.open_diagnostic_count(), 0);
        assert_eq!(app.drawer_tab, DrawerTab::Diagnostics);

        // Verify prompt submission inside an active thread appends UserPrompt + headless AssistantReply
        app.select_thread("thr-desktop-shell");
        let before_len = app.inbox.selected().expect("selected").timeline.len();
        app.composer.text = "Inspect @crates/sonic-desktop/src/lib.rs".to_owned();
        app.submit_composer();
        let after_len = app.inbox.selected().expect("selected").timeline.len();
        assert_eq!(after_len, before_len + 2);

        // Verify real Rune pointer clicks across all 8 center nav buttons & 6 drawer tabs
        let env = Env::new(true, 1.0);
        let mut rt = Runtime::new(app, workbench_view, DEFAULT_WINDOW_SIZE, env);
        rt.frame(0.0);

        for view in CenterView::ALL {
            let key = format!("nav-{}", view.slug());
            let (x, y) = rt
                .find(&key)
                .unwrap_or_else(|| panic!("missing bottom nav button `{key}`"));
            rt.pointer_down(x, y);
            rt.pointer_up(x, y);
            rt.frame(1.0 / 60.0);
            assert_eq!(rt.state.center_view, view);
        }

        for tab in DrawerTab::ALL {
            let key = format!("drawer-tab-{}", tab.slug());
            let (x, y) = rt
                .find(&key)
                .unwrap_or_else(|| panic!("missing drawer tab `{key}`"));
            rt.pointer_down(x, y);
            rt.pointer_up(x, y);
            rt.frame(1.0 / 60.0);
            assert_eq!(rt.state.drawer_tab, tab);
        }

        // Click Effective-Capabilities header pill and verify popover renders
        let (cx, cy) = rt.find("hdr-capabilities-pill").expect("capabilities pill");
        rt.pointer_down(cx, cy);
        rt.pointer_up(cx, cy);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.capabilities_popover_open);
        assert!(rt.presented("effective-capabilities-popover").is_some());
    }

    #[test]
    fn settings_sections_local_llm_perf_sandbox_and_project_directories() {
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        app.set_center_view(CenterView::Settings);

        // Cycle local LLM performance controls
        let initial_ctx = app.config.engine.context_window_k;
        app.cycle_context_window();
        assert_ne!(app.config.engine.context_window_k, initial_ctx);
        app.cycle_concurrent_streams();
        app.cycle_temperature();

        // Register a new project directory and activate it
        let before_projects = app.config.projects.len();
        app.project_dir_input.text = "/tmp/sonic-demo-repo".to_owned();
        app.add_project_from_input();
        assert_eq!(app.config.projects.len(), before_projects + 1);
        app.select_project_workspace(before_projects);
        assert_eq!(app.inbox.active_project, "sonic-demo-repo");

        // Render all 4 Settings sections cleanly in Rune headless Runtime
        let env = Env::new(true, 1.0);
        let mut rt = Runtime::new(app, workbench_view, DEFAULT_WINDOW_SIZE, env);
        for sec in crate::config::SettingsSection::ALL {
            rt.state.settings_section = sec;
            rt.frame(1.0 / 60.0);
            assert!(rt.presented("view-settings").is_some());
        }
    }

    #[test]
    fn no_fake_models_and_smart_local_vision_mtp_lora_detection() {
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        // Zero fake hardcoded models before user configures or downloads one
        assert!(app.available_models.is_empty());
        assert!(app.config.local_models.is_empty());
        assert!(!app.model_loaded);
        assert!(app.active_model().is_empty());

        // Create a temporary model directory with base GGUF + Vision + MTP + LoRA companions
        let temp_dir = std::env::temp_dir().join(format!(
            "sonic_smart_detect_{}",
            uuid::Uuid::new_v4().simple()
        ));
        let lora_dir = temp_dir.join("lora");
        std::fs::create_dir_all(&lora_dir).expect("create temp model dir");
        let base_file = temp_dir.join("gemma-4-E4B-it-Q4_K_M.gguf");
        std::fs::write(&base_file, vec![0u8; 4096]).expect("write base");
        std::fs::write(temp_dir.join("mmproj-gemma-4-bf16.gguf"), vec![0u8; 1024])
            .expect("write vision");
        std::fs::write(temp_dir.join("mtp-gemma-4-draft-bf16.gguf"), vec![0u8; 512])
            .expect("write mtp");
        std::fs::write(lora_dir.join("rust-systems-lora-f16.gguf"), vec![0u8; 256])
            .expect("write lora");

        app.inspect_local_path(&temp_dir);
        assert!(app.onboarding.local_scan_error.is_none());
        let det = app
            .onboarding
            .detected_local
            .as_ref()
            .expect("detected local model");
        assert_eq!(det.quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(det.vision_modules.len(), 1);
        assert_eq!(det.mtp_modules.len(), 1);
        assert_eq!(det.lora_modules.len(), 1);

        // Toggle MTP off, then confirm and verify real model + Vision + LoRA saved & active
        app.toggle_detected_module(sonic_agentd::CompanionKind::Mtp, 0);
        app.confirm_detected_local_model();
        assert_eq!(app.config.local_models.len(), 1);
        assert_eq!(app.available_models.len(), 1);
        assert!(app.model_loaded);
        let active = app.active_model_entry().expect("active local model");
        assert!(active.vision_path.is_some());
        assert!(active.mtp_path.is_none());
        assert_eq!(active.lora_paths.len(), 1);

        // Render onboarding modal cleanly in Rune headless Runtime
        app.onboarding.open = true;
        let env = Env::new(true, 1.0);
        let mut rt = Runtime::new(app, workbench_view, DEFAULT_WINDOW_SIZE, env);
        rt.frame(0.0);
        assert!(rt.presented("onboarding-modal").is_some());

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn long_model_name_never_overflows_composer_and_per_thread_sandbox_is_granular() {
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        app.inbox = InboxState::empty(&app.workspace_root, Utc::now());
        assert!(app.inbox.threads.is_empty());

        // Create two independent sessions and configure different folders & internet per thread
        app.new_session();
        app.add_thread_allowed_dir("/tmp/alpha-only", false);
        app.set_thread_network_policy(crate::inbox::ThreadNetworkPolicy::FullInternet);
        let first_id = app.inbox.selected_id.clone();

        app.new_session();
        app.set_thread_network_policy(crate::inbox::ThreadNetworkPolicy::AllowedDomains);
        app.sandbox_domain_input.text = "https://docs.rs/rune".to_owned();
        app.add_thread_allowed_domain_from_input();
        assert_eq!(
            app.active_thread_policy().network,
            crate::inbox::ThreadNetworkPolicy::AllowedDomains
        );
        assert_eq!(app.active_thread_policy().allowed_domains, vec!["docs.rs"]);

        // Switch back to first thread and confirm its policy stayed completely isolated
        app.select_thread(&first_id);
        assert_eq!(
            app.active_thread_policy().network,
            crate::inbox::ThreadNetworkPolicy::FullInternet
        );
        assert!(
            app.active_thread_policy()
                .allowed_dirs
                .iter()
                .any(|d| d.path.contains("alpha-only") && !d.writable)
        );

        // Load an extremely long model name + Vision + MTP and verify Send button stays inside composer
        app.config
            .local_models
            .push(crate::config::ConfiguredLocalModel {
                name: "Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K".to_owned(),
                path: "/tmp/long.gguf".to_owned(),
                format: "gguf".to_owned(),
                quant: Some("Q4_K".to_owned()),
                size_bytes: 4_920_000_000,
                vision_path: Some("/tmp/mmproj.gguf".to_owned()),
                mtp_path: Some("/tmp/mtp.gguf".to_owned()),
                eagle_path: None,
                lora_paths: Vec::new(),
            });
        app.available_models =
            vec!["Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K".to_owned()];
        app.active_model_idx = 0;
        app.model_loaded = true;

        let env = Env::new(true, 1.0);
        let mut rt = Runtime::new(app, workbench_view, (1080.0, 680.0), env);
        rt.frame(0.0);

        let (dock, _) = rt
            .presented("sonic-composer-dock")
            .expect("composer dock geometry");
        let (send, _) = rt
            .presented("composer-send-btn")
            .expect("send button geometry");
        assert!(
            send[0] + send[2] <= dock[0] + dock[2] + 0.5,
            "send button overflowed composer right edge: send={send:?}, dock={dock:?}"
        );
    }

    #[test]
    fn diagnose_enterprise_gui_contract() {
        let app = SonicLinuxApp::new_live();

        // 1. Live startup must have ZERO fake hardcoded placeholder threads, fake running swarm jobs,
        //    fake diagnostics, or fake VRAM/throughput numbers while sonic-server is offline.
        assert!(
            !app.inbox
                .threads
                .iter()
                .any(|t| matches!(t.id.as_str(), "thr-desktop-shell" | "thr-seccomp-audit")),
            "live startup had hardcoded placeholder inbox threads"
        );
        if !app.runtime.server_online {
            assert_eq!(
                app.runtime.decode_tok_per_sec, 0.0,
                "offline engine showed fake decode_tok_per_sec={}",
                app.runtime.decode_tok_per_sec
            );
            assert_eq!(
                app.runtime.vram_used_gib, 0.0,
                "offline engine showed fake vram_used_gib={}",
                app.runtime.vram_used_gib
            );
        }
        let fake_running = app
            .harness
            .swarm
            .iter()
            .filter(|r| r.status == crate::harness::AgentRoleStatus::Running)
            .count();
        assert_eq!(
            fake_running, 0,
            "live startup had {fake_running} fake running swarm roles"
        );
        assert_eq!(
            app.harness.open_diagnostic_count(),
            0,
            "live startup had fake placeholder diagnostics"
        );
        assert!(
            !app.harness.worktrees.iter().any(
                |w| w.path == ".worktrees/sonic-desktop" || w.path == ".worktrees/core-sandbox"
            ),
            "live startup had fake placeholder worktrees"
        );

        // 2. Sending a prompt when a model is configured but sonic-server is offline must present
        //    an interactive inline Engine/Load card (NOT a passive dead-end text message).
        let mut live = SonicLinuxApp::new_live();
        live.live_session_persistence = false;
        live.inbox = InboxState::empty(&live.workspace_root, Utc::now());
        live.onboarding.open = false;
        live.config
            .local_models
            .push(crate::config::ConfiguredLocalModel {
                name: "gemma-4-E4B-it-Q4_K_M".to_owned(),
                path: "D:/models/gemma-4.gguf".to_owned(),
                format: "gguf".to_owned(),
                quant: Some("Q4_K_M".to_owned()),
                size_bytes: 4_800_000_000,
                vision_path: None,
                mtp_path: None,
                eagle_path: None,
                lora_paths: Vec::new(),
            });
        live.available_models = vec!["gemma-4-E4B-it-Q4_K_M".to_owned()];
        live.active_model_idx = 0;
        live.model_loaded = true;
        live.runtime.server_online = false;

        live.composer.text = "Explain memory tiers in Sonic".to_owned();
        live.submit_composer();

        let env = Env::new(true, 1.0);
        let mut rt = Runtime::new(live, workbench_view, (1280.0, 800.0), env);
        rt.frame(0.0);
        assert!(
            rt.presented("inline-load-model-btn").is_some(),
            "sending chat while engine is offline must show an inline 'Load model' action button"
        );

        // 3. Multi-viewport layout bounds audit (1080x680, 1440x900, 1920x1080)
        for (w, h) in [(1080.0, 680.0), (1440.0, 900.0), (1920.0, 1080.0)] {
            let mut app_vp = SonicLinuxApp::new_live();
            app_vp.live_session_persistence = false;
            app_vp.onboarding.open = false;
            let mut vp_rt = Runtime::new(app_vp, workbench_view, (w, h), Env::new(true, 1.0));
            vp_rt.frame(0.0);
            let (dock, _) = vp_rt
                .presented("sonic-composer-dock")
                .expect("composer dock");
            let (send, _) = vp_rt.presented("composer-send-btn").expect("send button");
            assert!(
                send[0] + send[2] <= dock[0] + dock[2] + 0.5,
                "composer overflow at {w}x{h}: send={send:?} dock={dock:?}"
            );
        }
    }

    #[test]
    fn qa_t3_inbox_controls_live_search_composer_autocomplete_and_agents_skills() {
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());

        // 1. Live full-text search finds matches inside timeline message bodies, not just titles
        let (p, a, sn, st) = app.inbox.visible_buckets_with_query("tamper-evident");
        assert_eq!(p.len() + a.len() + sn.len() + st.len(), 1);
        assert_eq!(a[0].id, "thr-seccomp-audit");

        // 2. Thread rename, delete + undo, fork-at-message, bookmark, compact, and Markdown export
        app.start_rename_thread("thr-desktop-shell");
        app.rename_input.text = "Renamed Enterprise Shell".to_owned();
        app.commit_rename_thread();
        assert_eq!(
            app.inbox.selected().expect("selected").title,
            "Renamed Enterprise Shell"
        );

        let before_len = app.inbox.threads.len();
        app.delete_thread_with_undo("thr-nix-flake");
        assert_eq!(app.inbox.threads.len(), before_len - 1);
        assert!(app.inbox.deleted_undo.is_some());
        app.undo_delete_thread();
        assert_eq!(app.inbox.threads.len(), before_len);

        app.select_thread("thr-desktop-shell");
        app.toggle_bookmark_entry("tl-6");
        assert!(
            app.inbox
                .selected()
                .expect("sel")
                .bookmarked_entries
                .contains(&"tl-6".to_owned())
        );

        let md = app
            .inbox
            .export_thread_markdown("thr-desktop-shell")
            .expect("export md");
        assert!(md.contains("Renamed Enterprise Shell"));
        assert!(md.contains("134.2 tok/s"));

        app.fork_from_message("tl-2");
        assert_eq!(app.inbox.selected().expect("forked").timeline.len(), 2);

        app.select_thread("thr-desktop-shell");
        let saved_tokens = app.inbox.compact_thread_context("thr-desktop-shell");
        assert!(saved_tokens.is_some());

        // Session JSON persistence roundtrip
        let tmp_sessions = std::env::temp_dir().join("sonic_qa_sessions_roundtrip.json");
        app.inbox
            .save_to_disk(&tmp_sessions)
            .expect("save sessions");
        let reloaded = InboxState::load_or_empty(&tmp_sessions, &app.workspace_root, Utc::now());
        assert_eq!(reloaded.threads.len(), app.inbox.threads.len());
        let _ = std::fs::remove_file(&tmp_sessions);

        // 3. Composer `/`, `@`, `$` autocomplete + Tab acceptance
        app.composer.text = "/".to_owned();
        let (kind, slash_items) = app
            .active_composer_completions()
            .expect("slash completions");
        assert_eq!(kind, crate::state::ComposerTriggerKind::Slash);
        assert!(!slash_items.is_empty());
        assert!(app.step_composer_completion(1));
        assert!(app.accept_composer_completion(0));
        assert!(app.composer.text.starts_with('/'));

        app.composer.text = "@Cargo".to_owned();
        if let Some((fkind, fitems)) = app.active_composer_completions() {
            assert_eq!(fkind, crate::state::ComposerTriggerKind::File);
            assert!(!fitems.is_empty());
            app.accept_composer_completion(0);
            assert!(!app.context_pills.is_empty());
        }

        app.composer.text = "$coder".to_owned();
        let (akind, aitems) = app
            .active_composer_completions()
            .expect("agent completions");
        assert_eq!(akind, crate::state::ComposerTriggerKind::AgentOrMacro);
        assert!(aitems.iter().any(|i| i.title == "$coder"));

        // 4. Smart skill discovery from temp ~/.agents/skills + explicit `/skill` + auto-recognition
        let tmp_root = std::env::temp_dir().join("sonic_qa_skills_discovery");
        let _ = std::fs::remove_dir_all(&tmp_root);
        let skill_dir = tmp_root.join(".agents").join("skills").join("perf-tuner");
        std::fs::create_dir_all(&skill_dir).expect("mkdir skill");
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: perf-tuner\ndescription: \"Optimize flamegraph bottlenecks and warp occupancy in CUDA kernels\"\ntriggers: [flamegraph, occupancy]\n---\n# Perf Tuner\nProfile before optimizing.\n",
        )
        .expect("write skill");

        let mut mgr =
            sonic_agent::SkillManager::with_full_interop_roots(&tmp_root, Some(&tmp_root), None);
        let found = mgr.discover().expect("discover skills");
        assert!(found >= 1);
        assert!(mgr.get("perf-tuner").is_some());

        // Explicit `/` invocation
        let (invoked, rest) = mgr
            .parse_slash_skill_invocation("/perf-tuner check my kernel")
            .expect("slash parse");
        assert_eq!(invoked.id, "perf-tuner");
        assert_eq!(rest, "check my kernel");

        // Smart auto-recognition from description & triggers without `/`
        let smart = mgr.match_skills_scored(
            "help me optimize flamegraph bottlenecks and warp occupancy",
            3,
        );
        assert!(
            smart
                .iter()
                .any(|m| m.id == "perf-tuner" && !m.explicit_slash),
            "expected smart match for perf-tuner, got {smart:?}"
        );
        let _ = std::fs::remove_dir_all(&tmp_root);

        // 5. Render full UI with Thread Menu, Slash Autocomplete, and Context Popover open
        app.select_thread("thr-desktop-shell");
        app.thread_menu_id = Some("thr-desktop-shell".to_owned());
        app.composer.text = "/".to_owned();
        app.context_popover_open = true;
        let mut rt = Runtime::new(app, workbench_view, (1440.0, 900.0), Env::new(true, 1.0));
        rt.frame(0.0);
        assert!(
            rt.presented("thread-action-menu-thr-desktop-shell")
                .is_some()
        );
        assert!(rt.presented("composer-autocomplete-popover").is_some());
        assert!(rt.presented("context-window-popover").is_some());
    }

    #[test]
    fn reasoning_thinking_default_off_and_per_session_toggle_ui() {
        // 1. Global config, per-thread default, and protocol default are all OFF
        let cfg = crate::config::LocalEngineConfig::default();
        assert!(!cfg.enable_thinking);

        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        assert!(!app.config.engine.enable_thinking);
        assert!(!app.active_enable_thinking());
        app.select_thread("thr-desktop-shell");
        assert!(!app.active_enable_thinking());

        // 2. Clicking composer Think: Off pill toggles ONLY active session without affecting others
        let mut rt = Runtime::new(
            app,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 1.0),
        );
        rt.frame(0.0);
        let (tx, ty) = rt
            .find("composer-thinking-pill")
            .expect("composer thinking pill");
        rt.pointer_down(tx, ty);
        rt.pointer_up(tx, ty);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.active_enable_thinking());
        let other = rt
            .state
            .inbox
            .threads
            .iter()
            .find(|t| t.id == "thr-seccomp-audit")
            .expect("other thread");
        assert!(!other.enable_thinking);

        // 3. `/thinking` slash command flips it back OFF
        rt.state.composer.text = "/thinking".to_owned();
        rt.state.submit_composer();
        assert!(!rt.state.active_enable_thinking());

        // 4. Click Settings bottom nav -> Models & Speed toggle updates default & renders cleanly
        let (nx, ny) = rt.find("nav-settings").expect("nav-settings button");
        rt.pointer_down(nx, ny);
        rt.pointer_up(nx, ny);
        rt.frame(1.0 / 60.0);
        let (sx, sy) = rt
            .find("cfg-thinking-toggle")
            .expect("settings thinking toggle");
        rt.pointer_down(sx, sy);
        rt.pointer_up(sx, sy);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.config.engine.enable_thinking);
    }

    #[test]
    fn all_four_explicit_offload_tiers_and_serde_backcompat() {
        use crate::config::GpuOffloadTier;

        let expected = [
            (GpuOffloadTier::CudaOnly, "CUDA-only", "gpu_only"),
            (GpuOffloadTier::RamGpu, "RAM + GPU", "gpu_ram"),
            (GpuOffloadTier::GpuNvme, "GPU + NVMe", "gpu_nvme"),
            (
                GpuOffloadTier::GpuRamNvme,
                "GPU + RAM + NVMe",
                "gpu_ram_nvme",
            ),
        ];
        assert_eq!(GpuOffloadTier::ALL.len(), 4);
        for (tier, label, arg) in expected {
            assert_eq!(tier.label(), label);
            assert_eq!(tier.engine_tier_arg(), arg);
            assert!(!tier.description().is_empty());
        }

        // Legacy serde alias compatibility
        assert_eq!(
            serde_json::from_str::<GpuOffloadTier>("\"FullVram\"").expect("FullVram alias"),
            GpuOffloadTier::CudaOnly
        );
        assert_eq!(
            serde_json::from_str::<GpuOffloadTier>("\"Hybrid3Tier\"").expect("Hybrid3Tier alias"),
            GpuOffloadTier::RamGpu
        );
        assert_eq!(
            serde_json::from_str::<GpuOffloadTier>("\"AutoFit\"").expect("AutoFit alias"),
            GpuOffloadTier::RamGpu
        );

        // Click all 4 explicit tier pills in Settings UI
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        app.set_center_view(CenterView::Settings);
        app.settings_section = crate::config::SettingsSection::LocalLlm;
        let mut rt = Runtime::new(
            app,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 1.0),
        );
        rt.frame(0.0);

        for (tier, _, arg) in expected {
            let key = format!("cfg-offload-{arg}");
            let (x, y) = rt
                .find(&key)
                .unwrap_or_else(|| panic!("missing Settings tier button `{key}`"));
            rt.pointer_down(x, y);
            rt.pointer_up(x, y);
            rt.frame(1.0 / 60.0);
            assert_eq!(rt.state.config.engine.gpu_offload, tier);
        }
    }

    #[test]
    fn unique_per_session_context_windows_and_cross_session_interactivity() {
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        app.select_thread("thr-desktop-shell");
        app.set_active_context_window_k(64);
        assert_eq!(app.active_context_window_k(), 64);
        assert_eq!(
            app.inbox.selected().expect("sel").kv_prefix_slot(),
            "sonic-thread-thr-desktop-shell"
        );

        app.select_thread("thr-seccomp-audit");
        app.set_active_context_window_k(256);
        assert_eq!(app.active_context_window_k(), 256);
        assert_eq!(
            app.inbox.selected().expect("sel").kv_prefix_slot(),
            "sonic-thread-thr-seccomp-audit"
        );

        // Switching back proves each session retains its own independent context window
        app.select_thread("thr-desktop-shell");
        assert_eq!(app.active_context_window_k(), 64);

        // `@session:` autocomplete suggests other sessions and attaches `@session:<id>` pill
        app.composer.text = "@session:".to_owned();
        let (kind, items) = app
            .active_composer_completions()
            .expect("@session completions");
        assert_eq!(kind, crate::state::ComposerTriggerKind::File);
        assert!(
            items
                .iter()
                .any(|i| i.badge == "session" && i.insert_text.starts_with("@session:"))
        );
        assert!(
            !items
                .iter()
                .any(|i| i.insert_text == "@session:thr-desktop-shell"),
            "current session should not be suggested as another session"
        );
        app.accept_composer_completion(0);
        assert!(app.context_pills.iter().any(|p| p.starts_with("@session:")));
        app.context_pills.clear();

        // Cross-Session Inspector in Right Drawer & Full Session History view
        app.open_drawer_tab(DrawerTab::Sessions);
        let mut rt = Runtime::new(
            app,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.presented("drawer-session-preview-card").is_some());
        let (rx, ry) = rt
            .find("drawer-sess-reference-btn")
            .expect("drawer reference button");
        rt.pointer_down(rx, ry);
        rt.pointer_up(rx, ry);
        rt.frame(1.0 / 60.0);
        assert!(
            rt.state
                .context_pills
                .iter()
                .any(|p| p.starts_with("@session:"))
        );

        // Full Session History view renders cleanly when clicked from sidebar nav
        let (hx, hy) = rt.find("nav-history").expect("nav-history button");
        rt.pointer_down(hx, hy);
        rt.pointer_up(hx, hy);
        rt.frame(1.0 / 60.0);
        assert!(rt.presented("view-history").is_some());
        assert!(rt.presented("history-inspector-detail").is_some());
    }

    #[test]
    fn soul_md_editor_save_reload_reset_and_slash_command() {
        let tmp =
            std::env::temp_dir().join(format!("sonic_ui_soul_{}", uuid::Uuid::new_v4().simple()));
        let ws = tmp.join("workspace");
        std::fs::create_dir_all(&ws).expect("mkdir ws");
        let global_soul = tmp.join("home").join(".sonic").join("SOUL.md");

        let mut app = SonicLinuxApp::new_headless(ws.clone());
        app.soul = crate::soul::SoulDocument::load_or_init(global_soul.clone(), &ws);
        app.soul_editor = rune::TextEdit::new(&app.soul.global_content);

        // `/soul` slash command opens the SOUL.md editor view
        app.composer.text = "/soul".to_owned();
        app.submit_composer();
        assert_eq!(app.center_view, CenterView::Soul);

        // Edit and save global SOUL.md
        app.soul_editor.text = "# Custom Soul\nAlways write idiomatic Rust.\n".to_owned();
        app.save_soul_from_editor();
        assert!(app.soul.last_saved_at.is_some());
        let on_disk = std::fs::read_to_string(&global_soul).expect("read saved soul");
        assert!(on_disk.contains("Always write idiomatic Rust."));
        assert!(app.harness.audit_log.verify_chain());

        // Switch to Project overlay, save, and verify combined system prompt includes both
        app.set_soul_scope(crate::soul::SoulScope::Project);
        app.soul_editor.text = "# Repo Rules\nNever suppress clippy warnings.\n".to_owned();
        app.save_soul_from_editor();
        let injected = app.soul.render_for_system_prompt();
        assert!(injected.contains("Always write idiomatic Rust."));
        assert!(injected.contains("Never suppress clippy warnings."));

        // Reset restores starter template
        app.reset_soul_to_starter();
        assert_eq!(app.soul.global_content, crate::soul::STARTER_SOUL_MD);

        // Render full SOUL.md Editor view cleanly in Rune headless Runtime
        let mut rt = Runtime::new(
            app,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.presented("view-soul").is_some());
        assert!(rt.presented("soul-editor-input").is_some());
        assert!(rt.presented("soul-save-btn").is_some());
        assert!(rt.presented("soul-reload-btn").is_some());
        assert!(rt.presented("soul-reset-btn").is_some());
        assert!(rt.presented("soul-open-os-btn").is_some());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn sonic_server_launch_flags_and_output_token_defaults_are_validated() {
        let cfg = crate::config::LocalEngineConfig::default();
        assert_eq!(cfg.max_output_tokens, 8192);
        assert!(!cfg.enable_thinking);
        assert!(!cfg.load_vision_projector);
        assert!(cfg.speculative_mtp_tree);
        assert!((cfg.temperature - 0.6).abs() < f32::EPSILON);

        let tmp = std::env::temp_dir().join(format!("sonic_flags_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let model_f = tmp.join("model.gguf");
        let mtp_f = tmp.join("mtp.gguf");
        let mm_f = tmp.join("mmproj.gguf");
        let muse_f = tmp.join("muse-glimmer-1.5-30b.sonic");
        let lora_f = tmp.join("muse-lora-bf16.gguf");
        let eagle_f = tmp.join("muse-eagle3.bin");
        std::fs::write(&model_f, b"gguf").expect("write model");
        std::fs::write(&mtp_f, b"mtp").expect("write mtp");
        std::fs::write(&mm_f, b"mm").expect("write mmproj");
        std::fs::write(&muse_f, b"sncm").expect("write muse");
        std::fs::write(&lora_f, b"lora").expect("write lora");
        std::fs::write(&eagle_f, b"eagle").expect("write eagle");

        // 1. Default high-speed 128K text mode: --no-thinking, --no-mmproj, --mtp <path>
        let spec = crate::daemon_client::LoadEngineModelSpec {
            model_name: "gemma4".to_owned(),
            model_path: model_f.display().to_string(),
            vision_path: Some(mm_f.display().to_string()),
            mtp_path: Some(mtp_f.display().to_string()),
            eagle_path: None,
            lora_path: None,
            lora_scale: None,
            load_vision_projector: false,
            speculative_mtp_tree: true,
            enable_thinking: false,
            lm_head_q4: false,
            kv_dtype_arg: "q4".to_owned(),
            tier_arg: "gpu_only".to_owned(),
            ctx_tokens: 131_072,
            workspace_root: tmp.clone(),
            pending_chat: None,
        };
        let args = crate::daemon_client::build_sonic_server_args(&spec);
        assert!(args.contains(&"--no-thinking".to_owned()));
        assert!(args.contains(&"--no-mmproj".to_owned()));
        assert!(!args.contains(&"--mmproj".to_owned()));
        assert!(args.contains(&"--mtp".to_owned()));
        assert!(!args.contains(&"--no-spec".to_owned()));
        assert!(args.contains(&"q4".to_owned()));
        assert!(args.contains(&"gpu_only".to_owned()));
        assert!(args.contains(&"131072".to_owned()));

        // 2. Vision + Thinking + LM-head Q4 + Spec OFF
        let spec2 = crate::daemon_client::LoadEngineModelSpec {
            load_vision_projector: true,
            speculative_mtp_tree: false,
            enable_thinking: true,
            lm_head_q4: true,
            ..spec.clone()
        };
        let args2 = crate::daemon_client::build_sonic_server_args(&spec2);
        assert!(args2.contains(&"--thinking".to_owned()));
        assert!(args2.contains(&"--mmproj".to_owned()));
        assert!(!args2.contains(&"--no-mmproj".to_owned()));
        assert!(args2.contains(&"--no-spec".to_owned()));
        assert!(args2.contains(&"--no-mtp".to_owned()));
        assert!(args2.contains(&"--no-eagle".to_owned()));
        assert!(args2.contains(&"--lm-head-q4".to_owned()));

        // 2b. Wave-11 Muse-Glimmer .sonic + LoRA + EAGLE-3 + Vision
        let spec_muse = crate::daemon_client::LoadEngineModelSpec {
            model_name: "muse-glimmer-1.5-30b".to_owned(),
            model_path: muse_f.display().to_string(),
            vision_path: Some(mm_f.display().to_string()),
            mtp_path: None,
            eagle_path: Some(eagle_f.display().to_string()),
            lora_path: Some(lora_f.display().to_string()),
            lora_scale: Some(0.85),
            load_vision_projector: true,
            speculative_mtp_tree: true,
            enable_thinking: false,
            lm_head_q4: false,
            kv_dtype_arg: "q4".to_owned(),
            tier_arg: "gpu_only".to_owned(),
            ctx_tokens: 32_768,
            workspace_root: tmp.clone(),
            pending_chat: None,
        };
        let args_muse = crate::daemon_client::build_sonic_server_args(&spec_muse);
        assert!(args_muse.contains(&"--mmproj".to_owned()));
        assert!(args_muse.contains(&"--lora".to_owned()));
        assert!(args_muse.contains(&lora_f.display().to_string()));
        assert!(args_muse.contains(&"--lora-scale".to_owned()));
        assert!(args_muse.contains(&"0.850".to_owned()));
        assert!(args_muse.contains(&"--eagle".to_owned()));
        assert!(args_muse.contains(&eagle_f.display().to_string()));
        assert!(!args_muse.contains(&"--no-spec".to_owned()));

        let muse_entry = crate::config::ConfiguredLocalModel {
            name: "muse-glimmer-1.5-30b".to_owned(),
            path: muse_f.display().to_string(),
            format: "sonic".to_owned(),
            quant: Some("MUSE-Q2".to_owned()),
            size_bytes: 4_800_000_000,
            vision_path: Some(mm_f.display().to_string()),
            mtp_path: None,
            eagle_path: Some(eagle_f.display().to_string()),
            lora_paths: vec![lora_f.display().to_string()],
        };
        assert_eq!(
            muse_entry.module_summary(),
            vec!["Vision", "EAGLE-3", "LoRA"]
        );

        // 3. Cycle max output tokens in app state
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        app.config.engine.max_output_tokens = 8192;
        app.cycle_max_output_tokens();
        assert_eq!(app.config.engine.max_output_tokens, 16384);
        app.cycle_max_output_tokens();
        assert_eq!(app.config.engine.max_output_tokens, 32768);
        app.cycle_max_output_tokens();
        assert_eq!(app.config.engine.max_output_tokens, 2048);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn relaxed_fs_presets_thread_vs_global_separation_and_no_project_submenu() {
        use crate::inbox::{
            FilesystemAccessPreset, ThreadDirectoryRule, ThreadNetworkPolicy, ThreadSandboxPolicy,
        };
        use crate::sandbox_tools::check_path_allowed;

        let tmp =
            std::env::temp_dir().join(format!("sonic_sandbox_presets_test_{}", std::process::id()));
        let ws_dir = tmp.join("my_project");
        let outside_dir = tmp.join("outside_repo");
        let _ = std::fs::create_dir_all(&ws_dir);
        let _ = std::fs::create_dir_all(&outside_dir);
        let ws_file = ws_dir.join("main.rs");
        let outside_file = outside_dir.join("notes.txt");
        let secret_file = ws_dir.join(".env");
        std::fs::write(&ws_file, "fn main() {}").expect("write ws file");
        std::fs::write(&outside_file, "outside").expect("write outside file");
        std::fs::write(&secret_file, "API_KEY=123").expect("write secret file");

        // 1. Verify all 6 FilesystemAccessPreset enforcement rules in check_path_allowed
        let mut pol = ThreadSandboxPolicy {
            filesystem_preset: FilesystemAccessPreset::Locked,
            allowed_dirs: vec![ThreadDirectoryRule {
                path: ws_dir.display().to_string(),
                writable: true,
            }],
            network: ThreadNetworkPolicy::Blocked,
            allowed_domains: Vec::new(),
            block_secrets: true,
        };
        assert!(check_path_allowed(&ws_file, false, &pol, &ws_dir).is_err());

        pol.filesystem_preset = FilesystemAccessPreset::ReadOnlyWorkspace;
        assert!(check_path_allowed(&ws_file, false, &pol, &ws_dir).is_ok());
        assert!(check_path_allowed(&ws_file, true, &pol, &ws_dir).is_err());

        pol.filesystem_preset = FilesystemAccessPreset::WorkspaceWrite;
        assert!(check_path_allowed(&ws_file, true, &pol, &ws_dir).is_ok());
        assert!(check_path_allowed(&outside_file, false, &pol, &ws_dir).is_err());

        pol.filesystem_preset = FilesystemAccessPreset::ReadAllWriteWorkspace;
        assert!(check_path_allowed(&outside_file, false, &pol, &ws_dir).is_ok());
        assert!(check_path_allowed(&outside_file, true, &pol, &ws_dir).is_err());
        assert!(check_path_allowed(&ws_file, true, &pol, &ws_dir).is_ok());

        pol.filesystem_preset = FilesystemAccessPreset::FullDisk;
        assert!(check_path_allowed(&outside_file, true, &pol, &ws_dir).is_ok());
        assert!(
            check_path_allowed(&secret_file, false, &pol, &ws_dir).is_err(),
            "secret guard still protects .env when block_secrets=true"
        );
        pol.block_secrets = false;
        assert!(check_path_allowed(&secret_file, false, &pol, &ws_dir).is_ok());

        // 2. Verify default working dir is `No project` & main-screen project submenu works
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        assert!(app.effective_project_dir().is_none());
        assert_eq!(app.active_project_label(), "No project");

        // Changing draft/current thread preset must NOT mutate Global Defaults
        app.set_thread_filesystem_preset(FilesystemAccessPreset::FullDisk);
        assert_eq!(
            app.active_thread_policy().filesystem_preset,
            FilesystemAccessPreset::FullDisk
        );
        assert_eq!(
            app.default_thread_policy.filesystem_preset,
            FilesystemAccessPreset::WorkspaceWrite
        );

        // Changing Global Defaults must NOT overwrite current thread
        app.set_global_filesystem_preset(FilesystemAccessPreset::HomeReadWrite);
        assert_eq!(
            app.default_thread_policy.filesystem_preset,
            FilesystemAccessPreset::HomeReadWrite
        );
        assert_eq!(
            app.active_thread_policy().filesystem_preset,
            FilesystemAccessPreset::FullDisk
        );

        // Reset current thread to global defaults syncs cleanly
        app.reset_thread_policy_to_global();
        assert_eq!(
            app.active_thread_policy().filesystem_preset,
            FilesystemAccessPreset::HomeReadWrite
        );

        // 3. Render main screen -> open Project Directory Submenu -> pick folder -> clear back to No project
        let mut rt = Runtime::new(
            app,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 1.0),
        );
        rt.frame(0.0);
        let (px, py) = rt
            .find("home-project-picker-btn")
            .expect("home-project-picker-btn on main screen");
        rt.pointer_down(px, py);
        rt.pointer_up(px, py);
        rt.frame(1.0 / 60.0);
        assert!(rt.presented("project-picker-popover").is_some());
        assert!(rt.presented("proj-menu-none").is_some());

        // Close popover via real click on `No project`, verify state, then pick folder and clear back
        let (nx, ny) = rt.find("proj-menu-none").expect("proj-menu-none option");
        rt.pointer_down(nx, ny);
        rt.pointer_up(nx, ny);
        rt.frame(0.5);
        assert!(!rt.state.project_picker_open);
        assert!(rt.find("project-picker-popover").is_none());

        rt.state.select_active_project_dir(Some(ws_dir.clone()));
        assert_eq!(rt.state.effective_project_dir(), Some(ws_dir.clone()));
        assert_eq!(rt.state.active_project_label(), "my_project");
        assert!(
            rt.state
                .active_thread_policy()
                .allowed_dirs
                .iter()
                .any(|d| d.path == ws_dir.display().to_string())
        );

        rt.state.select_active_project_dir(None);
        assert!(rt.state.effective_project_dir().is_none());
        assert_eq!(rt.state.active_project_label(), "No project");

        // 4. Click Settings -> Sandbox via real pointer clicks and verify distinct Current Thread & Global Defaults sections
        let (sx, sy) = rt.find("nav-settings").expect("nav-settings button");
        rt.pointer_down(sx, sy);
        rt.pointer_up(sx, sy);
        rt.frame(0.5);
        let (sbx, sby) = rt
            .find("settings-tab-sandbox")
            .expect("settings-tab-sandbox button");
        rt.pointer_down(sbx, sby);
        rt.pointer_up(sbx, sby);
        rt.frame(0.5);
        assert!(rt.presented("settings-sandbox-current-thread").is_some());
        assert!(rt.presented("settings-sandbox-global-defaults").is_some());
        assert!(rt.presented("settings-sandbox-browsers-mcp").is_some());
        assert!(rt.find("cfg-sb-reset-thread").is_some());
        assert!(rt.find("cfg-sb-promote-global").is_some());
        assert!(rt.find("cfg-sb-thread-fs-full disk").is_some());
        assert!(rt.find("cfg-sb-global-fs-full disk").is_some());
        assert!(rt.find("cfg-browseros-mcp-toggle").is_some());
        assert!(rt.find("cfg-browsers-rescan").is_some());
        assert!(rt.presented("settings-sandbox-blast-radius").is_some());
        assert!(rt.find("cfg-br-destructive").is_some());
        assert!(rt.find("cfg-br-allow-delete").is_some());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn selectable_responses_opencode_prompt_editor_and_2k_contrast_scaling_work() {
        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        // 1. 1440p / 2K crisp defaults & boosted contrast palette
        assert_eq!(app.config.font_scale_pct, 110);
        assert_eq!(app.tokens.hex.text, "#F5F7FA");
        assert!(app.tokens.font_scale >= 1.09);
        assert!(DEFAULT_WINDOW_SIZE.0 >= 1600.0);

        // Verify WCAG 2.1 AA contrast ratio (>= 4.5:1) for text, muted, and faint on panel
        let contrast_ratio = |fg: rune::Color, bg: rune::Color| -> f32 {
            let l1 = fg.luminance().max(bg.luminance());
            let l2 = fg.luminance().min(bg.luminance());
            (l1 + 0.05) / (l2 + 0.05)
        };
        assert!(
            contrast_ratio(app.tokens.text, app.tokens.panel) >= 12.0,
            "primary text contrast must be crisp on obsidian panel"
        );
        assert!(
            contrast_ratio(app.tokens.text_muted, app.tokens.panel) >= 7.0,
            "muted text contrast must stay high on obsidian panel"
        );
        assert!(
            contrast_ratio(app.tokens.text_faint, app.tokens.panel) >= 4.5,
            "faint text contrast must pass WCAG AA (>= 4.5:1) on obsidian panel"
        );

        // 2. OpenCode default system prompt customization + reset lifecycle
        assert!(!app.is_system_prompt_customized());
        assert!(
            app.system_prompt_editor
                .text
                .contains("OpenCode coding agent harness")
        );
        app.system_prompt_editor.text =
            "Custom Sonic prompt for ${WORKSPACE}\n${SONIC_TOOL_GUIDANCE}".to_owned();
        app.save_system_prompt_from_editor();
        assert!(app.is_system_prompt_customized());
        assert_eq!(
            app.config.custom_system_prompt.as_deref(),
            Some("Custom Sonic prompt for ${WORKSPACE}\n${SONIC_TOOL_GUIDANCE}")
        );
        app.reset_system_prompt_to_opencode_default();
        assert!(!app.is_system_prompt_customized());
        assert!(app.config.custom_system_prompt.is_none());

        // 3. Render a session with assistant Markdown reply and confirm Settings renders System Prompt & Blast Radius cards
        app.select_thread("thr-desktop-shell");
        let asst_id = app
            .inbox
            .selected()
            .and_then(|thr| {
                thr.timeline.iter().find_map(|e| {
                    matches!(
                        e.kind,
                        crate::inbox::TimelineEntryKind::AssistantReply { .. }
                    )
                    .then(|| e.id.clone())
                })
            })
            .expect("seeded thread has an AssistantReply entry");
        let mut rt = Runtime::new(
            app,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 2.0),
        );
        rt.frame(0.0);
        // Verify assistant reply & selectable Markdown container rendered in timeline
        assert!(rt.presented(&format!("tl-asst-{asst_id}")).is_some());
        assert!(rt.presented(&format!("tl-md-{asst_id}")).is_some());

        // Verify /prompt slash command routes straight to Settings -> System Prompt
        rt.state.submit_prompt_text("/prompt".to_owned());
        assert_eq!(rt.state.center_view, CenterView::Settings);
        assert_eq!(
            rt.state.settings_section,
            crate::config::SettingsSection::SystemPrompt
        );

        // Navigate via real pointer clicks to Settings -> System Prompt and verify editor mounts cleanly
        let (sx, sy) = rt.find("nav-settings").expect("nav-settings button");
        rt.pointer_down(sx, sy);
        rt.pointer_up(sx, sy);
        rt.frame(0.5);
        let (px, py) = rt
            .find("settings-tab-prompt")
            .expect("settings-tab-prompt button");
        rt.pointer_down(px, py);
        rt.pointer_up(px, py);
        rt.frame(0.5);
        assert!(rt.presented("settings-system-prompt-card").is_some());
        assert!(rt.find("cfg-system-prompt-editor").is_some());
        assert!(rt.find("cfg-system-prompt-save").is_some());
        assert!(rt.find("cfg-system-prompt-reset").is_some());
    }

    #[test]
    fn attaching_image_or_file_and_pressing_enter_sends_and_clears_pills() {
        let tmp = std::env::temp_dir().join(format!(
            "sonic_ui_attach_send_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&tmp).expect("mkdir tmp");
        let img = tmp.join("screenshot.png");
        let code = tmp.join("snippet.txt");
        std::fs::write(&img, [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]).expect("write png");
        std::fs::write(&code, "hello from attached file\n").expect("write txt");

        let mut app = SonicLinuxApp::new_headless(detect_workspace_root());
        app.attach_local_file(&img);
        app.attach_local_file(&code);
        assert_eq!(app.context_pills.len(), 2);

        // Press Enter with empty text -> still sends with attachment chips and clears pills!
        app.submit_composer();
        assert!(
            app.context_pills.is_empty(),
            "sent attachment pills must clear from composer after submit"
        );
        let thr = app.inbox.selected().expect("new session created");
        let user_entry = thr
            .timeline
            .iter()
            .find(|e| matches!(e.kind, crate::inbox::TimelineEntryKind::UserPrompt))
            .expect("UserPrompt recorded");
        assert_eq!(user_entry.attachments.len(), 2);
        assert_eq!(
            user_entry.attachments[0].kind,
            crate::inbox::AttachmentKind::Image
        );
        assert_eq!(user_entry.attachments[0].image_paths.len(), 1);
        assert_eq!(
            user_entry.attachments[1].kind,
            crate::inbox::AttachmentKind::TextFile
        );
        assert!(
            user_entry.attachments[1]
                .text_content
                .as_deref()
                .unwrap_or("")
                .contains("hello from attached file")
        );

        // Render and verify attachment chips appear in the UserPrompt bubble
        let uid = user_entry.id.clone();
        let mut rt = Runtime::new(
            app,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 1.0),
        );
        rt.frame(0.0);
        assert!(rt.presented(&format!("u-att-{uid}-0")).is_some());
        assert!(rt.presented(&format!("u-att-{uid}-1")).is_some());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn remembers_last_selected_llm_across_restarts_without_touching_user_config() {
        let tmp = std::env::temp_dir().join(format!(
            "sonic_remember_llm_{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&tmp).expect("mkdir tmp");
        let model_a = tmp.join("alpha-model-Q4_K_M.gguf");
        let model_b = tmp.join("beta-model-Q8_0.gguf");
        std::fs::write(&model_a, b"GGUF_ALPHA").expect("write model a");
        std::fs::write(&model_b, b"GGUF_BETA").expect("write model b");
        let cfg_path = tmp.join("config.toml");

        let ws = detect_workspace_root();
        let mut app = SonicLinuxApp::new_headless(ws.clone());
        assert!(
            app.config_path.is_none(),
            "headless tests must never write to the user's real ~/.sonic/config.toml"
        );
        app.config_path = Some(cfg_path.clone());
        app.config.local_models = vec![
            crate::config::ConfiguredLocalModel {
                name: "alpha-model-Q4_K_M".to_owned(),
                path: model_a.display().to_string(),
                format: "gguf".to_owned(),
                quant: Some("Q4_K_M".to_owned()),
                size_bytes: 10,
                vision_path: None,
                mtp_path: None,
                eagle_path: None,
                lora_paths: Vec::new(),
            },
            crate::config::ConfiguredLocalModel {
                name: "beta-model-Q8_0".to_owned(),
                path: model_b.display().to_string(),
                format: "gguf".to_owned(),
                quant: Some("Q8_0".to_owned()),
                size_bytes: 10,
                vision_path: None,
                mtp_path: None,
                eagle_path: None,
                lora_paths: Vec::new(),
            },
        ];
        app.sync_real_local_models();

        // Select the second model and verify it persists both name and exact path
        app.load_or_swap_model(1);
        assert_eq!(app.active_model(), "beta-model-Q8_0");
        assert_eq!(
            app.config.engine.default_model_path.as_deref(),
            Some(model_b.display().to_string().as_str())
        );

        // Unloading from VRAM must still preserve the last selected model preference
        app.unload_active_model();
        assert_eq!(app.config.engine.default_model, "beta-model-Q8_0");
        assert_eq!(
            app.config.engine.default_model_path.as_deref(),
            Some(model_b.display().to_string().as_str())
        );

        // Simulate fresh restart reading back the saved config file
        let mut restarted = SonicLinuxApp::new_headless(ws.clone());
        restarted.config = crate::config::SonicConfig::load_from_path(&cfg_path, &ws);
        restarted.config_path = Some(cfg_path.clone());
        restarted.sync_real_local_models();
        assert!(restarted.model_loaded);
        assert_eq!(restarted.active_model(), "beta-model-Q8_0");
        assert_eq!(
            restarted.active_model_entry().map(|m| m.path.as_str()),
            Some(model_b.display().to_string().as_str())
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn opencode_views_split_pane_session_widgets_and_shortcuts_render_cleanly() {
        let mut state = SonicLinuxApp::new_headless(detect_workspace_root());
        state.select_thread("thr-desktop-shell");
        state.ensure_tab_open("thr-desktop-shell");
        state.ensure_tab_open("thr-seccomp-audit");
        state.session_find_open = true;
        state.session_find_input = rune::TextEdit::new("sonic");
        state.btw_banner = Some((
            "What port does sonic-server use?".to_owned(),
            "Local loopback `127.0.0.1:11435`.".to_owned(),
        ));
        if let Some(thr) = state.inbox.selected_mut() {
            thr.todos.push(crate::opencode_parity::TodoItem {
                id: "todo-1".to_owned(),
                content: "Verify split pane and MCP settings".to_owned(),
                status: crate::opencode_parity::TodoStatus::InProgress,
                priority: crate::opencode_parity::TodoPriority::High,
            });
            thr.pending_question = Some(crate::opencode_parity::PendingQuestion {
                id: "q-1".to_owned(),
                header: "Target format".to_owned(),
                question: "Which export format should we emit?".to_owned(),
                options: vec![
                    crate::opencode_parity::QuestionOption {
                        label: "JSON".to_owned(),
                        description: "Lossless session archive".to_owned(),
                    },
                    crate::opencode_parity::QuestionOption {
                        label: "Markdown".to_owned(),
                        description: "Readable transcript".to_owned(),
                    },
                ],
                allow_freeform: true,
            });
            thr.snapshots.push(crate::opencode_parity::TurnSnapshot {
                id: "snap-test".to_owned(),
                thread_id: thr.id.clone(),
                label: "Edit theme.rs".to_owned(),
                created_at: Utc::now(),
                timeline_len: 1,
                files: Vec::new(),
            });
        }
        state.toggle_split_pane(SplitPaneKind::Files);

        let env = Env::new(true, 1.0);
        let mut rt = Runtime::new(state, workbench_view, DEFAULT_WINDOW_SIZE, env);
        rt.frame(0.0);

        for required in [
            "center-session-tabs",
            "session-find-bar",
            "session-btw-card",
            "session-question-card",
            "session-todo-widget",
            "session-snapshot-bar",
            "composer-paste-img-btn",
            "composer-voice-btn",
            "sonic-split-secondary-pane",
        ] {
            assert!(
                rt.presented(required).is_some(),
                "expected presented region `{required}`"
            );
        }

        // Exercise Files, Automations, Stats, Soul (Hermes + Auto-Tune), and Settings -> MCP / Appearance via live nav clicks
        let click = |rt: &mut Runtime<SonicLinuxApp>, key: &str, t: f64| {
            let (x, y) = rt
                .find(key)
                .unwrap_or_else(|| panic!("expected clickable control `{key}`"));
            rt.pointer_down(x, y);
            rt.pointer_up(x, y);
            rt.frame(t);
        };

        for (step, (nav_key, expected_key)) in [
            ("nav-files", "view-files"),
            ("nav-automations", "view-automations"),
            ("nav-stats", "view-stats"),
            ("nav-soul", "soul-hermes-memory-card"),
            ("nav-settings", "settings-llm-autotune-card"),
        ]
        .into_iter()
        .enumerate()
        {
            click(&mut rt, nav_key, (step + 1) as f64 / 60.0);
            assert!(
                rt.presented(expected_key).is_some(),
                "expected `{expected_key}` after clicking `{nav_key}`"
            );
        }

        click(&mut rt, "settings-tab-mcp", 0.20);
        assert!(rt.presented("settings-mcp-panel").is_some());

        click(&mut rt, "settings-tab-appearance", 0.25);
        assert!(rt.presented("settings-theme-grid").is_some());
        assert!(rt.presented("settings-keymap-list").is_some());

        // Exercise inline diff comments in right drawer
        let mut diff_state = SonicLinuxApp::new_headless(detect_workspace_root());
        diff_state.select_thread("thr-desktop-shell");
        diff_state.open_drawer_tab(DrawerTab::Diff);
        diff_state.diff_comment_input = rune::TextEdit::new("Check error propagation here");
        diff_state.add_diff_line_comment("crates/sonic-desktop/src/theme.rs", 12);
        let mut diff_rt = Runtime::new(
            diff_state,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 1.0),
        );
        diff_rt.frame(0.0);
        assert!(diff_rt.presented("drawer-diff-comment-box").is_some());
        assert!(diff_rt.presented("drawer-diff-send-cmts-btn").is_some());

        // Exercise onboarding tab switching to confirm zero unkeyed sibling shifts
        let mut ob_state = SonicLinuxApp::new_headless(detect_workspace_root());
        ob_state.open_onboarding(crate::state::OnboardingTab::Download);
        ob_state.onboarding.search_error = Some("Transient test error".to_owned());
        let mut ob_rt = Runtime::new(
            ob_state,
            workbench_view,
            DEFAULT_WINDOW_SIZE,
            Env::new(true, 1.0),
        );
        ob_rt.frame(0.0);
        assert!(ob_rt.presented("ob-download-tab-body").is_some());
        click(&mut ob_rt, "onboarding-tab-local", 1.0 / 60.0);
        assert!(ob_rt.presented("ob-local-tab-body").is_some());

        // Render `reference` and `settings` scenes via rune-headless to verify visual output & zero warnings
        let out_dir = std::env::var("SONIC_CAPTURE_SCREENSHOT_DIR")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(std::path::PathBuf::from);
        let (target_dir, cleanup) = match out_dir {
            Some(dir) => (dir, false),
            None => (
                std::env::temp_dir()
                    .join(format!("sonic-ui-snaps-{}", uuid::Uuid::new_v4().simple())),
                true,
            ),
        };
        let ref_png = target_dir.join("reference.png");
        let cfg_png = target_dir.join("settings.png");
        render_headless_screenshot_scene(&ref_png, Some("reference"))
            .expect("render reference headless screenshot");
        render_headless_screenshot_scene(&cfg_png, Some("settings"))
            .expect("render settings headless screenshot");
        assert!(std::fs::metadata(&ref_png).map(|m| m.len()).unwrap_or(0) > 10_000);
        assert!(std::fs::metadata(&cfg_png).map(|m| m.len()).unwrap_or(0) > 10_000);
        if cleanup {
            let _ = std::fs::remove_dir_all(&target_dir);
        }
    }
}
