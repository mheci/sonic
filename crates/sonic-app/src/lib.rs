//! Sonic Studio — Native GPU-accelerated Rust/Rune desktop workbench for local LLM inference
//! and agentic coding powered by `sonic-protocol`, `sonic-sandbox`, `sonic-agent`, and `sonic-ext`.

pub mod dsl_renderer;
pub mod engine_bridge;
pub mod state;
pub mod theme_tokens;
pub mod views;

use rune::{AppSpec, Key, KeyEvent, Tx};
use serde_json::json;

use crate::state::{InspectorTab, SonicApp, WorkspaceRoute, detect_workspace_root};
use crate::views::workbench_view;

/// Default flagship desktop window dimensions (`1440x900`).
pub const DEFAULT_WINDOW_SIZE: (f32, f32) = (1440.0, 900.0);

fn on_setup(s: &mut SonicApp, waker: rune::Waker) {
    s.on_setup(waker);
}

fn on_poll(s: &mut SonicApp, _secs: f64, _tx: &mut Tx) -> bool {
    s.on_poll()
}

fn on_key(s: &mut SonicApp, ev: &KeyEvent, _tx: &mut Tx) -> bool {
    if let Key::Text(ref ch) = ev.key {
        if ev.mods.ctrl && ev.mods.shift && ch.eq_ignore_ascii_case("t") {
            s.cycle_theme();
            return true;
        }
        if ev.mods.ctrl && !ev.mods.shift && ch.eq_ignore_ascii_case("i") {
            s.toggle_inspector();
            return true;
        }
        if ev.mods.ctrl && !ev.mods.shift && ch.eq_ignore_ascii_case("b") {
            let next = !s.ext.layout().sidebar_visible;
            let _ = s
                .ext
                .execute_ui_tool("ui.set_layout", json!({ "sidebar_visible": next }));
            return true;
        }
    }
    false
}

/// Applies Scene 1: Chat & Coding Agent + Right Inspector (Obsidian Dark).
pub fn scene_chat_obsidian(s: &mut SonicApp) {
    s.set_theme("obsidian-dark");
    s.navigate(WorkspaceRoute::Chat);
    s.set_inspector_tab(InspectorTab::Plugins);
}

/// Applies Scene 2: Git Worktrees & Split Diff + Context Inspector (Obsidian Dark).
pub fn scene_worktrees_context_obsidian(s: &mut SonicApp) {
    s.set_theme("obsidian-dark");
    s.navigate(WorkspaceRoute::Worktrees);
    s.set_inspector_tab(InspectorTab::Context);
}

/// Applies Scene 3: Engine Telemetry & A/B Benchmark Arena + Plugins Inspector (Obsidian Dark).
pub fn scene_telemetry_benchmarks_obsidian(s: &mut SonicApp) {
    s.set_theme("obsidian-dark");
    s.navigate(WorkspaceRoute::Benchmarks);
    s.set_inspector_tab(InspectorTab::Telemetry);
}

/// Applies Scene 4: Malleable UI Studio after live `ui.set_theme("alabaster-light")` + `ui.register_panel(...)`.
pub fn scene_malleable_alabaster(s: &mut SonicApp) {
    let _ = s.execute_ui_tool("ui.set_theme", json!({ "theme_id": "alabaster-light" }));
    let _ = s.execute_ui_tool(
        "ui.register_panel",
        json!({
            "panel_id": "agent-cuda-spotlight",
            "title": "Agent CUDA Spotlight",
            "slot": "inspector",
            "order": 1,
            "root": {
                "kind": "card",
                "title": "Live Agent Mutation",
                "subtitle": "Injected via ui.register_panel in Alabaster Light",
                "elevated": true,
                "children": [
                    {
                        "kind": "row",
                        "gap": "xs",
                        "children": [
                            { "kind": "badge", "label": "ui.register_panel", "tone": "accent" },
                            { "kind": "badge", "label": "{{theme.name}}", "tone": "success" }
                        ]
                    },
                    {
                        "kind": "metric",
                        "label": "MTP K=4 Peak / Mean",
                        "value": "141.6",
                        "unit": "tok/s",
                        "delta": "134.0 mean (+15.5% vs b13723)",
                        "tone": "success"
                    },
                    {
                        "kind": "progress_bar",
                        "label": "GDDR6 Budget (4,944 MiB / 8.0 GiB)",
                        "value": 4.83,
                        "max": 8.0,
                        "tone": "accent"
                    }
                ]
            }
        }),
    );
    s.navigate(WorkspaceRoute::PluginsStudio);
    s.set_inspector_tab(InspectorTab::Plugins);
}

/// Builds the live interactive `AppSpec<SonicApp>` for `main.rs`.
#[must_use]
pub fn build_app_spec() -> AppSpec<SonicApp> {
    AppSpec {
        min_size: Some((1024.0, 680.0)),
        scenes: &[
            ("chat-obsidian", scene_chat_obsidian),
            ("worktrees-context", scene_worktrees_context_obsidian),
            ("telemetry-benchmarks", scene_telemetry_benchmarks_obsidian),
            ("malleable-alabaster", scene_malleable_alabaster),
        ],
        setup: Some(on_setup),
        poll: Some(on_poll),
        on_key: Some(on_key),
        ..AppSpec::new(
            "Sonic Studio — Local GPU AI Workbench",
            DEFAULT_WINDOW_SIZE,
            SonicApp::new_live,
            workbench_view,
        )
    }
}

/// Builds a deterministic headless `AppSpec<SonicApp>` (no background server threads).
#[must_use]
pub fn build_headless_app_spec() -> AppSpec<SonicApp> {
    AppSpec {
        min_size: Some((1024.0, 680.0)),
        scenes: &[
            ("chat-obsidian", scene_chat_obsidian),
            ("worktrees-context", scene_worktrees_context_obsidian),
            ("telemetry-benchmarks", scene_telemetry_benchmarks_obsidian),
            ("malleable-alabaster", scene_malleable_alabaster),
        ],
        on_key: Some(on_key),
        ..AppSpec::new(
            "Sonic Studio — Headless Verification",
            DEFAULT_WINDOW_SIZE,
            || SonicApp::new_headless(detect_workspace_root()),
            workbench_view,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    use rune::{App, Env, Runtime};
    use sonic_ext::{
        AlignItems, ButtonVariant, FontWeight, JustifyContent, Orientation, RadiusToken,
        SpacingToken, StyleSpec, SurfaceToken, TextSizeToken, ToneToken, UiNodeSpec,
    };

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn all_ten_views_and_three_themes_render_cleanly_at_1440x900() {
        let state = SonicApp::new_headless(repo_root());
        let env = Env::new(true, 1.0);
        let mut rt = Runtime::new(state, workbench_view, DEFAULT_WINDOW_SIZE, env);
        rt.frame(0.0);

        // Verify flagship 3-column workbench elements are laid out with non-zero geometry
        for key in [
            "sonic-workbench-root",
            "workbench-topbar",
            "workbench-sidebar",
            "workbench-center",
            "workbench-inspector",
            "workbench-footer",
        ] {
            let (rect, _opacity) = rt
                .presented(key)
                .unwrap_or_else(|| panic!("missing root region `{key}`"));
            assert!(
                rect[2] > 0.0 && rect[3] > 0.0,
                "region `{key}` must have non-zero size, got {rect:?}"
            );
            assert!(
                rect[0] >= -0.5 && rect[0] + rect[2] <= DEFAULT_WINDOW_SIZE.0 + 0.5,
                "region `{key}` overflows horizontal viewport: {rect:?}"
            );
            assert!(
                rect[1] >= -0.5 && rect[1] + rect[3] <= DEFAULT_WINDOW_SIZE.1 + 0.5,
                "region `{key}` overflows vertical viewport: {rect:?}"
            );
        }

        // Navigate across all 10 routes via real pointer clicks on the sidebar tabs
        for route in WorkspaceRoute::ALL {
            let nav_key = format!("nav-{}", route.slug());
            let (x, y) = rt
                .find(&nav_key)
                .unwrap_or_else(|| panic!("nav button `{nav_key}` not found"));
            rt.pointer_down(x, y);
            rt.pointer_up(x, y);
            rt.frame(1.0 / 60.0);
            assert_eq!(rt.state.route, route, "clicking `{nav_key}` must navigate");
        }

        // Verify hot-swapping all 3 built-in themes + accessibility JSON dump
        for theme_id in ["obsidian-dark", "alabaster-light", "phosphor-amber"] {
            let out = rt
                .state
                .execute_ui_tool("ui.set_theme", json!({ "theme_id": theme_id }))
                .expect("ui.set_theme succeeds");
            assert!(out.success);
            rt.frame(1.0 / 60.0);
            assert_eq!(rt.state.ext.active_theme_id(), theme_id);
        }

        let a11y_json = rt.accessibility_json();
        assert!(
            !a11y_json.is_null(),
            "accessibility_json must produce a live semantic tree"
        );
    }

    #[test]
    fn dsl_renderer_covers_all_16_variants_and_dispatches_plugin_actions() {
        let mut state = SonicApp::new_headless(repo_root());
        // Verify JSON, Rhai, and WASM preset plugins are all loaded and rendered!
        let ids: Vec<String> = state
            .rendered_panels
            .iter()
            .map(|p| p.panel_id.clone())
            .collect();
        assert!(
            ids.iter().any(|id| id == "quick-prompts"),
            "declarative JSON plugin missing: {ids:?}"
        );
        assert!(
            ids.iter().any(|id| id == "vram-sparkline"),
            "Rhai plugin missing: {ids:?}"
        );
        assert!(
            ids.iter().any(|id| id == "token-budget-wasm"),
            "WASM plugin missing: {ids:?}"
        );

        // Register a kitchen-sink panel exercising ALL 16 UiNodeSpec variants simultaneously
        let kitchen_sink = UiNodeSpec::Card {
            title: Some("All 16 DSL Variants".to_owned()),
            subtitle: Some("Complete verification tree".to_owned()),
            elevated: true,
            style: StyleSpec {
                id: Some("ks-card".to_owned()),
                padding: Some(SpacingToken::Md),
                radius: Some(RadiusToken::Lg),
                bg: Some(SurfaceToken::SurfaceElevated),
                border: Some(ToneToken::Accent),
                width: None,
                height: None,
                flex: None,
                visible_bind: None,
            },
            children: vec![UiNodeSpec::Scroll {
                max_height: Some(300.0),
                orientation: Orientation::Vertical,
                style: StyleSpec::default(),
                children: vec![UiNodeSpec::Col {
                    gap: Some(SpacingToken::Sm),
                    align: Some(AlignItems::Stretch),
                    justify: Some(JustifyContent::Start),
                    style: StyleSpec::default(),
                    children: vec![
                        UiNodeSpec::Row {
                            gap: Some(SpacingToken::Xs),
                            align: Some(AlignItems::Center),
                            justify: Some(JustifyContent::SpaceBetween),
                            wrap: true,
                            style: StyleSpec::default(),
                            children: vec![
                                UiNodeSpec::Text {
                                    text: "DSL Active".to_owned(),
                                    size: Some(TextSizeToken::Sm),
                                    tone: Some(ToneToken::Default),
                                    weight: Some(FontWeight::Semibold),
                                    monospace: false,
                                    bind: None,
                                    style: StyleSpec::default(),
                                },
                                UiNodeSpec::Spacer {
                                    size: Some(8.0),
                                    flex: Some(1.0),
                                },
                                UiNodeSpec::Badge {
                                    label: "16/16".to_owned(),
                                    tone: ToneToken::Success,
                                    bind: None,
                                    style: StyleSpec::default(),
                                },
                            ],
                        },
                        UiNodeSpec::Metric {
                            label: "Decode".to_owned(),
                            value: "124.8".to_owned(),
                            unit: Some("tok/s".to_owned()),
                            delta: Some("+2.09x".to_owned()),
                            tone: Some(ToneToken::Accent),
                            bind: None,
                            style: StyleSpec::default(),
                        },
                        UiNodeSpec::ProgressBar {
                            label: Some("VRAM".to_owned()),
                            value: 5.86,
                            max: 8.0,
                            tone: Some(ToneToken::Accent),
                            show_percentage: true,
                            bind: None,
                            style: StyleSpec::default(),
                        },
                        UiNodeSpec::Sparkline {
                            label: Some("Trend".to_owned()),
                            points: vec![1.0, 2.0, 3.0, 2.5, 4.0],
                            min: Some(0.0),
                            max: Some(5.0),
                            tone: Some(ToneToken::Success),
                            bind: None,
                            style: StyleSpec::default(),
                        },
                        UiNodeSpec::Button {
                            label: "Trigger".to_owned(),
                            action_id: "ks_trigger".to_owned(),
                            payload: Some(json!({"label": "Triggered"})),
                            variant: ButtonVariant::Primary,
                            disabled: false,
                            style: StyleSpec::default(),
                        },
                        UiNodeSpec::Toggle {
                            label: "Feature Flag".to_owned(),
                            checked: true,
                            action_id: "ks_toggle".to_owned(),
                            bind: Some("state.flag".to_owned()),
                            disabled: false,
                            style: StyleSpec::default(),
                        },
                        UiNodeSpec::Input {
                            label: Some("Filter".to_owned()),
                            placeholder: Some("Type...".to_owned()),
                            value: "sonic".to_owned(),
                            action_id: "ks_input".to_owned(),
                            bind: Some("state.filter".to_owned()),
                            multiline: false,
                            style: StyleSpec::default(),
                        },
                        UiNodeSpec::CodeBlock {
                            code: "fn main() {}".to_owned(),
                            language: Some("rust".to_owned()),
                            show_line_numbers: true,
                            bind: None,
                            style: StyleSpec::default(),
                        },
                        UiNodeSpec::Table {
                            headers: vec!["Tier".to_owned(), "Pages".to_owned()],
                            rows: vec![vec!["VRAM".to_owned(), "148".to_owned()]],
                            bind: None,
                            style: StyleSpec::default(),
                        },
                        UiNodeSpec::Divider {
                            orientation: Orientation::Horizontal,
                            style: StyleSpec::default(),
                        },
                    ],
                }],
            }],
        };

        let out = state
            .execute_ui_tool(
                "ui.register_panel",
                json!({
                    "panel_id": "kitchen-sink-16",
                    "title": "Kitchen Sink 16",
                    "slot": "inspector",
                    "order": 0,
                    "root": kitchen_sink,
                }),
            )
            .expect("register kitchen sink");
        assert!(out.success);

        let env = Env::new(true, 1.0);
        let mut rt = Runtime::new(state, workbench_view, DEFAULT_WINDOW_SIZE, env);
        rt.frame(0.0);
        assert!(
            rt.presented("ks-card").is_some(),
            "registered kitchen-sink DSL panel must mount into inspector"
        );

        // Dispatch a real plugin action on quick-prompts and verify composer receives the prompt
        rt.state
            .dispatch_plugin_action("quick-prompts", "launch_code_review", None);
        assert!(
            rt.state.composer.text.contains("code-review"),
            "declarative JSON plugin button must emit prompt into Chat composer"
        );
    }

    #[test]
    fn headless_png_screenshots_render_all_four_flagship_scenes() {
        let root = repo_root();
        let docs_shots = root.join("docs").join("screenshots");
        std::fs::create_dir_all(&docs_shots).expect("create docs/screenshots");

        let brain_dir = std::env::var_os("SONIC_BRAIN_DIR").map(PathBuf::from);
        if let Some(ref bd) = brain_dir {
            std::fs::create_dir_all(bd).expect("create brain dir");
        }

        let scenes = [
            ("chat-obsidian", "01_chat_agent_obsidian_dark.png"),
            ("worktrees-context", "02_worktrees_diff_context_dark.png"),
            ("telemetry-benchmarks", "03_telemetry_benchmarks_dark.png"),
            ("malleable-alabaster", "04_malleable_ui_alabaster_light.png"),
        ];

        for (scene_name, filename) in scenes {
            let png_path = docs_shots.join(filename);
            let tree_path = std::env::temp_dir().join(format!("sonic_tree_{scene_name}.json"));
            let args = vec![
                "--scene".to_owned(),
                scene_name.to_owned(),
                "--size".to_owned(),
                "1440x900".to_owned(),
                "--scale".to_owned(),
                "1".to_owned(),
                "--snap".to_owned(),
                png_path.to_string_lossy().into_owned(),
                "--tree".to_owned(),
                tree_path.to_string_lossy().into_owned(),
            ];

            let _report = App::new(build_headless_app_spec())
                .args(args)
                .try_run_report()
                .unwrap_or_else(|e| panic!("headless snap failed for scene `{scene_name}`: {e}"));

            let meta = std::fs::metadata(&png_path)
                .unwrap_or_else(|_| panic!("PNG missing at {}", png_path.display()));
            assert!(
                meta.len() > 8_000,
                "PNG `{filename}` looks empty or blank ({} bytes)",
                meta.len()
            );

            let tree_raw = std::fs::read_to_string(&tree_path).expect("read dumped element tree");
            assert!(
                tree_raw.contains("sonic-workbench-root") && tree_raw.contains("workbench-footer"),
                "element tree for `{scene_name}` missing workbench roots"
            );

            if let Some(ref bd) = brain_dir {
                let dst = bd.join(filename);
                std::fs::copy(&png_path, &dst).expect("copy screenshot to brain dir");
            }
        }
    }
}
