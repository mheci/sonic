//! View 10: Plugins, Themes & Malleable UI Studio — live theme switcher, hot-reloaded
//! JSON / Rhai / WASM plugin cards with capability badges, rendered DSL previews,
//! inline Rhai live scratchpad, and live `ui.*` agent control command console.

use rune::{El, ScrollSpec, col, edit_access, el, row, text, text_input};
use serde_json::json;
use sonic_ext::{ButtonVariant, PluginKind, RadiusToken, ToneToken, parse_hex_rgba};

use crate::dsl_renderer::render_custom_panel;
use crate::state::SonicApp;
use crate::theme_tokens::{ResolvedTheme, badge, button_el, card, divider, section_header};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(section_header(
            t,
            "Plugins, Themes & Malleable UI Studio",
            Some("Hot-reload TOML themes, Declarative JSON / Rhai / WASM plugins, and live ui.* agent control".to_owned()),
        ))
        .child(
            row()
                .gap(6.0)
                .child(button_el(
                    t,
                    "studio-reload-ext",
                    "Hot-Reload All Presets",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.reload_all_extensions(),
                ))
                .child(button_el(
                    t,
                    "studio-inspect-tree",
                    "Run ui.inspect_tree",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| {
                        let _ = app.execute_ui_tool("ui.inspect_tree", json!({ "include_nodes": false }));
                    },
                )),
        );

    // 1. Live Theme Gallery (obsidian-dark, alabaster-light, phosphor-amber, + agent-created themes)
    let mut theme_cards = row().w_full().gap(10.0).flex_wrap();
    for sheet in s.ext.themes() {
        let active = sheet.id == s.ext.active_theme_id();
        let tid = sheet.id.clone();
        let swatches = [
            &sheet.palette.bg,
            &sheet.palette.surface_elevated,
            &sheet.palette.accent,
            &sheet.palette.accent_secondary,
            &sheet.palette.success,
        ];
        let mut swatch_row = row().gap(4.0);
        for hex_s in swatches {
            let sw_col = match parse_hex_rgba(hex_s) {
                Ok([r, g, b, a]) => rune::Color::srgba_u8(r, g, b, a),
                Err(_) => t.accent,
            };
            swatch_row = swatch_row.child(
                el().size(16.0, 16.0)
                    .radius(4.0)
                    .fill(sw_col)
                    .border(1.0, t.border),
            );
        }

        theme_cards = theme_cards.child(
            col()
                .key(format!("studio-theme-{}", sheet.id))
                .grow(1.0)
                .min_w(200.0)
                .padding(10.0)
                .gap(6.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(if active {
                    t.accent_subtle
                } else {
                    t.surface_elevated
                })
                .border(1.0, if active { t.accent } else { t.border })
                .on_press(move |app: &mut SonicApp| app.set_theme(&tid))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(text(sheet.name.clone()).font(t.body_bold()).color(t.text))
                        .child(badge(
                            t,
                            if active {
                                "ACTIVE"
                            } else {
                                sheet.variant.as_str()
                            },
                            if active {
                                ToneToken::Success
                            } else {
                                ToneToken::Muted
                            },
                        )),
                )
                .child(swatch_row)
                .child(
                    text(format!("id: {} • {}", sheet.id, sheet.typography.font_mono))
                        .font(t.mono_xs())
                        .color(t.text_muted),
                ),
        );
    }

    // 2. Loaded Plugins (Declarative JSON, Rhai, WASM) with toggle & capabilities badges
    let mut plugins_row = row().w_full().gap(10.0).flex_wrap().items_start();
    for plugin in s.ext.plugins() {
        let (kind_lbl, kind_tone) = match plugin.kind {
            PluginKind::Declarative => ("JSON", ToneToken::Accent),
            PluginKind::Rhai => ("RHAI", ToneToken::Success),
            PluginKind::Wasm => ("WASM", ToneToken::AccentSecondary),
        };
        let mut caps_row = row().w_full().gap(4.0).flex_wrap();
        for cap in &plugin.capabilities {
            caps_row = caps_row.child(badge(t, format!("{cap:?}"), ToneToken::Default));
        }
        if plugin.capabilities.is_empty() {
            caps_row = caps_row.child(badge(t, "DeclarativePure", ToneToken::Muted));
        }
        let pid = plugin.id.clone();
        let next_en = !plugin.enabled;

        plugins_row = plugins_row.child(
            card(t, true)
                .grow(1.0)
                .min_w(220.0)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(6.0)
                        .child(
                            text(plugin.name.clone())
                                .font(t.sm_bold())
                                .color(t.text)
                                .grow(1.0)
                                .truncate(),
                        )
                        .child(badge(t, kind_lbl, kind_tone)),
                )
                .child(
                    text(format!("id: {} • v{}", plugin.id, plugin.version))
                        .font(t.mono_xs())
                        .color(t.text_muted),
                )
                .child(caps_row)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(badge(
                            t,
                            if plugin.enabled {
                                "ENABLED"
                            } else {
                                "DISABLED"
                            },
                            if plugin.enabled {
                                ToneToken::Success
                            } else {
                                ToneToken::Danger
                            },
                        ))
                        .child(button_el(
                            t,
                            format!("studio-plug-tog-{}", plugin.id),
                            if plugin.enabled { "Disable" } else { "Enable" },
                            ButtonVariant::Secondary,
                            false,
                            move |app: &mut SonicApp| app.toggle_plugin(&pid, next_en),
                        )),
                ),
        );
    }

    // 3. Inline Rhai Live Scratchpad + Live ui.* Command Console side by side
    let rhai_card = card(t, false)
        .grow(1.0)
        .min_w(0.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text("INLINE RHAI LIVE SCRATCHPAD")
                        .font(t.xs_bold())
                        .color(t.text_muted),
                )
                .child(button_el(
                    t,
                    "studio-run-rhai",
                    "Run & Mount Panel",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.run_rhai_scratchpad(),
                )),
        )
        .child(
            text_input(&s.rhai_scratchpad, t.mono_xs())
                .key("studio-rhai-input")
                .label("Rhai UI scratchpad editor")
                .w_full()
                .min_h(120.0)
                .padding(8.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.code_bg)
                .border(1.0, t.border)
                .color(t.text)
                .return_inserts_newline(true)
                .on_edit(edit_access(|app: &mut SonicApp| &mut app.rhai_scratchpad)),
        )
        .child(
            text(s.rhai_output.clone())
                .font(t.mono_xs())
                .color(t.success)
                .wrap(),
        );

    let mut log_col = col().w_full().gap(3.0);
    for entry in s.ui_cmd_log.iter().rev().take(5).rev() {
        log_col = log_col.child(
            text(entry.clone())
                .font(t.mono_xs())
                .color(t.text_muted)
                .wrap(),
        );
    }

    let console_card = card(t, false)
        .grow(1.0)
        .min_w(0.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(text("LIVE ui.* AGENT CONTROL CONSOLE").font(t.xs_bold()).color(t.text_muted))
                .child(button_el(
                    t,
                    "studio-exec-uicmd",
                    "Execute ui.*",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.run_ui_command_console(),
                )),
        )
        .child(
            text_input(&s.ui_cmd_input, t.mono_xs())
                .key("studio-uicmd-input")
                .label("ui.* JSON command input")
                .w_full()
                .min_h(64.0)
                .padding(8.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.code_bg)
                .border(1.0, t.border)
                .color(t.text)
                .on_edit(edit_access(|app: &mut SonicApp| &mut app.ui_cmd_input)),
        )
        .child(
            row()
                .w_full()
                .gap(5.0)
                .flex_wrap()
                .child(button_el(
                    t,
                    "studio-quick-alabaster",
                    "ui.set_theme(alabaster)",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.set_theme("alabaster-light"),
                ))
                .child(button_el(
                    t,
                    "studio-quick-phosphor",
                    "ui.set_theme(phosphor)",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.set_theme("phosphor-amber"),
                ))
                .child(button_el(
                    t,
                    "studio-quick-panel",
                    "ui.register_panel(demo)",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| {
                        let _ = app.execute_ui_tool(
                            "ui.register_panel",
                            json!({
                                "panel_id": "agent-perf-banner",
                                "title": "Agent Live Telemetry Banner",
                                "slot": "inspector",
                                "order": 5,
                                "root": {
                                    "kind": "card",
                                    "title": "Agent-Registered Panel",
                                    "subtitle": "Mounted live via ui.register_panel",
                                    "elevated": true,
                                    "children": [
                                        {
                                            "kind": "row",
                                            "gap": "sm",
                                            "children": [
                                                { "kind": "badge", "label": "MALLEABLE UI", "tone": "accent" },
                                                { "kind": "badge", "label": "{{theme.name}}", "tone": "success" }
                                            ]
                                        },
                                        {
                                            "kind": "progress_bar",
                                            "label": "CUDA Graph Hit Ratio",
                                            "value": 96.4,
                                            "max": 100.0,
                                            "tone": "success"
                                        }
                                    ]
                                }
                            }),
                        );
                    },
                )),
        )
        .child(divider(t))
        .child(log_col);

    // 4. Live Rendered Plugin Panels Gallery
    let mut live_gallery = row().w_full().gap(10.0).flex_wrap().items_start();
    for panel in &s.rendered_panels {
        live_gallery = live_gallery.child(
            col()
                .grow(1.0)
                .min_w(260.0)
                .child(render_custom_panel(s, t, panel, "studio")),
        );
    }

    col()
        .key("view-plugins-studio")
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .child(header)
        .child(divider(t))
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .gap(12.0)
                .child(
                    card(t, false)
                        .child(
                            text("HOT-RELOADABLE THEMES (TOML / AGENT-PATCHED)")
                                .font(t.xs_bold())
                                .color(t.text_muted),
                        )
                        .child(theme_cards),
                )
                .child(
                    card(t, false)
                        .child(
                            text("ACTIVE EXTENSIONS (JSON / RHAI / WASM)")
                                .font(t.xs_bold())
                                .color(t.text_muted),
                        )
                        .child(plugins_row),
                )
                .child(
                    row()
                        .w_full()
                        .gap(12.0)
                        .items_start()
                        .child(rhai_card)
                        .child(console_card),
                )
                .child(
                    card(t, false)
                        .child(
                            text("LIVE RENDERED PLUGIN & AGENT PANELS (16-NODE DSL -> RUNE)")
                                .font(t.xs_bold())
                                .color(t.text_muted),
                        )
                        .child(live_gallery),
                ),
        )
}
