//! Flagship 3-column Sonic Studio desktop workbench shell and view router.

pub mod automations;
pub mod benchmarks;
pub mod chat;
pub mod context;
pub mod mcp_sandbox;
pub mod memory;
pub mod plugins_studio;
pub mod skills;
pub mod telemetry;
pub mod worktrees;

use rune::{Cx, El, ScrollSpec, col, el, row, text};
use sonic_ext::{ButtonVariant, PanelSlot, RadiusToken, ToneToken};
use sonic_sandbox::ApprovalMode;

use crate::dsl_renderer::render_custom_panel;
use crate::state::{InspectorTab, SonicApp, WorkspaceRoute};
use crate::theme_tokens::{
    ResolvedTheme, badge, button_el, card, divider, kv_row, progress_bar, sparkline, v_divider,
};

/// Root Rune view function rendering the complete Sonic Studio desktop workbench.
pub fn workbench_view(s: &SonicApp, _cx: &mut Cx<SonicApp>) -> El {
    let t = ResolvedTheme::from_sheet(s.ext.active_theme(), s.ext.layout());

    let top_bar = render_top_bar(s, &t);
    let left_sidebar = if s.ext.layout().sidebar_visible {
        Some(render_left_sidebar(s, &t))
    } else {
        None
    };
    let center_pane = render_center_workspace(s, &t);
    let right_inspector = if s.ext.layout().inspector_visible {
        Some(render_right_inspector(s, &t))
    } else {
        None
    };
    let footer = render_status_footer(s, &t);

    let mut body = row().key("workbench-body").w_full().grow(1.0).min_h(0.0);

    if let Some(sb) = left_sidebar {
        body = body.child(sb).child(v_divider(&t));
    }
    body = body.child(center_pane);
    if let Some(insp) = right_inspector {
        body = body.child(v_divider(&t)).child(insp);
    }

    col()
        .key("sonic-workbench-root")
        .w_full()
        .h_full()
        .fill(t.bg)
        .child(top_bar)
        .child(divider(&t))
        .child(body)
        .child(divider(&t))
        .child(footer)
}

fn render_top_bar(s: &SonicApp, t: &ResolvedTheme) -> El {
    let brand_dot = el().size(10.0, 10.0).radius(5.0).fill(t.accent);

    let active_wt = s
        .worktrees
        .get(s.active_worktree_idx)
        .map(|w| w.branch.as_str())
        .unwrap_or("feat/rune-gui");

    let left_group = row()
        .gap(10.0)
        .center_y()
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(brand_dot)
                .child(
                    text("SONIC STUDIO")
                        .font(t.body_bold())
                        .color(t.text)
                        .nowrap(),
                )
                .child(badge(t, "v0.1", ToneToken::Accent)),
        )
        .child(badge(
            t,
            format!("wt: {active_wt}"),
            ToneToken::AccentSecondary,
        ))
        .child(badge(
            t,
            if s.engine_connected {
                if s.ipc_available {
                    "IPC LIVE"
                } else {
                    "HTTP LIVE"
                }
            } else {
                "RTX 4060 PREVIEW"
            },
            if s.engine_connected {
                ToneToken::Success
            } else {
                ToneToken::Warning
            },
        ));

    // Quick theme switcher pills directly in the top bar
    let mut theme_pills = row().gap(4.0).center_y();
    for (tid, short_label) in [
        ("obsidian-dark", "Obsidian"),
        ("alabaster-light", "Alabaster"),
        ("phosphor-amber", "Phosphor"),
    ] {
        let active = s.ext.active_theme_id() == tid;
        let tid_owned = tid.to_owned();
        theme_pills = theme_pills.child(
            row()
                .key(format!("top-theme-{tid}"))
                .role("button")
                .label(format!("Theme {short_label}"))
                .focusable(true)
                .px(8.0)
                .py(3.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(if active {
                    t.accent_subtle
                } else {
                    t.surface_elevated
                })
                .border(1.0, if active { t.accent } else { t.border })
                .hover(t.hover_bg)
                .on_press(move |app: &mut SonicApp| app.set_theme(&tid_owned))
                .child(
                    text(short_label)
                        .font(t.xs_bold())
                        .color(if active { t.accent } else { t.text_muted })
                        .nowrap(),
                ),
        );
    }

    let inspector_btn = button_el(
        t,
        "top-toggle-inspector",
        if s.ext.layout().inspector_visible {
            "Hide Inspector"
        } else {
            "Show Inspector"
        },
        ButtonVariant::Ghost,
        false,
        |app: &mut SonicApp| app.toggle_inspector(),
    );

    row()
        .key("workbench-topbar")
        .w_full()
        .h(44.0)
        .px(14.0)
        .fill(t.surface)
        .justify_between()
        .center_y()
        .child(left_group)
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(theme_pills)
                .child(inspector_btn),
        )
}

fn render_left_sidebar(s: &SonicApp, t: &ResolvedTheme) -> El {
    let mut nav_col = col().w_full().gap(3.0);
    for route in WorkspaceRoute::ALL {
        let active = s.route == route;
        nav_col = nav_col.child(
            row()
                .key(format!("nav-{}", route.slug()))
                .role("tab")
                .label(route.label())
                .focusable(true)
                .w_full()
                .px(10.0)
                .py(6.0)
                .gap(8.0)
                .center_y()
                .radius(t.radius(RadiusToken::Md))
                .fill(if active { t.accent_subtle } else { t.surface })
                .border(
                    1.0,
                    if active {
                        t.accent.alpha(0.65)
                    } else {
                        t.surface
                    },
                )
                .hover(t.hover_bg)
                .on_press(move |app: &mut SonicApp| app.navigate(route))
                .child(
                    text(route.short_tag())
                        .font(t.mono_xs())
                        .color(if active { t.accent } else { t.text_muted })
                        .w(18.0)
                        .nowrap(),
                )
                .child(
                    text(route.label())
                        .font(if active { t.sm_bold() } else { t.sm_medium() })
                        .color(if active { t.text } else { t.text_muted })
                        .grow(1.0)
                        .truncate(),
                ),
        );
    }

    // Active sessions switcher
    let mut sessions_col = col().w_full().gap(4.0);
    for (sid, title) in &s.sessions {
        let selected = *sid == s.session_id;
        let sid_clone = sid.clone();
        sessions_col = sessions_col.child(
            row()
                .key(format!("session-{sid}"))
                .role("button")
                .label(title.clone())
                .focusable(true)
                .w_full()
                .px(8.0)
                .py(5.0)
                .gap(6.0)
                .center_y()
                .radius(t.radius(RadiusToken::Sm))
                .fill(if selected {
                    t.surface_elevated
                } else {
                    t.surface
                })
                .border(1.0, if selected { t.border } else { t.surface })
                .hover(t.hover_bg)
                .on_press(move |app: &mut SonicApp| {
                    app.session_id = sid_clone.clone();
                    let _ = app.ext.notify_session_start(&sid_clone);
                    app.refresh_plugin_panels();
                })
                .child(el().size(6.0, 6.0).radius(3.0).fill(if selected {
                    t.success
                } else {
                    t.text_muted.alpha(0.4)
                }))
                .child(
                    text(title.clone())
                        .font(t.xs())
                        .color(if selected { t.text } else { t.text_muted })
                        .grow(1.0)
                        .truncate(),
                ),
        );
    }

    // Compact model & tier badge card at bottom of sidebar
    let vram_gb = s.telemetry.vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let vram_tot = (s.telemetry.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)).max(0.1);
    let model_card = card(t, true)
        .key("sidebar-model-card")
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(text("ACTIVE ENGINE").font(t.xs_bold()).color(t.text_muted))
                .child(badge(
                    t,
                    s.selected_tier.as_cli_str().to_uppercase(),
                    ToneToken::Accent,
                )),
        )
        .child(
            text(s.active_model_name.clone())
                .font(t.sm_bold())
                .color(t.text)
                .truncate(),
        )
        .child(
            row()
                .w_full()
                .gap(4.0)
                .flex_wrap()
                .child(badge(
                    t,
                    format!("KV {}", s.selected_kv_dtype.as_cli_str().to_uppercase()),
                    ToneToken::Default,
                ))
                .child(badge(
                    t,
                    if s.mtp_enabled { "MTP K=4" } else { "MTP OFF" },
                    if s.mtp_enabled {
                        ToneToken::AccentSecondary
                    } else {
                        ToneToken::Muted
                    },
                ))
                .child(badge(
                    t,
                    if s.mmproj_enabled {
                        "MMPROJ"
                    } else {
                        "TEXT ONLY"
                    },
                    if s.mmproj_enabled {
                        ToneToken::Success
                    } else {
                        ToneToken::Muted
                    },
                )),
        )
        .child(progress_bar(
            t,
            Some(&format!("VRAM {vram_gb:.2} / {vram_tot:.1} GiB")),
            vram_gb,
            vram_tot,
            if s.telemetry.vram_utilization_pct() > 88.0 {
                ToneToken::Danger
            } else {
                ToneToken::Accent
            },
            true,
        ));

    let scroll_top = col()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .gap(12.0)
        .child(
            col()
                .w_full()
                .gap(4.0)
                .child(
                    text("WORKBENCH")
                        .font(t.xs_bold())
                        .color(t.text_muted)
                        .px(4.0),
                )
                .child(nav_col),
        )
        .child(divider(t))
        .child(
            col()
                .w_full()
                .gap(4.0)
                .child(
                    text("SESSIONS & WORKTREES")
                        .font(t.xs_bold())
                        .color(t.text_muted)
                        .px(4.0),
                )
                .child(sessions_col),
        );

    col()
        .key("workbench-sidebar")
        .w(232.0)
        .h_full()
        .min_h(0.0)
        .padding(10.0)
        .gap(10.0)
        .fill(t.surface)
        .child(scroll_top)
        .child(model_card)
}

fn render_center_workspace(s: &SonicApp, t: &ResolvedTheme) -> El {
    let view_el = match s.route {
        WorkspaceRoute::Chat => chat::render(s, t),
        WorkspaceRoute::Worktrees => worktrees::render(s, t),
        WorkspaceRoute::Context => context::render(s, t),
        WorkspaceRoute::Memory => memory::render(s, t),
        WorkspaceRoute::Skills => skills::render(s, t),
        WorkspaceRoute::McpSandbox => mcp_sandbox::render(s, t),
        WorkspaceRoute::Automations => automations::render(s, t),
        WorkspaceRoute::Telemetry => telemetry::render(s, t),
        WorkspaceRoute::Benchmarks => benchmarks::render(s, t),
        WorkspaceRoute::PluginsStudio => plugins_studio::render(s, t),
    };

    col()
        .key("workbench-center")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .fill(t.bg)
        .child(view_el)
}

fn render_right_inspector(s: &SonicApp, t: &ResolvedTheme) -> El {
    let mut tabs = row()
        .w_full()
        .gap(4.0)
        .padding(4.0)
        .radius(t.radius(RadiusToken::Md))
        .fill(t.code_bg)
        .border(1.0, t.border);

    for tab in InspectorTab::ALL {
        let active = s.inspector_tab == tab;
        tabs = tabs.child(
            row()
                .key(format!("insp-tab-{}", tab.slug()))
                .role("tab")
                .label(tab.label())
                .focusable(true)
                .grow(1.0)
                .py(5.0)
                .center()
                .radius(t.radius(RadiusToken::Sm))
                .fill(if active {
                    t.surface_elevated
                } else {
                    t.code_bg
                })
                .border(
                    1.0,
                    if active {
                        t.accent.alpha(0.6)
                    } else {
                        t.code_bg
                    },
                )
                .hover(t.hover_bg)
                .on_press(move |app: &mut SonicApp| app.set_inspector_tab(tab))
                .child(
                    text(tab.label())
                        .font(t.xs_bold())
                        .color(if active { t.accent } else { t.text_muted })
                        .nowrap(),
                ),
        );
    }

    let body = match s.inspector_tab {
        InspectorTab::Context => render_inspector_context(s, t),
        InspectorTab::Memory => render_inspector_memory(s, t),
        InspectorTab::Plugins => render_inspector_plugins(s, t),
        InspectorTab::Telemetry => render_inspector_telemetry(s, t),
    };

    col()
        .key("workbench-inspector")
        .w(328.0)
        .h_full()
        .min_h(0.0)
        .padding(10.0)
        .gap(10.0)
        .fill(t.surface)
        .child(tabs)
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .gap(10.0)
                .child(body),
        )
}

fn render_inspector_context(s: &SonicApp, t: &ResolvedTheme) -> El {
    let bd = s.context.breakdown();
    let max_t = bd.max_context_tokens.max(1) as f64;
    let total_f = bd.total_tokens as f64;
    let denom = bd.total_tokens.max(1) as f32;
    let stacked = row()
        .w_full()
        .h(10.0)
        .gap(1.0)
        .radius(t.radius(RadiusToken::Pill))
        .fill(t.code_bg)
        .border(1.0, t.border)
        .child(
            el().w_frac((bd.system as f32 / denom).max(0.04))
                .h_full()
                .fill(t.accent),
        )
        .child(
            el().w_frac((bd.rules as f32 / denom).max(0.04))
                .h_full()
                .fill(t.warning),
        )
        .child(
            el().w_frac((bd.skills as f32 / denom).max(0.08))
                .h_full()
                .fill(t.success),
        )
        .child(
            el().w_frac((bd.memory as f32 / denom).max(0.06))
                .h_full()
                .fill(t.accent_secondary),
        )
        .child(
            el().w_frac((bd.history as f32 / denom).max(0.10))
                .h_full()
                .fill(t.text_muted),
        );

    card(t, true)
        .child(
            row()
                .w_full()
                .justify_between()
                .child(text("CONTEXT BUDGET").font(t.xs_bold()).color(t.text_muted))
                .child(badge(
                    t,
                    format!("{} / {} tok", bd.total_tokens, bd.max_context_tokens),
                    ToneToken::Accent,
                )),
        )
        .child(progress_bar(
            t,
            Some("Window Utilization"),
            total_f,
            max_t,
            if bd.utilization_pct > 85.0 {
                ToneToken::Danger
            } else {
                ToneToken::Accent
            },
            true,
        ))
        .child(stacked)
        .child(divider(t))
        .child(kv_row(
            t,
            "System",
            &format!("{} tok", bd.system),
            ToneToken::Accent,
        ))
        .child(kv_row(
            t,
            "Rules",
            &format!("{} tok", bd.rules),
            ToneToken::Warning,
        ))
        .child(kv_row(
            t,
            "Skills",
            &format!("{} tok", bd.skills),
            ToneToken::Success,
        ))
        .child(kv_row(
            t,
            "Memory",
            &format!("{} tok", bd.memory),
            ToneToken::AccentSecondary,
        ))
        .child(kv_row(
            t,
            "Files",
            &format!("{} tok", bd.files),
            ToneToken::Default,
        ))
        .child(kv_row(
            t,
            "Tools",
            &format!("{} tok", bd.tools),
            ToneToken::Muted,
        ))
        .child(kv_row(
            t,
            "History",
            &format!("{} tok", bd.history),
            ToneToken::Default,
        ))
        .child(kv_row(
            t,
            "KV Prefix Cached",
            &format!("{} tok", bd.kv_cached),
            ToneToken::Success,
        ))
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(button_el(
                    t,
                    "insp-ctx-open",
                    "Open Context View",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.navigate(WorkspaceRoute::Context),
                ))
                .child(button_el(
                    t,
                    "insp-ctx-compact",
                    "Compact",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.apply_compaction(),
                )),
        )
}

fn render_inspector_memory(s: &SonicApp, t: &ResolvedTheme) -> El {
    let mut stack = col().w_full().gap(8.0);
    for entry in s.memory_entries.iter().take(4) {
        stack = stack.child(
            card(t, true)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .gap(6.0)
                        .child(
                            text(entry.title.clone())
                                .font(t.sm_bold())
                                .color(t.text)
                                .grow(1.0)
                                .truncate(),
                        )
                        .child(badge(
                            t,
                            entry.layer.as_str().to_uppercase(),
                            if entry.pinned {
                                ToneToken::Accent
                            } else {
                                ToneToken::Muted
                            },
                        )),
                )
                .child(
                    text(entry.content.clone())
                        .font(t.xs())
                        .color(t.text_muted)
                        .wrap(),
                ),
        );
    }
    stack.child(button_el(
        t,
        "insp-mem-open",
        "Open Hermes Memory",
        ButtonVariant::Secondary,
        false,
        |app: &mut SonicApp| app.navigate(WorkspaceRoute::Memory),
    ))
}

fn render_inspector_plugins(s: &SonicApp, t: &ResolvedTheme) -> El {
    let mut stack = col().w_full().gap(10.0);
    let inspector_panels: Vec<_> = s
        .rendered_panels
        .iter()
        .filter(|p| matches!(p.slot, PanelSlot::Inspector | PanelSlot::Sidebar))
        .collect();

    if inspector_panels.is_empty() {
        stack = stack.child(
            card(t, true).child(
                text("No enabled inspector plugins. Enable JSON, Rhai, or WASM plugins in Plugins Studio.")
                    .font(t.sm())
                    .color(t.text_muted)
                    .wrap(),
            ),
        );
    } else {
        for panel in inspector_panels {
            stack = stack.child(render_custom_panel(s, t, panel, "insp"));
        }
    }
    stack
}

fn render_inspector_telemetry(s: &SonicApp, t: &ResolvedTheme) -> El {
    let tel = &s.telemetry;
    let vram_gb = tel.vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let vram_tot = (tel.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)).max(0.1);
    let ram_gb = tel.ram_cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    col().w_full().gap(8.0).child(
        card(t, true)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .child(
                        text("LIVE TELEMETRY (60 HZ)")
                            .font(t.xs_bold())
                            .color(t.text_muted),
                    )
                    .child(badge(
                        t,
                        format!("{} C", tel.gpu_temp_c),
                        ToneToken::Success,
                    )),
            )
            .child(progress_bar(
                t,
                Some(&format!("GDDR6 VRAM ({vram_gb:.2}/{vram_tot:.1} GiB)")),
                vram_gb,
                vram_tot,
                ToneToken::Accent,
                true,
            ))
            .child(sparkline(
                t,
                Some("Decode Speed (tok/s)"),
                &s.decode_history,
                Some(0.0),
                None,
                ToneToken::Success,
                48.0,
            ))
            .child(sparkline(
                t,
                Some("VRAM Footprint (GiB)"),
                &s.vram_history,
                Some(0.0),
                Some(8.0),
                ToneToken::Accent,
                42.0,
            ))
            .child(divider(t))
            .child(kv_row(
                t,
                "L2 Pinned RAM",
                &format!("{ram_gb:.2} GiB"),
                ToneToken::AccentSecondary,
            ))
            .child(kv_row(
                t,
                "L3 NVMe Read",
                &format!("{:.2} GB/s", tel.nvme_bandwidth_gbps),
                ToneToken::Warning,
            ))
            .child(kv_row(
                t,
                "PureLRU KV Pages",
                &format!(
                    "{}V / {}R / {}N",
                    tel.kv_pages_vram, tel.kv_pages_ram, tel.kv_pages_nvme
                ),
                ToneToken::Default,
            ))
            .child(kv_row(
                t,
                "CUDA Graph Hits",
                &format!("{}", tel.cuda_graph_hits),
                ToneToken::Success,
            )),
    )
}

fn render_status_footer(s: &SonicApp, t: &ResolvedTheme) -> El {
    let tel = &s.telemetry;
    let vram_gb = tel.vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let vram_tot = (tel.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)).max(0.1);
    let vram_frac = (vram_gb / vram_tot).clamp(0.02, 1.0) as f32;

    let sandbox_str = match s.approval_mode {
        ApprovalMode::Ask => "Sandbox: Ask",
        ApprovalMode::AutoSafe => "Sandbox: AutoSafe",
        ApprovalMode::FullAuto => "Sandbox: FullAuto",
    };

    let mini_vram_bar = row()
        .w(78.0)
        .h(6.0)
        .radius(3.0)
        .fill(t.code_bg)
        .border(1.0, t.border)
        .child(el().w_frac(vram_frac).h_full().radius(3.0).fill(t.accent));

    row()
        .key("workbench-footer")
        .w_full()
        .h(30.0)
        .px(12.0)
        .fill(t.surface)
        .justify_between()
        .center_y()
        .child(
            row()
                .gap(10.0)
                .center_y()
                .child(
                    text(s.active_model_name.clone())
                        .font(t.mono_xs())
                        .color(t.text)
                        .nowrap(),
                )
                .child(badge(
                    t,
                    tel.tier_mode.as_cli_str().to_uppercase(),
                    ToneToken::Accent,
                ))
                .child(badge(
                    t,
                    format!("KV: {}", tel.kv_dtype.as_cli_str().to_uppercase()),
                    ToneToken::Default,
                ))
                .child(
                    text(format!("{:.1} tok/s", tel.decode_tok_per_sec))
                        .font(t.mono_xs())
                        .color(t.success)
                        .nowrap(),
                )
                .child(
                    text(format!("MTP {:.2}x", tel.mtp_speedup))
                        .font(t.mono_xs())
                        .color(t.accent_secondary)
                        .nowrap(),
                ),
        )
        .child(
            row()
                .gap(10.0)
                .center_y()
                .child(
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(
                            text(format!("VRAM {vram_gb:.2}/{vram_tot:.1}G"))
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .nowrap(),
                        )
                        .child(mini_vram_bar),
                )
                .child(badge(t, sandbox_str, ToneToken::Warning))
                .child(
                    text(format!("Theme: {}", t.name))
                        .font(t.xs())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
}
