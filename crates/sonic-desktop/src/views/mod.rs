//! Pitch-Obsidian Edge-to-Edge Workstation Shell (T3 Code + OpenCode + Codex layout):
//! - Seamless 1px-hairlined left T3 Code Inbox V2 rail (`w: 274px`)
//! - Edge-to-edge main workspace stage with minimalist project/thread breadcrumb header
//!   and 3 clean monochrome right-edge toggle icons + per-session sandbox pill
//! - Floating rounded right Workspace & Lineage card (or expanded Review drawer)
//! - True floating overlays: centered `Ctrl+K` Command Palette with dim scrim and
//!   anchored per-session Effective-Capabilities sandbox popover

pub mod drawer;
pub mod onboarding;
pub mod panels;
pub mod session;
pub mod sidebar;

use rune::{
    Align, Color, Cursor, Cx, El, ScrollSpec, Side, col, edit_access, memo, row, text, text_input,
};

use crate::config::SettingsSection;
use crate::inbox::SandboxProfile;
use crate::state::{CenterView, DrawerTab, OnboardingTab, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, apply_floating_elevation, hairline_h, hairline_v, icon_btn, icons, keycap,
    micro_badge, pill_button, project_badge, svg_icon,
};

/// Root Rune view rendering the pitch-obsidian edge-to-edge T3 Code workstation shell.
pub fn workbench_view(s: &SonicLinuxApp, _cx: &mut Cx<SonicLinuxApp>) -> El {
    let t = &s.tokens;
    let is_rtl = s.locale.is_rtl();

    let left_rail = if s.sidebar_open {
        let sidebar_ver = (
            (
                s.theme_mode,
                s.locale,
                s.config.font_scale_pct,
                s.center_view,
                s.home_landing,
                s.inbox_filters_open,
                s.search_bar_open,
                s.working_expanded,
            ),
            (
                s.inbox.selected_id.as_str(),
                s.inbox.filter,
                s.inbox.settled_expanded,
                s.inbox.search_query.as_str(),
                s.search_input.text.as_str(),
                s.inbox.threads.len(),
                s.speed_mode,
                s.config.projects.len(),
            ),
            (s.model_loaded, s.active_model_idx, s.available_models.len()),
        );
        Some(memo("sonic-left-sidebar", sidebar_ver, || {
            sidebar::render_left_rail(s, t)
        }))
    } else {
        None
    };
    let center_stage = render_center_stage(s, t);

    let mut panes = row().key("sonic-panes").w_full().grow(1.0).min_h(0.0);

    if is_rtl {
        panes = panes.child(center_stage);
        if let Some(lr) = left_rail {
            panes = panes.child(hairline_v(t)).child(lr);
        }
    } else {
        if let Some(lr) = left_rail {
            panes = panes.child(lr).child(hairline_v(t));
        }
        panes = panes.child(center_stage);
    }

    let mut root = col()
        .key("sonic-desktop-root")
        .w_full()
        .h_full()
        .fill(t.panel)
        .child(panes);

    // Anchored floating per-session sandbox capabilities popover
    if s.capabilities_popover_open {
        root = root.child(render_capabilities_popover_overlay(s, t));
    }

    // Anchored floating real local model switcher above composer picker
    if s.model_picker_open {
        root = root.child(render_model_picker_popover(s, t));
    }

    // Centered floating Ctrl+K Command Palette modal over dim scrim
    if s.palette_open {
        root = root.child(render_command_palette_modal(s, t));
    }

    // First-run Onboarding / Model Setup modal
    if s.onboarding.open {
        root = root.child(onboarding::render_onboarding_modal(s, t));
    }

    root
}

fn render_center_stage(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let header = render_top_breadcrumb_header(s, t);

    let main_body = match s.center_view {
        CenterView::Session => session::render_session_view(s, t),
        CenterView::Skills => panels::render_skills_view(s, t),
        CenterView::Swarm => panels::render_swarm_view(s, t),
        CenterView::Diagnostics => panels::render_diagnostics_view(s, t),
        CenterView::Sandbox => panels::render_sandbox_view(s, t),
        CenterView::Terminal => panels::render_terminal_view(s, t),
        CenterView::Worktrees => panels::render_worktrees_view(s, t),
        CenterView::Settings => panels::render_settings_view(s, t),
    };

    // Floating right inspector card sits cleanly alongside the session stage (matching reference)
    let stage_row = if s.drawer_open {
        let drawer_ver = (
            (
                s.theme_mode,
                s.locale,
                s.config.font_scale_pct,
                s.drawer_tab,
                s.inbox.selected_id.as_str(),
                s.active_sandbox_profile(),
            ),
            (
                s.harness.selected_worktree_idx,
                s.harness.open_diagnostic_count(),
                s.harness.terminal_lines.len(),
                s.terminal_input.text.as_str(),
                s.runtime.decode_tok_per_sec.to_bits(),
                s.config.engine.kv_quant,
                s.harness.audit_log.entries().len(),
            ),
        );
        let right_card = memo("sonic-right-drawer", drawer_ver, || {
            drawer::render_right_drawer(s, t)
        });
        if s.locale.is_rtl() {
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .child(right_card)
                .child(main_body)
        } else {
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .child(main_body)
                .child(right_card)
        }
    } else {
        row().w_full().grow(1.0).min_h(0.0).child(main_body)
    };

    col()
        .key("sonic-center-pane")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .fill(t.panel)
        .child(header)
        .child(hairline_h(t))
        .child(stage_row)
}

fn render_top_breadcrumb_header(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let profile = s.active_sandbox_profile();
    let mut left = row().gap(8.0).center_y().grow(1.0).min_w(0.0);

    if !s.sidebar_open {
        left = left.child(icon_btn(
            t,
            "hdr-toggle-sidebar",
            "Show sidebar",
            &icons::LAYOUT_LEFT,
            false,
            |app: &mut SonicLinuxApp| app.toggle_sidebar(),
        ));
    }

    match s.center_view {
        CenterView::Session => {
            let (proj, title) = if s.home_landing {
                (
                    s.config
                        .projects
                        .first()
                        .map(|p| p.name.clone())
                        .unwrap_or_else(|| "sonic".to_owned()),
                    "New thread".to_owned(),
                )
            } else if let Some(thr) = s.inbox.selected() {
                (thr.project.clone(), thr.title.clone())
            } else {
                ("sonic".to_owned(), "New thread".to_owned())
            };

            left = left
                .child(
                    row()
                        .key("hdr-project-breadcrumb")
                        .role("button")
                        .label("Open project & directory controls")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .gap(6.0)
                        .px(5.0)
                        .py(3.0)
                        .radius(6.0)
                        .hover(t.hover)
                        .center_y()
                        .on_press(|app: &mut SonicLinuxApp| {
                            app.settings_section = SettingsSection::Projects;
                            app.set_center_view(CenterView::Settings);
                        })
                        .child(project_badge(t, &proj))
                        .child(text(proj).font(t.text_sm()).color(t.text_muted).nowrap()),
                )
                .child(text("/").font(t.text_sm()).color(t.text_faint).nowrap())
                .child(text(title).font(t.text_sm_bold()).color(t.text).truncate());
        }
        other => {
            left = left
                .child(project_badge(t, "sonic"))
                .child(text("sonic").font(t.text_sm()).color(t.text_muted).nowrap())
                .child(text("/").font(t.text_sm()).color(t.text_faint).nowrap())
                .child(
                    text(other.title().to_owned())
                        .font(t.text_sm_bold())
                        .color(t.text)
                        .truncate(),
                );
        }
    }

    // Compact right utility buttons matching reference screenshot + sandbox quick-switcher pill
    let cap_btn = row()
        .key("hdr-capabilities-pill")
        .role("button")
        .label("Per-session sandbox capabilities")
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(8.0)
        .py(4.0)
        .gap(5.5)
        .radius(6.0)
        .continuous_corners()
        .fill(if s.capabilities_popover_open {
            t.surface_active
        } else {
            Color::TRANSPARENT
        })
        .border(
            t.hairline_width,
            if s.capabilities_popover_open {
                t.border_strong
            } else {
                t.border_subtle
            },
        )
        .hover(t.hover)
        .center_y()
        .on_press(|app: &mut SonicLinuxApp| {
            app.capabilities_popover_open = !app.capabilities_popover_open;
        })
        .child(svg_icon(&icons::SHIELD, 12.5, t.tone_fg(profile.tone())))
        .child(
            text(profile.label())
                .font(t.text_xs_bold())
                .color(t.text_muted)
                .nowrap(),
        );

    let right = row()
        .gap(3.0)
        .center_y()
        .child(cap_btn)
        .child(icon_btn(
            t,
            "hdr-open-pty",
            "Toggle sandbox terminal",
            &icons::TERMINAL,
            s.drawer_open && s.drawer_tab == DrawerTab::Terminal,
            |app: &mut SonicLinuxApp| {
                if app.drawer_open && app.drawer_tab == DrawerTab::Terminal {
                    app.drawer_open = false;
                } else {
                    app.open_drawer_tab(DrawerTab::Terminal);
                }
            },
        ))
        .child(icon_btn(
            t,
            "hdr-open-diff",
            "Toggle diff review",
            &icons::SPLIT,
            s.drawer_open && s.drawer_tab == DrawerTab::Diff,
            |app: &mut SonicLinuxApp| {
                if app.drawer_open && app.drawer_tab == DrawerTab::Diff {
                    app.drawer_open = false;
                } else {
                    app.open_drawer_tab(DrawerTab::Diff);
                }
            },
        ))
        .child(icon_btn(
            t,
            "hdr-toggle-drawer",
            "Toggle workspace inspector card",
            if s.drawer_open {
                &icons::LAYOUT_RIGHT_FULL
            } else {
                &icons::LAYOUT_RIGHT
            },
            s.drawer_open,
            |app: &mut SonicLinuxApp| app.toggle_drawer(),
        ));

    row()
        .key("sonic-top-header")
        .w_full()
        .h(44.0)
        .px(16.0)
        .gap(12.0)
        .justify_between()
        .center_y()
        .child(left)
        .child(right)
}

/// Anchored floating model switcher listing ONLY real verified local models on disk.
fn render_model_picker_popover(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut rows = col().w_full().gap(2.0);
    if s.config.local_models.is_empty() {
        rows = rows.child(
            col()
                .w_full()
                .px(10.0)
                .py(10.0)
                .gap(4.0)
                .child(
                    text("No local models configured yet")
                        .font(t.text_xs_bold())
                        .color(t.text),
                )
                .child(
                    text("Download one or point Sonic at an existing .gguf / .safetensors file.")
                        .font(t.text_xs())
                        .color(t.text_faint)
                        .wrap(),
                ),
        );
    } else {
        for (idx, m) in s.config.local_models.iter().enumerate() {
            let active = s.model_loaded && idx == s.active_model_idx;
            let mods = m.module_summary();
            let sub = if mods.is_empty() {
                m.quant.clone().unwrap_or_else(|| m.format.to_uppercase())
            } else {
                mods.join(" · ")
            };
            rows = rows.child(
                row()
                    .key(format!("model-pop-item-{idx}"))
                    .role("button")
                    .label(m.name.clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(10.0)
                    .py(7.0)
                    .gap(8.0)
                    .radius(7.0)
                    .fill(if active {
                        t.surface_active
                    } else {
                        Color::TRANSPARENT
                    })
                    .hover(t.hover)
                    .justify_between()
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp| app.load_or_swap_model(idx))
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(1.0)
                            .child(
                                text(m.name.clone())
                                    .font(t.text_xs_bold())
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(text(sub).font(t.text_2xs()).color(t.text_faint).truncate()),
                    )
                    .child(if active {
                        svg_icon(&icons::CIRCLE_CHECK, 13.0, t.accent)
                    } else {
                        rune::el()
                    }),
            );
        }
    }

    let card = apply_floating_elevation(
        t,
        col()
            .key("model-picker-popover")
            .w(320.0)
            .padding(8.0)
            .gap(6.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.composer_bg)
            .border(t.hairline_width, t.border_strong)
            .child(
                row()
                    .w_full()
                    .px(6.0)
                    .py(2.0)
                    .justify_between()
                    .center_y()
                    .child(text("Local models").font(t.text_2xs()).color(t.text_faint))
                    .child(if s.model_loaded {
                        pill_button(
                            t,
                            "model-pop-unload",
                            "Unload",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| {
                                app.unload_active_model();
                                app.model_picker_open = false;
                            },
                        )
                    } else {
                        rune::el()
                    }),
            )
            .child(rows)
            .child(hairline_h(t))
            .child(
                row()
                    .key("model-pop-add-btn")
                    .role("button")
                    .label("Add or download model")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(10.0)
                    .py(7.0)
                    .gap(7.0)
                    .radius(7.0)
                    .hover(t.hover)
                    .center_y()
                    .on_press(|app: &mut SonicLinuxApp| {
                        app.open_onboarding(OnboardingTab::Download);
                    })
                    .child(svg_icon(&icons::PLUS, 13.0, t.accent))
                    .child(
                        text("Download or add local model...")
                            .font(t.text_xs_bold())
                            .color(t.accent),
                    ),
            ),
    )
    .anchored("picker-model", Side::Top, Align::End, 8.0);

    col()
        .key("model-picker-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .on_press(|app: &mut SonicLinuxApp| app.model_picker_open = false)
        .child(card)
}

/// Anchored floating per-session sandbox preferences popover.
fn render_capabilities_popover_overlay(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let caps = s.active_capabilities();

    let mut preset_row = row().w_full().gap(4.0).center_y();
    for prof in SandboxProfile::ALL {
        let active = prof == caps.profile;
        preset_row = preset_row.child(
            row()
                .key(format!("cap-prof-{}", prof.label()))
                .role("button")
                .label(prof.label())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .grow(1.0)
                .py(5.0)
                .radius(6.0)
                .continuous_corners()
                .fill(if active {
                    t.surface_active
                } else {
                    Color::TRANSPARENT
                })
                .border(
                    t.hairline_width,
                    if active {
                        t.border_strong
                    } else {
                        Color::TRANSPARENT
                    },
                )
                .hover(t.hover)
                .center()
                .on_press(move |app: &mut SonicLinuxApp| app.set_sandbox_profile(prof))
                .child(
                    text(prof.label())
                        .font(t.text_xs_bold())
                        .color(if active { t.text } else { t.text_muted })
                        .nowrap(),
                ),
        );
    }

    let spec_row = |label: &str, value: &str| {
        row()
            .w_full()
            .gap(10.0)
            .py(5.0)
            .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
            .child(
                text(label.to_owned())
                    .font(t.text_xs())
                    .color(t.text_faint)
                    .w(78.0)
                    .nowrap(),
            )
            .child(
                text(value.to_owned())
                    .font(t.mono_xs())
                    .color(t.text)
                    .grow(1.0)
                    .wrap(),
            )
    };

    let card = apply_floating_elevation(
        t,
        col()
            .key("effective-capabilities-popover")
            .w(430.0)
            .padding(14.0)
            .gap(10.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.composer_bg)
            .border(t.hairline_width, t.border_strong)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(
                        row()
                            .gap(7.0)
                            .center_y()
                            .child(svg_icon(
                                &icons::SHIELD,
                                15.0,
                                t.tone_fg(caps.profile.tone()),
                            ))
                            .child(
                                text("Per-session runtime sandbox")
                                    .font(t.text_sm_bold())
                                    .color(t.text),
                            ),
                    )
                    .child(icon_btn(
                        t,
                        "cap-close-btn",
                        "Close sandbox popover",
                        &icons::CLOSE,
                        false,
                        |app: &mut SonicLinuxApp| app.capabilities_popover_open = false,
                    )),
            )
            .child(
                row()
                    .w_full()
                    .padding(3.0)
                    .radius(8.0)
                    .fill(t.panel)
                    .border(t.hairline_width, t.border_subtle)
                    .child(preset_row),
            )
            .child(
                col()
                    .w_full()
                    .child(spec_row("Namespaces", &caps.namespaces))
                    .child(spec_row("Seccomp", &caps.seccomp))
                    .child(spec_row("Filesystem", &caps.filesystem))
                    .child(spec_row("Network", &caps.network)),
            )
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(
                        row()
                            .gap(5.0)
                            .center_y()
                            .child(svg_icon(&icons::LOCK, 12.0, t.success))
                            .child(
                                text(format!(
                                    "RAM {}GiB · CPU {}% · Loopback",
                                    s.config.sandbox.memory_limit_gib,
                                    s.config.sandbox.cpu_limit_pct
                                ))
                                .font(t.mono_xs())
                                .color(t.text_muted),
                            ),
                    )
                    .child(pill_button(
                        t,
                        "cap-open-full-sandbox",
                        "Configure rules",
                        false,
                        false,
                        |app: &mut SonicLinuxApp| {
                            app.capabilities_popover_open = false;
                            app.settings_section = SettingsSection::Sandbox;
                            app.set_center_view(CenterView::Settings);
                        },
                    )),
            ),
    );

    card.anchored("hdr-capabilities-pill", Side::Bottom, Align::End, 8.0)
}

/// Centered floating `Ctrl+K` Command Palette modal over dim scrim.
fn render_command_palette_modal(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let items = s.inbox.palette_items(&s.palette_input.text);
    let mut list = col().w_full().gap(2.0);

    for (idx, item) in items.iter().take(9).enumerate() {
        let item_id = item.id.clone();
        let highlighted = idx == 0;
        let item_icon = match item.category.as_str() {
            "Thread" => &icons::WORKSPACE,
            "View" => &icons::SPLIT,
            _ => &icons::TERMINAL,
        };
        list = list.child(
            row()
                .key(format!("pal-item-{item_id}"))
                .role("button")
                .label(item.title.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(10.0)
                .py(8.0)
                .gap(10.0)
                .justify_between()
                .center_y()
                .radius(7.0)
                .continuous_corners()
                .fill(if highlighted {
                    t.surface_active
                } else {
                    Color::TRANSPARENT
                })
                .hover(t.hover)
                .on_press(move |app: &mut SonicLinuxApp| app.execute_palette_item(&item_id))
                .child(
                    row()
                        .gap(9.0)
                        .center_y()
                        .grow(1.0)
                        .min_w(0.0)
                        .child(svg_icon(
                            item_icon,
                            14.0,
                            if highlighted { t.accent } else { t.text_muted },
                        ))
                        .child(
                            text(item.title.clone())
                                .font(t.text_sm_bold())
                                .color(t.text)
                                .truncate(),
                        ),
                )
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(
                            text(item.subtitle.clone())
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .nowrap(),
                        )
                        .child(micro_badge(t, &item.category, Tone::Neutral)),
                ),
        );
    }

    let dialog =
        apply_floating_elevation(
            t,
            col()
                .key("sonic-command-palette")
                .w(580.0)
                .radius(14.0)
                .continuous_corners()
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_strong)
                .child(
                    row()
                        .w_full()
                        .px(14.0)
                        .py(11.0)
                        .gap(10.0)
                        .center_y()
                        .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
                        .child(svg_icon(&icons::MAGNIFYING_GLASS, 15.0, t.text_muted))
                        .child(
                            text_input(&s.palette_input, t.text_body())
                                .key("palette-search-input")
                                .label("Command palette filter")
                                .grow(1.0)
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder(
                                    "Jump to thread, switch panel, or run a command...",
                                    t.text_faint,
                                )
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.palette_input
                                })),
                        )
                        .child(keycap(t, "Esc")),
                )
                .child(
                    col()
                        .w_full()
                        .max_h(340.0)
                        .padding(6.0)
                        .scroll(ScrollSpec::default())
                        .child(list),
                )
                .child(
                    row()
                        .w_full()
                        .px(14.0)
                        .py(8.0)
                        .justify_between()
                        .center_y()
                        .border_sides([t.hairline_width, 0.0, 0.0, 0.0], t.border_subtle)
                        .child(
                            row()
                                .gap(10.0)
                                .center_y()
                                .child(
                                    row().gap(4.0).center_y().child(keycap(t, "j/k")).child(
                                        text("navigate").font(t.text_xs()).color(t.text_faint),
                                    ),
                                )
                                .child(
                                    row().gap(4.0).center_y().child(keycap(t, "S")).child(
                                        text("settle").font(t.text_xs()).color(t.text_faint),
                                    ),
                                ),
                        )
                        .child(
                            row()
                                .key("pal-close")
                                .role("button")
                                .label("Close command palette")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.0)
                                .py(2.0)
                                .radius(5.0)
                                .hover(t.hover)
                                .on_press(|app: &mut SonicLinuxApp| app.palette_open = false)
                                .child(text("Close").font(t.text_xs()).color(t.text_muted)),
                        ),
                ),
        );

    col()
        .key("sonic-palette-scrim")
        .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        .fill(t.scrim)
        .pt(88.0)
        .on_press(|app: &mut SonicLinuxApp| app.palette_open = false)
        .child(row().w_full().center().child(dialog))
}
