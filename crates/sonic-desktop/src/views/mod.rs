//! Pitch-Obsidian Edge-to-Edge Workstation Shell (T3 Code + OpenCode + Codex layout):
//! - Seamless 1px-hairlined left T3 Code Inbox V2 rail (`w: 274px`)
//! - Edge-to-edge main workspace stage with minimalist project/thread breadcrumb header
//!   and 3 clean monochrome right-edge toggle icons + per-session sandbox pill
//! - Floating rounded right Workspace & Lineage card (or expanded Review drawer)
//! - True floating overlays: centered `Ctrl+K` Command Palette with dim scrim and
//!   anchored per-session Effective-Capabilities sandbox popover

pub mod drawer;
pub mod image_viewer;
pub mod onboarding;
pub mod opencode_views;
pub mod panels;
pub mod session;
pub mod sidebar;

use std::path::PathBuf;

use rune::{
    Align, Color, Cursor, Cx, El, FileDialogOptions, ScrollSpec, Side, Tx, col, edit_access, memo,
    row, text, text_input,
};

use crate::config::SettingsSection;
use crate::daemon_client::EngineLoadPhase;
use crate::inbox::{FilesystemAccessPreset, ThreadNetworkPolicy};
use crate::state::{CenterView, DrawerTab, OnboardingTab, SonicLinuxApp, SplitPaneKind};
use crate::theme::{
    SonicTokens, Tone, apply_floating_elevation, hairline_h, hairline_v, icon_btn, icons, keycap,
    micro_badge, pill_button, project_badge, status_dot, svg_icon,
};

/// Root Rune view rendering the pitch-obsidian edge-to-edge T3 Code workstation shell
/// with integrated native window titlebar drag & caption controls.
pub fn workbench_view(s: &SonicLinuxApp, cx: &mut Cx<SonicLinuxApp>) -> El {
    let t = &s.tokens;
    let is_rtl = s.locale.is_rtl();
    cx.caption_color(t.text_muted);
    let chrome = cx.chrome_insets();
    let leading_inset = chrome.leading;
    let trailing_inset = chrome.trailing;

    let left_rail = if s.sidebar_open {
        let mut threads_sig: u64 = 0;
        for thr in &s.inbox.threads {
            threads_sig = threads_sig.wrapping_mul(31).wrapping_add(
                (thr.title.len() as u64)
                    ^ ((thr.pinned as u64) << 1)
                    ^ ((thr.starred as u64) << 2)
                    ^ ((thr.unread as u64) << 3)
                    ^ ((thr.status as u64) << 4)
                    ^ (thr.tokens_used << 8),
            );
        }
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
                s.inbox.sort,
                s.inbox.group_by_project,
                s.inbox.settled_expanded,
                s.inbox.snoozed_expanded,
                s.inbox.bulk_mode,
                s.inbox.active_project.as_str(),
            ),
            (
                s.inbox.search_query.as_str(),
                s.search_input.text.as_str(),
                s.inbox.threads.len(),
                threads_sig,
                s.thread_menu_id.as_deref(),
                s.renaming_thread_id.as_deref(),
                s.rename_input.text.as_str(),
                s.inbox.deleted_undo.is_some(),
            ),
            (
                s.speed_mode,
                s.config.projects.len(),
                s.model_loaded,
                s.active_model_idx,
                s.available_models.len(),
                leading_inset.to_bits(),
            ),
        );
        Some(memo("sonic-left-sidebar", sidebar_ver, || {
            sidebar::render_left_rail(s, t, leading_inset)
        }))
    } else {
        None
    };
    let center_stage = render_center_stage(
        s,
        t,
        if s.sidebar_open { 0.0 } else { leading_inset },
        trailing_inset,
    );

    let mut panes = row().key("sonic-panes").w_full().grow(1.0).min_h(0.0);

    if is_rtl {
        panes = panes.child(center_stage);
        if let Some(lr) = left_rail {
            panes = panes
                .child(hairline_v(t).key("sonic-sidebar-divider"))
                .child(lr);
        }
    } else {
        if let Some(lr) = left_rail {
            panes = panes
                .child(lr)
                .child(hairline_v(t).key("sonic-sidebar-divider"));
        }
        panes = panes.child(center_stage);
    }

    let mut root = col()
        .key("sonic-desktop-root")
        .w_full()
        .h_full()
        .fill(t.panel)
        .child(panes);

    // Anchored floating Project Directory submenu (opencode-desktop / t3code style)
    if s.project_picker_open {
        root = root.child(render_project_picker_popover(s, t));
    }

    // Anchored floating per-session sandbox capabilities popover
    if s.capabilities_popover_open {
        root = root.child(render_capabilities_popover_overlay(s, t));
    }

    // Anchored floating real local model switcher above composer picker
    if s.model_picker_open {
        root = root.child(render_model_picker_popover(s, t));
    }

    // Anchored floating Context Window breakdown & Compact popover
    if s.context_popover_open {
        root = root.child(render_context_popover_overlay(s, t));
    }

    // Centered floating Ctrl+K Command Palette modal over dim scrim
    if s.palette_open {
        root = root.child(render_command_palette_modal(s, t));
    }

    // First-run Onboarding / Model Setup modal
    if s.onboarding.open {
        root = root.child(onboarding::render_onboarding_modal(s, t));
    }

    // Full-fledged built-in native GPU Image Viewer lightbox (topmost overlay)
    if s.image_viewer.open {
        root = root.child(image_viewer::render_image_viewer_overlay(s, t));
    }

    root
}

fn render_center_stage(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    leading_inset: f32,
    trailing_inset: f32,
) -> El {
    let header = render_top_breadcrumb_header(s, t, leading_inset, trailing_inset);

    let main_body = match s.center_view {
        CenterView::Session => {
            let sess = session::render_session_view(s, t);
            if let Some(split_kind) = s.split_pane {
                row()
                    .key("session-split-container")
                    .grow(1.0)
                    .min_w(0.0)
                    .h_full()
                    .min_h(0.0)
                    .child(sess)
                    .child(opencode_views::render_split_secondary_pane(
                        s, t, split_kind,
                    ))
            } else {
                sess
            }
        }
        CenterView::Files => opencode_views::render_files_view(s, t),
        CenterView::History => panels::render_history_view(s, t),
        CenterView::Soul => panels::render_soul_view(s, t),
        CenterView::Skills => panels::render_skills_view(s, t),
        CenterView::Swarm => panels::render_swarm_view(s, t),
        CenterView::Diagnostics => panels::render_diagnostics_view(s, t),
        CenterView::Sandbox => panels::render_sandbox_view(s, t),
        CenterView::Terminal => panels::render_terminal_view(s, t),
        CenterView::Worktrees => panels::render_worktrees_view(s, t),
        CenterView::Automations => opencode_views::render_automations_view(s, t),
        CenterView::Stats => opencode_views::render_stats_view(s, t),
        CenterView::Settings => panels::render_settings_view(s, t),
    };

    // Floating right inspector card sits cleanly alongside the session stage (matching reference)
    let stage_row = if s.drawer_open {
        let diff_cmt_count = s
            .inbox
            .selected()
            .map(|thr| thr.diff_comments.len())
            .unwrap_or(0);
        let drawer_ver = (
            (
                s.theme_mode,
                s.locale,
                s.config.font_scale_pct,
                s.drawer_tab,
                s.inbox.selected_id.as_str(),
                s.inspector_session_id.as_deref(),
                s.active_thread_policy().summary_badge(),
            ),
            (
                s.harness.selected_worktree_idx,
                s.harness.open_diagnostic_count(),
                s.harness.terminal_lines.len(),
                s.terminal_input.text.as_str(),
                s.git_commit_input.text.as_str(),
                s.harness.skills.len(),
                s.inbox.threads.len(),
                s.runtime.decode_tok_per_sec.to_bits(),
                s.config.engine.kv_quant,
                s.harness.audit_log.entries().len(),
            ),
            (
                s.diff_comment_file.as_deref(),
                s.diff_comment_line,
                s.diff_comment_input.text.as_str(),
                diff_cmt_count,
            ),
        );
        let right_card = memo("sonic-right-drawer", drawer_ver, || {
            drawer::render_right_drawer(s, t)
        });
        if s.locale.is_rtl() {
            row()
                .key("center-stage-row")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .child(right_card)
                .child(main_body)
        } else {
            row()
                .key("center-stage-row")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .child(main_body)
                .child(right_card)
        }
    } else {
        row()
            .key("center-stage-row")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .child(main_body)
    };

    let mut center_col = col()
        .key("sonic-center-pane")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .fill(t.panel)
        .child(header)
        .child(hairline_h(t).key("center-header-divider"));

    if !s.open_tabs.is_empty() {
        center_col = center_col
            .child(render_open_session_tabs_bar(s, t))
            .child(hairline_h(t).key("center-tabs-divider"));
    }

    center_col.child(stage_row)
}

/// Multi-tab open sessions bar + split-pane toggles at the top of the center stage.
fn render_open_session_tabs_bar(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut tabs_row = row()
        .key("center-tabs-list")
        .grow(1.0)
        .min_w(0.0)
        .gap(4.0)
        .center_y();

    for tid in &s.open_tabs {
        let Some(thr) = s.inbox.threads.iter().find(|x| x.id == *tid) else {
            continue;
        };
        let active =
            s.center_view == CenterView::Session && !s.home_landing && s.inbox.selected_id == *tid;
        let tid_sel = tid.clone();
        let tid_close = tid.clone();
        tabs_row = tabs_row.child(
            row()
                .key(format!("session-tab-{tid}"))
                .max_w(210.0)
                .pl(8.0)
                .pr(4.0)
                .py(4.0)
                .gap(5.0)
                .radius(7.0)
                .continuous_corners()
                .fill(if active {
                    t.surface_active
                } else {
                    Color::TRANSPARENT
                })
                .border(
                    t.hairline_width,
                    if active {
                        t.accent.alpha(0.45)
                    } else {
                        t.border_subtle
                    },
                )
                .hover(t.hover)
                .center_y()
                .child(
                    row()
                        .key(format!("session-tab-sel-{tid}"))
                        .role("button")
                        .label(format!("Switch to session {}", thr.title))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(5.0)
                        .center_y()
                        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid_sel))
                        .child(status_dot(t, thr.status.tone(), 5.5))
                        .child(
                            text(thr.title.clone())
                                .font(if active {
                                    t.text_xs_bold()
                                } else {
                                    t.text_xs()
                                })
                                .color(if active { t.text } else { t.text_muted })
                                .truncate(),
                        ),
                )
                .child(
                    row()
                        .key(format!("session-tab-close-{tid}"))
                        .role("button")
                        .label(format!("Close tab {}", thr.title))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .padding(2.0)
                        .radius(4.0)
                        .hover(t.hover)
                        .on_press(move |app: &mut SonicLinuxApp| app.close_tab(&tid_close))
                        .child(svg_icon(&icons::CLOSE, 10.5, t.text_faint)),
                ),
        );
    }

    tabs_row = tabs_row.child(icon_btn(
        t,
        "session-tab-new",
        "Open new session tab",
        &icons::PLUS,
        false,
        |app: &mut SonicLinuxApp| app.new_session(),
    ));

    let split_controls = row()
        .key("center-tabs-split-controls")
        .gap(4.0)
        .shrink_by(0.0)
        .center_y()
        .child(
            text("Split:")
                .font(t.text_2xs())
                .color(t.text_faint)
                .nowrap(),
        )
        .child(pill_button(
            t,
            "tabs-split-files",
            "Files",
            s.split_pane == Some(SplitPaneKind::Files),
            false,
            |app: &mut SonicLinuxApp| {
                app.set_center_view(CenterView::Session);
                app.toggle_split_pane(SplitPaneKind::Files);
            },
        ))
        .child(pill_button(
            t,
            "tabs-split-diff",
            "Diff",
            s.split_pane == Some(SplitPaneKind::Diff),
            false,
            |app: &mut SonicLinuxApp| {
                app.set_center_view(CenterView::Session);
                app.toggle_split_pane(SplitPaneKind::Diff);
            },
        ))
        .child(pill_button(
            t,
            "tabs-split-terminal",
            "PTY",
            s.split_pane == Some(SplitPaneKind::Terminal),
            false,
            |app: &mut SonicLinuxApp| {
                app.set_center_view(CenterView::Session);
                app.toggle_split_pane(SplitPaneKind::Terminal);
            },
        ));

    row()
        .key("center-session-tabs")
        .w_full()
        .px(14.0)
        .py(5.0)
        .gap(10.0)
        .fill(t.panel_subtle)
        .justify_between()
        .center_y()
        .child(tabs_row)
        .child(split_controls)
}

fn render_top_breadcrumb_header(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    leading_inset: f32,
    trailing_inset: f32,
) -> El {
    let policy = s.active_thread_policy();
    let policy_summary = policy.summary_badge();
    let policy_tone = policy.tone();
    let mut left = row().gap(8.0).center_y().grow(1.0).min_w(0.0);

    if !s.sidebar_open {
        left = left.child(
            icon_btn(
                t,
                "hdr-toggle-sidebar",
                "Show sidebar",
                &icons::LAYOUT_LEFT,
                false,
                |app: &mut SonicLinuxApp| app.toggle_sidebar(),
            )
            .no_window_drag(),
        );
    }

    match s.center_view {
        CenterView::Session => {
            let proj = s.active_project_label();
            let title = if s.home_landing {
                "New session".to_owned()
            } else if let Some(thr) = s.inbox.selected() {
                thr.title.clone()
            } else {
                "New session".to_owned()
            };
            let has_proj = s.effective_project_dir().is_some();

            left = left
                .child(
                    row()
                        .key("hdr-project-breadcrumb")
                        .role("button")
                        .label("Choose project working directory")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .no_window_drag()
                        .gap(6.0)
                        .px(6.0)
                        .py(3.0)
                        .radius(6.0)
                        .fill(if s.project_picker_open {
                            t.surface_active
                        } else {
                            Color::TRANSPARENT
                        })
                        .hover(t.hover)
                        .center_y()
                        .on_press(|app: &mut SonicLinuxApp| {
                            app.project_picker_open = !app.project_picker_open;
                            app.capabilities_popover_open = false;
                            app.model_picker_open = false;
                            app.context_popover_open = false;
                        })
                        .child(if has_proj {
                            project_badge(t, &proj)
                        } else {
                            svg_icon(&icons::FOLDER, 13.0, t.text_faint)
                        })
                        .child(
                            text(proj)
                                .font(t.text_sm())
                                .color(if has_proj { t.text_muted } else { t.text_faint })
                                .nowrap(),
                        )
                        .child(svg_icon(&icons::CHEVRON_DOWN, 11.0, t.text_faint)),
                )
                .child(text("/").font(t.text_sm()).color(t.text_faint).nowrap())
                .child(
                    row()
                        .key("hdr-thread-title-btn")
                        .role("button")
                        .label("Click to rename session")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .no_window_drag()
                        .min_w(0.0)
                        .shrink()
                        .px(5.0)
                        .py(3.0)
                        .radius(6.0)
                        .hover(t.hover)
                        .on_press(|app: &mut SonicLinuxApp, tx: &mut Tx| {
                            if !app.home_landing {
                                let sel = app.inbox.selected_id.clone();
                                app.start_rename_thread(&sel);
                                tx.focus_when_shown("thread-inline-rename-input", false);
                            }
                        })
                        .child(text(title).font(t.text_sm_bold()).color(t.text).truncate()),
                );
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

    // Granular per-thread Folders & Internet controls pill + compact right utility icons
    let cap_btn = row()
        .key("hdr-capabilities-pill")
        .role("button")
        .label("Per-thread folders and internet access")
        .focusable(true)
        .cursor(Cursor::Pointer)
        .no_window_drag()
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
            app.model_picker_open = false;
        })
        .child(svg_icon(&icons::SHIELD, 12.5, t.tone_fg(policy_tone)))
        .child(
            text(policy_summary)
                .font(t.text_xs_bold())
                .color(t.text_muted)
                .nowrap(),
        );

    // Live local engine status / one-click loader pill in the header
    let engine_pill = if s.engine_load.phase.is_loading() {
        let pct = s.engine_load.progress_pct.round() as u32;
        row()
            .key("hdr-engine-pill")
            .role("button")
            .label("Local model loading progress")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .no_window_drag()
            .px(8.0)
            .py(4.0)
            .gap(5.5)
            .radius(6.0)
            .fill(t.accent_subtle)
            .border(t.hairline_width, t.accent.alpha(0.45))
            .center_y()
            .on_press(|app: &mut SonicLinuxApp| {
                app.settings_section = SettingsSection::LocalLlm;
                app.set_center_view(CenterView::Settings);
            })
            .child(svg_icon(&icons::SONIC_MARK_ICON, 12.0, t.accent))
            .child(
                text(format!("{} {pct}%", s.engine_load.phase.label()))
                    .font(t.text_xs_bold())
                    .color(t.accent)
                    .nowrap(),
            )
    } else if s.runtime.server_online {
        let lbl = if s.runtime.decode_tok_per_sec > 0.1 {
            format!("Live · {:.0} tok/s", s.runtime.decode_tok_per_sec)
        } else {
            "Engine live".to_owned()
        };
        row()
            .key("hdr-engine-pill")
            .role("button")
            .label("Local engine running")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .no_window_drag()
            .px(8.0)
            .py(4.0)
            .gap(5.5)
            .radius(6.0)
            .border(t.hairline_width, t.border_subtle)
            .hover(t.hover)
            .center_y()
            .on_press(|app: &mut SonicLinuxApp| {
                app.settings_section = SettingsSection::LocalLlm;
                app.set_center_view(CenterView::Settings);
            })
            .child(crate::theme::status_dot(t, Tone::Success, 6.5))
            .child(
                text(lbl)
                    .font(t.text_xs_bold())
                    .color(t.text_muted)
                    .nowrap(),
            )
    } else if s.active_model_entry().is_some() {
        row()
            .key("hdr-engine-pill")
            .role("button")
            .label("Load active local model")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .no_window_drag()
            .px(8.0)
            .py(4.0)
            .gap(5.5)
            .radius(6.0)
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_strong)
            .hover(t.hover)
            .center_y()
            .on_press(|app: &mut SonicLinuxApp| app.start_loading_active_model(None))
            .child(svg_icon(&icons::SONIC_MARK_ICON, 12.0, t.accent))
            .child(
                text(if s.engine_load.phase == EngineLoadPhase::Failed {
                    "Retry load"
                } else {
                    "Load model"
                })
                .font(t.text_xs_bold())
                .color(t.text)
                .nowrap(),
            )
    } else {
        rune::el()
    };

    let right = row()
        .gap(3.0)
        .shrink_by(0.0)
        .center_y()
        .child(engine_pill)
        .child(cap_btn)
        .child(
            icon_btn(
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
            )
            .no_window_drag(),
        )
        .child(
            icon_btn(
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
            )
            .no_window_drag(),
        )
        .child(
            icon_btn(
                t,
                "hdr-toggle-split",
                "Toggle side-by-side split pane (Ctrl+Shift+S)",
                &icons::UNIFIED,
                s.split_pane.is_some(),
                |app: &mut SonicLinuxApp| {
                    let kind = app.split_pane.unwrap_or(SplitPaneKind::Files);
                    app.set_center_view(CenterView::Session);
                    app.toggle_split_pane(kind);
                },
            )
            .no_window_drag(),
        )
        .child(
            icon_btn(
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
            )
            .no_window_drag(),
        );

    row()
        .key("sonic-top-header")
        .w_full()
        .h(44.0)
        .pl(16.0 + leading_inset)
        .pr(14.0 + trailing_inset)
        .gap(12.0)
        .justify_between()
        .center_y()
        .window_drag()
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

/// Anchored granular per-thread Sandbox Popover (allowed folders + read/write + internet policy).
fn render_capabilities_popover_overlay(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let policy = s.active_thread_policy();

    // 1. Per-thread Allowed Folders list
    let mut dirs_list = col()
        .w_full()
        .radius(8.0)
        .fill(t.panel)
        .border(t.hairline_width, t.border_subtle);

    if policy.allowed_dirs.is_empty() {
        dirs_list = dirs_list.child(
            row().w_full().px(10.0).py(9.0).child(
                text("No folders allowed for this thread — add one below.")
                    .font(t.text_xs())
                    .color(t.text_faint),
            ),
        );
    } else {
        for (idx, rule) in policy.allowed_dirs.iter().enumerate() {
            let is_last = idx + 1 == policy.allowed_dirs.len();
            dirs_list = dirs_list.child(
                row()
                    .key(format!("cap-dir-row-{idx}"))
                    .w_full()
                    .px(10.0)
                    .py(7.0)
                    .gap(8.0)
                    .justify_between()
                    .center_y()
                    .border_sides(
                        [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                        t.border_subtle,
                    )
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(1.0)
                            .child(
                                text(rule.short_name())
                                    .font(t.text_xs_bold())
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(rule.path.clone())
                                    .font(t.mono_xs())
                                    .color(t.text_faint)
                                    .truncate(),
                            ),
                    )
                    .child(
                        row()
                            .gap(4.0)
                            .shrink_by(0.0)
                            .center_y()
                            .child(pill_button(
                                t,
                                format!("cap-dir-mode-{idx}"),
                                if rule.writable {
                                    "Read & Write"
                                } else {
                                    "Read only"
                                },
                                rule.writable,
                                false,
                                move |app: &mut SonicLinuxApp| app.toggle_thread_dir_writable(idx),
                            ))
                            .child(icon_btn(
                                t,
                                format!("cap-dir-rm-{idx}"),
                                "Remove allowed folder",
                                &icons::CLOSE,
                                false,
                                move |app: &mut SonicLinuxApp| app.remove_thread_allowed_dir(idx),
                            )),
                    ),
            );
        }
    }

    let add_folder_bar = row()
        .w_full()
        .gap(6.0)
        .center_y()
        .child(
            row()
                .grow(1.0)
                .min_w(0.0)
                .px(8.0)
                .py(5.0)
                .radius(7.0)
                .fill(t.panel)
                .border(t.hairline_width, t.border_strong)
                .child(
                    text_input(&s.sandbox_dir_input, t.mono_xs())
                        .key("cap-dir-input")
                        .label("Add allowed folder path")
                        .w_full()
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder("Paste folder path...", t.text_faint)
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.sandbox_dir_input
                        }))
                        .on_submit(|app: &mut SonicLinuxApp, _tx| {
                            app.add_thread_allowed_dir_from_input();
                        }),
                ),
        )
        .child(pill_button(
            t,
            "cap-dir-add-btn",
            "Add",
            false,
            false,
            |app: &mut SonicLinuxApp| app.add_thread_allowed_dir_from_input(),
        ))
        .child(
            row()
                .key("cap-dir-browse-btn")
                .role("button")
                .label("Browse folder")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(5.0)
                .gap(5.0)
                .radius(7.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Allow Folder for This Thread".into(),
                        ..Default::default()
                    };
                    tx.open_folder(opts, |app: &mut SonicLinuxApp, res, _| match res {
                        Ok(Some(path)) => {
                            app.add_thread_allowed_dir(&path.display().to_string(), true);
                        }
                        Ok(None) => {}
                        Err(err) => {
                            app.last_notice = Some(format!("Folder picker error: {err}"));
                        }
                    });
                })
                .child(svg_icon(&icons::FOLDER_ADD_LEFT, 12.5, t.accent))
                .child(
                    text("Browse...")
                        .font(t.text_xs_bold())
                        .color(t.text)
                        .nowrap(),
                ),
        );

    // 2. Per-thread Network / Internet Access selector
    let mut net_row = row().w_full().gap(4.0).center_y();
    for net in ThreadNetworkPolicy::ALL {
        let active = policy.network == net;
        net_row = net_row.child(
            row()
                .key(format!("cap-net-{}", net.short_label().to_lowercase()))
                .role("button")
                .label(net.label())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .grow(1.0)
                .py(5.0)
                .px(4.0)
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
                .on_press(move |app: &mut SonicLinuxApp| app.set_thread_network_policy(net))
                .child(
                    text(net.label())
                        .font(t.text_2xs())
                        .color(if active { t.text } else { t.text_muted })
                        .nowrap(),
                ),
        );
    }

    let mut net_section = col()
        .w_full()
        .gap(6.0)
        .child(
            text("Internet access for this thread")
                .font(t.text_xs_bold())
                .color(t.text_muted),
        )
        .child(
            row()
                .w_full()
                .padding(3.0)
                .radius(8.0)
                .fill(t.panel)
                .border(t.hairline_width, t.border_subtle)
                .child(net_row),
        )
        .child(
            text(policy.network.description())
                .font(t.text_2xs())
                .color(t.text_faint),
        );

    if policy.network == ThreadNetworkPolicy::AllowedDomains {
        let mut dom_chips = row().w_full().gap(5.0).flex_wrap().center_y();
        for (idx, dom) in policy.allowed_domains.iter().enumerate() {
            dom_chips = dom_chips.child(pill_button(
                t,
                format!("cap-dom-rm-{idx}"),
                format!("{dom} ×"),
                true,
                false,
                move |app: &mut SonicLinuxApp| app.remove_thread_allowed_domain(idx),
            ));
        }
        let dom_bar = row()
            .w_full()
            .gap(6.0)
            .center_y()
            .child(
                row()
                    .grow(1.0)
                    .min_w(0.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(7.0)
                    .fill(t.panel)
                    .border(t.hairline_width, t.border_strong)
                    .child(
                        text_input(&s.sandbox_domain_input, t.mono_xs())
                            .key("cap-domain-input")
                            .label("Allow domain for this thread")
                            .w_full()
                            .fill(Color::TRANSPARENT)
                            .color(t.text)
                            .placeholder("e.g. docs.rs or api.github.com", t.text_faint)
                            .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                &mut app.sandbox_domain_input
                            }))
                            .on_submit(|app: &mut SonicLinuxApp, _tx| {
                                app.add_thread_allowed_domain_from_input();
                            }),
                    ),
            )
            .child(pill_button(
                t,
                "cap-domain-add",
                "Allow site",
                false,
                true,
                |app: &mut SonicLinuxApp| app.add_thread_allowed_domain_from_input(),
            ));
        net_section = net_section.child(dom_bar);
        if !policy.allowed_domains.is_empty() {
            net_section = net_section.child(dom_chips);
        }
    }

    // 0. Filesystem Access Preset selector (strict -> relaxed/unrestricted for this thread)
    let mut fs_preset_row = row().w_full().gap(4.0).flex_wrap().center_y();
    for preset in FilesystemAccessPreset::ALL {
        let active = policy.filesystem_preset == preset;
        fs_preset_row = fs_preset_row.child(pill_button(
            t,
            format!("cap-fs-{}", preset.short_label().to_lowercase()),
            preset.label(),
            active,
            false,
            move |app: &mut SonicLinuxApp| app.set_thread_filesystem_preset(preset),
        ));
    }

    let fs_preset_section = col()
        .w_full()
        .gap(5.0)
        .child(
            text("Filesystem preset for this thread")
                .font(t.text_xs_bold())
                .color(t.text_muted),
        )
        .child(fs_preset_row)
        .child(
            text(policy.filesystem_preset.description())
                .font(t.text_2xs())
                .color(t.text_faint),
        );

    let card = apply_floating_elevation(
        t,
        col()
            .key("effective-capabilities-popover")
            .w(510.0)
            .padding(14.0)
            .gap(11.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.composer_bg)
            .border(t.hairline_width, t.border_strong)
            .on_press(|_app: &mut SonicLinuxApp| {})
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(8.0)
                    .child(
                        row()
                            .gap(7.0)
                            .center_y()
                            .min_w(0.0)
                            .grow(1.0)
                            .child(svg_icon(&icons::SHIELD, 15.0, t.tone_fg(policy.tone())))
                            .child(micro_badge(t, "CURRENT THREAD", Tone::Accent))
                            .child(
                                text(s.current_thread_scope_label())
                                    .font(t.text_xs_bold())
                                    .color(t.text)
                                    .truncate(),
                            ),
                    )
                    .child(icon_btn(
                        t,
                        "cap-close-btn",
                        "Close thread permissions",
                        &icons::CLOSE,
                        false,
                        |app: &mut SonicLinuxApp| app.capabilities_popover_open = false,
                    )),
            )
            .child(fs_preset_section)
            .child(hairline_h(t))
            .child(
                col()
                    .w_full()
                    .gap(6.0)
                    .child(
                        text("Allowed folders")
                            .font(t.text_xs_bold())
                            .color(t.text_muted),
                    )
                    .child(dirs_list)
                    .child(add_folder_bar),
            )
            .child(hairline_h(t))
            .child(net_section)
            .child(hairline_h(t))
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(6.0)
                    .child(pill_button(
                        t,
                        "cap-toggle-secrets",
                        if policy.block_secrets {
                            "Hide .env & SSH keys: On"
                        } else {
                            "Hide .env & SSH keys: Off"
                        },
                        policy.block_secrets,
                        false,
                        |app: &mut SonicLinuxApp| app.toggle_thread_block_secrets(),
                    ))
                    .child(
                        row()
                            .gap(5.0)
                            .center_y()
                            .child(pill_button(
                                t,
                                "cap-reset-global",
                                "Reset",
                                false,
                                false,
                                |app: &mut SonicLinuxApp| app.reset_thread_policy_to_global(),
                            ))
                            .child(pill_button(
                                t,
                                "cap-open-full-sandbox",
                                "Global defaults...",
                                false,
                                false,
                                |app: &mut SonicLinuxApp| {
                                    app.capabilities_popover_open = false;
                                    app.settings_section = SettingsSection::Sandbox;
                                    app.set_center_view(CenterView::Settings);
                                },
                            )),
                    ),
            ),
    )
    .anchored("hdr-capabilities-pill", Side::Bottom, Align::End, 8.0);

    col()
        .key("capabilities-popover-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .on_press(|app: &mut SonicLinuxApp| app.capabilities_popover_open = false)
        .child(card)
}

/// Anchored floating Project Directory Submenu (opencode-desktop / t3code style):
/// defaults to `No project` unless the user explicitly selects or browses a project folder.
fn render_project_picker_popover(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let active_dir = s.effective_project_dir();
    let active_path_str = active_dir
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let no_project_selected = active_dir.is_none();

    let mut list = col().w_full().gap(2.0);

    // 1. Default `No project` entry at the top
    list = list.child(
        row()
            .key("proj-menu-none")
            .role("button")
            .label("No project (no working directory)")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .w_full()
            .px(10.0)
            .py(8.0)
            .gap(9.0)
            .justify_between()
            .center_y()
            .radius(7.0)
            .continuous_corners()
            .fill(if no_project_selected {
                t.surface_active
            } else {
                Color::TRANSPARENT
            })
            .hover(t.hover)
            .on_press(|app: &mut SonicLinuxApp| app.select_active_project_dir(None))
            .child(
                row()
                    .gap(8.0)
                    .center_y()
                    .grow(1.0)
                    .min_w(0.0)
                    .child(svg_icon(
                        &icons::FOLDER,
                        14.0,
                        if no_project_selected {
                            t.accent
                        } else {
                            t.text_faint
                        },
                    ))
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(1.0)
                            .child(
                                text("No project")
                                    .font(t.text_xs_bold())
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text("Default — chat without attaching a project folder")
                                    .font(t.text_2xs())
                                    .color(t.text_faint)
                                    .truncate(),
                            ),
                    ),
            )
            .child(if no_project_selected {
                micro_badge(t, "Active", Tone::Accent)
            } else {
                row()
            }),
    );

    if !s.config.projects.is_empty() {
        list = list.child(hairline_h(t));
        for (idx, proj) in s.config.projects.iter().take(8).enumerate() {
            let selected = !no_project_selected && active_path_str == proj.path;
            let p_path = PathBuf::from(&proj.path);
            list = list.child(
                row()
                    .key(format!("proj-menu-item-{idx}"))
                    .role("button")
                    .label(format!("Select project {}", proj.name))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(10.0)
                    .py(8.0)
                    .gap(9.0)
                    .justify_between()
                    .center_y()
                    .radius(7.0)
                    .continuous_corners()
                    .fill(if selected {
                        t.surface_active
                    } else {
                        Color::TRANSPARENT
                    })
                    .hover(t.hover)
                    .on_press(move |app: &mut SonicLinuxApp| {
                        app.select_active_project_dir(Some(p_path.clone()));
                    })
                    .child(
                        row()
                            .gap(8.0)
                            .center_y()
                            .grow(1.0)
                            .min_w(0.0)
                            .child(project_badge(t, &proj.name))
                            .child(
                                col()
                                    .grow(1.0)
                                    .min_w(0.0)
                                    .gap(1.0)
                                    .child(
                                        text(proj.name.clone())
                                            .font(t.text_xs_bold())
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(
                                        text(proj.path.clone())
                                            .font(t.mono_xs())
                                            .color(t.text_faint)
                                            .truncate(),
                                    ),
                            ),
                    )
                    .child(if selected {
                        micro_badge(t, "Active", Tone::Accent)
                    } else {
                        row()
                    }),
            );
        }
    }

    let add_bar = row()
        .w_full()
        .gap(6.0)
        .center_y()
        .child(
            row()
                .grow(1.0)
                .min_w(0.0)
                .px(8.0)
                .py(5.0)
                .radius(7.0)
                .fill(t.panel)
                .border(t.hairline_width, t.border_strong)
                .child(
                    text_input(&s.project_submenu_input, t.mono_xs())
                        .key("proj-menu-path-input")
                        .label("Paste project folder path")
                        .w_full()
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder("Paste folder path...", t.text_faint)
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.project_submenu_input
                        }))
                        .on_submit(|app: &mut SonicLinuxApp, _tx| {
                            app.select_project_dir_from_submenu_input();
                        }),
                ),
        )
        .child(pill_button(
            t,
            "proj-menu-use-btn",
            "Use",
            false,
            true,
            |app: &mut SonicLinuxApp| app.select_project_dir_from_submenu_input(),
        ))
        .child(
            row()
                .key("proj-menu-browse-btn")
                .role("button")
                .label("Browse project folder")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(5.0)
                .gap(5.0)
                .radius(7.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Choose Project Working Directory".into(),
                        ..Default::default()
                    };
                    tx.open_folder(opts, |app: &mut SonicLinuxApp, res, _| match res {
                        Ok(Some(path)) => {
                            app.select_active_project_dir(Some(path));
                        }
                        Ok(None) => {}
                        Err(err) => {
                            app.last_notice = Some(format!("Folder picker error: {err}"));
                        }
                    });
                })
                .child(svg_icon(&icons::FOLDER_ADD_LEFT, 12.5, t.accent))
                .child(
                    text("Browse...")
                        .font(t.text_xs_bold())
                        .color(t.text)
                        .nowrap(),
                ),
        );

    let (anchor_id, anchor_side) = if s.home_landing && s.center_view == CenterView::Session {
        ("home-project-picker-btn", Side::Top)
    } else {
        ("hdr-project-breadcrumb", Side::Bottom)
    };

    let card = apply_floating_elevation(
        t,
        col()
            .key("project-picker-popover")
            .w(420.0)
            .padding(12.0)
            .gap(10.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.composer_bg)
            .border(t.hairline_width, t.border_strong)
            .on_press(|_app: &mut SonicLinuxApp| {})
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .child(svg_icon(&icons::FOLDER, 14.0, t.accent))
                            .child(
                                text("Project directory")
                                    .font(t.text_xs_bold())
                                    .color(t.text),
                            ),
                    )
                    .child(icon_btn(
                        t,
                        "proj-menu-close",
                        "Close project directory menu",
                        &icons::CLOSE,
                        false,
                        |app: &mut SonicLinuxApp| app.project_picker_open = false,
                    )),
            )
            .child(list)
            .child(hairline_h(t))
            .child(add_bar)
            .child(row().w_full().justify_end().child(pill_button(
                t,
                "proj-menu-manage-all",
                "Manage projects...",
                false,
                false,
                |app: &mut SonicLinuxApp| {
                    app.project_picker_open = false;
                    app.settings_section = SettingsSection::Projects;
                    app.set_center_view(CenterView::Settings);
                },
            ))),
    )
    .anchored(anchor_id, anchor_side, Align::Start, 6.0);

    col()
        .key("project-picker-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .on_press(|app: &mut SonicLinuxApp| app.project_picker_open = false)
        .child(card)
}

/// Centered floating `Ctrl+K` Command Palette modal over dim scrim.
fn render_command_palette_modal(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let items = s
        .inbox
        .palette_items_with_skills(&s.palette_input.text, &s.harness.skills);
    let mut list = col().w_full().gap(2.0);

    for (idx, item) in items.iter().take(12).enumerate() {
        let item_id = item.id.clone();
        let highlighted = idx == 0;
        let item_icon = match item.category.as_str() {
            "Session" | "Thread" => &icons::WORKSPACE,
            "Skill" => &icons::POST_SKILL,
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

/// Anchored T3 Code / Codex Per-Session Context Window Breakdown & Compaction Popover.
fn render_context_popover_overlay(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let active_ctx_k = s.active_context_window_k();
    let budget_k = u64::from(active_ctx_k).max(4);
    let budget_tokens = budget_k * 1024;
    let (history_tokens, kv_slot_label) = if s.home_landing {
        (0, "default (new session)".to_owned())
    } else {
        s.inbox
            .selected()
            .map(|thr| (thr.tokens_used, thr.kv_prefix_slot()))
            .unwrap_or_else(|| (0, "default".to_owned()))
    };
    let live_tokens = if s.live_gen.active {
        s.live_gen.tokens_generated
    } else {
        0
    };
    let pinned_skill_tokens: u64 = s
        .harness
        .skills
        .iter()
        .filter(|sk| sk.enabled && sk.pinned)
        .map(|sk| sk.token_estimate as u64)
        .sum();
    let soul_tokens = s.soul.estimated_tokens() as u64;
    let attached_tokens = (s.context_pills.len() as u64) * 350;
    let used = history_tokens
        .saturating_add(live_tokens)
        .saturating_add(pinned_skill_tokens)
        .saturating_add(soul_tokens)
        .saturating_add(attached_tokens);
    let free = budget_tokens.saturating_sub(used);
    let ratio = (used as f32 / budget_tokens as f32).clamp(0.0, 1.0);
    let pct = (ratio * 100.0).round() as u32;
    let tone = if pct >= 90 {
        Tone::Danger
    } else if pct >= 70 {
        Tone::Warning
    } else {
        Tone::Accent
    };

    let mut size_row = row().w_full().gap(4.0).center_y();
    for size_k in [32u32, 64, 128, 256] {
        let active = active_ctx_k == size_k;
        size_row = size_row.child(pill_button(
            t,
            format!("ctx-win-{size_k}k"),
            format!("{size_k}k"),
            active,
            false,
            move |app: &mut SonicLinuxApp| {
                app.set_active_context_window_k(size_k);
            },
        ));
    }

    let card = apply_floating_elevation(
        t,
        col()
            .key("context-window-popover")
            .w(352.0)
            .padding(12.0)
            .gap(10.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.composer_bg)
            .border(t.hairline_width, t.border_strong)
            .on_press(|_app: &mut SonicLinuxApp| {})
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(
                        text("Session context window")
                            .font(t.text_sm_bold())
                            .color(t.text),
                    )
                    .child(micro_badge(t, format!("{pct}% used"), tone)),
            )
            .child(crate::theme::progress_meter(t, ratio, tone))
            .child(
                col()
                    .w_full()
                    .gap(4.0)
                    .child(crate::theme::kv_pair(
                        t,
                        "Isolated KV slot",
                        &kv_slot_label,
                        Tone::Info,
                    ))
                    .child(crate::theme::kv_pair(
                        t,
                        "Conversation history",
                        &format!("{history_tokens} tok"),
                        Tone::Neutral,
                    ))
                    .child(crate::theme::kv_pair(
                        t,
                        "SOUL.md + pinned skills",
                        &format!("~{} tok", soul_tokens + pinned_skill_tokens),
                        Tone::Accent,
                    ))
                    .child(crate::theme::kv_pair(
                        t,
                        "Attachments (@file/@session)",
                        &format!("{} item(s) (~{attached_tokens} tok)", s.context_pills.len()),
                        Tone::Info,
                    ))
                    .child(crate::theme::kv_pair(
                        t,
                        "Remaining free",
                        &format!("{free} / {budget_tokens} tok"),
                        tone,
                    )),
            )
            .child(hairline_h(t))
            .child(
                col()
                    .w_full()
                    .gap(5.0)
                    .child(
                        text("This session's window budget")
                            .font(t.text_2xs())
                            .color(t.text_faint),
                    )
                    .child(size_row),
            )
            .child(hairline_h(t))
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(pill_button(
                        t,
                        "ctx-compact-btn",
                        "Compact context",
                        false,
                        true,
                        |app: &mut SonicLinuxApp| app.compact_active_context(),
                    ))
                    .child(pill_button(
                        t,
                        "ctx-open-settings-btn",
                        "Engine settings",
                        false,
                        false,
                        |app: &mut SonicLinuxApp| {
                            app.context_popover_open = false;
                            app.settings_section = SettingsSection::LocalLlm;
                            app.set_center_view(CenterView::Settings);
                        },
                    )),
            ),
    )
    .anchored("composer-context-pill", Side::Top, Align::End, 8.0);

    col()
        .key("context-popover-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .on_press(|app: &mut SonicLinuxApp| app.context_popover_open = false)
        .child(card)
}
