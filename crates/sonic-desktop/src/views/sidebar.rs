//! Left Sidebar — Exact T3 Code Inbox Sidebar V2 layout adapted for Sonic:
//! - Minimal brand header (`LAYOUT_LEFT` collapse + Sonic S-wave mark + `Sonic`)
//! - Compact Search + 3 action icons row (`Search`, Filter `SLIDERS`, Add Project `FOLDER_ADD_LEFT`,
//!   New Thread `NEW_SESSION`)
//! - Flat, generous 3-line scannable inbox thread items:
//!   1. Colored project badge (`SN`/`CU`/`PK`) + project name + timestamp or `✓ Done`/`Needs review`
//!   2. Crisp thread title
//!   3. Branch / worktree path + local model glyph
//! - Pinned bottom `Working` section with highlighted elevated active-thread card + collapsible
//!   `Settled` archive row
//! - Ultra-clean bottom utility icon strip (Settings, Swarm, Diagnostics, Sandbox, Skills, PTY,
//!   Diffs + right-aligned Local Engine / Speed Mode button)

use chrono::Utc;
use rune::{Color, Cursor, El, Icon, ScrollSpec, col, edit_access, el, row, text, text_input};

use crate::config::SettingsSection;
use crate::inbox::{InboxFilter, InboxThread, SnoozePreset, ThreadStatus};
use crate::state::{CenterView, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, ghost_button, hairline_h, icon_btn, icons, pill_button, project_badge,
    status_dot, svg_icon,
};

#[must_use]
pub fn render_left_rail(s: &SonicLinuxApp, t: &SonicTokens, leading_inset: f32) -> El {
    // 1. Integrated native titlebar top brand band (`[◧] [S] Sonic`, window-draggable)
    let top_brand = row()
        .key("sidebar-project-header")
        .w_full()
        .h(44.0)
        .pl(10.0 + leading_inset)
        .pr(10.0)
        .gap(6.0)
        .center_y()
        .window_drag()
        .child(
            icon_btn(
                t,
                "hdr-toggle-sidebar",
                "Toggle sidebar",
                &icons::LAYOUT_LEFT,
                false,
                |app: &mut SonicLinuxApp| app.toggle_sidebar(),
            )
            .no_window_drag(),
        )
        .child(
            row()
                .key("nav-session")
                .role("button")
                .label("Sonic Home")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .no_window_drag()
                .gap(7.0)
                .px(4.0)
                .py(3.0)
                .radius(6.0)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.open_home())
                .child(svg_icon(&icons::SONIC_MARK_ICON, 16.0, t.accent))
                .child(
                    text("Sonic")
                        .font(t.text_body_bold())
                        .color(t.text)
                        .nowrap(),
                ),
        );

    // 2. Search + 3 action icons row (matches reference screenshot exactly)
    let action_bar = row()
        .w_full()
        .px(10.0)
        .pb(6.0)
        .justify_between()
        .center_y()
        .child(
            row()
                .key("sidebar-ctrlk-pill")
                .role("button")
                .label("Search threads")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(5.0)
                .gap(7.0)
                .radius(6.0)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| {
                    app.search_bar_open = !app.search_bar_open;
                })
                .child(svg_icon(&icons::MAGNIFYING_GLASS, 14.0, t.text_muted))
                .child(
                    text(s.locale.label_search_hint())
                        .font(t.text_sm())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
        .child(
            row()
                .gap(2.0)
                .center_y()
                .child(icon_btn(
                    t,
                    "sidebar-filter-toggle",
                    "Filter and sort inbox",
                    &icons::SLIDERS,
                    s.inbox_filters_open || s.inbox.bulk_mode,
                    |app: &mut SonicLinuxApp| app.toggle_inbox_filters(),
                ))
                .child(icon_btn(
                    t,
                    "sidebar-add-project",
                    "Manage project directories",
                    &icons::FOLDER_ADD_LEFT,
                    s.center_view == CenterView::Settings
                        && s.settings_section == SettingsSection::Projects,
                    |app: &mut SonicLinuxApp| {
                        app.settings_section = SettingsSection::Projects;
                        app.set_center_view(CenterView::Settings);
                    },
                )),
        );

    // Pinned top "New session" button (icon + explicit label, directly below Search)
    let new_session_bar = row().w_full().px(10.0).pb(8.0).child(
        row()
            .key("sidebar-new-session")
            .role("button")
            .label("New session")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .w_full()
            .px(10.0)
            .py(7.0)
            .gap(8.0)
            .radius(8.0)
            .continuous_corners()
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_strong)
            .hover(t.hover)
            .justify_between()
            .center_y()
            .on_press(|app: &mut SonicLinuxApp| app.new_session())
            .child(
                row()
                    .gap(7.0)
                    .center_y()
                    .child(svg_icon(&icons::NEW_SESSION, 14.0, t.accent))
                    .child(
                        text("New session")
                            .font(t.text_xs_bold())
                            .color(t.text)
                            .nowrap(),
                    ),
            )
            .child(crate::theme::keycap(t, "N")),
    );

    // Optional inline search input
    let inline_search = if s.search_bar_open || !s.search_input.text.is_empty() {
        Some(
            row().w_full().px(12.0).pb(6.0).child(
                row()
                    .w_full()
                    .px(8.0)
                    .py(5.5)
                    .gap(6.0)
                    .radius(7.0)
                    .continuous_corners()
                    .fill(t.composer_bg)
                    .border(t.hairline_width, t.border_strong)
                    .center_y()
                    .child(svg_icon(&icons::MAGNIFYING_GLASS, 12.0, t.text_faint))
                    .child(
                        text_input(&s.search_input, t.text_xs())
                            .key("sidebar-inline-search")
                            .label("Filter inbox threads")
                            .grow(1.0)
                            .fill(Color::TRANSPARENT)
                            .color(t.text)
                            .placeholder("Filter by title, branch, repo...", t.text_faint)
                            .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.search_input))
                            .on_submit(|app: &mut SonicLinuxApp, _tx| app.sync_search_query()),
                    ),
            ),
        )
    } else {
        None
    };

    // Optional filter / project / bulk triage drawer
    let filter_drawer = if s.inbox_filters_open || s.inbox.bulk_mode {
        Some(
            col()
                .w_full()
                .px(10.0)
                .pb(6.0)
                .child(render_inbox_filter_drawer(s, t)),
        )
    } else {
        None
    };

    // 3. Partition visible threads into Inbox list, Working bucket, Snoozed, and Settled
    let (pinned_threads, active_threads, snoozed_threads, settled_threads) =
        s.inbox.visible_buckets();

    let mut working_threads: Vec<&InboxThread> = Vec::new();
    let mut main_inbox: Vec<&InboxThread> = Vec::new();
    for thr in pinned_threads.into_iter().chain(active_threads) {
        if thr.status == ThreadStatus::Running {
            working_threads.push(thr);
        } else {
            main_inbox.push(thr);
        }
    }

    let mut feed = col().w_full().px(8.0).gap(4.0);
    if main_inbox.is_empty() && working_threads.is_empty() && settled_threads.is_empty() {
        feed = feed.child(
            col()
                .w_full()
                .px(12.0)
                .py(28.0)
                .gap(4.0)
                .center()
                .child(
                    text("No sessions yet")
                        .font(t.text_xs_bold())
                        .color(t.text_muted),
                )
                .child(
                    text("Start a new session above or type a prompt to begin.")
                        .font(t.text_2xs())
                        .color(t.text_faint)
                        .wrap(),
                ),
        );
    }
    for thr in main_inbox {
        let selected = !s.home_landing
            && s.center_view == CenterView::Session
            && thr.id == s.inbox.selected_id;
        feed = feed.child(render_t3_inbox_row(s, t, thr, selected, false));
    }

    if !snoozed_threads.is_empty() {
        let count = snoozed_threads.len();
        let expanded = s.inbox.snoozed_expanded || s.inbox.filter == InboxFilter::Snoozed;
        feed = feed.child(render_bucket_header(
            t,
            "inbox-snoozed-toggle",
            "Snoozed",
            count,
            expanded,
            |app: &mut SonicLinuxApp| {
                app.inbox.snoozed_expanded = !app.inbox.snoozed_expanded;
            },
        ));
        if expanded {
            for thr in snoozed_threads {
                feed = feed.child(render_archived_row(t, thr, true));
            }
        }
    }

    let scroll_feed = col()
        .key("inbox-thread-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .child(feed);

    // 4. Pinned bottom `Working` bucket + `Settled` row (signature T3 Code bottom dock)
    let mut bottom_buckets = col().w_full().px(8.0).py(6.0).gap(4.0);

    if !working_threads.is_empty() {
        let w_cnt = working_threads.len();
        bottom_buckets = bottom_buckets.child(render_bucket_header(
            t,
            "inbox-working-toggle",
            "Working",
            w_cnt,
            s.working_expanded,
            |app: &mut SonicLinuxApp| {
                app.working_expanded = !app.working_expanded;
            },
        ));
        if s.working_expanded {
            for thr in working_threads {
                let selected = !s.home_landing
                    && s.center_view == CenterView::Session
                    && thr.id == s.inbox.selected_id;
                bottom_buckets =
                    bottom_buckets.child(render_t3_inbox_row(s, t, thr, selected, true));
            }
        }
    }

    if !settled_threads.is_empty() {
        let s_cnt = settled_threads.len();
        let expanded = s.inbox.settled_expanded || s.inbox.filter == InboxFilter::Settled;
        bottom_buckets = bottom_buckets.child(render_bucket_header(
            t,
            "inbox-settled-toggle",
            s.locale.label_settled(),
            s_cnt,
            expanded,
            |app: &mut SonicLinuxApp| {
                app.inbox.settled_expanded = !app.inbox.settled_expanded;
            },
        ));
        if expanded {
            for thr in settled_threads {
                bottom_buckets = bottom_buckets.child(render_archived_row(t, thr, false));
            }
        }
    }

    // 5. Minimal bottom icon utility strip (Settings, Swarm, Diagnostics, Sandbox, Skills, PTY, Diffs + Engine)
    let bottom_bar = render_bottom_icon_strip(s, t);

    let mut rail = col()
        .key("sonic-left-sidebar")
        .w(274.0)
        .h_full()
        .min_h(0.0)
        .fill(t.frame)
        .child(top_brand)
        .child(action_bar);

    if let Some(search) = inline_search {
        rail = rail.child(search);
    }
    rail = rail.child(new_session_bar);
    if let Some(drawer) = filter_drawer {
        rail = rail.child(drawer);
    }

    rail.child(scroll_feed)
        .child(hairline_h(t))
        .child(bottom_buckets)
        .child(hairline_h(t))
        .child(bottom_bar)
}

/// Exact 3-line T3 Code inbox thread item (flat in main list, elevated dark card in `Working`).
fn render_t3_inbox_row(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    thr: &InboxThread,
    selected: bool,
    is_working_card: bool,
) -> El {
    let tid = thr.id.clone();
    let tid_bulk = thr.id.clone();
    let age = thr.age_label(s.inbox.now);

    // Line 1 right-side status / timestamp (exact T3 Code treatment: `✓ Done`, `Waiting 18s`, `7m`)
    let status_right: El = match thr.status {
        ThreadStatus::Running => row()
            .gap(4.5)
            .center_y()
            .child(status_dot(t, Tone::Accent, 6.0))
            .child(
                text(format!("Active · {age}"))
                    .font(t.mono_xs())
                    .color(t.text_muted)
                    .nowrap(),
            ),
        ThreadStatus::Completed => row()
            .gap(4.0)
            .center_y()
            .child(svg_icon(&icons::CIRCLE_CHECK, 12.0, t.success))
            .child(
                text("Done")
                    .font(t.text_xs_bold())
                    .color(t.success)
                    .nowrap(),
            ),
        ThreadStatus::NeedsMe => row()
            .gap(4.0)
            .center_y()
            .child(svg_icon(&icons::WARNING, 12.0, t.warning))
            .child(
                text("Review")
                    .font(t.text_xs_bold())
                    .color(t.warning)
                    .nowrap(),
            ),
        ThreadStatus::Failed => row()
            .gap(4.0)
            .center_y()
            .child(svg_icon(&icons::CIRCLE_X, 12.0, t.danger))
            .child(
                text("Failed")
                    .font(t.text_xs_bold())
                    .color(t.danger)
                    .nowrap(),
            ),
        _ => text(age).font(t.mono_xs()).color(t.text_faint).nowrap(),
    };

    // Line 1: Project monogram + project name + timestamp/status
    let mut line1 = row().w_full().justify_between().center_y().gap(6.0);
    let mut proj_left = row().gap(6.0).center_y().grow(1.0).min_w(0.0);
    if s.inbox.bulk_mode {
        proj_left = proj_left.child(ghost_button(
            t,
            format!("bulk-chk-{tid_bulk}"),
            if thr.bulk_selected { "[x]" } else { "[ ]" },
            Tone::Neutral,
            move |app: &mut SonicLinuxApp| app.inbox.bulk_toggle(&tid_bulk),
        ));
    }
    proj_left = proj_left.child(project_badge(t, &thr.project)).child(
        text(thr.project.clone())
            .font(t.text_xs())
            .color(t.text_muted)
            .truncate(),
    );
    line1 = line1.child(proj_left).child(status_right);

    // Line 2: Thread title
    let line2 = text(thr.title.clone())
        .font(if selected || is_working_card || thr.unread {
            t.text_sm_bold()
        } else {
            t.text_sm()
        })
        .color(if selected || is_working_card || thr.unread {
            t.text
        } else {
            t.text.alpha(0.86)
        })
        .truncate();

    // Line 3: Branch/worktree path + subtle local engine mark
    let line3 = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(6.0)
        .child(
            row()
                .gap(4.5)
                .center_y()
                .grow(1.0)
                .min_w(0.0)
                .child(svg_icon(&icons::BRANCH, 11.0, t.text_faint))
                .child(
                    text(thr.branch.clone())
                        .font(t.mono_xs())
                        .color(t.text_faint)
                        .truncate(),
                ),
        )
        .child(svg_icon(
            &icons::SONIC_MARK_ICON,
            12.0,
            if is_working_card || selected {
                t.accent
            } else {
                t.text_faint
            },
        ));

    let fill = if selected || is_working_card {
        t.composer_bg
    } else {
        Color::TRANSPARENT
    };
    let border = if selected {
        t.border_strong
    } else if is_working_card {
        t.border_subtle
    } else {
        Color::TRANSPARENT
    };

    col()
        .key(format!("inbox-card-{tid}"))
        .role("button")
        .label(thr.title.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(10.0)
        .py(8.5)
        .gap(3.5)
        .radius(10.0)
        .continuous_corners()
        .fill(fill)
        .border(t.hairline_width, border)
        .hover(t.hover)
        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid))
        .child(line1)
        .child(line2)
        .child(line3)
}

fn render_bucket_header<S: 'static>(
    t: &SonicTokens,
    key: &str,
    label_str: &str,
    count: usize,
    expanded: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    row()
        .key(key)
        .role("button")
        .label(format!("Toggle {label_str}"))
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(8.0)
        .py(5.0)
        .justify_between()
        .center_y()
        .radius(6.0)
        .hover(t.hover)
        .on_press(on_press)
        .child(
            text(label_str.to_owned())
                .font(t.text_xs())
                .color(t.text_muted),
        )
        .child(
            row()
                .gap(4.0)
                .center_y()
                .child(
                    text(count.to_string())
                        .font(t.mono_xs())
                        .color(t.text_faint)
                        .nowrap(),
                )
                .child(svg_icon(
                    if expanded {
                        &icons::CHEVRON_DOWN
                    } else {
                        &icons::CHEVRON_RIGHT
                    },
                    11.5,
                    t.text_faint,
                )),
        )
}

fn render_archived_row(t: &SonicTokens, thr: &InboxThread, is_snoozed: bool) -> El {
    let tid = thr.id.clone();
    let tid_action = thr.id.clone();

    row()
        .key(format!(
            "{}-card-{tid}",
            if is_snoozed { "snoozed" } else { "settled" }
        ))
        .role("button")
        .label(thr.title.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(8.0)
        .py(5.0)
        .gap(6.0)
        .radius(6.0)
        .hover(t.hover)
        .justify_between()
        .center_y()
        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid))
        .child(
            text(thr.title.clone())
                .font(t.text_xs())
                .color(t.text_faint)
                .grow(1.0)
                .min_w(0.0)
                .truncate(),
        )
        .child(ghost_button(
            t,
            format!(
                "{}-{tid_action}",
                if is_snoozed { "wake" } else { "unsettle" }
            ),
            if is_snoozed { "Wake" } else { "Restore" },
            Tone::Neutral,
            move |app: &mut SonicLinuxApp| {
                if is_snoozed {
                    app.inbox.wake_thread(&tid_action, Utc::now());
                } else {
                    app.inbox.unsettle_thread(&tid_action, Utc::now());
                }
            },
        ))
}

fn render_inbox_filter_drawer(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let needs_cnt = s.inbox.needs_me_count();
    let mut filter_row = row().w_full().gap(3.0).flex_wrap().center_y();
    for f in InboxFilter::ALL {
        let active = s.inbox.filter == f;
        let lbl = if f == InboxFilter::NeedsMe && needs_cnt > 0 {
            format!("Needs ({needs_cnt})")
        } else {
            f.label().to_owned()
        };
        filter_row = filter_row.child(pill_button(
            t,
            format!("inbox-filter-{}", f.label()),
            lbl,
            active,
            false,
            move |app: &mut SonicLinuxApp| app.set_inbox_filter(f),
        ));
    }

    let mut proj_row = row().w_full().gap(3.0).flex_wrap().center_y();
    for proj in &s.inbox.projects {
        let proj_owned = proj.clone();
        let active = s.inbox.active_project == *proj;
        let label = if proj == "All Projects" {
            "All repos".to_owned()
        } else {
            proj.clone()
        };
        proj_row = proj_row.child(pill_button(
            t,
            format!("proj-chip-{proj}"),
            label,
            active,
            false,
            move |app: &mut SonicLinuxApp| {
                app.inbox.active_project = proj_owned.clone();
            },
        ));
    }

    let mut box_col = col()
        .key("inbox-filter-drawer")
        .w_full()
        .padding(8.0)
        .gap(6.0)
        .radius(9.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(filter_row)
        .child(proj_row)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(ghost_button(
                    t,
                    "sidebar-bulk-toggle",
                    if s.inbox.bulk_mode {
                        "Exit bulk"
                    } else {
                        "Bulk triage"
                    },
                    Tone::Neutral,
                    |app: &mut SonicLinuxApp| {
                        app.inbox.bulk_mode = !app.inbox.bulk_mode;
                        if !app.inbox.bulk_mode {
                            app.inbox.bulk_clear();
                        }
                    },
                ))
                .child(ghost_button(
                    t,
                    "sidebar-filter-close",
                    "Done",
                    Tone::Neutral,
                    |app: &mut SonicLinuxApp| app.inbox_filters_open = false,
                )),
        );

    if s.inbox.bulk_mode {
        let count = s.inbox.bulk_selected_count();
        box_col = box_col.child(
            row()
                .key("inbox-bulk-bar")
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text(format!("{count} selected"))
                        .font(t.mono_xs())
                        .color(t.text_muted),
                )
                .child(
                    row()
                        .gap(4.0)
                        .child(ghost_button(
                            t,
                            "bulk-settle",
                            "Settle",
                            Tone::Accent,
                            |app: &mut SonicLinuxApp| {
                                let n = app.inbox.bulk_settle(Utc::now());
                                app.last_notice = Some(format!("Settled {n} thread(s)."));
                            },
                        ))
                        .child(ghost_button(
                            t,
                            "bulk-snooze",
                            "Snooze 1h",
                            Tone::Neutral,
                            |app: &mut SonicLinuxApp| {
                                let n = app.inbox.bulk_snooze(SnoozePreset::OneHour, Utc::now());
                                app.last_notice = Some(format!("Snoozed {n} thread(s)."));
                            },
                        )),
                ),
        );
    }

    box_col
}

/// Minimal bottom utility icon bar matching the T3 Code reference screenshot.
fn render_bottom_icon_strip(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let nav_icon = |view: CenterView, ic: &'static Icon| {
        let active = s.center_view == view;
        row()
            .key(format!("nav-{}", view.slug()))
            .role("button")
            .label(view.title())
            .focusable(true)
            .cursor(Cursor::Pointer)
            .size(28.0, 28.0)
            .radius(7.0)
            .continuous_corners()
            .fill(if active {
                t.surface_active
            } else {
                Color::TRANSPARENT
            })
            .hover(t.hover)
            .center()
            .on_press(move |app: &mut SonicLinuxApp| app.set_center_view(view))
            .child(svg_icon(
                ic,
                14.5,
                if active { t.accent } else { t.text_muted },
            ))
    };

    let speed_btn = row()
        .key("sidebar-speed-indicator")
        .role("button")
        .label("Toggle local CUDA MTP-Tree speed mode")
        .focusable(true)
        .cursor(Cursor::Pointer)
        .size(24.0, 24.0)
        .radius(999.0)
        .fill(if s.speed_mode {
            t.accent_subtle
        } else {
            Color::TRANSPARENT
        })
        .border(
            1.0,
            if s.speed_mode {
                t.accent.alpha(0.65)
            } else {
                t.border_strong
            },
        )
        .hover(t.hover)
        .center()
        .on_press(|app: &mut SonicLinuxApp| app.toggle_speed_mode())
        .child(svg_icon(
            &icons::ARROW_UP,
            12.0,
            if s.speed_mode { t.accent } else { t.text_muted },
        ));

    row()
        .key("sidebar-bottom-nav")
        .w_full()
        .h(38.0)
        .px(8.0)
        .justify_between()
        .center_y()
        .child(
            row()
                .gap(2.0)
                .center_y()
                .child(nav_icon(CenterView::Settings, &icons::SETTINGS_GEAR))
                .child(nav_icon(CenterView::Swarm, &icons::MODELS))
                .child(nav_icon(CenterView::Diagnostics, &icons::WINDOW_ANALYTICS))
                .child(nav_icon(CenterView::Sandbox, &icons::SHIELD))
                .child(nav_icon(CenterView::Skills, &icons::POST_SKILL))
                .child(nav_icon(CenterView::Terminal, &icons::TERMINAL))
                .child(nav_icon(CenterView::Worktrees, &icons::SPLIT)),
        )
        .child(
            row()
                .gap(4.0)
                .center_y()
                .child(el().w(1.0).h(14.0).fill(t.border_subtle))
                .child(speed_btn),
        )
}
