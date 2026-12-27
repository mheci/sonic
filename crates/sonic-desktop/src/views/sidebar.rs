//! Left Sidebar — Production T3 Code Inbox Sidebar V2 with full thread controls:
//! - Integrated native titlebar top brand band (`[◧] [S] Sonic`, window-draggable)
//! - Always-useful live full-text Search (filters titles, messages, tools, skills, branches, models
//!   on every keystroke with match count + clear button) + Filter/Sort/Group drawer + Add Project
//! - Pinned `New session` button directly below Search
//! - Rich 3-line scannable inbox thread cards with Pin/Star/Unread/Token badges, inline rename,
//!   right-click (`on_secondary_press`) & `⋯` thread action menu (Rename, Pin, Star, Unread, Fork,
//!   Snooze 1h/Tomorrow/Mon, Settle/Restore, Sandbox, Export Markdown, Copy Transcript, Delete+Undo)
//! - Collapsible Pinned, Working, Snoozed, and Settled sections + Undo Delete bar + bottom nav strip

use chrono::Utc;
use rune::{
    Color, Cursor, El, FileDialogOptions, Icon, ScrollSpec, Tx, col, edit_access, el, row, text,
    text_input,
};

use crate::config::SettingsSection;
use crate::inbox::{InboxFilter, InboxSort, InboxThread, SnoozePreset, ThreadStatus};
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

    // 2. Always-live interactive Search input + Filter/Sort + Add Project icons
    let live_query = if !s.search_input.text.is_empty() {
        s.search_input.text.as_str()
    } else {
        s.inbox.search_query.as_str()
    };
    let (pinned_threads, active_threads, snoozed_threads, settled_threads) =
        s.inbox.visible_buckets_with_query(live_query);
    let total_matches =
        pinned_threads.len() + active_threads.len() + snoozed_threads.len() + settled_threads.len();

    let mut search_pill = row()
        .key("sidebar-ctrlk-pill")
        .grow(1.0)
        .min_w(0.0)
        .px(7.0)
        .py(4.5)
        .gap(6.0)
        .radius(7.0)
        .continuous_corners()
        .fill(if s.search_bar_open || !live_query.is_empty() {
            t.composer_bg
        } else {
            Color::TRANSPARENT
        })
        .border(
            t.hairline_width,
            if !live_query.is_empty() {
                t.accent.alpha(0.55)
            } else if s.search_bar_open {
                t.border_strong
            } else {
                t.border_subtle
            },
        )
        .center_y()
        .child(svg_icon(
            &icons::MAGNIFYING_GLASS,
            13.0,
            if !live_query.is_empty() {
                t.accent
            } else {
                t.text_muted
            },
        ))
        .child(
            text_input(&s.search_input, t.text_xs())
                .key("sidebar-inline-search")
                .label("Search threads, messages, branches, models, and skills")
                .grow(1.0)
                .min_w(0.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(s.locale.label_search_hint(), t.text_faint)
                .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.search_input))
                .on_submit(|app: &mut SonicLinuxApp, _tx| app.sync_search_query()),
        );

    if !live_query.is_empty() {
        search_pill = search_pill
            .child(
                text(format!("{total_matches}"))
                    .font(t.mono_xs())
                    .color(t.accent)
                    .nowrap(),
            )
            .child(
                row()
                    .key("sidebar-search-clear")
                    .role("button")
                    .label("Clear search")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .padding(2.0)
                    .radius(4.0)
                    .hover(t.hover)
                    .on_press(|app: &mut SonicLinuxApp| app.clear_search())
                    .child(svg_icon(&icons::CLOSE, 11.0, t.text_muted)),
            );
    }

    let action_bar = row()
        .w_full()
        .px(10.0)
        .pb(6.0)
        .gap(4.0)
        .justify_between()
        .center_y()
        .child(search_pill)
        .child(
            row()
                .gap(2.0)
                .shrink_by(0.0)
                .center_y()
                .child(icon_btn(
                    t,
                    "sidebar-filter-toggle",
                    "Filter, sort, and group inbox",
                    &icons::SLIDERS,
                    s.inbox_filters_open
                        || s.inbox.bulk_mode
                        || s.inbox.filter != InboxFilter::All
                        || s.inbox.sort != InboxSort::Recent
                        || s.inbox.group_by_project,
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

    // Optional filter / sort / grouping / bulk triage drawer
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

    // 3. Partition visible threads into Pinned, Main Inbox, Working, Snoozed, and Settled
    let mut working_threads: Vec<&InboxThread> = Vec::new();
    let mut pinned_inbox: Vec<&InboxThread> = Vec::new();
    let mut main_inbox: Vec<&InboxThread> = Vec::new();
    for thr in pinned_threads {
        if thr.status == ThreadStatus::Running {
            working_threads.push(thr);
        } else {
            pinned_inbox.push(thr);
        }
    }
    for thr in active_threads {
        if thr.status == ThreadStatus::Running {
            working_threads.push(thr);
        } else {
            main_inbox.push(thr);
        }
    }

    let mut feed = col().w_full().px(8.0).gap(4.0);
    if pinned_inbox.is_empty()
        && main_inbox.is_empty()
        && working_threads.is_empty()
        && snoozed_threads.is_empty()
        && settled_threads.is_empty()
    {
        feed = feed.child(
            col()
                .w_full()
                .px(12.0)
                .py(28.0)
                .gap(5.0)
                .center()
                .child(
                    text(if !live_query.is_empty() {
                        "No matching sessions"
                    } else {
                        "No sessions yet"
                    })
                    .font(t.text_xs_bold())
                    .color(t.text_muted),
                )
                .child(
                    text(if !live_query.is_empty() {
                        "Try another keyword, branch, model, or clear the search filter."
                    } else {
                        "Start a new session above or type a prompt to begin."
                    })
                    .font(t.text_2xs())
                    .color(t.text_faint)
                    .wrap(),
                ),
        );
    }

    if !pinned_inbox.is_empty() {
        feed = feed.child(
            row()
                .w_full()
                .px(8.0)
                .pt(2.0)
                .pb(1.0)
                .gap(5.0)
                .center_y()
                .child(svg_icon(&icons::PIN_ICON, 11.0, t.accent))
                .child(
                    text(format!("Pinned · {}", pinned_inbox.len()))
                        .font(t.text_2xs())
                        .color(t.text_faint),
                ),
        );
        for thr in pinned_inbox {
            let selected = !s.home_landing
                && s.center_view == CenterView::Session
                && thr.id == s.inbox.selected_id;
            feed = feed.child(render_t3_inbox_row(s, t, thr, selected, false));
        }
    }

    if s.inbox.group_by_project && !main_inbox.is_empty() {
        let mut seen_projects: Vec<String> = Vec::new();
        for thr in &main_inbox {
            if !seen_projects.contains(&thr.project) {
                seen_projects.push(thr.project.clone());
            }
        }
        for proj in seen_projects {
            let group_items: Vec<&InboxThread> = main_inbox
                .iter()
                .copied()
                .filter(|thr| thr.project == proj)
                .collect();
            feed = feed.child(
                row()
                    .w_full()
                    .px(8.0)
                    .pt(5.0)
                    .pb(1.0)
                    .justify_between()
                    .center_y()
                    .child(
                        row()
                            .gap(5.0)
                            .center_y()
                            .child(project_badge(t, &proj))
                            .child(text(proj).font(t.text_2xs()).color(t.text_muted)),
                    )
                    .child(
                        text(format!("{}", group_items.len()))
                            .font(t.mono_xs())
                            .color(t.text_faint),
                    ),
            );
            for thr in group_items {
                let selected = !s.home_landing
                    && s.center_view == CenterView::Session
                    && thr.id == s.inbox.selected_id;
                feed = feed.child(render_t3_inbox_row(s, t, thr, selected, false));
            }
        }
    } else {
        for thr in main_inbox {
            let selected = !s.home_landing
                && s.center_view == CenterView::Session
                && thr.id == s.inbox.selected_id;
            feed = feed.child(render_t3_inbox_row(s, t, thr, selected, false));
        }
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

    // 4. Pinned bottom `Working` bucket + `Settled` row + Undo Delete toast
    let mut bottom_buckets = col().w_full().px(8.0).py(6.0).gap(4.0);

    if let Some(ref deleted) = s.inbox.deleted_undo {
        bottom_buckets = bottom_buckets.child(
            row()
                .key("inbox-undo-delete-bar")
                .w_full()
                .px(8.0)
                .py(5.0)
                .gap(6.0)
                .radius(7.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_strong)
                .justify_between()
                .center_y()
                .child(
                    text(format!("Deleted {}", deleted.title))
                        .font(t.text_2xs())
                        .color(t.text_muted)
                        .grow(1.0)
                        .min_w(0.0)
                        .truncate(),
                )
                .child(ghost_button(
                    t,
                    "inbox-undo-delete-btn",
                    "Undo",
                    Tone::Accent,
                    |app: &mut SonicLinuxApp| app.undo_delete_thread(),
                )),
        );
    }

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
        .child(action_bar)
        .child(new_session_bar);

    if let Some(drawer) = filter_drawer {
        rail = rail.child(drawer);
    }

    rail.child(scroll_feed)
        .child(hairline_h(t))
        .child(bottom_buckets)
        .child(hairline_h(t))
        .child(bottom_bar)
}

/// Rich 3-line T3 Code inbox thread item with right-click context menu, inline rename,
/// `⋯` action menu, and selected-thread quick controls.
fn render_t3_inbox_row(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    thr: &InboxThread,
    selected: bool,
    is_working_card: bool,
) -> El {
    let tid = thr.id.clone();
    let tid_ctx = thr.id.clone();
    let tid_menu = thr.id.clone();
    let tid_bulk = thr.id.clone();
    let is_renaming = s.renaming_thread_id.as_deref() == Some(thr.id.as_str());
    let menu_open = s.thread_menu_id.as_deref() == Some(thr.id.as_str());
    let age = thr.age_label(s.inbox.now);

    // Line 1 right-side status / timestamp + `⋯` actions button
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

    // Line 1: Project monogram + project name + pin/unread badges + status + `⋯` button
    let mut proj_left = row().gap(5.0).center_y().grow(1.0).min_w(0.0);
    if s.inbox.bulk_mode {
        proj_left = proj_left.child(ghost_button(
            t,
            format!("bulk-chk-{tid_bulk}"),
            if thr.bulk_selected { "[x]" } else { "[ ]" },
            Tone::Neutral,
            move |app: &mut SonicLinuxApp| app.inbox.bulk_toggle(&tid_bulk),
        ));
    }
    if thr.unread {
        proj_left = proj_left.child(status_dot(t, Tone::Accent, 5.5));
    }
    let is_no_project = thr.project.eq_ignore_ascii_case("No project") || thr.project.is_empty();
    proj_left = proj_left
        .child(if is_no_project {
            svg_icon(&icons::FOLDER, 12.0, t.text_faint)
        } else {
            project_badge(t, &thr.project)
        })
        .child(
            text(if is_no_project {
                "No project".to_owned()
            } else {
                thr.project.clone()
            })
            .font(t.text_xs())
            .color(if is_no_project {
                t.text_faint
            } else {
                t.text_muted
            })
            .truncate(),
        );
    if thr.pinned {
        proj_left = proj_left.child(svg_icon(&icons::PIN_ICON, 10.5, t.accent));
    }

    let menu_trigger = row()
        .key(format!("thread-menu-btn-{tid_menu}"))
        .role("button")
        .label("Thread actions")
        .focusable(true)
        .cursor(Cursor::Pointer)
        .size(20.0, 18.0)
        .radius(5.0)
        .fill(if menu_open {
            t.surface_active
        } else {
            Color::TRANSPARENT
        })
        .hover(t.hover)
        .center()
        .on_press(move |app: &mut SonicLinuxApp| app.toggle_thread_menu(&tid_menu))
        .child(svg_icon(
            &icons::OUTLINE_DOTS,
            12.0,
            if menu_open || selected {
                t.text
            } else {
                t.text_faint
            },
        ));

    let line1 = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(5.0)
        .child(proj_left)
        .child(
            row()
                .gap(4.0)
                .shrink_by(0.0)
                .center_y()
                .child(status_right)
                .child(menu_trigger),
        );

    // Line 2: Thread title OR live inline rename input
    let line2 = if is_renaming {
        row()
            .w_full()
            .px(6.0)
            .py(3.0)
            .gap(4.0)
            .radius(6.0)
            .fill(t.panel)
            .border(1.0, t.accent.alpha(0.75))
            .center_y()
            .child(
                text_input(&s.rename_input, t.text_xs_bold())
                    .key("thread-inline-rename-input")
                    .label("Rename thread")
                    .grow(1.0)
                    .min_w(0.0)
                    .fill(Color::TRANSPARENT)
                    .color(t.text)
                    .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.rename_input))
                    .on_submit(|app: &mut SonicLinuxApp, _tx| app.commit_rename_thread()),
            )
            .child(icon_btn(
                t,
                "thread-rename-save",
                "Save title",
                &icons::CHECK,
                true,
                |app: &mut SonicLinuxApp| app.commit_rename_thread(),
            ))
    } else {
        text(thr.title.clone())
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
            .truncate()
    };

    // Line 3: Branch/worktree path + subtle star/token info + local engine mark
    let mut right_l3 = row().gap(5.0).shrink_by(0.0).center_y();
    if thr.starred {
        right_l3 = right_l3.child(text("★").font(t.text_2xs()).color(t.warning).nowrap());
    }
    if thr.tokens_used > 0 {
        let tok_lbl = if thr.tokens_used >= 1000 {
            format!("{:.1}k", thr.tokens_used as f64 / 1000.0)
        } else {
            format!("{}", thr.tokens_used)
        };
        right_l3 = right_l3.child(text(tok_lbl).font(t.mono_xs()).color(t.text_faint).nowrap());
    }
    right_l3 = right_l3.child(svg_icon(
        &icons::SONIC_MARK_ICON,
        11.5,
        if is_working_card || selected {
            t.accent
        } else {
            t.text_faint
        },
    ));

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
                .child(svg_icon(
                    if thr.branch.is_empty() {
                        &icons::SHIELD
                    } else {
                        &icons::BRANCH
                    },
                    11.0,
                    t.text_faint,
                ))
                .child(
                    text(if thr.branch.is_empty() {
                        thr.policy.summary_badge()
                    } else {
                        thr.branch.clone()
                    })
                    .font(t.mono_xs())
                    .color(t.text_faint)
                    .truncate(),
                ),
        )
        .child(right_l3);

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

    let mut card = col()
        .key(format!("inbox-card-{tid}"))
        .role("button")
        .label(thr.title.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(3.5)
        .radius(10.0)
        .continuous_corners()
        .fill(fill)
        .border(t.hairline_width, border)
        .hover(t.hover)
        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid))
        .on_secondary_press(move |app: &mut SonicLinuxApp, _p, _tx| {
            app.toggle_thread_menu(&tid_ctx);
        })
        .child(line1)
        .child(line2)
        .child(line3);

    // Quick inline control strip on the currently selected thread card
    if selected && !is_renaming {
        let tid_pin = thr.id.clone();
        let tid_ren = thr.id.clone();
        let tid_fork = thr.id.clone();
        let tid_settle = thr.id.clone();
        let tid_del = thr.id.clone();
        card = card.child(
            row()
                .key(format!("thread-quickbar-{}", thr.id))
                .w_full()
                .pt(4.0)
                .mt(2.0)
                .gap(3.0)
                .border_sides([t.hairline_width, 0.0, 0.0, 0.0], t.border_subtle)
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(2.0)
                        .center_y()
                        .child(icon_btn(
                            t,
                            format!("qa-pin-{tid_pin}"),
                            if thr.pinned {
                                "Unpin thread"
                            } else {
                                "Pin thread"
                            },
                            &icons::PIN_ICON,
                            thr.pinned,
                            move |app: &mut SonicLinuxApp| {
                                app.inbox.toggle_pin(&tid_pin);
                                app.persist_sessions();
                            },
                        ))
                        .child(
                            row()
                                .key(format!("qa-rename-{tid_ren}"))
                                .role("button")
                                .label("Rename thread")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(24.0, 24.0)
                                .radius(6.0)
                                .hover(t.hover)
                                .center()
                                .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                                    app.start_rename_thread(&tid_ren);
                                    tx.focus_when_shown("thread-inline-rename-input", false);
                                })
                                .child(svg_icon(&icons::EDIT, 13.0, t.text_muted)),
                        )
                        .child(icon_btn(
                            t,
                            format!("qa-fork-{tid_fork}"),
                            "Fork thread",
                            &icons::FORK,
                            false,
                            move |app: &mut SonicLinuxApp| {
                                if let Some(new_id) = app.inbox.fork_thread(&tid_fork) {
                                    app.select_thread(&new_id);
                                    app.persist_sessions();
                                }
                            },
                        ))
                        .child(icon_btn(
                            t,
                            format!("qa-settle-{tid_settle}"),
                            "Settle (archive) thread",
                            &icons::ARCHIVE,
                            false,
                            move |app: &mut SonicLinuxApp| {
                                app.inbox.settle_thread(&tid_settle, Utc::now());
                                app.persist_sessions();
                            },
                        )),
                )
                .child(icon_btn(
                    t,
                    format!("qa-delete-{tid_del}"),
                    "Delete thread",
                    &icons::CLOSE,
                    false,
                    move |app: &mut SonicLinuxApp| app.delete_thread_with_undo(&tid_del),
                )),
        );
    }

    if menu_open {
        col()
            .w_full()
            .gap(4.0)
            .child(card)
            .child(render_thread_action_menu(t, thr))
    } else {
        card
    }
}

type ThreadMenuAction = Box<dyn Fn(&mut SonicLinuxApp, &mut Tx)>;

/// Full per-thread action panel opened via `⋯` or right-click (`on_secondary_press`).
fn render_thread_action_menu(t: &SonicTokens, thr: &InboxThread) -> El {
    let tid = thr.id.clone();
    let menu_item = |key: String,
                     ic: &'static Icon,
                     label_str: &'static str,
                     danger: bool,
                     on_press: ThreadMenuAction| {
        row()
            .key(key)
            .role("button")
            .label(label_str)
            .focusable(true)
            .cursor(Cursor::Pointer)
            .w_full()
            .px(8.0)
            .py(5.0)
            .gap(7.0)
            .radius(6.0)
            .hover(t.hover)
            .center_y()
            .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| on_press(app, tx))
            .child(svg_icon(
                ic,
                12.5,
                if danger { t.danger } else { t.text_muted },
            ))
            .child(
                text(label_str)
                    .font(t.text_xs())
                    .color(if danger { t.danger } else { t.text }),
            )
    };

    let t_ren = tid.clone();
    let t_pin = tid.clone();
    let t_star = tid.clone();
    let t_unread = tid.clone();
    let t_fork = tid.clone();
    let t_settle = tid.clone();
    let t_sandbox = tid.clone();
    let t_copy = tid.clone();
    let t_export = tid.clone();
    let t_del = tid.clone();
    let t_sn1 = tid.clone();
    let t_sn2 = tid.clone();
    let t_sn3 = tid.clone();

    col()
        .key(format!("thread-action-menu-{tid}"))
        .w_full()
        .padding(6.0)
        .gap(2.0)
        .radius(9.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_strong)
        .child(menu_item(
            format!("tm-rename-{tid}"),
            &icons::EDIT,
            "Rename session",
            false,
            Box::new(move |app, tx| {
                app.start_rename_thread(&t_ren);
                tx.focus_when_shown("thread-inline-rename-input", false);
            }),
        ))
        .child(menu_item(
            format!("tm-pin-{tid}"),
            &icons::PIN_ICON,
            if thr.pinned {
                "Unpin from top"
            } else {
                "Pin to top"
            },
            false,
            Box::new(move |app, _| {
                app.inbox.toggle_pin(&t_pin);
                app.thread_menu_id = None;
                app.persist_sessions();
            }),
        ))
        .child(menu_item(
            format!("tm-star-{tid}"),
            &icons::CIRCLE_CHECK,
            if thr.starred {
                "Remove star"
            } else {
                "Star (protect from auto-settle)"
            },
            false,
            Box::new(move |app, _| {
                app.inbox.toggle_star(&t_star);
                app.thread_menu_id = None;
                app.persist_sessions();
            }),
        ))
        .child(menu_item(
            format!("tm-unread-{tid}"),
            &icons::INFO,
            if thr.unread {
                "Mark as read"
            } else {
                "Mark as unread"
            },
            false,
            Box::new(move |app, _| {
                app.inbox.toggle_unread(&t_unread);
                app.thread_menu_id = None;
                app.persist_sessions();
            }),
        ))
        .child(menu_item(
            format!("tm-fork-{tid}"),
            &icons::FORK,
            "Duplicate / Fork thread",
            false,
            Box::new(move |app, _| {
                if let Some(new_id) = app.inbox.fork_thread(&t_fork) {
                    app.select_thread(&new_id);
                    app.persist_sessions();
                }
            }),
        ))
        .child(menu_item(
            format!("tm-sandbox-{tid}"),
            &icons::SHIELD,
            "Thread folders & internet",
            false,
            Box::new(move |app, _| {
                app.select_thread(&t_sandbox);
                app.capabilities_popover_open = true;
            }),
        ))
        .child(
            row()
                .w_full()
                .px(6.0)
                .py(4.0)
                .gap(4.0)
                .center_y()
                .child(svg_icon(&icons::CLOCK_ICON, 11.5, t.text_faint))
                .child(pill_button(
                    t,
                    format!("tm-snooze-1h-{tid}"),
                    "1h",
                    false,
                    false,
                    move |app: &mut SonicLinuxApp| {
                        app.inbox
                            .snooze_thread(&t_sn1, SnoozePreset::OneHour, Utc::now());
                        app.thread_menu_id = None;
                        app.persist_sessions();
                    },
                ))
                .child(pill_button(
                    t,
                    format!("tm-snooze-tom-{tid}"),
                    "Tomorrow",
                    false,
                    false,
                    move |app: &mut SonicLinuxApp| {
                        app.inbox
                            .snooze_thread(&t_sn2, SnoozePreset::TomorrowNineAm, Utc::now());
                        app.thread_menu_id = None;
                        app.persist_sessions();
                    },
                ))
                .child(pill_button(
                    t,
                    format!("tm-snooze-mon-{tid}"),
                    "Mon",
                    false,
                    false,
                    move |app: &mut SonicLinuxApp| {
                        app.inbox
                            .snooze_thread(&t_sn3, SnoozePreset::NextMondayNineAm, Utc::now());
                        app.thread_menu_id = None;
                        app.persist_sessions();
                    },
                )),
        )
        .child(hairline_h(t))
        .child(menu_item(
            format!("tm-copy-{tid}"),
            &icons::COPY,
            "Copy Markdown transcript",
            false,
            Box::new(move |app, tx| {
                if let Some(md) = app.inbox.export_thread_markdown(&t_copy) {
                    tx.copy(md);
                    app.last_notice =
                        Some("Copied full session transcript to clipboard.".to_owned());
                }
                app.thread_menu_id = None;
            }),
        ))
        .child(menu_item(
            format!("tm-export-{tid}"),
            &icons::DOWNLOAD,
            "Export session (.md)...",
            false,
            Box::new(move |app, tx| {
                let id_inner = t_export.clone();
                let opts = FileDialogOptions {
                    title: "Export Sonic Session as Markdown".into(),
                    ..Default::default()
                };
                app.thread_menu_id = None;
                tx.save_file(opts, move |app: &mut SonicLinuxApp, res, _| {
                    if let Ok(Some(path)) = res {
                        app.export_thread_to_path(&id_inner, &path);
                    }
                });
            }),
        ))
        .child(menu_item(
            format!("tm-settle-{tid}"),
            &icons::ARCHIVE,
            if thr.is_settled() {
                "Restore to inbox"
            } else {
                "Settle (archive)"
            },
            false,
            Box::new(move |app, _| {
                if app
                    .inbox
                    .threads
                    .iter()
                    .find(|x| x.id == t_settle)
                    .is_some_and(|x| x.is_settled())
                {
                    app.inbox.unsettle_thread(&t_settle, Utc::now());
                } else {
                    app.inbox.settle_thread(&t_settle, Utc::now());
                }
                app.thread_menu_id = None;
                app.persist_sessions();
            }),
        ))
        .child(hairline_h(t))
        .child(menu_item(
            format!("tm-delete-{tid}"),
            &icons::CLOSE,
            "Delete session",
            true,
            Box::new(move |app, _| app.delete_thread_with_undo(&t_del)),
        ))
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
    let tid_del = thr.id.clone();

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
        .gap(5.0)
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
        .child(
            row()
                .gap(3.0)
                .shrink_by(0.0)
                .center_y()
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
                        app.persist_sessions();
                    },
                ))
                .child(icon_btn(
                    t,
                    format!("arch-del-{tid_del}"),
                    "Delete archived thread",
                    &icons::CLOSE,
                    false,
                    move |app: &mut SonicLinuxApp| app.delete_thread_with_undo(&tid_del),
                )),
        )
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

    let mut sort_row = row().w_full().gap(3.0).flex_wrap().center_y().child(
        text("Sort:")
            .font(t.text_2xs())
            .color(t.text_faint)
            .nowrap(),
    );
    for srt in InboxSort::ALL {
        let active = s.inbox.sort == srt;
        sort_row = sort_row.child(pill_button(
            t,
            format!("inbox-sort-{}", srt.label()),
            srt.label(),
            active,
            false,
            move |app: &mut SonicLinuxApp| app.set_inbox_sort(srt),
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
        .child(sort_row)
        .child(proj_row)
        .child(
            row()
                .w_full()
                .gap(4.0)
                .flex_wrap()
                .center_y()
                .child(pill_button(
                    t,
                    "sidebar-group-toggle",
                    if s.inbox.group_by_project {
                        "Grouped: Repo"
                    } else {
                        "Group by repo"
                    },
                    s.inbox.group_by_project,
                    false,
                    |app: &mut SonicLinuxApp| app.toggle_group_by_project(),
                ))
                .child(pill_button(
                    t,
                    "sidebar-settle-done",
                    "Settle done",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.settle_all_done_threads(),
                ))
                .child(pill_button(
                    t,
                    "sidebar-clear-settled",
                    "Clear archive",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.clear_settled_threads(),
                )),
        )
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
                                app.persist_sessions();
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
                                app.persist_sessions();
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
            .size(24.0, 26.0)
            .radius(6.0)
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
                13.5,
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
        .px(8.0)
        .py(6.0)
        .justify_between()
        .center_y()
        .gap(4.0)
        .child(
            row()
                .grow(1.0)
                .min_w(0.0)
                .gap(2.0)
                .center_y()
                .flex_wrap()
                .child(nav_icon(CenterView::Settings, &icons::SETTINGS_GEAR))
                .child(nav_icon(CenterView::Files, &icons::FOLDER))
                .child(nav_icon(CenterView::Soul, &icons::BRAIN))
                .child(nav_icon(CenterView::History, &icons::CLOCK_ICON))
                .child(nav_icon(CenterView::Swarm, &icons::MODELS))
                .child(nav_icon(CenterView::Diagnostics, &icons::WINDOW_ANALYTICS))
                .child(nav_icon(CenterView::Sandbox, &icons::SHIELD))
                .child(nav_icon(CenterView::Skills, &icons::POST_SKILL))
                .child(nav_icon(CenterView::Automations, &icons::REFRESH))
                .child(nav_icon(CenterView::Stats, &icons::WAVEFORM))
                .child(nav_icon(CenterView::Terminal, &icons::TERMINAL))
                .child(nav_icon(CenterView::Worktrees, &icons::SPLIT)),
        )
        .child(
            row()
                .gap(4.0)
                .center_y()
                .child(el().w(1.0).h(18.0).fill(t.border_subtle))
                .child(speed_btn),
        )
}
