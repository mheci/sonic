//! Left Rail — Ultra-clean `opencode-desktop` sidebar paired with T3 Code Inbox Sidebar V2:
//! - Calm monochrome navigation (`New session`, `Home`, `Search sessions`, `Swarm`)
//! - Active session highlight pill
//! - `Inbox` section header with on-demand filter/triage toggle (`≡`) so zero visual clutter
//!   appears by default, while full T3 Code filters, project scoping, snooze, settle, unsettle,
//!   and bulk triage stay one click away
//! - Compact single-line thread rows: project initial monogram + quiet status dot + truncated title
//! - Whisper-quiet collapsible `Snoozed` & `Settled` sections + subtle borderless harness footer

use chrono::Utc;
use rune::{Color, El, ScrollSpec, col, edit_access, row, text, text_input};

use crate::inbox::{InboxFilter, InboxThread, SnoozePreset, ThreadStatus};
use crate::state::{CenterView, SonicLinuxApp};
use crate::theme::{SonicTokens, Tone, ghost_button, pill_button, status_dot};

#[must_use]
pub fn render_left_rail(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    // Top minimal icon bar (matches opencode-desktop top-left rail chrome)
    let top_icons = row()
        .key("sidebar-project-header")
        .w_full()
        .h(34.0)
        .px(6.0)
        .gap(4.0)
        .center_y()
        .child(rail_icon_btn(
            t,
            "sidebar-menu-palette",
            "☰",
            |app: &mut SonicLinuxApp| {
                app.palette_open = !app.palette_open;
            },
        ))
        .child(rail_icon_btn(
            t,
            "hdr-toggle-sidebar",
            "◧",
            |app: &mut SonicLinuxApp| app.toggle_sidebar(),
        ));

    // Primary calm navigation links (opencode-desktop structure)
    let primary_nav = col()
        .w_full()
        .px(2.0)
        .gap(2.0)
        .child(rail_nav_item(
            t,
            "sidebar-new-session",
            "✎",
            s.locale.label_new_session(),
            false,
            |app: &mut SonicLinuxApp| app.new_session(),
        ))
        .child(rail_nav_item(
            t,
            "nav-session",
            "⌂",
            "Home",
            s.center_view == CenterView::Session && !s.home_landing,
            |app: &mut SonicLinuxApp| app.open_home(),
        ))
        .child(rail_nav_item(
            t,
            "sidebar-ctrlk-pill",
            "⌕",
            s.locale.label_search_hint(),
            s.palette_open || s.search_bar_open,
            |app: &mut SonicLinuxApp| {
                app.search_bar_open = !app.search_bar_open;
            },
        ))
        .child(rail_nav_item(
            t,
            "nav-swarm",
            "◎",
            "Automations",
            s.center_view == CenterView::Swarm,
            |app: &mut SonicLinuxApp| app.set_center_view(CenterView::Swarm),
        ));

    // Active session pill (echoes the highlighted "New session" row in opencode-desktop)
    let active_draft_pill = if s.center_view == CenterView::Session && s.home_landing {
        Some(
            row()
                .key("sidebar-active-draft")
                .role("button")
                .label("Active new session")
                .focusable(true)
                .w_full()
                .px(10.0)
                .py(7.0)
                .gap(9.0)
                .radius(8.0)
                .fill(t.composer_bg)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.open_home())
                .child(text("✎").font(t.text_sm()).color(t.text_muted).nowrap())
                .child(
                    text(s.locale.label_new_session())
                        .font(t.text_sm_bold())
                        .color(t.text)
                        .truncate(),
                ),
        )
    } else {
        None
    };

    // Optional inline search input (opens on `/` or clicking Search sessions)
    let inline_search = if s.search_bar_open || !s.search_input.text.is_empty() {
        Some(
            text_input(&s.search_input, t.text_xs())
                .key("sidebar-inline-search")
                .label("Filter inbox sessions")
                .w_full()
                .px(9.0)
                .py(6.0)
                .radius(7.0)
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_subtle)
                .color(t.text)
                .placeholder("Filter threads...", t.text_muted)
                .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.search_input))
                .on_submit(|app: &mut SonicLinuxApp, _tx| app.sync_search_query()),
        )
    } else {
        None
    };

    // Inbox / Recent section header with quiet filter-sliders toggle
    let unread = s.inbox.unread_count();
    let inbox_title = if unread > 0 {
        format!("Inbox · {unread}")
    } else {
        "Inbox".to_owned()
    };

    let inbox_header = row()
        .w_full()
        .px(8.0)
        .pt(10.0)
        .pb(4.0)
        .justify_between()
        .center_y()
        .child(
            text(inbox_title)
                .font(t.text_xs())
                .color(t.text_muted)
                .nowrap(),
        )
        .child(rail_icon_btn(
            t,
            "sidebar-filter-toggle",
            "≡",
            |app: &mut SonicLinuxApp| app.toggle_inbox_filters(),
        ));

    // On-demand T3 Code Inbox filter / project / bulk drawer (hidden by default for zero clutter)
    let filter_drawer = if s.inbox_filters_open || s.inbox.bulk_mode {
        Some(render_inbox_filter_drawer(s, t))
    } else {
        None
    };

    // Compact single-line T3 Code Inbox feed
    let (pinned_threads, active_threads, snoozed_threads, settled_threads) =
        s.inbox.visible_buckets();

    let mut feed = col().w_full().gap(2.0);

    for thr in pinned_threads.into_iter().chain(active_threads) {
        let selected = !s.home_landing
            && s.center_view == CenterView::Session
            && thr.id == s.inbox.selected_id;
        feed = feed.child(render_compact_thread_row(s, t, thr, selected));
    }

    if !snoozed_threads.is_empty() {
        let count = snoozed_threads.len();
        let expanded = s.inbox.snoozed_expanded || s.inbox.filter == InboxFilter::Snoozed;
        let chevron = if expanded { "▾" } else { "▸" };
        feed = feed.child(
            row()
                .key("inbox-snoozed-toggle")
                .role("button")
                .label("Toggle snoozed threads")
                .focusable(true)
                .w_full()
                .px(8.0)
                .pt(8.0)
                .pb(3.0)
                .justify_between()
                .center_y()
                .radius(6.0)
                .hover(t.hover)
                .on_press(|app: &mut SonicLinuxApp| {
                    app.inbox.snoozed_expanded = !app.inbox.snoozed_expanded;
                })
                .child(
                    text(format!("{chevron} Snoozed"))
                        .font(t.text_xs())
                        .color(t.text_muted.alpha(0.75)),
                )
                .child(
                    text(count.to_string())
                        .font(t.mono_xs())
                        .color(t.text_muted.alpha(0.65)),
                ),
        );
        if expanded {
            for thr in snoozed_threads {
                feed = feed.child(render_archived_row(t, thr, true));
            }
        }
    }

    if !settled_threads.is_empty() {
        let count = settled_threads.len();
        let expanded = s.inbox.settled_expanded || s.inbox.filter == InboxFilter::Settled;
        let chevron = if expanded { "▾" } else { "▸" };
        feed = feed.child(
            row()
                .key("inbox-settled-toggle")
                .role("button")
                .label("Toggle settled threads")
                .focusable(true)
                .w_full()
                .px(8.0)
                .pt(6.0)
                .pb(3.0)
                .justify_between()
                .center_y()
                .radius(6.0)
                .hover(t.hover)
                .on_press(|app: &mut SonicLinuxApp| {
                    app.inbox.settled_expanded = !app.inbox.settled_expanded;
                })
                .child(
                    text(format!("{chevron} {}", s.locale.label_settled()))
                        .font(t.text_xs())
                        .color(t.text_muted.alpha(0.75)),
                )
                .child(
                    text(count.to_string())
                        .font(t.mono_xs())
                        .color(t.text_muted.alpha(0.65)),
                ),
        );
        if expanded {
            for thr in settled_threads {
                feed = feed.child(render_archived_row(t, thr, false));
            }
        }
    }

    let scroll_feed = col()
        .key("inbox-thread-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .px(2.0)
        .scroll(ScrollSpec::default())
        .child(feed);

    // Whisper-quiet borderless footer for the remaining Sonic harness views
    let footer_nav = render_quiet_footer_nav(s, t);

    let mut rail = col()
        .key("sonic-left-sidebar")
        .w(244.0)
        .h_full()
        .min_h(0.0)
        .gap(6.0)
        .fill(t.frame)
        .child(top_icons)
        .child(primary_nav);

    if let Some(draft) = active_draft_pill {
        rail = rail.child(col().w_full().px(2.0).pt(4.0).child(draft));
    }
    if let Some(search) = inline_search {
        rail = rail.child(col().w_full().px(4.0).child(search));
    }

    rail = rail.child(inbox_header);

    if let Some(drawer) = filter_drawer {
        rail = rail.child(drawer);
    }

    rail.child(scroll_feed).child(footer_nav)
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
            "All".to_owned()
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
        .px(8.0)
        .py(8.0)
        .gap(6.0)
        .radius(8.0)
        .fill(t.panel)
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
                        "Exit Bulk"
                    } else {
                        "Bulk Triage"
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
                    "Hide",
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
                            "1h",
                            Tone::Neutral,
                            |app: &mut SonicLinuxApp| {
                                let n = app.inbox.bulk_snooze(SnoozePreset::OneHour, Utc::now());
                                app.last_notice = Some(format!("Snoozed {n} thread(s)."));
                            },
                        )),
                ),
        );
    }

    col().w_full().px(4.0).child(box_col)
}

fn render_compact_thread_row(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    thr: &InboxThread,
    selected: bool,
) -> El {
    let tid = thr.id.clone();
    let tid_bulk = thr.id.clone();
    let initial = thr
        .project
        .chars()
        .next()
        .unwrap_or('S')
        .to_ascii_uppercase()
        .to_string();

    // Small muted square monogram matching opencode-desktop's D / F badges
    let monogram = row()
        .size(18.0, 18.0)
        .radius(4.0)
        .fill(t.composer_bg)
        .center()
        .child(
            text(initial)
                .font(t.mono_xs_bold())
                .color(t.text_muted)
                .nowrap(),
        );

    let mut row_el = row()
        .key(format!("inbox-card-{tid}"))
        .role("button")
        .label(thr.title.clone())
        .focusable(true)
        .w_full()
        .px(8.0)
        .py(6.0)
        .gap(8.0)
        .radius(7.0)
        .fill(if selected {
            t.composer_bg
        } else {
            Color::TRANSPARENT
        })
        .hover(t.hover)
        .center_y()
        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid));

    if s.inbox.bulk_mode {
        row_el = row_el.child(ghost_button(
            t,
            format!("bulk-chk-{tid_bulk}"),
            if thr.bulk_selected { "☑" } else { "☐" },
            Tone::Neutral,
            move |app: &mut SonicLinuxApp| app.inbox.bulk_toggle(&tid_bulk),
        ));
    }

    row_el = row_el.child(monogram).child(
        text(thr.title.clone())
            .font(if selected || thr.unread {
                t.text_sm_bold()
            } else {
                t.text_sm()
            })
            .color(if selected || thr.unread {
                t.text
            } else {
                t.text_muted
            })
            .grow(1.0)
            .min_w(0.0)
            .truncate(),
    );

    // Subtle tiny status dot only when attention or activity matters
    match thr.status {
        ThreadStatus::Running => {
            row_el = row_el.child(status_dot(t, Tone::Accent, 5.0));
        }
        ThreadStatus::NeedsMe => {
            row_el = row_el.child(status_dot(t, Tone::Warning, 5.0));
        }
        ThreadStatus::Failed => {
            row_el = row_el.child(status_dot(t, Tone::Danger, 5.0));
        }
        _ => {}
    }

    row_el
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
                .color(t.text_muted.alpha(0.75))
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

fn render_quiet_footer_nav(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let secondary = [
        CenterView::Skills,
        CenterView::Diagnostics,
        CenterView::Sandbox,
        CenterView::Terminal,
        CenterView::Worktrees,
        CenterView::Settings,
    ];
    let mut r = row()
        .key("sidebar-bottom-nav")
        .w_full()
        .px(6.0)
        .py(6.0)
        .gap(2.0)
        .justify_between()
        .center_y();

    for view in secondary {
        let active = s.center_view == view;
        r = r.child(
            row()
                .key(format!("nav-{}", view.slug()))
                .role("button")
                .label(view.title())
                .focusable(true)
                .px(5.0)
                .py(4.0)
                .radius(5.0)
                .fill(if active {
                    t.composer_bg
                } else {
                    Color::TRANSPARENT
                })
                .hover(t.hover)
                .center_y()
                .on_press(move |app: &mut SonicLinuxApp| app.set_center_view(view))
                .child(
                    text(view.short_label())
                        .font(t.text_xs())
                        .color(if active {
                            t.text
                        } else {
                            t.text_muted.alpha(0.75)
                        })
                        .nowrap(),
                ),
        );
    }

    r
}

fn rail_nav_item<S: 'static>(
    t: &SonicTokens,
    key: impl Into<String>,
    icon: &str,
    label_str: impl Into<String>,
    active: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let label_owned = label_str.into();
    row()
        .key(key.into())
        .role("button")
        .label(label_owned.clone())
        .focusable(true)
        .w_full()
        .px(10.0)
        .py(6.5)
        .gap(9.0)
        .radius(7.0)
        .fill(if active {
            t.composer_bg
        } else {
            Color::TRANSPARENT
        })
        .hover(t.hover)
        .center_y()
        .on_press(on_press)
        .child(
            text(icon.to_owned())
                .font(t.text_sm())
                .color(if active { t.text } else { t.text_muted })
                .nowrap(),
        )
        .child(
            text(label_owned)
                .font(if active {
                    t.text_sm_bold()
                } else {
                    t.text_sm()
                })
                .color(if active { t.text } else { t.text_muted })
                .truncate(),
        )
}

fn rail_icon_btn<S: 'static>(
    t: &SonicTokens,
    key: impl Into<String>,
    icon: &str,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    row()
        .key(key.into())
        .role("button")
        .label(icon.to_owned())
        .focusable(true)
        .px(7.0)
        .py(4.0)
        .radius(6.0)
        .fill(Color::TRANSPARENT)
        .hover(t.hover)
        .center()
        .on_press(on_press)
        .child(
            text(icon.to_owned())
                .font(t.text_sm())
                .color(t.text_muted)
                .nowrap(),
        )
}
