//! Left Rail — Exact T3 Code Sidebar-V2 Inbox integrated into `opencode-desktop`'s obsidian shell:
//! - Inbox header with live unread badge, bulk-triage toggle, and `+ New` button
//! - Project filter chips + `Ctrl+K` command-palette / fuzzy search bar
//! - Status filter strip (`All`, `Active`, `Needs me`, `Failed`, `Snoozed`, `Settled`, `Starred`)
//! - Bulk triage bar (`Settle`, `Snooze 1h`, `Mark Read`, `Clear`)
//! - `PINNED` section + rich active inbox cards with `2px` left status rail, unread cyan dot,
//!   braille spinner for running agents, 1-line preview snippet, model/sandbox/PR badges,
//!   token/cost meter, AI-suggested next action, and inline snooze/settle/pin/unread/fork triage
//! - Collapsible `Snoozed` group with wake timestamp and one-click `Wake`
//! - Collapsible `Settled` group with auto-settle reason and reversible `Unsettle`
//! - Compact bottom Sonic harness view bar

use chrono::Utc;
use rune::{El, ScrollSpec, col, edit_access, el, row, text, text_input};

use crate::inbox::{InboxFilter, InboxThread, SnoozePreset, ThreadStatus};
use crate::state::{CenterView, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, ghost_button, hairline_h, micro_badge, pill_button, progress_meter,
    status_dot,
};

#[must_use]
pub fn render_left_rail(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let unread = s.inbox.unread_count();

    // T3 Code Sidebar-V2 Inbox header: title + unread badge + bulk triage + New CTA
    let mut header_left = row()
        .gap(6.0)
        .center_y()
        .child(text("Inbox").font(t.text_sm_bold()).color(t.text).nowrap());
    if unread > 0 {
        header_left = header_left.child(micro_badge(t, unread.to_string(), Tone::Accent));
    }

    let top_header = row()
        .key("sidebar-project-header")
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(6.0)
        .justify_between()
        .center_y()
        .child(header_left)
        .child(
            row()
                .gap(4.0)
                .center_y()
                .child(pill_button(
                    t,
                    "sidebar-bulk-toggle",
                    if s.inbox.bulk_mode { "Done" } else { "Bulk" },
                    s.inbox.bulk_mode,
                    false,
                    |app: &mut SonicLinuxApp| {
                        app.inbox.bulk_mode = !app.inbox.bulk_mode;
                        if !app.inbox.bulk_mode {
                            app.inbox.bulk_clear();
                        }
                    },
                ))
                .child(pill_button(
                    t,
                    "sidebar-new-session",
                    s.locale.label_new_session(),
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.new_session(),
                )),
        );

    // Project scope chips (flat inbox scoped by workspace/project)
    let mut proj_row = row()
        .key("sidebar-project-chips")
        .w_full()
        .gap(4.0)
        .flex_wrap()
        .center_y();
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

    // Ctrl+K fuzzy search trigger pill (opencode-desktop style)
    let search_pill = row()
        .key("sidebar-ctrlk-pill")
        .role("button")
        .label("Open command palette")
        .focusable(true)
        .w_full()
        .px(8.0)
        .py(5.0)
        .radius(t.radius_md)
        .fill(t.card)
        .border(t.hairline_width, t.hairline)
        .hover(t.hover)
        .justify_between()
        .center_y()
        .on_press(|app: &mut SonicLinuxApp| {
            app.palette_open = !app.palette_open;
        })
        .child(
            text(s.locale.label_search_hint())
                .font(t.text_xs())
                .color(t.text_muted)
                .truncate(),
        );

    let mut search_section = col()
        .w_full()
        .px(10.0)
        .py(6.0)
        .gap(6.0)
        .child(search_pill)
        .child(proj_row);

    if s.search_bar_open || !s.search_input.text.is_empty() {
        search_section = search_section.child(
            text_input(&s.search_input, t.text_xs())
                .key("sidebar-inline-search")
                .label("Filter inbox sessions")
                .w_full()
                .px(8.0)
                .py(4.0)
                .radius(t.radius_sm)
                .fill(t.code_bg)
                .border(t.hairline_width, t.accent.alpha(0.5))
                .color(t.text)
                .placeholder("Filter threads... (/)", t.text_muted)
                .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.search_input))
                .on_submit(|app: &mut SonicLinuxApp, _tx| app.sync_search_query()),
        );
    }

    // Filter pills strip: All / Active / Needs me (N) / Failed / Snoozed / Settled / Starred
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
    search_section = search_section.child(filter_row);

    // Conditional T3 Code Bulk Triage bar
    let bulk_count = s.inbox.bulk_selected_count();
    if s.inbox.bulk_mode {
        let bulk_bar = row()
            .key("inbox-bulk-bar")
            .w_full()
            .px(8.0)
            .py(5.0)
            .gap(4.0)
            .radius(t.radius_sm)
            .fill(t.accent_subtle)
            .border(t.hairline_width, t.accent.alpha(0.45))
            .justify_between()
            .center_y()
            .child(
                text(format!("{bulk_count} selected"))
                    .font(t.mono_xs_bold())
                    .color(t.accent),
            )
            .child(
                row()
                    .gap(4.0)
                    .center_y()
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
                        Tone::Info,
                        |app: &mut SonicLinuxApp| {
                            let n = app.inbox.bulk_snooze(SnoozePreset::OneHour, Utc::now());
                            app.last_notice = Some(format!("Snoozed {n} thread(s) for 1h."));
                        },
                    ))
                    .child(ghost_button(
                        t,
                        "bulk-read",
                        "Read",
                        Tone::Neutral,
                        |app: &mut SonicLinuxApp| {
                            let n = app.inbox.bulk_mark_read();
                            app.last_notice = Some(format!("Marked {n} thread(s) read."));
                        },
                    )),
            );
        search_section = search_section.child(bulk_bar);
    }

    // T3 Code Sidebar-V2 Buckets: Pinned -> Active -> Snoozed -> Settled
    let (pinned_threads, active_threads, snoozed_threads, settled_threads) =
        s.inbox.visible_buckets();
    let mut feed = col().w_full().px(8.0).py(6.0).gap(6.0);

    if !pinned_threads.is_empty() {
        feed = feed.child(
            row()
                .w_full()
                .px(4.0)
                .justify_between()
                .center_y()
                .child(text("PINNED").font(t.mono_xs_bold()).color(t.text_muted))
                .child(
                    text(pinned_threads.len().to_string())
                        .font(t.mono_xs())
                        .color(t.text_muted),
                ),
        );
        for thr in pinned_threads {
            let selected = thr.id == s.inbox.selected_id;
            feed = feed.child(render_active_card(s, t, thr, selected));
        }
    }

    if !active_threads.is_empty() {
        feed = feed.child(
            row()
                .w_full()
                .px(4.0)
                .justify_between()
                .center_y()
                .child(
                    text("ACTIVE INBOX")
                        .font(t.mono_xs_bold())
                        .color(t.text_muted),
                )
                .child(
                    text(active_threads.len().to_string())
                        .font(t.mono_xs())
                        .color(t.text_muted),
                ),
        );
        for thr in active_threads {
            let selected = thr.id == s.inbox.selected_id;
            feed = feed.child(render_active_card(s, t, thr, selected));
        }
    } else if s.inbox.filter != InboxFilter::Settled && s.inbox.filter != InboxFilter::Snoozed {
        feed = feed.child(
            col()
                .w_full()
                .padding(12.0)
                .gap(3.0)
                .radius(t.radius_md)
                .fill(t.card)
                .border(t.hairline_width, t.hairline)
                .child(text("Inbox zero").font(t.text_xs_bold()).color(t.text))
                .child(
                    text("No active threads match this filter. Press N to start a local session.")
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .wrap(),
                ),
        );
    }

    // Collapsible Snoozed section
    if !snoozed_threads.is_empty() {
        let snoozed_count = snoozed_threads.len();
        let chevron = if s.inbox.snoozed_expanded || s.inbox.filter == InboxFilter::Snoozed {
            "▾"
        } else {
            "▸"
        };
        let snoozed_toggle = row()
            .key("inbox-snoozed-toggle")
            .role("button")
            .label("Toggle snoozed threads")
            .focusable(true)
            .w_full()
            .px(6.0)
            .py(5.0)
            .justify_between()
            .center_y()
            .radius(t.radius_sm)
            .hover(t.hover)
            .on_press(|app: &mut SonicLinuxApp| {
                app.inbox.snoozed_expanded = !app.inbox.snoozed_expanded;
            })
            .child(
                row()
                    .gap(5.0)
                    .center_y()
                    .child(text(chevron).font(t.text_xs()).color(t.text_muted))
                    .child(text("Snoozed").font(t.text_xs_bold()).color(t.text_muted)),
            )
            .child(micro_badge(t, snoozed_count.to_string(), Tone::Info));

        feed = feed.child(snoozed_toggle);

        if s.inbox.snoozed_expanded || s.inbox.filter == InboxFilter::Snoozed {
            for thr in snoozed_threads {
                let selected = thr.id == s.inbox.selected_id;
                feed = feed.child(render_snoozed_row(t, thr, selected));
            }
        }
    }

    // Collapsible Settled section (T3 Code reversible archive)
    if !settled_threads.is_empty() {
        let settled_count = settled_threads.len();
        let chevron = if s.inbox.settled_expanded || s.inbox.filter == InboxFilter::Settled {
            "▾"
        } else {
            "▸"
        };
        let settled_toggle = row()
            .key("inbox-settled-toggle")
            .role("button")
            .label("Toggle settled threads")
            .focusable(true)
            .w_full()
            .px(6.0)
            .py(5.0)
            .justify_between()
            .center_y()
            .radius(t.radius_sm)
            .hover(t.hover)
            .on_press(|app: &mut SonicLinuxApp| {
                app.inbox.settled_expanded = !app.inbox.settled_expanded;
            })
            .child(
                row()
                    .gap(5.0)
                    .center_y()
                    .child(text(chevron).font(t.text_xs()).color(t.text_muted))
                    .child(
                        text(s.locale.label_settled())
                            .font(t.text_xs_bold())
                            .color(t.text_muted),
                    ),
            )
            .child(micro_badge(t, settled_count.to_string(), Tone::Neutral));

        feed = feed.child(settled_toggle);

        if s.inbox.settled_expanded || s.inbox.filter == InboxFilter::Settled {
            for thr in settled_threads {
                let selected = thr.id == s.inbox.selected_id;
                feed = feed.child(render_settled_row(t, thr, selected));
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

    // Compact bottom harness view navigation bar
    let bottom_nav = render_bottom_nav(s, t);

    col()
        .key("sonic-left-sidebar")
        .w(306.0)
        .h_full()
        .min_h(0.0)
        .fill(t.sidebar)
        .child(top_header)
        .child(hairline_h(t))
        .child(search_section)
        .child(hairline_h(t))
        .child(scroll_feed)
        .child(hairline_h(t))
        .child(bottom_nav)
}

fn render_active_card(s: &SonicLinuxApp, t: &SonicTokens, thr: &InboxThread, selected: bool) -> El {
    let tid = thr.id.clone();
    let tid_star = thr.id.clone();
    let tid_settle = thr.id.clone();
    let tid_pin = thr.id.clone();
    let tid_unread = thr.id.clone();
    let tid_bulk = thr.id.clone();
    let age = thr.age_label(s.inbox.now);

    let status_indicator = if thr.status == ThreadStatus::Running {
        text(s.spinner_glyph())
            .font(t.mono_xs_bold())
            .color(t.accent)
            .nowrap()
    } else {
        status_dot(t, thr.status.tone(), 7.0)
    };

    let mut left_meta = row().gap(5.0).center_y();
    if s.inbox.bulk_mode {
        left_meta = left_meta.child(ghost_button(
            t,
            format!("bulk-chk-{tid_bulk}"),
            if thr.bulk_selected { "☑" } else { "☐" },
            if thr.bulk_selected {
                Tone::Accent
            } else {
                Tone::Neutral
            },
            move |app: &mut SonicLinuxApp| app.inbox.bulk_toggle(&tid_bulk),
        ));
    }
    if thr.unread {
        left_meta = left_meta.child(status_dot(t, Tone::Accent, 5.0));
    }
    left_meta = left_meta.child(status_indicator).child(
        text(format!("{} · {age}", thr.project))
            .font(t.mono_xs())
            .color(t.text_muted)
            .nowrap(),
    );

    let top_meta = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(4.0)
        .child(left_meta)
        .child(
            row()
                .gap(4.0)
                .center_y()
                .child(micro_badge(t, thr.status.label(), thr.status.tone()))
                .child(ghost_button(
                    t,
                    format!("star-{tid_star}"),
                    if thr.starred { "★" } else { "☆" },
                    if thr.starred {
                        Tone::Warning
                    } else {
                        Tone::Neutral
                    },
                    move |app: &mut SonicLinuxApp| {
                        app.inbox.toggle_star(&tid_star);
                    },
                )),
        );

    let mut badges_row = row()
        .w_full()
        .gap(4.0)
        .flex_wrap()
        .center_y()
        .child(micro_badge(
            t,
            thr.model.split(' ').next().unwrap_or(&thr.model),
            Tone::Neutral,
        ))
        .child(micro_badge(
            t,
            thr.sandbox.short_badge(),
            thr.sandbox.tone(),
        ));

    if let Some(pr_lbl) = thr.pr.label() {
        badges_row = badges_row.child(micro_badge(t, pr_lbl, thr.pr.tone()));
    }

    let rail_color = if selected {
        t.accent
    } else if thr.status == ThreadStatus::NeedsMe {
        t.warning
    } else if thr.status == ThreadStatus::Failed {
        t.danger
    } else {
        t.hairline
    };

    let mut inner = col()
        .grow(1.0)
        .min_w(0.0)
        .padding(8.0)
        .gap(4.0)
        .child(top_meta)
        .child(
            text(thr.title.clone())
                .font(if thr.unread || selected {
                    t.text_xs_bold()
                } else {
                    t.text_xs()
                })
                .color(t.text)
                .wrap(),
        )
        .child(
            text(thr.preview_snippet.clone())
                .font(t.text_xs())
                .color(t.text_muted)
                .truncate(),
        )
        .child(badges_row)
        .child(
            text(thr.token_cost_label())
                .font(t.mono_xs())
                .color(t.text_muted)
                .nowrap(),
        )
        .child(progress_meter(t, thr.token_ratio(), thr.status.tone()))
        .child(
            text(format!("→ {}", thr.next_action))
                .font(t.text_xs())
                .color(t.accent)
                .truncate(),
        );

    // Quick triage row on the selected active card (T3 Code Settle / Snooze / Pin / Unread / Fork)
    if selected {
        let mut quick_actions = row().w_full().gap(4.0).flex_wrap().center_y();
        for preset in SnoozePreset::ALL {
            quick_actions = quick_actions.child(ghost_button(
                t,
                format!("snooze-{}-{}", thr.id, preset.label()),
                format!("zz {}", preset.label()),
                Tone::Info,
                move |app: &mut SonicLinuxApp| app.snooze_selected(preset),
            ));
        }
        quick_actions = quick_actions
            .child(ghost_button(
                t,
                format!("settle-{tid_settle}"),
                "Settle (S)",
                Tone::Accent,
                move |app: &mut SonicLinuxApp| {
                    app.inbox.settle_thread(&tid_settle, Utc::now());
                },
            ))
            .child(ghost_button(
                t,
                format!("pin-{tid_pin}"),
                if thr.pinned { "Unpin" } else { "Pin" },
                Tone::Neutral,
                move |app: &mut SonicLinuxApp| {
                    app.inbox.toggle_pin(&tid_pin);
                },
            ))
            .child(ghost_button(
                t,
                format!("unread-{tid_unread}"),
                if thr.unread { "Read" } else { "Unread" },
                Tone::Neutral,
                move |app: &mut SonicLinuxApp| {
                    app.inbox.toggle_unread(&tid_unread);
                },
            ))
            .child(ghost_button(
                t,
                format!("fork-{}", thr.id),
                "Fork",
                Tone::Neutral,
                |app: &mut SonicLinuxApp| app.fork_selected(),
            ));
        inner = inner.child(hairline_h(t)).child(quick_actions);
    }

    row()
        .key(format!("inbox-card-{tid}"))
        .role("button")
        .label(thr.title.clone())
        .focusable(true)
        .w_full()
        .radius(t.radius_md)
        .fill(if selected { t.hover } else { t.card })
        .border(
            t.hairline_width,
            if selected {
                t.accent.alpha(0.55)
            } else {
                t.hairline
            },
        )
        .hover(t.hover)
        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid))
        .child(el().w(2.5).h_full().fill(rail_color))
        .child(inner)
}

fn render_snoozed_row(t: &SonicTokens, thr: &InboxThread, selected: bool) -> El {
    let tid = thr.id.clone();
    let tid_wake = thr.id.clone();
    let wake_label = thr
        .snoozed_until
        .map(|w| format!("wakes {}", w.format("%a %H:%M")))
        .unwrap_or_else(|| "snoozed".to_owned());

    col()
        .key(format!("snoozed-card-{tid}"))
        .role("button")
        .label(thr.title.clone())
        .focusable(true)
        .w_full()
        .px(8.0)
        .py(6.0)
        .gap(3.0)
        .radius(t.radius_sm)
        .fill(if selected { t.hover } else { t.code_bg })
        .border(t.hairline_width, t.hairline)
        .hover(t.hover)
        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid))
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(4.0)
                .child(
                    text(thr.title.clone())
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .truncate(),
                )
                .child(ghost_button(
                    t,
                    format!("wake-{tid_wake}"),
                    "Wake",
                    Tone::Info,
                    move |app: &mut SonicLinuxApp| {
                        app.inbox.wake_thread(&tid_wake, Utc::now());
                    },
                )),
        )
        .child(
            text(format!("{} · {wake_label}", thr.project))
                .font(t.mono_xs())
                .color(t.text_muted.alpha(0.8)),
        )
}

fn render_settled_row(t: &SonicTokens, thr: &InboxThread, selected: bool) -> El {
    let tid = thr.id.clone();
    let tid_unsettle = thr.id.clone();
    let reason = thr.settled_reason.map(|r| r.label()).unwrap_or("settled");

    col()
        .key(format!("settled-card-{tid}"))
        .role("button")
        .label(thr.title.clone())
        .focusable(true)
        .w_full()
        .px(8.0)
        .py(6.0)
        .gap(3.0)
        .radius(t.radius_sm)
        .fill(if selected { t.hover } else { t.code_bg })
        .border(t.hairline_width, t.hairline)
        .hover(t.hover)
        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid))
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(4.0)
                .child(
                    text(thr.title.clone())
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .truncate(),
                )
                .child(ghost_button(
                    t,
                    format!("unsettle-{tid_unsettle}"),
                    "Unsettle",
                    Tone::Accent,
                    move |app: &mut SonicLinuxApp| {
                        app.inbox.unsettle_thread(&tid_unsettle, Utc::now());
                    },
                )),
        )
        .child(
            row().w_full().justify_between().center_y().child(
                text(format!("{} · {reason}", thr.project))
                    .font(t.mono_xs())
                    .color(t.text_muted.alpha(0.8)),
            ),
        )
}

fn render_bottom_nav(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let views = CenterView::ALL;
    let mut row1 = row().w_full().gap(4.0).center_y();
    let mut row2 = row().w_full().gap(4.0).center_y();
    for (idx, view) in views.into_iter().enumerate() {
        let active = s.center_view == view;
        let btn = pill_button(
            t,
            format!("nav-{}", view.slug()),
            view.short_label(),
            active,
            false,
            move |app: &mut SonicLinuxApp| app.set_center_view(view),
        );
        if idx < 4 {
            row1 = row1.child(btn);
        } else {
            row2 = row2.child(btn);
        }
    }

    col()
        .key("sidebar-bottom-nav")
        .w_full()
        .px(8.0)
        .py(6.0)
        .gap(4.0)
        .fill(t.sidebar)
        .child(row1)
        .child(row2)
}
