//! Left Rail — Inbox Sidebar V2 (`opencode-desktop` aesthetic):
//! - Compact project/workspace switcher + `+ New Session`
//! - `Ctrl+K` fuzzy search pill + inline filter bar
//! - Filter strip (`All`, `Active`, `Needs me`, `Failed`, `Settled`, `Starred`)
//! - Flat active session cards (project, age, title, status badge, model + sandbox micro-badges,
//!   PR chip, token/cost meter, AI next-action pill, snooze/settle/star actions)
//! - Collapsible compact `Settled` section with reversible `Unsettle` (`U`)
//! - Compact bottom Sonic harness nav bar (`Chat`, `Skills`, `Swarm`, `LSP`, `Box`, `PTY`, `Diff`, `Set`)

use chrono::Utc;
use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};

use crate::inbox::{InboxFilter, InboxThread, SnoozePreset};
use crate::state::{CenterView, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, ghost_button, hairline_h, micro_badge, pill_button, progress_meter,
    status_dot,
};

#[must_use]
pub fn render_left_rail(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let top_header = row()
        .key("sidebar-project-header")
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(6.0)
        .justify_between()
        .center_y()
        .child(
            row()
                .key("sidebar-project-switcher")
                .role("button")
                .label("Switch project")
                .focusable(true)
                .gap(6.0)
                .px(6.0)
                .py(4.0)
                .radius(t.radius_sm)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.inbox.cycle_project())
                .child(status_dot(t, Tone::Accent, 7.0))
                .child(
                    text(s.inbox.active_project.clone())
                        .font(t.text_sm_bold())
                        .color(t.text)
                        .nowrap(),
                )
                .child(text("▾").font(t.text_xs()).color(t.text_muted)),
        )
        .child(pill_button(
            t,
            "sidebar-new-session",
            s.locale.label_new_session(),
            false,
            true,
            |app: &mut SonicLinuxApp| app.new_session(),
        ));

    // Ctrl+K fuzzy search trigger pill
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

    let mut search_section = col().w_full().px(10.0).py(6.0).gap(6.0).child(search_pill);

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

    // Filter pills strip: All / Active / Needs me / Failed / Settled / Starred
    let mut filter_row = row().w_full().gap(4.0).flex_wrap().center_y();
    for f in InboxFilter::ALL {
        let active = s.inbox.filter == f;
        filter_row = filter_row.child(pill_button(
            t,
            format!("inbox-filter-{}", f.label()),
            f.label(),
            active,
            false,
            move |app: &mut SonicLinuxApp| app.set_inbox_filter(f),
        ));
    }
    search_section = search_section.child(filter_row);

    // Flat active cards + collapsible Settled section
    let (active_threads, settled_threads) = s.inbox.visible_split();
    let mut feed = col().w_full().px(8.0).py(6.0).gap(6.0);

    if active_threads.is_empty() && s.inbox.filter != InboxFilter::Settled {
        feed = feed.child(
            col()
                .w_full()
                .padding(12.0)
                .radius(t.radius_md)
                .fill(t.card)
                .border(t.hairline_width, t.hairline)
                .child(
                    text("No active threads match this filter.")
                        .font(t.text_xs())
                        .color(t.text_muted),
                ),
        );
    }

    for thr in active_threads {
        let selected = thr.id == s.inbox.selected_id;
        feed = feed.child(render_active_card(s, t, thr, selected));
    }

    // Collapsible Settled section
    if !settled_threads.is_empty() {
        let settled_count = settled_threads.len();
        let chevron = if s.inbox.settled_expanded {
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
        .w(292.0)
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
    let age = thr.age_label(s.inbox.now);

    let top_meta = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(4.0)
        .child(
            row()
                .gap(5.0)
                .center_y()
                .child(status_dot(t, thr.status.tone(), 7.0))
                .child(
                    text(format!("{} · {age}", thr.project))
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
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

    let mut card_col = col()
        .key(format!("inbox-card-{tid}"))
        .role("button")
        .label(thr.title.clone())
        .focusable(true)
        .w_full()
        .padding(8.0)
        .gap(5.0)
        .radius(t.radius_md)
        .fill(if selected { t.hover } else { t.card })
        .border(
            t.hairline_width,
            if selected {
                t.accent.alpha(0.65)
            } else {
                t.hairline
            },
        )
        .hover(t.hover)
        .on_press(move |app: &mut SonicLinuxApp| app.select_thread(&tid))
        .child(top_meta)
        .child(
            text(thr.title.clone())
                .font(t.text_xs_bold())
                .color(t.text)
                .wrap(),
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
            row().w_full().justify_between().center_y().child(
                text(format!("→ {}", thr.next_action))
                    .font(t.text_xs())
                    .color(t.accent)
                    .truncate(),
            ),
        );

    // Quick snooze presets + manual settle row on the selected active card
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
        quick_actions = quick_actions.child(ghost_button(
            t,
            format!("settle-{tid_settle}"),
            "Settle (S)",
            Tone::Neutral,
            move |app: &mut SonicLinuxApp| {
                app.inbox.settle_thread(&tid_settle, Utc::now());
            },
        ));
        card_col = card_col.child(hairline_h(t)).child(quick_actions);
    }

    card_col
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
    let mut nav = row()
        .key("sidebar-bottom-nav")
        .w_full()
        .px(6.0)
        .py(6.0)
        .gap(3.0)
        .flex_wrap()
        .center_y()
        .fill(t.sidebar);

    for view in CenterView::ALL {
        let active = s.center_view == view;
        nav = nav.child(pill_button(
            t,
            format!("nav-{}", view.slug()),
            view.short_label(),
            active,
            false,
            move |app: &mut SonicLinuxApp| app.set_center_view(view),
        ));
    }

    nav
}
