//! Minimalist `opencode-desktop` spatial shell for `sonic-desktop` (Rune):
//! - Deep near-black outer rail (`#090A0D`) hosting the quiet T3 Code Inbox Sidebar V2
//! - Single rounded inset canvas card (`#111317`, 12px radius) for the calm Home landing,
//!   active session timeline, or harness views
//! - Toggleable Right Context Drawer (closed by default, opens cleanly on demand)
//! - Inline `Ctrl+K` Command Palette & Effective-Capabilities Popover

pub mod drawer;
pub mod panels;
pub mod session;
pub mod sidebar;

use rune::{Color, Cx, El, ScrollSpec, col, edit_access, row, text, text_input};

use crate::inbox::SnoozePreset;
use crate::state::{CenterView, SonicLinuxApp};
use crate::theme::{
    Tone, ghost_button, hairline_h, micro_badge, pill_button, status_dot, surface_card,
};

/// Root Rune view rendering the serene `opencode-desktop` rounded-canvas shell.
pub fn workbench_view(s: &SonicLinuxApp, _cx: &mut Cx<SonicLinuxApp>) -> El {
    let t = &s.tokens;
    let is_rtl = s.locale.is_rtl();

    let left_rail = if s.sidebar_open {
        Some(sidebar::render_left_rail(s, t))
    } else {
        None
    };
    let center_card = render_center_card(s, t);
    let right_drawer = if s.drawer_open {
        Some(drawer::render_right_drawer(s, t))
    } else {
        None
    };

    let mut panes = row()
        .key("sonic-panes")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(8.0)
        .gap(8.0);

    if is_rtl {
        if let Some(dr) = right_drawer {
            panes = panes.child(dr);
        }
        panes = panes.child(center_card);
        if let Some(lr) = left_rail {
            panes = panes.child(lr);
        }
    } else {
        if let Some(lr) = left_rail {
            panes = panes.child(lr);
        }
        panes = panes.child(center_card);
        if let Some(dr) = right_drawer {
            panes = panes.child(dr);
        }
    }

    let mut root = col()
        .key("sonic-desktop-root")
        .w_full()
        .h_full()
        .fill(t.frame)
        .child(panes);

    if s.palette_open {
        root = root.child(render_command_palette_bar(s, t));
    }

    root
}

fn render_center_card(s: &SonicLinuxApp, t: &crate::theme::SonicTokens) -> El {
    let header = render_quiet_header(s, t);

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

    let mut center = col()
        .key("sonic-center-pane")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .radius(12.0)
        .fill(t.panel)
        .border(t.hairline_width, t.border_subtle)
        .child(header);

    if !(s.center_view == CenterView::Session && s.home_landing) {
        center = center.child(hairline_h(t));
    }

    if s.capabilities_popover_open {
        center = center
            .child(render_capabilities_popover(s, t))
            .child(hairline_h(t));
    }

    center.child(main_body)
}

fn render_quiet_header(s: &SonicLinuxApp, t: &crate::theme::SonicTokens) -> El {
    let is_home = s.center_view == CenterView::Session && s.home_landing;
    let profile = s.active_sandbox_profile();

    let mut left = row().gap(8.0).center_y().grow(1.0).min_w(0.0);

    if !s.sidebar_open {
        left = left.child(ghost_button(
            t,
            "hdr-toggle-sidebar",
            "◧",
            Tone::Neutral,
            |app: &mut SonicLinuxApp| app.toggle_sidebar(),
        ));
    }

    if !is_home {
        let title_str = match s.center_view {
            CenterView::Session => s
                .inbox
                .selected()
                .map(|thr| thr.title.clone())
                .unwrap_or_else(|| "New session".to_owned()),
            other => other.title().to_owned(),
        };
        left = left.child(
            text(title_str)
                .font(t.text_sm_bold())
                .color(t.text)
                .truncate(),
        );
        if s.center_view == CenterView::Session
            && let Some(thr) = s.inbox.selected()
        {
            left = left.child(
                text(format!("· {}", thr.branch))
                    .font(t.mono_xs())
                    .color(t.text_muted.alpha(0.75))
                    .nowrap(),
            );
        }
    }

    let mut right = row().gap(4.0).center_y();

    // Active thread triage actions only appear when inspecting an active session (never on calm Home)
    if !is_home
        && s.center_view == CenterView::Session
        && let Some(thr) = s.inbox.selected()
    {
        let tid = thr.id.clone();
        let is_settled = thr.is_settled();
        right = right
            .child(ghost_button(
                t,
                "hdr-snooze-1h",
                "Snooze",
                Tone::Neutral,
                |app: &mut SonicLinuxApp| app.snooze_selected(SnoozePreset::OneHour),
            ))
            .child(ghost_button(
                t,
                "hdr-settle-toggle",
                if is_settled { "Unsettle" } else { "Settle" },
                Tone::Neutral,
                move |app: &mut SonicLinuxApp| {
                    let now = chrono::Utc::now();
                    if is_settled {
                        app.inbox.unsettle_thread(&tid, now);
                    } else {
                        app.inbox.settle_thread(&tid, now);
                    }
                },
            ));
    }

    // Whisper-quiet sandbox capability trigger + inspector drawer toggle
    let cap_btn = row()
        .key("hdr-capabilities-pill")
        .role("button")
        .label("Effective sandbox capabilities")
        .focusable(true)
        .px(7.0)
        .py(4.0)
        .gap(5.0)
        .radius(t.radius_sm)
        .fill(if s.capabilities_popover_open {
            t.hover
        } else {
            Color::TRANSPARENT
        })
        .hover(t.hover)
        .center_y()
        .on_press(|app: &mut SonicLinuxApp| {
            app.capabilities_popover_open = !app.capabilities_popover_open;
        })
        .child(status_dot(
            t,
            if s.runtime.agentd_online || s.runtime.server_online {
                Tone::Success
            } else {
                Tone::Neutral
            },
            5.0,
        ))
        .child(
            text(profile.label())
                .font(t.text_xs())
                .color(t.text_muted)
                .nowrap(),
        );

    let drawer_btn = row()
        .key("hdr-toggle-drawer")
        .role("button")
        .label("Toggle inspector pane")
        .focusable(true)
        .px(7.0)
        .py(4.0)
        .radius(t.radius_sm)
        .fill(if s.drawer_open {
            t.hover
        } else {
            Color::TRANSPARENT
        })
        .hover(t.hover)
        .center_y()
        .on_press(|app: &mut SonicLinuxApp| app.toggle_drawer())
        .child(
            text("◨")
                .font(t.text_sm())
                .color(if s.drawer_open { t.text } else { t.text_muted })
                .nowrap(),
        );

    right = right.child(cap_btn).child(drawer_btn);

    row()
        .key("sonic-top-header")
        .w_full()
        .h(38.0)
        .px(14.0)
        .gap(8.0)
        .justify_between()
        .center_y()
        .child(left)
        .child(right)
}

fn render_capabilities_popover(s: &SonicLinuxApp, t: &crate::theme::SonicTokens) -> El {
    let caps = s.active_capabilities();

    let mut preset_row = row().gap(6.0).center_y();
    for prof in crate::inbox::SandboxProfile::ALL {
        preset_row = preset_row.child(pill_button(
            t,
            format!("cap-prof-{}", prof.label()),
            prof.label(),
            prof == caps.profile,
            false,
            move |app: &mut SonicLinuxApp| app.set_sandbox_profile(prof),
        ));
    }

    let body = surface_card(t)
        .key("effective-capabilities-popover")
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text("Session Sandbox & Local Runtime (127.0.0.1)")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(ghost_button(
                    t,
                    "cap-close-btn",
                    "Close",
                    Tone::Neutral,
                    |app: &mut SonicLinuxApp| app.capabilities_popover_open = false,
                )),
        )
        .child(preset_row)
        .child(
            text(format!("Namespaces: {}", caps.namespaces))
                .font(t.mono_xs())
                .color(t.text)
                .wrap(),
        )
        .child(
            text(format!("Seccomp:    {}", caps.seccomp))
                .font(t.mono_xs())
                .color(t.text_muted)
                .wrap(),
        )
        .child(
            text(format!("Network:    {}", caps.network))
                .font(t.mono_xs())
                .color(t.text_muted)
                .wrap(),
        );

    col().w_full().px(14.0).py(10.0).child(body)
}

fn render_command_palette_bar(s: &SonicLinuxApp, t: &crate::theme::SonicTokens) -> El {
    let items = s.inbox.palette_items(&s.palette_input.text);
    let mut list = col().w_full().gap(4.0);
    for item in items.iter().take(7) {
        let item_id = item.id.clone();
        list = list.child(
            row()
                .key(format!("pal-item-{item_id}"))
                .role("button")
                .label(item.title.clone())
                .focusable(true)
                .w_full()
                .px(8.0)
                .py(6.0)
                .justify_between()
                .center_y()
                .radius(t.radius_sm)
                .fill(t.composer_bg)
                .hover(t.hover)
                .on_press(move |app: &mut SonicLinuxApp| app.execute_palette_item(&item_id))
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .grow(1.0)
                        .min_w(0.0)
                        .child(micro_badge(t, &item.category, Tone::Neutral))
                        .child(
                            text(item.title.clone())
                                .font(t.text_xs_bold())
                                .color(t.text)
                                .truncate(),
                        ),
                )
                .child(
                    text(item.subtitle.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        );
    }

    col()
        .key("sonic-command-palette")
        .w_full()
        .padding(12.0)
        .gap(8.0)
        .fill(t.panel)
        .border(t.hairline_width, t.border_subtle)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(
                    text("Command Palette (Ctrl+K)")
                        .font(t.text_xs_bold())
                        .color(t.text),
                )
                .child(ghost_button(
                    t,
                    "pal-close",
                    "Esc",
                    Tone::Neutral,
                    |app: &mut SonicLinuxApp| app.palette_open = false,
                )),
        )
        .child(
            text_input(&s.palette_input, t.text_sm())
                .key("palette-search-input")
                .label("Command palette filter")
                .w_full()
                .px(10.0)
                .py(7.0)
                .radius(t.radius_md)
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_subtle)
                .color(t.text)
                .placeholder(
                    "Jump to session, switch view, or run local action...",
                    t.text_muted,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.palette_input
                })),
        )
        .child(
            col()
                .w_full()
                .max_h(190.0)
                .scroll(ScrollSpec::default())
                .child(list),
        )
}
