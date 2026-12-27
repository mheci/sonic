//! Exact 3-pane `opencode-desktop` spatial shell for `sonic-desktop` (Rune):
//! 1. Left Rail / Inbox Sidebar V2 (`sidebar.rs`)
//! 2. Center Session Timeline & Docked Composer or Harness View (`session.rs`, `panels.rs`)
//! 3. Toggleable Right Context Drawer (`drawer.rs`)
//!
//! Plus inline `Ctrl+K` Command Palette & Effective-Capabilities Popover.

pub mod drawer;
pub mod panels;
pub mod session;
pub mod sidebar;

use rune::{Cx, El, ScrollSpec, col, edit_access, row, text, text_input};

use crate::state::{CenterView, SonicLinuxApp};
use crate::theme::{
    Tone, ghost_button, hairline_h, hairline_v, micro_badge, pill_button, status_dot, surface_card,
};

/// Root Rune view function rendering the complete 3-pane `opencode-desktop` shell.
pub fn workbench_view(s: &SonicLinuxApp, _cx: &mut Cx<SonicLinuxApp>) -> El {
    let t = &s.tokens;
    let is_rtl = s.locale.is_rtl();

    let left_rail = if s.sidebar_open {
        Some(sidebar::render_left_rail(s, t))
    } else {
        None
    };
    let center_pane = render_center_pane(s, t);
    let right_drawer = if s.drawer_open {
        Some(drawer::render_right_drawer(s, t))
    } else {
        None
    };

    let mut panes = row().key("sonic-panes").w_full().grow(1.0).min_h(0.0);

    if is_rtl {
        if let Some(dr) = right_drawer {
            panes = panes.child(dr).child(hairline_v(t));
        }
        panes = panes.child(center_pane);
        if let Some(lr) = left_rail {
            panes = panes.child(hairline_v(t)).child(lr);
        }
    } else {
        if let Some(lr) = left_rail {
            panes = panes.child(lr).child(hairline_v(t));
        }
        panes = panes.child(center_pane);
        if let Some(dr) = right_drawer {
            panes = panes.child(hairline_v(t)).child(dr);
        }
    }

    let mut root = col()
        .key("sonic-desktop-root")
        .w_full()
        .h_full()
        .fill(t.canvas)
        .child(panes);

    if s.palette_open {
        root = root.child(render_command_palette_bar(s, t));
    }

    root
}

fn render_center_pane(s: &SonicLinuxApp, t: &crate::theme::SonicTokens) -> El {
    let header = render_slim_header(s, t);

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
        .fill(t.canvas)
        .child(header)
        .child(hairline_h(t));

    if s.capabilities_popover_open {
        center = center
            .child(render_capabilities_popover(s, t))
            .child(hairline_h(t));
    }

    center.child(main_body)
}

fn render_slim_header(s: &SonicLinuxApp, t: &crate::theme::SonicTokens) -> El {
    let title_str = match s.center_view {
        CenterView::Session => s
            .inbox
            .selected()
            .map(|thr| thr.title.clone())
            .unwrap_or_else(|| "Sonic Session".to_owned()),
        other => other.title().to_owned(),
    };
    let branch = s
        .inbox
        .selected()
        .map(|thr| thr.branch.clone())
        .unwrap_or_else(|| "main".to_owned());
    let profile = s.active_sandbox_profile();
    let local_online = s.runtime.agentd_online || s.runtime.server_online;

    let sidebar_btn = ghost_button(
        t,
        "hdr-toggle-sidebar",
        if s.sidebar_open { "◧" } else { "☰" },
        Tone::Neutral,
        |app: &mut SonicLinuxApp| app.toggle_sidebar(),
    );

    let left_meta = row()
        .gap(8.0)
        .center_y()
        .grow(1.0)
        .min_w(0.0)
        .child(sidebar_btn)
        .child(
            row()
                .gap(5.0)
                .center_y()
                .child(status_dot(t, Tone::Accent, 7.0))
                .child(
                    text("SONIC")
                        .font(t.mono_xs_bold())
                        .color(t.accent)
                        .nowrap(),
                ),
        )
        .child(
            text(title_str)
                .font(t.text_xs_bold())
                .color(t.text)
                .truncate(),
        )
        .child(micro_badge(t, format!("wt:{branch}"), Tone::Neutral));

    let cap_btn = pill_button(
        t,
        "hdr-capabilities-pill",
        format!("Box: {}", profile.label()),
        s.capabilities_popover_open,
        false,
        |app: &mut SonicLinuxApp| {
            app.capabilities_popover_open = !app.capabilities_popover_open;
        },
    );

    let speed_btn = pill_button(
        t,
        "hdr-speed-toggle",
        if s.speed_mode { "⚡ Speed" } else { "Speed" },
        s.speed_mode,
        false,
        |app: &mut SonicLinuxApp| app.toggle_speed_mode(),
    );

    let local_pill = row()
        .key("hdr-local-only-pill")
        .w_fit()
        .px(7.0)
        .py(3.0)
        .gap(5.0)
        .radius(t.radius_sm)
        .fill(t.card)
        .border(t.hairline_width, t.hairline)
        .center_y()
        .child(status_dot(
            t,
            if local_online {
                Tone::Success
            } else {
                Tone::Accent
            },
            6.0,
        ))
        .child(text("Local").font(t.mono_xs()).color(t.text_muted).nowrap());

    let locale_btn = ghost_button(
        t,
        "hdr-locale-toggle",
        s.locale.code(),
        Tone::Neutral,
        |app: &mut SonicLinuxApp| app.toggle_locale(),
    );

    let theme_btn = ghost_button(
        t,
        "hdr-theme-toggle",
        s.theme_mode.label(),
        Tone::Neutral,
        |app: &mut SonicLinuxApp| app.cycle_theme(),
    );

    let drawer_btn = pill_button(
        t,
        "hdr-toggle-drawer",
        if s.drawer_open {
            "◨ Pane"
        } else {
            "◨ Show"
        },
        s.drawer_open,
        false,
        |app: &mut SonicLinuxApp| app.toggle_drawer(),
    );

    let right_controls = row()
        .gap(6.0)
        .center_y()
        .child(cap_btn)
        .child(speed_btn)
        .child(local_pill)
        .child(theme_btn)
        .child(locale_btn)
        .child(drawer_btn);

    row()
        .key("sonic-top-header")
        .w_full()
        .h(42.0)
        .px(12.0)
        .gap(10.0)
        .justify_between()
        .center_y()
        .fill(t.sidebar)
        .child(left_meta)
        .child(right_controls)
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
                    text("Effective Session Sandbox Capabilities")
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
            text(format!("Cgroups v2: {}", caps.cgroups_v2))
                .font(t.mono_xs())
                .color(t.text_muted)
                .wrap(),
        )
        .child(
            text(format!("Network:    {}", caps.network))
                .font(t.mono_xs())
                .color(t.accent)
                .wrap(),
        )
        .child(
            text(format!("bwrap:      {}", caps.bwrap_cmd))
                .font(t.mono_xs())
                .color(t.text_muted)
                .wrap(),
        );

    col().w_full().px(12.0).py(8.0).fill(t.sidebar).child(body)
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
                .py(5.0)
                .justify_between()
                .center_y()
                .radius(t.radius_sm)
                .fill(t.card)
                .hover(t.hover)
                .on_press(move |app: &mut SonicLinuxApp| app.execute_palette_item(&item_id))
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .grow(1.0)
                        .min_w(0.0)
                        .child(micro_badge(t, &item.category, Tone::Accent))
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
        .padding(10.0)
        .gap(6.0)
        .fill(t.sidebar)
        .border(t.hairline_width, t.accent.alpha(0.55))
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(
                    text("Command Palette (Ctrl+K) · Local-Only")
                        .font(t.text_xs_bold())
                        .color(t.accent),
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
                .px(8.0)
                .py(6.0)
                .radius(t.radius_md)
                .fill(t.card)
                .border(t.hairline_width, t.hairline)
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
