//! Toggleable Right Context Drawer (`opencode-desktop` 3rd pane) with clean segmented tabs:
//! `Diff`, `PTY`, `Swarm`, `Diag`, `Skills`, `Sandbox`.

use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};
use sonic_agent::DiffLineKind;

use crate::state::{DrawerTab, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, hairline_h, kv_pair, micro_badge, pill_button, progress_meter, status_dot,
    surface_card,
};

#[must_use]
pub fn render_right_drawer(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut tabs = row()
        .key("drawer-tab-bar")
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(4.0)
        .flex_wrap()
        .center_y();

    for tab in DrawerTab::ALL {
        let active = s.drawer_tab == tab;
        tabs = tabs.child(pill_button(
            t,
            format!("drawer-tab-{}", tab.slug()),
            tab.label(),
            active,
            false,
            move |app: &mut SonicLinuxApp| app.open_drawer_tab(tab),
        ));
    }

    let body = match s.drawer_tab {
        DrawerTab::Diff => render_drawer_diff(s, t),
        DrawerTab::Terminal => render_drawer_terminal(s, t),
        DrawerTab::Swarm => render_drawer_swarm(s, t),
        DrawerTab::Diagnostics => render_drawer_diagnostics(s, t),
        DrawerTab::Skills => render_drawer_skills(s, t),
        DrawerTab::Sandbox => render_drawer_sandbox(s, t),
    };

    col()
        .key("sonic-right-drawer")
        .w(340.0)
        .h_full()
        .min_h(0.0)
        .radius(12.0)
        .fill(t.panel)
        .border(t.hairline_width, t.border_subtle)
        .child(tabs)
        .child(hairline_h(t))
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .padding(10.0)
                .scroll(ScrollSpec::default())
                .child(body),
        )
}

fn render_drawer_diff(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut out = col().w_full().gap(8.0);
    if let Some(wt) = s.harness.worktrees.get(s.harness.selected_worktree_idx) {
        out = out.child(
            surface_card(t)
                .child(kv_pair(t, "Worktree", &wt.path, Tone::Accent))
                .child(kv_pair(t, "Branch", &wt.branch, Tone::Info))
                .child(kv_pair(
                    t,
                    "Dirty Files",
                    &wt.dirty_files.to_string(),
                    Tone::Warning,
                )),
        );

        let split_rows = wt.split_rows_for(0);
        let mut diff_box = col()
            .w_full()
            .padding(8.0)
            .gap(2.0)
            .radius(t.radius_md)
            .fill(t.code_bg)
            .border(t.hairline_width, t.hairline);

        for r in split_rows {
            if let Some(old_text) = &r.old_text
                && r.kind == DiffLineKind::Removed
            {
                diff_box = diff_box.child(
                    row().w_full().px(4.0).py(2.0).fill(t.diff_del_bg).child(
                        text(format!("- {old_text}"))
                            .font(t.mono_xs())
                            .color(t.danger)
                            .wrap(),
                    ),
                );
            }
            if let Some(new_text) = &r.new_text {
                let (prefix, bg, fg) = match r.kind {
                    DiffLineKind::Added => ("+", t.diff_add_bg, t.success),
                    DiffLineKind::Context => (" ", t.code_bg, t.text_muted),
                    DiffLineKind::Removed => ("-", t.diff_del_bg, t.danger),
                };
                diff_box = diff_box.child(
                    row().w_full().px(4.0).py(2.0).fill(bg).child(
                        text(format!("{prefix} {new_text}"))
                            .font(t.mono_xs())
                            .color(fg)
                            .wrap(),
                    ),
                );
            }
        }
        out = out.child(diff_box);
    }
    out
}

fn render_drawer_terminal(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut lines = col()
        .w_full()
        .padding(8.0)
        .gap(3.0)
        .radius(t.radius_md)
        .fill(t.code_bg)
        .border(t.hairline_width, t.hairline);

    for line in &s.harness.terminal_lines {
        let col_fg = if line.starts_with('$') {
            t.accent
        } else if line.starts_with("stderr:") {
            t.danger
        } else {
            t.text
        };
        lines = lines.child(text(line.clone()).font(t.mono_xs()).color(col_fg).wrap());
    }

    col()
        .w_full()
        .gap(8.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(text("Sandbox PTY").font(t.text_xs_bold()).color(t.text))
                .child(micro_badge(
                    t,
                    s.active_sandbox_profile().short_badge(),
                    Tone::Success,
                )),
        )
        .child(lines)
        .child(
            text_input(&s.terminal_input, t.mono_xs())
                .key("drawer-pty-input")
                .label("Run command in sandbox")
                .w_full()
                .px(8.0)
                .py(6.0)
                .radius(t.radius_sm)
                .fill(t.card)
                .border(t.hairline_width, t.hairline)
                .color(t.text)
                .placeholder("Run command inside bwrap sandbox...", t.text_muted)
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.terminal_input
                }))
                .on_submit(|app: &mut SonicLinuxApp, _tx| app.submit_terminal_command()),
        )
}

fn render_drawer_swarm(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let running = s
        .harness
        .swarm
        .iter()
        .filter(|r| r.status == crate::harness::AgentRoleStatus::Running)
        .count();
    let mut out = col().w_full().gap(6.0).child(
        row()
            .w_full()
            .justify_between()
            .center_y()
            .child(
                text(format!("Swarm ({} roles)", s.harness.swarm.len()))
                    .font(t.text_xs_bold())
                    .color(t.text),
            )
            .child(micro_badge(t, format!("{running} active"), Tone::Accent)),
    );

    for (idx, role) in s.harness.swarm.iter().enumerate() {
        out = out.child(
            col()
                .key(format!("drawer-agent-{}", role.id))
                .role("button")
                .label(role.name.clone())
                .focusable(true)
                .w_full()
                .px(8.0)
                .py(6.0)
                .gap(4.0)
                .radius(t.radius_md)
                .fill(t.card)
                .border(t.hairline_width, t.hairline)
                .hover(t.hover)
                .on_press(move |app: &mut SonicLinuxApp| app.harness.cycle_agent_status(idx))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            row()
                                .gap(5.0)
                                .center_y()
                                .child(status_dot(t, role.status.tone(), 6.0))
                                .child(
                                    text(role.name.clone()).font(t.text_xs_bold()).color(t.text),
                                ),
                        )
                        .child(micro_badge(t, role.status.label(), role.status.tone())),
                )
                .child(
                    text(role.active_task.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .truncate(),
                )
                .child(progress_meter(t, role.budget_ratio(), role.status.tone())),
        );
    }
    out
}

fn render_drawer_diagnostics(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let open = s.harness.open_diagnostic_count();
    let mut out = col().w_full().gap(8.0).child(
        row()
            .w_full()
            .justify_between()
            .center_y()
            .child(
                text(format!(
                    "{} LSPs · {} Checkers",
                    s.harness.lsp_servers.len(),
                    s.harness.checkers.len()
                ))
                .font(t.text_xs_bold())
                .color(t.text),
            )
            .child(pill_button(
                t,
                "drawer-fix-all",
                format!("Fix All ({open})"),
                false,
                open > 0,
                |app: &mut SonicLinuxApp| {
                    let n = app.harness.fix_all_diagnostics();
                    app.last_notice = Some(format!("Fixed {n} diagnostics"));
                },
            )),
    );

    for d in &s.harness.diagnostics {
        let tone = if d.fixed {
            Tone::Success
        } else {
            d.severity.tone()
        };
        out = out.child(
            surface_card(t)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(micro_badge(
                            t,
                            if d.fixed { "FIXED" } else { d.severity.label() },
                            tone,
                        ))
                        .child(
                            text(format!("{}:{}", d.file, d.line))
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .truncate(),
                        ),
                )
                .child(
                    text(d.message.clone())
                        .font(t.text_xs())
                        .color(t.text)
                        .wrap(),
                ),
        );
    }
    out
}

fn render_drawer_skills(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut out = col().w_full().gap(6.0);
    for (idx, sk) in s.harness.skills.iter().enumerate() {
        out = out.child(
            surface_card(t)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(text(sk.name.clone()).font(t.text_xs_bold()).color(t.text))
                        .child(pill_button(
                            t,
                            format!("drawer-skill-tog-{idx}"),
                            if sk.enabled { "ON" } else { "OFF" },
                            sk.enabled,
                            false,
                            move |app: &mut SonicLinuxApp| app.harness.toggle_skill(idx),
                        )),
                )
                .child(
                    row()
                        .gap(4.0)
                        .center_y()
                        .child(micro_badge(t, sk.trust.label(), sk.trust.tone()))
                        .child(micro_badge(
                            t,
                            format!("sha:{}", &sk.computed_hash[..8]),
                            Tone::Neutral,
                        )),
                )
                .child(
                    text(sk.description.clone())
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .wrap(),
                ),
        );
    }
    out
}

fn render_drawer_sandbox(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let caps = s.active_capabilities();
    let chain_ok = s.harness.audit_log.verify_chain();

    let mut out = col().w_full().gap(8.0).child(
        surface_card(t)
            .child(kv_pair(
                t,
                "Profile",
                caps.profile.label(),
                caps.profile.tone(),
            ))
            .child(kv_pair(
                t,
                "Audit Chain",
                if chain_ok {
                    "SHA-256 VALID"
                } else {
                    "TAMPERED"
                },
                if chain_ok {
                    Tone::Success
                } else {
                    Tone::Danger
                },
            ))
            .child(kv_pair(t, "Network", "Loopback 127.0.0.1", Tone::Accent)),
    );

    for entry in s.harness.audit_log.entries().iter().rev().take(8) {
        out = out.child(
            col()
                .w_full()
                .px(8.0)
                .py(5.0)
                .gap(2.0)
                .radius(t.radius_sm)
                .fill(t.code_bg)
                .border(t.hairline_width, t.hairline)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .child(
                            text(format!("#{} {}", entry.seq, entry.action))
                                .font(t.mono_xs_bold())
                                .color(t.text),
                        )
                        .child(micro_badge(
                            t,
                            &entry.decision,
                            if entry.decision.starts_with("DENY") {
                                Tone::Danger
                            } else {
                                Tone::Success
                            },
                        )),
                )
                .child(
                    text(format!("{} · {}", entry.target, &entry.hash[..12]))
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .truncate(),
                ),
        );
    }

    out
}
