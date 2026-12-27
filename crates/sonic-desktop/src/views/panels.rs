//! Full-canvas Sonic harness views accessible from the bottom rail or `Ctrl+K`:
//! - Skills Manager (`SKILL.md` / `skills.sh` trust & markdown preview)
//! - Sub-Agent Swarm View (15 built-in roles + budgets + live status)
//! - LSP & Checkers Unified Diagnostics View (18 LSPs + 32 checkers + Fix All)
//! - Per-Session Linux Sandbox View (namespaces/cgroups/seccomp/bwrap + SHA-256 audit log)
//! - Terminal (PTY) View
//! - Git Worktrees & Split Diff View
//! - Local-Only Settings & EN/AR RTL Locale + Theme View

use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};
use sonic_agent::DiffLineKind;

use crate::inbox::SandboxProfile;
use crate::state::SonicLinuxApp;
use crate::theme::{
    Locale, SonicTokens, ThemeMode, Tone, code_block, kv_pair, micro_badge, pill_button,
    progress_meter, status_dot, surface_card,
};

#[must_use]
pub fn render_skills_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut left_list = col().w_full().gap(6.0);
    for (idx, sk) in s.harness.skills.iter().enumerate() {
        let selected = idx == s.harness.selected_skill_idx;
        left_list = left_list.child(
            col()
                .key(format!("skill-row-{}", sk.id))
                .role("button")
                .label(sk.name.clone())
                .focusable(true)
                .w_full()
                .padding(10.0)
                .gap(5.0)
                .radius(t.radius_md)
                .fill(if selected { t.hover } else { t.card })
                .border(
                    t.hairline_width,
                    if selected { t.accent } else { t.hairline },
                )
                .on_press(move |app: &mut SonicLinuxApp| app.harness.selected_skill_idx = idx)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(text(sk.name.clone()).font(t.text_sm_bold()).color(t.text))
                        .child(
                            row()
                                .gap(5.0)
                                .child(micro_badge(t, sk.trust.label(), sk.trust.tone()))
                                .child(pill_button(
                                    t,
                                    format!("skill-enable-{idx}"),
                                    if sk.enabled { "Enabled" } else { "Disabled" },
                                    sk.enabled,
                                    false,
                                    move |app: &mut SonicLinuxApp| app.harness.toggle_skill(idx),
                                )),
                        ),
                )
                .child(
                    text(format!("{} · lock sha256:{}", sk.source, sk.computed_hash))
                        .font(t.mono_xs())
                        .color(t.text_muted),
                )
                .child(
                    text(sk.description.clone())
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .wrap(),
                ),
        );
    }

    let preview = if let Some(sk) = s.harness.skills.get(s.harness.selected_skill_idx) {
        surface_card(t)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .child(
                        text(format!("{} / SKILL.md", sk.name))
                            .font(t.text_body_bold())
                            .color(t.text),
                    )
                    .child(micro_badge(t, sk.trust.label(), sk.trust.tone())),
            )
            .child(code_block(t, "markdown", &sk.markdown_preview))
    } else {
        surface_card(t).child(
            text("Select a skill to preview.")
                .font(t.text_sm())
                .color(t.text_muted),
        )
    };

    col()
        .key("view-skills")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .scroll(ScrollSpec::default())
        .child(
            text("Skills Manager · agentskills.io SKILL.md & skills.sh Interop")
                .font(t.text_heading())
                .color(t.text),
        )
        .child(left_list)
        .child(preview)
}

#[must_use]
pub fn render_swarm_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut list = col().w_full().gap(8.0);
    for (idx, role) in s.harness.swarm.iter().enumerate() {
        list = list.child(
            surface_card(t)
                .key(format!("swarm-card-{}", role.id))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(status_dot(t, role.status.tone(), 8.0))
                                .child(
                                    text(format!("{} (@{})", role.name, role.id))
                                        .font(t.text_sm_bold())
                                        .color(t.text),
                                )
                                .child(micro_badge(t, &role.model, Tone::Neutral)),
                        )
                        .child(pill_button(
                            t,
                            format!("swarm-cycle-{idx}"),
                            role.status.label(),
                            role.status == crate::harness::AgentRoleStatus::Running,
                            false,
                            move |app: &mut SonicLinuxApp| app.harness.cycle_agent_status(idx),
                        )),
                )
                .child(
                    text(role.specialty.clone())
                        .font(t.text_xs())
                        .color(t.text_muted),
                )
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text(format!("Task: {}", role.active_task))
                                .font(t.mono_xs())
                                .color(t.text),
                        )
                        .child(
                            text(format!(
                                "{:.1}k / {:.0}k tok",
                                role.tokens_used as f64 / 1000.0,
                                role.token_budget as f64 / 1000.0
                            ))
                            .font(t.mono_xs())
                            .color(t.text_muted),
                        ),
                )
                .child(progress_meter(t, role.budget_ratio(), role.status.tone())),
        );
    }

    col()
        .key("view-swarm")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(16.0)
        .gap(10.0)
        .scroll(ScrollSpec::default())
        .child(
            text(format!(
                "Sub-Agent Swarm · {} Built-In Local Roles",
                s.harness.swarm.len()
            ))
            .font(t.text_heading())
            .color(t.text),
        )
        .child(list)
}

#[must_use]
pub fn render_diagnostics_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let open = s.harness.open_diagnostic_count();

    let mut lsp_chips = row().w_full().gap(6.0).flex_wrap();
    for lsp in &s.harness.lsp_servers {
        lsp_chips = lsp_chips.child(micro_badge(
            t,
            format!("{} ({})", lsp.name, lsp.status.label()),
            lsp.status.tone(),
        ));
    }

    let mut checker_chips = row().w_full().gap(6.0).flex_wrap();
    for chk in &s.harness.checkers {
        let tone = if chk.issues > 0 {
            Tone::Warning
        } else if chk.enabled {
            Tone::Success
        } else {
            Tone::Neutral
        };
        checker_chips =
            checker_chips.child(micro_badge(t, format!("{}:{}", chk.name, chk.issues), tone));
    }

    let mut diag_rows = col().w_full().gap(6.0);
    for d in &s.harness.diagnostics {
        let tone = if d.fixed {
            Tone::Success
        } else {
            d.severity.tone()
        };
        diag_rows = diag_rows.child(
            surface_card(t)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .child(micro_badge(
                            t,
                            format!(
                                "{} · {}",
                                if d.fixed { "FIXED" } else { d.severity.label() },
                                d.source
                            ),
                            tone,
                        ))
                        .child(
                            text(format!("{}:{}", d.file, d.line))
                                .font(t.mono_xs())
                                .color(t.text_muted),
                        ),
                )
                .child(
                    text(d.message.clone())
                        .font(t.text_sm())
                        .color(t.text)
                        .wrap(),
                ),
        );
    }

    col()
        .key("view-diagnostics")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .scroll(ScrollSpec::default())
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text(format!(
                        "Unified Diagnostics · {} LSPs & {} Checkers",
                        s.harness.lsp_servers.len(),
                        s.harness.checkers.len()
                    ))
                    .font(t.text_heading())
                    .color(t.text),
                )
                .child(pill_button(
                    t,
                    "diag-fix-all-btn",
                    format!("Fix All ({open})"),
                    false,
                    open > 0,
                    |app: &mut SonicLinuxApp| {
                        let n = app.harness.fix_all_diagnostics();
                        app.last_notice = Some(format!("Applied {n} safe autofixes"));
                    },
                )),
        )
        .child(
            surface_card(t)
                .child(
                    text(format!(
                        "Language Servers ({})",
                        s.harness.lsp_servers.len()
                    ))
                    .font(t.text_sm_bold())
                    .color(t.text),
                )
                .child(lsp_chips),
        )
        .child(
            surface_card(t)
                .child(
                    text(format!(
                        "Static Checkers & Linters ({})",
                        s.harness.checkers.len()
                    ))
                    .font(t.text_sm_bold())
                    .color(t.text),
                )
                .child(checker_chips),
        )
        .child(diag_rows)
}

#[must_use]
pub fn render_sandbox_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let caps = s.active_capabilities();
    let valid = s.harness.audit_log.verify_chain();

    let mut presets = row().gap(6.0).flex_wrap().center_y();
    for prof in SandboxProfile::ALL {
        presets = presets.child(pill_button(
            t,
            format!("sandbox-preset-{}", prof.label()),
            prof.label(),
            prof == caps.profile,
            false,
            move |app: &mut SonicLinuxApp| app.set_sandbox_profile(prof),
        ));
    }

    let mut audit_rows = col().w_full().gap(5.0);
    for entry in s.harness.audit_log.entries().iter().rev() {
        audit_rows = audit_rows.child(
            row()
                .w_full()
                .px(8.0)
                .py(6.0)
                .justify_between()
                .center_y()
                .radius(t.radius_sm)
                .fill(t.code_bg)
                .border(t.hairline_width, t.hairline)
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .child(
                            text(format!(
                                "#{} [{}] {} → {}",
                                entry.seq, entry.timestamp, entry.action, entry.target
                            ))
                            .font(t.mono_xs())
                            .color(t.text)
                            .truncate(),
                        )
                        .child(
                            text(format!(
                                "prev:{}  sha256:{}",
                                &entry.prev_hash[..12],
                                &entry.hash[..16]
                            ))
                            .font(t.mono_xs())
                            .color(t.text_muted),
                        ),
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
        );
    }

    col()
        .key("view-sandbox")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .scroll(ScrollSpec::default())
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text("Per-Session Linux Sandbox (bwrap · namespaces · seccomp · cgroups v2)")
                        .font(t.text_heading())
                        .color(t.text),
                )
                .child(micro_badge(
                    t,
                    if valid {
                        "AUDIT CHAIN VERIFIED"
                    } else {
                        "AUDIT CHAIN BROKEN"
                    },
                    if valid { Tone::Success } else { Tone::Danger },
                )),
        )
        .child(presets)
        .child(
            surface_card(t)
                .child(kv_pair(t, "Namespaces", &caps.namespaces, Tone::Accent))
                .child(kv_pair(t, "Seccomp-BPF", &caps.seccomp, Tone::Success))
                .child(kv_pair(t, "Cgroups v2", &caps.cgroups_v2, Tone::Info))
                .child(kv_pair(t, "Filesystem", &caps.filesystem, Tone::Neutral))
                .child(kv_pair(t, "Network", &caps.network, Tone::Accent))
                .child(code_block(t, "sh", &caps.bwrap_cmd)),
        )
        .child(
            surface_card(t)
                .child(
                    text("Tamper-Evident SHA-256 Hash-Chained Audit Log")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(audit_rows),
        )
}

#[must_use]
pub fn render_terminal_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut lines = col()
        .w_full()
        .padding(12.0)
        .gap(4.0)
        .radius(t.radius_md)
        .fill(t.code_bg)
        .border(t.hairline_width, t.hairline);

    for l in &s.harness.terminal_lines {
        lines = lines.child(
            text(l.clone())
                .font(t.mono_sm())
                .color(if l.starts_with('$') { t.accent } else { t.text })
                .wrap(),
        );
    }

    col()
        .key("view-terminal")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(16.0)
        .gap(10.0)
        .child(
            text("Sandbox Terminal (PTY) · Local-Only Linux bwrap")
                .font(t.text_heading())
                .color(t.text),
        )
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .child(lines),
        )
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    text_input(&s.terminal_input, t.mono_sm())
                        .key("full-pty-input")
                        .label("Sandbox PTY command")
                        .grow(1.0)
                        .px(10.0)
                        .py(8.0)
                        .radius(t.radius_md)
                        .fill(t.card)
                        .border(t.hairline_width, t.hairline)
                        .color(t.text)
                        .placeholder(
                            "Type shell command (e.g. cargo test -p sonic-desktop)...",
                            t.text_muted,
                        )
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.terminal_input
                        }))
                        .on_submit(|app: &mut SonicLinuxApp, _tx| app.submit_terminal_command()),
                )
                .child(pill_button(
                    t,
                    "full-pty-run",
                    "Run",
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.submit_terminal_command(),
                )),
        )
}

#[must_use]
pub fn render_worktrees_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut wt_pills = row().gap(6.0).flex_wrap();
    for (idx, wt) in s.harness.worktrees.iter().enumerate() {
        wt_pills = wt_pills.child(pill_button(
            t,
            format!("wt-pick-{}", wt.name),
            format!("{} ({})", wt.name, wt.branch),
            idx == s.harness.selected_worktree_idx,
            false,
            move |app: &mut SonicLinuxApp| app.harness.selected_worktree_idx = idx,
        ));
    }

    let mut diff_table = col()
        .w_full()
        .padding(10.0)
        .gap(3.0)
        .radius(t.radius_md)
        .fill(t.code_bg)
        .border(t.hairline_width, t.hairline);

    if let Some(wt) = s.harness.worktrees.get(s.harness.selected_worktree_idx) {
        for r in wt.split_rows_for(0) {
            let left_txt = r
                .old_text
                .as_ref()
                .map(|txt| format!("{:>3}  {txt}", r.old_line_no.unwrap_or(0)))
                .unwrap_or_default();
            let right_txt = r
                .new_text
                .as_ref()
                .map(|txt| format!("{:>3}  {txt}", r.new_line_no.unwrap_or(0)))
                .unwrap_or_default();
            let left_bg = if r.old_text.is_some() && r.kind == DiffLineKind::Removed {
                t.diff_del_bg
            } else {
                t.code_bg
            };
            let right_bg = if r.new_text.is_some() && r.kind == DiffLineKind::Added {
                t.diff_add_bg
            } else {
                t.code_bg
            };
            diff_table = diff_table.child(
                row()
                    .w_full()
                    .gap(6.0)
                    .child(
                        row()
                            .grow(1.0)
                            .min_w(0.0)
                            .px(6.0)
                            .py(2.0)
                            .fill(left_bg)
                            .child(text(left_txt).font(t.mono_xs()).color(t.text).wrap()),
                    )
                    .child(
                        row()
                            .grow(1.0)
                            .min_w(0.0)
                            .px(6.0)
                            .py(2.0)
                            .fill(right_bg)
                            .child(text(right_txt).font(t.mono_xs()).color(t.text).wrap()),
                    ),
            );
        }
    }

    col()
        .key("view-worktrees")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .scroll(ScrollSpec::default())
        .child(
            text("Git Worktrees & Split Diff Viewer")
                .font(t.text_heading())
                .color(t.text),
        )
        .child(wt_pills)
        .child(diff_table)
}

#[must_use]
pub fn render_settings_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut theme_row = row().gap(6.0).flex_wrap().center_y();
    for mode in ThemeMode::ALL {
        theme_row = theme_row.child(pill_button(
            t,
            format!("settings-theme-{}", mode.id()),
            mode.label(),
            s.theme_mode == mode,
            false,
            move |app: &mut SonicLinuxApp| app.set_theme(mode),
        ));
    }

    let locale_row = row()
        .gap(6.0)
        .center_y()
        .child(pill_button(
            t,
            "settings-locale-en",
            "English (LTR)",
            s.locale == Locale::En,
            false,
            |app: &mut SonicLinuxApp| app.locale = Locale::En,
        ))
        .child(pill_button(
            t,
            "settings-locale-ar",
            "العربية (RTL)",
            s.locale == Locale::Ar,
            false,
            |app: &mut SonicLinuxApp| app.locale = Locale::Ar,
        ));

    col()
        .key("view-settings")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .scroll(ScrollSpec::default())
        .child(
            text("Settings · Local-Only Linux Workstation")
                .font(t.text_heading())
                .color(t.text),
        )
        .child(
            surface_card(t)
                .child(
                    text("Theme & Sonic Brand Tokens")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(theme_row)
                .child(kv_pair(
                    t,
                    "Canvas / Sidebar / Card",
                    &format!("{} / {} / {}", t.hex.canvas, t.hex.sidebar, t.hex.card),
                    Tone::Neutral,
                ))
                .child(kv_pair(
                    t,
                    "Sonic Electric Cyan",
                    &t.hex.accent,
                    Tone::Accent,
                ))
                .child(kv_pair(
                    t,
                    "Sonic Charcoal / Deep Blue",
                    &format!("{} / {}", t.hex.brand_charcoal, t.hex.deep_blue),
                    Tone::Info,
                )),
        )
        .child(
            surface_card(t)
                .child(
                    text("Locale & Layout Direction (EN / AR RTL)")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(locale_row),
        )
        .child(
            surface_card(t)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text("Strictly Local-Only Daemon Endpoints")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        )
                        .child(pill_button(
                            t,
                            "settings-refresh-daemons",
                            "Probe 127.0.0.1",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.refresh_local_daemons(),
                        )),
                )
                .child(kv_pair(
                    t,
                    "sonic-agentd",
                    &format!(
                        "{} ({})",
                        s.runtime.agentd_url,
                        if s.runtime.agentd_online {
                            "online"
                        } else {
                            "offline"
                        }
                    ),
                    if s.runtime.agentd_online {
                        Tone::Success
                    } else {
                        Tone::Neutral
                    },
                ))
                .child(kv_pair(
                    t,
                    "sonic-server",
                    &format!(
                        "{} ({})",
                        s.runtime.server_url,
                        if s.runtime.server_online {
                            "online"
                        } else {
                            "offline"
                        }
                    ),
                    if s.runtime.server_online {
                        Tone::Success
                    } else {
                        Tone::Neutral
                    },
                ))
                .child(kv_pair(
                    t,
                    "Cloud Auth / Remote Sync",
                    "Disabled (Local-Only)",
                    Tone::Success,
                )),
        )
}
