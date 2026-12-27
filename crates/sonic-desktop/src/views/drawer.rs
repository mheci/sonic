//! Floating Right Workspace, Git & Lineage Inspector Card (exact T3 Code reference layout!):
//! - Elevated floating rounded card (`14px` radius, `#101115`, `1px #22242C`) positioned cleanly
//!   at the right of the workspace stage
//! - Section 1: Active Project / Directory controls, per-session Sandbox override, Worktree setup
//! - Section 2: Git Branch, Diagnostics/Commit action, Changes (`+N -M` live diff counter)
//! - Section 3: Segmented Inspector Tabs (`Swarm / Lineage`, `Diff`, `PTY`, `Diag`, `Skills`,
//!   `Sandbox`) — defaults to the signature T3 Code `"Lineage · N running"` subagent monitor!

use rune::{
    Align, Color, Cursor, El, Icon, ScrollSpec, Tx, col, edit_access, row, text, text_input,
};
use sonic_agent::DiffLineKind;

use crate::config::SettingsSection;
use crate::harness::AgentRoleStatus;
use crate::state::{CenterView, DrawerTab, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, apply_canvas_elevation, hairline_h, icons, kv_pair, micro_badge,
    pill_button, status_dot, svg_icon,
};

#[must_use]
pub fn render_right_drawer(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let active_proj = s
        .inbox
        .selected()
        .map(|thr| thr.project.as_str())
        .unwrap_or("sonic");
    let active_branch = s
        .inbox
        .selected()
        .map(|thr| thr.branch.as_str())
        .unwrap_or("main");
    let policy = s.active_thread_policy();
    let policy_summary = policy.summary_badge();

    let (added_total, removed_total) = s
        .harness
        .worktrees
        .get(s.harness.selected_worktree_idx)
        .map(|wt| {
            let rows = wt.split_rows_for(0);
            let add = rows
                .iter()
                .filter(|r| r.kind == DiffLineKind::Added)
                .count();
            let rem = rows
                .iter()
                .filter(|r| r.kind == DiffLineKind::Removed)
                .count();
            (add, rem)
        })
        .unwrap_or((0, 0));

    // Section 1: Workspace / Directory, Open in Explorer, Sandbox & Worktree controls
    let ws_open_path = s.workspace_root.clone();
    let workspace_section = col()
        .w_full()
        .py(6.0)
        .child(
            row()
                .key("card-project-dir")
                .role("button")
                .label("Open workspace folder in file manager")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(12.0)
                .py(7.0)
                .gap(9.0)
                .justify_between()
                .center_y()
                .hover(t.hover)
                .on_press(move |_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let _ = tx.open_path(&ws_open_path);
                })
                .child(
                    row()
                        .gap(9.0)
                        .center_y()
                        .grow(1.0)
                        .min_w(0.0)
                        .child(svg_icon(&icons::MONITOR, 14.0, t.text_muted))
                        .child(
                            text(active_proj.to_owned())
                                .font(t.text_sm())
                                .color(t.text)
                                .truncate(),
                        ),
                )
                .child(svg_icon(&icons::FOLDER, 13.5, t.text_muted)),
        )
        .child(card_action_row(
            t,
            "card-sandbox-cycle",
            &icons::SHIELD,
            &policy_summary,
            Some(svg_icon(&icons::CHEVRON_DOWN, 12.0, t.text_faint)),
            |app: &mut SonicLinuxApp| {
                app.capabilities_popover_open = true;
            },
        ))
        .child(card_action_row(
            t,
            "card-setup-worktree",
            &icons::OUTLINE_WORKTREE,
            "Setup Worktree",
            Some(svg_icon(&icons::CHEVRON_DOWN, 12.0, t.text_faint)),
            |app: &mut SonicLinuxApp| {
                app.refresh_git();
                app.set_center_view(CenterView::Worktrees);
            },
        ));

    // Section 2: Git Branch, Local Engine & Changes (`+N -M`)
    let git_section = col()
        .w_full()
        .py(6.0)
        .child(card_action_row(
            t,
            "card-git-branch",
            &icons::BRANCH,
            active_branch,
            Some(svg_icon(&icons::CHEVRON_DOWN, 12.0, t.text_faint)),
            |app: &mut SonicLinuxApp| app.set_center_view(CenterView::Worktrees),
        ))
        .child(card_action_row(
            t,
            "card-local-engine",
            &icons::WAVEFORM,
            &format!(
                "{:.0} tok/s · {}",
                s.runtime.decode_tok_per_sec,
                s.config.engine.kv_quant.label()
            ),
            Some(svg_icon(&icons::CHEVRON_DOWN, 12.0, t.text_faint)),
            |app: &mut SonicLinuxApp| {
                app.settings_section = SettingsSection::LocalLlm;
                app.set_center_view(CenterView::Settings);
            },
        ))
        .child(card_action_row(
            t,
            "card-changes-diff",
            &icons::REVIEW,
            "Changes",
            Some(
                row()
                    .gap(5.0)
                    .center_y()
                    .child(
                        text(format!("+{added_total}"))
                            .font(t.mono_xs_bold())
                            .color(if added_total > 0 {
                                t.success
                            } else {
                                t.text_faint
                            }),
                    )
                    .child(
                        text(format!("-{removed_total}"))
                            .font(t.mono_xs_bold())
                            .color(if removed_total > 0 {
                                t.danger
                            } else {
                                t.text_faint
                            }),
                    ),
            ),
            |app: &mut SonicLinuxApp| app.open_drawer_tab(DrawerTab::Diff),
        ));

    // Section 3: Compact 6-tab switcher + Active Inspector Panel (Lineage / Diff / PTY / Diag / Skills / Sandbox)
    let mut tab_row = row()
        .key("drawer-tab-bar")
        .w_full()
        .px(8.0)
        .pt(8.0)
        .pb(4.0)
        .gap(3.0)
        .center_y();

    for tab in DrawerTab::ALL {
        let active = s.drawer_tab == tab;
        tab_row = tab_row.child(
            row()
                .key(format!("drawer-tab-{}", tab.slug()))
                .role("button")
                .label(tab.label())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .grow(1.0)
                .py(4.0)
                .radius(6.0)
                .continuous_corners()
                .fill(if active {
                    t.surface_active
                } else {
                    Color::TRANSPARENT
                })
                .hover(t.hover)
                .center()
                .on_press(move |app: &mut SonicLinuxApp| app.open_drawer_tab(tab))
                .child(
                    text(tab.label())
                        .font(t.text_2xs())
                        .color(if active { t.text } else { t.text_faint })
                        .nowrap(),
                ),
        );
    }

    let body = match s.drawer_tab {
        DrawerTab::Swarm => render_lineage_section(s, t),
        DrawerTab::Sessions => render_drawer_sessions(s, t),
        DrawerTab::Diff => render_drawer_diff(s, t),
        DrawerTab::Terminal => render_drawer_terminal(s, t),
        DrawerTab::Diagnostics => render_drawer_diagnostics(s, t),
        DrawerTab::Skills => render_drawer_skills(s, t),
        DrawerTab::Sandbox => render_drawer_sandbox(s, t),
    };

    let card_width = match s.drawer_tab {
        DrawerTab::Swarm => 306.0,
        _ => 388.0,
    };

    let floating_card = apply_canvas_elevation(
        t,
        col()
            .key("sonic-right-drawer")
            .w(card_width)
            .max_h(820.0)
            .radius(14.0)
            .continuous_corners()
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_strong)
            .child(workspace_section)
            .child(hairline_h(t))
            .child(git_section)
            .child(hairline_h(t))
            .child(tab_row)
            .child(
                col()
                    .w_full()
                    .max_h(440.0)
                    .px(10.0)
                    .pt(4.0)
                    .pb(12.0)
                    .scroll(ScrollSpec::default())
                    .child(body),
            ),
    );

    // Floating margin matching the T3 Code reference screenshot's serene breathing room
    col()
        .h_full()
        .min_h(0.0)
        .pt(16.0)
        .pr(16.0)
        .pb(16.0)
        .pl(6.0)
        .child(floating_card)
}

fn card_action_row<S: 'static>(
    t: &SonicTokens,
    key: &str,
    ic: &'static Icon,
    label_str: &str,
    trailing: Option<El>,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let mut r = row()
        .key(key)
        .role("button")
        .label(label_str.to_owned())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(12.0)
        .py(7.0)
        .gap(9.0)
        .justify_between()
        .center_y()
        .hover(t.hover)
        .on_press(on_press)
        .child(
            row()
                .gap(9.0)
                .center_y()
                .grow(1.0)
                .min_w(0.0)
                .child(svg_icon(ic, 14.0, t.text_muted))
                .child(
                    text(label_str.to_owned())
                        .font(t.text_sm())
                        .color(t.text)
                        .truncate(),
                ),
        );
    if let Some(tr) = trailing {
        r = r.child(tr);
    }
    r
}

/// Signature T3 Code `"Lineage · N running"` subagent list inside the floating right card.
fn render_lineage_section(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let running_cnt = s
        .harness
        .swarm
        .iter()
        .filter(|r| r.status == AgentRoleStatus::Running)
        .count();

    let mut out = col().key("drawer-body-lineage").w_full().gap(4.0).child(
        row()
            .w_full()
            .px(4.0)
            .py(4.0)
            .justify_between()
            .center_y()
            .child(
                text(format!("Lineage · {running_cnt} running"))
                    .font(t.text_xs())
                    .color(t.text_faint),
            )
            .child(
                row()
                    .key("lineage-open-swarm-full")
                    .role("button")
                    .label("Open full swarm view")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .padding(3.0)
                    .radius(5.0)
                    .hover(t.hover)
                    .on_press(|app: &mut SonicLinuxApp| app.set_center_view(CenterView::Swarm))
                    .child(svg_icon(&icons::OUTLINE_DOTS, 13.0, t.text_faint)),
            ),
    );

    let role_colors = [
        Color::srgb(0x38BDF8),
        Color::srgb(0xA78BFA),
        Color::srgb(0x34D399),
        Color::srgb(0xF59E0B),
        Color::srgb(0xF472B6),
    ];

    // Show running roles first, then completed/ready roles
    let mut ordered: Vec<(usize, &crate::harness::SwarmAgentRole)> =
        s.harness.swarm.iter().enumerate().collect();
    ordered.sort_by_key(|(_, r)| match r.status {
        AgentRoleStatus::Running => 0,
        AgentRoleStatus::Blocked => 1,
        AgentRoleStatus::Completed => 2,
        AgentRoleStatus::Idle => 3,
    });

    for (rank, (idx, role)) in ordered.into_iter().take(6).enumerate() {
        let accent_c = role_colors[rank % role_colors.len()];
        let metric = if role.status == AgentRoleStatus::Running {
            format!("{}k", (role.tokens_used / 1000).max(1))
        } else {
            role.status.label().to_owned()
        };

        out = out.child(
            row()
                .key(format!("drawer-agent-{}", role.id))
                .role("button")
                .label(role.name.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(6.0)
                .py(6.5)
                .gap(8.0)
                .radius(7.0)
                .hover(t.hover)
                .justify_between()
                .center_y()
                .on_press(move |app: &mut SonicLinuxApp| app.harness.cycle_agent_status(idx))
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .grow(1.0)
                        .min_w(0.0)
                        .child(
                            row()
                                .size(18.0, 18.0)
                                .radius(5.0)
                                .fill(accent_c.alpha(0.16))
                                .center()
                                .child(svg_icon(&icons::MODELS, 11.0, accent_c)),
                        )
                        .child(
                            text(role.active_task.clone())
                                .font(t.text_xs_bold())
                                .color(if role.status == AgentRoleStatus::Running {
                                    t.text
                                } else {
                                    t.text_muted
                                })
                                .truncate(),
                        ),
                )
                .child(
                    text(metric)
                        .font(t.mono_xs())
                        .color(if role.status == AgentRoleStatus::Running {
                            t.text_muted
                        } else {
                            t.text_faint
                        })
                        .nowrap(),
                ),
        );
    }

    out
}

fn render_drawer_sessions(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let current_id = s.inbox.selected_id.as_str();
    let other_threads: Vec<&crate::inbox::InboxThread> = s
        .inbox
        .threads
        .iter()
        .filter(|thr| thr.id != current_id)
        .collect();

    let mut out = col().key("drawer-body-sessions").w_full().gap(8.0).child(
        row()
            .w_full()
            .justify_between()
            .center_y()
            .child(
                text(format!("Cross-Session Inspector ({})", other_threads.len()))
                    .font(t.text_xs_bold())
                    .color(t.text),
            )
            .child(pill_button(
                t,
                "drawer-sessions-open-history",
                "Full History",
                false,
                false,
                |app: &mut SonicLinuxApp| app.set_center_view(CenterView::History),
            )),
    );

    if other_threads.is_empty() {
        return out.child(
            text("Start another session to inspect, search, and reference it here with @session:<id>.")
                .font(t.text_xs())
                .color(t.text_faint)
                .wrap(),
        );
    }

    let preview_id = s
        .inspector_session_id
        .as_deref()
        .filter(|id| other_threads.iter().any(|thr| thr.id == *id))
        .unwrap_or_else(|| other_threads[0].id.as_str());

    let mut list_col = col().w_full().gap(3.0);
    for thr in other_threads.iter().take(3) {
        let tid = thr.id.clone();
        let active = thr.id == preview_id;
        list_col = list_col.child(
            row()
                .key(format!("drawer-sess-item-{tid}"))
                .role("button")
                .label(thr.title.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(8.0)
                .py(5.0)
                .gap(6.0)
                .radius(7.0)
                .fill(if active { t.surface_active } else { t.code_bg })
                .border(
                    t.hairline_width,
                    if active {
                        t.accent.alpha(0.45)
                    } else {
                        t.border_subtle
                    },
                )
                .hover(t.hover)
                .justify_between()
                .center_y()
                .on_press(move |app: &mut SonicLinuxApp| {
                    app.inspector_session_id = Some(tid.clone());
                })
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(1.0)
                        .child(
                            text(thr.title.clone())
                                .font(t.text_xs_bold())
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(format!(
                                "{} · {}k ctx · {} turns",
                                thr.project,
                                thr.context_window_k,
                                thr.timeline.len()
                            ))
                            .font(t.mono_xs())
                            .color(t.text_faint)
                            .truncate(),
                        ),
                )
                .child(micro_badge(t, thr.status.label(), thr.status.tone())),
        );
    }
    out = out.child(list_col);

    if let Some(preview_thr) = other_threads.iter().find(|thr| thr.id == preview_id) {
        let ref_id = preview_thr.id.clone();
        let open_id = preview_thr.id.clone();
        let mut turns_col = col().w_full().gap(5.0);
        for entry in preview_thr.timeline.iter().rev().take(4).rev() {
            let role_lbl = match &entry.kind {
                crate::inbox::TimelineEntryKind::UserPrompt => "User",
                crate::inbox::TimelineEntryKind::AssistantReply { .. } => "Assistant",
                crate::inbox::TimelineEntryKind::ToolCall { tool_name, .. } => tool_name.as_str(),
                _ => "Note",
            };
            let snippet: String = entry.body.chars().take(180).collect();
            turns_col = turns_col.child(
                col()
                    .key(format!("drawer-sess-turn-{}", entry.id))
                    .w_full()
                    .px(8.0)
                    .py(6.0)
                    .gap(2.0)
                    .radius(6.0)
                    .fill(t.panel)
                    .border(t.hairline_width, t.border_subtle)
                    .child(
                        text(format!("{} · {role_lbl}", entry.timestamp))
                            .font(t.mono_xs_bold())
                            .color(t.text_faint),
                    )
                    .child(text(snippet).font(t.text_xs()).color(t.text_muted).wrap()),
            );
        }

        out = out.child(
            col()
                .key("drawer-session-preview-card")
                .w_full()
                .padding(9.0)
                .gap(7.0)
                .radius(9.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_strong)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(6.0)
                        .child(
                            text(format!("@session:{}", preview_thr.id))
                                .font(t.mono_xs_bold())
                                .color(t.accent)
                                .truncate(),
                        )
                        .child(
                            text(format!("{}k ctx", preview_thr.context_window_k))
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .nowrap(),
                        ),
                )
                .child(
                    row()
                        .w_full()
                        .gap(6.0)
                        .justify_between()
                        .center_y()
                        .child(pill_button(
                            t,
                            "drawer-sess-reference-btn",
                            "Reference in current session",
                            false,
                            true,
                            move |app: &mut SonicLinuxApp| {
                                app.reference_session_in_current(&ref_id);
                            },
                        ))
                        .child(pill_button(
                            t,
                            "drawer-sess-switch-btn",
                            "Open",
                            false,
                            false,
                            move |app: &mut SonicLinuxApp| app.select_thread(&open_id),
                        )),
                )
                .child(turns_col),
        );
    }

    out
}

fn render_drawer_diff(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut out = col().key("drawer-body-diff").w_full().gap(8.0).child(
        row()
            .key("drawer-diff-commit-bar")
            .w_full()
            .gap(5.0)
            .center_y()
            .child(
                row()
                    .grow(1.0)
                    .min_w(0.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(7.0)
                    .fill(t.composer_bg)
                    .border(t.hairline_width, t.border_strong)
                    .child(
                        text_input(&s.git_commit_input, t.text_xs())
                            .key("drawer-git-commit-input")
                            .label("Git commit message")
                            .w_full()
                            .fill(Color::TRANSPARENT)
                            .color(t.text)
                            .placeholder("Commit message...", t.text_faint)
                            .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                &mut app.git_commit_input
                            }))
                            .on_submit(|app: &mut SonicLinuxApp, _tx| app.commit_git_changes()),
                    ),
            )
            .child(pill_button(
                t,
                "drawer-git-commit-btn",
                "Commit",
                false,
                true,
                |app: &mut SonicLinuxApp| app.commit_git_changes(),
            ))
            .child(pill_button(
                t,
                "drawer-git-refresh-btn",
                "Sync",
                false,
                false,
                |app: &mut SonicLinuxApp| app.refresh_git(),
            )),
    );
    let queued_comments = s
        .inbox
        .selected()
        .map(|thr| thr.diff_comments.clone())
        .unwrap_or_default();

    let mut active_diff_file = "crates/sonic-desktop/src/theme.rs".to_owned();
    if let Some(wt) = s.harness.worktrees.get(s.harness.selected_worktree_idx) {
        let split_rows = wt.split_rows_for(0);
        let file_path = wt
            .diffs
            .first()
            .map(|d| d.new_path.as_str())
            .unwrap_or("crates/sonic-desktop/src/theme.rs");
        active_diff_file = file_path.to_owned();

        let mut diff_box = col()
            .key("drawer-diff-box")
            .w_full()
            .radius(9.0)
            .continuous_corners()
            .fill(t.code_bg)
            .border(t.hairline_width, t.border_subtle)
            .child(
                row()
                    .w_full()
                    .px(10.0)
                    .py(6.0)
                    .gap(6.0)
                    .justify_between()
                    .center_y()
                    .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
                    .child(
                        row()
                            .gap(6.0)
                            .grow(1.0)
                            .min_w(0.0)
                            .center_y()
                            .child(svg_icon(&icons::CODE, 12.0, t.text_faint))
                            .child(
                                text(file_path.to_owned())
                                    .font(t.mono_xs_bold())
                                    .color(t.text_muted)
                                    .truncate(),
                            ),
                    )
                    .child(
                        text("Click line to comment")
                            .font(t.text_2xs())
                            .color(t.text_faint)
                            .nowrap(),
                    ),
            );

        let mut lines_col = col().key("drawer-diff-lines").w_full().py(4.0);
        for (row_idx, r) in split_rows.into_iter().enumerate() {
            if let Some(old_text) = &r.old_text
                && r.kind == DiffLineKind::Removed
            {
                let ln_num = r.old_line_no.unwrap_or(row_idx + 1);
                let ln = r
                    .old_line_no
                    .map(|n| format!("{n:>3}"))
                    .unwrap_or_else(|| "   ".to_owned());
                let fp_click = file_path.to_owned();
                let is_target = s.diff_comment_file.as_deref() == Some(file_path)
                    && s.diff_comment_line == ln_num;
                lines_col = lines_col.child(
                    row()
                        .key(format!("drawer-diff-del-{row_idx}"))
                        .role("button")
                        .label(format!("Comment on deleted line {ln_num}"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .w_full()
                        .px(8.0)
                        .py(2.0)
                        .gap(8.0)
                        .fill(if is_target {
                            t.accent_subtle
                        } else {
                            t.diff_del_bg
                        })
                        .hover(t.hover)
                        .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                            app.diff_comment_file = Some(fp_click.clone());
                            app.diff_comment_line = ln_num;
                            tx.focus("drawer-diff-comment-input", false);
                        })
                        .child(
                            text(ln)
                                .font(t.mono_xs())
                                .color(t.danger.alpha(0.65))
                                .w(22.0)
                                .align(Align::End)
                                .nowrap(),
                        )
                        .child(text("-").font(t.mono_xs_bold()).color(t.danger).nowrap())
                        .child(
                            text(old_text.clone())
                                .font(t.mono_xs())
                                .color(t.text)
                                .grow(1.0)
                                .selectable(true)
                                .wrap(),
                        ),
                );
            }
            if let Some(new_text) = &r.new_text {
                let (prefix, bg, marker_fg, text_fg) = match r.kind {
                    DiffLineKind::Added => ("+", t.diff_add_bg, t.success, t.text),
                    DiffLineKind::Context => (" ", Color::TRANSPARENT, t.text_faint, t.text_muted),
                    DiffLineKind::Removed => ("-", t.diff_del_bg, t.danger, t.text),
                };
                let ln_num = r.new_line_no.unwrap_or(row_idx + 1);
                let ln = r
                    .new_line_no
                    .map(|n| format!("{n:>3}"))
                    .unwrap_or_else(|| "   ".to_owned());
                let fp_click = file_path.to_owned();
                let is_target = s.diff_comment_file.as_deref() == Some(file_path)
                    && s.diff_comment_line == ln_num;
                let has_cmt = queued_comments
                    .iter()
                    .any(|c| c.file == file_path && c.line == ln_num);
                lines_col = lines_col.child(
                    row()
                        .key(format!("drawer-diff-new-{row_idx}"))
                        .role("button")
                        .label(format!("Comment on line {ln_num}"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .w_full()
                        .px(8.0)
                        .py(2.0)
                        .gap(8.0)
                        .fill(if is_target {
                            t.accent_subtle
                        } else if has_cmt {
                            t.warning_subtle
                        } else {
                            bg
                        })
                        .hover(t.hover)
                        .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                            app.diff_comment_file = Some(fp_click.clone());
                            app.diff_comment_line = ln_num;
                            tx.focus("drawer-diff-comment-input", false);
                        })
                        .child(
                            text(ln)
                                .font(t.mono_xs())
                                .color(if is_target {
                                    t.accent
                                } else if has_cmt {
                                    t.warning
                                } else {
                                    t.text_faint
                                })
                                .w(22.0)
                                .align(Align::End)
                                .nowrap(),
                        )
                        .child(
                            text(prefix)
                                .font(t.mono_xs_bold())
                                .color(marker_fg)
                                .nowrap(),
                        )
                        .child(
                            text(new_text.clone())
                                .font(t.mono_xs())
                                .color(text_fg)
                                .grow(1.0)
                                .selectable(true)
                                .wrap(),
                        ),
                );
            }
        }
        diff_box = diff_box.child(lines_col);
        out = out.child(diff_box);
    }

    // GitHub-style inline diff line comment input + queued review comments composer handoff
    let target_file = s.diff_comment_file.clone().unwrap_or(active_diff_file);
    let target_line = s.diff_comment_line.max(1);
    let tf_submit = target_file.clone();
    let tf_btn = target_file.clone();

    let mut review_card = col()
        .key("drawer-diff-comment-box")
        .w_full()
        .padding(9.0)
        .gap(7.0)
        .radius(9.0)
        .continuous_corners()
        .fill(t.panel)
        .border(t.hairline_width, t.border_strong)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .gap(6.0)
                .child(
                    row()
                        .gap(5.0)
                        .grow(1.0)
                        .min_w(0.0)
                        .center_y()
                        .child(svg_icon(&icons::EDIT, 12.0, t.accent))
                        .child(
                            text(format!("{target_file}:{target_line}"))
                                .font(t.mono_xs_bold())
                                .color(t.text)
                                .truncate(),
                        ),
                )
                .child(
                    row()
                        .gap(3.0)
                        .shrink_by(0.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            "drawer-diff-line-dec",
                            "-",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| {
                                app.diff_comment_line =
                                    app.diff_comment_line.saturating_sub(1).max(1);
                            },
                        ))
                        .child(pill_button(
                            t,
                            "drawer-diff-line-inc",
                            "+",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| {
                                app.diff_comment_line =
                                    app.diff_comment_line.saturating_add(1).max(1);
                            },
                        )),
                ),
        )
        .child(
            row()
                .w_full()
                .gap(5.0)
                .center_y()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(8.0)
                        .py(5.0)
                        .radius(7.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.diff_comment_input, t.text_xs())
                                .key("drawer-diff-comment-input")
                                .label("Inline diff review comment")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder("Add inline review comment...", t.text_faint)
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.diff_comment_input
                                }))
                                .on_submit(move |app: &mut SonicLinuxApp, _tx| {
                                    let ln = app.diff_comment_line.max(1);
                                    app.add_diff_line_comment(&tf_submit, ln);
                                }),
                        ),
                )
                .child(pill_button(
                    t,
                    "drawer-diff-add-cmt-btn",
                    "Comment",
                    false,
                    false,
                    move |app: &mut SonicLinuxApp| {
                        let ln = app.diff_comment_line.max(1);
                        app.add_diff_line_comment(&tf_btn, ln);
                    },
                )),
        );

    if !queued_comments.is_empty() {
        let mut cmt_list = col().key("drawer-diff-cmt-list").w_full().gap(4.0);
        for (cidx, c) in queued_comments.iter().enumerate() {
            cmt_list = cmt_list.child(
                row()
                    .key(format!("drawer-diff-cmt-{}", c.id))
                    .w_full()
                    .px(7.0)
                    .py(5.0)
                    .gap(6.0)
                    .radius(6.0)
                    .fill(t.code_bg)
                    .border(t.hairline_width, t.warning.alpha(0.35))
                    .justify_between()
                    .center_y()
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(1.0)
                            .child(
                                text(format!("{}:{}", c.file, c.line))
                                    .font(t.mono_xs_bold())
                                    .color(t.warning)
                                    .truncate(),
                            )
                            .child(text(c.body.clone()).font(t.text_xs()).color(t.text).wrap()),
                    )
                    .child(
                        row()
                            .key(format!("drawer-diff-cmt-rm-{cidx}"))
                            .role("button")
                            .label("Remove review comment")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .padding(3.0)
                            .radius(4.0)
                            .hover(t.hover)
                            .on_press(move |app: &mut SonicLinuxApp| {
                                if let Some(thr) = app.inbox.selected_mut()
                                    && cidx < thr.diff_comments.len()
                                {
                                    thr.diff_comments.remove(cidx);
                                }
                                app.persist_sessions();
                            })
                            .child(svg_icon(&icons::CLOSE, 11.0, t.text_faint)),
                    ),
            );
        }
        review_card = review_card.child(cmt_list).child(
            row()
                .key("drawer-diff-send-cmts-row")
                .w_full()
                .justify_end()
                .child(pill_button(
                    t,
                    "drawer-diff-send-cmts-btn",
                    format!(
                        "Send Review Comments to Composer ({})",
                        queued_comments.len()
                    ),
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.send_diff_comments_to_composer(),
                )),
        );
    }

    out.child(review_card)
}

fn render_drawer_terminal(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut lines = col()
        .w_full()
        .padding(10.0)
        .gap(3.0)
        .radius(9.0)
        .continuous_corners()
        .fill(t.code_bg)
        .border(t.hairline_width, t.border_subtle);

    for line in &s.harness.terminal_lines {
        let col_fg = if line.starts_with('$') {
            t.accent
        } else if line.starts_with("stderr:") {
            t.danger
        } else {
            t.text_muted
        };
        lines = lines.child(text(line.clone()).font(t.mono_xs()).color(col_fg).wrap());
    }

    col()
        .key("drawer-body-terminal")
        .w_full()
        .gap(8.0)
        .child(
            row()
                .w_full()
                .gap(4.0)
                .flex_wrap()
                .center_y()
                .child(pill_button(
                    t,
                    "pty-preset-git",
                    "git status",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| {
                        app.run_terminal_command_str("git status --short".to_owned());
                    },
                ))
                .child(pill_button(
                    t,
                    "pty-preset-skills",
                    "npx skills list",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| {
                        app.run_npx_skills_args(vec!["list".to_owned()]);
                    },
                ))
                .child(pill_button(
                    t,
                    "pty-preset-clear",
                    "Clear",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.harness.terminal_lines.clear(),
                )),
        )
        .child(lines)
        .child(
            row()
                .w_full()
                .px(9.0)
                .py(7.0)
                .gap(7.0)
                .radius(8.0)
                .continuous_corners()
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_strong)
                .center_y()
                .child(text("$").font(t.mono_xs_bold()).color(t.accent).nowrap())
                .child(
                    text_input(&s.terminal_input, t.mono_xs())
                        .key("drawer-pty-input")
                        .label("Run command in sandbox")
                        .grow(1.0)
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder("Run command inside sandbox...", t.text_faint)
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.terminal_input
                        }))
                        .on_submit(|app: &mut SonicLinuxApp, _tx| app.submit_terminal_command()),
                ),
        )
}

fn render_drawer_diagnostics(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let open = s.harness.open_diagnostic_count();
    let mut out = col()
        .key("drawer-body-diagnostics")
        .w_full()
        .gap(8.0)
        .child(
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
                .child(
                    row()
                        .gap(4.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            "drawer-run-checks",
                            if s.checks_running {
                                "Running..."
                            } else {
                                "Run checks"
                            },
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.run_workspace_checks(),
                        ))
                        .child(pill_button(
                            t,
                            "drawer-fix-all",
                            format!("Fix ({open})"),
                            false,
                            open > 0,
                            |app: &mut SonicLinuxApp| {
                                let n = app.harness.fix_all_diagnostics();
                                app.last_notice = Some(format!("Fixed {n} diagnostics"));
                            },
                        )),
                ),
        );

    for d in &s.harness.diagnostics {
        let tone = if d.fixed {
            Tone::Success
        } else {
            d.severity.tone()
        };
        out = out.child(
            col()
                .w_full()
                .padding(8.0)
                .gap(3.0)
                .radius(8.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_subtle)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(micro_badge(
                            t,
                            if d.fixed { "Fixed" } else { d.severity.label() },
                            tone,
                        ))
                        .child(
                            text(format!("{}:{}", d.file, d.line))
                                .font(t.mono_xs())
                                .color(t.text_faint)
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
    let mut out = col().key("drawer-body-skills").w_full().gap(6.0).child(
        row()
            .w_full()
            .justify_between()
            .center_y()
            .child(
                text(format!(
                    "{} skills (~/.agents + repo)",
                    s.harness.skills.len()
                ))
                .font(t.text_2xs())
                .color(t.text_faint),
            )
            .child(
                row()
                    .gap(4.0)
                    .center_y()
                    .child(pill_button(
                        t,
                        "drawer-skills-sync",
                        "Sync",
                        false,
                        false,
                        |app: &mut SonicLinuxApp| app.rescan_skills(),
                    ))
                    .child(pill_button(
                        t,
                        "drawer-skills-open-all",
                        "Manage",
                        false,
                        false,
                        |app: &mut SonicLinuxApp| app.set_center_view(CenterView::Skills),
                    )),
            ),
    );
    for (idx, sk) in s.harness.skills.iter().enumerate().take(24) {
        let sk_id = sk.id.clone();
        out = out.child(
            row()
                .w_full()
                .px(8.0)
                .py(7.0)
                .gap(6.0)
                .radius(8.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_subtle)
                .justify_between()
                .center_y()
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            row()
                                .gap(5.0)
                                .center_y()
                                .child(status_dot(t, sk.trust.tone(), 5.5))
                                .child(
                                    text(format!("/{}", sk.id))
                                        .font(t.mono_xs_bold())
                                        .color(t.text)
                                        .truncate(),
                                )
                                .child(micro_badge(t, sk.origin_badge.clone(), Tone::Neutral)),
                        )
                        .child(
                            text(sk.description.clone())
                                .font(t.text_2xs())
                                .color(t.text_faint)
                                .truncate(),
                        ),
                )
                .child(
                    row()
                        .gap(3.0)
                        .shrink_by(0.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            format!("drawer-skill-use-{idx}"),
                            "/",
                            false,
                            false,
                            move |app: &mut SonicLinuxApp| app.invoke_skill_in_composer(&sk_id),
                        ))
                        .child(pill_button(
                            t,
                            format!("drawer-skill-tog-{idx}"),
                            if sk.enabled { "On" } else { "Off" },
                            sk.enabled,
                            false,
                            move |app: &mut SonicLinuxApp| app.harness.toggle_skill(idx),
                        )),
                ),
        );
    }
    out
}

fn render_drawer_sandbox(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let caps = s.active_capabilities();
    let chain_ok = s.harness.audit_log.verify_chain();

    let mut out = col().key("drawer-body-sandbox").w_full().gap(8.0).child(
        col()
            .w_full()
            .padding(9.0)
            .gap(5.0)
            .radius(8.0)
            .fill(t.code_bg)
            .border(t.hairline_width, t.border_subtle)
            .child(kv_pair(
                t,
                "Profile",
                caps.profile.label(),
                caps.profile.tone(),
            ))
            .child(kv_pair(
                t,
                "Audit chain",
                if chain_ok {
                    "SHA-256 valid"
                } else {
                    "Tampered"
                },
                if chain_ok {
                    Tone::Success
                } else {
                    Tone::Danger
                },
            ))
            .child(kv_pair(
                t,
                "Limits",
                &format!(
                    "{}GiB · {}% CPU",
                    s.config.sandbox.memory_limit_gib, s.config.sandbox.cpu_limit_pct
                ),
                Tone::Info,
            )),
    );

    for entry in s.harness.audit_log.entries().iter().rev().take(6) {
        out = out.child(
            row()
                .w_full()
                .px(8.0)
                .py(6.0)
                .gap(6.0)
                .radius(7.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_subtle)
                .justify_between()
                .center_y()
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(1.0)
                        .child(
                            text(format!("#{} {}", entry.seq, entry.action))
                                .font(t.mono_xs_bold())
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(format!("{} · {}", entry.target, &entry.hash[..10]))
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .truncate(),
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

    out
}
