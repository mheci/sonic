//! View 2: Git Worktrees & Split Diff (Codex / Antigravity style) — active worktrees list,
//! parallel multi-agent thread status cards sharing KV prefix, native side-by-side split diff viewer,
//! and stage/commit bar.

use rune::{Align, El, ScrollSpec, col, edit_access, row, text, text_input};
use sonic_agent::{DiffLineKind, FileChangeKind, ThreadState};
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};

use crate::state::SonicApp;
use crate::theme_tokens::{ResolvedTheme, badge, button_el, card, divider, section_header};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(section_header(
            t,
            "Git Worktrees & Split Diff",
            Some(
                "Isolated parallel agent branches sharing a single KV prefix cache slot".to_owned(),
            ),
        ))
        .child(
            row()
                .gap(6.0)
                .center_y()
                .child(
                    text_input(&s.new_worktree_name, t.sm())
                        .key("wt-new-name-input")
                        .label("New worktree branch name")
                        .single_line()
                        .w(180.0)
                        .h(30.0)
                        .px(8.0)
                        .radius(t.radius(RadiusToken::Md))
                        .fill(t.code_bg)
                        .border(1.0, t.border)
                        .color(t.text)
                        .placeholder("New worktree slug...", t.text_muted)
                        .on_edit(edit_access(|app: &mut SonicApp| &mut app.new_worktree_name)),
                )
                .child(button_el(
                    t,
                    "wt-create-btn",
                    "+ Create Worktree",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.create_worktree_action(),
                )),
        );

    // Top 2-column grid: Active Worktrees + Parallel Multi-Agent Thread Cards
    let mut wt_list = col().w_full().gap(6.0);
    for (idx, wt) in s.worktrees.iter().enumerate() {
        let active = idx == s.active_worktree_idx;
        wt_list = wt_list.child(
            row()
                .key(format!("wt-item-{idx}"))
                .w_full()
                .px(10.0)
                .py(7.0)
                .gap(8.0)
                .center_y()
                .justify_between()
                .radius(t.radius(RadiusToken::Md))
                .fill(if active {
                    t.accent_subtle
                } else {
                    t.surface_elevated
                })
                .border(1.0, if active { t.accent } else { t.border })
                .on_press(move |app: &mut SonicApp| app.active_worktree_idx = idx)
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(
                                    text(wt.branch.clone())
                                        .font(t.mono_sm_bold())
                                        .color(if active { t.accent } else { t.text })
                                        .truncate(),
                                )
                                .child(badge(
                                    t,
                                    if wt.is_dirty { "DIRTY" } else { "CLEAN" },
                                    if wt.is_dirty {
                                        ToneToken::Warning
                                    } else {
                                        ToneToken::Success
                                    },
                                )),
                        )
                        .child(
                            text(format!(
                                "HEAD {} • {}",
                                &wt.head_commit[..wt.head_commit.len().min(7)],
                                wt.path.display()
                            ))
                            .font(t.mono_xs())
                            .color(t.text_muted)
                            .truncate(),
                        ),
                )
                .child(
                    row()
                        .gap(4.0)
                        .child(button_el(
                            t,
                            format!("wt-merge-{idx}"),
                            "Merge",
                            ButtonVariant::Ghost,
                            false,
                            move |app: &mut SonicApp| {
                                if let Some(w) = app.worktrees.get(idx) {
                                    app.worktree_notice = Some(format!(
                                        "Prepared fast-forward merge of `{}` -> main",
                                        w.branch
                                    ));
                                }
                            },
                        ))
                        .child(button_el(
                            t,
                            format!("wt-rebase-{idx}"),
                            "Rebase",
                            ButtonVariant::Ghost,
                            false,
                            move |app: &mut SonicApp| {
                                if let Some(w) = app.worktrees.get(idx) {
                                    app.worktree_notice =
                                        Some(format!("Rebased `{}` cleanly atop main", w.branch));
                                }
                            },
                        )),
                ),
        );
    }

    let mut threads_col = col().w_full().gap(6.0);
    for thr in &s.parallel_threads {
        let (st_label, st_tone) = match thr.state {
            ThreadState::Running => ("RUNNING", ToneToken::Accent),
            ThreadState::Completed => ("DONE", ToneToken::Success),
            ThreadState::Queued | ThreadState::CreatingWorktree => ("QUEUED", ToneToken::Muted),
            ThreadState::Failed => ("FAILED", ToneToken::Danger),
            ThreadState::Cancelled => ("CANCELLED", ToneToken::Warning),
        };
        threads_col = threads_col.child(
            col()
                .w_full()
                .padding(8.0)
                .gap(4.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.surface_elevated)
                .border(1.0, t.border)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(text(thr.name.clone()).font(t.sm_bold()).color(t.text))
                                .child(badge(t, thr.branch.clone(), ToneToken::Default)),
                        )
                        .child(badge(t, st_label, st_tone)),
                )
                .child(
                    text(thr.summary.clone())
                        .font(t.xs())
                        .color(t.text_muted)
                        .wrap(),
                )
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .child(
                            text(format!("KV Slot: {}", thr.kv_prefix_slot))
                                .font(t.mono_xs())
                                .color(t.accent_secondary),
                        )
                        .child(
                            text(format!(
                                "{} steps • {:.1} tok/s",
                                thr.steps, thr.tok_per_sec
                            ))
                            .font(t.mono_xs())
                            .color(t.success),
                        ),
                ),
        );
    }

    let top_grid = row()
        .w_full()
        .gap(12.0)
        .items_start()
        .child(
            card(t, false)
                .grow(1.0)
                .min_w(0.0)
                .child(
                    text("ACTIVE WORKTREES")
                        .font(t.xs_bold())
                        .color(t.text_muted),
                )
                .child(wt_list),
        )
        .child(
            card(t, false)
                .grow(1.0)
                .min_w(0.0)
                .child(
                    text("PARALLEL AGENT THREADS (SHARED KV PREFIX)")
                        .font(t.xs_bold())
                        .color(t.text_muted),
                )
                .child(threads_col),
        );

    // File diff selector tabs
    let mut file_tabs = row().w_full().gap(6.0).flex_wrap().center_y();
    for (idx, diff) in s.file_diffs.iter().enumerate() {
        let active = idx == s.selected_diff_idx;
        let kind_str = match diff.status {
            FileChangeKind::Added => "A",
            FileChangeKind::Modified => "M",
            FileChangeKind::Deleted => "D",
            FileChangeKind::Renamed => "R",
            FileChangeKind::Untracked => "?",
        };
        file_tabs = file_tabs.child(
            row()
                .key(format!("diff-file-{idx}"))
                .px(10.0)
                .py(5.0)
                .gap(6.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(if active {
                    t.accent_subtle
                } else {
                    t.surface_elevated
                })
                .border(1.0, if active { t.accent } else { t.border })
                .on_press(move |app: &mut SonicApp| app.selected_diff_idx = idx)
                .child(badge(t, kind_str, ToneToken::Accent))
                .child(text(diff.new_path.clone()).font(t.mono_xs()).color(t.text))
                .child(
                    text(format!("+{}", diff.additions))
                        .font(t.mono_xs())
                        .color(t.success),
                )
                .child(
                    text(format!("-{}", diff.deletions))
                        .font(t.mono_xs())
                        .color(t.danger),
                ),
        );
    }

    // Native side-by-side Split Diff Viewer styled with ThemeSheet diff_add / diff_del
    let mut diff_body = col()
        .w_full()
        .radius(t.radius(RadiusToken::Md))
        .fill(t.code_bg)
        .border(1.0, t.border);

    if let Some(file_diff) = s.file_diffs.get(s.selected_diff_idx) {
        for hunk in &file_diff.hunks {
            diff_body = diff_body.child(
                row()
                    .w_full()
                    .px(10.0)
                    .py(4.0)
                    .fill(t.surface_elevated)
                    .border_sides([0.0, 0.0, 1.0, 0.0], t.border)
                    .child(text(hunk.header.clone()).font(t.mono_xs()).color(t.accent)),
            );

            for sr in &hunk.split_rows {
                let is_removed = sr.old_text.is_some()
                    && (sr.kind == DiffLineKind::Removed
                        || (sr.kind == DiffLineKind::Added && sr.old_text != sr.new_text));
                let is_added = sr.new_text.is_some()
                    && (sr.kind == DiffLineKind::Added
                        || (sr.kind == DiffLineKind::Removed && sr.old_text != sr.new_text));
                let left_bg = if is_removed { t.diff_del } else { t.code_bg };
                let right_bg = if is_added { t.diff_add } else { t.code_bg };
                let left_num = sr
                    .old_line_no
                    .map(|n| format!("{n:>3}"))
                    .unwrap_or_else(|| "   ".to_owned());
                let right_num = sr
                    .new_line_no
                    .map(|n| format!("{n:>3}"))
                    .unwrap_or_else(|| "   ".to_owned());

                let left_cell = row()
                    .grow(1.0)
                    .min_w(0.0)
                    .px(8.0)
                    .py(3.0)
                    .gap(8.0)
                    .fill(left_bg)
                    .border_sides([0.0, 1.0, 0.0, 0.0], t.border.alpha(0.6))
                    .child(
                        text(left_num)
                            .font(t.mono_xs())
                            .color(t.text_muted.alpha(0.7))
                            .w(24.0)
                            .align(Align::End)
                            .nowrap(),
                    )
                    .child(
                        text(sr.old_text.clone().unwrap_or_default())
                            .font(t.mono_xs())
                            .color(if is_removed { t.danger } else { t.text })
                            .grow(1.0)
                            .truncate(),
                    );

                let right_cell = row()
                    .grow(1.0)
                    .min_w(0.0)
                    .px(8.0)
                    .py(3.0)
                    .gap(8.0)
                    .fill(right_bg)
                    .child(
                        text(right_num)
                            .font(t.mono_xs())
                            .color(t.text_muted.alpha(0.7))
                            .w(24.0)
                            .align(Align::End)
                            .nowrap(),
                    )
                    .child(
                        text(sr.new_text.clone().unwrap_or_default())
                            .font(t.mono_xs())
                            .color(if is_added { t.success } else { t.text })
                            .grow(1.0)
                            .truncate(),
                    );

                diff_body = diff_body.child(row().w_full().child(left_cell).child(right_cell));
            }
        }
    }

    // Stage & commit bar
    let commit_bar = card(t, false).child(
        row()
            .w_full()
            .gap(8.0)
            .center_y()
            .child(
                text_input(&s.commit_msg, t.sm())
                    .key("wt-commit-input")
                    .label("Worktree commit message")
                    .single_line()
                    .grow(1.0)
                    .h(32.0)
                    .px(10.0)
                    .radius(t.radius(RadiusToken::Md))
                    .fill(t.code_bg)
                    .border(1.0, t.border)
                    .color(t.text)
                    .placeholder("Commit message for active worktree...", t.text_muted)
                    .on_edit(edit_access(|app: &mut SonicApp| &mut app.commit_msg)),
            )
            .child(button_el(
                t,
                "wt-stage-commit-btn",
                "Stage & Commit",
                ButtonVariant::Primary,
                false,
                |app: &mut SonicApp| app.stage_and_commit_action(),
            )),
    );

    let mut content = col()
        .w_full()
        .gap(12.0)
        .child(top_grid)
        .child(
            card(t, false)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text("SIDE-BY-SIDE SPLIT DIFF")
                                .font(t.xs_bold())
                                .color(t.text_muted),
                        )
                        .child(badge(t, "Old vs Working Tree", ToneToken::Muted)),
                )
                .child(file_tabs)
                .child(diff_body),
        )
        .child(commit_bar);

    if let Some(msg) = &s.worktree_notice {
        content = content.child(
            row()
                .w_full()
                .px(10.0)
                .py(6.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.success_subtle)
                .border(1.0, t.success.alpha(0.45))
                .child(text(msg.clone()).font(t.sm()).color(t.success)),
        );
    }

    col()
        .key("view-worktrees")
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .child(header)
        .child(divider(t))
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .child(content),
        )
}
