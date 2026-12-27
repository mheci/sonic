//! Center Session Canvas — Exact `opencode-desktop` minimalist craft:
//! - Calm Home Landing view: vast quiet `#111317` canvas, geometric pixel `sonic` watermark,
//!   single clean rounded composer (`Ask anything, / for commands, @ for context...`),
//!   quiet bottom bar (`+`, `Build ⌄`, `Local / gemma-4-e4b ⌄`, `↑`), and subtle workspace footer
//! - Active Session Timeline: centered narrow reading column, clean user message card,
//!   understated collapsible `Thinking` & tool rows, canvas-native assistant prose,
//!   calm non-blocking inline approval bar (only when `NeedsMe`), and the same minimalist composer

use rune::{Color, El, ScrollSpec, col, edit_access, el, row, text, text_input};

use crate::inbox::{PendingApproval, TimelineEntry, TimelineEntryKind};
use crate::state::{DrawerTab, SonicLinuxApp};
use crate::theme::{SonicTokens, Tone, ghost_button, pill_button, status_dot};

#[must_use]
pub fn render_session_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    if s.home_landing {
        return render_home_landing(s, t);
    }

    let mut stream = col().w_full().max_w(740.0).px(24.0).py(20.0).gap(14.0);

    if let Some(notice) = &s.last_notice {
        stream = stream.child(
            row()
                .w_full()
                .px(12.0)
                .py(7.0)
                .radius(8.0)
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_subtle)
                .justify_between()
                .center_y()
                .child(text(notice.clone()).font(t.text_xs()).color(t.text))
                .child(ghost_button(
                    t,
                    "dismiss-notice",
                    "×",
                    Tone::Neutral,
                    |app: &mut SonicLinuxApp| app.last_notice = None,
                )),
        );
    }

    let pending_approval = s
        .inbox
        .selected()
        .and_then(|thr| thr.pending_approval.clone());

    if let Some(thr) = s.inbox.selected() {
        for entry in &thr.timeline {
            stream = stream.child(render_timeline_entry(t, entry, &thr.model));
        }
    }

    let timeline_scroll = col()
        .key("session-timeline-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::stick_bottom())
        .child(row().w_full().center().child(stream));

    let mut view = col()
        .key("view-session")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(timeline_scroll);

    if let Some(req) = pending_approval {
        view = view.child(
            row()
                .w_full()
                .center()
                .px(24.0)
                .pb(8.0)
                .child(render_inline_approval_dock(t, &req)),
        );
    }

    view.child(
        row()
            .w_full()
            .center()
            .px(24.0)
            .pb(18.0)
            .pt(6.0)
            .child(render_clean_composer(s, t, 740.0)),
    )
}

/// Serene `opencode-desktop` landing screen: centered geometric `sonic` watermark +
/// clean floating composer + workspace path footer.
fn render_home_landing(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let ws_name = s
        .workspace_root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sonic")
        .to_owned();
    let ws_path = s.workspace_root.display().to_string();

    let workspace_footer = row()
        .w_full()
        .max_w(680.0)
        .px(4.0)
        .pt(10.0)
        .justify_between()
        .center_y()
        .child(
            row()
                .gap(7.0)
                .center_y()
                .child(
                    row()
                        .size(18.0, 18.0)
                        .radius(5.0)
                        .fill(t.accent.alpha(0.18))
                        .center()
                        .child(text("S").font(t.mono_xs_bold()).color(t.accent).nowrap()),
                )
                .child(
                    text(format!("{ws_name} ⌄"))
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
        .child(
            text(ws_path)
                .font(t.mono_xs())
                .color(t.text_muted.alpha(0.65))
                .truncate(),
        );

    col()
        .key("view-session")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .px(28.0)
        .center()
        .child(
            col()
                .w_full()
                .max_w(680.0)
                .pb(64.0)
                .gap(26.0)
                .child(row().w_full().center().child(render_pixel_wordmark(t)))
                .child(
                    col()
                        .w_full()
                        .child(render_clean_composer(s, t, 680.0))
                        .child(workspace_footer),
                ),
        )
}

/// Crisp geometric 5-row block-pixel `sonic` watermark (matching `opencode-desktop`'s iconic
/// understated geometric wordmark).
fn render_pixel_wordmark(t: &SonicTokens) -> El {
    // 5 rows x 21 columns: s (4) . o (4) . n (4) . i (1) . c (4)
    const ROWS: [&str; 5] = [
        "####.####.####.#.####",
        "#....#..#.#..#...#...",
        "####.#..#.#..#.#.#...",
        "...#.#..#.#..#.#.#...",
        "####.####.#..#.#.####",
    ];
    let cell = 14.0;

    let mut grid = col().key("sonic-pixel-wordmark").gap(0.0);
    for line in ROWS {
        let mut r = row().gap(0.0);
        for ch in line.chars() {
            let fill = if ch == '#' {
                t.watermark
            } else {
                Color::TRANSPARENT
            };
            r = r.child(el().size(cell, cell).fill(fill));
        }
        grid = grid.child(r);
    }
    grid
}

fn render_clean_composer(s: &SonicLinuxApp, t: &SonicTokens, max_width: f32) -> El {
    let model_short = s.active_model().split(' ').next().unwrap_or("gemma-4-e4b");

    let mut box_col = col()
        .key("sonic-composer-dock")
        .w_full()
        .max_w(max_width)
        .px(14.0)
        .py(12.0)
        .gap(10.0)
        .radius(12.0)
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_subtle);

    // Removable `@` context chips only appear when explicitly attached
    if !s.context_pills.is_empty() {
        let mut ctx_row = row().w_full().gap(5.0).flex_wrap().center_y();
        for pill in &s.context_pills {
            let p_rm = pill.clone();
            ctx_row = ctx_row.child(
                row()
                    .key(format!("ctx-pill-{pill}"))
                    .role("button")
                    .label(format!("Remove {pill}"))
                    .focusable(true)
                    .px(7.0)
                    .py(2.5)
                    .gap(4.0)
                    .radius(5.0)
                    .fill(t.panel)
                    .border(t.hairline_width, t.border_subtle)
                    .hover(t.hover)
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp| app.remove_context_pill(&p_rm))
                    .child(text(pill.clone()).font(t.mono_xs()).color(t.text_muted))
                    .child(text("×").font(t.mono_xs()).color(t.text_muted)),
            );
        }
        box_col = box_col.child(ctx_row);
    }

    let input = text_input(&s.composer, t.text_body())
        .key("sonic-composer-input")
        .label("Session prompt composer")
        .w_full()
        .min_h(34.0)
        .px(2.0)
        .py(2.0)
        .fill(Color::TRANSPARENT)
        .color(t.text)
        .placeholder(
            s.locale.label_composer_placeholder(),
            t.text_muted.alpha(0.75),
        )
        .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.composer))
        .on_submit(|app: &mut SonicLinuxApp, _tx| app.submit_composer());

    // Exact opencode-desktop bottom composer toolbar:
    // Left: `+`  `Build ⌄`  `Local / gemma-4-e4b ⌄`
    // Right: subtle effort/sandbox  +  monochrome square `↑` button
    let left_controls = row()
        .gap(10.0)
        .center_y()
        .child(
            row()
                .key("chip-at-file")
                .role("button")
                .label("Attach context file")
                .focusable(true)
                .px(5.0)
                .py(3.0)
                .radius(6.0)
                .hover(t.hover)
                .center()
                .on_press(|app: &mut SonicLinuxApp| {
                    app.add_context_pill("@crates/sonic-desktop/src/lib.rs");
                })
                .child(text("+").font(t.text_body()).color(t.text_muted).nowrap()),
        )
        .child(
            row()
                .key("picker-autonomy")
                .role("button")
                .label("Cycle mode")
                .focusable(true)
                .px(6.0)
                .py(3.0)
                .radius(6.0)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.cycle_autonomy())
                .child(
                    text(format!("{} ⌄", s.autonomy.label()))
                        .font(t.text_sm())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
        .child(
            row()
                .key("picker-model")
                .role("button")
                .label("Cycle local model")
                .focusable(true)
                .px(6.0)
                .py(3.0)
                .gap(4.0)
                .radius(6.0)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.cycle_model())
                .child(
                    text("Local /")
                        .font(t.text_sm())
                        .color(t.text_muted.alpha(0.75))
                        .nowrap(),
                )
                .child(
                    text(format!("{model_short} ⌄"))
                        .font(t.text_sm())
                        .color(t.text)
                        .nowrap(),
                ),
        );

    let has_text = !s.composer.text.trim().is_empty();
    let right_controls = row()
        .gap(8.0)
        .center_y()
        .child(
            row()
                .key("picker-effort")
                .role("button")
                .label("Cycle reasoning effort")
                .focusable(true)
                .px(6.0)
                .py(3.0)
                .radius(6.0)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.cycle_effort())
                .child(
                    text(s.reasoning_effort.label())
                        .font(t.text_xs())
                        .color(t.text_muted.alpha(0.7))
                        .nowrap(),
                ),
        )
        .child(
            row()
                .key("composer-send-btn")
                .role("button")
                .label("Send message")
                .focusable(true)
                .size(28.0, 28.0)
                .radius(7.0)
                .fill(if has_text { t.text } else { t.send_bg })
                .hover(t.text)
                .center()
                .on_press(|app: &mut SonicLinuxApp| app.submit_composer())
                .child(text("↑").font(t.text_sm_bold()).color(t.send_fg).nowrap()),
        );

    let toolbar = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(left_controls)
        .child(right_controls);

    box_col.child(input).child(toolbar)
}

fn render_inline_approval_dock(t: &SonicTokens, req: &PendingApproval) -> El {
    col()
        .key("inline-approval-dock")
        .w_full()
        .max_w(740.0)
        .padding(12.0)
        .gap(8.0)
        .radius(10.0)
        .fill(t.composer_bg)
        .border(t.hairline_width, t.warning.alpha(0.45))
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(7.0)
                        .center_y()
                        .child(status_dot(t, Tone::Warning, 7.0))
                        .child(
                            text(req.action_label.clone())
                                .font(t.text_xs_bold())
                                .color(t.text),
                        ),
                )
                .child(
                    text(req.risk_level.clone())
                        .font(t.mono_xs())
                        .color(t.warning),
                ),
        )
        .child(
            col()
                .w_full()
                .px(9.0)
                .py(6.0)
                .radius(6.0)
                .fill(t.panel)
                .child(
                    text(req.command_preview.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .wrap(),
                ),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text(req.scope.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted.alpha(0.75)),
                )
                .child(
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            "approval-deny",
                            "Deny",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.deny_pending(),
                        ))
                        .child(pill_button(
                            t,
                            "approval-once",
                            "Approve once",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.approve_pending(false),
                        ))
                        .child(pill_button(
                            t,
                            "approval-session",
                            "Allow session",
                            false,
                            true,
                            |app: &mut SonicLinuxApp| app.approve_pending(true),
                        )),
                ),
        )
}

fn render_timeline_entry(t: &SonicTokens, entry: &TimelineEntry, model: &str) -> El {
    let eid = entry.id.clone();

    match &entry.kind {
        TimelineEntryKind::UserPrompt => col()
            .key(format!("tl-user-{eid}"))
            .w_full()
            .px(14.0)
            .py(11.0)
            .gap(4.0)
            .radius(10.0)
            .fill(t.composer_bg)
            .border(t.hairline_width, t.border_subtle)
            .child(
                text(entry.body.clone())
                    .font(t.text_body())
                    .color(t.text)
                    .wrap(),
            ),

        TimelineEntryKind::AssistantReply => col()
            .key(format!("tl-asst-{eid}"))
            .w_full()
            .px(4.0)
            .py(4.0)
            .gap(6.0)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(
                        text(model.split(' ').next().unwrap_or(model))
                            .font(t.mono_xs())
                            .color(t.text_muted.alpha(0.75)),
                    )
                    .child(
                        text(entry.timestamp.clone())
                            .font(t.mono_xs())
                            .color(t.text_muted.alpha(0.6)),
                    ),
            )
            .child(
                text(entry.body.clone())
                    .font(t.text_body())
                    .color(t.text)
                    .wrap(),
            ),

        TimelineEntryKind::Reasoning {
            duration_ms,
            summary,
        } => {
            let chevron = if entry.collapsed { "▸" } else { "▾" };
            let eid_press = eid.clone();
            let mut body_col = col().grow(1.0).min_w(0.0).px(10.0).py(4.0).gap(4.0).child(
                row()
                    .role("button")
                    .label("Toggle reasoning")
                    .focusable(true)
                    .w_full()
                    .justify_between()
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp| app.toggle_timeline_entry(&eid_press))
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .grow(1.0)
                            .min_w(0.0)
                            .child(text(chevron).font(t.mono_xs()).color(t.text_muted))
                            .child(text("Thinking").font(t.text_xs()).color(t.text_muted))
                            .child(
                                text(summary.clone())
                                    .font(t.text_xs())
                                    .color(t.text_muted.alpha(0.7))
                                    .truncate(),
                            ),
                    )
                    .child(
                        text(format!("{duration_ms}ms"))
                            .font(t.mono_xs())
                            .color(t.text_muted.alpha(0.65))
                            .nowrap(),
                    ),
            );
            if !entry.collapsed {
                body_col = body_col.child(
                    text(entry.body.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .wrap(),
                );
            }
            row()
                .key(format!("tl-reason-{eid}"))
                .w_full()
                .child(el().w(1.5).h_full().fill(t.border_subtle))
                .child(body_col)
        }

        TimelineEntryKind::ToolCall {
            tool_name,
            target,
            exit_ok,
            duration_ms,
        } => {
            let chevron = if entry.collapsed { "▸" } else { "▾" };
            let tone = if *exit_ok {
                Tone::Success
            } else {
                Tone::Danger
            };
            let eid_press = eid.clone();
            let mut body_col = col().grow(1.0).min_w(0.0).px(10.0).py(5.0).gap(4.0).child(
                row()
                    .role("button")
                    .label("Toggle tool output")
                    .focusable(true)
                    .w_full()
                    .justify_between()
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp| app.toggle_timeline_entry(&eid_press))
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .grow(1.0)
                            .min_w(0.0)
                            .child(text(chevron).font(t.mono_xs()).color(t.text_muted))
                            .child(status_dot(t, tone, 5.0))
                            .child(
                                text(tool_name.clone())
                                    .font(t.mono_xs())
                                    .color(t.text_muted),
                            )
                            .child(
                                text(target.clone())
                                    .font(t.mono_xs())
                                    .color(t.text)
                                    .truncate(),
                            ),
                    )
                    .child(
                        text(format!("{duration_ms}ms"))
                            .font(t.mono_xs())
                            .color(t.text_muted.alpha(0.65))
                            .nowrap(),
                    ),
            );
            if !entry.collapsed {
                body_col = body_col.child(
                    col()
                        .w_full()
                        .px(8.0)
                        .py(6.0)
                        .radius(6.0)
                        .fill(t.code_bg)
                        .child(
                            text(entry.body.clone())
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .wrap(),
                        ),
                );
            }
            row()
                .key(format!("tl-tool-{eid}"))
                .w_full()
                .child(el().w(1.5).h_full().fill(t.border_subtle))
                .child(body_col)
        }

        TimelineEntryKind::DiffSummary {
            files_changed,
            insertions,
            deletions,
        } => row()
            .key(format!("tl-diff-{eid}"))
            .w_full()
            .px(10.0)
            .py(7.0)
            .gap(8.0)
            .radius(8.0)
            .fill(t.composer_bg)
            .border(t.hairline_width, t.border_subtle)
            .justify_between()
            .center_y()
            .child(
                text(format!(
                    "Diff · {files_changed} files  +{insertions} -{deletions}  · {}",
                    entry.body
                ))
                .font(t.mono_xs())
                .color(t.text_muted)
                .grow(1.0)
                .min_w(0.0)
                .truncate(),
            )
            .child(ghost_button(
                t,
                format!("open-diff-{eid}"),
                "Inspect",
                Tone::Neutral,
                |app: &mut SonicLinuxApp| app.open_drawer_tab(DrawerTab::Diff),
            )),

        TimelineEntryKind::DiagnosticEvent {
            source,
            errors,
            warnings,
        } => {
            let tone = if *errors > 0 {
                Tone::Danger
            } else if *warnings > 0 {
                Tone::Warning
            } else {
                Tone::Success
            };
            row()
                .key(format!("tl-diag-{eid}"))
                .w_full()
                .px(10.0)
                .py(7.0)
                .gap(8.0)
                .radius(8.0)
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_subtle)
                .justify_between()
                .center_y()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(6.0)
                        .center_y()
                        .child(status_dot(t, tone, 5.0))
                        .child(text(source.clone()).font(t.mono_xs()).color(t.text))
                        .child(
                            text(entry.body.clone())
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .truncate(),
                        ),
                )
                .child(ghost_button(
                    t,
                    format!("open-diag-{eid}"),
                    "Diagnostics",
                    Tone::Neutral,
                    |app: &mut SonicLinuxApp| app.open_drawer_tab(DrawerTab::Diagnostics),
                ))
        }
    }
}
