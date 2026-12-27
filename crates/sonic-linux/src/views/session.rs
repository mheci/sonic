//! Center Session Timeline & Docked Composer (`opencode-desktop` aesthetic):
//! - Spacious chronological stream with compact collapsible Reasoning, ToolCall,
//!   DiffSummary, and DiagnosticEvent rows
//! - Crisp bordered bottom composer bar with `@` mentions, `/` slash commands,
//!   model / sub-agent / sandbox / autonomy pickers, and keyboard shortcut hints

use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};

use crate::inbox::{TimelineEntry, TimelineEntryKind};
use crate::state::{DrawerTab, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, ghost_button, hairline_h, micro_badge, pill_button, status_dot,
};

#[must_use]
pub fn render_session_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut stream = col().w_full().px(20.0).py(14.0).gap(10.0);

    if let Some(notice) = &s.last_notice {
        stream = stream.child(
            row()
                .w_full()
                .px(10.0)
                .py(6.0)
                .radius(t.radius_md)
                .fill(t.accent_subtle)
                .border(t.hairline_width, t.accent.alpha(0.45))
                .justify_between()
                .center_y()
                .child(text(notice.clone()).font(t.text_xs_bold()).color(t.accent))
                .child(ghost_button(
                    t,
                    "dismiss-notice",
                    "×",
                    Tone::Accent,
                    |app: &mut SonicLinuxApp| app.last_notice = None,
                )),
        );
    }

    if let Some(thr) = s.inbox.selected() {
        for entry in &thr.timeline {
            stream = stream.child(render_timeline_entry(t, entry));
        }
    }

    let timeline_scroll = col()
        .key("session-timeline-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::stick_bottom())
        .child(stream);

    let composer = render_docked_composer(s, t);

    col()
        .key("view-session")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(timeline_scroll)
        .child(hairline_h(t))
        .child(composer)
}

fn render_timeline_entry(t: &SonicTokens, entry: &TimelineEntry) -> El {
    let eid = entry.id.clone();

    match &entry.kind {
        TimelineEntryKind::UserPrompt => col()
            .key(format!("tl-user-{eid}"))
            .w_full()
            .padding(12.0)
            .gap(4.0)
            .radius(t.radius_lg)
            .fill(t.card)
            .border(t.hairline_width, t.hairline)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(micro_badge(t, "YOU", Tone::Accent))
                    .child(
                        text(entry.timestamp.clone())
                            .font(t.mono_xs())
                            .color(t.text_muted),
                    ),
            )
            .child(
                text(entry.body.clone())
                    .font(t.text_body())
                    .color(t.text)
                    .wrap(),
            ),

        TimelineEntryKind::AssistantReply => col()
            .key(format!("tl-asst-{eid}"))
            .w_full()
            .padding(12.0)
            .gap(6.0)
            .radius(t.radius_lg)
            .fill(t.canvas)
            .border(t.hairline_width, t.hairline)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .child(status_dot(t, Tone::Accent, 7.0))
                            .child(text("SONIC").font(t.mono_xs_bold()).color(t.text)),
                    )
                    .child(
                        text(entry.timestamp.clone())
                            .font(t.mono_xs())
                            .color(t.text_muted),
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
            let mut box_el = col()
                .key(format!("tl-reason-{eid}"))
                .w_full()
                .px(10.0)
                .py(7.0)
                .gap(5.0)
                .radius(t.radius_md)
                .fill(t.sidebar)
                .border(t.hairline_width, t.hairline)
                .child(
                    row()
                        .role("button")
                        .label("Toggle reasoning")
                        .focusable(true)
                        .w_full()
                        .justify_between()
                        .center_y()
                        .on_press(move |app: &mut SonicLinuxApp| app.toggle_timeline_entry(&eid))
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(text(chevron).font(t.mono_xs()).color(t.text_muted))
                                .child(micro_badge(t, "THINK", Tone::Neutral))
                                .child(
                                    text(summary.clone())
                                        .font(t.text_xs())
                                        .color(t.text_muted)
                                        .truncate(),
                                ),
                        )
                        .child(
                            text(format!("{duration_ms}ms"))
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .nowrap(),
                        ),
                );
            if !entry.collapsed {
                box_el = box_el.child(
                    text(entry.body.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .wrap(),
                );
            }
            box_el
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
            let mut box_el = col()
                .key(format!("tl-tool-{eid}"))
                .w_full()
                .px(10.0)
                .py(7.0)
                .gap(5.0)
                .radius(t.radius_md)
                .fill(t.code_bg)
                .border(t.hairline_width, t.hairline)
                .child(
                    row()
                        .role("button")
                        .label("Toggle tool output")
                        .focusable(true)
                        .w_full()
                        .justify_between()
                        .center_y()
                        .on_press(move |app: &mut SonicLinuxApp| app.toggle_timeline_entry(&eid))
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(text(chevron).font(t.mono_xs()).color(t.text_muted))
                                .child(micro_badge(t, tool_name, tone))
                                .child(
                                    text(target.clone())
                                        .font(t.mono_xs())
                                        .color(t.text)
                                        .truncate(),
                                ),
                        )
                        .child(
                            text(format!(
                                "{} · {duration_ms}ms",
                                if *exit_ok { "ok" } else { "err" }
                            ))
                            .font(t.mono_xs())
                            .color(t.tone_fg(tone))
                            .nowrap(),
                        ),
                );
            if !entry.collapsed {
                box_el = box_el.child(
                    text(entry.body.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .wrap(),
                );
            }
            box_el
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
            .radius(t.radius_md)
            .fill(t.sidebar)
            .border(t.hairline_width, t.hairline)
            .justify_between()
            .center_y()
            .child(
                row()
                    .gap(6.0)
                    .center_y()
                    .child(micro_badge(t, "DIFF", Tone::Info))
                    .child(
                        text(format!(
                            "{files_changed} files  +{insertions} -{deletions}  · {}",
                            entry.body
                        ))
                        .font(t.mono_xs())
                        .color(t.text)
                        .truncate(),
                    ),
            )
            .child(ghost_button(
                t,
                format!("open-diff-{eid}"),
                "Inspect",
                Tone::Accent,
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
                .radius(t.radius_md)
                .fill(t.sidebar)
                .border(t.hairline_width, t.hairline)
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(micro_badge(t, source, tone))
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
                    Tone::Accent,
                    |app: &mut SonicLinuxApp| app.open_drawer_tab(DrawerTab::Diagnostics),
                ))
        }
    }
}

fn render_docked_composer(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    // Quick `@` mention & `/` slash command chips
    let quick_chips = row()
        .w_full()
        .gap(4.0)
        .flex_wrap()
        .center_y()
        .child(ghost_button(
            t,
            "chip-at-file",
            "@file",
            Tone::Info,
            |app: &mut SonicLinuxApp| app.insert_composer_token("@crates/sonic-linux/src/lib.rs"),
        ))
        .child(ghost_button(
            t,
            "chip-at-diff",
            "@diff",
            Tone::Info,
            |app: &mut SonicLinuxApp| app.insert_composer_token("@worktree:diff"),
        ))
        .child(ghost_button(
            t,
            "chip-cmd-fix",
            "/fix-all",
            Tone::Accent,
            |app: &mut SonicLinuxApp| app.insert_composer_token("/fix-all"),
        ))
        .child(ghost_button(
            t,
            "chip-cmd-swarm",
            "/swarm",
            Tone::Accent,
            |app: &mut SonicLinuxApp| app.insert_composer_token("/swarm"),
        ))
        .child(ghost_button(
            t,
            "chip-cmd-sandbox",
            "/sandbox",
            Tone::Accent,
            |app: &mut SonicLinuxApp| app.insert_composer_token("/sandbox"),
        ))
        .child(ghost_button(
            t,
            "chip-cmd-skills",
            "/skills",
            Tone::Accent,
            |app: &mut SonicLinuxApp| app.insert_composer_token("/skills"),
        ));

    let input = text_input(&s.composer, t.text_body())
        .key("sonic-composer-input")
        .label("Session prompt composer")
        .w_full()
        .min_h(38.0)
        .px(10.0)
        .py(8.0)
        .radius(t.radius_md)
        .fill(t.code_bg)
        .border(t.hairline_width, t.hairline)
        .color(t.text)
        .placeholder(s.locale.label_composer_placeholder(), t.text_muted)
        .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.composer))
        .on_submit(|app: &mut SonicLinuxApp, _tx| app.submit_composer());

    // Bottom picker bar: Model, Sub-Agent, Sandbox, Autonomy + Send
    let pickers = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(6.0)
        .child(
            row()
                .gap(5.0)
                .flex_wrap()
                .center_y()
                .child(pill_button(
                    t,
                    "picker-model",
                    s.active_model().split(' ').next().unwrap_or("gemma-4"),
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.cycle_model(),
                ))
                .child(pill_button(
                    t,
                    "picker-subagent",
                    format!("@{}", s.active_subagent_name()),
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.cycle_subagent(),
                ))
                .child(pill_button(
                    t,
                    "picker-sandbox",
                    s.active_sandbox_profile().short_badge(),
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.cycle_sandbox_profile(),
                ))
                .child(pill_button(
                    t,
                    "picker-autonomy",
                    format!("Mode: {}", s.autonomy.label()),
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.cycle_autonomy(),
                )),
        )
        .child(pill_button(
            t,
            "composer-send-btn",
            "Send ↵",
            false,
            true,
            |app: &mut SonicLinuxApp| app.submit_composer(),
        ));

    let kbd_hints = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(
            text("j/k nav · / search · N new · S settle · U unsettle · Ctrl+K palette")
                .font(t.mono_xs())
                .color(t.text_muted.alpha(0.85))
                .truncate(),
        )
        .child(
            text(format!(
                "{:.1} tok/s · {:.1}/{:.0} GiB",
                s.runtime.decode_tok_per_sec, s.runtime.vram_used_gib, s.runtime.vram_total_gib
            ))
            .font(t.mono_xs())
            .color(t.text_muted)
            .nowrap(),
        );

    col()
        .key("sonic-composer-dock")
        .w_full()
        .px(16.0)
        .py(10.0)
        .gap(7.0)
        .fill(t.sidebar)
        .child(
            col()
                .w_full()
                .padding(10.0)
                .gap(7.0)
                .radius(t.radius_lg)
                .fill(t.card)
                .border(t.hairline_width, t.hairline)
                .child(quick_chips)
                .child(input)
                .child(pickers),
        )
        .child(kbd_hints)
}
