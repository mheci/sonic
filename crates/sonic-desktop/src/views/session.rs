//! Center Session Canvas — Exact T3 Code + OpenCode + Codex conversation experience:
//! - Right-aligned sleek user prompt bubble (matching reference screenshot)
//! - Quiet collapsible `"Worked for 1.8s ▸"` work summary + inline Subagent Swarm activity row
//!   (stacked agent badges + `"3 subagents / 3 working"` + live elapsed timer + `"Waiting on ... Stop"`)
//! - Canvas-native `rune_kit::Markdown` assistant prose with syntax-highlighted code blocks
//! - Compact collapsible Tool Calls, Codex-style Inline Diff Review cards, and non-blocking
//!   per-session Sandbox Approval dock
//! - Sleek bottom floating composer (`Ask anything. @ files, $ skills, / commands`) with
//!   per-session sandbox selector, local CUDA model + effort pill, and circular send arrow

use rune::{Color, Cursor, El, Icon, ScrollSpec, col, edit_access, el, row, text, text_input};

use crate::harness::AgentRoleStatus;
use crate::inbox::{PendingApproval, ThreadStatus, TimelineEntry, TimelineEntryKind};
use crate::state::{CenterView, DrawerTab, OnboardingTab, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, apply_composer_elevation, ghost_icon_button, icons, pill_button,
    render_markdown, status_dot, svg_icon,
};

#[must_use]
pub fn render_session_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    if s.home_landing {
        return render_home_landing(s, t);
    }

    let mut stream = col()
        .w_full()
        .max_w(740.0)
        .px(28.0)
        .pt(24.0)
        .pb(14.0)
        .gap(12.0);

    if let Some(notice) = &s.last_notice {
        stream = stream.child(
            row()
                .w_full()
                .px(12.0)
                .py(8.0)
                .radius(8.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle)
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(svg_icon(&icons::INFO, 13.0, t.accent))
                        .child(text(notice.clone()).font(t.text_xs()).color(t.text)),
                )
                .child(
                    row()
                        .key("dismiss-notice")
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

    let pending_approval = s
        .inbox
        .selected()
        .and_then(|thr| thr.pending_approval.clone());

    let running_roles: Vec<_> = s
        .harness
        .swarm
        .iter()
        .filter(|r| r.status == AgentRoleStatus::Running)
        .collect();

    if let Some(thr) = s.inbox.selected() {
        let mut inserted_swarm_summary = false;
        for entry in &thr.timeline {
            stream = stream.child(render_timeline_entry(t, entry, &thr.model));
            // Right after the first UserPrompt on an active Running thread, show the clean
            // T3 Code inline subagent coordination summary matching the reference layout
            if !inserted_swarm_summary
                && matches!(entry.kind, TimelineEntryKind::UserPrompt)
                && thr.status == ThreadStatus::Running
                && !running_roles.is_empty()
            {
                inserted_swarm_summary = true;
                stream = stream.child(render_inline_swarm_row(s, t, &running_roles));
            }
        }

        if thr.status == ThreadStatus::Running && !running_roles.is_empty() {
            let names: Vec<&str> = running_roles.iter().map(|r| r.name.as_str()).collect();
            stream = stream.child(
                row()
                    .w_full()
                    .pt(4.0)
                    .gap(8.0)
                    .center_y()
                    .child(status_dot(t, Tone::Accent, 7.0))
                    .child(
                        text(format!("Running {} local subagents", running_roles.len()))
                            .font(t.text_xs_bold())
                            .color(t.text_muted)
                            .nowrap(),
                    )
                    .child(
                        text(names.join(", "))
                            .font(t.text_xs())
                            .color(t.text_faint)
                            .grow(1.0)
                            .min_w(0.0)
                            .truncate(),
                    )
                    .child(
                        row()
                            .key("session-inspect-swarm")
                            .role("button")
                            .label("Inspect swarm")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(6.0)
                            .py(3.0)
                            .radius(5.0)
                            .hover(t.hover)
                            .on_press(|app: &mut SonicLinuxApp| {
                                app.open_drawer_tab(DrawerTab::Swarm);
                            })
                            .child(
                                text("Inspect")
                                    .font(t.text_xs_bold())
                                    .color(t.text)
                                    .nowrap(),
                            ),
                    ),
            );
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
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .child(timeline_scroll);

    if let Some(req) = pending_approval {
        view = view.child(
            row()
                .w_full()
                .center()
                .px(28.0)
                .pb(10.0)
                .child(render_inline_approval_dock(t, &req)),
        );
    }

    view.child(
        row()
            .w_full()
            .center()
            .px(28.0)
            .pb(20.0)
            .pt(6.0)
            .child(render_elevated_composer(s, t, 740.0)),
    )
}

/// Inline subagent activity summary matching the reference screenshot's `"4 subagents / working"` row.
fn render_inline_swarm_row(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    running: &[&crate::harness::SwarmAgentRole],
) -> El {
    let badge_colors = [
        (Color::srgb(0x2D1A12), Color::srgb(0xF59E0B)),
        (Color::srgb(0x11253A), Color::srgb(0x38BDF8)),
        (Color::srgb(0x172A22), Color::srgb(0x34D399)),
    ];
    let mut avatar_stack = row().gap(4.0).center_y();
    for (idx, role) in running.iter().take(3).enumerate() {
        let (bg, fg) = badge_colors[idx % badge_colors.len()];
        let ch = role.name.chars().next().unwrap_or('A').to_string();
        avatar_stack = avatar_stack.child(
            row()
                .size(20.0, 20.0)
                .radius(6.0)
                .fill(bg)
                .border(1.0, fg.alpha(0.35))
                .center()
                .child(text(ch).font(t.mono_xs_bold()).color(fg).nowrap()),
        );
    }

    row()
        .key("session-subagents-summary")
        .role("button")
        .label("Toggle subagent lineage")
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .py(8.0)
        .px(4.0)
        .justify_between()
        .center_y()
        .border_sides(
            [t.hairline_width, 0.0, t.hairline_width, 0.0],
            t.border_subtle,
        )
        .hover(t.hover)
        .on_press(|app: &mut SonicLinuxApp| {
            app.subagents_expanded = !app.subagents_expanded;
            app.open_drawer_tab(DrawerTab::Swarm);
        })
        .child(
            row().gap(10.0).center_y().child(avatar_stack).child(
                col()
                    .gap(1.0)
                    .child(
                        text(format!("{} local subagents", running.len()))
                            .font(t.text_xs_bold())
                            .color(t.text),
                    )
                    .child(
                        text(format!(
                            "{} working · {:.0} tok/s",
                            running.len(),
                            s.runtime.decode_tok_per_sec
                        ))
                        .font(t.text_2xs())
                        .color(t.accent),
                    ),
            ),
        )
        .child(
            row()
                .gap(5.0)
                .center_y()
                .child(
                    text(s.config.engine.kv_quant.label())
                        .font(t.mono_xs())
                        .color(t.text_faint)
                        .nowrap(),
                )
                .child(svg_icon(&icons::CHEVRON_DOWN, 12.0, t.text_faint)),
        )
}

/// Calm Sonic landing screen for new threads.
fn render_home_landing(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let ws_name = s
        .workspace_root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sonic")
        .to_owned();
    let ws_path = s.workspace_root.display().to_string();
    let open_diags = s.harness.open_diagnostic_count();
    let dirty_files: usize = s.harness.worktrees.iter().map(|w| w.dirty_files).sum();

    let hero_lockup = col()
        .key("sonic-pixel-wordmark")
        .w_full()
        .gap(12.0)
        .child(
            row().w_full().center().child(
                row()
                    .size(46.0, 46.0)
                    .radius(13.0)
                    .continuous_corners()
                    .fill(if t.is_dark {
                        t.deep_blue
                    } else {
                        t.accent.alpha(0.12)
                    })
                    .border(1.0, t.accent.alpha(if t.is_dark { 0.35 } else { 0.28 }))
                    .center()
                    .child(svg_icon(&icons::SONIC_MARK_ICON, 28.0, t.accent)),
            ),
        )
        .child(
            col()
                .w_full()
                .gap(4.0)
                .child(
                    row().w_full().center().child(
                        text("What are we building?")
                            .font(t.text_display())
                            .color(t.text)
                            .nowrap(),
                    ),
                )
                .child(
                    row().w_full().center().child(
                        text(format!(
                            "Local CUDA · {} · {} · Sandbox {}",
                            s.config.engine.kv_quant.label(),
                            if s.speed_mode {
                                "MTP-Tree ON"
                            } else {
                                "Standard decode"
                            },
                            s.active_sandbox_profile().label()
                        ))
                        .font(t.mono_xs())
                        .color(t.text_faint)
                        .nowrap(),
                    ),
                ),
        );

    let workspace_bar = row()
        .w_full()
        .px(6.0)
        .pt(10.0)
        .justify_between()
        .center_y()
        .child(
            row()
                .gap(7.0)
                .center_y()
                .child(
                    row()
                        .px(7.0)
                        .py(3.0)
                        .gap(5.0)
                        .radius(6.0)
                        .fill(t.panel_subtle)
                        .border(t.hairline_width, t.border_subtle)
                        .center_y()
                        .child(svg_icon(&icons::BRANCH, 11.5, t.accent))
                        .child(
                            text(format!("{ws_name} / main"))
                                .font(t.mono_xs_bold())
                                .color(t.text)
                                .nowrap(),
                        ),
                )
                .child(
                    text(format!("{} projects", s.config.projects.len()))
                        .font(t.text_xs())
                        .color(t.text_faint)
                        .nowrap(),
                ),
        )
        .child(
            text(ws_path)
                .font(t.mono_xs())
                .color(t.text_faint)
                .truncate(),
        );

    let starter_chip = |key: &'static str,
                        ic: &'static Icon,
                        title: String,
                        subtitle: String,
                        on_press: fn(&mut SonicLinuxApp)| {
        col()
            .key(key)
            .role("button")
            .label(title.clone())
            .focusable(true)
            .cursor(Cursor::Pointer)
            .grow(1.0)
            .min_w(0.0)
            .px(12.0)
            .py(10.0)
            .gap(4.0)
            .radius(10.0)
            .continuous_corners()
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_subtle)
            .hover(t.hover)
            .on_press(on_press)
            .child(
                row()
                    .gap(6.0)
                    .center_y()
                    .child(svg_icon(ic, 13.5, t.text_muted))
                    .child(text(title).font(t.text_xs_bold()).color(t.text).truncate()),
            )
            .child(
                text(subtitle)
                    .font(t.text_xs())
                    .color(t.text_faint)
                    .truncate(),
            )
    };

    let starter_row = row()
        .w_full()
        .pt(14.0)
        .gap(8.0)
        .child(starter_chip(
            "home-quick-diff",
            &icons::REVIEW,
            "Review worktree diffs".to_owned(),
            format!("{dirty_files} modified files across worktrees"),
            |app| app.set_center_view(CenterView::Worktrees),
        ))
        .child(starter_chip(
            "home-quick-diag",
            &icons::CHECKLIST,
            "Run diagnostics & fix".to_owned(),
            if open_diags > 0 {
                format!("{open_diags} autofixable warnings open")
            } else {
                "All 18 LSPs & 32 checkers clean".to_owned()
            },
            |app| app.set_center_view(CenterView::Diagnostics),
        ))
        .child(starter_chip(
            "home-quick-settings",
            &icons::SETTINGS_GEAR,
            "Configure local LLM & sandbox".to_owned(),
            "KV quant, MTP-Tree, runtime limits".to_owned(),
            |app| app.set_center_view(CenterView::Settings),
        ));

    col()
        .key("view-session")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .px(32.0)
        .center()
        .child(
            col()
                .w_full()
                .max_w(680.0)
                .pb(44.0)
                .gap(24.0)
                .child(hero_lockup)
                .child(
                    col()
                        .w_full()
                        .child(render_elevated_composer(s, t, 680.0))
                        .child(workspace_bar)
                        .child(starter_row),
                ),
        )
}

fn render_elevated_composer(s: &SonicLinuxApp, t: &SonicTokens, max_width: f32) -> El {
    let has_any_model = !s.config.local_models.is_empty();
    let active_entry = s.active_model_entry();
    let model_label = if let Some(entry) = active_entry {
        let mods = entry.module_summary();
        if mods.is_empty() {
            entry.name.clone()
        } else {
            format!("{} · {}", entry.name, mods.join("+"))
        }
    } else if has_any_model {
        "Choose local model".to_owned()
    } else {
        "Add a model".to_owned()
    };
    let profile = s.active_sandbox_profile();

    let mut box_col = col()
        .key("sonic-composer-dock")
        .w_full()
        .max_w(max_width)
        .px(14.0)
        .pt(12.0)
        .pb(10.0)
        .gap(10.0)
        .radius(14.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong);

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
                    .cursor(Cursor::Pointer)
                    .px(7.0)
                    .py(3.0)
                    .gap(5.0)
                    .radius(6.0)
                    .fill(t.panel_subtle)
                    .border(t.hairline_width, t.border_subtle)
                    .hover(t.hover)
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp| app.remove_context_pill(&p_rm))
                    .child(svg_icon(&icons::CODE, 11.0, t.accent))
                    .child(text(pill.clone()).font(t.mono_xs()).color(t.text))
                    .child(svg_icon(&icons::CLOSE, 10.0, t.text_faint)),
            );
        }
        box_col = box_col.child(ctx_row);
    }

    let input = text_input(&s.composer, t.text_body())
        .key("sonic-composer-input")
        .label("Session prompt composer")
        .w_full()
        .min_h(44.0)
        .px(2.0)
        .py(2.0)
        .fill(Color::TRANSPARENT)
        .color(t.text)
        .placeholder("Ask anything. @ files, $ skills, / commands", t.text_faint)
        .on_edit(edit_access(|app: &mut SonicLinuxApp| &mut app.composer))
        .on_submit(|app: &mut SonicLinuxApp, _tx| app.submit_composer());

    let left_controls = row()
        .gap(5.0)
        .center_y()
        .child(
            row()
                .key("chip-at-file")
                .role("button")
                .label("Attach context file")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(26.0, 26.0)
                .radius(6.0)
                .continuous_corners()
                .hover(t.hover)
                .center()
                .on_press(|app: &mut SonicLinuxApp| {
                    app.add_context_pill("@crates/sonic-desktop/src/lib.rs");
                })
                .child(svg_icon(&icons::PLUS, 14.0, t.text_muted)),
        )
        .child(
            row()
                .key("picker-autonomy")
                .role("button")
                .label("Cycle mode")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(7.0)
                .py(4.0)
                .gap(4.0)
                .radius(6.0)
                .continuous_corners()
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.cycle_autonomy())
                .child(
                    text(s.autonomy.label())
                        .font(t.text_xs_bold())
                        .color(t.text_muted)
                        .nowrap(),
                )
                .child(svg_icon(&icons::CHEVRON_DOWN, 11.0, t.text_faint)),
        )
        .child(
            row()
                .key("composer-sandbox-pill")
                .role("button")
                .label("Cycle per-session sandbox profile")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(7.0)
                .py(4.0)
                .gap(4.5)
                .radius(6.0)
                .continuous_corners()
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.cycle_sandbox_profile())
                .child(svg_icon(&icons::SHIELD, 12.0, t.tone_fg(profile.tone())))
                .child(
                    text(profile.label())
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        );

    let has_text = !s.composer.text.trim().is_empty();
    let right_controls = row()
        .gap(6.0)
        .center_y()
        .child(
            row()
                .key("picker-model")
                .role("button")
                .label(if has_any_model {
                    "Switch local AI model"
                } else {
                    "Set up a local AI model"
                })
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(4.0)
                .gap(5.0)
                .radius(6.0)
                .continuous_corners()
                .fill(if !has_any_model {
                    t.accent_subtle
                } else if s.model_picker_open {
                    t.surface_active
                } else {
                    Color::TRANSPARENT
                })
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| {
                    if app.config.local_models.is_empty() {
                        app.open_onboarding(OnboardingTab::Download);
                    } else {
                        app.model_picker_open = !app.model_picker_open;
                    }
                })
                .child(svg_icon(
                    if has_any_model {
                        &icons::SONIC_MARK_ICON
                    } else {
                        &icons::PLUS
                    },
                    13.0,
                    t.accent,
                ))
                .child(
                    text(model_label)
                        .font(t.text_xs_bold())
                        .color(if has_any_model { t.text } else { t.accent })
                        .nowrap(),
                )
                .child(if has_any_model {
                    svg_icon(&icons::CHEVRON_DOWN, 11.0, t.text_faint)
                } else {
                    el()
                }),
        )
        .child(
            row()
                .key("picker-effort")
                .role("button")
                .label("Cycle reasoning effort")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(4.0)
                .radius(6.0)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| app.cycle_effort())
                .child(
                    text(s.reasoning_effort.label())
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
        .child(
            row()
                .key("composer-send-btn")
                .role("button")
                .label("Send message")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(30.0, 30.0)
                .radius(999.0)
                .fill(if has_text { t.accent } else { t.surface_active })
                .border(1.0, if has_text { t.accent } else { t.border_strong })
                .hover(if has_text {
                    t.accent.brightness(1.08)
                } else {
                    t.hover
                })
                .center()
                .on_press(|app: &mut SonicLinuxApp| app.submit_composer())
                .child(svg_icon(
                    &icons::ARROW_UP,
                    14.0,
                    if has_text { t.on_accent } else { t.text },
                )),
        );

    let toolbar = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(left_controls)
        .child(right_controls);

    apply_composer_elevation(t, box_col.child(input).child(toolbar))
}

fn render_inline_approval_dock(t: &SonicTokens, req: &PendingApproval) -> El {
    apply_composer_elevation(
        t,
        col()
            .key("inline-approval-dock")
            .w_full()
            .max_w(740.0)
            .padding(14.0)
            .gap(10.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.composer_bg)
            .border(t.hairline_width, t.warning.alpha(0.5))
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(
                        row()
                            .gap(8.0)
                            .center_y()
                            .child(svg_icon(&icons::SHIELD, 15.0, t.warning))
                            .child(
                                text(req.action_label.clone())
                                    .font(t.text_sm_bold())
                                    .color(t.text),
                            ),
                    )
                    .child(
                        row()
                            .px(7.0)
                            .py(2.0)
                            .radius(5.0)
                            .fill(t.warning_subtle)
                            .child(
                                text(req.risk_level.clone())
                                    .font(t.mono_xs_bold())
                                    .color(t.warning),
                            ),
                    ),
            )
            .child(
                row()
                    .w_full()
                    .px(10.0)
                    .py(8.0)
                    .gap(8.0)
                    .radius(8.0)
                    .fill(t.code_bg)
                    .border(t.hairline_width, t.border_subtle)
                    .center_y()
                    .child(svg_icon(&icons::TERMINAL, 13.0, t.text_faint))
                    .child(
                        text(req.command_preview.clone())
                            .font(t.mono_xs())
                            .color(t.text)
                            .grow(1.0)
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
                            .color(t.text_faint),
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
            ),
    )
}

fn render_timeline_entry(t: &SonicTokens, entry: &TimelineEntry, model: &str) -> El {
    let eid = entry.id.clone();

    match &entry.kind {
        // Right-aligned sleek user message bubble (matching the T3 Code reference screenshot!)
        TimelineEntryKind::UserPrompt => row()
            .key(format!("tl-user-{eid}"))
            .w_full()
            .justify_end()
            .child(
                col()
                    .max_w(540.0)
                    .px(16.0)
                    .py(11.0)
                    .radius(14.0)
                    .continuous_corners()
                    .fill(t.composer_bg)
                    .border(t.hairline_width, t.border_strong)
                    .child(
                        text(entry.body.clone())
                            .font(t.text_body())
                            .color(t.text)
                            .wrap(),
                    ),
            ),

        TimelineEntryKind::AssistantReply => col()
            .key(format!("tl-asst-{eid}"))
            .w_full()
            .px(2.0)
            .py(4.0)
            .gap(8.0)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .child(svg_icon(&icons::SONIC_MARK_ICON, 13.0, t.accent))
                            .child(
                                text(model.split(' ').next().unwrap_or(model))
                                    .font(t.mono_xs_bold())
                                    .color(t.text_muted),
                            ),
                    )
                    .child(
                        text(entry.timestamp.clone())
                            .font(t.mono_xs())
                            .color(t.text_faint),
                    ),
            )
            .child(render_markdown(t, format!("tl-md-{eid}"), &entry.body)),

        TimelineEntryKind::Reasoning {
            duration_ms,
            summary,
        } => {
            let eid_press = eid.clone();
            let mut body_col = col().w_full().gap(6.0).child(
                row()
                    .role("button")
                    .label("Toggle reasoning")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_fit()
                    .px(4.0)
                    .py(3.0)
                    .gap(6.0)
                    .radius(6.0)
                    .hover(t.hover)
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp| {
                        app.toggle_timeline_entry(&eid_press);
                    })
                    .child(
                        text(format!("Worked for {duration_ms}ms"))
                            .font(t.text_xs())
                            .color(t.text_muted)
                            .nowrap(),
                    )
                    .child(svg_icon(
                        if entry.collapsed {
                            &icons::CHEVRON_RIGHT
                        } else {
                            &icons::CHEVRON_DOWN
                        },
                        11.5,
                        t.text_faint,
                    )),
            );
            if !entry.collapsed {
                body_col = body_col.child(
                    col()
                        .w_full()
                        .px(12.0)
                        .py(9.0)
                        .gap(4.0)
                        .radius(9.0)
                        .fill(t.panel_subtle)
                        .border(t.hairline_width, t.border_subtle)
                        .child(
                            text(summary.clone())
                                .font(t.text_xs_bold())
                                .color(t.text_muted),
                        )
                        .child(
                            text(entry.body.clone())
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .wrap(),
                        ),
                );
            }
            col()
                .key(format!("tl-reason-{eid}"))
                .w_full()
                .child(body_col)
        }

        TimelineEntryKind::ToolCall {
            tool_name,
            target,
            exit_ok,
            duration_ms,
        } => {
            let eid_press = eid.clone();
            let mut body_col = col().grow(1.0).min_w(0.0).pl(12.0).py(2.0).gap(5.0).child(
                row()
                    .role("button")
                    .label("Toggle tool output")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(6.0)
                    .py(4.0)
                    .radius(6.0)
                    .hover(t.hover)
                    .justify_between()
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp| {
                        app.toggle_timeline_entry(&eid_press);
                    })
                    .child(
                        row()
                            .gap(6.5)
                            .center_y()
                            .grow(1.0)
                            .min_w(0.0)
                            .child(svg_icon(
                                if entry.collapsed {
                                    &icons::CHEVRON_RIGHT
                                } else {
                                    &icons::CHEVRON_DOWN
                                },
                                11.5,
                                t.text_faint,
                            ))
                            .child(svg_icon(&icons::TERMINAL, 12.5, t.text_muted))
                            .child(
                                text(tool_name.clone())
                                    .font(t.text_xs_bold())
                                    .color(t.text_muted)
                                    .nowrap(),
                            )
                            .child(
                                text(target.clone())
                                    .font(t.mono_xs())
                                    .color(t.text)
                                    .truncate(),
                            ),
                    )
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .child(
                                text(format!("{duration_ms}ms"))
                                    .font(t.mono_xs())
                                    .color(t.text_faint)
                                    .nowrap(),
                            )
                            .child(svg_icon(
                                if *exit_ok {
                                    &icons::CIRCLE_CHECK
                                } else {
                                    &icons::CIRCLE_X
                                },
                                13.0,
                                if *exit_ok { t.success } else { t.danger },
                            )),
                    ),
            );
            if !entry.collapsed {
                body_col = body_col.child(
                    col()
                        .w_full()
                        .px(10.0)
                        .py(8.0)
                        .radius(8.0)
                        .fill(t.code_bg)
                        .border(t.hairline_width, t.border_subtle)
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
                .pl(6.0)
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
            .px(12.0)
            .py(9.0)
            .gap(10.0)
            .radius(10.0)
            .continuous_corners()
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_subtle)
            .justify_between()
            .center_y()
            .child(
                row()
                    .gap(8.0)
                    .center_y()
                    .grow(1.0)
                    .min_w(0.0)
                    .child(svg_icon(&icons::REVIEW, 14.0, t.accent))
                    .child(
                        text(format!("{files_changed} files changed"))
                            .font(t.text_xs_bold())
                            .color(t.text)
                            .nowrap(),
                    )
                    .child(
                        text(format!("+{insertions}"))
                            .font(t.mono_xs_bold())
                            .color(t.success)
                            .nowrap(),
                    )
                    .child(
                        text(format!("-{deletions}"))
                            .font(t.mono_xs_bold())
                            .color(t.danger)
                            .nowrap(),
                    )
                    .child(
                        text(entry.body.clone())
                            .font(t.mono_xs())
                            .color(t.text_faint)
                            .truncate(),
                    ),
            )
            .child(ghost_icon_button(
                t,
                format!("open-diff-{eid}"),
                "Review diff",
                &icons::SPLIT,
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
                .px(12.0)
                .py(8.5)
                .gap(10.0)
                .radius(10.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle)
                .justify_between()
                .center_y()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(7.0)
                        .center_y()
                        .child(status_dot(t, tone, 6.5))
                        .child(
                            text(source.clone())
                                .font(t.mono_xs_bold())
                                .color(t.text)
                                .nowrap(),
                        )
                        .child(
                            text(entry.body.clone())
                                .font(t.text_xs())
                                .color(t.text_muted)
                                .truncate(),
                        ),
                )
                .child(ghost_icon_button(
                    t,
                    format!("open-diag-{eid}"),
                    "Diagnostics",
                    &icons::CHECKLIST,
                    Tone::Neutral,
                    |app: &mut SonicLinuxApp| app.open_drawer_tab(DrawerTab::Diagnostics),
                ))
        }
    }
}
