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

use crate::daemon_client::{EngineLoadPhase, GenerationPhase};
use crate::harness::AgentRoleStatus;
use crate::inbox::{PendingApproval, ThreadStatus, TimelineEntry, TimelineEntryKind};
use crate::state::{CenterView, DrawerTab, OnboardingTab, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, apply_composer_elevation, ghost_icon_button, icons, micro_badge,
    pill_button, progress_meter, render_markdown, status_dot, svg_icon,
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
        let thread_id = thr.id.clone();
        let mut inserted_swarm_summary = false;
        for entry in &thr.timeline {
            stream = stream.child(render_timeline_entry(s, t, &thread_id, entry, &thr.model));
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

        if s.live_gen.active && s.live_gen.thread_id == thread_id {
            let lg = &s.live_gen;
            let phase_tone = match lg.phase {
                GenerationPhase::Thinking => Tone::Info,
                GenerationPhase::Writing => Tone::Accent,
                GenerationPhase::CallingTool => Tone::Warning,
                GenerationPhase::Idle => Tone::Neutral,
            };
            let ratio = if lg.max_tokens > 0 {
                (lg.tokens_generated as f32 / lg.max_tokens as f32).clamp(0.06, 0.98)
            } else {
                0.25
            };
            let secs = lg.elapsed_ms as f64 / 1000.0;
            let speed_str = if lg.tok_per_sec > 0.1 {
                format!("{:.1} tok/s", lg.tok_per_sec)
            } else {
                "warming...".to_owned()
            };

            let mut gen_card = col()
                .key("live-generation-card")
                .w_full()
                .padding(12.0)
                .gap(8.0)
                .radius(12.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(1.0, t.tone_fg(phase_tone).alpha(0.4))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(10.0)
                        .child(
                            row()
                                .gap(7.0)
                                .center_y()
                                .child(status_dot(t, phase_tone, 7.0))
                                .child(
                                    text(format!("{}...", lg.phase.label()))
                                        .font(t.text_xs_bold())
                                        .color(t.text)
                                        .nowrap(),
                                )
                                .child(micro_badge(t, speed_str, Tone::Accent))
                                .child(
                                    text(format!("{} tok · {:.1}s", lg.tokens_generated, secs))
                                        .font(t.mono_xs())
                                        .color(t.text_faint)
                                        .nowrap(),
                                ),
                        )
                        .child(progress_meter(t, ratio, phase_tone)),
                );

            if !lg.partial_text.is_empty() {
                gen_card = gen_card.child(
                    text(lg.partial_text.clone())
                        .font(t.text_body())
                        .color(t.text)
                        .wrap(),
                );
            }

            stream = stream.child(gen_card);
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
                            "Local CUDA · {} · {} · {}",
                            s.config.engine.kv_quant.label(),
                            if s.speed_mode {
                                "Fast Mode ON"
                            } else {
                                "Standard decode"
                            },
                            s.active_thread_policy().summary_badge()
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

    let model_summary = if let Some(m) = s.active_model_entry() {
        if s.runtime.server_online {
            format!("{} · running locally", m.name)
        } else {
            format!("{} · ready to load", m.name)
        }
    } else {
        "Download or pick a local GGUF / Safetensors model".to_owned()
    };
    let folder_summary = s.active_thread_policy().summary_badge();

    let starter_row = row()
        .w_full()
        .pt(14.0)
        .gap(8.0)
        .child(starter_chip(
            "home-quick-diff",
            &icons::MODELS,
            if s.active_model_entry().is_some() && !s.runtime.server_online {
                "Load local model now".to_owned()
            } else {
                "Manage local models".to_owned()
            },
            model_summary,
            |app| {
                if app.active_model_entry().is_some() && !app.runtime.server_online {
                    app.start_loading_active_model(None);
                } else {
                    app.open_onboarding(OnboardingTab::Download);
                }
            },
        ))
        .child(starter_chip(
            "home-quick-diag",
            &icons::SHIELD,
            "Thread folders & internet".to_owned(),
            format!("Current session: {folder_summary}"),
            |app| {
                app.capabilities_popover_open = true;
            },
        ))
        .child(starter_chip(
            "home-quick-settings",
            &icons::SETTINGS_GEAR,
            "Speed & memory settings".to_owned(),
            if open_diags > 0 {
                format!("{open_diags} open checks · {dirty_files} changed files")
            } else {
                "GPU offloading, Fast Mode, and project folders".to_owned()
            },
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
    let (model_name_label, model_mods_badge) = if let Some(entry) = active_entry {
        let clean = entry
            .name
            .strip_suffix(".gguf")
            .or_else(|| entry.name.strip_suffix(".safetensors"))
            .unwrap_or(&entry.name)
            .to_owned();
        let mods = entry.module_summary();
        let badge = if mods.is_empty() {
            None
        } else {
            Some(mods.join("+"))
        };
        (clean, badge)
    } else if has_any_model {
        ("Choose model".to_owned(), None)
    } else {
        ("Add a model".to_owned(), None)
    };
    let policy = s.active_thread_policy();
    let policy_summary = policy.summary_badge();
    let policy_tone = policy.tone();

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
        .shrink_by(0.0)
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
                .label("Configure folders and internet for this thread")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(7.0)
                .py(4.0)
                .gap(4.5)
                .radius(6.0)
                .continuous_corners()
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| {
                    app.capabilities_popover_open = !app.capabilities_popover_open;
                    app.model_picker_open = false;
                })
                .child(svg_icon(&icons::SHIELD, 12.0, t.tone_fg(policy_tone)))
                .child(
                    text(policy_summary)
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        );

    let has_text = !s.composer.text.trim().is_empty();
    let mut model_pill = row()
        .key("picker-model")
        .role("button")
        .label(if has_any_model {
            "Switch local AI model"
        } else {
            "Set up a local AI model"
        })
        .focusable(true)
        .cursor(Cursor::Pointer)
        .max_w(215.0)
        .min_w(0.0)
        .shrink()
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
                app.capabilities_popover_open = false;
            }
        })
        .child(row().shrink_by(0.0).child(svg_icon(
            if has_any_model {
                &icons::SONIC_MARK_ICON
            } else {
                &icons::PLUS
            },
            13.0,
            t.accent,
        )))
        .child(
            text(model_name_label)
                .font(t.text_xs_bold())
                .color(if has_any_model { t.text } else { t.accent })
                .min_w(0.0)
                .shrink()
                .truncate(),
        );

    if let Some(mods) = model_mods_badge {
        model_pill = model_pill.child(
            row()
                .shrink_by(0.0)
                .px(5.0)
                .py(1.0)
                .radius(4.0)
                .fill(t.accent_subtle)
                .child(text(mods).font(t.text_2xs()).color(t.accent).nowrap()),
        );
    }

    if has_any_model {
        model_pill = model_pill.child(row().shrink_by(0.0).child(svg_icon(
            &icons::CHEVRON_DOWN,
            11.0,
            t.text_faint,
        )));
    }

    let ctx_budget_k = u64::from(s.config.engine.context_window_k).max(4);
    let ctx_budget_tokens = ctx_budget_k * 1024;
    let base_used = if s.home_landing {
        0
    } else {
        s.inbox.selected().map(|thr| thr.tokens_used).unwrap_or(0)
    };
    let live_extra = if s.live_gen.active {
        s.live_gen.tokens_generated
    } else {
        0
    };
    let ctx_used = base_used.saturating_add(live_extra);
    let ctx_ratio = (ctx_used as f32 / ctx_budget_tokens as f32).clamp(0.0, 1.0);
    let ctx_pct = (ctx_ratio * 100.0).round() as u32;
    let ctx_tone = if ctx_pct >= 90 {
        Tone::Danger
    } else if ctx_pct >= 70 {
        Tone::Warning
    } else if ctx_used > 0 {
        Tone::Accent
    } else {
        Tone::Neutral
    };
    let ctx_label = if ctx_used >= 1_000 {
        format!("{:.1}k/{ctx_budget_k}k", ctx_used as f64 / 1000.0)
    } else if ctx_used > 0 {
        format!("{ctx_used}/{ctx_budget_k}k")
    } else {
        format!("{ctx_pct}% · {ctx_budget_k}k")
    };
    let ctx_bar_w = (ctx_ratio * 24.0).clamp(if ctx_used > 0 { 2.0 } else { 0.0 }, 24.0);

    let context_pill = row()
        .key("composer-context-pill")
        .role("button")
        .label(format!(
            "Context window {ctx_pct}% ({ctx_used} of {ctx_budget_tokens} tokens)"
        ))
        .focusable(true)
        .cursor(Cursor::Pointer)
        .shrink_by(0.0)
        .px(6.5)
        .py(3.5)
        .gap(5.0)
        .radius(6.0)
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .hover(t.hover)
        .center_y()
        .on_press(|app: &mut SonicLinuxApp| {
            app.settings_section = crate::config::SettingsSection::LocalLlm;
            app.set_center_view(CenterView::Settings);
        })
        .child(
            row()
                .w(24.0)
                .h(4.0)
                .radius(2.0)
                .fill(t.border_strong)
                .child(
                    el().w(ctx_bar_w)
                        .h(4.0)
                        .radius(2.0)
                        .fill(t.tone_fg(ctx_tone)),
                ),
        )
        .child(
            text(ctx_label)
                .font(t.mono_xs())
                .color(if ctx_pct >= 70 {
                    t.tone_fg(ctx_tone)
                } else {
                    t.text_muted
                })
                .nowrap(),
        );

    let right_controls = row()
        .grow(1.0)
        .min_w(0.0)
        .justify_end()
        .gap(5.0)
        .center_y()
        .child(model_pill)
        .child(context_pill)
        .child(
            row()
                .key("picker-effort")
                .role("button")
                .label("Cycle reasoning effort")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .shrink_by(0.0)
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
                .shrink_by(0.0)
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
        .min_w(0.0)
        .gap(8.0)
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

fn render_timeline_entry(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    thread_id: &str,
    entry: &TimelineEntry,
    model: &str,
) -> El {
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

        TimelineEntryKind::AssistantReply { tok_per_sec_tenths } => {
            let mut right_meta = row().gap(6.0).shrink_by(0.0).center_y();
            if let Some(tenths) = tok_per_sec_tenths
                && *tenths > 0
            {
                right_meta = right_meta
                    .child(
                        text(format!("{:.1} tok/s", f64::from(*tenths) / 10.0))
                            .font(t.mono_xs())
                            .color(t.accent)
                            .nowrap(),
                    )
                    .child(text("·").font(t.mono_xs()).color(t.text_faint).nowrap());
            }
            right_meta = right_meta.child(
                text(entry.timestamp.clone())
                    .font(t.mono_xs())
                    .color(t.text_faint)
                    .nowrap(),
            );

            col()
                .key(format!("tl-asst-{eid}"))
                .w_full()
                .px(2.0)
                .py(4.0)
                .gap(8.0)
                .child(
                    row()
                        .w_full()
                        .gap(10.0)
                        .justify_between()
                        .center_y()
                        .child(
                            row()
                                .gap(6.0)
                                .min_w(0.0)
                                .shrink()
                                .center_y()
                                .child(row().shrink_by(0.0).child(svg_icon(
                                    &icons::SONIC_MARK_ICON,
                                    13.0,
                                    t.accent,
                                )))
                                .child(
                                    text(model.split(' ').next().unwrap_or(model))
                                        .font(t.mono_xs_bold())
                                        .color(t.text_muted)
                                        .min_w(0.0)
                                        .truncate(),
                                ),
                        )
                        .child(right_meta),
                )
                .child(render_markdown(t, format!("tl-md-{eid}"), &entry.body))
        }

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

        TimelineEntryKind::EngineAction {
            model_name,
            pending_prompt,
        } => {
            let load = &s.engine_load;
            let is_loading = load.phase.is_loading();
            let is_ready = load.phase == EngineLoadPhase::Ready && s.runtime.server_online;
            let is_failed = load.phase == EngineLoadPhase::Failed;
            let tid = thread_id.to_owned();
            let prompt_clone = pending_prompt.clone();
            let display_model = if model_name.is_empty() {
                "local model"
            } else {
                model_name.as_str()
            };

            let (tone, badge_label) = if is_loading {
                (Tone::Accent, load.phase.label())
            } else if is_ready {
                (Tone::Success, "Loaded & running")
            } else if is_failed {
                (Tone::Danger, "Failed to load")
            } else {
                (Tone::Warning, "Engine standby")
            };

            let headline = if is_loading {
                format!("Loading {display_model} into local CUDA engine...")
            } else if is_ready {
                format!("{display_model} is loaded — generating response...")
            } else if is_failed {
                format!("Could not load {display_model}")
            } else {
                format!("{display_model} isn't loaded into memory yet")
            };

            let subtitle = if is_loading {
                let secs = load.elapsed_ms as f64 / 1000.0;
                format!("{:.1}s · {}", secs, load.detail)
            } else if is_ready {
                format!(
                    "Loaded in {:.1}s · VRAM {:.2} / {:.1} GB",
                    load.elapsed_ms as f64 / 1000.0,
                    s.runtime.vram_used_gib,
                    s.runtime.vram_total_gib
                )
            } else if let Some(ref err) = load.error {
                err.clone()
            } else {
                "Click below to start your local CUDA engine, load this model with real-time progress, and automatically answer your message.".to_owned()
            };

            let mut card = col()
                .key("engine-load-progress-card")
                .w_full()
                .padding(14.0)
                .gap(10.0)
                .radius(12.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(
                    1.0,
                    if is_loading {
                        t.accent.alpha(0.45)
                    } else if is_failed {
                        t.danger.alpha(0.45)
                    } else {
                        t.border_strong
                    },
                )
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
                                .child(svg_icon(&icons::SONIC_MARK_ICON, 15.0, t.tone_fg(tone)))
                                .child(
                                    text(headline)
                                        .font(t.text_sm_bold())
                                        .color(t.text)
                                        .truncate(),
                                ),
                        )
                        .child(micro_badge(t, badge_label, tone)),
                )
                .child(
                    text(subtitle)
                        .font(t.text_xs())
                        .color(if is_failed { t.danger } else { t.text_muted })
                        .wrap(),
                );

            if is_loading {
                let ratio = (load.progress_pct / 100.0).clamp(0.0, 1.0);
                card = card.child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(10.0)
                        .child(progress_meter(t, ratio, Tone::Accent))
                        .child(pill_button(
                            t,
                            "inline-stop-engine-btn",
                            "Stop",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.stop_local_engine(),
                        )),
                );
            } else if !is_ready {
                card = card.child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .gap(8.0)
                        .child(
                            text("Runs 100% locally on 127.0.0.1:11435")
                                .font(t.mono_xs())
                                .color(t.text_faint),
                        )
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(pill_button(
                                    t,
                                    "inline-switch-model-btn",
                                    "Choose model",
                                    false,
                                    false,
                                    |app: &mut SonicLinuxApp| {
                                        app.open_onboarding(OnboardingTab::LocalPath);
                                    },
                                ))
                                .child(pill_button(
                                    t,
                                    "inline-load-model-btn",
                                    if is_failed {
                                        "Retry load"
                                    } else {
                                        "Load model & answer"
                                    },
                                    false,
                                    true,
                                    move |app: &mut SonicLinuxApp| {
                                        app.start_loading_active_model(Some((
                                            tid.clone(),
                                            prompt_clone.clone(),
                                        )));
                                    },
                                )),
                        ),
                );
            }

            card
        }
    }
}
