//! Center Session Canvas — Exact T3 Code + OpenCode + Codex conversation experience:
//! - Right-aligned sleek user prompt bubble (matching reference screenshot)
//! - Quiet collapsible `"Worked for 1.8s ▸"` work summary + inline Subagent Swarm activity row
//!   (stacked agent badges + `"3 subagents / 3 working"` + live elapsed timer + `"Waiting on ... Stop"`)
//! - Canvas-native `rune_kit::Markdown` assistant prose with syntax-highlighted code blocks
//! - Compact collapsible Tool Calls, Codex-style Inline Diff Review cards, and non-blocking
//!   per-session Sandbox Approval dock
//! - Sleek bottom floating composer (`Ask anything. @ files, $ skills, / commands`) with
//!   per-session sandbox selector, local CUDA model + effort pill, and circular send arrow

use rune::{
    Color, Cursor, El, FileDialogOptions, Icon, ScrollSpec, SurfaceFit, Tx, col, edit_access, el,
    row, text, text_input,
};

use sonic_sandbox::{PermissionAction, RiskTier};

use crate::daemon_client::{
    EngineLoadPhase, GenerationPhase, LivePermissionRequest, PermissionGrantChoice,
};
use crate::harness::AgentRoleStatus;
use crate::inbox::{PendingApproval, ThreadStatus, TimelineEntry, TimelineEntryKind};
use crate::mcp_research::{
    extract_markdown_http_links, extract_markdown_image_embeds, strip_local_markdown_image_embeds,
};
use crate::opencode_parity::{PendingQuestion, TodoItem, TodoPriority, TodoStatus};
use crate::state::{
    CenterView, ComposerTriggerKind, DrawerTab, OnboardingTab, SonicLinuxApp, ViewerImageItem,
};
use crate::theme::{
    SonicTokens, Tone, apply_composer_elevation, apply_floating_elevation, ghost_icon_button,
    icons, keycap, micro_badge, open_url_in_default_browser, pill_button, progress_meter,
    render_markdown, render_streaming_markdown, status_dot, svg_icon,
};

#[must_use]
pub fn render_session_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    if s.home_landing {
        return render_home_landing(s, t);
    }

    let mut stream = col()
        .key("session-timeline-stream")
        .w_full()
        .max_w(860.0)
        .px(32.0)
        .pt(26.0)
        .pb(16.0)
        .gap(14.0);

    if let Some(notice) = &s.last_notice {
        stream = stream.child(
            row()
                .key("session-notice-banner")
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

    let pending_question = s
        .inbox
        .selected()
        .and_then(|thr| thr.pending_question.clone());

    let running_roles: Vec<_> = s
        .harness
        .swarm
        .iter()
        .filter(|r| r.status == AgentRoleStatus::Running)
        .collect();

    let find_query = if s.session_find_open {
        s.session_find_input.text.trim().to_ascii_lowercase()
    } else {
        String::new()
    };
    let mut find_match_count = 0usize;

    if let Some(thr) = s.inbox.selected() {
        if !thr.snapshots.is_empty() || !thr.unrevert_stack.is_empty() {
            stream = stream.child(render_snapshot_revert_bar(t, thr));
        }

        if !thr.todos.is_empty() {
            stream = stream.child(render_session_todo_widget(t, &thr.todos));
        }

        let thread_id = thr.id.clone();
        let mut inserted_swarm_summary = false;
        let last_asst_id = thr
            .timeline
            .iter()
            .rev()
            .find(|e| matches!(e.kind, TimelineEntryKind::AssistantReply { .. }))
            .map(|e| e.id.clone());
        for entry in &thr.timeline {
            let is_bookmarked = thr.bookmarked_entries.iter().any(|b| b == &entry.id);
            let is_last_asst = last_asst_id.as_deref() == Some(entry.id.as_str());
            let is_find_hit =
                !find_query.is_empty() && entry.body.to_ascii_lowercase().contains(&find_query);
            if is_find_hit {
                find_match_count += 1;
            }
            let rendered_entry = render_timeline_entry(
                s,
                t,
                &thread_id,
                entry,
                &thr.model,
                is_bookmarked,
                is_last_asst,
            );
            if is_find_hit {
                stream = stream.child(
                    col()
                        .key(format!("tl-find-wrap-{}", entry.id))
                        .w_full()
                        .pl(10.0)
                        .py(4.0)
                        .gap(4.0)
                        .radius(8.0)
                        .fill(t.accent_subtle)
                        .border_sides([0.0, 0.0, 0.0, 2.5], t.accent)
                        .child(micro_badge(t, "Find match", Tone::Accent))
                        .child(rendered_entry),
                );
            } else {
                stream = stream.child(rendered_entry);
            }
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
                        .child(
                            row()
                                .gap(8.0)
                                .center_y()
                                .child(progress_meter(t, ratio, phase_tone))
                                .child(pill_button(
                                    t,
                                    "live-gen-stop-btn",
                                    "Stop",
                                    false,
                                    false,
                                    |app: &mut SonicLinuxApp| app.stop_generation(),
                                )),
                        ),
                );

            if !lg.partial_text.is_empty() {
                gen_card = gen_card.child(render_streaming_markdown(
                    t,
                    format!("live-gen-md-{}", lg.thread_id),
                    &lg.partial_text,
                ));
            }

            stream = stream.child(gen_card);
        }

        if thr.status == ThreadStatus::Running && !running_roles.is_empty() {
            let names: Vec<&str> = running_roles.iter().map(|r| r.name.as_str()).collect();
            stream = stream.child(
                row()
                    .key("session-running-subagents")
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
        .min_h(0.0);

    if s.session_find_open {
        view = view.child(render_session_find_bar(s, t, find_match_count));
    }

    view = view.child(timeline_scroll);

    if let Some((ref btw_q, ref btw_a)) = s.btw_banner {
        view = view.child(
            row()
                .key("session-btw-wrap")
                .w_full()
                .center()
                .px(28.0)
                .pb(8.0)
                .child(render_btw_side_card(t, btw_q, btw_a)),
        );
    }

    if let Some(ref q) = pending_question {
        view = view.child(
            row()
                .key("session-question-wrap")
                .w_full()
                .center()
                .px(28.0)
                .pb(8.0)
                .child(render_pending_question_card(s, t, q)),
        );
    }

    if let Some(ref live_req) = s.live_permission_request {
        view = view.child(
            row()
                .key("session-live-permission-wrap")
                .w_full()
                .center()
                .px(28.0)
                .pb(10.0)
                .child(render_live_permission_approval_card(s, t, live_req)),
        );
    } else if let Some(req) = pending_approval {
        view = view.child(
            row()
                .key("session-approval-wrap")
                .w_full()
                .center()
                .px(28.0)
                .pb(10.0)
                .child(render_inline_approval_dock(t, &req)),
        );
    }

    view.child(
        row()
            .key("session-composer-wrap")
            .w_full()
            .center()
            .px(32.0)
            .pb(20.0)
            .pt(6.0)
            .child(render_elevated_composer(s, t, 860.0)),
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
    let active_proj_dir = s.effective_project_dir();
    let has_proj = active_proj_dir.is_some();
    let ws_name = s.active_project_label();
    let ws_path = active_proj_dir
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "Select a project folder (optional)".to_owned());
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
        .gap(10.0)
        .child(
            row()
                .gap(7.0)
                .center_y()
                .child(
                    row()
                        .key("home-project-picker-btn")
                        .role("button")
                        .label("Choose project working directory")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(9.0)
                        .py(4.0)
                        .gap(6.0)
                        .radius(7.0)
                        .continuous_corners()
                        .fill(if s.project_picker_open || has_proj {
                            t.surface_active
                        } else {
                            t.panel_subtle
                        })
                        .border(
                            t.hairline_width,
                            if s.project_picker_open {
                                t.accent
                            } else {
                                t.border_strong
                            },
                        )
                        .hover(t.hover)
                        .center_y()
                        .on_press(|app: &mut SonicLinuxApp| {
                            app.project_picker_open = !app.project_picker_open;
                            app.capabilities_popover_open = false;
                            app.model_picker_open = false;
                            app.context_popover_open = false;
                        })
                        .child(svg_icon(
                            if has_proj {
                                &icons::BRANCH
                            } else {
                                &icons::FOLDER
                            },
                            12.0,
                            if has_proj { t.accent } else { t.text_muted },
                        ))
                        .child(
                            text(if has_proj {
                                format!("{ws_name} / main")
                            } else {
                                "No project".to_owned()
                            })
                            .font(t.mono_xs_bold())
                            .color(if has_proj { t.text } else { t.text_muted })
                            .nowrap(),
                        )
                        .child(svg_icon(&icons::CHEVRON_DOWN, 11.0, t.text_faint)),
                )
                .child(
                    text(format!("{} saved", s.config.projects.len()))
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
                .max_w(760.0)
                .pb(44.0)
                .gap(24.0)
                .child(hero_lockup)
                .child(
                    col()
                        .w_full()
                        .child(render_elevated_composer(s, t, 760.0))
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
            .strip_suffix(".sonic")
            .or_else(|| entry.name.strip_suffix(".gguf"))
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
        let mut ctx_row = row()
            .key("composer-ctx-pills")
            .w_full()
            .gap(5.0)
            .flex_wrap()
            .center_y();
        for pill in &s.context_pills {
            let p_rm = pill.clone();
            let (badge_txt, badge_tone, short_label) =
                if let Some(sid) = pill.strip_prefix("@session:") {
                    ("SES", Tone::Info, format!("session:{sid}"))
                } else {
                    let raw = pill.trim_start_matches('@').trim();
                    let path = std::path::Path::new(raw);
                    let kind = crate::inbox::AttachmentKind::classify_path(path);
                    let fname = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or(raw)
                        .to_owned();
                    let tone = match kind {
                        crate::inbox::AttachmentKind::Image => Tone::Accent,
                        crate::inbox::AttachmentKind::Video => Tone::Info,
                        crate::inbox::AttachmentKind::Audio => Tone::Warning,
                        crate::inbox::AttachmentKind::TextFile => Tone::Success,
                        crate::inbox::AttachmentKind::BinaryFile => Tone::Neutral,
                    };
                    (kind.badge_label(), tone, fname)
                };
            ctx_row = ctx_row.child(
                row()
                    .key(format!("ctx-pill-{pill}"))
                    .role("button")
                    .label(format!("Remove {pill}"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(7.0)
                    .py(3.5)
                    .gap(5.5)
                    .radius(7.0)
                    .fill(t.panel_subtle)
                    .border(t.hairline_width, t.border_strong)
                    .hover(t.hover)
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp| app.remove_context_pill(&p_rm))
                    .child(micro_badge(t, badge_txt, badge_tone))
                    .child(text(short_label).font(t.mono_xs()).color(t.text).nowrap())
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
        .placeholder(
            "Ask anything. / skills & commands, @ files or @session:, $ subagents",
            t.text_faint,
        )
        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
            app.completion_dismissed = false;
            &mut app.composer
        }))
        .on_submit(|app: &mut SonicLinuxApp, _tx| {
            if app.active_composer_completions().is_some()
                && app.composer.text.split_whitespace().count() == 1
                && (app.composer.text.starts_with('/')
                    || app.composer.text.ends_with('@')
                    || app.composer.text.starts_with('$'))
            {
                let idx = app.completion_selected_idx;
                app.accept_composer_completion(idx);
            } else {
                app.submit_composer();
            }
        });

    let left_controls = row()
        .gap(4.0)
        .grow(1.0)
        .min_w(0.0)
        .clip_x()
        .center_y()
        .child(
            row()
                .key("chip-at-file")
                .role("button")
                .label("Attach file from computer")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(26.0, 26.0)
                .radius(6.0)
                .continuous_corners()
                .hover(t.hover)
                .center()
                .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Attach File to Prompt Context".into(),
                        ..Default::default()
                    };
                    tx.open_file(opts, |app: &mut SonicLinuxApp, res, _| {
                        if let Ok(Some(path)) = res {
                            app.attach_local_file(&path);
                        }
                    });
                })
                .child(svg_icon(&icons::PLUS, 14.0, t.text_muted)),
        )
        .child(
            row()
                .key("chip-slash-skills")
                .role("button")
                .label("Invoke skill or slash command")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(3.5)
                .gap(3.5)
                .radius(6.0)
                .continuous_corners()
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp, tx: &mut Tx| {
                    app.composer.text = "/".to_owned();
                    app.composer.focus = 1;
                    app.composer.anchor = 1;
                    app.completion_selected_idx = 0;
                    app.completion_dismissed = false;
                    tx.focus("sonic-composer-input", false);
                })
                .child(svg_icon(&icons::POST_SKILL, 12.0, t.accent))
                .child(
                    text(format!("/ ({})", s.harness.skills.len()))
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
        .child(
            row()
                .key("composer-paste-img-btn")
                .role("button")
                .label("Paste clipboard image (Ctrl+Shift+V)")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(26.0, 26.0)
                .radius(6.0)
                .continuous_corners()
                .hover(t.hover)
                .center()
                .on_press(|app: &mut SonicLinuxApp| app.paste_clipboard_image())
                .child(svg_icon(&icons::COPY, 13.0, t.text_muted)),
        )
        .child(
            row()
                .key("composer-voice-btn")
                .role("button")
                .label(if s.dictation_active {
                    "Stop voice dictation"
                } else {
                    "Push-to-talk voice dictation"
                })
                .focusable(true)
                .cursor(Cursor::Pointer)
                .size(26.0, 26.0)
                .radius(6.0)
                .continuous_corners()
                .fill(if s.dictation_active {
                    t.danger_subtle
                } else {
                    Color::TRANSPARENT
                })
                .border(
                    t.hairline_width,
                    if s.dictation_active {
                        t.danger.alpha(0.55)
                    } else {
                        Color::TRANSPARENT
                    },
                )
                .hover(t.hover)
                .center()
                .on_press(|app: &mut SonicLinuxApp| app.toggle_voice_dictation())
                .child(svg_icon(
                    &icons::WAVEFORM,
                    13.0,
                    if s.dictation_active {
                        t.danger
                    } else {
                        t.text_muted
                    },
                )),
        )
        .child(
            row()
                .key("picker-autonomy")
                .role("button")
                .label("Cycle mode")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.5)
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
                .min_w(0.0)
                .shrink()
                .clip_x()
                .px(6.5)
                .py(4.0)
                .gap(4.5)
                .radius(6.0)
                .continuous_corners()
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| {
                    app.capabilities_popover_open = !app.capabilities_popover_open;
                    app.model_picker_open = false;
                    app.context_popover_open = false;
                })
                .child(row().shrink_by(0.0).child(svg_icon(
                    &icons::SHIELD,
                    12.0,
                    t.tone_fg(policy_tone),
                )))
                .child(
                    text(policy_summary)
                        .font(t.text_xs())
                        .color(t.text_muted)
                        .min_w(0.0)
                        .shrink()
                        .truncate(),
                ),
        );

    let thinking_on = s.active_enable_thinking();
    let thinking_pill = row()
        .key("composer-thinking-pill")
        .role("button")
        .label("Toggle Thinking / Reasoning Mode for this session")
        .focusable(true)
        .cursor(Cursor::Pointer)
        .shrink_by(0.0)
        .px(6.5)
        .py(3.5)
        .gap(4.0)
        .radius(6.0)
        .continuous_corners()
        .fill(if thinking_on {
            t.accent_subtle
        } else {
            t.panel_subtle
        })
        .border(
            t.hairline_width,
            if thinking_on {
                t.accent.alpha(0.55)
            } else {
                t.border_subtle
            },
        )
        .hover(t.hover)
        .center_y()
        .on_press(|app: &mut SonicLinuxApp| app.toggle_active_thinking())
        .child(svg_icon(
            &icons::BRAIN,
            11.5,
            if thinking_on { t.accent } else { t.text_faint },
        ))
        .child(
            text(if thinking_on {
                "Think: On"
            } else {
                "Think: Off"
            })
            .font(t.mono_xs_bold())
            .color(if thinking_on { t.accent } else { t.text_muted })
            .nowrap(),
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
        .min_w(0.0)
        .shrink()
        .clip_x()
        .px(7.0)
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

    let ctx_budget_k = u64::from(s.active_context_window_k()).max(4);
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
            app.context_popover_open = !app.context_popover_open;
            app.model_picker_open = false;
            app.capabilities_popover_open = false;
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

    let effort_pill = row()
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
        );

    let model_row = col()
        .key("composer-model-row")
        .w_full()
        .min_w(0.0)
        .gap(6.0)
        .child(el().w_full().h(t.hairline_width).fill(t.border_subtle))
        .child(
            row()
                .w_full()
                .min_w(0.0)
                .gap(8.0)
                .justify_between()
                .center_y()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .clip_x()
                        .center_y()
                        .child(model_pill),
                )
                .child(
                    row()
                        .shrink_by(0.0)
                        .gap(5.0)
                        .center_y()
                        .child(thinking_pill)
                        .child(context_pill)
                        .child(effort_pill),
                ),
        );

    let send_btn = if s.live_gen.active {
        row()
            .key("composer-send-btn")
            .role("button")
            .label("Stop generation")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .shrink_by(0.0)
            .size(30.0, 30.0)
            .radius(999.0)
            .fill(t.danger)
            .border(1.0, t.danger)
            .hover(t.danger.brightness(1.1))
            .center()
            .on_press(|app: &mut SonicLinuxApp| app.stop_generation())
            .child(svg_icon(&icons::STOP, 13.0, t.on_accent))
    } else {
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
            ))
    };

    let toolbar = row()
        .key("composer-toolbar")
        .w_full()
        .min_w(0.0)
        .gap(8.0)
        .justify_between()
        .center_y()
        .child(left_controls)
        .child(send_btn);

    let composer_card =
        apply_composer_elevation(t, box_col.child(input).child(model_row).child(toolbar));

    let mut stack = col()
        .key("composer-stack")
        .w_full()
        .max_w(max_width)
        .gap(6.0);

    // Floating interactive autocomplete popover for `/skills`, `@files`, and `$subagents/macros`
    if let Some((trig_kind, items)) = s.active_composer_completions() {
        let hdr_text = match trig_kind {
            ComposerTriggerKind::Slash => format!(
                "Skills & commands · {} installed · Tab/Click to insert",
                s.harness.skills.len()
            ),
            ComposerTriggerKind::File => {
                "Workspace files & @session:<id> references · Tab/Click to attach".to_owned()
            }
            ComposerTriggerKind::AgentOrMacro => {
                "Sub-agents & prompt macros · Tab/Click to insert".to_owned()
            }
        };
        let selected_idx = s.completion_selected_idx.min(items.len().saturating_sub(1));
        let mut list = col().w_full().gap(2.0);
        for (idx, item) in items.iter().enumerate() {
            let active = idx == selected_idx;
            list = list.child(
                row()
                    .key(format!("composer-ac-{idx}"))
                    .role("button")
                    .label(item.title.clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(9.0)
                    .py(6.0)
                    .gap(8.0)
                    .radius(7.0)
                    .fill(if active {
                        t.surface_active
                    } else {
                        Color::TRANSPARENT
                    })
                    .hover(t.hover)
                    .justify_between()
                    .center_y()
                    .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                        app.accept_composer_completion(idx);
                        tx.focus("sonic-composer-input", false);
                    })
                    .child(
                        row()
                            .gap(7.0)
                            .grow(1.0)
                            .min_w(0.0)
                            .center_y()
                            .child(svg_icon(
                                if item.is_skill {
                                    &icons::POST_SKILL
                                } else if item.badge == "session" {
                                    &icons::WORKSPACE
                                } else if trig_kind == ComposerTriggerKind::File {
                                    &icons::CODE
                                } else {
                                    &icons::TERMINAL
                                },
                                12.5,
                                if active || item.is_skill {
                                    t.accent
                                } else {
                                    t.text_muted
                                },
                            ))
                            .child(
                                text(item.title.clone())
                                    .font(t.mono_xs_bold())
                                    .color(t.text)
                                    .nowrap(),
                            )
                            .child(
                                text(item.subtitle.clone())
                                    .font(t.text_xs())
                                    .color(t.text_faint)
                                    .grow(1.0)
                                    .min_w(0.0)
                                    .truncate(),
                            ),
                    )
                    .child(micro_badge(
                        t,
                        item.badge.clone(),
                        if item.is_skill {
                            Tone::Accent
                        } else {
                            Tone::Neutral
                        },
                    )),
            );
        }
        let ac_box = apply_floating_elevation(
            t,
            col()
                .key("composer-autocomplete-popover")
                .w_full()
                .padding(8.0)
                .gap(5.0)
                .radius(12.0)
                .continuous_corners()
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_strong)
                .child(
                    row()
                        .w_full()
                        .px(4.0)
                        .justify_between()
                        .center_y()
                        .child(text(hdr_text).font(t.text_2xs()).color(t.text_faint))
                        .child(
                            row()
                                .key("composer-ac-close")
                                .role("button")
                                .label("Dismiss completions")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(5.0)
                                .py(1.5)
                                .radius(4.0)
                                .hover(t.hover)
                                .on_press(|app: &mut SonicLinuxApp| {
                                    app.completion_dismissed = true;
                                })
                                .child(text("Esc").font(t.mono_xs()).color(t.text_faint)),
                        ),
                )
                .child(
                    col()
                        .w_full()
                        .max_h(230.0)
                        .scroll(ScrollSpec::default())
                        .child(list),
                ),
        );
        stack = stack.child(ac_box);
    }

    // Follow-up prompt queue banner when messages are queued while streaming
    if !s.queued_prompts.is_empty() {
        let preview = s.queued_prompts[0].clone();
        stack = stack.child(
            row()
                .key("composer-queue-bar")
                .w_full()
                .px(10.0)
                .py(6.0)
                .gap(8.0)
                .radius(9.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.accent.alpha(0.35))
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(6.0)
                        .grow(1.0)
                        .min_w(0.0)
                        .center_y()
                        .child(micro_badge(
                            t,
                            format!("Queued ({})", s.queued_prompts.len()),
                            Tone::Accent,
                        ))
                        .child(
                            text(preview)
                                .font(t.text_xs())
                                .color(t.text_muted)
                                .truncate(),
                        ),
                )
                .child(pill_button(
                    t,
                    "composer-queue-clear",
                    "Clear",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.queued_prompts.clear(),
                )),
        );
    }

    stack.child(composer_card)
}

fn risk_tier_tone(risk: RiskTier) -> Tone {
    match risk {
        RiskTier::Safe => Tone::Success,
        RiskTier::Low => Tone::Info,
        RiskTier::Medium => Tone::Accent,
        RiskTier::High => Tone::Warning,
        RiskTier::Critical | RiskTier::HardDeny => Tone::Danger,
    }
}

/// High-contrast Enterprise Live Permission Approval Card docked above the composer
/// while the tool call is genuinely paused on a blocking `tokio::sync::oneshot`.
fn render_live_permission_approval_card(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    req: &LivePermissionRequest,
) -> El {
    let eval = &req.evaluation;
    let risk_tone = risk_tier_tone(eval.risk);
    let accent_color = t.tone_fg(risk_tone);
    let is_hard_deny = eval.decision == PermissionAction::HardDeny;
    let queue_extra = s.pending_permission_queue.len();

    // Collect distinct threat categories from AST report
    let mut categories: Vec<&'static str> = Vec::new();
    if let Some(ref rep) = eval.threat_report {
        for f in &rep.findings {
            let lbl = f.category.label();
            if !categories.contains(&lbl) {
                categories.push(lbl);
            }
        }
    }

    let mut header_badges = row()
        .key("live-perm-badges")
        .gap(6.0)
        .shrink_by(0.0)
        .flex_wrap()
        .center_y()
        .child(micro_badge(t, eval.risk.label(), risk_tone));
    for (idx, cat) in categories.iter().take(2).enumerate() {
        header_badges = header_badges.child(
            row()
                .key(format!("live-perm-cat-{idx}"))
                .child(micro_badge(t, *cat, Tone::Warning)),
        );
    }
    if queue_extra > 0 {
        header_badges = header_badges.child(row().key("live-perm-queue-cnt").child(micro_badge(
            t,
            format!("+{queue_extra} queued"),
            Tone::Neutral,
        )));
    }

    let mut card = col()
        .key(format!("live-permission-card-{}", req.request_id))
        .w_full()
        .max_w(860.0)
        .padding(14.0)
        .gap(10.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(1.25, accent_color.alpha(0.75))
        .child(
            row()
                .key("live-perm-hdr")
                .w_full()
                .justify_between()
                .center_y()
                .gap(10.0)
                .child(
                    row()
                        .gap(8.0)
                        .grow(1.0)
                        .min_w(0.0)
                        .center_y()
                        .child(svg_icon(
                            if is_hard_deny || eval.risk == RiskTier::Critical {
                                &icons::WARNING
                            } else {
                                &icons::SHIELD
                            },
                            16.0,
                            accent_color,
                        ))
                        .child(
                            text(format!("Approval Required · {}", req.tool_name))
                                .font(t.text_sm_bold())
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(format!("paused {}", req.created_at))
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .nowrap(),
                        ),
                )
                .child(header_badges),
        )
        // Exact target command / path box
        .child(
            row()
                .key("live-perm-target-box")
                .w_full()
                .px(10.0)
                .py(8.0)
                .gap(8.0)
                .radius(8.0)
                .fill(t.code_bg)
                .border(t.hairline_width, accent_color.alpha(0.35))
                .center_y()
                .child(svg_icon(&icons::TERMINAL, 13.0, accent_color))
                .child(
                    text(req.target.clone())
                        .font(t.mono_xs_bold())
                        .color(t.text)
                        .grow(1.0)
                        .selectable(true)
                        .wrap(),
                ),
        )
        // Primary policy explanation
        .child(
            text(eval.reason.clone())
                .key("live-perm-reason")
                .font(t.text_xs())
                .color(t.text_muted)
                .wrap(),
        );

    // AST subcommands & decoded obfuscated payloads + threat findings
    if let Some(ref rep) = eval.threat_report {
        if !rep.normalized_subcommands.is_empty() {
            let mut ast_row = row()
                .key("live-perm-ast-row")
                .w_full()
                .gap(5.0)
                .flex_wrap()
                .center_y()
                .child(
                    text("AST subcommands:")
                        .font(t.text_2xs())
                        .color(t.text_faint)
                        .nowrap(),
                );
            for (idx, sub) in rep.normalized_subcommands.iter().take(6).enumerate() {
                let clipped: String = sub.chars().take(64).collect();
                ast_row = ast_row.child(
                    row()
                        .key(format!("live-perm-sub-{idx}"))
                        .px(6.0)
                        .py(2.0)
                        .radius(5.0)
                        .fill(t.panel_subtle)
                        .border(t.hairline_width, t.border_subtle)
                        .child(text(clipped).font(t.mono_xs()).color(t.text_muted)),
                );
            }
            card = card.child(ast_row);
        }

        if !rep.decoded_payloads.is_empty() {
            let mut dec_col = col()
                .key("live-perm-decoded-box")
                .w_full()
                .px(10.0)
                .py(7.0)
                .gap(4.0)
                .radius(8.0)
                .fill(t.danger_subtle)
                .border(t.hairline_width, t.danger.alpha(0.45))
                .child(
                    text(format!(
                        "Obfuscated / Nested Payload Decoded ({})",
                        rep.decoded_payloads.len()
                    ))
                    .font(t.text_xs_bold())
                    .color(t.danger),
                );
            for (idx, dec) in rep.decoded_payloads.iter().take(3).enumerate() {
                let preview: String = dec.decoded_text.chars().take(140).collect();
                dec_col = dec_col.child(
                    text(format!("[{}] {}", dec.encoding, preview))
                        .key(format!("live-perm-dec-{idx}"))
                        .font(t.mono_xs())
                        .color(t.text)
                        .wrap(),
                );
            }
            card = card.child(dec_col);
        }

        if !rep.findings.is_empty() {
            let mut findings_col = col()
                .key("live-perm-findings")
                .w_full()
                .px(10.0)
                .py(7.0)
                .gap(4.0)
                .radius(8.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle);
            for (idx, f) in rep.findings.iter().take(4).enumerate() {
                findings_col = findings_col.child(
                    row()
                        .key(format!("live-perm-finding-{idx}"))
                        .w_full()
                        .gap(6.0)
                        .center_y()
                        .child(micro_badge(t, f.risk.label(), risk_tier_tone(f.risk)))
                        .child(
                            text(format!("{} — {}", f.title, f.detail))
                                .font(t.text_xs())
                                .color(t.text)
                                .grow(1.0)
                                .min_w(0.0)
                                .wrap(),
                        ),
                );
            }
            card = card.child(findings_col);
        }
    }

    // Affected paths
    if !eval.affected_paths.is_empty() {
        let mut paths_row = row()
            .key("live-perm-paths")
            .w_full()
            .gap(5.0)
            .flex_wrap()
            .center_y()
            .child(
                text("Affected paths:")
                    .font(t.text_2xs())
                    .color(t.text_faint)
                    .nowrap(),
            );
        for (idx, p) in eval.affected_paths.iter().take(5).enumerate() {
            paths_row = paths_row.child(
                row()
                    .key(format!("live-perm-path-{idx}"))
                    .px(6.0)
                    .py(2.0)
                    .radius(5.0)
                    .fill(t.code_bg)
                    .border(t.hairline_width, t.border_subtle)
                    .child(text(p.clone()).font(t.mono_xs()).color(t.text)),
            );
        }
        card = card.child(paths_row);
    }

    // Pre-execution snapshot guarantee
    if req.snapshot_guaranteed {
        card = card.child(
            row()
                .key("live-perm-snapshot-guarantee")
                .w_full()
                .gap(6.0)
                .center_y()
                .child(svg_icon(&icons::CIRCLE_CHECK, 12.5, t.success))
                .child(
                    text("Pre-execution workspace snapshot & rollback guarantee active before any file mutation.")
                        .font(t.text_2xs())
                        .color(t.success),
                ),
        );
    }

    // Required typed confirmation input box for HardDeny overrides
    if is_hard_deny {
        let expected_phrase = eval
            .confirmation_phrase
            .as_deref()
            .unwrap_or("CONFIRM DESTRUCTIVE ACTION");
        let phrase_matches = eval.verify_hard_deny_phrase(&s.permission_phrase_input.text);
        card = card.child(
            col()
                .key("live-perm-hard-deny-box")
                .w_full()
                .px(10.0)
                .py(8.0)
                .gap(6.0)
                .radius(8.0)
                .fill(t.danger_subtle)
                .border(1.0, t.danger.alpha(0.6))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text(format!(
                                "HARD DENY OVERRIDE: Type exact phrase `{expected_phrase}` to approve once:"
                            ))
                            .font(t.text_xs_bold())
                            .color(t.danger),
                        )
                        .child(micro_badge(
                            t,
                            if phrase_matches {
                                "Phrase verified"
                            } else {
                                "Phrase required"
                            },
                            if phrase_matches {
                                Tone::Success
                            } else {
                                Tone::Danger
                            },
                        )),
                )
                .child(
                    row()
                        .w_full()
                        .px(9.0)
                        .py(5.0)
                        .radius(7.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.permission_phrase_input, t.mono_xs_bold())
                                .key("live-perm-phrase-input")
                                .label("HardDeny confirmation phrase")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder(expected_phrase, t.text_faint)
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.permission_phrase_input
                                })),
                        ),
                ),
        );
    }

    // Action buttons row
    let mut right_btns = row()
        .key("live-perm-action-btns")
        .gap(6.0)
        .flex_wrap()
        .center_y()
        .child(pill_button(
            t,
            "live-perm-deny",
            "Deny",
            false,
            false,
            |app: &mut SonicLinuxApp| app.resolve_live_permission(PermissionGrantChoice::Deny),
        ))
        .child(pill_button(
            t,
            "live-perm-once",
            "Approve Once",
            false,
            is_hard_deny,
            |app: &mut SonicLinuxApp| {
                app.resolve_live_permission(PermissionGrantChoice::ApproveOnce);
            },
        ));

    if !is_hard_deny {
        right_btns = right_btns
            .child(pill_button(
                t,
                "live-perm-session",
                "Allow Session",
                false,
                false,
                |app: &mut SonicLinuxApp| {
                    app.resolve_live_permission(PermissionGrantChoice::AllowSession);
                },
            ))
            .child(pill_button(
                t,
                "live-perm-always",
                "Always Allow",
                false,
                true,
                |app: &mut SonicLinuxApp| {
                    app.resolve_live_permission(PermissionGrantChoice::AlwaysAllow);
                },
            ));
    }

    let emergency_btn = row()
        .key("live-perm-emergency-stop")
        .role("button")
        .label("Emergency Stop All")
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(10.0)
        .py(5.5)
        .gap(5.0)
        .radius(7.0)
        .continuous_corners()
        .fill(t.danger)
        .border(1.0, t.danger)
        .hover(t.danger.brightness(1.1))
        .center_y()
        .on_press(|app: &mut SonicLinuxApp| app.emergency_kill_all())
        .child(svg_icon(&icons::STOP, 11.5, t.on_accent))
        .child(
            text("Emergency Stop All")
                .font(t.text_xs_bold())
                .color(t.on_accent)
                .nowrap(),
        );

    apply_composer_elevation(
        t,
        card.child(
            row()
                .key("live-perm-footer")
                .w_full()
                .justify_between()
                .center_y()
                .gap(8.0)
                .flex_wrap()
                .child(emergency_btn)
                .child(right_btns),
        ),
    )
}

fn render_inline_approval_dock(t: &SonicTokens, req: &PendingApproval) -> El {
    apply_composer_elevation(
        t,
        col()
            .key("inline-approval-dock")
            .w_full()
            .max_w(860.0)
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
    is_bookmarked: bool,
    is_last_asst: bool,
) -> El {
    let eid = entry.id.clone();

    match &entry.kind {
        // Right-aligned sleek user message bubble with attachment chips + Copy / Edit / Fork controls
        TimelineEntryKind::UserPrompt => {
            let copy_body = entry.body.clone();
            let eid_edit = eid.clone();
            let eid_fork = eid.clone();
            let mut bubble = col()
                .max_w(600.0)
                .px(16.0)
                .py(11.0)
                .gap(8.0)
                .radius(14.0)
                .continuous_corners()
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_strong);

            if !entry.attachments.is_empty() {
                let mut att_row = row().w_full().gap(6.0).flex_wrap().center_y();
                let mut preview_row = row().w_full().gap(8.0).flex_wrap().center_y();
                let mut user_gallery: Vec<ViewerImageItem> = Vec::new();
                for att in &entry.attachments {
                    for img_path in att.image_paths.iter().take(4) {
                        let p = std::path::PathBuf::from(img_path);
                        if p.is_file() {
                            user_gallery.push(ViewerImageItem {
                                path: p,
                                title: att.display_name.clone(),
                                source_url: None,
                            });
                        }
                    }
                }
                let mut has_previews = false;
                let mut gallery_cursor = 0usize;
                for (aidx, att) in entry.attachments.iter().enumerate() {
                    let tone = match att.kind {
                        crate::inbox::AttachmentKind::Image => Tone::Accent,
                        crate::inbox::AttachmentKind::Video => Tone::Info,
                        crate::inbox::AttachmentKind::Audio => Tone::Warning,
                        crate::inbox::AttachmentKind::TextFile => Tone::Success,
                        crate::inbox::AttachmentKind::BinaryFile => Tone::Neutral,
                    };
                    let mut chip = row()
                        .key(format!("u-att-{eid}-{aidx}"))
                        .px(7.0)
                        .py(3.5)
                        .gap(5.0)
                        .radius(7.0)
                        .fill(t.panel_subtle)
                        .border(t.hairline_width, t.border_strong)
                        .center_y()
                        .child(micro_badge(t, att.kind.badge_label(), tone))
                        .child(
                            text(att.display_name.clone())
                                .font(t.mono_xs_bold())
                                .color(t.text)
                                .nowrap(),
                        );
                    if let Some(ref detail) = att.detail {
                        chip = chip.child(
                            text(detail.clone())
                                .font(t.text_2xs())
                                .color(t.text_faint)
                                .nowrap(),
                        );
                    }
                    att_row = att_row.child(chip);
                    for (pidx, img_path) in att.image_paths.iter().take(4).enumerate() {
                        let path_ref = std::path::Path::new(img_path);
                        if path_ref.is_file() {
                            let img = s.load_timeline_image(path_ref, 280.0);
                            let open_items = user_gallery.clone();
                            let open_idx = gallery_cursor;
                            gallery_cursor += 1;
                            has_previews = true;
                            preview_row = preview_row.child(
                                col()
                                    .key(format!("u-img-{eid}-{aidx}-{pidx}"))
                                    .role("button")
                                    .label(format!("Inspect attached image {}", att.display_name))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .w(240.0)
                                    .h(145.0)
                                    .radius(9.0)
                                    .continuous_corners()
                                    .fill(t.panel_subtle)
                                    .border(t.hairline_width, t.border_strong)
                                    .hover(t.hover)
                                    .on_press(move |app: &mut SonicLinuxApp| {
                                        app.open_image_viewer(open_items.clone(), open_idx);
                                    })
                                    .child(
                                        el().w_full()
                                            .h_full()
                                            .radius(8.0)
                                            .pixels_fit(img.pixels(), SurfaceFit::Fit),
                                    ),
                            );
                        }
                    }
                }
                bubble = bubble.child(att_row);
                if has_previews {
                    bubble = bubble.child(preview_row);
                }
            }

            if !entry.body.is_empty() {
                bubble = bubble.child(
                    text(entry.body.clone())
                        .font(t.text_body())
                        .color(t.text)
                        .selectable(true)
                        .wrap(),
                );
                let user_links = extract_markdown_http_links(&entry.body);
                if !user_links.is_empty() {
                    bubble = bubble.child(render_timeline_link_buttons(
                        t,
                        &format!("u-link-{eid}"),
                        &user_links,
                    ));
                }
            }

            col()
                .key(format!("tl-user-{eid}"))
                .w_full()
                .gap(4.0)
                .child(row().w_full().justify_end().child(bubble))
                .child(
                    row()
                        .w_full()
                        .justify_end()
                        .gap(4.0)
                        .center_y()
                        .child(
                            text(entry.timestamp.clone())
                                .font(t.mono_xs())
                                .color(t.text_faint),
                        )
                        .child(msg_action_chip(
                            t,
                            format!("u-copy-{eid}"),
                            "Copy",
                            &icons::COPY,
                            move |app, tx| {
                                tx.copy(copy_body.clone());
                                app.last_notice = Some("Copied prompt to clipboard.".to_owned());
                            },
                        ))
                        .child(msg_action_chip(
                            t,
                            format!("u-edit-{eid}"),
                            "Edit",
                            &icons::EDIT,
                            move |app, tx| {
                                app.edit_and_resend_message(&eid_edit);
                                tx.focus("sonic-composer-input", false);
                            },
                        ))
                        .child(msg_action_chip(
                            t,
                            format!("u-fork-{eid}"),
                            "Fork",
                            &icons::FORK,
                            move |app, _| app.fork_from_message(&eid_fork),
                        )),
                )
        }

        TimelineEntryKind::AssistantReply { tok_per_sec_tenths } => {
            let mut right_meta = row().gap(6.0).shrink_by(0.0).center_y();
            if is_bookmarked {
                right_meta = right_meta.child(micro_badge(t, "Saved", Tone::Warning));
            }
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

            let copy_body = entry.body.clone();
            let eid_fork = eid.clone();
            let eid_bm = eid.clone();
            let mut action_strip = row()
                .w_full()
                .pt(2.0)
                .gap(4.0)
                .center_y()
                .child(msg_action_chip(
                    t,
                    format!("a-copy-{eid}"),
                    "Copy",
                    &icons::COPY,
                    move |app, tx| {
                        tx.copy(copy_body.clone());
                        app.last_notice = Some("Copied response Markdown to clipboard.".to_owned());
                    },
                ))
                .child(msg_action_chip(
                    t,
                    format!("a-fork-{eid}"),
                    "Fork here",
                    &icons::FORK,
                    move |app, _| app.fork_from_message(&eid_fork),
                ))
                .child(msg_action_chip(
                    t,
                    format!("a-bm-{eid}"),
                    if is_bookmarked {
                        "Unbookmark"
                    } else {
                        "Bookmark"
                    },
                    &icons::PIN_ICON,
                    move |app, _| app.toggle_bookmark_entry(&eid_bm),
                ));

            if is_last_asst {
                action_strip = action_strip
                    .child(msg_action_chip(
                        t,
                        format!("a-regen-{eid}"),
                        "Regenerate",
                        &icons::REFRESH,
                        |app, _| app.regenerate_last_response(),
                    ))
                    .child(msg_action_chip(
                        t,
                        format!("a-distill-{eid}"),
                        "Distill skill",
                        &icons::POST_SKILL,
                        |app, _| app.distill_session_to_skill(),
                    ));
            }

            let md_embeds = extract_markdown_image_embeds(&entry.body);
            let http_links = extract_markdown_http_links(&entry.body);
            let display_markdown = if md_embeds.is_empty() {
                entry.body.clone()
            } else {
                strip_local_markdown_image_embeds(&entry.body)
            };

            let mut reply_col = col()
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
                .child(render_markdown(
                    t,
                    format!("tl-md-{eid}"),
                    &display_markdown,
                ));

            if !md_embeds.is_empty() || !entry.attachments.is_empty() {
                let mut gallery_items: Vec<ViewerImageItem> = Vec::new();
                let single_embed = md_embeds.len() == 1;
                for emb in md_embeds.iter().take(12) {
                    let inferred_source = emb.source_url.clone().or_else(|| {
                        http_links
                            .iter()
                            .find(|(lbl, _)| {
                                !lbl.is_empty()
                                    && (lbl.eq_ignore_ascii_case(&emb.alt)
                                        || emb
                                            .alt
                                            .to_ascii_lowercase()
                                            .contains(&lbl.to_ascii_lowercase()))
                            })
                            .or_else(|| single_embed.then(|| http_links.first()).flatten())
                            .map(|(_, u)| u.clone())
                    });
                    gallery_items.push(ViewerImageItem {
                        path: emb.path.clone(),
                        title: emb.alt.clone(),
                        source_url: inferred_source,
                    });
                }
                for att in &entry.attachments {
                    for img_path in att.image_paths.iter().take(4) {
                        let p = std::path::PathBuf::from(img_path);
                        let p_lossy = p.to_string_lossy();
                        if p.is_file()
                            && !gallery_items
                                .iter()
                                .any(|g| g.path.to_string_lossy().eq_ignore_ascii_case(&p_lossy))
                        {
                            gallery_items.push(ViewerImageItem {
                                path: p,
                                title: att.display_name.clone(),
                                source_url: None,
                            });
                        }
                    }
                }

                if !gallery_items.is_empty() {
                    let multi = gallery_items.len() > 1;
                    let card_w = if multi { 286.0 } else { 440.0 };
                    let pic_w = card_w - 16.0;
                    let pic_h = if multi { 196.0 } else { 268.0 };

                    let mut media_gallery = row()
                        .key(format!("tl-asst-media-{eid}"))
                        .w_full()
                        .gap(10.0)
                        .flex_wrap()
                        .center_y();

                    for (gidx, item) in gallery_items.iter().enumerate() {
                        let img = s.load_timeline_image(&item.path, 480.0);
                        let open_items = gallery_items.clone();
                        let open_items_btn = gallery_items.clone();
                        let title_label = item.title.clone();
                        let mut footer_actions = row().gap(5.0).shrink_by(0.0).center_y();

                        if let Some(ref src_u) = item.source_url {
                            let open_u = src_u.clone();
                            footer_actions = footer_actions.child(
                                row()
                                    .key(format!("a-img-src-{eid}-{gidx}"))
                                    .role("button")
                                    .label(format!("Open source {src_u}"))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.5)
                                    .py(3.0)
                                    .gap(4.0)
                                    .radius(6.0)
                                    .fill(t.accent_subtle)
                                    .border(t.hairline_width, t.accent.alpha(0.35))
                                    .hover(t.hover)
                                    .center_y()
                                    .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                                        tx.copy(open_u.clone());
                                        open_url_in_default_browser(&open_u);
                                        app.last_notice =
                                            Some(format!("Opened image source: {open_u}"));
                                    })
                                    .child(svg_icon(&icons::GLOBE, 10.5, t.accent))
                                    .child(
                                        text("Source")
                                            .font(t.mono_xs_bold())
                                            .color(t.accent)
                                            .nowrap(),
                                    ),
                            );
                        }

                        footer_actions = footer_actions.child(
                            row()
                                .key(format!("a-img-view-{eid}-{gidx}"))
                                .role("button")
                                .label(format!("Open {} in Image Viewer", item.title))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.5)
                                .py(3.0)
                                .gap(4.0)
                                .radius(6.0)
                                .fill(t.panel)
                                .border(t.hairline_width, t.border_strong)
                                .hover(t.hover)
                                .center_y()
                                .on_press(move |app: &mut SonicLinuxApp| {
                                    app.open_image_viewer(open_items_btn.clone(), gidx);
                                })
                                .child(svg_icon(&icons::MAGNIFYING_GLASS, 10.5, t.text_muted))
                                .child(
                                    text("View")
                                        .font(t.mono_xs_bold())
                                        .color(t.text_muted)
                                        .nowrap(),
                                ),
                        );

                        media_gallery = media_gallery.child(
                            col()
                                .key(format!("a-img-{eid}-{gidx}"))
                                .w(card_w)
                                .gap(6.0)
                                .padding(8.0)
                                .radius(11.0)
                                .continuous_corners()
                                .fill(t.panel_subtle)
                                .border(t.hairline_width, t.border_strong)
                                .child(
                                    col()
                                        .key(format!("a-img-hit-{eid}-{gidx}"))
                                        .role("button")
                                        .label(format!(
                                            "Inspect {} in full Image Viewer",
                                            item.title
                                        ))
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .w(pic_w)
                                        .h(pic_h)
                                        .radius(8.0)
                                        .continuous_corners()
                                        .fill(t.code_bg)
                                        .hover(t.hover)
                                        .on_press(move |app: &mut SonicLinuxApp| {
                                            app.open_image_viewer(open_items.clone(), gidx);
                                        })
                                        .child(
                                            el().w_full()
                                                .h_full()
                                                .radius(8.0)
                                                .pixels_fit(img.pixels(), SurfaceFit::Fit),
                                        ),
                                )
                                .child(
                                    row()
                                        .w_full()
                                        .justify_between()
                                        .center_y()
                                        .gap(6.0)
                                        .child(
                                            text(title_label)
                                                .font(t.text_xs_bold())
                                                .color(t.text)
                                                .min_w(0.0)
                                                .truncate(),
                                        )
                                        .child(footer_actions),
                                ),
                        );
                    }

                    let mut gallery_wrap = col().w_full().gap(6.0);
                    if multi {
                        let open_all = gallery_items.clone();
                        let count = gallery_items.len();
                        gallery_wrap = gallery_wrap.child(
                            row()
                                .w_full()
                                .justify_between()
                                .center_y()
                                .child(
                                    text(format!("Image Gallery · {count} images (click any image to inspect)"))
                                        .font(t.text_xs_bold())
                                        .color(t.text_muted),
                                )
                                .child(
                                    row()
                                        .key(format!("a-gallery-open-{eid}"))
                                        .role("button")
                                        .label(format!("Open all {count} images in Image Viewer"))
                                        .focusable(true)
                                        .cursor(Cursor::Pointer)
                                        .px(8.0)
                                        .py(3.5)
                                        .gap(5.0)
                                        .radius(6.0)
                                        .fill(t.accent_subtle)
                                        .border(t.hairline_width, t.accent.alpha(0.35))
                                        .hover(t.hover)
                                        .center_y()
                                        .on_press(move |app: &mut SonicLinuxApp| {
                                            app.open_image_viewer(open_all.clone(), 0);
                                        })
                                        .child(svg_icon(&icons::MAGNIFYING_GLASS, 11.0, t.accent))
                                        .child(
                                            text(format!("Open Gallery ({count})"))
                                                .font(t.mono_xs_bold())
                                                .color(t.accent)
                                                .nowrap(),
                                        ),
                                ),
                        );
                    }
                    gallery_wrap = gallery_wrap.child(media_gallery);
                    reply_col = reply_col.child(gallery_wrap);
                }
            }

            if !http_links.is_empty() {
                reply_col = reply_col.child(render_timeline_link_buttons(
                    t,
                    &format!("a-link-{eid}"),
                    &http_links,
                ));
            }

            reply_col.child(action_strip)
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
                                .color(t.text_muted)
                                .selectable(true)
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
                let tool_links = extract_markdown_http_links(&entry.body);
                let tool_embeds = extract_markdown_image_embeds(&entry.body);
                let mut tool_out_col = col()
                    .w_full()
                    .px(10.0)
                    .py(8.0)
                    .gap(8.0)
                    .radius(8.0)
                    .fill(t.code_bg)
                    .border(t.hairline_width, t.border_subtle)
                    .child(
                        text(entry.body.clone())
                            .font(t.mono_xs())
                            .color(t.text_muted)
                            .selectable(true)
                            .wrap(),
                    );
                if !tool_embeds.is_empty() {
                    let tool_gallery: Vec<ViewerImageItem> = tool_embeds
                        .iter()
                        .take(8)
                        .map(|e| ViewerImageItem {
                            path: e.path.clone(),
                            title: e.alt.clone(),
                            source_url: e.source_url.clone(),
                        })
                        .collect();
                    let mut thumbs = row().w_full().gap(6.0).flex_wrap().center_y();
                    for (tidx, item) in tool_gallery.iter().enumerate() {
                        let img = s.load_timeline_image(&item.path, 160.0);
                        let open_items = tool_gallery.clone();
                        thumbs = thumbs.child(
                            col()
                                .key(format!("tool-img-{eid}-{tidx}"))
                                .role("button")
                                .label(format!("Inspect tool image {}", item.title))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .w(132.0)
                                .h(92.0)
                                .radius(7.0)
                                .continuous_corners()
                                .fill(t.panel_subtle)
                                .border(t.hairline_width, t.border_strong)
                                .hover(t.hover)
                                .on_press(move |app: &mut SonicLinuxApp| {
                                    app.open_image_viewer(open_items.clone(), tidx);
                                })
                                .child(
                                    el().w_full()
                                        .h_full()
                                        .radius(6.0)
                                        .pixels_fit(img.pixels(), SurfaceFit::Fit),
                                ),
                        );
                    }
                    tool_out_col = tool_out_col.child(thumbs);
                }
                if !tool_links.is_empty() {
                    tool_out_col = tool_out_col.child(render_timeline_link_buttons(
                        t,
                        &format!("t-link-{eid}"),
                        &tool_links,
                    ));
                }
                body_col = body_col.child(tool_out_col);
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

        TimelineEntryKind::SkillActivated {
            skill_id,
            origin_badge,
            reason,
            explicit_slash,
            token_estimate,
        } => {
            let eid_press = eid.clone();
            let mut box_col = col()
                .key(format!("tl-skill-{eid}"))
                .w_full()
                .px(11.0)
                .py(7.5)
                .gap(6.0)
                .radius(10.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.accent.alpha(0.32))
                .child(
                    row()
                        .role("button")
                        .label(format!("Inspect skill /{skill_id}"))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .w_full()
                        .gap(7.0)
                        .justify_between()
                        .center_y()
                        .on_press(move |app: &mut SonicLinuxApp| {
                            app.toggle_timeline_entry(&eid_press);
                        })
                        .child(
                            row()
                                .gap(6.5)
                                .grow(1.0)
                                .min_w(0.0)
                                .center_y()
                                .child(svg_icon(
                                    if entry.collapsed {
                                        &icons::CHEVRON_RIGHT
                                    } else {
                                        &icons::CHEVRON_DOWN
                                    },
                                    11.0,
                                    t.text_faint,
                                ))
                                .child(svg_icon(&icons::POST_SKILL, 13.0, t.accent))
                                .child(
                                    text(format!("/{skill_id}"))
                                        .font(t.mono_xs_bold())
                                        .color(t.accent)
                                        .nowrap(),
                                )
                                .child(micro_badge(t, origin_badge.clone(), Tone::Neutral))
                                .child(
                                    text(reason.clone())
                                        .font(t.text_xs())
                                        .color(t.text_muted)
                                        .truncate(),
                                ),
                        )
                        .child(
                            row()
                                .gap(5.0)
                                .shrink_by(0.0)
                                .center_y()
                                .child(micro_badge(
                                    t,
                                    if *explicit_slash {
                                        "Slash"
                                    } else {
                                        "Smart match"
                                    },
                                    if *explicit_slash {
                                        Tone::Accent
                                    } else {
                                        Tone::Info
                                    },
                                ))
                                .child(
                                    text(format!("~{token_estimate} tok"))
                                        .font(t.mono_xs())
                                        .color(t.text_faint)
                                        .nowrap(),
                                ),
                        ),
                );
            if !entry.collapsed && !entry.body.is_empty() {
                box_col = box_col.child(
                    col()
                        .w_full()
                        .px(10.0)
                        .py(8.0)
                        .radius(7.0)
                        .fill(t.code_bg)
                        .border(t.hairline_width, t.border_subtle)
                        .child(
                            text(entry.body.clone())
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .selectable(true)
                                .wrap(),
                        ),
                );
            }
            box_col
        }
    }
}

fn msg_action_chip(
    t: &SonicTokens,
    key: String,
    label_str: &'static str,
    ic: &'static Icon,
    on_press: impl Fn(&mut SonicLinuxApp, &mut Tx) + 'static,
) -> El {
    row()
        .key(key)
        .role("button")
        .label(label_str)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(6.0)
        .py(3.0)
        .gap(4.0)
        .radius(6.0)
        .hover(t.hover)
        .center_y()
        .on_press(on_press)
        .child(svg_icon(ic, 11.0, t.text_faint))
        .child(
            text(label_str)
                .font(t.text_2xs())
                .color(t.text_faint)
                .nowrap(),
        )
}

/// In-session `Ctrl+F` transcript find bar docked at the top of the active Session canvas.
fn render_session_find_bar(s: &SonicLinuxApp, t: &SonicTokens, match_count: usize) -> El {
    let has_query = !s.session_find_input.text.trim().is_empty();
    let badge_lbl = if !has_query {
        "Find in transcript".to_owned()
    } else if match_count == 1 {
        "1 match".to_owned()
    } else {
        format!("{match_count} matches")
    };
    let badge_tone = if !has_query {
        Tone::Neutral
    } else if match_count > 0 {
        Tone::Accent
    } else {
        Tone::Warning
    };

    row()
        .key("session-find-bar")
        .w_full()
        .px(24.0)
        .py(8.0)
        .gap(10.0)
        .fill(t.panel_subtle)
        .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_strong)
        .center_y()
        .child(svg_icon(&icons::MAGNIFYING_GLASS, 13.5, t.accent))
        .child(
            row()
                .grow(1.0)
                .min_w(0.0)
                .max_w(440.0)
                .px(9.0)
                .py(5.0)
                .radius(7.0)
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_strong)
                .child(
                    text_input(&s.session_find_input, t.text_xs())
                        .key("session-find-input")
                        .label("Find in active session transcript")
                        .w_full()
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder(
                            "Search turns, code blocks, and tool outputs...",
                            t.text_faint,
                        )
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.session_find_input
                        })),
                ),
        )
        .child(micro_badge(t, badge_lbl, badge_tone))
        .child(if has_query {
            pill_button(
                t,
                "session-find-clear",
                "Clear",
                false,
                false,
                |app: &mut SonicLinuxApp| {
                    app.session_find_input.text.clear();
                    app.session_find_input.focus = 0;
                    app.session_find_input.anchor = 0;
                },
            )
        } else {
            el().key("session-find-clear-empty")
        })
        .child(
            row()
                .key("session-find-close")
                .role("button")
                .label("Close transcript find bar")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(3.0)
                .gap(5.0)
                .radius(6.0)
                .hover(t.hover)
                .center_y()
                .on_press(|app: &mut SonicLinuxApp| {
                    app.session_find_open = false;
                })
                .child(keycap(t, "Esc"))
                .child(svg_icon(&icons::CLOSE, 12.0, t.text_muted)),
        )
}

/// Floating `/btw` side-channel answer card rendered without polluting the main session transcript.
fn render_btw_side_card(t: &SonicTokens, question: &str, answer: &str) -> El {
    let copy_ans = answer.to_owned();
    apply_floating_elevation(
        t,
        col()
            .key("session-btw-card")
            .w_full()
            .max_w(860.0)
            .padding(14.0)
            .gap(8.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.card)
            .border(1.0, t.info.alpha(0.45))
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(8.0)
                    .child(
                        row()
                            .gap(7.0)
                            .grow(1.0)
                            .min_w(0.0)
                            .center_y()
                            .child(micro_badge(t, "/btw side answer", Tone::Info))
                            .child(
                                text(question.to_owned())
                                    .font(t.text_xs_bold())
                                    .color(t.text)
                                    .truncate(),
                            ),
                    )
                    .child(
                        row()
                            .gap(5.0)
                            .shrink_by(0.0)
                            .center_y()
                            .child(
                                row()
                                    .key("btw-copy-btn")
                                    .role("button")
                                    .label("Copy side answer")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(7.0)
                                    .py(3.5)
                                    .gap(4.0)
                                    .radius(6.0)
                                    .fill(t.panel_subtle)
                                    .border(t.hairline_width, t.border_subtle)
                                    .hover(t.hover)
                                    .center_y()
                                    .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                                        tx.copy(copy_ans.clone());
                                        app.last_notice = Some("Copied /btw answer.".to_owned());
                                    })
                                    .child(svg_icon(&icons::COPY, 11.5, t.text_muted))
                                    .child(text("Copy").font(t.text_2xs()).color(t.text_muted)),
                            )
                            .child(pill_button(
                                t,
                                "btw-dismiss-btn",
                                "Dismiss",
                                false,
                                false,
                                |app: &mut SonicLinuxApp| app.btw_banner = None,
                            )),
                    ),
            )
            .child(render_markdown(t, "session-btw-md", answer)),
    )
}

/// Interactive `ask_user` question card with clickable option pills and freeform input.
fn render_pending_question_card(s: &SonicLinuxApp, t: &SonicTokens, q: &PendingQuestion) -> El {
    let mut card = col()
        .key("session-question-card")
        .w_full()
        .max_w(860.0)
        .padding(14.0)
        .gap(10.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(1.0, t.accent.alpha(0.55))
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
                        .child(svg_icon(&icons::INFO, 15.0, t.accent))
                        .child(
                            text(if q.header.trim().is_empty() {
                                "Agent Question".to_owned()
                            } else {
                                q.header.clone()
                            })
                            .font(t.text_sm_bold())
                            .color(t.text),
                        ),
                )
                .child(micro_badge(t, "ask_user · input needed", Tone::Accent)),
        )
        .child(
            text(q.question.clone())
                .font(t.text_body())
                .color(t.text)
                .selectable(true)
                .wrap(),
        );

    if !q.options.is_empty() {
        let mut opts_row = row()
            .key("question-options-row")
            .w_full()
            .gap(8.0)
            .flex_wrap()
            .center_y();
        for (idx, opt) in q.options.iter().enumerate() {
            let answer_val = opt.label.clone();
            let low = answer_val.to_ascii_lowercase();
            let is_attach_option = low.contains("attach")
                || low.contains("upload")
                || low.contains("select image")
                || low.contains("pick image")
                || low.contains("choose image")
                || low.contains("choose file");
            opts_row = opts_row.child(
                col()
                    .key(format!("question-opt-{idx}"))
                    .role("button")
                    .label(opt.label.clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(11.0)
                    .py(7.0)
                    .gap(2.0)
                    .radius(8.0)
                    .continuous_corners()
                    .fill(t.panel_subtle)
                    .border(t.hairline_width, t.accent.alpha(0.4))
                    .hover(t.hover)
                    .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                        if is_attach_option {
                            let opts = FileDialogOptions {
                                title: "Attach Reference Image or File".into(),
                                ..Default::default()
                            };
                            tx.open_file(opts, |app: &mut SonicLinuxApp, res, _| {
                                if let Ok(Some(path)) = res {
                                    app.attach_local_file(&path);
                                    app.answer_pending_question(
                                        "Attached the reference image — please look it up now.",
                                    );
                                }
                            });
                        } else {
                            app.answer_pending_question(&answer_val);
                        }
                    })
                    .child(
                        text(opt.label.clone())
                            .font(t.text_xs_bold())
                            .color(t.accent)
                            .nowrap(),
                    )
                    .child(if opt.description.trim().is_empty() {
                        el().key(format!("q-opt-desc-empty-{idx}"))
                    } else {
                        text(opt.description.clone())
                            .key(format!("q-opt-desc-{idx}"))
                            .font(t.text_2xs())
                            .color(t.text_muted)
                            .max_w(260.0)
                            .wrap()
                    }),
            );
        }
        card = card.child(opts_row);
    }

    if q.allow_freeform || q.options.is_empty() {
        card = card.child(
            row()
                .key("question-freeform-row")
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(10.0)
                        .py(6.0)
                        .radius(8.0)
                        .fill(t.panel)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.question_answer_input, t.text_xs())
                                .key("session-question-input")
                                .label("Type custom answer to agent question")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder(
                                    "Or type a custom answer and press Enter...",
                                    t.text_faint,
                                )
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.question_answer_input
                                }))
                                .on_submit(|app: &mut SonicLinuxApp, _tx| {
                                    let ans = app.question_answer_input.text.clone();
                                    app.answer_pending_question(&ans);
                                }),
                        ),
                )
                .child(
                    row()
                        .key("question-attach-file-btn")
                        .role("button")
                        .label("Attach image or file to answer")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(9.0)
                        .py(6.0)
                        .gap(4.0)
                        .radius(8.0)
                        .fill(t.panel_subtle)
                        .border(t.hairline_width, t.border_strong)
                        .hover(t.hover)
                        .center_y()
                        .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                            let opts = FileDialogOptions {
                                title: "Attach Reference Image or File".into(),
                                ..Default::default()
                            };
                            tx.open_file(opts, |app: &mut SonicLinuxApp, res, _| {
                                if let Ok(Some(path)) = res {
                                    app.attach_local_file(&path);
                                    let ans = if app.question_answer_input.text.trim().is_empty() {
                                        "Attached the reference image — please look it up now."
                                            .to_owned()
                                    } else {
                                        app.question_answer_input.text.clone()
                                    };
                                    app.answer_pending_question(&ans);
                                }
                            });
                        })
                        .child(svg_icon(&icons::PLUS, 12.0, t.accent))
                        .child(text("Attach file").font(t.text_xs()).color(t.text).nowrap()),
                )
                .child(pill_button(
                    t,
                    "question-submit-btn",
                    "Send answer",
                    false,
                    true,
                    |app: &mut SonicLinuxApp| {
                        let ans = app.question_answer_input.text.clone();
                        app.answer_pending_question(&ans);
                    },
                )),
        );
    }

    apply_composer_elevation(t, card)
}

/// Live Session Todo Checklist widget (`todo_write` / `todo_read`).
fn render_session_todo_widget(t: &SonicTokens, todos: &[TodoItem]) -> El {
    let done_cnt = todos
        .iter()
        .filter(|i| i.status == TodoStatus::Completed)
        .count();
    let total = todos.len();
    let ratio = if total > 0 {
        done_cnt as f32 / total as f32
    } else {
        0.0
    };

    let mut rows = col().key("session-todo-rows").w_full().gap(4.0);
    for (idx, item) in todos.iter().enumerate() {
        let is_done = item.status == TodoStatus::Completed;
        let tone = match item.status {
            TodoStatus::Completed => Tone::Success,
            TodoStatus::InProgress => Tone::Accent,
            TodoStatus::Cancelled => Tone::Neutral,
            TodoStatus::Pending => match item.priority {
                TodoPriority::High => Tone::Warning,
                _ => Tone::Neutral,
            },
        };
        let status_icon = match item.status {
            TodoStatus::Completed => &icons::CIRCLE_CHECK,
            TodoStatus::Cancelled => &icons::CIRCLE_X,
            _ => &icons::CHECKLIST,
        };
        rows = rows.child(
            row()
                .key(format!("session-todo-{}", item.id))
                .role("button")
                .label(format!("Cycle status for {}", item.content))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(8.0)
                .py(5.0)
                .gap(8.0)
                .radius(7.0)
                .hover(t.hover)
                .justify_between()
                .center_y()
                .on_press(move |app: &mut SonicLinuxApp| {
                    if let Some(thr) = app.inbox.selected_mut()
                        && let Some(todo) = thr.todos.get_mut(idx)
                    {
                        todo.status = todo.status.next();
                    }
                    app.persist_sessions();
                })
                .child(
                    row()
                        .gap(7.0)
                        .grow(1.0)
                        .min_w(0.0)
                        .center_y()
                        .child(svg_icon(status_icon, 13.0, t.tone_fg(tone)))
                        .child(
                            text(item.content.clone())
                                .font(if is_done {
                                    t.text_xs()
                                } else {
                                    t.text_xs_bold()
                                })
                                .color(if is_done { t.text_faint } else { t.text })
                                .wrap(),
                        ),
                )
                .child(micro_badge(t, item.status.label(), tone)),
        );
    }

    col()
        .key("session-todo-widget")
        .w_full()
        .padding(12.0)
        .gap(8.0)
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
                .child(
                    row()
                        .gap(7.0)
                        .center_y()
                        .child(svg_icon(&icons::CHECKLIST, 13.5, t.accent))
                        .child(
                            text(format!("Session Checklist · {done_cnt}/{total} done"))
                                .font(t.text_xs_bold())
                                .color(t.text),
                        ),
                )
                .child(progress_meter(t, ratio, Tone::Success)),
        )
        .child(rows)
}

/// One-click Workspace Snapshot Revert / Unrevert bar when turn checkpoints exist.
fn render_snapshot_revert_bar(t: &SonicTokens, thr: &crate::inbox::InboxThread) -> El {
    let latest_snap = thr.snapshots.last();
    let latest_unrev = thr.unrevert_stack.last();
    let label = if let Some(snap) = latest_snap {
        format!("Checkpoint: {} ({} file(s))", snap.label, snap.files.len())
    } else if let Some(unrev) = latest_unrev {
        format!("Reverted: {} (ready to unrevert)", unrev.label)
    } else {
        "Workspace checkpoints".to_owned()
    };

    row()
        .key("session-snapshot-bar")
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(10.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_strong)
        .justify_between()
        .center_y()
        .child(
            row()
                .gap(7.0)
                .grow(1.0)
                .min_w(0.0)
                .center_y()
                .child(svg_icon(&icons::RESET, 13.5, t.accent))
                .child(text(label).font(t.text_xs_bold()).color(t.text).truncate())
                .child(micro_badge(
                    t,
                    format!("{} saved", thr.snapshots.len()),
                    Tone::Neutral,
                )),
        )
        .child(
            row()
                .gap(6.0)
                .shrink_by(0.0)
                .center_y()
                .child(if !thr.snapshots.is_empty() {
                    pill_button(
                        t,
                        "snapshot-revert-btn",
                        "Revert turn",
                        false,
                        false,
                        |app: &mut SonicLinuxApp| app.revert_latest_snapshot(),
                    )
                } else {
                    el().key("snapshot-revert-empty")
                })
                .child(if !thr.unrevert_stack.is_empty() {
                    pill_button(
                        t,
                        "snapshot-unrevert-btn",
                        "Unrevert",
                        false,
                        true,
                        |app: &mut SonicLinuxApp| app.unrevert_latest_snapshot(),
                    )
                } else {
                    el().key("snapshot-unrevert-empty")
                }),
        )
}

/// Renders sleek, clickable button-link pills (with domain badge, open-in-browser action,
/// and dedicated copy-URL icon button) directly inside timeline chat entries.
fn render_timeline_link_buttons(
    t: &SonicTokens,
    key_prefix: &str,
    links: &[(String, String)],
) -> El {
    let mut links_row = row()
        .key(format!("{key_prefix}-row"))
        .w_full()
        .gap(6.0)
        .flex_wrap()
        .center_y();
    for (lidx, (label, url)) in links.iter().take(10).enumerate() {
        let open_url = url.clone();
        let copy_url = url.clone();
        let domain = url::Url::parse(url)
            .ok()
            .and_then(|u| {
                u.host_str()
                    .map(|h| h.trim_start_matches("www.").to_owned())
            })
            .unwrap_or_default();
        let clean_label = if label.eq_ignore_ascii_case(url)
            || label.eq_ignore_ascii_case(&domain)
            || label.trim().is_empty()
        {
            if domain.is_empty() {
                url.chars().take(40).collect::<String>()
            } else {
                domain.clone()
            }
        } else {
            label.chars().take(42).collect::<String>()
        };
        let show_domain_chip = !domain.is_empty()
            && !clean_label
                .to_ascii_lowercase()
                .contains(&domain.to_ascii_lowercase());

        let mut main_btn = row()
            .key(format!("{key_prefix}-open-{lidx}"))
            .role("button")
            .label(format!("Open link {url}"))
            .focusable(true)
            .cursor(Cursor::Pointer)
            .pl(8.0)
            .pr(7.0)
            .py(4.0)
            .gap(5.5)
            .radius(7.0)
            .hover(t.hover)
            .center_y()
            .on_press(move |app: &mut SonicLinuxApp| {
                open_url_in_default_browser(&open_url);
                app.last_notice = Some(format!("Opened link in browser: {open_url}"));
            })
            .child(svg_icon(&icons::GLOBE, 11.5, t.accent))
            .child(
                text(clean_label)
                    .font(t.text_xs_bold())
                    .color(t.accent)
                    .nowrap(),
            );
        if show_domain_chip {
            main_btn = main_btn.child(
                text(format!("· {domain}"))
                    .font(t.mono_xs())
                    .color(t.text_faint)
                    .nowrap(),
            );
        }

        let copy_btn = row()
            .key(format!("{key_prefix}-copy-{lidx}"))
            .role("button")
            .label(format!("Copy URL {url}"))
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(5.5)
            .py(4.0)
            .radius(6.0)
            .hover(t.hover)
            .center_y()
            .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                tx.copy(copy_url.clone());
                app.last_notice = Some(format!("Copied URL: {copy_url}"));
            })
            .child(svg_icon(&icons::COPY, 10.5, t.text_faint));

        links_row = links_row.child(
            row()
                .key(format!("{key_prefix}-{lidx}"))
                .gap(1.0)
                .radius(8.0)
                .continuous_corners()
                .fill(t.accent_subtle)
                .border(t.hairline_width, t.accent.alpha(0.35))
                .center_y()
                .child(main_btn)
                .child(copy_btn),
        );
    }
    links_row
}
