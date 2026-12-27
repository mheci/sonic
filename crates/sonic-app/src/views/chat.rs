//! View 1: Chat & Local Coding Agent — streaming turns, multimodal image/WAV attachments,
//! inline tool-call approval cards, branch/checkpoint selector, terminal drawer, and Skill distillation.

use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};
use sonic_protocol::ChatRole;
use sonic_sandbox::ApprovalMode;

use crate::state::{AttachmentKind, SonicApp, ToolApprovalState};
use crate::theme_tokens::{ResolvedTheme, badge, button_el, card, code_block, divider};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let active_branch = s.context.active_branch().to_owned();
    let checkpoints = s.context.list_checkpoints();

    // Header row 1: Title + badges + primary actions (zero clipping at 1440x900)
    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(8.0)
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(
                    text("Chat & Local Coding Agent")
                        .font(t.heading())
                        .color(t.text),
                )
                .child(badge(
                    t,
                    format!("branch: {active_branch}"),
                    ToneToken::Accent,
                ))
                .child(badge(
                    t,
                    format!("{} checkpoints", checkpoints.len()),
                    ToneToken::AccentSecondary,
                )),
        )
        .child(
            row()
                .gap(6.0)
                .center_y()
                .child(button_el(
                    t,
                    "chat-toggle-terminal",
                    if s.terminal_open {
                        "Hide Terminal"
                    } else {
                        "Terminal"
                    },
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.terminal_open = !app.terminal_open,
                ))
                .child(button_el(
                    t,
                    "chat-distill-skill",
                    "Distill -> SKILL.md",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.distill_session_to_skill(),
                )),
        );

    // Header row 2: Branch/checkpoint selector on left + Sandbox approval policy on right
    let mut branch_left = row().gap(6.0).center_y().flex_wrap();
    branch_left = branch_left.child(text("Branches:").font(t.xs_bold()).color(t.text_muted));
    for branch in s.context.list_branches() {
        let is_cur = branch == active_branch;
        let b_clone = branch.clone();
        branch_left = branch_left.child(button_el(
            t,
            format!("chat-branch-{branch}"),
            branch,
            if is_cur {
                ButtonVariant::Secondary
            } else {
                ButtonVariant::Ghost
            },
            false,
            move |app: &mut SonicApp| app.switch_context_branch(&b_clone),
        ));
    }
    if let Some(cp) = checkpoints.first() {
        let cp_id = cp.node_id.clone();
        branch_left = branch_left.child(button_el(
            t,
            "chat-rewind-cp",
            format!("Rewind -> {}", cp.label),
            ButtonVariant::Ghost,
            false,
            move |app: &mut SonicApp| app.rewind_to_checkpoint(&cp_id),
        ));
    }

    let mut approval_right = row().gap(4.0).center_y();
    approval_right = approval_right.child(text("Policy:").font(t.xs_bold()).color(t.text_muted));
    for (mode, label) in [
        (ApprovalMode::Ask, "Ask"),
        (ApprovalMode::AutoSafe, "AutoSafe"),
        (ApprovalMode::FullAuto, "FullAuto"),
    ] {
        let active = s.approval_mode == mode;
        approval_right = approval_right.child(button_el(
            t,
            format!("chat-mode-{label}"),
            label,
            if active {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Ghost
            },
            false,
            move |app: &mut SonicApp| app.approval_mode = mode,
        ));
    }

    let branch_strip = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(8.0)
        .child(branch_left)
        .child(approval_right);

    // Message stream
    let mut stream = col().w_full().gap(10.0);
    for msg in &s.messages {
        let is_user = msg.role == ChatRole::User;
        let role_label = if is_user { "YOU" } else { "SONIC AGENT" };
        let role_tone = if is_user {
            ToneToken::AccentSecondary
        } else {
            ToneToken::Accent
        };

        let mut meta = row().w_full().justify_between().center_y().child(
            row()
                .gap(6.0)
                .center_y()
                .child(badge(t, role_label, role_tone))
                .child(
                    text(msg.timestamp.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted),
                ),
        );
        if let Some(tps) = msg.tok_per_sec {
            let mut perf = row().gap(6.0).center_y().child(badge(
                t,
                format!("{tps:.1} tok/s"),
                ToneToken::Success,
            ));
            if let Some(acc) = msg.mtp_accepted_pct {
                perf = perf.child(badge(
                    t,
                    format!("MTP {acc:.1}%"),
                    ToneToken::AccentSecondary,
                ));
            }
            meta = meta.child(perf);
        }

        let mut msg_card = card(t, !is_user).child(meta);

        if !msg.attachments.is_empty() {
            let mut att_row = row().w_full().gap(6.0).flex_wrap();
            for att in &msg.attachments {
                let tone = match att.kind {
                    AttachmentKind::Image => ToneToken::Accent,
                    AttachmentKind::AudioWav => ToneToken::Warning,
                };
                att_row = att_row.child(badge(t, format!("{} ({})", att.label, att.detail), tone));
            }
            msg_card = msg_card.child(att_row);
        }

        msg_card = msg_card.child(text(msg.body.clone()).font(t.body()).color(t.text).wrap());

        if let Some((lang, snippet)) = &msg.code_snippet {
            msg_card = msg_card.child(code_block(t, snippet, Some(lang), true));
        }

        // Inline tool-call approval cards
        for tc in &msg.tool_calls {
            let status_badge = match tc.status {
                ToolApprovalState::Pending => ("AWAITING APPROVAL", ToneToken::Warning),
                ToolApprovalState::Approved => ("APPROVED", ToneToken::Success),
                ToolApprovalState::AlwaysAllowed => ("ALWAYS ALLOW", ToneToken::Accent),
                ToolApprovalState::Denied => ("DENIED", ToneToken::Danger),
            };

            let mut tc_box = col()
                .w_full()
                .padding(10.0)
                .gap(6.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.code_bg)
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
                                .child(badge(t, tc.tool_name.clone(), ToneToken::Accent))
                                .child(
                                    text(tc.target.clone())
                                        .font(t.mono_sm_bold())
                                        .color(t.text)
                                        .truncate(),
                                ),
                        )
                        .child(badge(t, status_badge.0, status_badge.1)),
                )
                .child(
                    text(tc.args_preview.clone())
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .wrap(),
                );

            if let Some(out) = &tc.output_preview {
                tc_box = tc_box.child(text(out.clone()).font(t.mono_xs()).color(t.success).wrap());
            }

            if tc.status == ToolApprovalState::Pending {
                let mid1 = msg.id.clone();
                let tid1 = tc.id.clone();
                let mid2 = msg.id.clone();
                let tid2 = tc.id.clone();
                let mid3 = msg.id.clone();
                let tid3 = tc.id.clone();
                tc_box = tc_box.child(
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(button_el(
                            t,
                            format!("approve-{}", tc.id),
                            "Approve",
                            ButtonVariant::Primary,
                            false,
                            move |app: &mut SonicApp| {
                                app.set_tool_approval(&mid1, &tid1, ToolApprovalState::Approved);
                            },
                        ))
                        .child(button_el(
                            t,
                            format!("always-{}", tc.id),
                            "Always Allow",
                            ButtonVariant::Secondary,
                            false,
                            move |app: &mut SonicApp| {
                                app.set_tool_approval(
                                    &mid2,
                                    &tid2,
                                    ToolApprovalState::AlwaysAllowed,
                                );
                            },
                        ))
                        .child(button_el(
                            t,
                            format!("deny-{}", tc.id),
                            "Deny",
                            ButtonVariant::Danger,
                            false,
                            move |app: &mut SonicApp| {
                                app.set_tool_approval(&mid3, &tid3, ToolApprovalState::Denied);
                            },
                        )),
                );
            }

            msg_card = msg_card.child(tc_box);
        }

        stream = stream.child(msg_card);
    }

    if let Some(notice) = &s.chat_notice {
        stream = stream.child(
            row()
                .w_full()
                .px(10.0)
                .py(6.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.success_subtle)
                .border(1.0, t.success.alpha(0.45))
                .child(text(notice.clone()).font(t.sm()).color(t.success)),
        );
    }

    let messages_scroll = col()
        .key("chat-message-scroll")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .scroll(ScrollSpec::stick_bottom())
        .child(stream);

    // Collapsible embedded terminal output drawer
    let terminal_drawer = if s.terminal_open {
        let mut lines = col().w_full().gap(2.0);
        for line in s.terminal_lines.iter().rev().take(4).rev() {
            let col_val = match line.stream {
                "cmd" => t.accent,
                "stderr" => t.danger,
                _ => t.text_muted,
            };
            lines = lines.child(
                text(line.text.clone())
                    .font(t.mono_xs())
                    .color(col_val)
                    .truncate(),
            );
        }
        Some(
            col()
                .key("chat-terminal-drawer")
                .w_full()
                .padding(8.0)
                .gap(4.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.code_bg)
                .border(1.0, t.border)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text("SANDBOX TERMINAL OUTPUT")
                                .font(t.xs_bold())
                                .color(t.text_muted),
                        )
                        .child(badge(t, "Win11 Job Object", ToneToken::Success)),
                )
                .child(lines),
        )
    } else {
        None
    };

    // Multimodal attachment chips + composer
    let mut staged_row = row().w_full().gap(6.0).flex_wrap().center_y();
    for att in &s.staged_attachments {
        let aid = att.id.clone();
        let tone = match att.kind {
            AttachmentKind::Image => ToneToken::Accent,
            AttachmentKind::AudioWav => ToneToken::Warning,
        };
        staged_row = staged_row.child(
            row()
                .gap(6.0)
                .px(8.0)
                .py(3.0)
                .radius(t.radius(RadiusToken::Pill))
                .fill(t.tone_subtle(tone))
                .border(1.0, t.tone_color(tone).alpha(0.4))
                .center_y()
                .on_press(move |app: &mut SonicApp| app.remove_attachment(&aid))
                .child(
                    text(format!("{} • {}  ×", att.label, att.detail))
                        .font(t.xs_bold())
                        .color(t.tone_color(tone))
                        .nowrap(),
                ),
        );
    }

    let composer_field = text_input(&s.composer, t.body())
        .key("chat-composer-input")
        .label("Chat prompt composer")
        .w_full()
        .min_h(34.0)
        .px(10.0)
        .py(7.0)
        .radius(t.radius(RadiusToken::Md))
        .fill(t.code_bg)
        .border(1.0, t.border)
        .color(t.text)
        .placeholder(
            "Ask Sonic to edit code, inspect CUDA kernels, or invoke ui.* tools...",
            t.text_muted,
        )
        .on_edit(edit_access(|app: &mut SonicApp| &mut app.composer))
        .on_submit(|app: &mut SonicApp, _tx| app.send_chat_prompt());

    let composer_bar = card(t, false)
        .key("chat-composer-card")
        .child(staged_row)
        .child(composer_field)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(button_el(
                            t,
                            "chat-attach-img",
                            "+ Image (gemma4v)",
                            ButtonVariant::Secondary,
                            false,
                            |app: &mut SonicApp| app.attach_sample_image(),
                        ))
                        .child(button_el(
                            t,
                            "chat-attach-wav",
                            "+ WAV (gemma4a)",
                            ButtonVariant::Secondary,
                            false,
                            |app: &mut SonicApp| app.attach_sample_audio(),
                        ))
                        .child(button_el(
                            t,
                            "chat-mic-record",
                            if s.mic_recording {
                                "Stop Mic (REC)"
                            } else {
                                "Record Mic"
                            },
                            if s.mic_recording {
                                ButtonVariant::Danger
                            } else {
                                ButtonVariant::Ghost
                            },
                            false,
                            |app: &mut SonicApp| app.toggle_mic_recording(),
                        )),
                )
                .child(button_el(
                    t,
                    "chat-send-btn",
                    if s.is_streaming {
                        "Streaming..."
                    } else {
                        "Send Prompt"
                    },
                    ButtonVariant::Primary,
                    s.is_streaming,
                    |app: &mut SonicApp| app.send_chat_prompt(),
                )),
        );

    let mut root = col()
        .key("view-chat")
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(10.0)
        .child(header)
        .child(branch_strip)
        .child(divider(t))
        .child(messages_scroll);

    if let Some(drawer) = terminal_drawer {
        root = root.child(drawer);
    }
    root.child(composer_bar)
}
