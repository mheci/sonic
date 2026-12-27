//! OpenCode, Hermes & Auto-Tuner Native Workstation Views:
//! - Project Files & Line-Numbered Code Viewer with inline review commenting (`CenterView::Files`)
//! - Scheduled Automations, Session Artifacts Browser & Background Jobs Log (`CenterView::Automations`)
//! - Usage & Performance Analytics Dashboard (`CenterView::Stats`)
//! - MCP Server Manager + Live BrowserOS MCP Status (`SettingsSection::Mcp`)
//! - Compact Side-by-Side Split Secondary Pane (`Files` / `Diff` / `Terminal`) beside `Session`

use std::collections::BTreeSet;
use std::path::PathBuf;

use rune::{Align, Color, Cursor, El, ScrollSpec, Tx, col, edit_access, el, row, text, text_input};
use sonic_agent::DiffLineKind;

use crate::opencode_parity::{ArtifactKind, BackgroundJobStatus, list_session_artifacts};
use crate::state::{CenterView, SonicLinuxApp, SplitPaneKind};
use crate::theme::{
    SonicTokens, Tone, hairline_h, icon_btn, icon_pill_button, icons, kv_pair, micro_badge,
    pill_button, progress_meter, status_dot, surface_card, svg_icon,
};

fn section_header(t: &SonicTokens, title: &str, subtitle: &str, trailing: Option<El>) -> El {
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

fn kpi_card(
    t: &SonicTokens,
    key: &'static str,
    title: &str,
    value: String,
    subtitle: String,
    tone: Tone,
) -> El {
    col()
        .key(key)
        .grow(1.0)
        .min_w(0.0)
        .px(16.0)
        .py(14.0)
        .gap(5.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.card)
        .border(t.hairline_width, t.border_subtle)
        .child(
            text(title.to_owned())
                .font(t.text_xs())
                .color(t.text_muted)
                .nowrap(),
        )
        .child(
            text(value)
                .font(t.text_heading())
                .color(t.tone_fg(tone))
                .truncate(),
        )
        .child(
            text(subtitle)
                .font(t.mono_xs())
                .color(t.text_faint)
                .truncate(),
        )
}

fn format_compact_tokens(tokens: u64) -> String {
    if tokens >= 1_000_000 {
        format!("{:.2}M", tokens as f64 / 1_000_000.0)
    } else if tokens >= 1_000 {
        format!("{:.1}k", tokens as f64 / 1_000.0)
    } else {
        tokens.to_string()
    }
}

fn artifact_tone(kind: ArtifactKind) -> Tone {
    match kind {
        ArtifactKind::Markdown => Tone::Accent,
        ArtifactKind::Code => Tone::Info,
        ArtifactKind::Diagram => Tone::Success,
        ArtifactKind::Json => Tone::Warning,
        ArtifactKind::Diff => Tone::Danger,
        ArtifactKind::Html => Tone::Accent,
    }
}

fn bg_job_tone(status: BackgroundJobStatus) -> Tone {
    match status {
        BackgroundJobStatus::Running => Tone::Accent,
        BackgroundJobStatus::Completed => Tone::Success,
        BackgroundJobStatus::Failed => Tone::Danger,
        BackgroundJobStatus::Cancelled => Tone::Warning,
    }
}

// ============================================================================
// 1. Project Files & Numbered Code Viewer (`CenterView::Files`)
// ============================================================================

#[must_use]
pub fn render_files_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let query = s.file_search_input.text.trim().to_ascii_lowercase();
    let filtered: Vec<&String> = s
        .workspace_files
        .iter()
        .filter(|path| query.is_empty() || path.to_ascii_lowercase().contains(&query))
        .collect();

    let ws_label = s
        .effective_project_dir()
        .unwrap_or_else(|| s.workspace_root.clone())
        .display()
        .to_string();

    let header = section_header(
        t,
        "Project Files & Code Viewer",
        "Search repository files, inspect line-numbered source, attach files to composer, or queue inline line comments",
        Some(
            row()
                .gap(8.0)
                .center_y()
                .child(micro_badge(
                    t,
                    format!("{} files", s.workspace_files.len()),
                    Tone::Accent,
                ))
                .child(icon_pill_button(
                    t,
                    "files-open-split-btn",
                    "Split beside Session",
                    &icons::SPLIT,
                    false,
                    false,
                    |app: &mut SonicLinuxApp| {
                        app.set_center_view(CenterView::Session);
                        if app.split_pane != Some(SplitPaneKind::Files) {
                            app.toggle_split_pane(SplitPaneKind::Files);
                        }
                    },
                ))
                .child(icon_pill_button(
                    t,
                    "files-attach-hdr-btn",
                    "Attach to Composer",
                    &icons::PLUS,
                    false,
                    s.selected_file_path.is_some(),
                    |app: &mut SonicLinuxApp| app.send_selected_file_to_composer(),
                )),
        ),
    );

    // Left pane: searchable workspace file tree
    let mut search_box = row()
        .key("files-search-bar")
        .w_full()
        .px(10.0)
        .py(7.0)
        .gap(7.0)
        .radius(9.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .child(svg_icon(&icons::MAGNIFYING_GLASS, 13.5, t.text_muted))
        .child(
            text_input(&s.file_search_input, t.text_xs())
                .key("files-search-input")
                .label("Filter project files")
                .grow(1.0)
                .min_w(0.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(
                    "Filter files (e.g. session.rs, Cargo.toml)...",
                    t.text_faint,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.file_search_input
                })),
        );
    if !query.is_empty() {
        search_box = search_box.child(
            row()
                .key("files-search-clear")
                .role("button")
                .label("Clear file search")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .padding(2.0)
                .radius(4.0)
                .hover(t.hover)
                .on_press(|app: &mut SonicLinuxApp| {
                    app.file_search_input.text.clear();
                    app.file_search_input.focus = 0;
                    app.file_search_input.anchor = 0;
                })
                .child(svg_icon(&icons::CLOSE, 11.0, t.text_muted)),
        );
    }

    let mut file_list = col()
        .key("files-tree-list")
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if filtered.is_empty() {
        file_list = file_list.child(
            col()
                .key("files-tree-empty")
                .w_full()
                .padding(18.0)
                .gap(4.0)
                .child(
                    text("No workspace files match filter")
                        .font(t.text_xs_bold())
                        .color(t.text_muted),
                )
                .child(
                    text(ws_label.clone())
                        .font(t.mono_xs())
                        .color(t.text_faint)
                        .truncate(),
                ),
        );
    } else {
        let cap = filtered.len().min(160);
        for (idx, path_str) in filtered.iter().take(cap).enumerate() {
            let selected = s.selected_file_path.as_deref() == Some(path_str.as_str());
            let is_last = idx + 1 == cap;
            let p_open = (*path_str).clone();
            let (dir_part, file_name) = match path_str.rsplit_once(['/', '\\']) {
                Some((d, f)) => (d, f),
                None => ("", path_str.as_str()),
            };
            file_list = file_list.child(
                row()
                    .key(format!("file-tree-row-{idx}"))
                    .role("button")
                    .label((*path_str).clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(10.0)
                    .py(7.0)
                    .gap(8.0)
                    .center_y()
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
                    .on_press(move |app: &mut SonicLinuxApp| app.open_workspace_file(&p_open))
                    .child(svg_icon(
                        &icons::CODE,
                        12.5,
                        if selected { t.accent } else { t.text_faint },
                    ))
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(1.0)
                            .child(
                                text(file_name.to_owned())
                                    .font(if selected {
                                        t.mono_xs_bold()
                                    } else {
                                        t.mono_xs()
                                    })
                                    .color(if selected { t.text } else { t.text_muted })
                                    .truncate(),
                            )
                            .child(
                                text(if dir_part.is_empty() { "." } else { dir_part }.to_owned())
                                    .font(t.text_2xs())
                                    .color(t.text_faint)
                                    .truncate(),
                            ),
                    ),
            );
        }
    }

    let left_pane = col()
        .key("files-left-pane")
        .w(320.0)
        .h_full()
        .min_h(0.0)
        .gap(10.0)
        .child(search_box)
        .child(
            row()
                .w_full()
                .px(4.0)
                .justify_between()
                .center_y()
                .child(
                    text(format!("{} matching", filtered.len()))
                        .font(t.mono_xs())
                        .color(t.text_faint),
                )
                .child(
                    text(ws_label)
                        .font(t.mono_xs())
                        .color(t.text_faint)
                        .truncate(),
                ),
        )
        .child(
            col()
                .key("files-tree-scroll")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .child(file_list),
        );

    // Right pane: numbered code viewer + inline review comment box
    let queued_comments = s
        .inbox
        .selected()
        .map(|thr| thr.diff_comments.clone())
        .unwrap_or_default();

    let right_pane = if let Some(ref rel_path) = s.selected_file_path {
        let copy_path = rel_path.clone();
        let total_lines = s.selected_file_content.lines().count();
        let active_comment_line = if s.diff_comment_file.as_deref() == Some(rel_path.as_str()) {
            s.diff_comment_line.max(1)
        } else {
            1
        };

        let mut code_lines = col().key("files-code-lines").w_full().py(6.0);
        const MAX_RENDER_LINES: usize = 450;
        for (idx, line_str) in s
            .selected_file_content
            .lines()
            .take(MAX_RENDER_LINES)
            .enumerate()
        {
            let line_no = idx + 1;
            let is_targeted = s.diff_comment_file.as_deref() == Some(rel_path.as_str())
                && s.diff_comment_line == line_no;
            let has_cmt = queued_comments
                .iter()
                .any(|c| c.file == *rel_path && c.line == line_no);
            let target_file = rel_path.clone();

            code_lines = code_lines.child(
                row()
                    .key(format!("file-code-ln-{line_no}"))
                    .w_full()
                    .px(10.0)
                    .py(1.5)
                    .gap(10.0)
                    .fill(if is_targeted {
                        t.accent_subtle
                    } else if has_cmt {
                        t.warning_subtle
                    } else {
                        Color::TRANSPARENT
                    })
                    .child(
                        row()
                            .key(format!("file-ln-btn-{line_no}"))
                            .role("button")
                            .label(format!("Comment on line {line_no}"))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .w(42.0)
                            .justify_end()
                            .hover(t.hover)
                            .radius(4.0)
                            .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                                app.diff_comment_file = Some(target_file.clone());
                                app.diff_comment_line = line_no;
                                tx.focus("files-line-comment-input", false);
                            })
                            .child(
                                text(format!("{line_no:>4}"))
                                    .font(t.mono_xs())
                                    .color(if is_targeted {
                                        t.accent
                                    } else if has_cmt {
                                        t.warning
                                    } else {
                                        t.text_faint
                                    })
                                    .align(Align::End)
                                    .nowrap(),
                            ),
                    )
                    .child(
                        text(line_str.to_owned())
                            .font(t.mono_xs())
                            .color(t.text)
                            .grow(1.0)
                            .min_w(0.0)
                            .selectable(true)
                            .wrap(),
                    ),
            );
        }
        if total_lines > MAX_RENDER_LINES {
            code_lines = code_lines.child(
                row()
                    .key("files-code-truncated-note")
                    .w_full()
                    .px(12.0)
                    .py(8.0)
                    .child(
                        text(format!(
                            "Showing first {MAX_RENDER_LINES} of {total_lines} lines (attach file to composer for full context)."
                        ))
                        .font(t.mono_xs())
                        .color(t.text_faint),
                    ),
            );
        }

        let target_file_submit = rel_path.clone();
        let target_file_btn = rel_path.clone();
        let mut comment_box = col()
            .key("files-comment-dock")
            .w_full()
            .padding(10.0)
            .gap(8.0)
            .border_sides([t.hairline_width, 0.0, 0.0, 0.0], t.border_subtle)
            .fill(t.panel_subtle)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(8.0)
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .child(svg_icon(&icons::EDIT, 12.5, t.accent))
                            .child(
                                text(format!(
                                    "Inline review comment · {rel_path}:{active_comment_line}"
                                ))
                                .font(t.mono_xs_bold())
                                .color(t.text)
                                .truncate(),
                            ),
                    )
                    .child(
                        row()
                            .gap(4.0)
                            .center_y()
                            .child(pill_button(
                                t,
                                "files-cmt-line-dec",
                                "-1",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| {
                                    app.diff_comment_line =
                                        app.diff_comment_line.saturating_sub(1).max(1);
                                },
                            ))
                            .child(pill_button(
                                t,
                                "files-cmt-line-inc",
                                "+1",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| {
                                    app.diff_comment_line =
                                        app.diff_comment_line.saturating_add(1).max(1);
                                },
                            )),
                    ),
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
                            .px(10.0)
                            .py(6.0)
                            .radius(8.0)
                            .fill(t.composer_bg)
                            .border(t.hairline_width, t.border_strong)
                            .child(
                                text_input(&s.diff_comment_input, t.text_xs())
                                    .key("files-line-comment-input")
                                    .label("Inline file review comment")
                                    .w_full()
                                    .fill(Color::TRANSPARENT)
                                    .color(t.text)
                                    .placeholder(
                                        "Click any line number above, then type a review note...",
                                        t.text_faint,
                                    )
                                    .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                        &mut app.diff_comment_input
                                    }))
                                    .on_submit(move |app: &mut SonicLinuxApp, _tx| {
                                        let ln = app.diff_comment_line.max(1);
                                        app.add_diff_line_comment(&target_file_submit, ln);
                                    }),
                            ),
                    )
                    .child(pill_button(
                        t,
                        "files-add-cmt-btn",
                        "Queue comment",
                        false,
                        false,
                        move |app: &mut SonicLinuxApp| {
                            let ln = app.diff_comment_line.max(1);
                            app.add_diff_line_comment(&target_file_btn, ln);
                        },
                    )),
            );

        if !queued_comments.is_empty() {
            let mut chips = row()
                .key("files-queued-cmts")
                .w_full()
                .gap(6.0)
                .flex_wrap()
                .center_y();
            for cmt in &queued_comments {
                chips = chips.child(micro_badge(
                    t,
                    format!(
                        "{}:{} — {}",
                        cmt.file,
                        cmt.line,
                        cmt.body.chars().take(28).collect::<String>()
                    ),
                    Tone::Warning,
                ));
            }
            comment_box = comment_box.child(
                row()
                    .key("files-queued-cmts-bar")
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(8.0)
                    .child(chips)
                    .child(pill_button(
                        t,
                        "files-send-cmts-btn",
                        format!("Send {} to Composer", queued_comments.len()),
                        false,
                        true,
                        |app: &mut SonicLinuxApp| app.send_diff_comments_to_composer(),
                    )),
            );
        }

        col()
            .key("files-viewer-card")
            .grow(1.0)
            .min_w(0.0)
            .h_full()
            .min_h(0.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.code_bg)
            .border(t.hairline_width, t.border_strong)
            .clip_rounded(12.0)
            .child(
                row()
                    .key("files-viewer-topbar")
                    .w_full()
                    .px(14.0)
                    .py(9.0)
                    .justify_between()
                    .center_y()
                    .gap(8.0)
                    .fill(t.panel_subtle)
                    .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
                    .child(
                        row()
                            .gap(7.0)
                            .grow(1.0)
                            .min_w(0.0)
                            .center_y()
                            .child(svg_icon(&icons::CODE, 13.5, t.accent))
                            .child(
                                text(rel_path.clone())
                                    .font(t.mono_xs_bold())
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(micro_badge(
                                t,
                                format!("{total_lines} lines"),
                                Tone::Neutral,
                            )),
                    )
                    .child(
                        row()
                            .gap(6.0)
                            .shrink_by(0.0)
                            .center_y()
                            .child(
                                row()
                                    .key("files-copy-path-btn")
                                    .role("button")
                                    .label("Copy file path")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(8.0)
                                    .py(4.0)
                                    .gap(4.0)
                                    .radius(6.0)
                                    .fill(t.panel)
                                    .border(t.hairline_width, t.border_subtle)
                                    .hover(t.hover)
                                    .center_y()
                                    .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                                        tx.copy(copy_path.clone());
                                        app.last_notice =
                                            Some("Copied file path to clipboard.".to_owned());
                                    })
                                    .child(svg_icon(&icons::COPY, 11.5, t.text_muted))
                                    .child(
                                        text("Copy path").font(t.text_2xs()).color(t.text_muted),
                                    ),
                            )
                            .child(pill_button(
                                t,
                                "files-attach-viewer-btn",
                                "Attach to Composer",
                                false,
                                true,
                                |app: &mut SonicLinuxApp| app.send_selected_file_to_composer(),
                            )),
                    ),
            )
            .child(
                col()
                    .key("files-code-scroll")
                    .w_full()
                    .grow(1.0)
                    .min_h(0.0)
                    .scroll(ScrollSpec::default())
                    .child(code_lines),
            )
            .child(comment_box)
    } else {
        col()
            .key("files-viewer-empty")
            .grow(1.0)
            .min_w(0.0)
            .h_full()
            .radius(12.0)
            .continuous_corners()
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_subtle)
            .center()
            .gap(8.0)
            .child(svg_icon(&icons::FOLDER, 28.0, t.text_faint))
            .child(
                text("Select a file from the left tree to inspect source code")
                    .font(t.text_sm_bold())
                    .color(t.text),
            )
            .child(
                text("Click any line number in the viewer to attach inline review comments directly to the agent composer.")
                    .font(t.text_xs())
                    .color(t.text_faint),
            )
    };

    col()
        .key("view-files")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(16.0)
        .child(header)
        .child(
            row()
                .key("files-split-body")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .gap(16.0)
                .child(left_pane)
                .child(right_pane),
        )
}

// ============================================================================
// 2. Scheduled Automations, Session Artifacts & Background Jobs (`CenterView::Automations`)
// ============================================================================

#[must_use]
pub fn render_automations_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let enabled_autos = s.config.automations.iter().filter(|a| a.enabled).count();

    // Collect deduplicated session artifacts from active thread + disk store
    let mut seen_art_paths: BTreeSet<String> = BTreeSet::new();
    let mut artifacts = Vec::new();
    if let Some(thr) = s.inbox.selected() {
        for art in &thr.artifacts {
            if seen_art_paths.insert(art.path.clone()) {
                artifacts.push(art.clone());
            }
        }
    }
    for art in list_session_artifacts("") {
        if seen_art_paths.insert(art.path.clone()) {
            artifacts.push(art);
        }
    }

    let header = section_header(
        t,
        "Automations, Artifacts & Background Jobs",
        "Schedule recurring local agent workflows, inspect persisted session artifacts, and audit async background tasks",
        Some(
            row()
                .gap(6.0)
                .center_y()
                .child(micro_badge(
                    t,
                    format!("{enabled_autos}/{} active", s.config.automations.len()),
                    Tone::Accent,
                ))
                .child(micro_badge(
                    t,
                    format!("{} artifacts", artifacts.len()),
                    Tone::Info,
                ))
                .child(micro_badge(
                    t,
                    format!("{} jobs", s.background_jobs_log.len()),
                    Tone::Neutral,
                )),
        ),
    );

    // 1. Scheduled Automations Creator Card
    let preset_chip = |key: &'static str, label: &'static str, cron_expr: &'static str| {
        pill_button(
            t,
            key,
            label,
            s.auto_schedule_input.text.trim() == cron_expr,
            false,
            move |app: &mut SonicLinuxApp| {
                app.auto_schedule_input = rune::TextEdit::new(cron_expr);
            },
        )
    };

    let creator_card = col()
        .key("auto-creator-card")
        .w_full()
        .padding(14.0)
        .gap(10.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.card)
        .border(t.hairline_width, t.border_strong)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(7.0)
                        .center_y()
                        .child(svg_icon(&icons::REFRESH, 14.0, t.accent))
                        .child(
                            text("New Local Automation")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        ),
                )
                .child(
                    row()
                        .gap(4.0)
                        .center_y()
                        .child(preset_chip("auto-pre-weekday", "Weekdays 09:00", "0 9 * * 1-5"))
                        .child(preset_chip("auto-pre-hourly", "Hourly", "0 * * * *"))
                        .child(preset_chip("auto-pre-commit", "On git commit", "on_git_commit"))
                        .child(preset_chip("auto-pre-manual", "Manual", "manual")),
                ),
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
                        .px(10.0)
                        .py(7.0)
                        .radius(8.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.auto_name_input, t.text_xs())
                                .key("auto-name-input")
                                .label("Automation name")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder("Automation name (e.g. Nightly Clippy & Test Sweep)...", t.text_faint)
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.auto_name_input
                                })),
                        ),
                )
                .child(
                    row()
                        .w(210.0)
                        .px(10.0)
                        .py(7.0)
                        .radius(8.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.auto_schedule_input, t.mono_xs())
                                .key("auto-schedule-input")
                                .label("Cron schedule or event trigger")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder("0 9 * * 1-5", t.text_faint)
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.auto_schedule_input
                                })),
                        ),
                ),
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
                        .px(10.0)
                        .py(7.0)
                        .radius(8.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.auto_prompt_input, t.text_xs())
                                .key("auto-prompt-input")
                                .label("Automation prompt")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder("Prompt to execute (e.g. Run cargo clippy --workspace and summarize warnings)...", t.text_faint)
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.auto_prompt_input
                                }))
                                .on_submit(|app: &mut SonicLinuxApp, _tx| app.add_automation()),
                        ),
                )
                .child(pill_button(
                    t,
                    "auto-add-btn",
                    "Save automation",
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.add_automation(),
                )),
        );

    // Saved Automations List
    let mut autos_table = col()
        .key("auto-list-table")
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if s.config.automations.is_empty() {
        autos_table = autos_table.child(
            row()
                .key("auto-list-empty")
                .w_full()
                .px(14.0)
                .py(14.0)
                .child(
                    text("No local automations yet — create one above to run on cron schedules or on demand.")
                        .font(t.text_xs())
                        .color(t.text_faint),
                ),
        );
    } else {
        for (idx, auto) in s.config.automations.iter().enumerate() {
            let is_last = idx + 1 == s.config.automations.len();
            let id_run = auto.id.clone();
            let id_tog = auto.id.clone();
            let id_del = auto.id.clone();
            let meta = match (&auto.last_run, &auto.last_result) {
                (Some(ts), Some(res)) => format!("Last run: {ts} · {res}"),
                (Some(ts), None) => format!("Last run: {ts}"),
                _ => "Never run yet".to_owned(),
            };

            autos_table = autos_table.child(
                row()
                    .key(format!("auto-row-{}", auto.id))
                    .w_full()
                    .px(14.0)
                    .py(10.0)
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
                            .gap(3.0)
                            .child(
                                row()
                                    .gap(7.0)
                                    .center_y()
                                    .child(status_dot(
                                        t,
                                        if auto.enabled {
                                            Tone::Success
                                        } else {
                                            Tone::Neutral
                                        },
                                        6.5,
                                    ))
                                    .child(
                                        text(auto.name.clone())
                                            .font(t.text_sm_bold())
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(micro_badge(t, auto.schedule.clone(), Tone::Accent)),
                            )
                            .child(
                                text(auto.prompt.clone())
                                    .font(t.text_xs())
                                    .color(t.text_muted)
                                    .truncate(),
                            )
                            .child(text(meta).font(t.mono_xs()).color(t.text_faint).truncate()),
                    )
                    .child(
                        row()
                            .gap(6.0)
                            .shrink_by(0.0)
                            .center_y()
                            .child(pill_button(
                                t,
                                format!("auto-run-{}", auto.id),
                                "Run Now",
                                false,
                                true,
                                move |app: &mut SonicLinuxApp| app.run_automation_now(&id_run),
                            ))
                            .child(pill_button(
                                t,
                                format!("auto-tog-{}", auto.id),
                                if auto.enabled { "Enabled" } else { "Paused" },
                                auto.enabled,
                                false,
                                move |app: &mut SonicLinuxApp| app.toggle_automation(&id_tog),
                            ))
                            .child(pill_button(
                                t,
                                format!("auto-del-{}", auto.id),
                                "Delete",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| app.delete_automation(&id_del),
                            )),
                    ),
            );
        }
    }

    // 2. Session Artifacts Browser
    let mut artifacts_box = col()
        .key("auto-artifacts-list")
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if artifacts.is_empty() {
        artifacts_box = artifacts_box.child(
            row()
                .key("auto-artifacts-empty")
                .w_full()
                .px(14.0)
                .py(14.0)
                .child(
                    text("No local session artifacts saved under ~/.sonic/artifacts/ yet.")
                        .font(t.text_xs())
                        .color(t.text_faint),
                ),
        );
    } else {
        let cap = artifacts.len().min(20);
        for (idx, art) in artifacts.iter().take(cap).enumerate() {
            let is_last = idx + 1 == cap;
            let open_p = PathBuf::from(&art.path);
            let attach_p = PathBuf::from(&art.path);
            artifacts_box = artifacts_box.child(
                col()
                    .key(format!("auto-art-row-{idx}"))
                    .w_full()
                    .px(14.0)
                    .py(10.0)
                    .gap(6.0)
                    .border_sides(
                        [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                        t.border_subtle,
                    )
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
                                    .child(micro_badge(
                                        t,
                                        art.kind.label(),
                                        artifact_tone(art.kind),
                                    ))
                                    .child(
                                        text(art.title.clone())
                                            .font(t.text_xs_bold())
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(
                                        text(format!(
                                            "{} · {} bytes",
                                            art.session_id, art.size_bytes
                                        ))
                                        .font(t.mono_xs())
                                        .color(t.text_faint)
                                        .nowrap(),
                                    ),
                            )
                            .child(
                                row()
                                    .gap(5.0)
                                    .shrink_by(0.0)
                                    .center_y()
                                    .child(
                                        row()
                                            .key(format!("auto-art-open-{idx}"))
                                            .role("button")
                                            .label("Open artifact file")
                                            .focusable(true)
                                            .cursor(Cursor::Pointer)
                                            .px(8.0)
                                            .py(4.0)
                                            .radius(6.0)
                                            .fill(t.panel)
                                            .border(t.hairline_width, t.border_strong)
                                            .hover(t.hover)
                                            .on_press(
                                                move |_app: &mut SonicLinuxApp, tx: &mut Tx| {
                                                    let _ = tx.open_path(&open_p);
                                                },
                                            )
                                            .child(
                                                text("Open").font(t.text_xs_bold()).color(t.text),
                                            ),
                                    )
                                    .child(pill_button(
                                        t,
                                        format!("auto-art-attach-{idx}"),
                                        "Attach",
                                        false,
                                        false,
                                        move |app: &mut SonicLinuxApp| {
                                            app.attach_local_file(&attach_p);
                                            app.set_center_view(CenterView::Session);
                                        },
                                    )),
                            ),
                    )
                    .child(
                        text(if art.preview.trim().is_empty() {
                            art.path.clone()
                        } else {
                            art.preview.clone()
                        })
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .selectable(true)
                        .wrap(),
                    ),
            );
        }
    }

    // 3. Async Background Jobs Log
    let mut jobs_box = col()
        .key("auto-bg-jobs-list")
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.code_bg)
        .border(t.hairline_width, t.border_subtle);

    if s.background_jobs_log.is_empty() {
        jobs_box = jobs_box.child(
            row()
                .key("auto-bg-jobs-empty")
                .w_full()
                .px(14.0)
                .py(14.0)
                .child(
                    text("No background jobs recorded in this session yet. Async `background_run` tasks stream here automatically.")
                        .font(t.text_xs())
                        .color(t.text_faint),
                ),
        );
    } else {
        for (idx, job) in s.background_jobs_log.iter().enumerate() {
            let is_last = idx + 1 == s.background_jobs_log.len();
            let exit_label = job
                .exit_code
                .map(|c| format!("exit {c}"))
                .unwrap_or_else(|| "running".to_owned());
            jobs_box = jobs_box.child(
                col()
                    .key(format!("auto-bg-job-{}", job.id))
                    .w_full()
                    .px(14.0)
                    .py(10.0)
                    .gap(5.0)
                    .border_sides(
                        [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                        t.border_subtle,
                    )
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
                                    .child(micro_badge(
                                        t,
                                        job.status.label(),
                                        bg_job_tone(job.status),
                                    ))
                                    .child(
                                        text(format!("{} · $ {}", job.id, job.command))
                                            .font(t.mono_xs_bold())
                                            .color(t.text)
                                            .truncate(),
                                    ),
                            )
                            .child(
                                text(format!(
                                    "{exit_label} · {}",
                                    job.started_at.format("%H:%M:%S")
                                ))
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .nowrap(),
                            ),
                    )
                    .child(
                        text(if job.output_tail.trim().is_empty() {
                            format!("cwd: {}", job.cwd)
                        } else {
                            job.output_tail.clone()
                        })
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .selectable(true)
                        .wrap(),
                    ),
            );
        }
    }

    col()
        .key("view-automations")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(16.0)
        .scroll(ScrollSpec::default())
        .child(header)
        .child(creator_card)
        .child(
            col()
                .key("auto-section-rules")
                .w_full()
                .gap(8.0)
                .child(
                    text(format!(
                        "Scheduled automations ({})",
                        s.config.automations.len()
                    ))
                    .font(t.text_sm_bold())
                    .color(t.text),
                )
                .child(autos_table),
        )
        .child(
            col()
                .key("auto-section-artifacts")
                .w_full()
                .gap(8.0)
                .child(
                    text(format!("Session artifacts ({})", artifacts.len()))
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(artifacts_box),
        )
        .child(
            col()
                .key("auto-section-jobs")
                .w_full()
                .gap(8.0)
                .child(
                    text(format!(
                        "Background jobs log ({})",
                        s.background_jobs_log.len()
                    ))
                    .font(t.text_sm_bold())
                    .color(t.text),
                )
                .child(jobs_box),
        )
}

// ============================================================================
// 3. Usage & Performance Analytics Dashboard (`CenterView::Stats`)
// ============================================================================

#[must_use]
pub fn render_stats_view(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let report = s.stats_report();

    let header = section_header(
        t,
        "Usage & Performance Analytics",
        "100% local telemetry computed directly from your SQLite/JSON session archive — zero cloud tracking",
        Some(
            row()
                .gap(8.0)
                .center_y()
                .child(micro_badge(t, "Local · $0.00", Tone::Success))
                .child(icon_pill_button(
                    t,
                    "stats-export-json-btn",
                    "Export Session JSON",
                    &icons::DOWNLOAD,
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.export_active_session_json(),
                )),
        ),
    );

    let speed_display = if report.peak_tok_per_sec > 0.1 {
        format!(
            "{:.1} / {:.1} tok/s",
            report.avg_tok_per_sec, report.peak_tok_per_sec
        )
    } else if s.runtime.decode_tok_per_sec > 0.1 {
        format!("{:.1} tok/s", s.runtime.decode_tok_per_sec)
    } else {
        "—".to_owned()
    };

    let tool_tone = if report.tool_success_pct >= 90.0 {
        Tone::Success
    } else if report.tool_success_pct >= 70.0 {
        Tone::Warning
    } else {
        Tone::Danger
    };

    let kpi_row = row()
        .key("stats-kpi-row")
        .w_full()
        .gap(12.0)
        .child(kpi_card(
            t,
            "stats-kpi-sessions",
            "Sessions",
            report.total_sessions.to_string(),
            format!(
                "{} user · {} assistant turns",
                report.total_user_turns, report.total_assistant_turns
            ),
            Tone::Accent,
        ))
        .child(kpi_card(
            t,
            "stats-kpi-tokens",
            "Total Tokens",
            format_compact_tokens(report.total_tokens),
            format!("{} local tool calls", report.total_tool_calls),
            Tone::Info,
        ))
        .child(kpi_card(
            t,
            "stats-kpi-speed",
            "Avg / Peak Speed",
            speed_display,
            format!(
                "KV {} · {}",
                s.config.engine.kv_quant.label(),
                s.config.engine.gpu_offload.label()
            ),
            Tone::Accent,
        ))
        .child(kpi_card(
            t,
            "stats-kpi-tools",
            "Tool Success Rate",
            format!("{:.1}%", report.tool_success_pct),
            if report.total_tool_calls == 0 {
                "No tool calls yet".to_owned()
            } else {
                format!("Across {} executed calls", report.total_tool_calls)
            },
            tool_tone,
        ));

    // Per-model breakdown bars
    let max_model_tokens = report
        .models
        .iter()
        .map(|m| m.total_tokens)
        .max()
        .unwrap_or(1)
        .max(1);

    let mut model_rows = col()
        .key("stats-model-breakdown")
        .w_full()
        .radius(12.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if report.models.is_empty() {
        model_rows = model_rows.child(
            row()
                .key("stats-models-empty")
                .w_full()
                .px(16.0)
                .py(18.0)
                .child(
                text("Run a local session to populate per-model throughput and token breakdowns.")
                    .font(t.text_xs())
                    .color(t.text_faint),
            ),
        );
    } else {
        for (idx, m) in report.models.iter().enumerate() {
            let is_last = idx + 1 == report.models.len();
            let ratio = (m.total_tokens as f32 / max_model_tokens as f32).clamp(0.04, 1.0);
            let tps_lbl = if m.avg_tok_per_sec > 0.1 {
                format!("{:.1} tok/s", m.avg_tok_per_sec)
            } else {
                "—".to_owned()
            };
            model_rows = model_rows.child(
                col()
                    .key(format!("stats-model-row-{idx}"))
                    .w_full()
                    .px(16.0)
                    .py(12.0)
                    .gap(7.0)
                    .border_sides(
                        [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                        t.border_subtle,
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
                                    .grow(1.0)
                                    .min_w(0.0)
                                    .center_y()
                                    .child(svg_icon(&icons::SONIC_MARK_ICON, 13.5, t.accent))
                                    .child(
                                        text(m.model.clone())
                                            .font(t.mono_xs_bold())
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(micro_badge(
                                        t,
                                        format!("{} sessions", m.sessions),
                                        Tone::Neutral,
                                    )),
                            )
                            .child(
                                row()
                                    .gap(10.0)
                                    .shrink_by(0.0)
                                    .center_y()
                                    .child(
                                        text(format!(
                                            "{} tok",
                                            format_compact_tokens(m.total_tokens)
                                        ))
                                        .font(t.mono_xs_bold())
                                        .color(t.text_muted),
                                    )
                                    .child(micro_badge(t, tps_lbl, Tone::Accent)),
                            ),
                    )
                    .child(
                        row()
                            .w_full()
                            .h(6.0)
                            .radius(3.0)
                            .fill(t.border_subtle)
                            .child(el().w_frac(ratio).h(6.0).radius(3.0).fill(t.accent)),
                    ),
            );
        }
    }

    let hw_card = surface_card(t)
        .key("stats-hardware-card")
        .child(
            text("Local Inference Hardware & Runtime")
                .font(t.text_sm_bold())
                .color(t.text),
        )
        .child(kv_pair(t, "GPU", &s.hardware.gpu_name, Tone::Accent))
        .child(kv_pair(
            t,
            "VRAM usage",
            &format!(
                "{:.2} / {:.1} GiB",
                s.runtime.vram_used_gib, s.runtime.vram_total_gib
            ),
            Tone::Info,
        ))
        .child(kv_pair(
            t,
            "Fast Mode (MTP-Tree)",
            if s.speed_mode { "Enabled" } else { "Off" },
            if s.speed_mode {
                Tone::Success
            } else {
                Tone::Neutral
            },
        ))
        .child(kv_pair(
            t,
            "Tool success meter",
            &format!("{:.1}%", report.tool_success_pct),
            tool_tone,
        ))
        .child(progress_meter(
            t,
            (report.tool_success_pct as f32 / 100.0).clamp(0.0, 1.0),
            tool_tone,
        ));

    col()
        .key("view-stats")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .gap(18.0)
        .scroll(ScrollSpec::default())
        .child(header)
        .child(kpi_row)
        .child(
            col()
                .key("stats-models-section")
                .w_full()
                .gap(8.0)
                .child(
                    text("Per-model token & throughput breakdown")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(model_rows),
        )
        .child(hw_card)
}

// ============================================================================
// 4. MCP Server Manager & BrowserOS MCP Status (`SettingsSection::Mcp`)
// ============================================================================

#[must_use]
pub fn render_settings_mcp(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    // 1. Live BrowserOS MCP Status Card
    let bos_badge = match s.browsers.browseros_mcp.as_ref() {
        Some(bos) if bos.running => micro_badge(t, "Live on 127.0.0.1", Tone::Success),
        Some(_) => micro_badge(t, "Installed (Standby)", Tone::Warning),
        None => micro_badge(t, "Not Detected", Tone::Neutral),
    };
    let bos_detail = if let Some(ref bos) = s.browsers.browseros_mcp {
        let tools = if bos.mcp_tools.is_empty() {
            "run".to_owned()
        } else {
            bos.mcp_tools.join(", ")
        };
        format!(
            "Endpoint: {} · {} {} · CDP :{} · Tools: [{}]",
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
        "Launch BrowserOS neo to auto-connect local Streamable HTTP MCP at http://127.0.0.1:9010/mcp"
            .to_owned()
    };

    let bos_card = col()
        .key("settings-mcp-browseros-card")
        .w_full()
        .padding(14.0)
        .gap(10.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.card)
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
                        .child(svg_icon(&icons::GLOBE, 15.0, t.accent))
                        .child(
                            text("BrowserOS neo MCP Bridge")
                                .font(t.text_sm_bold())
                                .color(t.text),
                        )
                        .child(bos_badge),
                )
                .child(
                    row()
                        .gap(6.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            "mcp-bos-toggle",
                            if s.config.sandbox.browseros_mcp_enabled {
                                "Enabled"
                            } else {
                                "Disabled"
                            },
                            s.config.sandbox.browseros_mcp_enabled,
                            false,
                            |app: &mut SonicLinuxApp| {
                                app.config.sandbox.browseros_mcp_enabled =
                                    !app.config.sandbox.browseros_mcp_enabled;
                            },
                        ))
                        .child(pill_button(
                            t,
                            "mcp-bos-rescan",
                            "Rescan",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.refresh_browsers(),
                        )),
                ),
        )
        .child(
            text(bos_detail)
                .font(t.mono_xs())
                .color(t.text_muted)
                .selectable(true)
                .wrap(),
        );

    // 2. Add Custom Local MCP Server Card
    let endpoint_placeholder = if s.mcp_transport_stdio {
        "Command (e.g. npx -y @modelcontextprotocol/server-filesystem .)"
    } else {
        "HTTP endpoint (e.g. http://127.0.0.1:8080/mcp)"
    };

    let add_card = col()
        .key("settings-mcp-add-card")
        .w_full()
        .padding(14.0)
        .gap(10.0)
        .radius(12.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_strong)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(7.0)
                        .center_y()
                        .child(svg_icon(&icons::SERVER, 14.0, t.accent))
                        .child(text("Add MCP Server").font(t.text_sm_bold()).color(t.text)),
                )
                .child(
                    row()
                        .gap(5.0)
                        .center_y()
                        .child(pill_button(
                            t,
                            "mcp-transport-http",
                            "HTTP",
                            !s.mcp_transport_stdio,
                            false,
                            |app: &mut SonicLinuxApp| app.mcp_transport_stdio = false,
                        ))
                        .child(pill_button(
                            t,
                            "mcp-transport-stdio",
                            "Stdio",
                            s.mcp_transport_stdio,
                            false,
                            |app: &mut SonicLinuxApp| app.mcp_transport_stdio = true,
                        )),
                ),
        )
        .child(
            row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    row()
                        .w(180.0)
                        .px(10.0)
                        .py(7.0)
                        .radius(8.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.mcp_name_input, t.text_xs())
                                .key("mcp-name-input")
                                .label("MCP server name")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder("Server name...", t.text_faint)
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.mcp_name_input
                                })),
                        ),
                )
                .child(
                    row()
                        .grow(1.0)
                        .min_w(0.0)
                        .px(10.0)
                        .py(7.0)
                        .radius(8.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .child(
                            text_input(&s.mcp_endpoint_input, t.mono_xs())
                                .key("mcp-endpoint-input")
                                .label("MCP endpoint URL or stdio command")
                                .w_full()
                                .fill(Color::TRANSPARENT)
                                .color(t.text)
                                .placeholder(endpoint_placeholder, t.text_faint)
                                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                    &mut app.mcp_endpoint_input
                                }))
                                .on_submit(|app: &mut SonicLinuxApp, _tx| app.add_mcp_server()),
                        ),
                )
                .child(pill_button(
                    t,
                    "mcp-add-btn",
                    "Add server",
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.add_mcp_server(),
                )),
        );

    // 3. Configured MCP Servers Roster
    let mut server_list = col()
        .key("settings-mcp-list")
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    if s.config.mcp_servers.is_empty() {
        server_list = server_list.child(
            row()
                .key("settings-mcp-empty")
                .w_full()
                .px(14.0)
                .py(16.0)
                .child(
                    text("No custom MCP servers configured yet. Add a local HTTP or stdio server above (persisted to ~/.sonic/config.toml).")
                        .font(t.text_xs())
                        .color(t.text_faint),
                ),
        );
    } else {
        for (idx, srv) in s.config.mcp_servers.iter().enumerate() {
            let is_last = idx + 1 == s.config.mcp_servers.len();
            let name_test = srv.name.clone();
            let name_rm = srv.name.clone();
            let status_tone = if srv.last_status.starts_with("OK") {
                Tone::Success
            } else if srv.last_status.starts_with("ERR") {
                Tone::Danger
            } else {
                Tone::Neutral
            };
            let status_lbl = if srv.last_status.is_empty() {
                "Not tested"
            } else {
                srv.last_status.as_str()
            };

            server_list = server_list.child(
                row()
                    .key(format!("mcp-srv-row-{idx}"))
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
                            .gap(3.0)
                            .child(
                                row()
                                    .gap(7.0)
                                    .center_y()
                                    .child(status_dot(
                                        t,
                                        if srv.enabled {
                                            Tone::Accent
                                        } else {
                                            Tone::Neutral
                                        },
                                        6.5,
                                    ))
                                    .child(
                                        text(srv.name.clone())
                                            .font(t.text_sm_bold())
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(micro_badge(t, srv.transport.to_uppercase(), Tone::Info))
                                    .child(micro_badge(t, status_lbl, status_tone)),
                            )
                            .child(
                                text(srv.endpoint_or_cmd.clone())
                                    .font(t.mono_xs())
                                    .color(t.text_faint)
                                    .selectable(true)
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
                                format!("mcp-test-{idx}"),
                                "Test",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| app.test_mcp_server(&name_test),
                            ))
                            .child(pill_button(
                                t,
                                format!("mcp-tog-{idx}"),
                                if srv.enabled { "Enabled" } else { "Off" },
                                srv.enabled,
                                false,
                                move |app: &mut SonicLinuxApp| {
                                    if let Some(m) = app.config.mcp_servers.get_mut(idx) {
                                        m.enabled = !m.enabled;
                                    }
                                    app.save_config_to_disk();
                                },
                            ))
                            .child(pill_button(
                                t,
                                format!("mcp-rm-{idx}"),
                                "Remove",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| app.remove_mcp_server(&name_rm),
                            )),
                    ),
            );
        }
    }

    col()
        .key("settings-mcp-panel")
        .w_full()
        .gap(16.0)
        .child(bos_card)
        .child(add_card)
        .child(
            col()
                .key("settings-mcp-roster")
                .w_full()
                .gap(8.0)
                .child(
                    text(format!(
                        "Configured MCP servers ({})",
                        s.config.mcp_servers.len()
                    ))
                    .font(t.text_sm_bold())
                    .color(t.text),
                )
                .child(server_list),
        )
}

// ============================================================================
// 5. Compact Side-by-Side Split Secondary Pane (`Files` / `Diff` / `Terminal`)
// ============================================================================

#[must_use]
pub fn render_split_secondary_pane(s: &SonicLinuxApp, t: &SonicTokens, kind: SplitPaneKind) -> El {
    let tab_bar = row()
        .key("split-pane-header")
        .w_full()
        .px(10.0)
        .py(7.0)
        .gap(6.0)
        .justify_between()
        .center_y()
        .fill(t.panel_subtle)
        .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
        .child(
            row()
                .gap(4.0)
                .center_y()
                .child(pill_button(
                    t,
                    "split-tab-files",
                    "Files",
                    kind == SplitPaneKind::Files,
                    false,
                    |app: &mut SonicLinuxApp| {
                        app.split_pane = Some(SplitPaneKind::Files);
                        if app.selected_file_path.is_none()
                            && let Some(first) = app.workspace_files.first().cloned()
                        {
                            app.open_workspace_file(&first);
                        }
                    },
                ))
                .child(pill_button(
                    t,
                    "split-tab-diff",
                    "Diff",
                    kind == SplitPaneKind::Diff,
                    false,
                    |app: &mut SonicLinuxApp| app.split_pane = Some(SplitPaneKind::Diff),
                ))
                .child(pill_button(
                    t,
                    "split-tab-terminal",
                    "Terminal",
                    kind == SplitPaneKind::Terminal,
                    false,
                    |app: &mut SonicLinuxApp| app.split_pane = Some(SplitPaneKind::Terminal),
                )),
        )
        .child(
            row()
                .gap(4.0)
                .center_y()
                .child(pill_button(
                    t,
                    "split-expand-full",
                    "Full",
                    false,
                    false,
                    move |app: &mut SonicLinuxApp| {
                        let target = match kind {
                            SplitPaneKind::Files => CenterView::Files,
                            SplitPaneKind::Diff => CenterView::Worktrees,
                            SplitPaneKind::Terminal => CenterView::Terminal,
                        };
                        app.split_pane = None;
                        app.set_center_view(target);
                    },
                ))
                .child(icon_btn(
                    t,
                    "split-close-btn",
                    "Close split pane",
                    &icons::CLOSE,
                    false,
                    |app: &mut SonicLinuxApp| app.split_pane = None,
                )),
        );

    let body = match kind {
        SplitPaneKind::Files => render_split_files_body(s, t),
        SplitPaneKind::Diff => render_split_diff_body(s, t),
        SplitPaneKind::Terminal => render_split_terminal_body(s, t),
    };

    col()
        .key("sonic-split-secondary-pane")
        .w(440.0)
        .h_full()
        .min_h(0.0)
        .fill(t.panel)
        .border_sides([0.0, 0.0, 0.0, t.hairline_width], t.border_strong)
        .child(tab_bar)
        .child(body)
}

fn render_split_files_body(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let query = s.file_search_input.text.trim().to_ascii_lowercase();
    let matches: Vec<&String> = s
        .workspace_files
        .iter()
        .filter(|p| query.is_empty() || p.to_ascii_lowercase().contains(&query))
        .take(18)
        .collect();

    let mut file_chips = row()
        .key("split-files-chips")
        .w_full()
        .gap(4.0)
        .flex_wrap()
        .center_y();
    for (idx, p) in matches.iter().enumerate() {
        let p_open = (*p).clone();
        let active = s.selected_file_path.as_deref() == Some(p.as_str());
        let short = p
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(p.as_str())
            .to_owned();
        file_chips = file_chips.child(pill_button(
            t,
            format!("split-file-chip-{idx}"),
            short,
            active,
            false,
            move |app: &mut SonicLinuxApp| app.open_workspace_file(&p_open),
        ));
    }

    let mut code = col().key("split-files-code").w_full().py(4.0);
    if let Some(ref rel) = s.selected_file_path {
        for (idx, line) in s.selected_file_content.lines().take(240).enumerate() {
            code = code.child(
                row()
                    .key(format!("split-fln-{idx}"))
                    .w_full()
                    .px(8.0)
                    .py(1.0)
                    .gap(8.0)
                    .child(
                        text(format!("{:>3}", idx + 1))
                            .font(t.mono_xs())
                            .color(t.text_faint)
                            .w(24.0)
                            .align(Align::End)
                            .nowrap(),
                    )
                    .child(
                        text(line.to_owned())
                            .font(t.mono_xs())
                            .color(t.text)
                            .grow(1.0)
                            .selectable(true)
                            .wrap(),
                    ),
            );
        }
        let header_path = rel.clone();
        col()
            .key("split-body-files")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .padding(10.0)
            .gap(8.0)
            .child(
                row()
                    .w_full()
                    .px(8.0)
                    .py(5.0)
                    .gap(6.0)
                    .radius(7.0)
                    .fill(t.composer_bg)
                    .border(t.hairline_width, t.border_strong)
                    .center_y()
                    .child(svg_icon(&icons::MAGNIFYING_GLASS, 12.0, t.text_faint))
                    .child(
                        text_input(&s.file_search_input, t.text_xs())
                            .key("split-file-search-input")
                            .label("Filter split pane files")
                            .grow(1.0)
                            .fill(Color::TRANSPARENT)
                            .color(t.text)
                            .placeholder("Filter workspace files...", t.text_faint)
                            .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                                &mut app.file_search_input
                            })),
                    ),
            )
            .child(file_chips)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .gap(6.0)
                    .child(
                        text(header_path)
                            .font(t.mono_xs_bold())
                            .color(t.accent)
                            .truncate(),
                    )
                    .child(pill_button(
                        t,
                        "split-file-attach",
                        "Attach",
                        false,
                        true,
                        |app: &mut SonicLinuxApp| app.send_selected_file_to_composer(),
                    )),
            )
            .child(
                col()
                    .key("split-file-code-scroll")
                    .w_full()
                    .grow(1.0)
                    .min_h(0.0)
                    .radius(8.0)
                    .fill(t.code_bg)
                    .border(t.hairline_width, t.border_subtle)
                    .scroll(ScrollSpec::default())
                    .child(code),
            )
    } else {
        col()
            .key("split-body-files-empty")
            .w_full()
            .grow(1.0)
            .padding(12.0)
            .gap(10.0)
            .child(file_chips)
            .child(
                text("Pick a file above to inspect it side-by-side with your active session.")
                    .font(t.text_xs())
                    .color(t.text_faint)
                    .wrap(),
            )
    }
}

fn render_split_diff_body(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut lines = col().key("split-diff-lines").w_full().py(4.0);
    let mut file_label = "Workspace diff".to_owned();
    if let Some(wt) = s.harness.worktrees.get(s.harness.selected_worktree_idx) {
        if let Some(d) = wt.diffs.first() {
            file_label = d.new_path.clone();
        }
        for (idx, r) in wt.split_rows_for(0).into_iter().enumerate() {
            if let Some(old_txt) = r.old_text
                && r.kind == DiffLineKind::Removed
            {
                let ln = r.old_line_no.unwrap_or(idx + 1);
                lines = lines.child(
                    row()
                        .key(format!("sp-diff-del-{idx}"))
                        .w_full()
                        .px(8.0)
                        .py(1.5)
                        .gap(6.0)
                        .fill(t.diff_del_bg)
                        .child(
                            text(format!("{ln:>3}"))
                                .font(t.mono_xs())
                                .color(t.danger)
                                .w(22.0)
                                .nowrap(),
                        )
                        .child(text("-").font(t.mono_xs_bold()).color(t.danger).nowrap())
                        .child(
                            text(old_txt)
                                .font(t.mono_xs())
                                .color(t.text)
                                .grow(1.0)
                                .selectable(true)
                                .wrap(),
                        ),
                );
            }
            if let Some(new_txt) = r.new_text {
                let ln = r.new_line_no.unwrap_or(idx + 1);
                let (pfx, bg, fg) = match r.kind {
                    DiffLineKind::Added => ("+", t.diff_add_bg, t.success),
                    DiffLineKind::Removed => ("-", t.diff_del_bg, t.danger),
                    DiffLineKind::Context => (" ", Color::TRANSPARENT, t.text_faint),
                };
                lines = lines.child(
                    row()
                        .key(format!("sp-diff-add-{idx}"))
                        .w_full()
                        .px(8.0)
                        .py(1.5)
                        .gap(6.0)
                        .fill(bg)
                        .child(
                            text(format!("{ln:>3}"))
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .w(22.0)
                                .nowrap(),
                        )
                        .child(text(pfx).font(t.mono_xs_bold()).color(fg).nowrap())
                        .child(
                            text(new_txt)
                                .font(t.mono_xs())
                                .color(t.text)
                                .grow(1.0)
                                .selectable(true)
                                .wrap(),
                        ),
                );
            }
        }
    }

    let cmt_count = s
        .inbox
        .selected()
        .map(|thr| thr.diff_comments.len())
        .unwrap_or(0);

    col()
        .key("split-body-diff")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(10.0)
        .gap(8.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text(file_label)
                        .font(t.mono_xs_bold())
                        .color(t.text)
                        .truncate(),
                )
                .child(pill_button(
                    t,
                    "split-diff-refresh",
                    "Sync",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.refresh_git(),
                )),
        )
        .child(
            col()
                .key("split-diff-scroll")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .radius(8.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_subtle)
                .scroll(ScrollSpec::default())
                .child(lines),
        )
        .child(if cmt_count > 0 {
            row()
                .key("split-diff-send-cmts-row")
                .w_full()
                .justify_end()
                .child(pill_button(
                    t,
                    "split-diff-send-cmts",
                    format!("Send {cmt_count} review comment(s)"),
                    false,
                    true,
                    |app: &mut SonicLinuxApp| app.send_diff_comments_to_composer(),
                ))
        } else {
            el().key("split-diff-send-cmts-empty")
        })
}

fn render_split_terminal_body(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let mut lines = col().key("split-pty-lines").w_full().padding(10.0).gap(3.0);
    for (idx, line) in s.harness.terminal_lines.iter().enumerate() {
        let fg = if line.starts_with('$') {
            t.accent
        } else if line.starts_with("stderr:") {
            t.danger
        } else {
            t.text_muted
        };
        lines = lines.child(
            text(line.clone())
                .key(format!("sp-pty-ln-{idx}"))
                .font(t.mono_xs())
                .color(fg)
                .selectable(true)
                .wrap(),
        );
    }

    col()
        .key("split-body-terminal")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .padding(10.0)
        .gap(8.0)
        .child(
            row()
                .w_full()
                .gap(5.0)
                .center_y()
                .child(pill_button(
                    t,
                    "sp-pty-git",
                    "git status",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| {
                        app.run_terminal_command_str("git status --short".to_owned());
                    },
                ))
                .child(pill_button(
                    t,
                    "sp-pty-clear",
                    "Clear",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.harness.terminal_lines.clear(),
                )),
        )
        .child(
            col()
                .key("split-pty-scroll")
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .radius(8.0)
                .fill(t.code_bg)
                .border(t.hairline_width, t.border_subtle)
                .scroll(ScrollSpec::stick_bottom())
                .child(lines),
        )
        .child(hairline_h(t).key("split-pty-div"))
        .child(
            row()
                .key("split-pty-prompt-row")
                .w_full()
                .px(9.0)
                .py(7.0)
                .gap(7.0)
                .radius(8.0)
                .fill(t.composer_bg)
                .border(t.hairline_width, t.border_strong)
                .center_y()
                .child(text("$").font(t.mono_xs_bold()).color(t.accent).nowrap())
                .child(
                    text_input(&s.terminal_input, t.mono_xs())
                        .key("split-pty-input")
                        .label("Run command in split sandbox terminal")
                        .grow(1.0)
                        .fill(Color::TRANSPARENT)
                        .color(t.text)
                        .placeholder("Run command in sandbox...", t.text_faint)
                        .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                            &mut app.terminal_input
                        }))
                        .on_submit(|app: &mut SonicLinuxApp, _tx| app.submit_terminal_command()),
                ),
        )
}
