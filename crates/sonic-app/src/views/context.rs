//! View 3: Visual Context Manager — 8-bucket color-coded stacked token budget bar,
//! interactive pin/prune toggles, KV-prefix cache hit badge, branch DAG tree viewer,
//! and manual/auto compaction with diff/summary preview.

use rune::{El, ScrollSpec, col, edit_access, el, row, text, text_input};
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};
use sonic_protocol::ChatRole;

use crate::state::SonicApp;
use crate::theme_tokens::{ResolvedTheme, badge, button_el, card, divider, section_header};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let bd = s.context.breakdown();
    let max_tok = bd.max_context_tokens.max(1) as f32;

    let buckets = [
        ("system", bd.system, t.accent),
        ("rules", bd.rules, t.warning),
        ("skills", bd.skills, t.success),
        ("memory", bd.memory, t.accent_secondary),
        ("files", bd.files, t.accent.brightness(0.8)),
        ("tools", bd.tools, t.danger),
        ("history", bd.history, t.text_muted),
        ("kv_cached", bd.kv_cached, t.success.brightness(1.15)),
    ];

    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(section_header(
            t,
            "Visual Context Manager",
            Some(
                "8-bucket token accounting, KV prefix hits, DAG branching, and lossless compaction"
                    .to_owned(),
            ),
        ))
        .child(
            row()
                .gap(6.0)
                .center_y()
                .child(badge(
                    t,
                    format!("KV Prefix Hit: {} tok", bd.kv_cached),
                    ToneToken::Success,
                ))
                .child(badge(
                    t,
                    format!(
                        "{:.1}% of {}K",
                        bd.utilization_pct,
                        bd.max_context_tokens / 1024
                    ),
                    ToneToken::Accent,
                )),
        );

    // 8-bucket color-coded stacked token budget bar
    let mut bar_row = row()
        .w_full()
        .h(18.0)
        .radius(t.radius(RadiusToken::Md))
        .fill(t.code_bg)
        .border(1.0, t.border)
        .gap(1.0);
    for (name, count, col_val) in buckets {
        if count > 0 {
            let frac = (count as f32 / max_tok).max(0.025);
            bar_row = bar_row.child(
                el().key(format!("ctx-seg-{name}"))
                    .w_frac(frac)
                    .h_full()
                    .fill(col_val),
            );
        }
    }

    let mut legend = row().w_full().gap(10.0).flex_wrap().center_y();
    for (name, count, col_val) in buckets {
        legend = legend.child(
            row()
                .gap(5.0)
                .center_y()
                .child(el().size(9.0, 9.0).radius(3.0).fill(col_val))
                .child(
                    text(format!("{name}: {count}"))
                        .font(t.mono_xs())
                        .color(t.text),
                ),
        );
    }

    let budget_card = card(t, false)
        .child(
            row()
                .w_full()
                .justify_between()
                .child(
                    text("STACKED TOKEN BUDGET (8 BUCKETS)")
                        .font(t.xs_bold())
                        .color(t.text_muted),
                )
                .child(
                    text(format!(
                        "Active {} tok • Available {} tok",
                        bd.total_tokens, bd.available_tokens
                    ))
                    .font(t.mono_xs())
                    .color(t.text),
                ),
        )
        .child(bar_row)
        .child(legend);

    // Conversation lineage with interactive pin/prune toggles
    let mut nodes_col = col().w_full().gap(6.0);
    for node in s.context.active_lineage() {
        let nid_pin = node.id.clone();
        let nid_prune = node.id.clone();
        let role_str = match node.role {
            ChatRole::User => "USER",
            ChatRole::Assistant => "ASSISTANT",
            ChatRole::System | ChatRole::Developer => "SYSTEM",
            ChatRole::Tool => "TOOL",
        };
        nodes_col = nodes_col.child(
            row()
                .key(format!("ctx-node-{}", node.id))
                .w_full()
                .padding(8.0)
                .gap(8.0)
                .center_y()
                .radius(t.radius(RadiusToken::Md))
                .fill(if node.pruned {
                    t.code_bg
                } else {
                    t.surface_elevated
                })
                .border(1.0, if node.pinned { t.accent } else { t.border })
                .opacity(if node.pruned { 0.55 } else { 1.0 })
                .child(badge(t, role_str, ToneToken::Accent))
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            text(node.content.clone())
                                .font(t.sm())
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(format!(
                                "{} tok • branch `{}`{}",
                                node.tokens,
                                node.branch_name,
                                node.checkpoint_label
                                    .as_deref()
                                    .map(|c| format!(" • checkpoint: {c}"))
                                    .unwrap_or_default()
                            ))
                            .font(t.mono_xs())
                            .color(t.text_muted),
                        ),
                )
                .child(button_el(
                    t,
                    format!("ctx-pin-{}", node.id),
                    if node.pinned { "Pinned" } else { "Pin" },
                    if node.pinned {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    },
                    false,
                    move |app: &mut SonicApp| app.toggle_context_pin(&nid_pin),
                ))
                .child(button_el(
                    t,
                    format!("ctx-prune-{}", node.id),
                    if node.pruned { "Restore" } else { "Prune" },
                    if node.pruned {
                        ButtonVariant::Secondary
                    } else {
                        ButtonVariant::Ghost
                    },
                    false,
                    move |app: &mut SonicApp| app.toggle_context_prune(&nid_prune),
                )),
        );
    }

    // Branch DAG & Compaction preview card
    let mut dag_rows = col().w_full().gap(6.0);
    for br in s.context.list_branches() {
        let is_active = br == s.context.active_branch();
        let br_clone = br.clone();
        dag_rows = dag_rows.child(
            row()
                .w_full()
                .px(8.0)
                .py(5.0)
                .justify_between()
                .center_y()
                .radius(t.radius(RadiusToken::Sm))
                .fill(if is_active {
                    t.accent_subtle
                } else {
                    t.code_bg
                })
                .border(1.0, if is_active { t.accent } else { t.border })
                .on_press(move |app: &mut SonicApp| app.switch_context_branch(&br_clone))
                .child(text(format!("├─ {br}")).font(t.mono_sm()).color(t.text))
                .child(badge(
                    t,
                    if is_active { "ACTIVE" } else { "SWITCH" },
                    if is_active {
                        ToneToken::Success
                    } else {
                        ToneToken::Muted
                    },
                )),
        );
    }

    let mut dag_card = card(t, false)
        .w(320.0)
        .child(
            text("BRANCH DAG & COMPACTION")
                .font(t.xs_bold())
                .color(t.text_muted),
        )
        .child(dag_rows)
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(
                    text_input(&s.new_branch_name, t.xs())
                        .key("ctx-new-branch-input")
                        .label("New context branch name")
                        .single_line()
                        .grow(1.0)
                        .h(28.0)
                        .px(8.0)
                        .radius(t.radius(RadiusToken::Sm))
                        .fill(t.code_bg)
                        .border(1.0, t.border)
                        .color(t.text)
                        .placeholder("Fork branch name...", t.text_muted)
                        .on_edit(edit_access(|app: &mut SonicApp| &mut app.new_branch_name)),
                )
                .child(button_el(
                    t,
                    "ctx-fork-btn",
                    "Fork",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.fork_context_branch(),
                )),
        )
        .child(divider(t))
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(button_el(
                    t,
                    "ctx-preview-compact",
                    "Preview Compact",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.preview_compaction(),
                ))
                .child(button_el(
                    t,
                    "ctx-apply-compact",
                    "Apply Compact",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.apply_compaction(),
                )),
        );

    if let Some(prev) = &s.compaction_preview {
        dag_card = dag_card.child(
            col()
                .w_full()
                .padding(8.0)
                .gap(4.0)
                .radius(t.radius(RadiusToken::Sm))
                .fill(t.code_bg)
                .border(1.0, t.border)
                .child(
                    text(format!(
                        "Saves ~{} tok ({} nodes compacted, {} pinned kept)",
                        prev.tokens_saved,
                        prev.candidate_node_ids.len(),
                        prev.preserved_pinned_count
                    ))
                    .font(t.xs_bold())
                    .color(t.success),
                )
                .child(
                    text(prev.draft_summary.clone())
                        .font(t.xs())
                        .color(t.text_muted)
                        .wrap(),
                ),
        );
    }

    let bottom_row = row()
        .w_full()
        .gap(12.0)
        .items_start()
        .child(
            card(t, false)
                .grow(1.0)
                .min_w(0.0)
                .child(
                    text("ACTIVE LINEAGE MESSAGES (PIN / PRUNE)")
                        .font(t.xs_bold())
                        .color(t.text_muted),
                )
                .child(nodes_col),
        )
        .child(dag_card);

    col()
        .key("view-context")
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
                .gap(12.0)
                .child(budget_card)
                .child(bottom_row),
        )
}
