//! View 4: Hermes Layered Memory — live tabs for `MEMORY.md`, `USER.md`, and Episodic/Semantic
//! Recall with SQLite FTS5 + vector hybrid search, relevance scores, pin/delete, and auto-extract.

use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};

use crate::state::{MemoryTab, SonicApp};
use crate::theme_tokens::{
    ResolvedTheme, badge, button_el, card, code_block, divider, section_header, toggle_el,
};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(section_header(
            t,
            "Hermes Layered Memory",
            Some(
                "Core MEMORY.md, USER.md profile, and SQLite FTS5 + dense vector hybrid recall"
                    .to_owned(),
            ),
        ))
        .child(toggle_el(
            t,
            "mem-auto-extract",
            "Auto-Extract Session Facts",
            s.auto_extract_memory,
            false,
            |app: &mut SonicApp| app.auto_extract_memory = !app.auto_extract_memory,
        ));

    let tabs = row()
        .w_full()
        .gap(6.0)
        .child(button_el(
            t,
            "mem-tab-recall",
            "Episodic & Semantic Recall",
            if s.memory_tab == MemoryTab::Recall {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            },
            false,
            |app: &mut SonicApp| {
                app.memory_tab = MemoryTab::Recall;
                app.refresh_memory_search();
            },
        ))
        .child(button_el(
            t,
            "mem-tab-core",
            "MEMORY.md (Core)",
            if s.memory_tab == MemoryTab::MemoryMd {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            },
            false,
            |app: &mut SonicApp| app.memory_tab = MemoryTab::MemoryMd,
        ))
        .child(button_el(
            t,
            "mem-tab-user",
            "USER.md (Preferences)",
            if s.memory_tab == MemoryTab::UserMd {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            },
            false,
            |app: &mut SonicApp| app.memory_tab = MemoryTab::UserMd,
        ));

    let body = match s.memory_tab {
        MemoryTab::MemoryMd => card(t, false)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .child(
                        text("MEMORY.md (Synced Pinned Core Facts)")
                            .font(t.body_bold())
                            .color(t.text),
                    )
                    .child(badge(t, "Auto-Synced", ToneToken::Success)),
            )
            .child(code_block(t, &s.memory_md_cache, Some("markdown"), true)),
        MemoryTab::UserMd => card(t, false)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .child(
                        text("USER.md (Coding Style & Preferences)")
                            .font(t.body_bold())
                            .color(t.text),
                    )
                    .child(badge(t, "User Layer", ToneToken::AccentSecondary)),
            )
            .child(code_block(t, &s.user_md_cache, Some("markdown"), true)),
        MemoryTab::Recall => {
            let search_bar = row()
                .w_full()
                .gap(8.0)
                .center_y()
                .child(
                    text_input(&s.memory_search, t.sm())
                        .key("mem-search-input")
                        .label("Hybrid memory search query")
                        .single_line()
                        .grow(1.0)
                        .h(32.0)
                        .px(10.0)
                        .radius(t.radius(RadiusToken::Md))
                        .fill(t.code_bg)
                        .border(1.0, t.border)
                        .color(t.text)
                        .placeholder(
                            "Search SQLite FTS5 + dense semantic recall...",
                            t.text_muted,
                        )
                        .on_edit(edit_access(|app: &mut SonicApp| &mut app.memory_search))
                        .on_submit(|app: &mut SonicApp, _tx| app.refresh_memory_search()),
                )
                .child(button_el(
                    t,
                    "mem-search-btn",
                    "Hybrid Search",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.refresh_memory_search(),
                ));

            let mut cards = col().w_full().gap(8.0);
            if s.memory_hits.is_empty() {
                for entry in &s.memory_entries {
                    cards = cards.child(render_memory_card(t, entry, None));
                }
            } else {
                for hit in &s.memory_hits {
                    cards = cards.child(render_memory_card(
                        t,
                        &hit.entry,
                        Some((hit.score, hit.fts_score, hit.vector_score)),
                    ));
                }
            }

            let add_card = card(t, false)
                .child(
                    text("ADD MEMORY FACT")
                        .font(t.xs_bold())
                        .color(t.text_muted),
                )
                .child(
                    row()
                        .w_full()
                        .gap(8.0)
                        .child(
                            text_input(&s.new_memory_title, t.sm())
                                .key("mem-new-title")
                                .label("New memory title")
                                .single_line()
                                .w(220.0)
                                .h(30.0)
                                .px(8.0)
                                .radius(t.radius(RadiusToken::Md))
                                .fill(t.code_bg)
                                .border(1.0, t.border)
                                .color(t.text)
                                .placeholder("Fact title...", t.text_muted)
                                .on_edit(edit_access(|app: &mut SonicApp| {
                                    &mut app.new_memory_title
                                })),
                        )
                        .child(
                            text_input(&s.new_memory_body, t.sm())
                                .key("mem-new-body")
                                .label("New memory content")
                                .single_line()
                                .grow(1.0)
                                .h(30.0)
                                .px(8.0)
                                .radius(t.radius(RadiusToken::Md))
                                .fill(t.code_bg)
                                .border(1.0, t.border)
                                .color(t.text)
                                .placeholder("Fact content stored in SQLite FTS5...", t.text_muted)
                                .on_edit(edit_access(|app: &mut SonicApp| {
                                    &mut app.new_memory_body
                                })),
                        )
                        .child(button_el(
                            t,
                            "mem-add-btn",
                            "+ Add",
                            ButtonVariant::Primary,
                            false,
                            |app: &mut SonicApp| app.add_memory_entry(),
                        )),
                );

            col()
                .w_full()
                .gap(10.0)
                .child(search_bar)
                .child(cards)
                .child(add_card)
        }
    };

    col()
        .key("view-memory")
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .child(header)
        .child(tabs)
        .child(divider(t))
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .child(body),
        )
}

fn render_memory_card(
    t: &ResolvedTheme,
    entry: &sonic_agent::MemoryEntry,
    scores: Option<(f64, f64, f64)>,
) -> El {
    let id_pin = entry.id.clone();
    let id_del = entry.id.clone();
    let mut badges = row().gap(6.0).center_y().child(badge(
        t,
        entry.layer.as_str().to_uppercase(),
        ToneToken::Accent,
    ));
    if let Some((total, fts, vec_s)) = scores {
        badges = badges.child(badge(
            t,
            format!("score {total:.2} (FTS {fts:.2} • Vec {vec_s:.2})"),
            ToneToken::Success,
        ));
    }
    if entry.pinned {
        badges = badges.child(badge(t, "PINNED", ToneToken::Warning));
    }

    card(t, true)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(text(entry.title.clone()).font(t.body_bold()).color(t.text))
                .child(badges),
        )
        .child(
            text(entry.content.clone())
                .font(t.sm())
                .color(t.text_muted)
                .wrap(),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text(format!("tags: {}", entry.tags.join(", ")))
                        .font(t.mono_xs())
                        .color(t.text_muted),
                )
                .child(
                    row()
                        .gap(6.0)
                        .child(button_el(
                            t,
                            format!("mem-pin-{}", entry.id),
                            if entry.pinned { "Unpin" } else { "Pin" },
                            ButtonVariant::Secondary,
                            false,
                            move |app: &mut SonicApp| app.toggle_memory_pin(&id_pin),
                        ))
                        .child(button_el(
                            t,
                            format!("mem-del-{}", entry.id),
                            "Delete",
                            ButtonVariant::Danger,
                            false,
                            move |app: &mut SonicApp| app.delete_memory_entry(&id_del),
                        )),
                ),
        )
}
