//! View 5: Skills Manager (`SKILL.md`) — auto-discovered skills list, toggle/pin per session,
//! progressive-disclosure token cost indicator, inline `SKILL.md` editor, and "Distill from Current Session".

use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};
use sonic_agent::SkillScope;
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};

use crate::state::SonicApp;
use crate::theme_tokens::{ResolvedTheme, badge, button_el, card, divider, section_header};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let skills = s.skill_mgr.list();
    let total_index_tokens: usize = skills
        .iter()
        .filter(|sk| sk.enabled)
        .map(|sk| (sk.metadata.name.len() + sk.metadata.description.len()) / 4 + 8)
        .sum();
    let total_expanded_tokens: usize = skills
        .iter()
        .filter(|sk| sk.enabled)
        .map(|sk| sk.token_estimate)
        .sum();

    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(section_header(
            t,
            "Skills Manager (SKILL.md)",
            Some(
                "Progressive-disclosure skills from presets/skills, ~/.sonic/skills, and workspace"
                    .to_owned(),
            ),
        ))
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(badge(
                    t,
                    format!(
                        "Index: ~{total_index_tokens} tok (Full: ~{total_expanded_tokens} tok)"
                    ),
                    ToneToken::Accent,
                ))
                .child(button_el(
                    t,
                    "skills-distill-btn",
                    "Distill from Current Session",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.distill_session_to_skill(),
                )),
        );

    let mut list_col = col().w_full().gap(8.0);
    for sk in &skills {
        let selected = s.selected_skill_id.as_deref() == Some(sk.id.as_str());
        let scope_str = match sk.scope {
            SkillScope::Preset => "PRESET",
            SkillScope::User => "~/.SONIC",
            SkillScope::Workspace => "WORKSPACE",
        };
        let sid_sel = sk.id.clone();
        let sid_tog = sk.id.clone();
        let sid_pin = sk.id.clone();

        list_col = list_col.child(
            col()
                .key(format!("skill-card-{}", sk.id))
                .w_full()
                .padding(10.0)
                .gap(6.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(if selected {
                    t.accent_subtle
                } else {
                    t.surface_elevated
                })
                .border(1.0, if selected { t.accent } else { t.border })
                .on_press(move |app: &mut SonicApp| app.select_skill(&sid_sel))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text(sk.metadata.name.clone())
                                .font(t.body_bold())
                                .color(t.text),
                        )
                        .child(
                            row()
                                .gap(4.0)
                                .child(badge(t, scope_str, ToneToken::Default))
                                .child(badge(
                                    t,
                                    format!("~{} tok", sk.token_estimate),
                                    ToneToken::AccentSecondary,
                                )),
                        ),
                )
                .child(
                    text(sk.metadata.description.clone())
                        .font(t.xs())
                        .color(t.text_muted)
                        .wrap(),
                )
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            text(sk.source_path.display().to_string())
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .truncate(),
                        )
                        .child(
                            row()
                                .gap(6.0)
                                .child(button_el(
                                    t,
                                    format!("skill-pin-{}", sk.id),
                                    if sk.pinned { "Pinned" } else { "Pin" },
                                    if sk.pinned {
                                        ButtonVariant::Primary
                                    } else {
                                        ButtonVariant::Ghost
                                    },
                                    false,
                                    move |app: &mut SonicApp| app.toggle_skill_pinned(&sid_pin),
                                ))
                                .child(button_el(
                                    t,
                                    format!("skill-en-{}", sk.id),
                                    if sk.enabled { "Enabled" } else { "Disabled" },
                                    if sk.enabled {
                                        ButtonVariant::Secondary
                                    } else {
                                        ButtonVariant::Ghost
                                    },
                                    false,
                                    move |app: &mut SonicApp| app.toggle_skill_enabled(&sid_tog),
                                )),
                        ),
                ),
        );
    }

    let editor_card = card(t, false)
        .grow(1.0)
        .min_w(0.0)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text(format!(
                        "INLINE SKILL.MD EDITOR — {}",
                        s.selected_skill_id.as_deref().unwrap_or("None")
                    ))
                    .font(t.xs_bold())
                    .color(t.text_muted),
                )
                .child(badge(t, "Progressive Disclosure", ToneToken::Success)),
        )
        .child(
            text_input(&s.skill_editor, t.mono_sm())
                .key("skills-md-editor")
                .label("SKILL.md markdown editor")
                .w_full()
                .min_h(340.0)
                .padding(10.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.code_bg)
                .border(1.0, t.border)
                .color(t.text)
                .return_inserts_newline(true)
                .on_edit(edit_access(|app: &mut SonicApp| &mut app.skill_editor)),
        );

    let split = row()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(12.0)
        .items_start()
        .child(
            col()
                .w(360.0)
                .h_full()
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .child(list_col),
        )
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .h_full()
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .child(editor_card),
        );

    let mut root = col()
        .key("view-skills")
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .child(header)
        .child(divider(t))
        .child(split);

    if let Some(notice) = &s.skill_notice {
        root = root.child(
            row()
                .w_full()
                .px(10.0)
                .py(6.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.success_subtle)
                .border(1.0, t.success.alpha(0.4))
                .child(text(notice.clone()).font(t.sm()).color(t.success)),
        );
    }
    root
}
