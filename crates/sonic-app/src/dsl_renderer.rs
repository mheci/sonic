//! Native Declarative `sonic_ext::UiNodeSpec` -> `rune::El` renderer.
//!
//! Maps all 16 `UiNodeSpec` variants cleanly into styled Rune element trees driven 100% by
//! `ResolvedTheme`, wiring every `Button`, `Toggle`, and `Input` callback back into
//! `ExtensionManager::dispatch_action` on `SonicApp`.

use rune::{El, ScrollSpec, col, row, spacer, text};
use serde_json::{Value, json};
use sonic_ext::{
    AlignItems, CustomPanelView, FontWeight, JustifyContent, Orientation, PanelSourceKind,
    RadiusToken, SpacingToken, StyleSpec, TextSizeToken, ToneToken, UiNodeSpec,
};

use crate::state::SonicApp;
use crate::theme_tokens::{
    ResolvedTheme, badge, button_el, card, code_block, divider, metric_tile, progress_bar,
    sparkline, toggle_el, v_divider,
};

/// Renders a resolved `CustomPanelView` (JSON declarative, Rhai, WASM, or agent-registered panel).
#[must_use]
pub fn render_custom_panel(
    state: &SonicApp,
    t: &ResolvedTheme,
    panel: &CustomPanelView,
    key_prefix: &str,
) -> El {
    let source_badge = match panel.source_kind {
        PanelSourceKind::DeclarativePlugin => ("JSON", ToneToken::Accent),
        PanelSourceKind::RhaiPlugin => ("RHAI", ToneToken::Success),
        PanelSourceKind::WasmPlugin => ("WASM", ToneToken::AccentSecondary),
        PanelSourceKind::AgentControl => ("AGENT ui.*", ToneToken::Warning),
    };

    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(6.0)
        .child(
            text(panel.title.clone())
                .font(t.sm_bold())
                .color(t.text)
                .truncate(),
        )
        .child(badge(t, source_badge.0, source_badge.1));

    let body = render_node(
        state,
        t,
        &panel.panel_id,
        &panel.root,
        &format!("{key_prefix}-{}", panel.panel_id),
    );

    col()
        .key(format!("{key_prefix}-panel-{}", panel.panel_id))
        .w_full()
        .gap(6.0)
        .child(header)
        .child(body)
}

/// Renders any of the 16 `sonic_ext::UiNodeSpec` variants into a native Rune `El`.
#[must_use]
pub fn render_node(
    state: &SonicApp,
    t: &ResolvedTheme,
    panel_id: &str,
    node: &UiNodeSpec,
    key_path: &str,
) -> El {
    match node {
        UiNodeSpec::Row {
            children,
            gap,
            align,
            justify,
            wrap,
            style,
        } => {
            let mut r = row().key(node_key(style, key_path, "row")).w_full();
            r = r.gap(t.space(gap.unwrap_or(SpacingToken::Sm)));
            if *wrap {
                r = r.flex_wrap();
            }
            r = apply_align(r, align.unwrap_or(AlignItems::Center));
            r = apply_justify(r, justify.unwrap_or(JustifyContent::Start));
            for (idx, child) in children.iter().enumerate() {
                r = r.child(render_node(
                    state,
                    t,
                    panel_id,
                    child,
                    &format!("{key_path}-r{idx}"),
                ));
            }
            apply_style(r, t, style)
        }
        UiNodeSpec::Col {
            children,
            gap,
            align,
            justify,
            style,
        } => {
            let mut c = col().key(node_key(style, key_path, "col")).w_full();
            c = c.gap(t.space(gap.unwrap_or(SpacingToken::Sm)));
            c = apply_align(c, align.unwrap_or(AlignItems::Stretch));
            c = apply_justify(c, justify.unwrap_or(JustifyContent::Start));
            for (idx, child) in children.iter().enumerate() {
                c = c.child(render_node(
                    state,
                    t,
                    panel_id,
                    child,
                    &format!("{key_path}-c{idx}"),
                ));
            }
            apply_style(c, t, style)
        }
        UiNodeSpec::Card {
            title,
            subtitle,
            children,
            elevated,
            style,
        } => {
            let mut c = card(t, *elevated).key(node_key(style, key_path, "card"));
            if title.is_some() || subtitle.is_some() {
                let mut hdr = col().gap(2.0);
                if let Some(title_text) = title {
                    hdr = hdr.child(text(title_text.clone()).font(t.sm_bold()).color(t.text));
                }
                if let Some(sub_text) = subtitle {
                    hdr = hdr.child(
                        text(sub_text.clone())
                            .font(t.xs())
                            .color(t.text_muted)
                            .wrap(),
                    );
                }
                c = c.child(hdr);
            }
            for (idx, child) in children.iter().enumerate() {
                c = c.child(render_node(
                    state,
                    t,
                    panel_id,
                    child,
                    &format!("{key_path}-k{idx}"),
                ));
            }
            apply_style(c, t, style)
        }
        UiNodeSpec::Text {
            text: content,
            size,
            tone,
            weight,
            monospace,
            style,
            ..
        } => {
            let ts = t.text_style(
                size.unwrap_or(TextSizeToken::Sm),
                weight.unwrap_or(FontWeight::Regular),
                *monospace,
            );
            let col_val = t.tone_color(tone.unwrap_or(ToneToken::Default));
            let el_node = text(content.clone())
                .key(node_key(style, key_path, "text"))
                .font(ts)
                .color(col_val)
                .wrap();
            apply_style(el_node, t, style)
        }
        UiNodeSpec::Metric {
            label,
            value,
            unit,
            delta,
            tone,
            style,
            ..
        } => {
            let m = metric_tile(
                t,
                label.clone(),
                value.clone(),
                unit.as_deref(),
                delta.as_deref(),
                tone.unwrap_or(ToneToken::Accent),
            )
            .key(node_key(style, key_path, "metric"));
            apply_style(m, t, style)
        }
        UiNodeSpec::ProgressBar {
            label,
            value,
            max,
            tone,
            show_percentage,
            style,
            ..
        } => {
            let p = progress_bar(
                t,
                label.as_deref(),
                *value,
                *max,
                tone.unwrap_or(ToneToken::Accent),
                *show_percentage,
            )
            .key(node_key(style, key_path, "progress"));
            apply_style(p, t, style)
        }
        UiNodeSpec::Sparkline {
            label,
            points,
            min,
            max,
            tone,
            style,
            ..
        } => {
            let sp = sparkline(
                t,
                label.as_deref(),
                points,
                *min,
                *max,
                tone.unwrap_or(ToneToken::Accent),
                44.0,
            )
            .key(node_key(style, key_path, "spark"));
            apply_style(sp, t, style)
        }
        UiNodeSpec::Button {
            label,
            action_id,
            payload,
            variant,
            disabled,
            style,
        } => {
            let pid = panel_id.to_owned();
            let aid = action_id.clone();
            let pay: Option<Value> = payload.clone();
            let b = button_el(
                t,
                node_key(style, key_path, "btn"),
                label.clone(),
                *variant,
                *disabled,
                move |app: &mut SonicApp| {
                    app.dispatch_plugin_action(&pid, &aid, pay.clone());
                },
            );
            apply_style(b, t, style)
        }
        UiNodeSpec::Toggle {
            label,
            checked,
            action_id,
            disabled,
            style,
            ..
        } => {
            let pid = panel_id.to_owned();
            let aid = action_id.clone();
            let next_checked = !*checked;
            let tg = toggle_el(
                t,
                node_key(style, key_path, "toggle"),
                label.clone(),
                *checked,
                *disabled,
                move |app: &mut SonicApp| {
                    app.dispatch_plugin_action(
                        &pid,
                        &aid,
                        Some(json!({ "checked": next_checked })),
                    );
                },
            );
            apply_style(tg, t, style)
        }
        UiNodeSpec::Input {
            label,
            placeholder,
            value,
            action_id,
            multiline,
            style,
            ..
        } => {
            let input_key = format!("{panel_id}::{action_id}");
            let current_display = state
                .plugin_input_value(&input_key)
                .filter(|s| !s.is_empty())
                .unwrap_or(value.as_str())
                .to_owned();
            let ph = placeholder
                .clone()
                .unwrap_or_else(|| "Enter value...".to_owned());

            let pid = panel_id.to_owned();
            let aid = action_id.clone();
            let ik = input_key.clone();
            let mut box_col = col()
                .key(node_key(style, key_path, "input"))
                .w_full()
                .gap(4.0);
            if let Some(lbl) = label {
                box_col = box_col.child(text(lbl.clone()).font(t.xs()).color(t.text_muted));
            }

            let shown = if current_display.is_empty() {
                text(ph).font(t.sm()).color(t.text_muted.alpha(0.75))
            } else {
                text(current_display.clone()).font(t.sm()).color(t.text)
            };

            let field = row()
                .w_full()
                .min_h(if *multiline { 52.0 } else { 28.0 })
                .px(8.0)
                .py(5.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.code_bg)
                .border(1.0, t.border)
                .justify_between()
                .center_y()
                .hover(t.hover_bg)
                .on_press(move |app: &mut SonicApp| {
                    let next_val = app.cycle_plugin_input_preset(&ik);
                    app.dispatch_plugin_action(&pid, &aid, Some(json!({ "value": next_val })));
                })
                .child(shown.grow(1.0).truncate())
                .child(badge(t, "Apply", ToneToken::Accent));

            apply_style(box_col.child(field), t, style)
        }
        UiNodeSpec::Badge {
            label, tone, style, ..
        } => {
            let b = badge(t, label.clone(), *tone).key(node_key(style, key_path, "badge"));
            apply_style(b, t, style)
        }
        UiNodeSpec::CodeBlock {
            code,
            language,
            show_line_numbers,
            style,
            ..
        } => {
            let cb = code_block(t, code, language.as_deref(), *show_line_numbers)
                .key(node_key(style, key_path, "code"));
            apply_style(cb, t, style)
        }
        UiNodeSpec::Table {
            headers,
            rows,
            style,
            ..
        } => {
            let mut tbl = col()
                .key(node_key(style, key_path, "table"))
                .w_full()
                .radius(t.radius(RadiusToken::Md))
                .border(1.0, t.border)
                .fill(t.code_bg);

            if !headers.is_empty() {
                let mut hdr = row()
                    .w_full()
                    .px(8.0)
                    .py(5.0)
                    .gap(8.0)
                    .fill(t.surface_elevated)
                    .border_sides([0.0, 0.0, 1.0, 0.0], t.border);
                for h in headers {
                    hdr = hdr.child(
                        text(h.clone())
                            .font(t.xs_bold())
                            .color(t.text_muted)
                            .grow(1.0)
                            .truncate(),
                    );
                }
                tbl = tbl.child(hdr);
            }

            for (r_idx, r_cells) in rows.iter().enumerate() {
                let bg = if r_idx % 2 == 1 {
                    t.surface.alpha(0.55)
                } else {
                    t.code_bg
                };
                let mut row_el = row().w_full().px(8.0).py(4.0).gap(8.0).fill(bg);
                for cell in r_cells {
                    row_el = row_el.child(
                        text(cell.clone())
                            .font(t.mono_xs())
                            .color(t.text)
                            .grow(1.0)
                            .truncate(),
                    );
                }
                tbl = tbl.child(row_el);
            }
            apply_style(tbl, t, style)
        }
        UiNodeSpec::Divider { orientation, style } => {
            let d = match orientation {
                Orientation::Horizontal => divider(t),
                Orientation::Vertical => v_divider(t),
            }
            .key(node_key(style, key_path, "div"));
            apply_style(d, t, style)
        }
        UiNodeSpec::Scroll {
            max_height,
            orientation,
            children,
            style,
        } => {
            let mut sc = match orientation {
                Orientation::Vertical => col().scroll(ScrollSpec::default()).gap(6.0),
                Orientation::Horizontal => row().scroll_x().gap(6.0),
            }
            .key(node_key(style, key_path, "scroll"))
            .w_full()
            .min_h(0.0);
            if let Some(mh) = max_height {
                sc = sc.max_h(*mh);
            }
            for (idx, child) in children.iter().enumerate() {
                sc = sc.child(render_node(
                    state,
                    t,
                    panel_id,
                    child,
                    &format!("{key_path}-s{idx}"),
                ));
            }
            apply_style(sc, t, style)
        }
        UiNodeSpec::Spacer { size, flex } => {
            let mut sp = spacer().key(format!("{key_path}-spacer"));
            if let Some(px) = size {
                sp = sp.size(*px, *px);
            }
            if let Some(f) = flex {
                sp = sp.grow(*f);
            }
            sp
        }
    }
}

fn node_key(style: &StyleSpec, key_path: &str, suffix: &str) -> String {
    style
        .id
        .clone()
        .unwrap_or_else(|| format!("{key_path}-{suffix}"))
}

fn apply_align(el_node: El, align: AlignItems) -> El {
    match align {
        AlignItems::Stretch => el_node.items_stretch(),
        AlignItems::Start => el_node.items_start(),
        AlignItems::Center => el_node.items_center(),
        AlignItems::End => el_node.items_end(),
    }
}

fn apply_justify(el_node: El, justify: JustifyContent) -> El {
    match justify {
        JustifyContent::Start => el_node.justify_start(),
        JustifyContent::Center => el_node.justify_center(),
        JustifyContent::End => el_node.justify_end(),
        JustifyContent::SpaceBetween => el_node.justify_between(),
        JustifyContent::SpaceAround => el_node.justify_around(),
    }
}

fn apply_style(mut node: El, t: &ResolvedTheme, style: &StyleSpec) -> El {
    if let Some(pad) = style.padding {
        node = node.padding(t.space(pad));
    }
    if let Some(rad) = style.radius {
        node = node.radius(t.radius(rad));
    }
    if let Some(bg) = style.bg {
        node = node.fill(t.surface_color(bg));
    }
    if let Some(border) = style.border {
        node = node.border(1.0, t.tone_color(border).alpha(0.55));
    }
    if let Some(w) = style.width {
        node = node.w(w);
    }
    if let Some(h) = style.height {
        node = node.h(h);
    }
    if let Some(flex) = style.flex {
        node = node.grow(flex);
    }
    node
}
