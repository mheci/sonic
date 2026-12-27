//! Semantic visual tokens and studio UI primitives driven 100% by `sonic_ext::ThemeSheet`
//! and `sonic_ext::LayoutConfig`.

use rune::{Align, Color, El, Family, TextStyle, col, el, row, text};
use sonic_ext::{
    ButtonVariant, FontWeight, LayoutConfig, RadiusToken, SpacingToken, SurfaceToken,
    TextSizeToken, ThemeSheet, ThemeVariant, ToneToken, parse_hex_rgba,
};

/// Live resolved color, typography, spacing, and corner-radius palette derived from `ThemeSheet`.
#[derive(Clone, Debug)]
pub struct ResolvedTheme {
    pub id: String,
    pub name: String,
    pub variant: ThemeVariant,
    pub bg: Color,
    pub surface: Color,
    pub surface_elevated: Color,
    pub border: Color,
    pub text: Color,
    pub text_muted: Color,
    pub accent: Color,
    pub accent_secondary: Color,
    pub success: Color,
    pub warning: Color,
    pub danger: Color,
    pub code_bg: Color,
    pub diff_add: Color,
    pub diff_del: Color,
    pub accent_subtle: Color,
    pub accent_secondary_subtle: Color,
    pub success_subtle: Color,
    pub warning_subtle: Color,
    pub danger_subtle: Color,
    pub hover_bg: Color,
    pub press_bg: Color,
    pub on_accent: Color,
    pub shadow_color: Color,
    pub font_scale: f32,
    pub density: f32,
    pub sheet: ThemeSheet,
}

impl ResolvedTheme {
    #[must_use]
    pub fn from_sheet(sheet: &ThemeSheet, layout: &LayoutConfig) -> Self {
        let p = &sheet.palette;
        let bg = parse_color(&p.bg, Color::srgb(0x0B0D12));
        let surface = parse_color(&p.surface, Color::srgb(0x121620));
        let surface_elevated = parse_color(&p.surface_elevated, Color::srgb(0x1A2030));
        let border = parse_color(&p.border, Color::srgb(0x263046));
        let text_col = parse_color(&p.text, Color::srgb(0xE8ECF4));
        let text_muted = parse_color(&p.text_muted, Color::srgb(0x8B95A8));
        let accent = parse_color(&p.accent, Color::srgb(0x38BDF8));
        let accent_secondary = parse_color(&p.accent_secondary, Color::srgb(0x818CF8));
        let success = parse_color(&p.success, Color::srgb(0x34D399));
        let warning = parse_color(&p.warning, Color::srgb(0xFBBF24));
        let danger = parse_color(&p.danger, Color::srgb(0xF87171));
        let code_bg = parse_color(&p.code_bg, Color::srgb(0x0E121B));
        let diff_add = parse_color(&p.diff_add, Color::srgb(0x133629));
        let diff_del = parse_color(&p.diff_del, Color::srgb(0x3B1820));

        let is_light = matches!(sheet.variant, ThemeVariant::Light);
        let tint_alpha = if is_light { 0.13 } else { 0.16 };
        let on_accent = if accent.luminance() > 0.36 {
            Color::srgb(0x090C12)
        } else {
            Color::WHITE
        };

        Self {
            id: sheet.id.clone(),
            name: sheet.name.clone(),
            variant: sheet.variant,
            bg,
            surface,
            surface_elevated,
            border,
            text: text_col,
            text_muted,
            accent,
            accent_secondary,
            success,
            warning,
            danger,
            code_bg,
            diff_add,
            diff_del,
            accent_subtle: accent.alpha(tint_alpha),
            accent_secondary_subtle: accent_secondary.alpha(tint_alpha),
            success_subtle: success.alpha(tint_alpha),
            warning_subtle: warning.alpha(tint_alpha),
            danger_subtle: danger.alpha(tint_alpha),
            hover_bg: if is_light {
                Color::BLACK.alpha(0.05)
            } else {
                Color::WHITE.alpha(0.06)
            },
            press_bg: if is_light {
                Color::BLACK.alpha(0.09)
            } else {
                Color::WHITE.alpha(0.11)
            },
            on_accent,
            shadow_color: Color::BLACK.alpha(if is_light { 0.10 } else { 0.36 }),
            font_scale: layout.font_scale.clamp(0.75, 1.8),
            density: layout.density.spacing_multiplier(),
            sheet: sheet.clone(),
        }
    }

    #[must_use]
    pub fn space(&self, tok: SpacingToken) -> f32 {
        let s = &self.sheet.spacing;
        let raw = match tok {
            SpacingToken::None => 0.0,
            SpacingToken::Xxs => s.xxs,
            SpacingToken::Xs => s.xs,
            SpacingToken::Sm => s.sm,
            SpacingToken::Md => s.md,
            SpacingToken::Lg => s.lg,
            SpacingToken::Xl => s.xl,
            SpacingToken::Xxl => s.xxl,
        };
        (raw * self.density).round()
    }

    #[must_use]
    pub fn radius(&self, tok: RadiusToken) -> f32 {
        let r = &self.sheet.radii;
        match tok {
            RadiusToken::None => r.none,
            RadiusToken::Sm => r.sm,
            RadiusToken::Md => r.md,
            RadiusToken::Lg => r.lg,
            RadiusToken::Xl => r.xl,
            RadiusToken::Pill => r.pill,
        }
    }

    #[must_use]
    pub fn surface_color(&self, tok: SurfaceToken) -> Color {
        match tok {
            SurfaceToken::Transparent => Color::TRANSPARENT,
            SurfaceToken::Bg => self.bg,
            SurfaceToken::Surface => self.surface,
            SurfaceToken::SurfaceElevated => self.surface_elevated,
            SurfaceToken::CodeBg => self.code_bg,
            SurfaceToken::AccentSubtle => self.accent_subtle,
            SurfaceToken::DangerSubtle => self.danger_subtle,
        }
    }

    #[must_use]
    pub fn tone_color(&self, tok: ToneToken) -> Color {
        match tok {
            ToneToken::Default => self.text,
            ToneToken::Muted => self.text_muted,
            ToneToken::Accent => self.accent,
            ToneToken::AccentSecondary => self.accent_secondary,
            ToneToken::Success => self.success,
            ToneToken::Warning => self.warning,
            ToneToken::Danger => self.danger,
        }
    }

    #[must_use]
    pub fn tone_subtle(&self, tok: ToneToken) -> Color {
        match tok {
            ToneToken::Default => self.surface_elevated,
            ToneToken::Muted => self.surface_elevated,
            ToneToken::Accent => self.accent_subtle,
            ToneToken::AccentSecondary => self.accent_secondary_subtle,
            ToneToken::Success => self.success_subtle,
            ToneToken::Warning => self.warning_subtle,
            ToneToken::Danger => self.danger_subtle,
        }
    }

    #[must_use]
    pub fn text_style(&self, size: TextSizeToken, weight: FontWeight, mono: bool) -> TextStyle {
        let t = &self.sheet.typography;
        let base_pt = match size {
            TextSizeToken::Xs => t.xs,
            TextSizeToken::Sm => t.sm,
            TextSizeToken::Base => t.base,
            TextSizeToken::Md => t.md,
            TextSizeToken::Lg => t.lg,
            TextSizeToken::Xl => t.xl,
            TextSizeToken::Xxl => t.xxl,
            TextSizeToken::Display => t.display,
        };
        let w = match weight {
            FontWeight::Regular => 400.0,
            FontWeight::Medium => 500.0,
            FontWeight::Semibold => 600.0,
            FontWeight::Bold => 700.0,
        };
        let pt = (base_pt * self.font_scale).clamp(9.0, 48.0);
        let lh = pt
            * if mono {
                t.mono_line_height
            } else {
                t.line_height
            };
        let family = if mono {
            Family::SystemMono
        } else {
            Family::Sans
        };
        TextStyle::new(pt, w).family(family).lh(lh)
    }

    #[must_use]
    pub fn xs(&self) -> TextStyle {
        self.text_style(TextSizeToken::Xs, FontWeight::Regular, false)
    }

    #[must_use]
    pub fn xs_bold(&self) -> TextStyle {
        self.text_style(TextSizeToken::Xs, FontWeight::Semibold, false)
    }

    #[must_use]
    pub fn sm(&self) -> TextStyle {
        self.text_style(TextSizeToken::Sm, FontWeight::Regular, false)
    }

    #[must_use]
    pub fn sm_medium(&self) -> TextStyle {
        self.text_style(TextSizeToken::Sm, FontWeight::Medium, false)
    }

    #[must_use]
    pub fn sm_bold(&self) -> TextStyle {
        self.text_style(TextSizeToken::Sm, FontWeight::Semibold, false)
    }

    #[must_use]
    pub fn body(&self) -> TextStyle {
        self.text_style(TextSizeToken::Base, FontWeight::Regular, false)
    }

    #[must_use]
    pub fn body_bold(&self) -> TextStyle {
        self.text_style(TextSizeToken::Base, FontWeight::Semibold, false)
    }

    #[must_use]
    pub fn heading(&self) -> TextStyle {
        self.text_style(TextSizeToken::Lg, FontWeight::Bold, false)
    }

    #[must_use]
    pub fn title(&self) -> TextStyle {
        self.text_style(TextSizeToken::Xl, FontWeight::Bold, false)
    }

    #[must_use]
    pub fn mono_xs(&self) -> TextStyle {
        self.text_style(TextSizeToken::Xs, FontWeight::Regular, true)
    }

    #[must_use]
    pub fn mono_sm(&self) -> TextStyle {
        self.text_style(TextSizeToken::Sm, FontWeight::Regular, true)
    }

    #[must_use]
    pub fn mono_sm_bold(&self) -> TextStyle {
        self.text_style(TextSizeToken::Sm, FontWeight::Semibold, true)
    }

    #[must_use]
    pub fn mono_lg(&self) -> TextStyle {
        self.text_style(TextSizeToken::Lg, FontWeight::Bold, true)
    }
}

/// Converts a `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` hex string into a linear `rune::Color`.
#[must_use]
pub fn parse_color(hex_str: &str, fallback: Color) -> Color {
    match parse_hex_rgba(hex_str) {
        Ok([r, g, b, a]) => Color::srgba_u8(r, g, b, a),
        Err(_) => fallback,
    }
}

// ---- Reusable Studio UI Primitives ----

#[must_use]
pub fn badge(t: &ResolvedTheme, label: impl Into<String>, tone: ToneToken) -> El {
    let fg = t.tone_color(tone);
    let bg = t.tone_subtle(tone);
    let border = fg.alpha(0.32);
    row()
        .w_fit()
        .px(7.0)
        .py(2.0)
        .radius(t.radius(RadiusToken::Pill))
        .fill(bg)
        .border(1.0, border)
        .center_y()
        .child(text(label.into()).font(t.xs_bold()).color(fg).nowrap())
}

#[must_use]
pub fn section_header(
    t: &ResolvedTheme,
    title_str: impl Into<String>,
    subtitle: Option<String>,
) -> El {
    let mut header = col()
        .gap(2.0)
        .child(text(title_str.into()).font(t.heading()).color(t.text));
    if let Some(sub) = subtitle {
        header = header.child(text(sub).font(t.sm()).color(t.text_muted).wrap());
    }
    header
}

#[must_use]
pub fn card(t: &ResolvedTheme, elevated: bool) -> El {
    let fill = if elevated {
        t.surface_elevated
    } else {
        t.surface
    };
    col()
        .w_full()
        .padding(t.space(SpacingToken::Md))
        .gap(t.space(SpacingToken::Sm))
        .radius(t.radius(RadiusToken::Lg))
        .fill(fill)
        .border(1.0, t.border)
}

#[must_use]
pub fn titled_card(
    t: &ResolvedTheme,
    title_str: impl Into<String>,
    subtitle: Option<String>,
    elevated: bool,
) -> El {
    let mut c = card(t, elevated);
    let mut head = col()
        .gap(1.0)
        .child(text(title_str.into()).font(t.body_bold()).color(t.text));
    if let Some(sub) = subtitle {
        head = head.child(text(sub).font(t.xs()).color(t.text_muted).wrap());
    }
    c = c.child(head);
    c
}

#[must_use]
pub fn button_el<S: 'static>(
    t: &ResolvedTheme,
    key: impl Into<String>,
    label_str: impl Into<String>,
    variant: ButtonVariant,
    disabled: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let label_owned = label_str.into();
    let (bg, fg, border_col, hover_col) = match variant {
        ButtonVariant::Primary => (t.accent, t.on_accent, t.accent, t.accent.brightness(1.08)),
        ButtonVariant::Secondary => (t.surface_elevated, t.text, t.border, t.hover_bg),
        ButtonVariant::Ghost => (
            Color::TRANSPARENT,
            t.text_muted,
            t.border.alpha(0.55),
            t.hover_bg,
        ),
        ButtonVariant::Danger => (
            t.danger_subtle,
            t.danger,
            t.danger.alpha(0.45),
            t.danger.alpha(0.26),
        ),
    };

    let mut btn = row()
        .key(key.into())
        .role("button")
        .label(label_owned.clone())
        .focusable(!disabled)
        .disabled(disabled)
        .w_fit()
        .px(10.0)
        .py(5.0)
        .radius(t.radius(RadiusToken::Md))
        .fill(bg)
        .border(1.0, border_col)
        .center()
        .hover(hover_col)
        .press(t.press_bg)
        .opacity(if disabled { 0.45 } else { 1.0 })
        .child(text(label_owned).font(t.sm_bold()).color(fg).nowrap());
    if !disabled {
        btn = btn.on_press(on_press);
    }
    btn
}

#[must_use]
pub fn toggle_el<S: 'static>(
    t: &ResolvedTheme,
    key: impl Into<String>,
    label_str: impl Into<String>,
    checked: bool,
    disabled: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let label_owned = label_str.into();
    let track_fill = if checked {
        t.accent
    } else {
        t.surface_elevated
    };
    let knob =
        el().size(12.0, 12.0)
            .radius(6.0)
            .fill(if checked { t.on_accent } else { t.text_muted });
    let track = row()
        .w(30.0)
        .h(16.0)
        .px(2.0)
        .radius(8.0)
        .fill(track_fill)
        .border(1.0, if checked { t.accent } else { t.border })
        .center_y()
        .justify_start()
        .child(if checked {
            row().w_full().justify_end().child(knob)
        } else {
            knob
        });

    let mut item = row()
        .key(key.into())
        .role("switch")
        .label(label_owned.clone())
        .checked(checked)
        .focusable(!disabled)
        .disabled(disabled)
        .gap(8.0)
        .center_y()
        .opacity(if disabled { 0.5 } else { 1.0 })
        .child(track)
        .child(text(label_owned).font(t.sm()).color(t.text).wrap());
    if !disabled {
        item = item.on_press(on_press);
    }
    item
}

#[must_use]
pub fn metric_tile(
    t: &ResolvedTheme,
    label_str: impl Into<String>,
    value_str: impl Into<String>,
    unit: Option<&str>,
    delta: Option<&str>,
    tone: ToneToken,
) -> El {
    let value_color = t.tone_color(tone);
    let mut val_row = row().gap(3.0).items_baseline().child(
        text(value_str.into())
            .font(t.mono_sm_bold())
            .color(value_color)
            .nowrap(),
    );
    if let Some(u) = unit {
        val_row = val_row.child(text(u.to_owned()).font(t.xs()).color(t.text_muted).nowrap());
    }
    let mut tile = col()
        .grow(1.0)
        .min_w(72.0)
        .padding(8.0)
        .gap(3.0)
        .radius(t.radius(RadiusToken::Md))
        .fill(t.surface_elevated)
        .border(1.0, t.border)
        .child(
            text(label_str.into())
                .font(t.xs())
                .color(t.text_muted)
                .truncate(),
        )
        .child(val_row);
    if let Some(d) = delta {
        tile = tile.child(text(d.to_owned()).font(t.xs()).color(t.text_muted).nowrap());
    }
    tile
}

#[must_use]
pub fn progress_bar(
    t: &ResolvedTheme,
    label_opt: Option<&str>,
    value: f64,
    max: f64,
    tone: ToneToken,
    show_pct: bool,
) -> El {
    let pct = if max > 0.0 && value.is_finite() && max.is_finite() {
        (value / max).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let bar_color = t.tone_color(tone);
    let mut wrap = col().w_full().gap(4.0);
    if label_opt.is_some() || show_pct {
        let mut head = row().w_full().justify_between().center_y();
        if let Some(l) = label_opt {
            head = head.child(
                text(l.to_owned())
                    .font(t.xs())
                    .color(t.text_muted)
                    .truncate(),
            );
        }
        if show_pct {
            head = head.child(
                text(format!("{:.0}%", pct * 100.0))
                    .font(t.mono_xs())
                    .color(bar_color)
                    .nowrap(),
            );
        }
        wrap = wrap.child(head);
    }
    let fill_bar = el()
        .w_frac(pct.max(0.01))
        .h_full()
        .radius(t.radius(RadiusToken::Pill))
        .fill(bar_color);
    let track = row()
        .w_full()
        .h(7.0)
        .radius(t.radius(RadiusToken::Pill))
        .fill(t.code_bg)
        .border(1.0, t.border.alpha(0.6))
        .child(fill_bar);
    wrap.child(track)
}

#[must_use]
pub fn sparkline(
    t: &ResolvedTheme,
    label_opt: Option<&str>,
    points: &[f64],
    min_override: Option<f64>,
    max_override: Option<f64>,
    tone: ToneToken,
    height_px: f32,
) -> El {
    let bar_color = t.tone_color(tone);
    let mut wrap = col().w_full().gap(4.0);
    if let Some(l) = label_opt {
        let latest = points
            .last()
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "—".to_owned());
        wrap = wrap.child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text(l.to_owned())
                        .font(t.xs())
                        .color(t.text_muted)
                        .truncate(),
                )
                .child(text(latest).font(t.mono_xs()).color(bar_color).nowrap()),
        );
    }

    let sample: &[f64] = if points.is_empty() {
        &[0.15, 0.25, 0.2, 0.3, 0.28, 0.35]
    } else {
        points
    };
    let min_v = min_override.unwrap_or_else(|| {
        sample
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .min(0.0)
    });
    let max_v = max_override.unwrap_or_else(|| {
        sample
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .max(min_v + 1e-3)
    });
    let span = (max_v - min_v).max(1e-6);

    let mut bars = row()
        .w_full()
        .h(height_px)
        .px(4.0)
        .py(4.0)
        .gap(2.0)
        .items_end()
        .radius(t.radius(RadiusToken::Sm))
        .fill(t.code_bg)
        .border(1.0, t.border.alpha(0.7));

    let usable_h = (height_px - 8.0).max(8.0);
    for (idx, val) in sample.iter().enumerate() {
        let norm = ((*val - min_v) / span).clamp(0.08, 1.0) as f32;
        let is_last = idx + 1 == sample.len();
        bars = bars.child(
            el().grow(1.0)
                .h((usable_h * norm).max(3.0))
                .radius(2.0)
                .fill(if is_last {
                    bar_color
                } else {
                    bar_color.alpha(0.68)
                }),
        );
    }

    wrap.child(bars)
}

#[must_use]
pub fn divider(t: &ResolvedTheme) -> El {
    el().w_full().h(1.0).fill(t.border.alpha(0.75))
}

#[must_use]
pub fn v_divider(t: &ResolvedTheme) -> El {
    el().w(1.0).h_full().fill(t.border.alpha(0.75))
}

#[must_use]
pub fn code_block(
    t: &ResolvedTheme,
    code_str: &str,
    language: Option<&str>,
    show_line_numbers: bool,
) -> El {
    let mut box_col = col()
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(t.radius(RadiusToken::Md))
        .fill(t.code_bg)
        .border(1.0, t.border);

    if let Some(lang) = language
        && !lang.is_empty()
    {
        box_col = box_col.child(row().w_full().justify_between().child(badge(
            t,
            lang.to_uppercase(),
            ToneToken::Muted,
        )));
    }

    if show_line_numbers {
        let mut lines_col = col().w_full().gap(1.0);
        for (i, line) in code_str.lines().enumerate() {
            lines_col = lines_col.child(
                row()
                    .w_full()
                    .gap(10.0)
                    .child(
                        text(format!("{:>3}", i + 1))
                            .font(t.mono_xs())
                            .color(t.text_muted.alpha(0.7))
                            .w(24.0)
                            .align(Align::End)
                            .nowrap(),
                    )
                    .child(
                        text(line.to_owned())
                            .font(t.mono_xs())
                            .color(t.text)
                            .grow(1.0)
                            .wrap(),
                    ),
            );
        }
        box_col = box_col.child(lines_col);
    } else {
        box_col = box_col.child(
            text(code_str.to_owned())
                .font(t.mono_xs())
                .color(t.text)
                .wrap(),
        );
    }
    box_col
}

#[must_use]
pub fn kv_row(t: &ResolvedTheme, label_str: &str, value_str: &str, tone: ToneToken) -> El {
    row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(8.0)
        .child(text(label_str.to_owned()).font(t.xs()).color(t.text_muted))
        .child(
            text(value_str.to_owned())
                .font(t.mono_xs())
                .color(t.tone_color(tone))
                .nowrap(),
        )
}
