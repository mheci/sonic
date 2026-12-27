//! Sonic brand tokens & `opencode-desktop` aesthetic palette, typography, RTL localization,
//! and minimalist high-craft Rune UI primitives.
//!
//! Combines `opencode-desktop`'s layered obsidian workstation surfaces (`#0E0E10`, `#131316`,
//! `#18181C`, `#26262C`, `#1F1F25`) with Sonic's restrained electric-cyan brand tokens
//! (`#00D4FF`, `#0B0F17`, `#0A1628`) plus derived Light and High-Contrast variants.

use std::path::Path;

use rune::{Align, Color, El, Family, TextStyle, col, el, row, text};
use serde::{Deserialize, Serialize};
use sonic_ext::parse_hex_rgba;

/// Sonic canonical brand hex constants (synced with `design/tokens.json`).
pub const SONIC_BRAND_CHARCOAL: &str = "#0B0F17";
pub const SONIC_BRAND_DEEP_BLUE: &str = "#0A1628";
pub const SONIC_BRAND_ELECTRIC_CYAN: &str = "#00D4FF";

/// `opencode-desktop` obsidian workstation surface constants.
pub const OPENCODE_CANVAS: &str = "#0E0E10";
pub const OPENCODE_SIDEBAR: &str = "#131316";
pub const OPENCODE_CARD: &str = "#18181C";
pub const OPENCODE_HAIRLINE: &str = "#26262C";
pub const OPENCODE_HOVER: &str = "#1F1F25";
pub const OPENCODE_TEXT: &str = "#ECECEF";
pub const OPENCODE_MUTED: &str = "#8E8E98";

/// Built-in visual theme modes for `sonic-desktop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThemeMode {
    /// Default: `opencode-desktop` layered obsidian + restrained Sonic electric cyan.
    OpenCodeObsidian,
    /// Daylight workstation light theme derived with WCAG AA contrast.
    Light,
    /// Pure black high-contrast theme with 2px focus hairlines.
    HighContrast,
}

impl ThemeMode {
    pub const ALL: [Self; 3] = [Self::OpenCodeObsidian, Self::Light, Self::HighContrast];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::OpenCodeObsidian => "opencode-obsidian",
            Self::Light => "sonic-light",
            Self::HighContrast => "sonic-high-contrast",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenCodeObsidian => "Obsidian",
            Self::Light => "Light",
            Self::HighContrast => "High Contrast",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::OpenCodeObsidian => Self::Light,
            Self::Light => Self::HighContrast,
            Self::HighContrast => Self::OpenCodeObsidian,
        }
    }
}

/// Supported UI locales including Arabic RTL layout mirroring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Locale {
    En,
    Ar,
}

impl Locale {
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "EN",
            Self::Ar => "AR",
        }
    }

    #[must_use]
    pub const fn is_rtl(self) -> bool {
        matches!(self, Self::Ar)
    }

    #[must_use]
    pub const fn toggle(self) -> Self {
        match self {
            Self::En => Self::Ar,
            Self::Ar => Self::En,
        }
    }

    #[must_use]
    pub const fn label_new_session(self) -> &'static str {
        match self {
            Self::En => "New session",
            Self::Ar => "جلسة جديدة",
        }
    }

    #[must_use]
    pub const fn label_search_hint(self) -> &'static str {
        match self {
            Self::En => "Search sessions",
            Self::Ar => "بحث في الجلسات",
        }
    }

    #[must_use]
    pub const fn label_settled(self) -> &'static str {
        match self {
            Self::En => "Settled",
            Self::Ar => "مؤرشفة",
        }
    }

    #[must_use]
    pub const fn label_local_only(self) -> &'static str {
        match self {
            Self::En => "Local · 127.0.0.1",
            Self::Ar => "محلي · 127.0.0.1",
        }
    }

    #[must_use]
    pub const fn label_composer_placeholder(self) -> &'static str {
        match self {
            Self::En => "Ask anything, / for commands, @ for context...",
            Self::Ar => "اطلب أي شيء، / للأوامر، @ للسياق...",
        }
    }

    #[must_use]
    pub const fn label_speed_mode(self) -> &'static str {
        match self {
            Self::En => "Speed",
            Self::Ar => "سرعة",
        }
    }
}

/// Semantic tone used across badges, dots, meters, and alerts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Neutral,
    Accent,
    Success,
    Warning,
    Danger,
    Info,
}

/// Serializable hex palette snapshot (verifiable in tests and `--headless-check`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HexPalette {
    pub canvas: String,
    pub sidebar: String,
    pub card: String,
    pub hover: String,
    pub hairline: String,
    pub text: String,
    pub text_muted: String,
    pub accent: String,
    pub deep_blue: String,
    pub brand_charcoal: String,
    pub success: String,
    pub warning: String,
    pub danger: String,
    pub info: String,
    pub code_bg: String,
    pub diff_add_bg: String,
    pub diff_del_bg: String,
}

/// Resolved linear-sRGB theme tokens used by all Rune views.
#[derive(Debug, Clone)]
pub struct SonicTokens {
    pub mode: ThemeMode,
    pub hex: HexPalette,
    pub frame: Color,
    pub panel: Color,
    pub composer_bg: Color,
    pub border_subtle: Color,
    pub watermark: Color,
    pub send_bg: Color,
    pub send_fg: Color,
    pub canvas: Color,
    pub sidebar: Color,
    pub card: Color,
    pub hover: Color,
    pub press: Color,
    pub hairline: Color,
    pub hairline_width: f32,
    pub text: Color,
    pub text_muted: Color,
    pub accent: Color,
    pub accent_subtle: Color,
    pub on_accent: Color,
    pub deep_blue: Color,
    pub brand_charcoal: Color,
    pub success: Color,
    pub success_subtle: Color,
    pub warning: Color,
    pub warning_subtle: Color,
    pub danger: Color,
    pub danger_subtle: Color,
    pub info: Color,
    pub info_subtle: Color,
    pub code_bg: Color,
    pub diff_add_bg: Color,
    pub diff_del_bg: Color,
    pub font_scale: f32,
    pub radius_sm: f32,
    pub radius_md: f32,
    pub radius_lg: f32,
    pub radius_pill: f32,
}

impl SonicTokens {
    #[must_use]
    pub fn for_mode(mode: ThemeMode) -> Self {
        let hex = match mode {
            ThemeMode::OpenCodeObsidian => HexPalette {
                canvas: OPENCODE_CANVAS.to_owned(),
                sidebar: OPENCODE_SIDEBAR.to_owned(),
                card: OPENCODE_CARD.to_owned(),
                hover: OPENCODE_HOVER.to_owned(),
                hairline: OPENCODE_HAIRLINE.to_owned(),
                text: OPENCODE_TEXT.to_owned(),
                text_muted: OPENCODE_MUTED.to_owned(),
                accent: SONIC_BRAND_ELECTRIC_CYAN.to_owned(),
                deep_blue: SONIC_BRAND_DEEP_BLUE.to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#34D399".to_owned(),
                warning: "#F59E0B".to_owned(),
                danger: "#F87171".to_owned(),
                info: "#60A5FA".to_owned(),
                code_bg: "#111114".to_owned(),
                diff_add_bg: "#10281F".to_owned(),
                diff_del_bg: "#2D1519".to_owned(),
            },
            ThemeMode::Light => HexPalette {
                canvas: "#F7F8FA".to_owned(),
                sidebar: "#EFEFF3".to_owned(),
                card: "#FFFFFF".to_owned(),
                hover: "#E6E8EE".to_owned(),
                hairline: "#D7DBE4".to_owned(),
                text: "#12141A".to_owned(),
                text_muted: "#5C6270".to_owned(),
                accent: "#0078A8".to_owned(),
                deep_blue: "#E6F4FA".to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#0F8A5F".to_owned(),
                warning: "#B45309".to_owned(),
                danger: "#C81E1E".to_owned(),
                info: "#1D4ED8".to_owned(),
                code_bg: "#F1F3F7".to_owned(),
                diff_add_bg: "#E6F6EE".to_owned(),
                diff_del_bg: "#FDECEC".to_owned(),
            },
            ThemeMode::HighContrast => HexPalette {
                canvas: "#000000".to_owned(),
                sidebar: "#05070B".to_owned(),
                card: "#0B0F17".to_owned(),
                hover: "#141C2B".to_owned(),
                hairline: "#66E6FF".to_owned(),
                text: "#FFFFFF".to_owned(),
                text_muted: "#D4D8E2".to_owned(),
                accent: "#00E5FF".to_owned(),
                deep_blue: SONIC_BRAND_DEEP_BLUE.to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#4ADE80".to_owned(),
                warning: "#FACC15".to_owned(),
                danger: "#FF6B6B".to_owned(),
                info: "#7DD3FC".to_owned(),
                code_bg: "#04060A".to_owned(),
                diff_add_bg: "#083320".to_owned(),
                diff_del_bg: "#420B12".to_owned(),
            },
        };
        Self::from_hex(mode, hex)
    }

    #[must_use]
    pub fn from_hex(mode: ThemeMode, hex: HexPalette) -> Self {
        let canvas = parse_color(&hex.canvas, Color::srgb(0x0E0E10));
        let sidebar = parse_color(&hex.sidebar, Color::srgb(0x131316));
        let card = parse_color(&hex.card, Color::srgb(0x18181C));
        let hover = parse_color(&hex.hover, Color::srgb(0x1F1F25));
        let hairline = parse_color(&hex.hairline, Color::srgb(0x26262C));
        let text_col = parse_color(&hex.text, Color::srgb(0xECECEF));
        let text_muted = parse_color(&hex.text_muted, Color::srgb(0x8E8E98));
        let accent = parse_color(&hex.accent, Color::srgb(0x00D4FF));
        let deep_blue = parse_color(&hex.deep_blue, Color::srgb(0x0A1628));
        let brand_charcoal = parse_color(&hex.brand_charcoal, Color::srgb(0x0B0F17));
        let success = parse_color(&hex.success, Color::srgb(0x34D399));
        let warning = parse_color(&hex.warning, Color::srgb(0xF59E0B));
        let danger = parse_color(&hex.danger, Color::srgb(0xF87171));
        let info = parse_color(&hex.info, Color::srgb(0x60A5FA));
        let code_bg = parse_color(&hex.code_bg, Color::srgb(0x111114));
        let diff_add_bg = parse_color(&hex.diff_add_bg, Color::srgb(0x10281F));
        let diff_del_bg = parse_color(&hex.diff_del_bg, Color::srgb(0x2D1519));

        let is_light = matches!(mode, ThemeMode::Light);
        let is_hc = matches!(mode, ThemeMode::HighContrast);
        let frame = if is_light {
            Color::srgb(0xEBEDF2)
        } else if is_hc {
            Color::srgb(0x000000)
        } else {
            Color::srgb(0x090A0D)
        };
        let panel = if is_light {
            Color::srgb(0xFFFFFF)
        } else if is_hc {
            Color::srgb(0x05070B)
        } else {
            Color::srgb(0x111317)
        };
        let composer_bg = if is_light {
            Color::srgb(0xF5F6FA)
        } else if is_hc {
            Color::srgb(0x0B0F17)
        } else {
            Color::srgb(0x181B21)
        };
        let border_subtle = if is_light {
            Color::srgb(0xDFE3EC)
        } else if is_hc {
            hairline
        } else {
            Color::srgb(0x1F222A)
        };
        let watermark = if is_light {
            Color::srgb(0xE1E4EC)
        } else if is_hc {
            Color::srgb(0x2B3342)
        } else {
            Color::srgb(0x22252D)
        };
        let send_bg = if is_light {
            Color::srgb(0x1F2430)
        } else if is_hc {
            accent
        } else {
            Color::srgb(0x8E939E)
        };
        let send_fg = if is_light {
            Color::WHITE
        } else {
            Color::srgb(0x111317)
        };
        let tint_alpha = if is_light { 0.12 } else { 0.14 };
        let on_accent = if accent.luminance() > 0.36 {
            Color::srgb(0x0B0F17)
        } else {
            Color::WHITE
        };

        Self {
            mode,
            hex,
            frame,
            panel,
            composer_bg,
            border_subtle,
            watermark,
            send_bg,
            send_fg,
            canvas,
            sidebar,
            card,
            hover,
            press: if is_light {
                Color::BLACK.alpha(0.08)
            } else {
                Color::WHITE.alpha(0.08)
            },
            hairline,
            hairline_width: if matches!(mode, ThemeMode::HighContrast) {
                1.5
            } else {
                1.0
            },
            text: text_col,
            text_muted,
            accent,
            accent_subtle: accent.alpha(tint_alpha),
            on_accent,
            deep_blue,
            brand_charcoal,
            success,
            success_subtle: success.alpha(tint_alpha),
            warning,
            warning_subtle: warning.alpha(tint_alpha),
            danger,
            danger_subtle: danger.alpha(tint_alpha),
            info,
            info_subtle: info.alpha(tint_alpha),
            code_bg,
            diff_add_bg,
            diff_del_bg,
            font_scale: 1.0,
            radius_sm: 4.0,
            radius_md: 6.0,
            radius_lg: 8.0,
            radius_pill: 999.0,
        }
    }

    /// Overlays accent / brand tokens from `design/tokens.json` when present on disk.
    pub fn apply_design_tokens_file(&mut self, path: &Path) -> bool {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return false;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return false;
        };
        if let Some(cyan) = val
            .pointer("/brand/accent")
            .or_else(|| val.pointer("/color/brand/electricCyan"))
            .and_then(serde_json::Value::as_str)
            && matches!(self.mode, ThemeMode::OpenCodeObsidian)
            && let Ok([r, g, b, a]) = parse_hex_rgba(cyan)
        {
            self.hex.accent = cyan.to_owned();
            self.accent = Color::srgba_u8(r, g, b, a);
            self.accent_subtle = self.accent.alpha(0.14);
        }
        true
    }

    #[must_use]
    pub fn tone_fg(&self, tone: Tone) -> Color {
        match tone {
            Tone::Neutral => self.text_muted,
            Tone::Accent => self.accent,
            Tone::Success => self.success,
            Tone::Warning => self.warning,
            Tone::Danger => self.danger,
            Tone::Info => self.info,
        }
    }

    #[must_use]
    pub fn tone_bg(&self, tone: Tone) -> Color {
        match tone {
            Tone::Neutral => self.hover,
            Tone::Accent => self.accent_subtle,
            Tone::Success => self.success_subtle,
            Tone::Warning => self.warning_subtle,
            Tone::Danger => self.danger_subtle,
            Tone::Info => self.info_subtle,
        }
    }

    // ---- Typography ramp (Inter/Sans + SystemMono) ----

    #[must_use]
    pub fn text_xs(&self) -> TextStyle {
        TextStyle::new(11.0 * self.font_scale, 400.0)
            .family(Family::Sans)
            .lh(15.0 * self.font_scale)
    }

    #[must_use]
    pub fn text_xs_bold(&self) -> TextStyle {
        TextStyle::new(11.0 * self.font_scale, 600.0)
            .family(Family::Sans)
            .lh(15.0 * self.font_scale)
    }

    #[must_use]
    pub fn text_sm(&self) -> TextStyle {
        TextStyle::new(12.5 * self.font_scale, 400.0)
            .family(Family::Sans)
            .lh(17.5 * self.font_scale)
    }

    #[must_use]
    pub fn text_sm_bold(&self) -> TextStyle {
        TextStyle::new(12.5 * self.font_scale, 600.0)
            .family(Family::Sans)
            .lh(17.5 * self.font_scale)
    }

    #[must_use]
    pub fn text_body(&self) -> TextStyle {
        TextStyle::new(13.5 * self.font_scale, 400.0)
            .family(Family::Sans)
            .lh(20.0 * self.font_scale)
    }

    #[must_use]
    pub fn text_body_bold(&self) -> TextStyle {
        TextStyle::new(13.5 * self.font_scale, 600.0)
            .family(Family::Sans)
            .lh(20.0 * self.font_scale)
    }

    #[must_use]
    pub fn text_heading(&self) -> TextStyle {
        TextStyle::new(16.0 * self.font_scale, 700.0)
            .family(Family::Sans)
            .lh(22.0 * self.font_scale)
    }

    #[must_use]
    pub fn mono_xs(&self) -> TextStyle {
        TextStyle::new(11.0 * self.font_scale, 400.0)
            .family(Family::SystemMono)
            .lh(15.5 * self.font_scale)
    }

    #[must_use]
    pub fn mono_xs_bold(&self) -> TextStyle {
        TextStyle::new(11.0 * self.font_scale, 600.0)
            .family(Family::SystemMono)
            .lh(15.5 * self.font_scale)
    }

    #[must_use]
    pub fn mono_sm(&self) -> TextStyle {
        TextStyle::new(12.0 * self.font_scale, 400.0)
            .family(Family::SystemMono)
            .lh(17.5 * self.font_scale)
    }
}

/// Converts `#RRGGBB` or `#RRGGBBAA` hex into a linear `rune::Color`.
#[must_use]
pub fn parse_color(hex: &str, fallback: Color) -> Color {
    match parse_hex_rgba(hex) {
        Ok([r, g, b, a]) => Color::srgba_u8(r, g, b, a),
        Err(_) => fallback,
    }
}

// ---- Minimalist OpenCode-Desktop Rune Primitives ----

#[must_use]
pub fn hairline_h(t: &SonicTokens) -> El {
    el().w_full().h(t.hairline_width).fill(t.hairline)
}

#[must_use]
pub fn hairline_v(t: &SonicTokens) -> El {
    el().w(t.hairline_width).h_full().fill(t.hairline)
}

#[must_use]
pub fn status_dot(t: &SonicTokens, tone: Tone, size: f32) -> El {
    el().size(size, size)
        .radius(size * 0.5)
        .fill(t.tone_fg(tone))
}

#[must_use]
pub fn micro_badge(t: &SonicTokens, label: impl Into<String>, tone: Tone) -> El {
    let fg = t.tone_fg(tone);
    let bg = t.tone_bg(tone);
    row()
        .w_fit()
        .px(6.0)
        .py(2.0)
        .radius(t.radius_sm)
        .fill(bg)
        .border(1.0, fg.alpha(0.28))
        .center_y()
        .child(text(label.into()).font(t.mono_xs_bold()).color(fg).nowrap())
}

#[must_use]
pub fn pill_button<S: 'static>(
    t: &SonicTokens,
    key: impl Into<String>,
    label_str: impl Into<String>,
    active: bool,
    accent: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let label_owned = label_str.into();
    let (bg, fg, border) = if accent {
        (t.accent, t.on_accent, t.accent)
    } else if active {
        (t.accent_subtle, t.accent, t.accent.alpha(0.55))
    } else {
        (t.card, t.text_muted, t.hairline)
    };
    row()
        .key(key.into())
        .role("button")
        .label(label_owned.clone())
        .focusable(true)
        .w_fit()
        .px(8.0)
        .py(4.0)
        .radius(t.radius_md)
        .fill(bg)
        .border(t.hairline_width, border)
        .hover(if accent {
            t.accent.brightness(1.08)
        } else {
            t.hover
        })
        .center_y()
        .on_press(on_press)
        .child(text(label_owned).font(t.text_xs_bold()).color(fg).nowrap())
}

#[must_use]
pub fn ghost_button<S: 'static>(
    t: &SonicTokens,
    key: impl Into<String>,
    label_str: impl Into<String>,
    tone: Tone,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let label_owned = label_str.into();
    row()
        .key(key.into())
        .role("button")
        .label(label_owned.clone())
        .focusable(true)
        .w_fit()
        .px(6.0)
        .py(3.0)
        .radius(t.radius_sm)
        .fill(Color::TRANSPARENT)
        .hover(t.hover)
        .center_y()
        .on_press(on_press)
        .child(
            text(label_owned)
                .font(t.text_xs_bold())
                .color(t.tone_fg(tone))
                .nowrap(),
        )
}

#[must_use]
pub fn surface_card(t: &SonicTokens) -> El {
    col()
        .w_full()
        .padding(10.0)
        .gap(6.0)
        .radius(t.radius_lg)
        .fill(t.card)
        .border(t.hairline_width, t.hairline)
}

#[must_use]
pub fn kv_pair(t: &SonicTokens, label_str: &str, value_str: &str, tone: Tone) -> El {
    row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(8.0)
        .child(
            text(label_str.to_owned())
                .font(t.text_xs())
                .color(t.text_muted),
        )
        .child(
            text(value_str.to_owned())
                .font(t.mono_xs_bold())
                .color(t.tone_fg(tone))
                .nowrap(),
        )
}

#[must_use]
pub fn progress_meter(t: &SonicTokens, ratio: f32, tone: Tone) -> El {
    let clamped = ratio.clamp(0.0, 1.0);
    let fill_pct = (clamped * 100.0).round() as u32;
    let bar_w = (clamped * 120.0).max(2.0);
    row()
        .w_full()
        .gap(6.0)
        .center_y()
        .child(
            row()
                .w(120.0)
                .h(4.0)
                .radius(2.0)
                .fill(t.hover)
                .child(el().w(bar_w).h(4.0).radius(2.0).fill(t.tone_fg(tone))),
        )
        .child(
            text(format!("{fill_pct}%"))
                .font(t.mono_xs())
                .color(t.text_muted)
                .nowrap(),
        )
}

#[must_use]
pub fn code_block(t: &SonicTokens, lang: &str, body: &str) -> El {
    let mut lines = col().w_full().gap(1.0);
    for (idx, line) in body.lines().enumerate() {
        lines = lines.child(
            row()
                .w_full()
                .gap(8.0)
                .child(
                    text(format!("{:>3}", idx + 1))
                        .font(t.mono_xs())
                        .color(t.text_muted.alpha(0.6))
                        .w(22.0)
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
    col()
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(t.radius_md)
        .fill(t.code_bg)
        .border(t.hairline_width, t.hairline)
        .child(row().w_full().justify_between().child(micro_badge(
            t,
            lang.to_uppercase(),
            Tone::Neutral,
        )))
        .child(lines)
}
