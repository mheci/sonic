//! Sonic brand tokens & layered obsidian workstation palette, typography, SVG iconography,
//! elevation shadows, Markdown rendering, RTL localization, and high-craft Rune UI primitives.
//!
//! Blends `opencode-desktop`'s layered obsidian workstation craft (`#0E0E10`, `#131316`,
//! `#18181C`, `#26262C`, `#1F1F25`), T3 Code's scannable flat Inbox Sidebar V2, and Codex's
//! review-centric agent command center with Sonic's restrained electric-cyan identity
//! (`#00D4FF`, `#0B0F17`, `#0A1628`) across Obsidian, Light, and High-Contrast themes.

use std::path::Path;

use rune::{Align, Color, Cursor, El, Family, Icon, Shadow, TextStyle, col, el, icon, row, text};
use rune_kit::{Kit, Markdown, MarkdownStyle};
use rune_theme_opencode::icons as oc_icons;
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
pub const OPENCODE_HAIRLINE: &str = "#2E3340";
pub const OPENCODE_HOVER: &str = "#232734";
pub const OPENCODE_TEXT: &str = "#F5F7FA";
pub const OPENCODE_MUTED: &str = "#B6BCCB";

// ---- Custom Precision Vector Icons (Zero Unicode Dingbats) ----

/// Minimal geometric Sonic S-wave monogram derived from `assets/logo/sonic-mark.svg`.
pub static SONIC_MARK_ICON: Icon = Icon {
    name: "sonic-mark",
    view: 24.0,
    body: r#"<path d="M18.2 6.2H11.1C8.8 6.2 7.8 7.6 7.8 9.2C7.8 10.9 9.1 11.9 11.4 12L14.2 12.1C16.4 12.2 17.6 13.3 17.6 15.1C17.6 16.9 16.2 18.1 13.9 18.1H6.2" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/><path d="M3.2 7.5H5.8M2.2 12H5.6M3.8 16.5H5.8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" opacity="0.55"/><circle cx="18.5" cy="6.2" r="1.4" fill="currentColor"/>"#,
};

/// Minimal home icon for the workspace landing screen.
pub static HOME_ICON: Icon = Icon {
    name: "sonic-home",
    view: 16.0,
    body: r#"<path d="M2.5 7.2L8 2.5l5.5 4.7V13.5a.5.5 0 0 1-.5.5H3a.5.5 0 0 1-.5-.5V7.2Z" fill="none" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/><path d="M6.2 14V9.5h3.6V14" fill="none" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>"#,
};

/// Clock icon for snooze controls and timestamps.
pub static CLOCK_ICON: Icon = Icon {
    name: "sonic-clock",
    view: 16.0,
    body: r#"<circle cx="8" cy="8" r="5.8" fill="none" stroke="currentColor" stroke-width="1.25"/><path d="M8 4.8V8l2.2 1.4" fill="none" stroke="currentColor" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>"#,
};

/// Pin icon for pinned inbox threads.
pub static PIN_ICON: Icon = Icon {
    name: "sonic-pin",
    view: 16.0,
    body: r#"<path d="M9.8 2.5L13.5 6.2L11.6 8.1L10.7 7.6L8.2 10.1L8.7 11.4L7.4 12.7L5.2 10.5L2.5 13.5L5.5 10.8L3.3 8.6L4.6 7.3L5.9 7.8L8.4 5.3L7.9 4.4L9.8 2.5Z" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linejoin="round"/>"#,
};

/// Re-exported OpenCode icon catalog for consistent stroke weight across the workbench.
pub mod icons {
    pub use super::{CLOCK_ICON, HOME_ICON, PIN_ICON, SONIC_MARK_ICON};
    pub use rune_theme_opencode::icons::{
        APPEARANCE, ARCHIVE, ARROW_UP, BRAIN, BRANCH, CHECK, CHECKLIST, CHEVRON_DOWN,
        CHEVRON_RIGHT, CIRCLE_CHECK, CIRCLE_EXCLAMATION, CIRCLE_X, CLOSE, CODE, COPY, CUBE,
        DOWNLOAD, EDIT, FOLDER, FOLDER_ADD_LEFT, FORK, GLOBE, INFO, LAYOUT_LEFT, LAYOUT_LEFT_FULL,
        LAYOUT_RIGHT, LAYOUT_RIGHT_FULL, LOCK, MAGNIFYING_GLASS, MODELS, MONITOR, NEW_SESSION,
        OUTLINE_DOTS, OUTLINE_WORKTREE, PLUS, POST_SKILL, REFRESH, RESET, REVIEW, SERVER,
        SETTINGS_GEAR, SHIELD, SLIDERS, SPLIT, STOP, TERMINAL, UNIFIED, WARNING, WAVEFORM,
        WINDOW_ANALYTICS, WORKSPACE,
    };
}

/// Built-in visual theme modes for `sonic-desktop` (8 curated themes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThemeMode {
    /// Default: layered obsidian workstation + restrained Sonic electric cyan.
    OpenCodeObsidian,
    /// Daylight workstation light theme derived with WCAG AA contrast.
    Light,
    /// Pure black high-contrast theme with 1.5px focus hairlines.
    HighContrast,
    /// Catppuccin Mocha dark pastel coding theme.
    CatppuccinMocha,
    /// Tokyo Night deep indigo coding theme.
    TokyoNight,
    /// Nord arctic slate-blue theme.
    Nord,
    /// Gruvbox Dark warm retro coding theme.
    GruvboxDark,
    /// Solarized Light precision warm-cream daylight theme.
    SolarizedLight,
}

impl ThemeMode {
    pub const ALL: [Self; 8] = [
        Self::OpenCodeObsidian,
        Self::Light,
        Self::HighContrast,
        Self::CatppuccinMocha,
        Self::TokyoNight,
        Self::Nord,
        Self::GruvboxDark,
        Self::SolarizedLight,
    ];

    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::OpenCodeObsidian => "opencode-obsidian",
            Self::Light => "sonic-light",
            Self::HighContrast => "sonic-high-contrast",
            Self::CatppuccinMocha => "catppuccin-mocha",
            Self::TokyoNight => "tokyo-night",
            Self::Nord => "nord",
            Self::GruvboxDark => "gruvbox-dark",
            Self::SolarizedLight => "solarized-light",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OpenCodeObsidian => "Obsidian",
            Self::Light => "Light",
            Self::HighContrast => "High Contrast",
            Self::CatppuccinMocha => "Catppuccin Mocha",
            Self::TokyoNight => "Tokyo Night",
            Self::Nord => "Nord",
            Self::GruvboxDark => "Gruvbox Dark",
            Self::SolarizedLight => "Solarized Light",
        }
    }

    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::OpenCodeObsidian => "Layered charcoal surfaces with restrained cyan focus",
            Self::Light => "Clean daylight paper canvas with WCAG AA contrast",
            Self::HighContrast => "Pure black surfaces and high-visibility borders",
            Self::CatppuccinMocha => "Warm deep mocha with soothing sapphire and mauve accents",
            Self::TokyoNight => "Deep Tokyo indigo with crisp electric blue highlights",
            Self::Nord => "Arctic polar slate with frost cyan clarity",
            Self::GruvboxDark => "Warm retro espresso with golden amber accents",
            Self::SolarizedLight => "Balanced warm solarized parchment for bright rooms",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::OpenCodeObsidian => Self::CatppuccinMocha,
            Self::CatppuccinMocha => Self::TokyoNight,
            Self::TokyoNight => Self::Nord,
            Self::Nord => Self::GruvboxDark,
            Self::GruvboxDark => Self::Light,
            Self::Light => Self::SolarizedLight,
            Self::SolarizedLight => Self::HighContrast,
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
            Self::En => "New thread",
            Self::Ar => "محادثة جديدة",
        }
    }

    #[must_use]
    pub const fn label_search_hint(self) -> &'static str {
        match self {
            Self::En => "Search",
            Self::Ar => "بحث",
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
            Self::En => "Local 127.0.0.1",
            Self::Ar => "محلي 127.0.0.1",
        }
    }

    #[must_use]
    pub const fn label_composer_placeholder(self) -> &'static str {
        match self {
            Self::En => "Ask anything, / for commands, @ for files...",
            Self::Ar => "اطلب أي شيء، / للأوامر، @ للملفات...",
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
    pub is_dark: bool,
    pub frame: Color,
    pub panel: Color,
    pub panel_subtle: Color,
    pub composer_bg: Color,
    pub surface_active: Color,
    pub border_subtle: Color,
    pub border_strong: Color,
    pub scrim: Color,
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
    pub text_faint: Color,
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
                success: "#4ADE80".to_owned(),
                warning: "#FBBF24".to_owned(),
                danger: "#FB7185".to_owned(),
                info: "#7DD3FC".to_owned(),
                code_bg: "#0F1118".to_owned(),
                diff_add_bg: "#0E291F".to_owned(),
                diff_del_bg: "#31151B".to_owned(),
            },
            ThemeMode::Light => HexPalette {
                canvas: "#F7F8FA".to_owned(),
                sidebar: "#ECEFF5".to_owned(),
                card: "#FFFFFF".to_owned(),
                hover: "#E2E7F0".to_owned(),
                hairline: "#CBD2E0".to_owned(),
                text: "#0D1017".to_owned(),
                text_muted: "#424959".to_owned(),
                accent: "#006385".to_owned(),
                deep_blue: "#E2F2FA".to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#0F6E49".to_owned(),
                warning: "#A14B06".to_owned(),
                danger: "#B91C37".to_owned(),
                info: "#1A46C4".to_owned(),
                code_bg: "#F0F3F8".to_owned(),
                diff_add_bg: "#E2F5EB".to_owned(),
                diff_del_bg: "#FBE5EA".to_owned(),
            },
            ThemeMode::HighContrast => HexPalette {
                canvas: "#000000".to_owned(),
                sidebar: "#05070B".to_owned(),
                card: "#0B0F17".to_owned(),
                hover: "#161E2E".to_owned(),
                hairline: "#66E6FF".to_owned(),
                text: "#FFFFFF".to_owned(),
                text_muted: "#D8DCE6".to_owned(),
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
            ThemeMode::CatppuccinMocha => HexPalette {
                canvas: "#1E1E2E".to_owned(),
                sidebar: "#181825".to_owned(),
                card: "#24273A".to_owned(),
                hover: "#313244".to_owned(),
                hairline: "#45475A".to_owned(),
                text: "#CDD6F4".to_owned(),
                text_muted: "#A6ADC8".to_owned(),
                accent: "#89B4FA".to_owned(),
                deep_blue: "#1E2540".to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#A6E3A1".to_owned(),
                warning: "#F9E2AF".to_owned(),
                danger: "#F38BA8".to_owned(),
                info: "#89DCEB".to_owned(),
                code_bg: "#11111B".to_owned(),
                diff_add_bg: "#1B332A".to_owned(),
                diff_del_bg: "#3A1E29".to_owned(),
            },
            ThemeMode::TokyoNight => HexPalette {
                canvas: "#1A1B26".to_owned(),
                sidebar: "#16161E".to_owned(),
                card: "#1F2335".to_owned(),
                hover: "#292E42".to_owned(),
                hairline: "#3B4261".to_owned(),
                text: "#C0CAF5".to_owned(),
                text_muted: "#9AA5CE".to_owned(),
                accent: "#7AA2F7".to_owned(),
                deep_blue: "#1D2644".to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#9ECE6A".to_owned(),
                warning: "#E0AF68".to_owned(),
                danger: "#F7768E".to_owned(),
                info: "#7DCFFF".to_owned(),
                code_bg: "#13141C".to_owned(),
                diff_add_bg: "#1D3025".to_owned(),
                diff_del_bg: "#361C26".to_owned(),
            },
            ThemeMode::Nord => HexPalette {
                canvas: "#2E3440".to_owned(),
                sidebar: "#272C36".to_owned(),
                card: "#3B4252".to_owned(),
                hover: "#434C5E".to_owned(),
                hairline: "#4C566A".to_owned(),
                text: "#ECEFF4".to_owned(),
                text_muted: "#D8DEE9".to_owned(),
                accent: "#88C0D0".to_owned(),
                deep_blue: "#2E3D4F".to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#A3BE8C".to_owned(),
                warning: "#EBCB8B".to_owned(),
                danger: "#BF616A".to_owned(),
                info: "#81A1C1".to_owned(),
                code_bg: "#242933".to_owned(),
                diff_add_bg: "#2C3E35".to_owned(),
                diff_del_bg: "#442C32".to_owned(),
            },
            ThemeMode::GruvboxDark => HexPalette {
                canvas: "#282828".to_owned(),
                sidebar: "#1D2021".to_owned(),
                card: "#32302F".to_owned(),
                hover: "#3C3836".to_owned(),
                hairline: "#504945".to_owned(),
                text: "#EBDBB2".to_owned(),
                text_muted: "#BDAE93".to_owned(),
                accent: "#FABD2F".to_owned(),
                deep_blue: "#3C3019".to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#B8BB26".to_owned(),
                warning: "#FE8019".to_owned(),
                danger: "#FB4934".to_owned(),
                info: "#83A598".to_owned(),
                code_bg: "#1D2021".to_owned(),
                diff_add_bg: "#2D331E".to_owned(),
                diff_del_bg: "#40211F".to_owned(),
            },
            ThemeMode::SolarizedLight => HexPalette {
                canvas: "#FDF6E3".to_owned(),
                sidebar: "#EEE8D5".to_owned(),
                card: "#FFFBF0".to_owned(),
                hover: "#E6DFCB".to_owned(),
                hairline: "#D3CBB8".to_owned(),
                text: "#073642".to_owned(),
                text_muted: "#586E75".to_owned(),
                accent: "#268BD2".to_owned(),
                deep_blue: "#DFECF5".to_owned(),
                brand_charcoal: SONIC_BRAND_CHARCOAL.to_owned(),
                success: "#2AA198".to_owned(),
                warning: "#B58900".to_owned(),
                danger: "#DC322F".to_owned(),
                info: "#6C71C4".to_owned(),
                code_bg: "#F5EEDB".to_owned(),
                diff_add_bg: "#E3F2E8".to_owned(),
                diff_del_bg: "#FBE5E3".to_owned(),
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
        let code_bg = parse_color(&hex.code_bg, Color::srgb(0x0D0E12));
        let diff_add_bg = parse_color(&hex.diff_add_bg, Color::srgb(0x0E241C));
        let diff_del_bg = parse_color(&hex.diff_del_bg, Color::srgb(0x2A1418));

        let is_light = matches!(mode, ThemeMode::Light | ThemeMode::SolarizedLight);
        let is_hc = matches!(mode, ThemeMode::HighContrast);
        let is_dark = !is_light;

        let frame = if matches!(mode, ThemeMode::SolarizedLight) {
            Color::srgb(0xE8E1CE)
        } else if is_light {
            Color::srgb(0xECEFF5)
        } else if is_hc {
            Color::srgb(0x000000)
        } else {
            sidebar
        };
        let panel = if is_light {
            card
        } else if is_hc {
            Color::srgb(0x000000)
        } else {
            canvas
        };
        let panel_subtle = if is_light {
            sidebar
        } else if is_hc {
            Color::srgb(0x0A0E16)
        } else {
            card
        };
        let composer_bg = if is_light {
            card
        } else if is_hc {
            Color::srgb(0x0D121C)
        } else {
            card
        };
        let surface_active = if is_light {
            hover
        } else if is_hc {
            Color::srgb(0x142740)
        } else {
            hover
        };
        let border_subtle = hairline;
        let border_strong = if is_light {
            Color::srgb(0xAEB8CB)
        } else if is_hc {
            accent
        } else {
            Color::srgb(0x3D4457)
        };
        let text_faint = if is_light {
            Color::srgb(0x5E667A)
        } else if is_hc {
            Color::srgb(0xC2CCE0)
        } else {
            Color::srgb(0x9099AD)
        };
        let scrim = if is_light {
            Color::srgb(0x0C101A).alpha(0.38)
        } else {
            Color::srgb(0x030407).alpha(0.72)
        };
        let watermark = if is_light {
            Color::srgb(0xC6CDD9)
        } else if is_hc {
            Color::srgb(0x39455A)
        } else {
            Color::srgb(0x313647)
        };
        let send_bg = if is_light {
            Color::srgb(0x11141C)
        } else if is_hc {
            accent
        } else {
            Color::srgb(0xF5F7FA)
        };
        let send_fg = if is_light {
            Color::WHITE
        } else {
            Color::srgb(0x0B0D12)
        };
        let tint_alpha = if is_light { 0.11 } else { 0.13 };
        let on_accent = if accent.luminance() > 0.36 {
            Color::srgb(0x060B12)
        } else {
            Color::WHITE
        };

        Self {
            mode,
            hex,
            is_dark,
            frame,
            panel,
            panel_subtle,
            composer_bg,
            surface_active,
            border_subtle,
            border_strong,
            scrim,
            watermark,
            send_bg,
            send_fg,
            canvas,
            sidebar,
            card,
            hover,
            press: if is_light {
                Color::BLACK.alpha(0.07)
            } else {
                Color::WHITE.alpha(0.07)
            },
            hairline,
            hairline_width: if is_hc { 1.5 } else { 1.0 },
            text: text_col,
            text_muted,
            text_faint,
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
            font_scale: 1.10,
            radius_sm: 5.0,
            radius_md: 8.0,
            radius_lg: 12.0,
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
            self.accent_subtle = self.accent.alpha(0.13);
        }
        true
    }

    #[must_use]
    pub fn kit(&self) -> &'static Kit {
        rune_theme_opencode::kit(self.is_dark)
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
            Tone::Neutral => self.panel_subtle,
            Tone::Accent => self.accent_subtle,
            Tone::Success => self.success_subtle,
            Tone::Warning => self.warning_subtle,
            Tone::Danger => self.danger_subtle,
            Tone::Info => self.info_subtle,
        }
    }

    // ---- Typography ramp tuned for crisp 1440p / 2K readability (Inter + SystemMono) ----

    #[must_use]
    pub fn text_2xs(&self) -> TextStyle {
        TextStyle::new(11.0 * self.font_scale, 540.0)
            .family(Family::Sans)
            .lh(15.0 * self.font_scale)
            .tracking(0.06)
    }

    #[must_use]
    pub fn text_xs(&self) -> TextStyle {
        TextStyle::new(12.25 * self.font_scale, 460.0)
            .family(Family::Sans)
            .lh(17.5 * self.font_scale)
    }

    #[must_use]
    pub fn text_xs_bold(&self) -> TextStyle {
        TextStyle::new(12.25 * self.font_scale, 600.0)
            .family(Family::Sans)
            .lh(17.5 * self.font_scale)
    }

    #[must_use]
    pub fn text_sm(&self) -> TextStyle {
        TextStyle::new(13.5 * self.font_scale, 460.0)
            .family(Family::Sans)
            .lh(19.5 * self.font_scale)
            .tracking(-0.02)
    }

    #[must_use]
    pub fn text_sm_bold(&self) -> TextStyle {
        TextStyle::new(13.5 * self.font_scale, 600.0)
            .family(Family::Sans)
            .lh(19.5 * self.font_scale)
            .tracking(-0.02)
    }

    #[must_use]
    pub fn text_body(&self) -> TextStyle {
        TextStyle::new(14.5 * self.font_scale, 450.0)
            .family(Family::Sans)
            .lh(22.5 * self.font_scale)
    }

    #[must_use]
    pub fn text_body_bold(&self) -> TextStyle {
        TextStyle::new(14.5 * self.font_scale, 600.0)
            .family(Family::Sans)
            .lh(22.5 * self.font_scale)
    }

    #[must_use]
    pub fn text_heading(&self) -> TextStyle {
        TextStyle::new(18.5 * self.font_scale, 650.0)
            .family(Family::Sans)
            .lh(26.0 * self.font_scale)
            .tracking(-0.25)
    }

    #[must_use]
    pub fn text_display(&self) -> TextStyle {
        TextStyle::new(26.0 * self.font_scale, 660.0)
            .family(Family::Sans)
            .lh(32.5 * self.font_scale)
            .tracking(-0.45)
    }

    #[must_use]
    pub fn mono_xs(&self) -> TextStyle {
        TextStyle::new(11.5 * self.font_scale, 440.0)
            .family(Family::SystemMono)
            .lh(17.0 * self.font_scale)
    }

    #[must_use]
    pub fn mono_xs_bold(&self) -> TextStyle {
        TextStyle::new(11.5 * self.font_scale, 600.0)
            .family(Family::SystemMono)
            .lh(17.0 * self.font_scale)
    }

    #[must_use]
    pub fn mono_sm(&self) -> TextStyle {
        TextStyle::new(13.0 * self.font_scale, 440.0)
            .family(Family::SystemMono)
            .lh(19.5 * self.font_scale)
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

// ---- Multi-Layer Elevation Helpers ----

/// Subtle ambient separation for the main inset workspace canvas and right review pane.
/// Kept free of large-radius Gaussian blurs so live window resizes stay locked at 60/120fps.
#[must_use]
pub fn apply_canvas_elevation(t: &SonicTokens, el_in: El) -> El {
    if matches!(t.mode, ThemeMode::HighContrast) {
        return el_in;
    }
    if t.is_dark {
        el_in.box_shadow(Shadow {
            y: 1.0,
            blur: 0.0,
            color: Color::WHITE.alpha(0.05),
            inset: true,
            ..Shadow::default()
        })
    } else {
        el_in.box_shadow(Shadow {
            y: 1.0,
            blur: 3.0,
            color: Color::BLACK.alpha(0.06),
            ..Shadow::default()
        })
    }
}

/// Tactile raised depth for the prompt composer without expensive resize-frame blur passes.
#[must_use]
pub fn apply_composer_elevation(t: &SonicTokens, el_in: El) -> El {
    if matches!(t.mode, ThemeMode::HighContrast) {
        return el_in;
    }
    if t.is_dark {
        el_in
            .box_shadow(Shadow {
                y: 1.0,
                blur: 0.0,
                color: Color::WHITE.alpha(0.06),
                inset: true,
                ..Shadow::default()
            })
            .box_shadow(Shadow {
                y: 2.0,
                blur: 6.0,
                color: Color::BLACK.alpha(0.28),
                ..Shadow::default()
            })
    } else {
        el_in.box_shadow(Shadow {
            y: 2.0,
            blur: 6.0,
            color: Color::BLACK.alpha(0.07),
            ..Shadow::default()
        })
    }
}

/// Floating elevation for modals (Onboarding, Command Palette) and anchored popovers.
#[must_use]
pub fn apply_floating_elevation(t: &SonicTokens, el_in: El) -> El {
    if matches!(t.mode, ThemeMode::HighContrast) {
        return el_in;
    }
    if t.is_dark {
        el_in
            .box_shadow(Shadow {
                y: 1.0,
                blur: 0.0,
                color: Color::WHITE.alpha(0.08),
                inset: true,
                ..Shadow::default()
            })
            .box_shadow(Shadow {
                y: 10.0,
                blur: 22.0,
                color: Color::BLACK.alpha(0.55),
                ..Shadow::default()
            })
    } else {
        el_in.box_shadow(Shadow {
            y: 8.0,
            blur: 20.0,
            color: Color::BLACK.alpha(0.14),
            ..Shadow::default()
        })
    }
}

// ---- Core Primitives ----

#[must_use]
pub fn svg_icon(ic: &'static Icon, size: f32, color: Color) -> El {
    icon(ic, size).color(color)
}

/// Signature T3 Code colored project monogram badge (`SN`, `CU`, `PK`, etc.).
#[must_use]
pub fn project_badge(t: &SonicTokens, project: &str) -> El {
    let (mono, bg, fg) = match project {
        "sonic" => (
            "SN",
            if t.is_dark {
                Color::srgb(0x2E1622)
            } else {
                Color::srgb(0xFCE4EC)
            },
            if t.is_dark {
                Color::srgb(0xF4729A)
            } else {
                Color::srgb(0xB81D53)
            },
        ),
        "sonic-cuda" => (
            "CU",
            if t.is_dark {
                Color::srgb(0x102847)
            } else {
                Color::srgb(0xDBEAFE)
            },
            if t.is_dark {
                Color::srgb(0x60A5FA)
            } else {
                Color::srgb(0x1D4ED8)
            },
        ),
        "packaging" => (
            "PK",
            if t.is_dark {
                Color::srgb(0x36240B)
            } else {
                Color::srgb(0xFEF3C7)
            },
            if t.is_dark {
                Color::srgb(0xF59E0B)
            } else {
                Color::srgb(0xB45309)
            },
        ),
        other => {
            let _ = other;
            ("WS", t.accent_subtle, t.accent)
        }
    };
    let label = if matches!(project, "sonic" | "sonic-cuda" | "packaging") {
        mono.to_owned()
    } else {
        let chars: String = project
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(2)
            .collect::<String>()
            .to_uppercase();
        if chars.is_empty() {
            "WS".to_owned()
        } else {
            chars
        }
    };
    row().size(16.0, 16.0).radius(4.0).fill(bg).center().child(
        text(label)
            .font(TextStyle::new(8.5, 700.0).family(Family::Sans).lh(10.0))
            .color(fg)
            .nowrap(),
    )
}

#[must_use]
pub fn hairline_h(t: &SonicTokens) -> El {
    el().w_full().h(t.hairline_width).fill(t.border_subtle)
}

#[must_use]
pub fn hairline_v(t: &SonicTokens) -> El {
    el().w(t.hairline_width).h_full().fill(t.border_subtle)
}

#[must_use]
pub fn status_dot(t: &SonicTokens, tone: Tone, size: f32) -> El {
    el().size(size, size)
        .radius(size * 0.5)
        .fill(t.tone_fg(tone))
}

#[must_use]
pub fn keycap(t: &SonicTokens, label_str: &str) -> El {
    row()
        .w_fit()
        .px(5.0)
        .py(1.5)
        .radius(4.0)
        .fill(if t.is_dark {
            Color::WHITE.alpha(0.045)
        } else {
            Color::BLACK.alpha(0.045)
        })
        .border(1.0, t.border_subtle)
        .center()
        .child(
            text(label_str.to_owned())
                .font(t.mono_xs())
                .color(t.text_faint)
                .nowrap(),
        )
}

#[must_use]
pub fn icon_btn<S: 'static>(
    t: &SonicTokens,
    key: impl Into<String>,
    aria_label: impl Into<String>,
    ic: &'static Icon,
    active: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    row()
        .key(key.into())
        .role("button")
        .label(aria_label.into())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .size(28.0, 28.0)
        .radius(7.0)
        .continuous_corners()
        .fill(if active {
            t.surface_active
        } else {
            Color::TRANSPARENT
        })
        .hover(t.hover)
        .center()
        .on_press(on_press)
        .child(svg_icon(
            ic,
            15.0,
            if active { t.text } else { t.text_muted },
        ))
}

/// Opens an `http://` or `https://` URL in the user's default system web browser.
pub fn open_url_in_default_browser(url: &str) {
    let trimmed = url.trim();
    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", trimmed])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(trimmed).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(trimmed).spawn();
    }
}

/// Opens a local file or folder in the host OS default viewer / file manager.
pub fn open_path_in_os(path: &std::path::Path) {
    if !path.exists() {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", &path.to_string_lossy()])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(path).spawn();
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = std::process::Command::new("xdg-open").arg(path).spawn();
    }
}

/// Renders Markdown prose (headings, bold, inline code, lists, syntax-highlighted fenced blocks,
/// and clickable inline links) using `rune-kit`'s native parser & highlighter with full native
/// text selection (`Ctrl+C`) and high-contrast scaled typography, memoized by content & theme
/// so window resizes never re-parse or re-highlight unchanged messages.
#[must_use]
pub fn render_markdown(t: &SonicTokens, key: impl Into<String>, source: &str) -> El {
    let key_str = key.into();
    let scale_key = (t.font_scale * 100.0).round() as u16;
    let mode = t.mode;
    let md_style = markdown_style(t);
    rune::memo(key_str.clone(), (mode, scale_key, source), || {
        col().w_full().child(
            Markdown::new(source)
                .selectable(true)
                .copy_source(true)
                .on_link_tx(|app: &mut crate::state::SonicLinuxApp, href: &str, tx| {
                    let url = href.trim();
                    if url.starts_with("http://") || url.starts_with("https://") {
                        open_url_in_default_browser(url);
                        tx.copy(url.to_owned());
                        app.last_notice = Some(format!("Opened link: {url}"));
                    } else {
                        let p = std::path::Path::new(url);
                        if p.is_file() {
                            open_path_in_os(p);
                            app.last_notice = Some(format!("Opened file: {}", p.display()));
                        }
                    }
                })
                .render(&md_style),
        )
    })
}

/// Renders live-streaming Markdown prose with native text selection, clickable links, and zero re-parse stutter.
#[must_use]
pub fn render_streaming_markdown(t: &SonicTokens, key: impl Into<String>, source: &str) -> El {
    let md_style = markdown_style(t);
    col().key(key.into()).w_full().child(
        Markdown::new(source)
            .streaming(true)
            .selectable(true)
            .copy_source(true)
            .on_link_tx(|app: &mut crate::state::SonicLinuxApp, href: &str, tx| {
                let url = href.trim();
                if url.starts_with("http://") || url.starts_with("https://") {
                    open_url_in_default_browser(url);
                    tx.copy(url.to_owned());
                    app.last_notice = Some(format!("Opened link: {url}"));
                }
            })
            .render(&md_style),
    )
}

fn markdown_style(t: &SonicTokens) -> MarkdownStyle {
    MarkdownStyle::from_kit(t.kit())
        .text(t.text)
        .muted(t.text_muted)
        .body_font(t.text_body())
        .code_block_font(t.mono_sm())
        .code_block(t.code_bg, t.border_strong)
        .rule(t.border_strong)
        .quote_rule(t.accent.alpha(0.6))
}

#[must_use]
pub fn micro_badge(t: &SonicTokens, label: impl Into<String>, tone: Tone) -> El {
    let fg = t.tone_fg(tone);
    let bg = t.tone_bg(tone);
    row()
        .w_fit()
        .px(6.5)
        .py(2.0)
        .radius(5.0)
        .fill(bg)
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
        (t.surface_active, t.text, t.border_strong)
    } else {
        (t.panel_subtle, t.text_muted, t.border_subtle)
    };
    row()
        .key(key.into())
        .role("button")
        .label(label_owned.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_fit()
        .px(9.0)
        .py(4.5)
        .radius(7.0)
        .continuous_corners()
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
pub fn icon_pill_button<S: 'static>(
    t: &SonicTokens,
    key: impl Into<String>,
    label_str: impl Into<String>,
    ic: &'static Icon,
    active: bool,
    accent: bool,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let label_owned = label_str.into();
    let (bg, fg, border) = if accent {
        (t.accent, t.on_accent, t.accent)
    } else if active {
        (t.surface_active, t.text, t.border_strong)
    } else {
        (t.panel_subtle, t.text_muted, t.border_subtle)
    };
    row()
        .key(key.into())
        .role("button")
        .label(label_owned.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_fit()
        .px(9.0)
        .py(4.5)
        .gap(5.5)
        .radius(7.0)
        .continuous_corners()
        .fill(bg)
        .border(t.hairline_width, border)
        .hover(if accent {
            t.accent.brightness(1.08)
        } else {
            t.hover
        })
        .center_y()
        .on_press(on_press)
        .child(svg_icon(ic, 13.0, fg))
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
        .cursor(Cursor::Pointer)
        .w_fit()
        .px(7.0)
        .py(4.0)
        .radius(6.0)
        .continuous_corners()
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
pub fn ghost_icon_button<S: 'static>(
    t: &SonicTokens,
    key: impl Into<String>,
    label_str: impl Into<String>,
    ic: &'static Icon,
    tone: Tone,
    on_press: impl Fn(&mut S) + 'static,
) -> El {
    let label_owned = label_str.into();
    let fg = t.tone_fg(tone);
    row()
        .key(key.into())
        .role("button")
        .label(label_owned.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_fit()
        .px(7.0)
        .py(4.0)
        .gap(5.0)
        .radius(6.0)
        .continuous_corners()
        .fill(Color::TRANSPARENT)
        .hover(t.hover)
        .center_y()
        .on_press(on_press)
        .child(svg_icon(ic, 13.0, fg))
        .child(text(label_owned).font(t.text_xs_bold()).color(fg).nowrap())
}

#[must_use]
pub fn surface_card(t: &SonicTokens) -> El {
    col()
        .w_full()
        .padding(14.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
}

#[must_use]
pub fn kv_pair(t: &SonicTokens, label_str: &str, value_str: &str, tone: Tone) -> El {
    row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(12.0)
        .child(
            text(label_str.to_owned())
                .font(t.text_xs())
                .color(t.text_muted),
        )
        .child(
            text(value_str.to_owned())
                .font(t.mono_xs_bold())
                .color(t.tone_fg(tone))
                .truncate(),
        )
}

#[must_use]
pub fn progress_meter(t: &SonicTokens, ratio: f32, tone: Tone) -> El {
    let clamped = ratio.clamp(0.0, 1.0);
    let fill_pct = (clamped * 100.0).round() as u32;
    let track_w = 104.0;
    let bar_w = (clamped * track_w).max(2.0);
    row()
        .w_fit()
        .gap(7.0)
        .center_y()
        .child(
            row()
                .w(track_w)
                .h(4.0)
                .radius(2.0)
                .fill(t.border_subtle)
                .child(el().w(bar_w).h(4.0).radius(2.0).fill(t.tone_fg(tone))),
        )
        .child(
            text(format!("{fill_pct:>3}%"))
                .font(t.mono_xs())
                .color(t.text_faint)
                .nowrap(),
        )
}

#[must_use]
pub fn code_block(t: &SonicTokens, lang: &str, body: &str) -> El {
    let mut lines = col().w_full().gap(1.5);
    for (idx, line) in body.lines().enumerate() {
        lines = lines.child(
            row()
                .w_full()
                .gap(10.0)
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
    col()
        .w_full()
        .radius(8.0)
        .continuous_corners()
        .fill(t.code_bg)
        .border(t.hairline_width, t.border_subtle)
        .child(
            row()
                .w_full()
                .px(10.0)
                .py(5.0)
                .justify_between()
                .center_y()
                .border_sides([0.0, 0.0, t.hairline_width, 0.0], t.border_subtle)
                .child(
                    row()
                        .gap(5.0)
                        .center_y()
                        .child(svg_icon(&oc_icons::CODE, 12.0, t.text_faint))
                        .child(text(lang.to_owned()).font(t.mono_xs()).color(t.text_muted)),
                ),
        )
        .child(col().w_full().px(10.0).py(8.0).child(lines))
}
