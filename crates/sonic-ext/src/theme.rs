//! Hot-reloadable declarative themes (`ThemeSheet`) and workspace layouts (`LayoutConfig`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{ExtError, ExtResult};

/// Visual luminance / contrast mode of a theme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ThemeVariant {
    #[default]
    Dark,
    Light,
    HighContrast,
}

impl ThemeVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
            Self::HighContrast => "high_contrast",
        }
    }
}

/// Complete semantic color palette for Sonic's native Rune desktop UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThemePalette {
    pub bg: String,
    pub surface: String,
    pub surface_elevated: String,
    pub border: String,
    pub text: String,
    pub text_muted: String,
    pub accent: String,
    pub accent_secondary: String,
    pub success: String,
    pub warning: String,
    pub danger: String,
    pub code_bg: String,
    pub diff_add: String,
    pub diff_del: String,
}

impl ThemePalette {
    /// Validate that every semantic color slot is a valid `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` hex color.
    pub fn validate(&self) -> ExtResult<()> {
        let slots = [
            ("bg", &self.bg),
            ("surface", &self.surface),
            ("surface_elevated", &self.surface_elevated),
            ("border", &self.border),
            ("text", &self.text),
            ("text_muted", &self.text_muted),
            ("accent", &self.accent),
            ("accent_secondary", &self.accent_secondary),
            ("success", &self.success),
            ("warning", &self.warning),
            ("danger", &self.danger),
            ("code_bg", &self.code_bg),
            ("diff_add", &self.diff_add),
            ("diff_del", &self.diff_del),
        ];
        for (slot, hex) in slots {
            parse_hex_rgba(hex).map_err(|err| {
                ExtError::Validation(format!("palette.{slot} invalid hex color '{hex}': {err}"))
            })?;
        }
        Ok(())
    }
}

/// Typography families and modular font-size scale (in logical pixels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypographyScale {
    pub font_sans: String,
    pub font_mono: String,
    pub xs: f32,
    pub sm: f32,
    pub base: f32,
    pub md: f32,
    pub lg: f32,
    pub xl: f32,
    pub xxl: f32,
    pub display: f32,
    pub line_height: f32,
    pub mono_line_height: f32,
}

impl Default for TypographyScale {
    fn default() -> Self {
        Self {
            font_sans: "Inter".to_string(),
            font_mono: "JetBrains Mono".to_string(),
            xs: 11.0,
            sm: 12.0,
            base: 14.0,
            md: 15.0,
            lg: 18.0,
            xl: 22.0,
            xxl: 28.0,
            display: 36.0,
            line_height: 1.45,
            mono_line_height: 1.4,
        }
    }
}

/// Corner radius tokens (in logical pixels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CornerRadii {
    pub none: f32,
    pub sm: f32,
    pub md: f32,
    pub lg: f32,
    pub xl: f32,
    pub pill: f32,
}

impl Default for CornerRadii {
    fn default() -> Self {
        Self {
            none: 0.0,
            sm: 4.0,
            md: 8.0,
            lg: 12.0,
            xl: 16.0,
            pill: 999.0,
        }
    }
}

/// Spacing scale tokens (in logical pixels).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpacingScale {
    pub xxs: f32,
    pub xs: f32,
    pub sm: f32,
    pub md: f32,
    pub lg: f32,
    pub xl: f32,
    pub xxl: f32,
}

impl Default for SpacingScale {
    fn default() -> Self {
        Self {
            xxs: 2.0,
            xs: 4.0,
            sm: 8.0,
            md: 12.0,
            lg: 16.0,
            xl: 24.0,
            xxl: 32.0,
        }
    }
}

/// GPU shader / compositor visual FX parameters (glass, blur, glow, scanline, motion).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemeEffects {
    pub glass_opacity: f32,
    pub backdrop_blur_px: f32,
    pub glow_radius_px: f32,
    pub glow_intensity: f32,
    pub shadow_elevation: f32,
    #[serde(default)]
    pub scanline_opacity: f32,
    #[serde(default = "default_animation_speed")]
    pub animation_speed: f32,
}

fn default_animation_speed() -> f32 {
    1.0
}

impl Default for ThemeEffects {
    fn default() -> Self {
        Self {
            glass_opacity: 0.86,
            backdrop_blur_px: 14.0,
            glow_radius_px: 18.0,
            glow_intensity: 0.24,
            shadow_elevation: 12.0,
            scanline_opacity: 0.0,
            animation_speed: 1.0,
        }
    }
}

/// Declarative hot-reloadable Sonic theme sheet (supports both TOML and JSON).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThemeSheet {
    pub id: String,
    pub name: String,
    #[serde(default = "default_author")]
    pub author: String,
    #[serde(default)]
    pub variant: ThemeVariant,
    #[serde(default = "default_version")]
    pub version: String,
    pub palette: ThemePalette,
    #[serde(default)]
    pub typography: TypographyScale,
    #[serde(default)]
    pub radii: CornerRadii,
    #[serde(default)]
    pub spacing: SpacingScale,
    #[serde(default)]
    pub effects: ThemeEffects,
}

fn default_author() -> String {
    "Sonic Team".to_string()
}

fn default_version() -> String {
    "1.0.0".to_string()
}

impl ThemeSheet {
    /// Built-in default Obsidian Dark theme.
    pub fn obsidian_dark() -> Self {
        Self {
            id: "obsidian-dark".to_string(),
            name: "Obsidian Dark".to_string(),
            author: default_author(),
            variant: ThemeVariant::Dark,
            version: default_version(),
            palette: ThemePalette {
                bg: "#0B0D12".to_string(),
                surface: "#121620".to_string(),
                surface_elevated: "#1A2030".to_string(),
                border: "#263046".to_string(),
                text: "#E8ECF4".to_string(),
                text_muted: "#8B95A8".to_string(),
                accent: "#38BDF8".to_string(),
                accent_secondary: "#818CF8".to_string(),
                success: "#34D399".to_string(),
                warning: "#FBBF24".to_string(),
                danger: "#F87171".to_string(),
                code_bg: "#0E121B".to_string(),
                diff_add: "#133629".to_string(),
                diff_del: "#3B1820".to_string(),
            },
            typography: TypographyScale::default(),
            radii: CornerRadii::default(),
            spacing: SpacingScale::default(),
            effects: ThemeEffects::default(),
        }
    }

    /// Built-in Alabaster Light theme.
    pub fn alabaster_light() -> Self {
        Self {
            id: "alabaster-light".to_string(),
            name: "Alabaster Light".to_string(),
            author: default_author(),
            variant: ThemeVariant::Light,
            version: default_version(),
            palette: ThemePalette {
                bg: "#F7F6F2".to_string(),
                surface: "#FFFFFF".to_string(),
                surface_elevated: "#EFECE6".to_string(),
                border: "#D8D4CA".to_string(),
                text: "#181A1F".to_string(),
                text_muted: "#5F6672".to_string(),
                accent: "#0284C7".to_string(),
                accent_secondary: "#4F46E5".to_string(),
                success: "#059669".to_string(),
                warning: "#D97706".to_string(),
                danger: "#DC2626".to_string(),
                code_bg: "#F1EFEA".to_string(),
                diff_add: "#DCFCE7".to_string(),
                diff_del: "#FEE2E2".to_string(),
            },
            typography: TypographyScale {
                line_height: 1.5,
                mono_line_height: 1.42,
                ..TypographyScale::default()
            },
            radii: CornerRadii::default(),
            spacing: SpacingScale::default(),
            effects: ThemeEffects {
                glass_opacity: 0.92,
                backdrop_blur_px: 10.0,
                glow_radius_px: 8.0,
                glow_intensity: 0.08,
                shadow_elevation: 6.0,
                scanline_opacity: 0.0,
                animation_speed: 1.0,
            },
        }
    }

    /// Built-in retro CRT Phosphor Amber theme.
    pub fn phosphor_amber() -> Self {
        Self {
            id: "phosphor-amber".to_string(),
            name: "Phosphor Amber".to_string(),
            author: default_author(),
            variant: ThemeVariant::HighContrast,
            version: default_version(),
            palette: ThemePalette {
                bg: "#090703".to_string(),
                surface: "#120E06".to_string(),
                surface_elevated: "#1D160A".to_string(),
                border: "#4A3610".to_string(),
                text: "#FFC952".to_string(),
                text_muted: "#B88728".to_string(),
                accent: "#FFB000".to_string(),
                accent_secondary: "#FF7B00".to_string(),
                success: "#9AE630".to_string(),
                warning: "#FFD000".to_string(),
                danger: "#FF4929".to_string(),
                code_bg: "#0D0A04".to_string(),
                diff_add: "#23300A".to_string(),
                diff_del: "#3A120A".to_string(),
            },
            typography: TypographyScale {
                font_sans: "JetBrains Mono".to_string(),
                font_mono: "JetBrains Mono".to_string(),
                base: 13.5,
                lg: 17.0,
                xl: 21.0,
                xxl: 26.0,
                display: 34.0,
                line_height: 1.4,
                mono_line_height: 1.38,
                ..TypographyScale::default()
            },
            radii: CornerRadii {
                none: 0.0,
                sm: 2.0,
                md: 4.0,
                lg: 6.0,
                xl: 8.0,
                pill: 999.0,
            },
            spacing: SpacingScale::default(),
            effects: ThemeEffects {
                glass_opacity: 0.94,
                backdrop_blur_px: 4.0,
                glow_radius_px: 22.0,
                glow_intensity: 0.42,
                shadow_elevation: 10.0,
                scanline_opacity: 0.14,
                animation_speed: 1.15,
            },
        }
    }

    pub fn from_toml_str(src: &str) -> ExtResult<Self> {
        let sheet: Self = toml::from_str(src)?;
        sheet.validate()?;
        Ok(sheet)
    }

    pub fn from_json_str(src: &str) -> ExtResult<Self> {
        let sheet: Self = serde_json::from_str(src)?;
        sheet.validate()?;
        Ok(sheet)
    }

    pub fn from_path(path: &Path) -> ExtResult<Self> {
        let raw = fs::read_to_string(path).map_err(|e| ExtError::io_path(path, e))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if ext.eq_ignore_ascii_case("json") {
            Self::from_json_str(&raw)
        } else {
            Self::from_toml_str(&raw)
        }
    }

    pub fn to_toml_string(&self) -> ExtResult<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn to_json_string(&self) -> ExtResult<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn validate(&self) -> ExtResult<()> {
        if self.id.trim().is_empty() {
            return Err(ExtError::Validation("theme.id must not be empty".into()));
        }
        if self.name.trim().is_empty() {
            return Err(ExtError::Validation("theme.name must not be empty".into()));
        }
        self.palette.validate()?;
        if self.typography.base <= 0.0 || self.typography.line_height <= 0.0 {
            return Err(ExtError::Validation(
                "theme.typography sizes and line_height must be positive".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.effects.glass_opacity) {
            return Err(ExtError::Validation(
                "theme.effects.glass_opacity must be within 0.0..=1.0".into(),
            ));
        }
        if !(0.0..=1.0).contains(&self.effects.scanline_opacity) {
            return Err(ExtError::Validation(
                "theme.effects.scanline_opacity must be within 0.0..=1.0".into(),
            ));
        }
        Ok(())
    }
}

/// UI whitespace and control sizing density.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UiDensity {
    Compact,
    #[default]
    Comfortable,
    Spacious,
}

impl UiDensity {
    pub fn spacing_multiplier(self) -> f32 {
        match self {
            Self::Compact => 0.82,
            Self::Comfortable => 1.0,
            Self::Spacious => 1.22,
        }
    }
}

/// Fractional pane split ratios across the main Sonic workbench.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitRatios {
    pub left_sidebar: f32,
    pub main_center: f32,
    pub right_inspector: f32,
    pub bottom_dock: f32,
}

impl Default for SplitRatios {
    fn default() -> Self {
        Self {
            left_sidebar: 0.18,
            main_center: 0.56,
            right_inspector: 0.26,
            bottom_dock: 0.24,
        }
    }
}

/// Hot-reloadable workspace layout, dock configuration, and custom keybindings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutConfig {
    pub sidebar_width: f32,
    pub sidebar_visible: bool,
    #[serde(default = "default_true")]
    pub inspector_visible: bool,
    #[serde(default)]
    pub bottom_dock_visible: bool,
    #[serde(default = "default_route")]
    pub active_route: String,
    #[serde(default = "default_dock_panels")]
    pub active_dock_panels: Vec<String>,
    #[serde(default)]
    pub split_ratios: SplitRatios,
    #[serde(default = "default_inspector_tab")]
    pub right_inspector_tab: String,
    #[serde(default = "default_font_scale")]
    pub font_scale: f32,
    #[serde(default)]
    pub density: UiDensity,
    #[serde(default = "default_keybindings")]
    pub keybindings: BTreeMap<String, String>,
}

fn default_true() -> bool {
    true
}

fn default_route() -> String {
    "chat".to_string()
}

fn default_dock_panels() -> Vec<String> {
    vec![
        "chat".to_string(),
        "worktrees".to_string(),
        "terminal".to_string(),
        "telemetry".to_string(),
    ]
}

fn default_inspector_tab() -> String {
    "telemetry".to_string()
}

fn default_font_scale() -> f32 {
    1.0
}

pub fn default_keybindings() -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    map.insert("command_palette".to_string(), "Ctrl+K".to_string());
    map.insert("new_session".to_string(), "Ctrl+N".to_string());
    map.insert("toggle_sidebar".to_string(), "Ctrl+B".to_string());
    map.insert("toggle_inspector".to_string(), "Ctrl+I".to_string());
    map.insert("toggle_terminal".to_string(), "Ctrl+J".to_string());
    map.insert("focus_composer".to_string(), "Ctrl+L".to_string());
    map.insert("cycle_theme".to_string(), "Ctrl+Shift+T".to_string());
    map
}

impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            sidebar_width: 260.0,
            sidebar_visible: true,
            inspector_visible: true,
            bottom_dock_visible: false,
            active_route: default_route(),
            active_dock_panels: default_dock_panels(),
            split_ratios: SplitRatios::default(),
            right_inspector_tab: default_inspector_tab(),
            font_scale: default_font_scale(),
            density: UiDensity::Comfortable,
            keybindings: default_keybindings(),
        }
    }
}

impl LayoutConfig {
    pub fn from_toml_str(src: &str) -> ExtResult<Self> {
        let cfg: Self = toml::from_str(src)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_json_str(src: &str) -> ExtResult<Self> {
        let cfg: Self = serde_json::from_str(src)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn from_path(path: &Path) -> ExtResult<Self> {
        let raw = fs::read_to_string(path).map_err(|e| ExtError::io_path(path, e))?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if ext.eq_ignore_ascii_case("json") {
            Self::from_json_str(&raw)
        } else {
            Self::from_toml_str(&raw)
        }
    }

    pub fn to_toml_string(&self) -> ExtResult<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn validate(&self) -> ExtResult<()> {
        if !(120.0..=900.0).contains(&self.sidebar_width) {
            return Err(ExtError::Validation(
                "layout.sidebar_width must be between 120.0 and 900.0".into(),
            ));
        }
        if !(0.5..=2.5).contains(&self.font_scale) {
            return Err(ExtError::Validation(
                "layout.font_scale must be between 0.5 and 2.5".into(),
            ));
        }
        if self.split_ratios.main_center <= 0.05 {
            return Err(ExtError::Validation(
                "layout.split_ratios.main_center must be > 0.05".into(),
            ));
        }
        Ok(())
    }
}

/// Parse `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA` into `[r, g, b, a]` bytes.
pub fn parse_hex_rgba(input: &str) -> Result<[u8; 4], String> {
    let trimmed = input.trim();
    let hex = trimmed
        .strip_prefix('#')
        .ok_or_else(|| "missing leading '#'".to_string())?;
    match hex.len() {
        3 => {
            let r = parse_nibble(hex.as_bytes()[0])? * 17;
            let g = parse_nibble(hex.as_bytes()[1])? * 17;
            let b = parse_nibble(hex.as_bytes()[2])? * 17;
            Ok([r, g, b, 255])
        }
        4 => {
            let r = parse_nibble(hex.as_bytes()[0])? * 17;
            let g = parse_nibble(hex.as_bytes()[1])? * 17;
            let b = parse_nibble(hex.as_bytes()[2])? * 17;
            let a = parse_nibble(hex.as_bytes()[3])? * 17;
            Ok([r, g, b, a])
        }
        6 => {
            let r = u8::from_str_radix(&hex[0..2], 16).map_err(|e| e.to_string())?;
            let g = u8::from_str_radix(&hex[2..4], 16).map_err(|e| e.to_string())?;
            let b = u8::from_str_radix(&hex[4..6], 16).map_err(|e| e.to_string())?;
            Ok([r, g, b, 255])
        }
        8 => {
            let r = u8::from_str_radix(&hex[0..2], 16).map_err(|e| e.to_string())?;
            let g = u8::from_str_radix(&hex[2..4], 16).map_err(|e| e.to_string())?;
            let b = u8::from_str_radix(&hex[4..6], 16).map_err(|e| e.to_string())?;
            let a = u8::from_str_radix(&hex[6..8], 16).map_err(|e| e.to_string())?;
            Ok([r, g, b, a])
        }
        other => Err(format!("expected 3, 4, 6, or 8 hex digits, got {other}")),
    }
}

fn parse_nibble(byte: u8) -> Result<u8, String> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(format!("invalid hex digit '{}'", char::from(byte))),
    }
}
