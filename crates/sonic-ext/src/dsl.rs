//! Declarative Rune UI Component DSL (`UiNodeSpec`) with style tokens, action IDs,
//! and reactive state/telemetry/theme bindings.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{ExtError, ExtResult};
use crate::theme::ThemeSheet;

/// Semantic spacing token mapped onto `ThemeSheet::spacing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpacingToken {
    None,
    Xxs,
    Xs,
    Sm,
    #[default]
    Md,
    Lg,
    Xl,
    Xxl,
}

/// Semantic corner-radius token mapped onto `ThemeSheet::radii`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RadiusToken {
    None,
    Sm,
    #[default]
    Md,
    Lg,
    Xl,
    Pill,
}

/// Semantic background surface token mapped onto `ThemeSheet::palette`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceToken {
    #[default]
    Transparent,
    Bg,
    Surface,
    SurfaceElevated,
    CodeBg,
    AccentSubtle,
    DangerSubtle,
}

/// Semantic foreground / accent / status tone token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ToneToken {
    #[default]
    Default,
    Muted,
    Accent,
    AccentSecondary,
    Success,
    Warning,
    Danger,
}

/// Typography size token mapped onto `ThemeSheet::typography`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TextSizeToken {
    Xs,
    Sm,
    #[default]
    Base,
    Md,
    Lg,
    Xl,
    Xxl,
    Display,
}

/// Font weight token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FontWeight {
    #[default]
    Regular,
    Medium,
    Semibold,
    Bold,
}

/// Cross-axis alignment in `Row` / `Col`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AlignItems {
    #[default]
    Stretch,
    Start,
    Center,
    End,
}

/// Main-axis distribution in `Row` / `Col`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum JustifyContent {
    #[default]
    Start,
    Center,
    End,
    SpaceBetween,
    SpaceAround,
}

/// Visual button emphasis style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ButtonVariant {
    Primary,
    #[default]
    Secondary,
    Ghost,
    Danger,
}

/// Axis orientation for `Divider` and `Scroll`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Orientation {
    #[default]
    Horizontal,
    Vertical,
}

/// Shared layout & visual style modifiers attached to any `UiNodeSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct StyleSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding: Option<SpacingToken>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub radius: Option<RadiusToken>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bg: Option<SurfaceToken>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub border: Option<ToneToken>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flex: Option<f32>,
    /// Optional reactive boolean binding path; when bound to `false`, the node is omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_bind: Option<String>,
}

/// Declarative UI tree rendered natively in Rune by `sonic-app`.
///
/// Supports JSON and TOML serialization as well as direct generation from Rhai scripts,
/// WASM plugins, and `ui.register_panel` / `ui.update_panel` agent tool calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UiNodeSpec {
    Row {
        #[serde(default)]
        children: Vec<UiNodeSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gap: Option<SpacingToken>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        align: Option<AlignItems>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        justify: Option<JustifyContent>,
        #[serde(default)]
        wrap: bool,
        #[serde(default)]
        style: StyleSpec,
    },
    Col {
        #[serde(default)]
        children: Vec<UiNodeSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        gap: Option<SpacingToken>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        align: Option<AlignItems>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        justify: Option<JustifyContent>,
        #[serde(default)]
        style: StyleSpec,
    },
    Card {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        subtitle: Option<String>,
        #[serde(default)]
        children: Vec<UiNodeSpec>,
        #[serde(default)]
        elevated: bool,
        #[serde(default)]
        style: StyleSpec,
    },
    Text {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size: Option<TextSizeToken>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<ToneToken>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        weight: Option<FontWeight>,
        #[serde(default)]
        monospace: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        style: StyleSpec,
    },
    Metric {
        label: String,
        value: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        delta: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<ToneToken>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        style: StyleSpec,
    },
    #[serde(alias = "progress")]
    ProgressBar {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default)]
        value: f64,
        #[serde(default = "default_progress_max")]
        max: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<ToneToken>,
        #[serde(default = "default_true")]
        show_percentage: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        style: StyleSpec,
    },
    Sparkline {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default)]
        points: Vec<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        min: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tone: Option<ToneToken>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        style: StyleSpec,
    },
    Button {
        label: String,
        action_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        payload: Option<Value>,
        #[serde(default)]
        variant: ButtonVariant,
        #[serde(default)]
        disabled: bool,
        #[serde(default)]
        style: StyleSpec,
    },
    Toggle {
        label: String,
        #[serde(default)]
        checked: bool,
        action_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        disabled: bool,
        #[serde(default)]
        style: StyleSpec,
    },
    Input {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        placeholder: Option<String>,
        #[serde(default)]
        value: String,
        action_id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        multiline: bool,
        #[serde(default)]
        style: StyleSpec,
    },
    Badge {
        label: String,
        #[serde(default)]
        tone: ToneToken,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        style: StyleSpec,
    },
    #[serde(alias = "code")]
    CodeBlock {
        code: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        language: Option<String>,
        #[serde(default)]
        show_line_numbers: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        style: StyleSpec,
    },
    Table {
        #[serde(default)]
        headers: Vec<String>,
        #[serde(default)]
        rows: Vec<Vec<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
        #[serde(default)]
        style: StyleSpec,
    },
    Divider {
        #[serde(default)]
        orientation: Orientation,
        #[serde(default)]
        style: StyleSpec,
    },
    Scroll {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_height: Option<f32>,
        #[serde(default = "default_vertical_orientation")]
        orientation: Orientation,
        #[serde(default)]
        children: Vec<UiNodeSpec>,
        #[serde(default)]
        style: StyleSpec,
    },
    Spacer {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        flex: Option<f32>,
    },
}

fn default_progress_max() -> f64 {
    100.0
}

fn default_true() -> bool {
    true
}

fn default_vertical_orientation() -> Orientation {
    Orientation::Vertical
}

impl UiNodeSpec {
    pub fn from_json_str(src: &str) -> ExtResult<Self> {
        Ok(serde_json::from_str(src)?)
    }

    pub fn from_toml_str(src: &str) -> ExtResult<Self> {
        Ok(toml::from_str(src)?)
    }

    pub fn to_json_string(&self) -> ExtResult<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn row(children: Vec<UiNodeSpec>) -> Self {
        Self::Row {
            children,
            gap: Some(SpacingToken::Sm),
            align: None,
            justify: None,
            wrap: false,
            style: StyleSpec::default(),
        }
    }

    pub fn col(children: Vec<UiNodeSpec>) -> Self {
        Self::Col {
            children,
            gap: Some(SpacingToken::Sm),
            align: None,
            justify: None,
            style: StyleSpec::default(),
        }
    }

    pub fn card(title: impl Into<String>, children: Vec<UiNodeSpec>) -> Self {
        Self::Card {
            title: Some(title.into()),
            subtitle: None,
            children,
            elevated: false,
            style: StyleSpec::default(),
        }
    }

    pub fn text(content: impl Into<String>) -> Self {
        Self::Text {
            text: content.into(),
            size: None,
            tone: None,
            weight: None,
            monospace: false,
            bind: None,
            style: StyleSpec::default(),
        }
    }

    pub fn metric(label: impl Into<String>, value: impl Into<String>) -> Self {
        Self::Metric {
            label: label.into(),
            value: value.into(),
            unit: None,
            delta: None,
            tone: None,
            bind: None,
            style: StyleSpec::default(),
        }
    }

    pub fn button(label: impl Into<String>, action_id: impl Into<String>) -> Self {
        Self::Button {
            label: label.into(),
            action_id: action_id.into(),
            payload: None,
            variant: ButtonVariant::Secondary,
            disabled: false,
            style: StyleSpec::default(),
        }
    }

    pub fn badge(label: impl Into<String>, tone: ToneToken) -> Self {
        Self::Badge {
            label: label.into(),
            tone,
            bind: None,
            style: StyleSpec::default(),
        }
    }

    pub fn progress_bar(label: Option<String>, value: f64, max: f64) -> Self {
        Self::ProgressBar {
            label,
            value,
            max,
            tone: None,
            show_percentage: true,
            bind: None,
            style: StyleSpec::default(),
        }
    }

    pub fn sparkline(label: Option<String>, points: Vec<f64>) -> Self {
        Self::Sparkline {
            label,
            points,
            min: None,
            max: None,
            tone: None,
            bind: None,
            style: StyleSpec::default(),
        }
    }

    /// Count total nodes in this UI component subtree.
    pub fn node_count(&self) -> usize {
        match self {
            Self::Row { children, .. }
            | Self::Col { children, .. }
            | Self::Card { children, .. }
            | Self::Scroll { children, .. } => {
                1 + children.iter().map(Self::node_count).sum::<usize>()
            }
            _ => 1,
        }
    }

    /// Collect all interactive `action_id`s declared in this subtree.
    pub fn collect_action_ids(&self) -> Vec<String> {
        let mut out = Vec::new();
        self.collect_actions_into(&mut out);
        out
    }

    fn collect_actions_into(&self, out: &mut Vec<String>) {
        match self {
            Self::Button { action_id, .. }
            | Self::Toggle { action_id, .. }
            | Self::Input { action_id, .. } => out.push(action_id.clone()),
            Self::Row { children, .. }
            | Self::Col { children, .. }
            | Self::Card { children, .. }
            | Self::Scroll { children, .. } => {
                for child in children {
                    child.collect_actions_into(out);
                }
            }
            _ => {}
        }
    }

    /// Collect `(action_id, bind_path, kind)` triples for declarative reactive controls.
    pub fn find_binding_for_action(&self, target_action: &str) -> Option<(String, &'static str)> {
        match self {
            Self::Toggle {
                action_id,
                bind: Some(bind),
                ..
            } if action_id == target_action => Some((bind.clone(), "toggle")),
            Self::Input {
                action_id,
                bind: Some(bind),
                ..
            } if action_id == target_action => Some((bind.clone(), "input")),
            Self::Row { children, .. }
            | Self::Col { children, .. }
            | Self::Card { children, .. }
            | Self::Scroll { children, .. } => {
                for child in children {
                    if let Some(found) = child.find_binding_for_action(target_action) {
                        return Some(found);
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Validate structural invariants (finite numbers, non-empty `action_id`s on interactive widgets).
    pub fn validate(&self) -> ExtResult<()> {
        match self {
            Self::Button { action_id, .. }
            | Self::Toggle { action_id, .. }
            | Self::Input { action_id, .. } => {
                if action_id.trim().is_empty() {
                    return Err(ExtError::Validation(
                        "interactive UiNodeSpec requires a non-empty action_id".into(),
                    ));
                }
            }
            Self::ProgressBar { value, max, .. } => {
                if !value.is_finite() || !max.is_finite() || *max <= 0.0 {
                    return Err(ExtError::Validation(
                        "progress_bar requires finite value and max > 0".into(),
                    ));
                }
            }
            Self::Sparkline { points, .. } => {
                if points.iter().any(|p| !p.is_finite()) {
                    return Err(ExtError::Validation(
                        "sparkline points must all be finite numbers".into(),
                    ));
                }
            }
            Self::Row { children, .. }
            | Self::Col { children, .. }
            | Self::Card { children, .. }
            | Self::Scroll { children, .. } => {
                for child in children {
                    child.validate()?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Resolve all reactive `bind` paths, `visible_bind` predicates, and `{{...}}` string templates.
    pub fn resolve(&self, ctx: &BindingContext<'_>) -> Self {
        self.resolve_inner(ctx).unwrap_or(Self::Spacer {
            size: Some(0.0),
            flex: None,
        })
    }

    fn is_visible(&self, ctx: &BindingContext<'_>) -> bool {
        let vis_bind = match self {
            Self::Row { style, .. }
            | Self::Col { style, .. }
            | Self::Card { style, .. }
            | Self::Text { style, .. }
            | Self::Metric { style, .. }
            | Self::ProgressBar { style, .. }
            | Self::Sparkline { style, .. }
            | Self::Button { style, .. }
            | Self::Toggle { style, .. }
            | Self::Input { style, .. }
            | Self::Badge { style, .. }
            | Self::CodeBlock { style, .. }
            | Self::Table { style, .. }
            | Self::Divider { style, .. }
            | Self::Scroll { style, .. } => style.visible_bind.as_deref(),
            Self::Spacer { .. } => None,
        };
        if let Some(path) = vis_bind {
            let negated = path.strip_prefix('!');
            let lookup_path = negated.unwrap_or(path).trim();
            let truthy = ctx
                .lookup(lookup_path)
                .is_some_and(|val| value_is_truthy(&val));
            if negated.is_some() { !truthy } else { truthy }
        } else {
            true
        }
    }

    fn resolve_inner(&self, ctx: &BindingContext<'_>) -> Option<Self> {
        if !self.is_visible(ctx) {
            return None;
        }
        let resolved = match self {
            Self::Row {
                children,
                gap,
                align,
                justify,
                wrap,
                style,
            } => Self::Row {
                children: children
                    .iter()
                    .filter_map(|c| c.resolve_inner(ctx))
                    .collect(),
                gap: *gap,
                align: *align,
                justify: *justify,
                wrap: *wrap,
                style: style.clone(),
            },
            Self::Col {
                children,
                gap,
                align,
                justify,
                style,
            } => Self::Col {
                children: children
                    .iter()
                    .filter_map(|c| c.resolve_inner(ctx))
                    .collect(),
                gap: *gap,
                align: *align,
                justify: *justify,
                style: style.clone(),
            },
            Self::Card {
                title,
                subtitle,
                children,
                elevated,
                style,
            } => Self::Card {
                title: title.as_ref().map(|t| ctx.interpolate(t)),
                subtitle: subtitle.as_ref().map(|s| ctx.interpolate(s)),
                children: children
                    .iter()
                    .filter_map(|c| c.resolve_inner(ctx))
                    .collect(),
                elevated: *elevated,
                style: style.clone(),
            },
            Self::Text {
                text,
                size,
                tone,
                weight,
                monospace,
                bind,
                style,
            } => {
                let bound_text = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .map(|v| value_to_display_string(&v))
                    .unwrap_or_else(|| ctx.interpolate(text));
                Self::Text {
                    text: bound_text,
                    size: *size,
                    tone: *tone,
                    weight: *weight,
                    monospace: *monospace,
                    bind: bind.clone(),
                    style: style.clone(),
                }
            }
            Self::Metric {
                label,
                value,
                unit,
                delta,
                tone,
                bind,
                style,
            } => {
                let bound_value = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .map(|v| value_to_display_string(&v))
                    .unwrap_or_else(|| ctx.interpolate(value));
                Self::Metric {
                    label: ctx.interpolate(label),
                    value: bound_value,
                    unit: unit.as_ref().map(|u| ctx.interpolate(u)),
                    delta: delta.as_ref().map(|d| ctx.interpolate(d)),
                    tone: *tone,
                    bind: bind.clone(),
                    style: style.clone(),
                }
            }
            Self::ProgressBar {
                label,
                value,
                max,
                tone,
                show_percentage,
                bind,
                style,
            } => {
                let bound_val = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(*value);
                Self::ProgressBar {
                    label: label.as_ref().map(|l| ctx.interpolate(l)),
                    value: bound_val,
                    max: *max,
                    tone: *tone,
                    show_percentage: *show_percentage,
                    bind: bind.clone(),
                    style: style.clone(),
                }
            }
            Self::Sparkline {
                label,
                points,
                min,
                max,
                tone,
                bind,
                style,
            } => {
                let bound_points = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .and_then(|v| {
                        v.as_array()
                            .map(|arr| arr.iter().filter_map(Value::as_f64).collect::<Vec<f64>>())
                    })
                    .unwrap_or_else(|| points.clone());
                Self::Sparkline {
                    label: label.as_ref().map(|l| ctx.interpolate(l)),
                    points: bound_points,
                    min: *min,
                    max: *max,
                    tone: *tone,
                    bind: bind.clone(),
                    style: style.clone(),
                }
            }
            Self::Button {
                label,
                action_id,
                payload,
                variant,
                disabled,
                style,
            } => Self::Button {
                label: ctx.interpolate(label),
                action_id: action_id.clone(),
                payload: payload.clone(),
                variant: *variant,
                disabled: *disabled,
                style: style.clone(),
            },
            Self::Toggle {
                label,
                checked,
                action_id,
                bind,
                disabled,
                style,
            } => {
                let bound_checked = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .map(|v| value_is_truthy(&v))
                    .unwrap_or(*checked);
                Self::Toggle {
                    label: ctx.interpolate(label),
                    checked: bound_checked,
                    action_id: action_id.clone(),
                    bind: bind.clone(),
                    disabled: *disabled,
                    style: style.clone(),
                }
            }
            Self::Input {
                label,
                placeholder,
                value,
                action_id,
                bind,
                multiline,
                style,
            } => {
                let bound_value = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .map(|v| value_to_display_string(&v))
                    .unwrap_or_else(|| ctx.interpolate(value));
                Self::Input {
                    label: label.as_ref().map(|l| ctx.interpolate(l)),
                    placeholder: placeholder.as_ref().map(|p| ctx.interpolate(p)),
                    value: bound_value,
                    action_id: action_id.clone(),
                    bind: bind.clone(),
                    multiline: *multiline,
                    style: style.clone(),
                }
            }
            Self::Badge {
                label,
                tone,
                bind,
                style,
            } => {
                let bound_label = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .map(|v| value_to_display_string(&v))
                    .unwrap_or_else(|| ctx.interpolate(label));
                Self::Badge {
                    label: bound_label,
                    tone: *tone,
                    bind: bind.clone(),
                    style: style.clone(),
                }
            }
            Self::CodeBlock {
                code,
                language,
                show_line_numbers,
                bind,
                style,
            } => {
                let bound_code = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .map(|v| value_to_display_string(&v))
                    .unwrap_or_else(|| ctx.interpolate(code));
                Self::CodeBlock {
                    code: bound_code,
                    language: language.clone(),
                    show_line_numbers: *show_line_numbers,
                    bind: bind.clone(),
                    style: style.clone(),
                }
            }
            Self::Table {
                headers,
                rows,
                bind,
                style,
            } => {
                let bound_rows = bind
                    .as_deref()
                    .and_then(|p| ctx.lookup(p))
                    .and_then(|v| {
                        v.as_array().map(|outer| {
                            outer
                                .iter()
                                .filter_map(|row| {
                                    row.as_array().map(|cells| {
                                        cells.iter().map(value_to_display_string).collect()
                                    })
                                })
                                .collect()
                        })
                    })
                    .unwrap_or_else(|| {
                        rows.iter()
                            .map(|r| r.iter().map(|c| ctx.interpolate(c)).collect())
                            .collect()
                    });
                Self::Table {
                    headers: headers.iter().map(|h| ctx.interpolate(h)).collect(),
                    rows: bound_rows,
                    bind: bind.clone(),
                    style: style.clone(),
                }
            }
            Self::Divider { orientation, style } => Self::Divider {
                orientation: *orientation,
                style: style.clone(),
            },
            Self::Scroll {
                max_height,
                orientation,
                children,
                style,
            } => Self::Scroll {
                max_height: *max_height,
                orientation: *orientation,
                children: children
                    .iter()
                    .filter_map(|c| c.resolve_inner(ctx))
                    .collect(),
                style: style.clone(),
            },
            Self::Spacer { size, flex } => Self::Spacer {
                size: *size,
                flex: *flex,
            },
        };
        Some(resolved)
    }
}

/// Self-contained engine + session telemetry snapshot exposed to declarative bindings,
/// Rhai scripts, and capability-gated WASM plugins.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtTelemetry {
    pub timestamp_us: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub ram_cache_bytes: u64,
    pub nvme_bytes_read: u64,
    pub nvme_read_ops: u64,
    pub nvme_bandwidth_gbps: f64,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub mtp_acceptance_rate: f64,
    pub mtp_speedup: f64,
    pub kv_pages_vram: u32,
    pub kv_pages_ram: u32,
    pub kv_pages_nvme: u32,
    pub kv_pages_total: u32,
    pub active_sequences: u32,
    pub cuda_graph_hits: u32,
    pub gpu_temp_c: u32,
    pub gpu_util_pct: u32,
    pub tier_mode: String,
    pub kv_dtype: String,
    pub model_loaded: bool,
    pub mmproj_loaded: bool,
    pub mtp_loaded: bool,
    pub session_tokens_used: u64,
    pub session_token_budget: u64,
}

impl Default for ExtTelemetry {
    fn default() -> Self {
        Self {
            timestamp_us: 0,
            vram_used_bytes: 0,
            vram_total_bytes: 8 * 1024 * 1024 * 1024, // 8 GiB reference RTX 4060
            ram_cache_bytes: 0,
            nvme_bytes_read: 0,
            nvme_read_ops: 0,
            nvme_bandwidth_gbps: 0.0,
            prefill_tok_per_sec: 0.0,
            decode_tok_per_sec: 0.0,
            mtp_acceptance_rate: 0.0,
            mtp_speedup: 1.0,
            kv_pages_vram: 0,
            kv_pages_ram: 0,
            kv_pages_nvme: 0,
            kv_pages_total: 0,
            active_sequences: 0,
            cuda_graph_hits: 0,
            gpu_temp_c: 0,
            gpu_util_pct: 0,
            tier_mode: "auto".to_string(),
            kv_dtype: "f16".to_string(),
            model_loaded: false,
            mmproj_loaded: false,
            mtp_loaded: false,
            session_tokens_used: 0,
            session_token_budget: 32_768,
        }
    }
}

impl ExtTelemetry {
    pub fn vram_used_gb(&self) -> f64 {
        self.vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn vram_total_gb(&self) -> f64 {
        self.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn vram_pct(&self) -> f64 {
        if self.vram_total_bytes == 0 {
            0.0
        } else {
            (self.vram_used_bytes as f64 / self.vram_total_bytes as f64) * 100.0
        }
    }

    pub fn token_budget_pct(&self) -> f64 {
        if self.session_token_budget == 0 {
            0.0
        } else {
            (self.session_tokens_used as f64 / self.session_token_budget as f64) * 100.0
        }
    }

    /// Serialize telemetry along with derived convenience fields (`vram_used_gb`, `vram_pct`, `token_budget_pct`).
    pub fn to_json_value(&self) -> Value {
        let mut val = serde_json::to_value(self).unwrap_or(Value::Null);
        if let Some(obj) = val.as_object_mut() {
            obj.insert("vram_used_gb".into(), Value::from(self.vram_used_gb()));
            obj.insert("vram_total_gb".into(), Value::from(self.vram_total_gb()));
            obj.insert("vram_pct".into(), Value::from(self.vram_pct()));
            obj.insert(
                "token_budget_pct".into(),
                Value::from(self.token_budget_pct()),
            );
        }
        val
    }
}

/// Evaluation context for resolving declarative `UiNodeSpec` bindings (`telemetry.*`, `state.*`, `theme.*`).
pub struct BindingContext<'a> {
    pub telemetry: &'a ExtTelemetry,
    pub state: &'a BTreeMap<String, Value>,
    pub theme: &'a ThemeSheet,
    telemetry_json: Value,
    theme_json: Value,
}

impl<'a> BindingContext<'a> {
    pub fn new(
        telemetry: &'a ExtTelemetry,
        state: &'a BTreeMap<String, Value>,
        theme: &'a ThemeSheet,
    ) -> Self {
        Self {
            telemetry,
            state,
            theme,
            telemetry_json: telemetry.to_json_value(),
            theme_json: serde_json::to_value(theme).unwrap_or(Value::Null),
        }
    }

    /// Look up a dotted path such as `state.custom_focus`, `telemetry.decode_tok_per_sec`, or `theme.name`.
    pub fn lookup(&self, path: &str) -> Option<Value> {
        let trimmed = path.trim();
        if let Some(rest) = trimmed.strip_prefix("state.") {
            lookup_in_state(self.state, rest)
        } else if let Some(rest) = trimmed.strip_prefix("telemetry.") {
            lookup_json_path(&self.telemetry_json, rest)
        } else if let Some(rest) = trimmed.strip_prefix("theme.") {
            lookup_json_path(&self.theme_json, rest)
        } else {
            lookup_in_state(self.state, trimmed)
        }
    }

    /// Replace `{{path.to.field}}` placeholders in `template` with live string values.
    pub fn interpolate(&self, template: &str) -> String {
        if !template.contains("{{") {
            return template.to_string();
        }
        let mut out = String::with_capacity(template.len());
        let mut rest = template;
        while let Some(start) = rest.find("{{") {
            out.push_str(&rest[..start]);
            let after_open = &rest[start + 2..];
            if let Some(end) = after_open.find("}}") {
                let expr = after_open[..end].trim();
                if let Some(val) = self.lookup(expr) {
                    out.push_str(&value_to_display_string(&val));
                } else {
                    out.push_str("{{");
                    out.push_str(expr);
                    out.push_str("}}");
                }
                rest = &after_open[end + 2..];
            } else {
                out.push_str(&rest[start..]);
                return out;
            }
        }
        out.push_str(rest);
        out
    }
}

fn lookup_in_state(state: &BTreeMap<String, Value>, path: &str) -> Option<Value> {
    if let Some(direct) = state.get(path) {
        return Some(direct.clone());
    }
    let (head, tail) = path.split_once('.')?;
    let root = state.get(head)?;
    lookup_json_path(root, tail)
}

fn lookup_json_path(root: &Value, path: &str) -> Option<Value> {
    let mut cur = root;
    for seg in path.split('.') {
        match cur {
            Value::Object(map) => {
                cur = map.get(seg)?;
            }
            Value::Array(arr) => {
                let idx: usize = seg.parse().ok()?;
                cur = arr.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(cur.clone())
}

fn value_is_truthy(val: &Value) -> bool {
    match val {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty() && !s.eq_ignore_ascii_case("false"),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn value_to_display_string(val: &Value) -> String {
    match val {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else if let Some(f) = n.as_f64() {
                if (f - f.round()).abs() < 1e-9 {
                    format!("{f:.0}")
                } else {
                    format!("{f:.2}")
                }
            } else {
                n.to_string()
            }
        }
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}
