//! First-class `ui.*` Agent Control Toolset (`UiController`, typed commands, and
//! OpenAI / Anthropic JSON Schema tool definitions).

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::dsl::UiNodeSpec;
use crate::error::{ExtError, ExtResult};
use crate::theme::{SplitRatios, ThemeSheet, ThemeVariant, UiDensity};

/// Target dock / region where a custom UI panel is mounted in Sonic's workbench.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PanelSlot {
    Sidebar,
    #[default]
    Inspector,
    BottomDock,
    Main,
    Modal,
}

/// Origin layer that produced a `CustomPanelView`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanelSourceKind {
    AgentControl,
    DeclarativePlugin,
    RhaiPlugin,
    WasmPlugin,
}

/// Live resolved custom panel view ready for `sonic-app` to render natively in Rune.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomPanelView {
    pub panel_id: String,
    pub plugin_id: Option<String>,
    pub title: String,
    pub slot: PanelSlot,
    pub order: i32,
    pub source_kind: PanelSourceKind,
    pub root: UiNodeSpec,
}

/// Structured result returned from executing any `ui.*` agent control tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiToolOutput {
    pub success: bool,
    pub tool: String,
    pub summary: String,
    pub data: Value,
}

impl UiToolOutput {
    pub fn ok(tool: impl Into<String>, summary: impl Into<String>, data: Value) -> Self {
        Self {
            success: true,
            tool: tool.into(),
            summary: summary.into(),
            data,
        }
    }
}

/// Provider-agnostic tool schema convertible to OpenAI and Anthropic function/tool definitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters_schema: Value,
}

impl UiToolDefinition {
    /// Format as an OpenAI `/v1/chat/completions` `tools` array item.
    pub fn to_openai_tool(&self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            }
        })
    }

    /// Format as an Anthropic `/v1/messages` `tools` array item.
    pub fn to_anthropic_tool(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters_schema,
        })
    }
}

/// Partial semantic color overrides accepted by `ui.create_theme`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThemePalettePatch {
    pub bg: Option<String>,
    pub surface: Option<String>,
    pub surface_elevated: Option<String>,
    pub border: Option<String>,
    pub text: Option<String>,
    pub text_muted: Option<String>,
    pub accent: Option<String>,
    pub accent_secondary: Option<String>,
    pub success: Option<String>,
    pub warning: Option<String>,
    pub danger: Option<String>,
    pub code_bg: Option<String>,
    pub diff_add: Option<String>,
    pub diff_del: Option<String>,
}

/// Request payload for `ui.create_theme`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CreateThemeRequest {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub variant: Option<ThemeVariant>,
    #[serde(default)]
    pub base_theme_id: Option<String>,
    #[serde(default)]
    pub palette: ThemePalettePatch,
    #[serde(default)]
    pub font_sans: Option<String>,
    #[serde(default)]
    pub font_mono: Option<String>,
    #[serde(default)]
    pub glass_opacity: Option<f32>,
    #[serde(default)]
    pub backdrop_blur_px: Option<f32>,
    #[serde(default)]
    pub glow_radius_px: Option<f32>,
    #[serde(default)]
    pub glow_intensity: Option<f32>,
    #[serde(default)]
    pub scanline_opacity: Option<f32>,
    #[serde(default = "default_true")]
    pub activate: bool,
    #[serde(default)]
    pub persist: bool,
}

impl CreateThemeRequest {
    /// Materialize a validated `ThemeSheet` by applying overrides atop `base`.
    pub fn build_from_base(&self, base: &ThemeSheet) -> ExtResult<ThemeSheet> {
        let mut sheet = base.clone();
        sheet.id = self.id.clone();
        sheet.name = self.name.clone();
        sheet.author = "Sonic Agent".to_string();
        if let Some(variant) = self.variant {
            sheet.variant = variant;
        }
        let p = &self.palette;
        if let Some(v) = &p.bg {
            sheet.palette.bg = v.clone();
        }
        if let Some(v) = &p.surface {
            sheet.palette.surface = v.clone();
        }
        if let Some(v) = &p.surface_elevated {
            sheet.palette.surface_elevated = v.clone();
        }
        if let Some(v) = &p.border {
            sheet.palette.border = v.clone();
        }
        if let Some(v) = &p.text {
            sheet.palette.text = v.clone();
        }
        if let Some(v) = &p.text_muted {
            sheet.palette.text_muted = v.clone();
        }
        if let Some(v) = &p.accent {
            sheet.palette.accent = v.clone();
        }
        if let Some(v) = &p.accent_secondary {
            sheet.palette.accent_secondary = v.clone();
        }
        if let Some(v) = &p.success {
            sheet.palette.success = v.clone();
        }
        if let Some(v) = &p.warning {
            sheet.palette.warning = v.clone();
        }
        if let Some(v) = &p.danger {
            sheet.palette.danger = v.clone();
        }
        if let Some(v) = &p.code_bg {
            sheet.palette.code_bg = v.clone();
        }
        if let Some(v) = &p.diff_add {
            sheet.palette.diff_add = v.clone();
        }
        if let Some(v) = &p.diff_del {
            sheet.palette.diff_del = v.clone();
        }
        if let Some(font_sans) = &self.font_sans {
            sheet.typography.font_sans = font_sans.clone();
        }
        if let Some(font_mono) = &self.font_mono {
            sheet.typography.font_mono = font_mono.clone();
        }
        if let Some(glass) = self.glass_opacity {
            sheet.effects.glass_opacity = glass;
        }
        if let Some(blur) = self.backdrop_blur_px {
            sheet.effects.backdrop_blur_px = blur;
        }
        if let Some(radius) = self.glow_radius_px {
            sheet.effects.glow_radius_px = radius;
        }
        if let Some(intensity) = self.glow_intensity {
            sheet.effects.glow_intensity = intensity;
        }
        if let Some(scanline) = self.scanline_opacity {
            sheet.effects.scanline_opacity = scanline;
        }
        sheet.validate()?;
        Ok(sheet)
    }
}

/// Partial layout mutation accepted by `ui.set_layout`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LayoutPatch {
    pub sidebar_width: Option<f32>,
    pub sidebar_visible: Option<bool>,
    pub inspector_visible: Option<bool>,
    pub bottom_dock_visible: Option<bool>,
    pub active_route: Option<String>,
    pub active_dock_panels: Option<Vec<String>>,
    pub split_ratios: Option<SplitRatios>,
    pub right_inspector_tab: Option<String>,
    pub font_scale: Option<f32>,
    pub density: Option<UiDensity>,
    pub keybindings: Option<BTreeMap<String, String>>,
}

/// Request payload for `ui.navigate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavigateRequest {
    pub route: String,
    #[serde(default)]
    pub right_inspector_tab: Option<String>,
    #[serde(default)]
    pub bottom_dock_visible: Option<bool>,
}

/// Request payload for `ui.register_panel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisterPanelRequest {
    pub panel_id: String,
    pub title: String,
    #[serde(default)]
    pub slot: PanelSlot,
    #[serde(default)]
    pub order: i32,
    pub root: UiNodeSpec,
    #[serde(default)]
    pub initial_state: BTreeMap<String, Value>,
}

/// Request payload for `ui.update_panel`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdatePanelRequest {
    pub panel_id: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub slot: Option<PanelSlot>,
    #[serde(default)]
    pub order: Option<i32>,
    #[serde(default)]
    pub root: Option<UiNodeSpec>,
    #[serde(default)]
    pub state_patch: BTreeMap<String, Value>,
}

/// Request payload for `ui.inspect_tree`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct InspectTreeRequest {
    #[serde(default)]
    pub panel_id: Option<String>,
    #[serde(default = "default_true")]
    pub include_nodes: bool,
}

/// Request payload for `ui.install_plugin`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstallPluginRequest {
    /// Optional filesystem path to a plugin folder containing `plugin.toml`.
    #[serde(default)]
    pub path: Option<String>,
    /// Inline plugin identifier when installing without an existing folder.
    #[serde(default)]
    pub plugin_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    /// `"declarative"` or `"rhai"` when installing inline.
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub slot: Option<PanelSlot>,
    /// Inline JSON `UiNodeSpec` (for declarative) or Rhai script body (for rhai).
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
}

/// Request payload for `ui.toggle_plugin`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TogglePluginRequest {
    pub plugin_id: String,
    pub enabled: bool,
}

/// Request payload for `ui.run_script`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunScriptRequest {
    pub script: String,
    #[serde(default)]
    pub panel_id: Option<String>,
    #[serde(default)]
    pub panel_title: Option<String>,
    #[serde(default)]
    pub slot: Option<PanelSlot>,
    #[serde(default)]
    pub state: BTreeMap<String, Value>,
}

fn default_true() -> bool {
    true
}

/// Strongly typed `ui.*` command parsed and validated from an LLM tool invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum UiCommand {
    SetTheme { theme_id: String },
    CreateTheme(Box<CreateThemeRequest>),
    SetLayout(LayoutPatch),
    Navigate(NavigateRequest),
    RegisterPanel(Box<RegisterPanelRequest>),
    UpdatePanel(Box<UpdatePanelRequest>),
    RemovePanel { panel_id: String },
    InspectTree(InspectTreeRequest),
    InstallPlugin(InstallPluginRequest),
    TogglePlugin(TogglePluginRequest),
    RunScript(RunScriptRequest),
}

#[derive(Deserialize)]
struct SetThemeArgs {
    theme_id: String,
}

#[derive(Deserialize)]
struct RemovePanelArgs {
    panel_id: String,
}

/// Schema registry and argument parser for Sonic's 11 `ui.*` agent control tools.
#[derive(Debug, Default, Clone)]
pub struct UiController;

impl UiController {
    pub const TOOL_NAMES: [&'static str; 11] = [
        "ui.set_theme",
        "ui.create_theme",
        "ui.set_layout",
        "ui.navigate",
        "ui.register_panel",
        "ui.update_panel",
        "ui.remove_panel",
        "ui.inspect_tree",
        "ui.install_plugin",
        "ui.toggle_plugin",
        "ui.run_script",
    ];

    pub fn is_ui_tool(name: &str) -> bool {
        Self::TOOL_NAMES.contains(&name)
    }

    /// Parse and validate an incoming `ui.*` tool call into a typed `UiCommand`.
    pub fn parse_command(tool_name: &str, arguments: Value) -> ExtResult<UiCommand> {
        let map_err = |err: serde_json::Error| ExtError::InvalidToolArguments {
            tool: tool_name.to_string(),
            message: err.to_string(),
        };
        let normalized = if arguments.is_null() {
            json!({})
        } else {
            arguments
        };
        match tool_name {
            "ui.set_theme" => {
                let args: SetThemeArgs = serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::SetTheme {
                    theme_id: args.theme_id,
                })
            }
            "ui.create_theme" => {
                let req: CreateThemeRequest =
                    serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::CreateTheme(Box::new(req)))
            }
            "ui.set_layout" => {
                let patch: LayoutPatch = serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::SetLayout(patch))
            }
            "ui.navigate" => {
                let req: NavigateRequest = serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::Navigate(req))
            }
            "ui.register_panel" => {
                let req: RegisterPanelRequest =
                    serde_json::from_value(normalized).map_err(map_err)?;
                req.root.validate()?;
                Ok(UiCommand::RegisterPanel(Box::new(req)))
            }
            "ui.update_panel" => {
                let req: UpdatePanelRequest =
                    serde_json::from_value(normalized).map_err(map_err)?;
                if let Some(root) = &req.root {
                    root.validate()?;
                }
                Ok(UiCommand::UpdatePanel(Box::new(req)))
            }
            "ui.remove_panel" => {
                let args: RemovePanelArgs = serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::RemovePanel {
                    panel_id: args.panel_id,
                })
            }
            "ui.inspect_tree" => {
                let req: InspectTreeRequest =
                    serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::InspectTree(req))
            }
            "ui.install_plugin" => {
                let req: InstallPluginRequest =
                    serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::InstallPlugin(req))
            }
            "ui.toggle_plugin" => {
                let req: TogglePluginRequest =
                    serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::TogglePlugin(req))
            }
            "ui.run_script" => {
                let req: RunScriptRequest = serde_json::from_value(normalized).map_err(map_err)?;
                Ok(UiCommand::RunScript(req))
            }
            other => Err(ExtError::UnknownTool(other.to_string())),
        }
    }

    /// Return static cached slice of all 11 first-class `ui.*` tool definitions.
    #[must_use]
    pub fn tool_definitions_slice() -> &'static [UiToolDefinition] {
        static DEFS: OnceLock<Vec<UiToolDefinition>> = OnceLock::new();
        DEFS.get_or_init(Self::build_tool_definitions)
    }

    /// Return all 11 first-class `ui.*` tool definitions with strict JSON Schemas.
    pub fn tool_definitions() -> Vec<UiToolDefinition> {
        Self::tool_definitions_slice().to_vec()
    }

    fn build_tool_definitions() -> Vec<UiToolDefinition> {
        vec![
            UiToolDefinition {
                name: "ui.set_theme".into(),
                description: "Switch Sonic's active desktop UI theme by theme ID.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "theme_id": {
                            "type": "string",
                            "description": "Registered theme identifier (e.g. 'obsidian-dark', 'alabaster-light', 'phosphor-amber')."
                        }
                    },
                    "required": ["theme_id"],
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.create_theme".into(),
                description: "Create and register a custom hot-reloadable Sonic UI theme with semantic colors and glass/glow FX.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "id": { "type": "string", "description": "Slug identifier for the new theme." },
                        "name": { "type": "string", "description": "Human-readable display name." },
                        "variant": { "type": "string", "enum": ["dark", "light", "high_contrast"] },
                        "base_theme_id": { "type": "string", "description": "Optional base theme ID to inherit unspecified tokens from." },
                        "palette": {
                            "type": "object",
                            "properties": {
                                "bg": { "type": "string" },
                                "surface": { "type": "string" },
                                "surface_elevated": { "type": "string" },
                                "border": { "type": "string" },
                                "text": { "type": "string" },
                                "text_muted": { "type": "string" },
                                "accent": { "type": "string" },
                                "accent_secondary": { "type": "string" },
                                "success": { "type": "string" },
                                "warning": { "type": "string" },
                                "danger": { "type": "string" },
                                "code_bg": { "type": "string" },
                                "diff_add": { "type": "string" },
                                "diff_del": { "type": "string" }
                            }
                        },
                        "font_sans": { "type": "string" },
                        "font_mono": { "type": "string" },
                        "glass_opacity": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "backdrop_blur_px": { "type": "number", "minimum": 0.0 },
                        "glow_radius_px": { "type": "number", "minimum": 0.0 },
                        "glow_intensity": { "type": "number", "minimum": 0.0 },
                        "scanline_opacity": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                        "activate": { "type": "boolean", "default": true },
                        "persist": { "type": "boolean", "default": false }
                    },
                    "required": ["id", "name"],
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.set_layout".into(),
                description: "Update workspace layout metrics, sidebar/inspector visibility, dock panels, density, font scale, or keybindings.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "sidebar_width": { "type": "number", "minimum": 120.0, "maximum": 900.0 },
                        "sidebar_visible": { "type": "boolean" },
                        "inspector_visible": { "type": "boolean" },
                        "bottom_dock_visible": { "type": "boolean" },
                        "active_route": { "type": "string" },
                        "active_dock_panels": { "type": "array", "items": { "type": "string" } },
                        "right_inspector_tab": { "type": "string" },
                        "font_scale": { "type": "number", "minimum": 0.5, "maximum": 2.5 },
                        "density": { "type": "string", "enum": ["compact", "comfortable", "spacious"] },
                        "split_ratios": {
                            "type": "object",
                            "properties": {
                                "left_sidebar": { "type": "number" },
                                "main_center": { "type": "number" },
                                "right_inspector": { "type": "number" },
                                "bottom_dock": { "type": "number" }
                            },
                            "required": ["left_sidebar", "main_center", "right_inspector", "bottom_dock"]
                        },
                        "keybindings": {
                            "type": "object",
                            "additionalProperties": { "type": "string" }
                        }
                    },
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.navigate".into(),
                description: "Navigate Sonic's active workbench view, inspector tab, or bottom dock.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "route": {
                            "type": "string",
                            "description": "Primary workbench route (e.g. 'chat', 'worktrees', 'memory', 'context', 'skills', 'mcp', 'telemetry', 'settings')."
                        },
                        "right_inspector_tab": { "type": "string" },
                        "bottom_dock_visible": { "type": "boolean" }
                    },
                    "required": ["route"],
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.register_panel".into(),
                description: "Mount a declarative Rune UI component panel (`UiNodeSpec` tree) into a workbench slot.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "panel_id": { "type": "string" },
                        "title": { "type": "string" },
                        "slot": { "type": "string", "enum": ["sidebar", "inspector", "bottom_dock", "main", "modal"] },
                        "order": { "type": "integer" },
                        "root": {
                            "type": "object",
                            "description": "Declarative UiNodeSpec JSON tree (`kind`: row, col, card, text, metric, progress_bar, sparkline, button, toggle, input, badge, code_block, table, divider, scroll, spacer)."
                        },
                        "initial_state": { "type": "object" }
                    },
                    "required": ["panel_id", "title", "root"],
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.update_panel".into(),
                description: "Update an existing custom UI panel's `UiNodeSpec` tree, metadata, or reactive state bindings.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "panel_id": { "type": "string" },
                        "title": { "type": "string" },
                        "slot": { "type": "string", "enum": ["sidebar", "inspector", "bottom_dock", "main", "modal"] },
                        "order": { "type": "integer" },
                        "root": { "type": "object" },
                        "state_patch": { "type": "object" }
                    },
                    "required": ["panel_id"],
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.remove_panel".into(),
                description: "Unmount and remove an agent-registered custom UI panel.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "panel_id": { "type": "string" }
                    },
                    "required": ["panel_id"],
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.inspect_tree".into(),
                description: "Inspect active theme, layout state, loaded plugins, and live resolved `UiNodeSpec` trees.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "panel_id": { "type": "string", "description": "Optional specific panel ID to inspect." },
                        "include_nodes": { "type": "boolean", "default": true }
                    },
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.install_plugin".into(),
                description: "Install or hot-load a declarative, Rhai, or WASM plugin from a folder path or inline source.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "Directory path containing plugin.toml." },
                        "plugin_id": { "type": "string" },
                        "name": { "type": "string" },
                        "kind": { "type": "string", "enum": ["declarative", "rhai"] },
                        "slot": { "type": "string", "enum": ["sidebar", "inspector", "bottom_dock", "main", "modal"] },
                        "source": { "type": "string" },
                        "capabilities": { "type": "array", "items": { "type": "string" } }
                    },
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.toggle_plugin".into(),
                description: "Enable or disable a loaded Sonic UI/tool plugin at runtime.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "plugin_id": { "type": "string" },
                        "enabled": { "type": "boolean" }
                    },
                    "required": ["plugin_id", "enabled"],
                    "additionalProperties": false
                }),
            },
            UiToolDefinition {
                name: "ui.run_script".into(),
                description: "Execute a bounded sandboxed Rhai UI script with access to DSL builders, state, theme, and live telemetry.".into(),
                parameters_schema: json!({
                    "type": "object",
                    "properties": {
                        "script": { "type": "string", "description": "Rhai script expression or UI builder block." },
                        "panel_id": { "type": "string", "description": "If set and the script returns a UiNodeSpec, mount/update this panel ID." },
                        "panel_title": { "type": "string" },
                        "slot": { "type": "string", "enum": ["sidebar", "inspector", "bottom_dock", "main", "modal"] },
                        "state": { "type": "object" }
                    },
                    "required": ["script"],
                    "additionalProperties": false
                }),
            },
        ]
    }

    pub fn openai_tools_json() -> Value {
        static OPENAI: OnceLock<Value> = OnceLock::new();
        OPENAI
            .get_or_init(|| {
                Value::Array(
                    Self::tool_definitions_slice()
                        .iter()
                        .map(UiToolDefinition::to_openai_tool)
                        .collect(),
                )
            })
            .clone()
    }

    pub fn anthropic_tools_json() -> Value {
        static ANTHROPIC: OnceLock<Value> = OnceLock::new();
        ANTHROPIC
            .get_or_init(|| {
                Value::Array(
                    Self::tool_definitions_slice()
                        .iter()
                        .map(UiToolDefinition::to_anthropic_tool)
                        .collect(),
                )
            })
            .clone()
    }
}
