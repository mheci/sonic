//! Sonic 3-layer runtime extensibility:
//! 1. Hot-reload TOML/JSON themes, workspace layouts, declarative Rune UI component DSL,
//!    filesystem watcher, and first-class `ui.*` agent control tools.
//! 2. Embedded sandboxed Rhai scripting engine with UI builders and lifecycle hooks.
//! 3. Capability-gated `wasmtime` WASM plugin runtime with fuel and memory bounds.

pub mod control;
pub mod dsl;
pub mod error;
pub mod rhai_host;
pub mod theme;
pub mod wasm_host;
pub mod watcher;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::broadcast;

pub use control::{
    CreateThemeRequest, CustomPanelView, InspectTreeRequest, InstallPluginRequest, LayoutPatch,
    NavigateRequest, PanelSlot, PanelSourceKind, RegisterPanelRequest, RunScriptRequest,
    ThemePalettePatch, TogglePluginRequest, UiCommand, UiController, UiToolDefinition,
    UiToolOutput, UpdatePanelRequest,
};
pub use dsl::{
    AlignItems, BindingContext, ButtonVariant, ExtTelemetry, FontWeight, JustifyContent,
    Orientation, RadiusToken, SpacingToken, StyleSpec, SurfaceToken, TextSizeToken, ToneToken,
    UiNodeSpec,
};
pub use error::{ExtError, ExtResult};
pub use rhai_host::{RhaiHost, RhaiLimits, RhaiPluginInstance};
pub use theme::{
    CornerRadii, LayoutConfig, SpacingScale, SplitRatios, ThemeEffects, ThemePalette, ThemeSheet,
    ThemeVariant, TypographyScale, UiDensity, parse_hex_rgba,
};
pub use wasm_host::{
    PluginCapability, WasmAbiManifest, WasmHost, WasmLimits, WasmLogEntry, WasmPluginInstance,
    pack_ptr_len, unpack_ptr_len,
};
pub use watcher::{
    ExtEvent, HotReloadHandle, WatchedCategory, classify_watched_path, default_user_watch_dirs,
    spawn_filesystem_watcher,
};

/// Directory roots searched and watched by `ExtensionManager`.
#[derive(Debug, Clone, Default)]
pub struct ExtensionPaths {
    pub presets_dir: Option<PathBuf>,
    pub user_dir: Option<PathBuf>,
    pub workspace_dir: Option<PathBuf>,
}

impl ExtensionPaths {
    /// Configure paths pointing strictly at an explicit `presets/` root (ideal for deterministic tests).
    pub fn with_presets(presets_dir: impl Into<PathBuf>) -> Self {
        Self {
            presets_dir: Some(presets_dir.into()),
            user_dir: None,
            workspace_dir: None,
        }
    }

    /// Configure paths for a Sonic workspace root, including `presets/` and `~/.sonic`.
    pub fn for_workspace(workspace_dir: impl Into<PathBuf>) -> Self {
        let ws = workspace_dir.into();
        let presets = ws.join("presets");
        let user_dir = dirs::home_dir().map(|h| h.join(".sonic"));
        Self {
            presets_dir: Some(presets),
            user_dir,
            workspace_dir: Some(ws),
        }
    }

    /// Return all candidate filesystem directories watched for hot-reload updates.
    pub fn watch_roots(&self) -> Vec<PathBuf> {
        let mut roots = Vec::new();
        if let Some(presets) = &self.presets_dir {
            roots.push(presets.clone());
        }
        if let Some(user_dir) = &self.user_dir {
            roots.extend(default_user_watch_dirs(user_dir));
        }
        roots
    }
}

/// Declarative sandbox & agent guardrail rule preset loaded from `presets/rules/*.toml` or `~/.sonic/rules/*.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetRuleSet {
    pub id: String,
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default = "default_approval_mode")]
    pub approval_mode: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub limits: RuleLimitsSpec,
    #[serde(default)]
    pub paths: RuleGlobPair,
    #[serde(default)]
    pub commands: RuleCommandsSpec,
    #[serde(default)]
    pub guidelines: BTreeMap<String, bool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleLimitsSpec {
    #[serde(default = "default_timeout_secs")]
    pub max_command_timeout_secs: u64,
    #[serde(default = "default_memory_mb")]
    pub max_memory_mb: u64,
    #[serde(default = "default_output_bytes")]
    pub max_output_bytes: u64,
    #[serde(default)]
    pub allow_network: bool,
}

impl Default for RuleLimitsSpec {
    fn default() -> Self {
        Self {
            max_command_timeout_secs: default_timeout_secs(),
            max_memory_mb: default_memory_mb(),
            max_output_bytes: default_output_bytes(),
            allow_network: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleGlobPair {
    #[serde(default)]
    pub allow: Vec<String>,
    #[serde(default)]
    pub deny: Vec<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleCommandsSpec {
    #[serde(default)]
    pub allow: Vec<String>,
    #[serde(default)]
    pub require_approval: Vec<String>,
    #[serde(default)]
    pub deny: Vec<String>,
}

/// Metadata + markdown body parsed from a `SKILL.md` file in `presets/skills/*/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkillSummary {
    pub name: String,
    pub description: String,
    pub version: String,
    pub tags: Vec<String>,
    pub path: PathBuf,
    pub markdown_body: String,
}

/// Implementation runtime layer of a Sonic plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PluginKind {
    Declarative,
    Rhai,
    Wasm,
}

/// Tool descriptor advertised in a plugin's `plugin.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginToolSpec {
    pub name: String,
    #[serde(default)]
    pub description: String,
}

/// On-disk plugin manifest (`plugin.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginManifest {
    pub id: String,
    pub name: String,
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_author")]
    pub author: String,
    pub kind: PluginKind,
    pub entry: String,
    #[serde(default)]
    pub slot: PanelSlot,
    #[serde(default)]
    pub panel_title: Option<String>,
    #[serde(default)]
    pub order: i32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub capabilities: Vec<PluginCapability>,
    #[serde(default)]
    pub initial_state: BTreeMap<String, Value>,
    #[serde(default)]
    pub tools: Vec<PluginToolSpec>,
}

/// Read-only inspection summary of a loaded plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginInfo {
    pub id: String,
    pub name: String,
    pub version: String,
    pub kind: PluginKind,
    pub slot: PanelSlot,
    pub enabled: bool,
    pub capabilities: Vec<PluginCapability>,
    pub tools: Vec<PluginToolSpec>,
}

/// Side effect returned to `sonic-app` after dispatching an interactive UI widget action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "effect", rename_all = "snake_case")]
pub enum ActionEffect {
    StateUpdated { key: Option<String> },
    EmitPrompt { prompt: String },
    PluginOutput { value: Value },
}

/// Outcome of routing a button click, toggle flip, or text input change through `ExtensionManager`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionDispatchResult {
    pub panel_id: String,
    pub action_id: String,
    pub effects: Vec<ActionEffect>,
}

enum PluginBackend {
    Declarative {
        spec: Box<UiNodeSpec>,
        state: BTreeMap<String, Value>,
    },
    Rhai {
        instance: Box<RhaiPluginInstance>,
    },
    Wasm {
        instance: Box<WasmPluginInstance>,
        state: BTreeMap<String, Value>,
    },
}

struct LoadedPlugin {
    manifest: PluginManifest,
    dir: Option<PathBuf>,
    backend: PluginBackend,
}

struct AgentPanelEntry {
    panel_id: String,
    title: String,
    slot: PanelSlot,
    order: i32,
    root: UiNodeSpec,
    state: BTreeMap<String, Value>,
}

/// Unified manager uniting Layer 1 (hot-reload themes/layouts/DSL/`ui.*` tools),
/// Layer 2 (sandboxed Rhai widgets), and Layer 3 (capability-gated `wasmtime` plugins).
pub struct ExtensionManager {
    paths: ExtensionPaths,
    themes: BTreeMap<String, ThemeSheet>,
    active_theme_id: String,
    layout: LayoutConfig,
    rules: BTreeMap<String, PresetRuleSet>,
    skills: BTreeMap<String, SkillSummary>,
    plugins: BTreeMap<String, LoadedPlugin>,
    agent_panels: BTreeMap<String, AgentPanelEntry>,
    telemetry: ExtTelemetry,
    rhai_host: RhaiHost,
    wasm_host: WasmHost,
    event_tx: broadcast::Sender<ExtEvent>,
}

impl ExtensionManager {
    pub fn new(paths: ExtensionPaths) -> ExtResult<Self> {
        Self::with_limits(paths, RhaiLimits::default(), WasmLimits::default())
    }

    pub fn with_limits(
        paths: ExtensionPaths,
        rhai_limits: RhaiLimits,
        wasm_limits: WasmLimits,
    ) -> ExtResult<Self> {
        let (event_tx, _) = broadcast::channel(256);
        let mut themes = BTreeMap::new();
        for builtin in [
            ThemeSheet::obsidian_dark(),
            ThemeSheet::alabaster_light(),
            ThemeSheet::phosphor_amber(),
        ] {
            themes.insert(builtin.id.clone(), builtin);
        }

        let mut mgr = Self {
            paths,
            themes,
            active_theme_id: "obsidian-dark".to_string(),
            layout: LayoutConfig::default(),
            rules: BTreeMap::new(),
            skills: BTreeMap::new(),
            plugins: BTreeMap::new(),
            agent_panels: BTreeMap::new(),
            telemetry: ExtTelemetry::default(),
            rhai_host: RhaiHost::new(rhai_limits),
            wasm_host: WasmHost::new(wasm_limits)?,
            event_tx,
        };
        mgr.load_all()?;
        Ok(mgr)
    }

    /// Subscribe to live `ExtEvent` notifications (hot-reloads, theme/layout switches, panel updates).
    pub fn subscribe_events(&self) -> broadcast::Receiver<ExtEvent> {
        self.event_tx.subscribe()
    }

    /// Load or refresh all themes, layouts, rules, skills, and plugins from `presets/` and `~/.sonic/`.
    pub fn load_all(&mut self) -> ExtResult<()> {
        if let Some(presets) = self.paths.presets_dir.clone()
            && presets.exists()
        {
            self.load_root_directory(&presets)?;
        }
        if let Some(user_dir) = self.paths.user_dir.clone()
            && user_dir.exists()
        {
            self.load_root_directory(&user_dir)?;
        }
        Ok(())
    }

    /// Start an OS `notify` hot-reloader bound to an `Arc<RwLock<ExtensionManager>>`.
    pub fn start_hot_reload(manager: Arc<RwLock<Self>>) -> ExtResult<HotReloadHandle> {
        let (roots, event_tx) = {
            let guard = manager
                .read()
                .map_err(|_| ExtError::Validation("ExtensionManager RwLock poisoned".into()))?;
            (guard.paths.watch_roots(), guard.event_tx.clone())
        };

        spawn_filesystem_watcher(roots, event_tx.clone(), move |changed_path| {
            if let Ok(mut guard) = manager.write()
                && let Err(err) = guard.reload_path(changed_path)
            {
                let _ = event_tx.send(ExtEvent::WatcherError {
                    message: format!("failed reloading {}: {err}", changed_path.display()),
                });
            }
        })
    }

    /// Hot-reload a single created or modified file under `presets/` or `~/.sonic/`.
    pub fn reload_path(&mut self, path: &Path) -> ExtResult<Option<ExtEvent>> {
        let Some(category) = classify_watched_path(path) else {
            return Ok(None);
        };
        if !path.exists() {
            return Ok(None);
        }

        let event = match category {
            WatchedCategory::Theme => {
                let sheet = ThemeSheet::from_path(path)?;
                let id = sheet.id.clone();
                self.themes.insert(id.clone(), sheet);
                ExtEvent::ThemeReloaded {
                    theme_id: id,
                    path: path.to_path_buf(),
                }
            }
            WatchedCategory::Layout => {
                let cfg = LayoutConfig::from_path(path)?;
                self.layout = cfg;
                ExtEvent::LayoutReloaded {
                    path: path.to_path_buf(),
                }
            }
            WatchedCategory::Rule => {
                let raw = fs::read_to_string(path).map_err(|e| ExtError::io_path(path, e))?;
                let rule: PresetRuleSet = toml::from_str(&raw)?;
                let id = rule.id.clone();
                self.rules.insert(id.clone(), rule);
                ExtEvent::RulesReloaded {
                    rule_id: id,
                    path: path.to_path_buf(),
                }
            }
            WatchedCategory::Skill => {
                let skill = parse_skill_markdown(path)?;
                let name = skill.name.clone();
                self.skills.insert(name.clone(), skill);
                ExtEvent::SkillReloaded {
                    skill_name: name,
                    path: path.to_path_buf(),
                }
            }
            WatchedCategory::Plugin => {
                let plugin_dir = find_enclosing_plugin_dir(path).ok_or_else(|| {
                    ExtError::Validation(format!(
                        "could not locate plugin.toml enclosing {}",
                        path.display()
                    ))
                })?;
                let id = self.install_plugin_dir(&plugin_dir)?;
                ExtEvent::PluginReloaded {
                    plugin_id: id,
                    path: plugin_dir,
                }
            }
        };

        let _ = self.event_tx.send(event.clone());
        Ok(Some(event))
    }

    // ---- Theme & Layout Accessors ----

    pub fn active_theme_id(&self) -> &str {
        &self.active_theme_id
    }

    pub fn active_theme(&self) -> &ThemeSheet {
        self.themes
            .get(&self.active_theme_id)
            .or_else(|| self.themes.values().next())
            .expect("ExtensionManager always retains at least built-in obsidian-dark theme")
    }

    pub fn get_theme(&self, theme_id: &str) -> Option<&ThemeSheet> {
        self.themes.get(theme_id)
    }

    pub fn themes(&self) -> Vec<&ThemeSheet> {
        self.themes.values().collect()
    }

    pub fn set_theme(&mut self, theme_id: &str) -> ExtResult<&ThemeSheet> {
        if !self.themes.contains_key(theme_id) {
            return Err(ExtError::ThemeNotFound(theme_id.to_string()));
        }
        self.active_theme_id = theme_id.to_string();
        let _ = self.event_tx.send(ExtEvent::ThemeChanged {
            theme_id: theme_id.to_string(),
        });
        Ok(self.active_theme())
    }

    pub fn register_theme(&mut self, sheet: ThemeSheet, persist: bool) -> ExtResult<()> {
        sheet.validate()?;
        if persist && let Some(user_dir) = &self.paths.user_dir {
            let themes_dir = user_dir.join("themes");
            fs::create_dir_all(&themes_dir).map_err(|e| ExtError::io_path(&themes_dir, e))?;
            let out_path = themes_dir.join(format!("{}.toml", sheet.id));
            let serialized = sheet.to_toml_string()?;
            fs::write(&out_path, serialized).map_err(|e| ExtError::io_path(&out_path, e))?;
        }
        self.themes.insert(sheet.id.clone(), sheet);
        Ok(())
    }

    pub fn layout(&self) -> &LayoutConfig {
        &self.layout
    }

    pub fn set_layout(&mut self, layout: LayoutConfig) -> ExtResult<()> {
        layout.validate()?;
        self.layout = layout;
        let _ = self.event_tx.send(ExtEvent::LayoutChanged);
        Ok(())
    }

    pub fn patch_layout(&mut self, patch: LayoutPatch) -> ExtResult<&LayoutConfig> {
        let mut next = self.layout.clone();
        if let Some(w) = patch.sidebar_width {
            next.sidebar_width = w;
        }
        if let Some(v) = patch.sidebar_visible {
            next.sidebar_visible = v;
        }
        if let Some(v) = patch.inspector_visible {
            next.inspector_visible = v;
        }
        if let Some(v) = patch.bottom_dock_visible {
            next.bottom_dock_visible = v;
        }
        if let Some(route) = patch.active_route {
            next.active_route = route;
        }
        if let Some(panels) = patch.active_dock_panels {
            next.active_dock_panels = panels;
        }
        if let Some(ratios) = patch.split_ratios {
            next.split_ratios = ratios;
        }
        if let Some(tab) = patch.right_inspector_tab {
            next.right_inspector_tab = tab;
        }
        if let Some(scale) = patch.font_scale {
            next.font_scale = scale;
        }
        if let Some(density) = patch.density {
            next.density = density;
        }
        if let Some(bindings) = patch.keybindings {
            for (k, v) in bindings {
                next.keybindings.insert(k, v);
            }
        }
        next.validate()?;
        self.layout = next;
        let _ = self.event_tx.send(ExtEvent::LayoutChanged);
        Ok(&self.layout)
    }

    pub fn rule_sets(&self) -> &BTreeMap<String, PresetRuleSet> {
        &self.rules
    }

    pub fn skills(&self) -> &BTreeMap<String, SkillSummary> {
        &self.skills
    }

    // ---- Plugins & Lifecycle Hooks ----

    pub fn plugins(&self) -> Vec<PluginInfo> {
        self.plugins
            .values()
            .map(|p| PluginInfo {
                id: p.manifest.id.clone(),
                name: p.manifest.name.clone(),
                version: p.manifest.version.clone(),
                kind: p.manifest.kind,
                slot: p.manifest.slot,
                enabled: p.manifest.enabled,
                capabilities: p.manifest.capabilities.clone(),
                tools: p.manifest.tools.clone(),
            })
            .collect()
    }

    /// Install or reload a plugin directory containing `plugin.toml` and its entry artifact.
    pub fn install_plugin_dir(&mut self, plugin_dir: &Path) -> ExtResult<String> {
        let manifest_path = plugin_dir.join("plugin.toml");
        let raw_manifest =
            fs::read_to_string(&manifest_path).map_err(|e| ExtError::io_path(&manifest_path, e))?;
        let manifest: PluginManifest = toml::from_str(&raw_manifest)?;
        let entry_path = plugin_dir.join(&manifest.entry);

        let backend = match manifest.kind {
            PluginKind::Declarative => {
                let raw = fs::read_to_string(&entry_path)
                    .map_err(|e| ExtError::io_path(&entry_path, e))?;
                let ext = entry_path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
                let spec = if ext.eq_ignore_ascii_case("toml") {
                    UiNodeSpec::from_toml_str(&raw)?
                } else {
                    UiNodeSpec::from_json_str(&raw)?
                };
                spec.validate()?;
                PluginBackend::Declarative {
                    spec: Box::new(spec),
                    state: manifest.initial_state.clone(),
                }
            }
            PluginKind::Rhai => {
                let script = fs::read_to_string(&entry_path)
                    .map_err(|e| ExtError::io_path(&entry_path, e))?;
                let instance = self.rhai_host.compile_plugin(
                    manifest.id.clone(),
                    &script,
                    manifest.initial_state.clone(),
                )?;
                PluginBackend::Rhai {
                    instance: Box::new(instance),
                }
            }
            PluginKind::Wasm => {
                let wasm_bytes =
                    fs::read(&entry_path).map_err(|e| ExtError::io_path(&entry_path, e))?;
                let cap_set: BTreeSet<PluginCapability> =
                    manifest.capabilities.iter().copied().collect();
                let instance = self.wasm_host.load_plugin(
                    manifest.id.clone(),
                    &wasm_bytes,
                    cap_set,
                    self.paths.workspace_dir.clone(),
                )?;
                PluginBackend::Wasm {
                    instance: Box::new(instance),
                    state: manifest.initial_state.clone(),
                }
            }
        };

        let id = manifest.id.clone();
        self.plugins.insert(
            id.clone(),
            LoadedPlugin {
                manifest,
                dir: Some(plugin_dir.to_path_buf()),
                backend,
            },
        );
        Ok(id)
    }

    pub fn toggle_plugin(&mut self, plugin_id: &str, enabled: bool) -> ExtResult<()> {
        let plugin = self
            .plugins
            .get_mut(plugin_id)
            .ok_or_else(|| ExtError::PluginNotFound(plugin_id.to_string()))?;
        plugin.manifest.enabled = enabled;
        let _ = self.event_tx.send(ExtEvent::PluginToggled {
            plugin_id: plugin_id.to_string(),
            enabled,
        });
        Ok(())
    }

    /// Invoke an exported tool on a loaded WASM plugin (`PluginCapability::RegisterTool` enforced).
    pub fn invoke_plugin_tool(
        &mut self,
        plugin_id: &str,
        tool_name: &str,
        arguments: Value,
    ) -> ExtResult<Value> {
        let plugin = self
            .plugins
            .get_mut(plugin_id)
            .ok_or_else(|| ExtError::PluginNotFound(plugin_id.to_string()))?;
        if !plugin.manifest.enabled {
            return Err(ExtError::PluginDisabled(plugin_id.to_string()));
        }
        match &mut plugin.backend {
            PluginBackend::Wasm { instance, .. } => {
                instance.update_telemetry(&self.telemetry)?;
                instance.invoke_tool(tool_name, &arguments)
            }
            _ => Err(ExtError::Validation(format!(
                "plugin '{plugin_id}' does not expose a WASM tool runtime"
            ))),
        }
    }

    pub fn telemetry(&self) -> &ExtTelemetry {
        &self.telemetry
    }

    /// Update the live engine telemetry snapshot and trigger `on_telemetry` across enabled Rhai plugins.
    pub fn update_telemetry(&mut self, telemetry: ExtTelemetry) -> ExtResult<()> {
        self.telemetry = telemetry;
        let mut first_err: Option<ExtError> = None;
        for plugin in self.plugins.values_mut() {
            if !plugin.manifest.enabled {
                continue;
            }
            match &mut plugin.backend {
                PluginBackend::Rhai { instance } => {
                    if let Err(err) = self.rhai_host.notify_telemetry(instance, &self.telemetry)
                        && first_err.is_none()
                    {
                        first_err = Some(err);
                    }
                }
                PluginBackend::Wasm { instance, .. } => {
                    if let Err(err) = instance.update_telemetry(&self.telemetry)
                        && first_err.is_none()
                    {
                        first_err = Some(err);
                    }
                }
                PluginBackend::Declarative { .. } => {}
            }
        }
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(())
        }
    }

    /// Broadcast `on_session_start` lifecycle event to all enabled Rhai plugins.
    pub fn notify_session_start(&mut self, session_id: &str) -> ExtResult<()> {
        for plugin in self.plugins.values_mut() {
            if plugin.manifest.enabled
                && let PluginBackend::Rhai { instance } = &mut plugin.backend
            {
                self.rhai_host.notify_session_start(instance, session_id)?;
            }
        }
        Ok(())
    }

    /// Broadcast `on_token` streaming hook to all enabled Rhai plugins and update session token count.
    pub fn notify_token(&mut self, token_text: &str, total_tokens: u64) -> ExtResult<()> {
        self.telemetry.session_tokens_used = total_tokens;
        for plugin in self.plugins.values_mut() {
            if plugin.manifest.enabled
                && let PluginBackend::Rhai { instance } = &mut plugin.backend
            {
                self.rhai_host
                    .notify_token(instance, token_text, total_tokens)?;
            }
        }
        Ok(())
    }

    // ---- Rendering & Action Dispatch ----

    /// Render all enabled plugin panels and agent-registered panels into resolved `CustomPanelView`s
    /// ready for native Rune rendering in `sonic-app`.
    pub fn render_panels(&mut self) -> Vec<CustomPanelView> {
        let Self {
            themes,
            active_theme_id,
            plugins,
            agent_panels,
            telemetry,
            rhai_host,
            ..
        } = self;
        let theme = themes
            .get(active_theme_id.as_str())
            .or_else(|| themes.values().next())
            .expect("ExtensionManager always retains at least built-in obsidian-dark theme");
        let mut views = Vec::with_capacity(plugins.len() + agent_panels.len());

        for plugin in plugins.values_mut() {
            if !plugin.manifest.enabled {
                continue;
            }
            let title = plugin
                .manifest
                .panel_title
                .clone()
                .unwrap_or_else(|| plugin.manifest.name.clone());

            match &mut plugin.backend {
                PluginBackend::Declarative { spec, state } => {
                    let ctx = BindingContext::new(telemetry, state, theme);
                    views.push(CustomPanelView {
                        panel_id: plugin.manifest.id.clone(),
                        plugin_id: Some(plugin.manifest.id.clone()),
                        title,
                        slot: plugin.manifest.slot,
                        order: plugin.manifest.order,
                        source_kind: PanelSourceKind::DeclarativePlugin,
                        root: spec.resolve(&ctx),
                    });
                }
                PluginBackend::Rhai { instance } => {
                    match rhai_host.render_plugin(instance, telemetry, theme) {
                        Ok(spec) => {
                            let state = instance.state_json().unwrap_or_default();
                            let ctx = BindingContext::new(telemetry, &state, theme);
                            views.push(CustomPanelView {
                                panel_id: plugin.manifest.id.clone(),
                                plugin_id: Some(plugin.manifest.id.clone()),
                                title,
                                slot: plugin.manifest.slot,
                                order: plugin.manifest.order,
                                source_kind: PanelSourceKind::RhaiPlugin,
                                root: spec.resolve(&ctx),
                            });
                        }
                        Err(err) => {
                            tracing::warn!(
                                plugin = %plugin.manifest.id,
                                "Rhai render_plugin error: {err}"
                            );
                        }
                    }
                }
                PluginBackend::Wasm { instance, state } => {
                    if !instance
                        .capabilities()
                        .contains(&PluginCapability::UiRender)
                    {
                        continue;
                    }
                    match instance.render_panel(telemetry) {
                        Ok(spec) => {
                            let ctx = BindingContext::new(telemetry, state, theme);
                            views.push(CustomPanelView {
                                panel_id: plugin.manifest.id.clone(),
                                plugin_id: Some(plugin.manifest.id.clone()),
                                title,
                                slot: plugin.manifest.slot,
                                order: plugin.manifest.order,
                                source_kind: PanelSourceKind::WasmPlugin,
                                root: spec.resolve(&ctx),
                            });
                        }
                        Err(err) => {
                            tracing::warn!(
                                plugin = %plugin.manifest.id,
                                "WASM render_panel error: {err}"
                            );
                        }
                    }
                }
            }
        }

        for entry in agent_panels.values() {
            let ctx = BindingContext::new(telemetry, &entry.state, theme);
            views.push(CustomPanelView {
                panel_id: entry.panel_id.clone(),
                plugin_id: None,
                title: entry.title.clone(),
                slot: entry.slot,
                order: entry.order,
                source_kind: PanelSourceKind::AgentControl,
                root: entry.root.resolve(&ctx),
            });
        }

        views.sort_by(|a, b| {
            a.order
                .cmp(&b.order)
                .then_with(|| a.panel_id.cmp(&b.panel_id))
        });
        views
    }

    pub fn render_panels_for_slot(&mut self, slot: PanelSlot) -> Vec<CustomPanelView> {
        self.render_panels()
            .into_iter()
            .filter(|p| p.slot == slot)
            .collect()
    }

    /// Dispatch a user interaction (button click, toggle flip, or input edit) on `panel_id` to its
    /// owning Rhai script, WASM module, or declarative reactive state store.
    pub fn dispatch_action(
        &mut self,
        panel_id: &str,
        action_id: &str,
        payload: Option<Value>,
    ) -> ExtResult<ActionDispatchResult> {
        let mut effects = Vec::new();

        if let Some(entry) = self.agent_panels.get_mut(panel_id) {
            apply_declarative_action(
                &entry.root,
                &mut entry.state,
                action_id,
                payload.as_ref(),
                &mut effects,
            );
            let _ = self.event_tx.send(ExtEvent::PanelUpdated {
                panel_id: panel_id.to_string(),
            });
            return Ok(ActionDispatchResult {
                panel_id: panel_id.to_string(),
                action_id: action_id.to_string(),
                effects,
            });
        }

        let plugin = self
            .plugins
            .get_mut(panel_id)
            .ok_or_else(|| ExtError::PanelNotFound(panel_id.to_string()))?;
        if !plugin.manifest.enabled {
            return Err(ExtError::PluginDisabled(panel_id.to_string()));
        }

        match &mut plugin.backend {
            PluginBackend::Declarative { spec, state } => {
                apply_declarative_action(spec, state, action_id, payload.as_ref(), &mut effects);
            }
            PluginBackend::Rhai { instance } => {
                let maybe_out =
                    self.rhai_host
                        .dispatch_action(instance, action_id, payload.as_ref())?;
                effects.push(ActionEffect::StateUpdated { key: None });
                if let Some(val) = maybe_out {
                    effects.push(ActionEffect::PluginOutput { value: val });
                }
            }
            PluginBackend::Wasm { instance, .. } => {
                instance.update_telemetry(&self.telemetry)?;
                let out = instance.dispatch_panel_action(action_id, payload.as_ref())?;
                effects.push(ActionEffect::PluginOutput { value: out });
            }
        }

        let _ = self.event_tx.send(ExtEvent::PanelUpdated {
            panel_id: panel_id.to_string(),
        });

        Ok(ActionDispatchResult {
            panel_id: panel_id.to_string(),
            action_id: action_id.to_string(),
            effects,
        })
    }

    // ---- First-Class `ui.*` Agent Control Toolset ----

    pub fn ui_tool_definitions(&self) -> Vec<UiToolDefinition> {
        UiController::tool_definitions()
    }

    pub fn ui_tools_openai_json(&self) -> Value {
        UiController::openai_tools_json()
    }

    pub fn ui_tools_anthropic_json(&self) -> Value {
        UiController::anthropic_tools_json()
    }

    /// Parse and execute any of the 11 `ui.*` agent control tools against live workbench state.
    pub fn execute_ui_tool(
        &mut self,
        tool_name: &str,
        arguments: Value,
    ) -> ExtResult<UiToolOutput> {
        let cmd = UiController::parse_command(tool_name, arguments)?;
        self.execute_command(cmd)
    }

    pub fn execute_command(&mut self, command: UiCommand) -> ExtResult<UiToolOutput> {
        match command {
            UiCommand::SetTheme { theme_id } => {
                let active = self.set_theme(&theme_id)?.clone();
                Ok(UiToolOutput::ok(
                    "ui.set_theme",
                    format!("Switched active theme to '{}' ({})", active.name, active.id),
                    json!({
                        "active_theme_id": active.id,
                        "name": active.name,
                        "variant": active.variant,
                    }),
                ))
            }
            UiCommand::CreateTheme(req) => {
                let base_id = req.base_theme_id.as_deref().unwrap_or("obsidian-dark");
                let base = self
                    .themes
                    .get(base_id)
                    .ok_or_else(|| ExtError::ThemeNotFound(base_id.to_string()))?
                    .clone();
                let sheet = req.build_from_base(&base)?;
                let id = sheet.id.clone();
                let name = sheet.name.clone();
                self.register_theme(sheet, req.persist)?;
                if req.activate {
                    self.set_theme(&id)?;
                }
                Ok(UiToolOutput::ok(
                    "ui.create_theme",
                    format!("Created theme '{name}' ({id})"),
                    json!({
                        "theme_id": id,
                        "activated": req.activate,
                        "persisted": req.persist,
                        "active_theme_id": self.active_theme_id,
                    }),
                ))
            }
            UiCommand::SetLayout(patch) => {
                let updated = self.patch_layout(patch)?.clone();
                Ok(UiToolOutput::ok(
                    "ui.set_layout",
                    "Updated workspace layout configuration",
                    serde_json::to_value(updated)?,
                ))
            }
            UiCommand::Navigate(req) => {
                self.layout.active_route = req.route.clone();
                if let Some(tab) = &req.right_inspector_tab {
                    self.layout.right_inspector_tab = tab.clone();
                }
                if let Some(dock_vis) = req.bottom_dock_visible {
                    self.layout.bottom_dock_visible = dock_vis;
                }
                let _ = self.event_tx.send(ExtEvent::Navigated {
                    route: req.route.clone(),
                    inspector_tab: req.right_inspector_tab.clone(),
                });
                Ok(UiToolOutput::ok(
                    "ui.navigate",
                    format!("Navigated to route '{}'", req.route),
                    json!({
                        "active_route": self.layout.active_route,
                        "right_inspector_tab": self.layout.right_inspector_tab,
                        "bottom_dock_visible": self.layout.bottom_dock_visible,
                    }),
                ))
            }
            UiCommand::RegisterPanel(req) => {
                req.root.validate()?;
                let node_count = req.root.node_count();
                let panel_id = req.panel_id.clone();
                self.agent_panels.insert(
                    panel_id.clone(),
                    AgentPanelEntry {
                        panel_id: panel_id.clone(),
                        title: req.title.clone(),
                        slot: req.slot,
                        order: req.order,
                        root: req.root,
                        state: req.initial_state,
                    },
                );
                let _ = self.event_tx.send(ExtEvent::PanelUpdated {
                    panel_id: panel_id.clone(),
                });
                Ok(UiToolOutput::ok(
                    "ui.register_panel",
                    format!("Registered panel '{}' ({node_count} nodes)", req.title),
                    json!({
                        "panel_id": panel_id,
                        "slot": req.slot,
                        "node_count": node_count,
                    }),
                ))
            }
            UiCommand::UpdatePanel(req) => {
                if let Some(entry) = self.agent_panels.get_mut(&req.panel_id) {
                    if let Some(title) = req.title {
                        entry.title = title;
                    }
                    if let Some(slot) = req.slot {
                        entry.slot = slot;
                    }
                    if let Some(order) = req.order {
                        entry.order = order;
                    }
                    if let Some(root) = req.root {
                        root.validate()?;
                        entry.root = root;
                    }
                    for (k, v) in req.state_patch {
                        entry.state.insert(k, v);
                    }
                    let node_count = entry.root.node_count();
                    let _ = self.event_tx.send(ExtEvent::PanelUpdated {
                        panel_id: req.panel_id.clone(),
                    });
                    return Ok(UiToolOutput::ok(
                        "ui.update_panel",
                        format!("Updated panel '{}'", req.panel_id),
                        json!({
                            "panel_id": req.panel_id,
                            "node_count": node_count,
                        }),
                    ));
                }

                if let Some(plugin) = self.plugins.get_mut(&req.panel_id) {
                    if let Some(title) = req.title {
                        plugin.manifest.panel_title = Some(title);
                    }
                    if let Some(slot) = req.slot {
                        plugin.manifest.slot = slot;
                    }
                    if let Some(order) = req.order {
                        plugin.manifest.order = order;
                    }
                    match &mut plugin.backend {
                        PluginBackend::Declarative { spec, state } => {
                            if let Some(new_root) = req.root {
                                new_root.validate()?;
                                **spec = new_root;
                            }
                            for (k, v) in req.state_patch {
                                state.insert(k, v);
                            }
                        }
                        PluginBackend::Rhai { instance } => {
                            instance.patch_state(&req.state_patch);
                        }
                        PluginBackend::Wasm { state, .. } => {
                            for (k, v) in req.state_patch {
                                state.insert(k, v);
                            }
                        }
                    }
                    let _ = self.event_tx.send(ExtEvent::PanelUpdated {
                        panel_id: req.panel_id.clone(),
                    });
                    return Ok(UiToolOutput::ok(
                        "ui.update_panel",
                        format!("Updated plugin panel '{}'", req.panel_id),
                        json!({ "panel_id": req.panel_id }),
                    ));
                }

                Err(ExtError::PanelNotFound(req.panel_id))
            }
            UiCommand::RemovePanel { panel_id } => {
                if self.agent_panels.remove(&panel_id).is_none() {
                    return Err(ExtError::PanelNotFound(panel_id));
                }
                let _ = self.event_tx.send(ExtEvent::PanelRemoved {
                    panel_id: panel_id.clone(),
                });
                Ok(UiToolOutput::ok(
                    "ui.remove_panel",
                    format!("Removed custom panel '{panel_id}'"),
                    json!({ "panel_id": panel_id }),
                ))
            }
            UiCommand::InspectTree(req) => {
                let rendered = self.render_panels();
                let filtered: Vec<&CustomPanelView> = rendered
                    .iter()
                    .filter(|p| {
                        req.panel_id
                            .as_deref()
                            .is_none_or(|target| p.panel_id == target)
                    })
                    .collect();

                if let Some(target) = &req.panel_id
                    && filtered.is_empty()
                {
                    return Err(ExtError::PanelNotFound(target.clone()));
                }

                let panels_json: Vec<Value> = filtered
                    .into_iter()
                    .map(|p| {
                        let mut obj = json!({
                            "panel_id": p.panel_id,
                            "plugin_id": p.plugin_id,
                            "title": p.title,
                            "slot": p.slot,
                            "order": p.order,
                            "source_kind": p.source_kind,
                            "node_count": p.root.node_count(),
                            "action_ids": p.root.collect_action_ids(),
                        });
                        if req.include_nodes
                            && let Some(map) = obj.as_object_mut()
                        {
                            map.insert(
                                "root".into(),
                                serde_json::to_value(&p.root).unwrap_or(Value::Null),
                            );
                        }
                        obj
                    })
                    .collect();

                let plugins_summary = self.plugins();
                Ok(UiToolOutput::ok(
                    "ui.inspect_tree",
                    format!("Inspected {} active UI panel(s)", panels_json.len()),
                    json!({
                        "active_theme_id": self.active_theme_id,
                        "available_themes": self.themes.keys().cloned().collect::<Vec<_>>(),
                        "layout": self.layout,
                        "plugins": plugins_summary,
                        "panels": panels_json,
                    }),
                ))
            }
            UiCommand::InstallPlugin(req) => {
                if let Some(dir_str) = req.path {
                    let dir = PathBuf::from(&dir_str);
                    let plugin_id = self.install_plugin_dir(&dir)?;
                    let _ = self.event_tx.send(ExtEvent::PluginReloaded {
                        plugin_id: plugin_id.clone(),
                        path: dir,
                    });
                    return Ok(UiToolOutput::ok(
                        "ui.install_plugin",
                        format!("Installed plugin '{plugin_id}'"),
                        json!({ "plugin_id": plugin_id }),
                    ));
                }

                // Inline plugin installation (`declarative` or `rhai`)
                let plugin_id = req
                    .plugin_id
                    .ok_or_else(|| ExtError::InvalidToolArguments {
                        tool: "ui.install_plugin".into(),
                        message: "provide either `path` or inline `plugin_id` + `kind` + `source`"
                            .into(),
                    })?;
                let kind_raw = req.kind.ok_or_else(|| ExtError::InvalidToolArguments {
                    tool: "ui.install_plugin".into(),
                    message: "inline plugin install requires `kind` ('declarative' or 'rhai')"
                        .into(),
                })?;
                let source = req.source.ok_or_else(|| ExtError::InvalidToolArguments {
                    tool: "ui.install_plugin".into(),
                    message: "inline plugin install requires `source`".into(),
                })?;

                let slot = req.slot.unwrap_or_default();
                let name = req.name.unwrap_or_else(|| plugin_id.clone());
                let caps: Vec<PluginCapability> = req
                    .capabilities
                    .iter()
                    .filter_map(|c| PluginCapability::from_name(c))
                    .collect();

                let (kind, entry, backend) = match kind_raw.as_str() {
                    "declarative" => {
                        let spec = UiNodeSpec::from_json_str(&source)?;
                        spec.validate()?;
                        (
                            PluginKind::Declarative,
                            "inline.json".to_string(),
                            PluginBackend::Declarative {
                                spec: Box::new(spec),
                                state: BTreeMap::new(),
                            },
                        )
                    }
                    "rhai" => {
                        let instance = self.rhai_host.compile_plugin(
                            plugin_id.clone(),
                            &source,
                            BTreeMap::new(),
                        )?;
                        (
                            PluginKind::Rhai,
                            "inline.rhai".to_string(),
                            PluginBackend::Rhai {
                                instance: Box::new(instance),
                            },
                        )
                    }
                    other => {
                        return Err(ExtError::InvalidToolArguments {
                            tool: "ui.install_plugin".into(),
                            message: format!("unsupported inline plugin kind '{other}'"),
                        });
                    }
                };

                let manifest = PluginManifest {
                    id: plugin_id.clone(),
                    name,
                    version: default_version(),
                    description: "Installed via ui.install_plugin".into(),
                    author: "Sonic Agent".into(),
                    kind,
                    entry,
                    slot,
                    panel_title: None,
                    order: 50,
                    enabled: true,
                    capabilities: caps,
                    initial_state: BTreeMap::new(),
                    tools: Vec::new(),
                };
                self.plugins.insert(
                    plugin_id.clone(),
                    LoadedPlugin {
                        manifest,
                        dir: None,
                        backend,
                    },
                );
                let _ = self.event_tx.send(ExtEvent::PanelUpdated {
                    panel_id: plugin_id.clone(),
                });
                Ok(UiToolOutput::ok(
                    "ui.install_plugin",
                    format!("Installed inline {kind_raw} plugin '{plugin_id}'"),
                    json!({ "plugin_id": plugin_id, "kind": kind_raw }),
                ))
            }
            UiCommand::TogglePlugin(req) => {
                self.toggle_plugin(&req.plugin_id, req.enabled)?;
                Ok(UiToolOutput::ok(
                    "ui.toggle_plugin",
                    format!(
                        "Plugin '{}' is now {}",
                        req.plugin_id,
                        if req.enabled { "enabled" } else { "disabled" }
                    ),
                    json!({
                        "plugin_id": req.plugin_id,
                        "enabled": req.enabled,
                    }),
                ))
            }
            UiCommand::RunScript(req) => {
                let theme = self.active_theme().clone();
                let (result_json, maybe_node) =
                    self.rhai_host
                        .eval_adhoc(&req.script, &req.state, &self.telemetry, &theme)?;
                let mut mounted_panel: Option<String> = None;
                if let (Some(panel_id), Some(node)) = (req.panel_id, maybe_node) {
                    node.validate()?;
                    let title = req.panel_title.unwrap_or_else(|| panel_id.clone());
                    let slot = req.slot.unwrap_or_default();
                    self.agent_panels.insert(
                        panel_id.clone(),
                        AgentPanelEntry {
                            panel_id: panel_id.clone(),
                            title,
                            slot,
                            order: 40,
                            root: node,
                            state: req.state,
                        },
                    );
                    let _ = self.event_tx.send(ExtEvent::PanelUpdated {
                        panel_id: panel_id.clone(),
                    });
                    mounted_panel = Some(panel_id);
                }

                Ok(UiToolOutput::ok(
                    "ui.run_script",
                    "Evaluated sandboxed Rhai UI script",
                    json!({
                        "result": result_json,
                        "mounted_panel_id": mounted_panel,
                    }),
                ))
            }
        }
    }

    // ---- Directory Discovery ----

    fn load_root_directory(&mut self, root: &Path) -> ExtResult<()> {
        let themes_dir = root.join("themes");
        if themes_dir.is_dir() {
            for file in sorted_files_in(&themes_dir)? {
                if has_ext(&file, &["toml", "json"]) {
                    let sheet = ThemeSheet::from_path(&file)?;
                    self.themes.insert(sheet.id.clone(), sheet);
                }
            }
        }

        let layouts_dir = root.join("layouts");
        if layouts_dir.is_dir() {
            for file in sorted_files_in(&layouts_dir)? {
                if has_ext(&file, &["toml", "json"]) {
                    self.layout = LayoutConfig::from_path(&file)?;
                }
            }
        }

        let rules_dir = root.join("rules");
        if rules_dir.is_dir() {
            for file in sorted_files_in(&rules_dir)? {
                if has_ext(&file, &["toml"]) {
                    let raw = fs::read_to_string(&file).map_err(|e| ExtError::io_path(&file, e))?;
                    let rule: PresetRuleSet = toml::from_str(&raw)?;
                    self.rules.insert(rule.id.clone(), rule);
                }
            }
        }

        let skills_dir = root.join("skills");
        if skills_dir.is_dir() {
            for subdir in sorted_subdirs_in(&skills_dir)? {
                let skill_md = subdir.join("SKILL.md");
                if skill_md.is_file() {
                    let summary = parse_skill_markdown(&skill_md)?;
                    self.skills.insert(summary.name.clone(), summary);
                }
            }
        }

        let plugins_dir = root.join("plugins");
        if plugins_dir.is_dir() {
            for subdir in sorted_subdirs_in(&plugins_dir)? {
                if subdir.join("plugin.toml").is_file() {
                    let _ = self.install_plugin_dir(&subdir)?;
                }
            }
        }

        // Preserve loaded directory reference for potential re-reads
        for plugin in self.plugins.values() {
            let _ = &plugin.dir;
        }
        Ok(())
    }
}

fn apply_declarative_action(
    root: &UiNodeSpec,
    state: &mut BTreeMap<String, Value>,
    action_id: &str,
    payload: Option<&Value>,
    effects: &mut Vec<ActionEffect>,
) {
    if let Some((bind_path, control_kind)) = root.find_binding_for_action(action_id) {
        let state_key = bind_path
            .strip_prefix("state.")
            .unwrap_or(&bind_path)
            .to_string();
        match control_kind {
            "toggle" => {
                let next = payload
                    .and_then(|v| v.get("checked").or(Some(v)))
                    .and_then(Value::as_bool)
                    .unwrap_or_else(|| {
                        !state
                            .get(&state_key)
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                    });
                state.insert(state_key.clone(), Value::Bool(next));
                effects.push(ActionEffect::StateUpdated {
                    key: Some(state_key),
                });
            }
            "input" => {
                let next = payload
                    .and_then(|v| v.get("value").or(Some(v)))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                state.insert(state_key.clone(), Value::String(next));
                effects.push(ActionEffect::StateUpdated {
                    key: Some(state_key),
                });
            }
            _ => {}
        }
    }

    let effective_payload = payload
        .cloned()
        .or_else(|| find_button_payload(root, action_id));
    if let Some(body) = effective_payload {
        if let Some(label) = body.get("label").and_then(Value::as_str) {
            state.insert("last_selected".into(), Value::String(label.to_string()));
            effects.push(ActionEffect::StateUpdated {
                key: Some("last_selected".into()),
            });
        }
        if let Some(prompt) = body.get("emit_prompt").and_then(Value::as_str) {
            effects.push(ActionEffect::EmitPrompt {
                prompt: prompt.to_string(),
            });
        }
    }
}

fn find_button_payload(node: &UiNodeSpec, target_action: &str) -> Option<Value> {
    match node {
        UiNodeSpec::Button {
            action_id, payload, ..
        } if action_id == target_action => payload.clone(),
        UiNodeSpec::Row { children, .. }
        | UiNodeSpec::Col { children, .. }
        | UiNodeSpec::Card { children, .. }
        | UiNodeSpec::Scroll { children, .. } => {
            for child in children {
                if let Some(found) = find_button_payload(child, target_action) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

fn find_enclosing_plugin_dir(path: &Path) -> Option<PathBuf> {
    let mut cur = if path.is_dir() {
        Some(path)
    } else {
        path.parent()
    };
    while let Some(dir) = cur {
        if dir.join("plugin.toml").is_file() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

fn sorted_files_in(dir: &Path) -> ExtResult<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| ExtError::io_path(dir, e))? {
        let entry = entry.map_err(|e| ExtError::io_path(dir, e))?;
        let p = entry.path();
        if p.is_file() {
            out.push(p);
        }
    }
    out.sort();
    Ok(out)
}

fn sorted_subdirs_in(dir: &Path) -> ExtResult<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(dir).map_err(|e| ExtError::io_path(dir, e))? {
        let entry = entry.map_err(|e| ExtError::io_path(dir, e))?;
        let p = entry.path();
        if p.is_dir() {
            out.push(p);
        }
    }
    out.sort();
    Ok(out)
}

fn has_ext(path: &Path, allowed: &[&str]) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| allowed.iter().any(|a| ext.eq_ignore_ascii_case(a)))
}

/// Parse lightweight YAML frontmatter (`--- ... ---`) and Markdown body from a `SKILL.md` file.
pub fn parse_skill_markdown(path: &Path) -> ExtResult<SkillSummary> {
    let raw = fs::read_to_string(path).map_err(|e| ExtError::io_path(path, e))?;
    let normalized = raw.replace("\r\n", "\n");

    let mut name = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("unnamed-skill")
        .to_string();
    let mut description = String::new();
    let mut version = default_version();
    let mut tags = Vec::new();
    let mut body = normalized.as_str();

    if let Some(after_open) = normalized.strip_prefix("---\n")
        && let Some(end_idx) = after_open.find("\n---\n")
    {
        let frontmatter = &after_open[..end_idx];
        body = after_open[end_idx + 5..].trim_start();
        let mut in_tags = false;
        for line in frontmatter.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if in_tags && let Some(tag_item) = trimmed.strip_prefix("- ") {
                tags.push(tag_item.trim().trim_matches('"').to_string());
                continue;
            }
            in_tags = false;
            if let Some((key, val)) = trimmed.split_once(':') {
                let k = key.trim();
                let v = val.trim().trim_matches('"');
                match k {
                    "name" if !v.is_empty() => name = v.to_string(),
                    "description" => description = v.to_string(),
                    "version" if !v.is_empty() => version = v.to_string(),
                    "tags" => {
                        if v.is_empty() {
                            in_tags = true;
                        } else if let Some(inner) =
                            v.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
                        {
                            tags = inner
                                .split(',')
                                .map(|t| t.trim().trim_matches('"').to_string())
                                .filter(|t| !t.is_empty())
                                .collect();
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(SkillSummary {
        name,
        description,
        version,
        tags,
        path: path.to_path_buf(),
        markdown_body: body.to_string(),
    })
}

fn default_version() -> String {
    "1.0.0".to_string()
}

fn default_author() -> String {
    "Sonic Team".to_string()
}

fn default_approval_mode() -> String {
    "auto_safe".to_string()
}

fn default_timeout_secs() -> u64 {
    120
}

fn default_memory_mb() -> u64 {
    4_096
}

fn default_output_bytes() -> u64 {
    1_048_576
}

fn default_true() -> bool {
    true
}
