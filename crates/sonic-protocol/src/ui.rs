use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Severity level for UI toast/status notifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UiNotificationLevel {
    Info,
    Success,
    Warning,
    Error,
}

/// Docking location for custom or built-in UI panels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum UiDockArea {
    Left,
    #[default]
    Right,
    Bottom,
    Center,
    Floating,
}

/// Commands dispatched by the agent or extensions to control the Sonic Rune UI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case")]
pub enum UiCommand {
    SetTheme {
        name: String,
    },
    CreateTheme {
        name: String,
        definition: Value,
    },
    SetLayout {
        patch: Value,
    },
    Navigate {
        route: String,
        params: Option<Value>,
    },
    RegisterPanel {
        panel_id: String,
        title: String,
        dock: UiDockArea,
        spec: Value,
    },
    UpdatePanel {
        panel_id: String,
        spec: Value,
    },
    RemovePanel {
        panel_id: String,
    },
    InspectTree {
        root_id: Option<String>,
    },
    InstallPlugin {
        source: String,
        enable: bool,
    },
    TogglePlugin {
        plugin_id: String,
        enabled: bool,
    },
    RunScript {
        script: String,
        panel_id: Option<String>,
    },
    ShowNotification {
        level: UiNotificationLevel,
        title: String,
        message: String,
    },
    FocusPanel {
        panel_id: String,
    },
    SetSplitRatio {
        pane_id: String,
        ratio: f32,
    },
}

/// Structured result returned after executing a `UiCommand`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UiCommandResult {
    pub ok: bool,
    pub message: Option<String>,
    pub data: Value,
}

impl UiCommandResult {
    #[must_use]
    pub fn success(data: Value) -> Self {
        Self {
            ok: true,
            message: None,
            data,
        }
    }

    #[must_use]
    pub fn failure(message: impl Into<String>) -> Self {
        Self {
            ok: false,
            message: Some(message.into()),
            data: Value::Null,
        }
    }
}

/// Events emitted from the Rune UI / extension host back to the agent or subscribers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum UiEvent {
    ThemeChanged {
        theme_name: String,
    },
    LayoutChanged {
        layout: Value,
    },
    RouteChanged {
        route: String,
    },
    PanelRegistered {
        panel_id: String,
        title: String,
        dock: UiDockArea,
    },
    PanelUpdated {
        panel_id: String,
    },
    PanelRemoved {
        panel_id: String,
    },
    PanelAction {
        panel_id: String,
        action_id: String,
        payload: Value,
    },
    TreeSnapshot {
        tree: Value,
    },
    PluginStateChanged {
        plugin_id: String,
        enabled: bool,
    },
    Notification {
        level: UiNotificationLevel,
        title: String,
        message: String,
    },
    Error {
        message: String,
    },
}
