//! Live filesystem hot-reloader (`notify` v7) watching `presets/` and `~/.sonic/{themes,plugins,layouts,rules}`
//! and broadcasting typed `ExtEvent` updates over a Tokio broadcast channel.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::error::ExtResult;

/// Typed runtime extensibility events emitted on hot-reload or `ui.*` state mutations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ExtEvent {
    ThemeReloaded {
        theme_id: String,
        path: PathBuf,
    },
    ThemeChanged {
        theme_id: String,
    },
    LayoutReloaded {
        path: PathBuf,
    },
    LayoutChanged,
    RulesReloaded {
        rule_id: String,
        path: PathBuf,
    },
    SkillReloaded {
        skill_name: String,
        path: PathBuf,
    },
    PluginReloaded {
        plugin_id: String,
        path: PathBuf,
    },
    PluginToggled {
        plugin_id: String,
        enabled: bool,
    },
    PanelUpdated {
        panel_id: String,
    },
    PanelRemoved {
        panel_id: String,
    },
    Navigated {
        route: String,
        inspector_tab: Option<String>,
    },
    WatcherError {
        message: String,
    },
}

/// High-level category of a watched extension file on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WatchedCategory {
    Theme,
    Layout,
    Rule,
    Skill,
    Plugin,
}

/// Classify a filesystem path under `presets/` or `~/.sonic/` into its extension category.
pub fn classify_watched_path(path: &Path) -> Option<WatchedCategory> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();

    let components: Vec<String> = path
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_ascii_lowercase())
        .collect();

    if components.iter().any(|c| c == "themes") && (ext == "toml" || ext == "json") {
        return Some(WatchedCategory::Theme);
    }
    if components.iter().any(|c| c == "layouts") && (ext == "toml" || ext == "json") {
        return Some(WatchedCategory::Layout);
    }
    if file_name == "layout.toml" || file_name == "layout.json" {
        return Some(WatchedCategory::Layout);
    }
    if components.iter().any(|c| c == "rules") && (ext == "toml" || ext == "json") {
        return Some(WatchedCategory::Rule);
    }
    if components.iter().any(|c| c == "skills") && file_name == "skill.md" {
        return Some(WatchedCategory::Skill);
    }
    if components.iter().any(|c| c == "plugins")
        && matches!(ext.as_str(), "toml" | "json" | "rhai" | "wasm")
    {
        return Some(WatchedCategory::Plugin);
    }
    None
}

/// Compute the default `~/.sonic` user customization subdirectories (`themes`, `plugins`, `layouts`, `rules`).
pub fn default_user_watch_dirs(user_sonic_dir: &Path) -> Vec<PathBuf> {
    ["themes", "plugins", "layouts", "rules"]
        .into_iter()
        .map(|sub| user_sonic_dir.join(sub))
        .collect()
}

/// RAII handle keeping the OS filesystem watcher alive until dropped.
pub struct HotReloadHandle {
    _watcher: RecommendedWatcher,
    watched_roots: Vec<PathBuf>,
}

impl HotReloadHandle {
    pub fn watched_roots(&self) -> &[PathBuf] {
        &self.watched_roots
    }
}

/// Spawn a debounced `notify` filesystem watcher over existing directories in `roots`,
/// invoking `on_change` for every relevant modified or created extension file.
pub fn spawn_filesystem_watcher<F>(
    roots: Vec<PathBuf>,
    event_tx: broadcast::Sender<ExtEvent>,
    on_change: F,
) -> ExtResult<HotReloadHandle>
where
    F: Fn(&Path) + Send + Sync + 'static,
{
    let last_seen: Arc<Mutex<HashMap<PathBuf, Instant>>> = Arc::new(Mutex::new(HashMap::new()));
    let debounce = Duration::from_millis(45);
    let callback = Arc::new(on_change);

    let mut watcher = notify::recommended_watcher({
        let event_tx = event_tx.clone();
        let last_seen = Arc::clone(&last_seen);
        let callback = Arc::clone(&callback);
        move |res: Result<Event, notify::Error>| match res {
            Ok(event) => {
                if !matches!(
                    event.kind,
                    EventKind::Create(_) | EventKind::Modify(_) | EventKind::Any
                ) {
                    return;
                }
                let now = Instant::now();
                for path in event.paths {
                    if classify_watched_path(&path).is_none() {
                        continue;
                    }
                    let should_fire = if let Ok(mut guard) = last_seen.lock() {
                        match guard.get(&path) {
                            Some(prev) if now.duration_since(*prev) < debounce => false,
                            _ => {
                                guard.insert(path.clone(), now);
                                true
                            }
                        }
                    } else {
                        true
                    };
                    if should_fire {
                        callback(&path);
                    }
                }
            }
            Err(err) => {
                let _ = event_tx.send(ExtEvent::WatcherError {
                    message: err.to_string(),
                });
            }
        }
    })?;

    let mut watched_roots = Vec::new();
    for root in roots {
        if root.exists() {
            watcher.watch(&root, RecursiveMode::Recursive)?;
            watched_roots.push(root);
        }
    }

    Ok(HotReloadHandle {
        _watcher: watcher,
        watched_roots,
    })
}
