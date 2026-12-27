//! Central `SonicLinuxApp` state orchestrating the 3-pane `opencode-desktop` shell,
//! Inbox Sidebar V2, Composer pickers (`@`, `/`), Right Context Drawer, Harness views,
//! keyboard shortcuts (`j`/`k`/`/`/`N`/`S`/`U`/`Ctrl+K`), and local-only daemon bridge.

use std::path::{Path, PathBuf};

use chrono::Utc;
use rune::TextEdit;
use serde::{Deserialize, Serialize};

use crate::daemon_client::{
    DEFAULT_AGENTD_URL, DEFAULT_SERVER_URL, DaemonBridge, DaemonCommand, DaemonEvent,
    LocalRuntimeStatus,
};
use crate::harness::{EffectiveCapabilities, HarnessState};
use crate::inbox::{
    InboxFilter, InboxState, SandboxProfile, SnoozePreset, ThreadStatus, TimelineEntry,
    TimelineEntryKind,
};
use crate::theme::{Locale, SonicTokens, ThemeMode};

/// Center workspace view mode (accessible from the bottom harness nav bar or `Ctrl+K`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CenterView {
    Session,
    Skills,
    Swarm,
    Diagnostics,
    Sandbox,
    Terminal,
    Worktrees,
    Settings,
}

impl CenterView {
    pub const ALL: [Self; 8] = [
        Self::Session,
        Self::Skills,
        Self::Swarm,
        Self::Diagnostics,
        Self::Sandbox,
        Self::Terminal,
        Self::Worktrees,
        Self::Settings,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Session => "session",
            Self::Skills => "skills",
            Self::Swarm => "swarm",
            Self::Diagnostics => "diagnostics",
            Self::Sandbox => "sandbox",
            Self::Terminal => "terminal",
            Self::Worktrees => "worktrees",
            Self::Settings => "settings",
        }
    }

    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Session => "Chat",
            Self::Skills => "Skills",
            Self::Swarm => "Swarm",
            Self::Diagnostics => "LSP",
            Self::Sandbox => "Box",
            Self::Terminal => "PTY",
            Self::Worktrees => "Diff",
            Self::Settings => "Set",
        }
    }

    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Session => "Session Timeline",
            Self::Skills => "Skills Manager (SKILL.md · skills.sh)",
            Self::Swarm => "Sub-Agent Swarm (15 Roles)",
            Self::Diagnostics => "LSP & Checkers Unified Diagnostics",
            Self::Sandbox => "Per-Session Linux Sandbox & Audit",
            Self::Terminal => "Sandbox Terminal (PTY)",
            Self::Worktrees => "Git Worktrees & Split Diff",
            Self::Settings => "Local-Only Settings & Locale",
        }
    }
}

/// Segmented tabs inside the toggleable Right Context Drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrawerTab {
    Diff,
    Terminal,
    Swarm,
    Diagnostics,
    Skills,
    Sandbox,
}

impl DrawerTab {
    pub const ALL: [Self; 6] = [
        Self::Diff,
        Self::Terminal,
        Self::Swarm,
        Self::Diagnostics,
        Self::Skills,
        Self::Sandbox,
    ];

    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Diff => "diff",
            Self::Terminal => "terminal",
            Self::Swarm => "swarm",
            Self::Diagnostics => "diagnostics",
            Self::Skills => "skills",
            Self::Sandbox => "sandbox",
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Diff => "Diff",
            Self::Terminal => "PTY",
            Self::Swarm => "Swarm",
            Self::Diagnostics => "Diag",
            Self::Skills => "Skills",
            Self::Sandbox => "Sandbox",
        }
    }
}

/// Autonomy level picker in the bottom composer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AutonomyLevel {
    Ask,
    AutoSafe,
    FullAuto,
}

impl AutonomyLevel {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Ask => "Ask",
            Self::AutoSafe => "Build",
            Self::FullAuto => "Auto",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Ask => Self::AutoSafe,
            Self::AutoSafe => Self::FullAuto,
            Self::FullAuto => Self::Ask,
        }
    }
}

/// Reasoning effort pill in the bottom composer (`opencode-desktop` model effort indicator).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    Max,
}

impl ReasoningEffort {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Low => "Low",
            Self::Medium => "Med",
            Self::High => "High",
            Self::Max => "Max",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Low => Self::Medium,
            Self::Medium => Self::High,
            Self::High => Self::Max,
            Self::Max => Self::Low,
        }
    }
}

/// Unified desktop application alias for `sonic-desktop`.
pub type SonicDesktopApp = SonicLinuxApp;

/// Complete live or headless state of the `sonic-desktop` Rune application.
pub struct SonicLinuxApp {
    pub workspace_root: PathBuf,
    pub theme_mode: ThemeMode,
    pub tokens: SonicTokens,
    pub locale: Locale,
    pub center_view: CenterView,
    pub home_landing: bool,
    pub inbox_filters_open: bool,
    pub sidebar_open: bool,
    pub drawer_open: bool,
    pub drawer_tab: DrawerTab,
    pub capabilities_popover_open: bool,
    pub palette_open: bool,
    pub search_bar_open: bool,
    pub speed_mode: bool,
    pub autonomy: AutonomyLevel,
    pub reasoning_effort: ReasoningEffort,
    pub active_model_idx: usize,
    pub available_models: Vec<String>,
    pub active_subagent_idx: usize,
    pub context_pills: Vec<String>,
    pub spinner_tick: usize,
    pub composer: TextEdit,
    pub search_input: TextEdit,
    pub palette_input: TextEdit,
    pub terminal_input: TextEdit,
    pub inbox: InboxState,
    pub harness: HarnessState,
    pub runtime: LocalRuntimeStatus,
    pub last_notice: Option<String>,
    bridge: Option<DaemonBridge>,
}

impl SonicLinuxApp {
    /// Creates a deterministic headless instance (no background network threads).
    #[must_use]
    pub fn new_headless(workspace_root: PathBuf) -> Self {
        let mut tokens = SonicTokens::for_mode(ThemeMode::OpenCodeObsidian);
        let tokens_file = workspace_root.join("design").join("tokens.json");
        let _ = tokens.apply_design_tokens_file(&tokens_file);

        let now = Utc::now();
        let inbox = InboxState::seeded(now);
        let harness = HarnessState::initialize(&workspace_root);

        Self {
            workspace_root,
            theme_mode: ThemeMode::OpenCodeObsidian,
            tokens,
            locale: Locale::En,
            center_view: CenterView::Session,
            home_landing: true,
            inbox_filters_open: false,
            sidebar_open: true,
            drawer_open: false,
            drawer_tab: DrawerTab::Diff,
            capabilities_popover_open: false,
            palette_open: false,
            search_bar_open: false,
            speed_mode: true,
            autonomy: AutonomyLevel::AutoSafe,
            reasoning_effort: ReasoningEffort::High,
            active_model_idx: 0,
            available_models: vec![
                "gemma-4-e4b-q4k · local".to_owned(),
                "gemma-4-26b-a4b · local".to_owned(),
                "qwen3-coder-30b · local".to_owned(),
                "deepseek-r1-14b · local".to_owned(),
            ],
            active_subagent_idx: 0,
            context_pills: Vec::new(),
            spinner_tick: 0,
            composer: TextEdit::new(""),
            search_input: TextEdit::new(""),
            palette_input: TextEdit::new(""),
            terminal_input: TextEdit::new(""),
            inbox,
            harness,
            runtime: LocalRuntimeStatus::default(),
            last_notice: None,
            bridge: None,
        }
    }

    /// Creates the live desktop instance bound to the detected workspace root.
    #[must_use]
    pub fn new_live() -> Self {
        Self::new_headless(detect_workspace_root())
    }

    /// Rune `setup` hook: starts the strictly local-only daemon bridge (`127.0.0.1`).
    pub fn on_setup(&mut self, waker: rune::Waker) {
        self.bridge = Some(DaemonBridge::spawn(
            self.runtime.agentd_url.clone(),
            self.runtime.server_url.clone(),
            waker,
        ));
    }

    /// Rune `poll` hook: drains async events from the local daemon bridge.
    pub fn on_poll(&mut self) -> bool {
        let events = match &self.bridge {
            Some(b) => b.drain_events(),
            None => return false,
        };
        if events.is_empty() {
            return false;
        }
        for ev in events {
            match ev {
                DaemonEvent::HealthUpdated {
                    agentd_online,
                    server_online,
                    decode_tok_per_sec,
                    vram_used_gib,
                    vram_total_gib,
                } => {
                    self.runtime.agentd_online = agentd_online;
                    self.runtime.server_online = server_online;
                    if let Some(tps) = decode_tok_per_sec {
                        self.runtime.decode_tok_per_sec = tps;
                    }
                    if let Some(used) = vram_used_gib {
                        self.runtime.vram_used_gib = used;
                    }
                    if let Some(total) = vram_total_gib {
                        self.runtime.vram_total_gib = total;
                    }
                }
                DaemonEvent::ChatReply {
                    thread_id,
                    reply,
                    tokens_est,
                } => {
                    if let Some(thr) = self.inbox.threads.iter_mut().find(|t| t.id == thread_id) {
                        thr.tokens_used = thr.tokens_used.saturating_add(tokens_est);
                        thr.status = ThreadStatus::Completed;
                        thr.updated_at = Utc::now();
                        thr.next_action = "Review response".to_owned();
                        let next_id = format!("tl-{}", thr.timeline.len() + 1);
                        thr.timeline.push(TimelineEntry {
                            id: next_id,
                            timestamp: Utc::now().format("%H:%M").to_string(),
                            kind: TimelineEntryKind::AssistantReply,
                            body: reply,
                            collapsed: false,
                        });
                    }
                }
                DaemonEvent::TerminalOutput { lines } => {
                    self.harness.terminal_lines.extend(lines);
                    if self.harness.terminal_lines.len() > 200 {
                        let drain = self.harness.terminal_lines.len() - 200;
                        self.harness.terminal_lines.drain(0..drain);
                    }
                }
            }
        }
        true
    }

    #[must_use]
    pub fn active_model(&self) -> &str {
        self.available_models
            .get(self.active_model_idx)
            .map(String::as_str)
            .unwrap_or("gemma-4-e4b-q4k · local")
    }

    #[must_use]
    pub fn active_subagent_name(&self) -> &str {
        self.harness
            .swarm
            .get(self.active_subagent_idx)
            .map(|r| r.id.as_str())
            .unwrap_or("coordinator")
    }

    #[must_use]
    pub fn active_sandbox_profile(&self) -> SandboxProfile {
        self.inbox
            .selected()
            .map(|t| t.sandbox)
            .unwrap_or(SandboxProfile::Strict)
    }

    #[must_use]
    pub fn active_capabilities(&self) -> EffectiveCapabilities {
        EffectiveCapabilities::for_profile(self.active_sandbox_profile())
    }

    pub fn set_theme(&mut self, mode: ThemeMode) {
        self.theme_mode = mode;
        self.tokens = SonicTokens::for_mode(mode);
        let tokens_file = self.workspace_root.join("design").join("tokens.json");
        let _ = self.tokens.apply_design_tokens_file(&tokens_file);
    }

    pub fn cycle_theme(&mut self) {
        self.set_theme(self.theme_mode.next());
    }

    pub fn toggle_locale(&mut self) {
        self.locale = self.locale.toggle();
    }

    pub fn toggle_speed_mode(&mut self) {
        self.speed_mode = !self.speed_mode;
        self.harness.audit_log.append(
            "engine.speed_mode",
            if self.speed_mode {
                "MTP-Tree ON"
            } else {
                "Standard decode"
            },
            "ALLOW",
        );
    }

    pub fn toggle_sidebar(&mut self) {
        self.sidebar_open = !self.sidebar_open;
    }

    pub fn toggle_drawer(&mut self) {
        self.drawer_open = !self.drawer_open;
    }

    pub fn cycle_effort(&mut self) {
        self.reasoning_effort = self.reasoning_effort.next();
    }

    #[must_use]
    pub fn spinner_glyph(&self) -> &'static str {
        const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        FRAMES[self.spinner_tick % FRAMES.len()]
    }

    pub fn add_context_pill(&mut self, pill: &str) {
        if !self.context_pills.iter().any(|p| p == pill) {
            self.context_pills.push(pill.to_owned());
        }
    }

    pub fn remove_context_pill(&mut self, pill: &str) {
        self.context_pills.retain(|p| p != pill);
    }

    pub fn approve_pending(&mut self, session_wide: bool) {
        let id = self.inbox.selected_id.clone();
        if self.inbox.resolve_approval(&id, true, session_wide) {
            let scope = if session_wide { "session" } else { "once" };
            self.harness
                .audit_log
                .append("approval.grant", &id, &format!("ALLOW ({scope})"));
            self.last_notice = Some(format!(
                "Approved ({scope}) and logged to SHA-256 audit chain."
            ));
        }
    }

    pub fn deny_pending(&mut self) {
        let id = self.inbox.selected_id.clone();
        if self.inbox.resolve_approval(&id, false, false) {
            self.harness.audit_log.append("approval.deny", &id, "DENY");
            self.last_notice = Some("Denied pending action; thread paused for review.".to_owned());
        }
    }

    pub fn fork_selected(&mut self) {
        let id = self.inbox.selected_id.clone();
        if let Some(new_id) = self.inbox.fork_thread(&id) {
            self.center_view = CenterView::Session;
            self.last_notice = Some(format!("Forked thread -> {new_id}"));
        }
    }

    pub fn open_drawer_tab(&mut self, tab: DrawerTab) {
        self.drawer_tab = tab;
        self.drawer_open = true;
    }

    pub fn open_home(&mut self) {
        self.center_view = CenterView::Session;
        self.home_landing = true;
        self.palette_open = false;
    }

    pub fn toggle_inbox_filters(&mut self) {
        self.inbox_filters_open = !self.inbox_filters_open;
    }

    pub fn set_center_view(&mut self, view: CenterView) {
        self.center_view = view;
        self.palette_open = false;
    }

    pub fn select_thread(&mut self, id: &str) {
        self.inbox.selected_id = id.to_owned();
        self.inbox.mark_read(id);
        self.center_view = CenterView::Session;
        self.home_landing = false;
        self.palette_open = false;
    }

    pub fn new_session(&mut self) {
        let model = self.active_model().to_owned();
        let proj = self.inbox.active_project.clone();
        let id = self.inbox.create_new_session(Some(&proj), &model);
        self.center_view = CenterView::Session;
        self.home_landing = true;
        self.harness
            .audit_log
            .append("session.create", &id, "ALLOW (bwrap:strict)");
    }

    pub fn cycle_model(&mut self) {
        if !self.available_models.is_empty() {
            self.active_model_idx = (self.active_model_idx + 1) % self.available_models.len();
            let m = self.active_model().to_owned();
            if let Some(thr) = self.inbox.selected_mut() {
                thr.model = m;
            }
        }
    }

    pub fn cycle_subagent(&mut self) {
        if !self.harness.swarm.is_empty() {
            self.active_subagent_idx = (self.active_subagent_idx + 1) % self.harness.swarm.len();
        }
    }

    pub fn cycle_sandbox_profile(&mut self) {
        let next = self.active_sandbox_profile().next();
        self.set_sandbox_profile(next);
    }

    pub fn set_sandbox_profile(&mut self, profile: SandboxProfile) {
        if let Some(thr) = self.inbox.selected_mut() {
            thr.sandbox = profile;
        }
        self.harness.audit_log.append(
            "sandbox.profile",
            profile.short_badge(),
            "ALLOW (loopback-only)",
        );
    }

    pub fn cycle_autonomy(&mut self) {
        self.autonomy = self.autonomy.next();
    }

    pub fn sync_search_query(&mut self) {
        self.inbox.search_query = self.search_input.text.clone();
    }

    pub fn toggle_timeline_entry(&mut self, entry_id: &str) {
        if let Some(thr) = self.inbox.selected_mut()
            && let Some(item) = thr.timeline.iter_mut().find(|e| e.id == entry_id)
        {
            item.collapsed = !item.collapsed;
        }
    }

    pub fn insert_composer_token(&mut self, snippet: &str) {
        if !self.composer.text.is_empty() && !self.composer.text.ends_with(' ') {
            self.composer.text.push(' ');
        }
        self.composer.text.push_str(snippet);
        self.composer.text.push(' ');
        let len = self.composer.text.len();
        self.composer.focus = len;
        self.composer.anchor = len;
    }

    /// Submits the current composer prompt (handles `/` slash commands locally or dispatches
    /// to local `sonic-server` on `127.0.0.1:11435`).
    pub fn submit_composer(&mut self) {
        let prompt = self.composer.text.trim().to_owned();
        if prompt.is_empty() {
            return;
        }
        self.composer.text.clear();
        self.composer.focus = 0;
        self.composer.anchor = 0;

        // Built-in local slash commands
        match prompt.as_str() {
            "/new" => {
                self.new_session();
                return;
            }
            "/speed" => {
                self.toggle_speed_mode();
                self.last_notice = Some(format!(
                    "Sonic Speed Mode: {}",
                    if self.speed_mode { "ON" } else { "OFF" }
                ));
                return;
            }
            "/fix" | "/fix-all" => {
                let n = self.harness.fix_all_diagnostics();
                self.last_notice = Some(format!("Applied {n} autofixes across LSP & checkers"));
                self.open_drawer_tab(DrawerTab::Diagnostics);
                return;
            }
            "/sandbox" => {
                self.set_center_view(CenterView::Sandbox);
                return;
            }
            "/swarm" => {
                self.set_center_view(CenterView::Swarm);
                return;
            }
            "/skills" => {
                self.set_center_view(CenterView::Skills);
                return;
            }
            "/rtl" => {
                self.toggle_locale();
                return;
            }
            _ => {}
        }

        self.home_landing = false;
        let model = self.active_model().to_owned();
        let speed = self.speed_mode;
        let now = Utc::now();
        let Some(thr) = self.inbox.selected_mut() else {
            return;
        };
        let thread_id = thr.id.clone();
        let ts = now.format("%H:%M").to_string();
        let next_id = format!("tl-{}", thr.timeline.len() + 1);
        thr.timeline.push(TimelineEntry {
            id: next_id,
            timestamp: ts,
            kind: TimelineEntryKind::UserPrompt,
            body: prompt.clone(),
            collapsed: false,
        });
        thr.status = ThreadStatus::Running;
        thr.updated_at = now;
        thr.next_action = "Running local inference".to_owned();
        let prompt_tokens = ((prompt.len() / 4) as u64).max(8);
        thr.tokens_used = thr.tokens_used.saturating_add(prompt_tokens);

        if let Some(ref bridge) = self.bridge {
            bridge.send(DaemonCommand::SendChat {
                thread_id,
                model,
                prompt,
                speed_mode: speed,
            });
        } else {
            // Deterministic immediate response in headless test mode
            let reply_id = format!("tl-{}", thr.timeline.len() + 1);
            thr.timeline.push(TimelineEntry {
                id: reply_id,
                timestamp: now.format("%H:%M").to_string(),
                kind: TimelineEntryKind::AssistantReply,
                body: format!(
                    "[local headless] Recorded prompt for {model} (speed={speed}). Connect sonic-server at {DEFAULT_SERVER_URL}."
                ),
                collapsed: false,
            });
            thr.status = ThreadStatus::Completed;
            thr.next_action = "Review response".to_owned();
        }
    }

    /// Executes a command inside the local PTY/sandbox terminal drawer/view.
    pub fn submit_terminal_command(&mut self) {
        let cmd = self.terminal_input.text.trim().to_owned();
        if cmd.is_empty() {
            return;
        }
        self.terminal_input.text.clear();
        self.terminal_input.focus = 0;
        self.terminal_input.anchor = 0;

        self.harness.audit_log.append(
            "pty.exec",
            &cmd,
            self.active_sandbox_profile().short_badge(),
        );
        if let Some(ref bridge) = self.bridge {
            bridge.send(DaemonCommand::RunLocalCommand { command: cmd });
        } else {
            self.harness.terminal_lines.push(format!("$ {cmd}"));
            self.harness.terminal_lines.push(format!(
                "[bwrap:{}] queued locally on {DEFAULT_AGENTD_URL}",
                self.active_sandbox_profile().label()
            ));
        }
    }

    pub fn refresh_local_daemons(&mut self) {
        if let Some(ref bridge) = self.bridge {
            bridge.send(DaemonCommand::RefreshHealth);
        }
    }

    pub fn execute_palette_item(&mut self, id: &str) {
        self.palette_open = false;
        self.palette_input.text.clear();
        if let Some(tid) = id.strip_prefix("thread:") {
            self.select_thread(tid);
            return;
        }
        match id {
            "act:new" => self.new_session(),
            "act:speed" => self.toggle_speed_mode(),
            "act:drawer" => self.toggle_drawer(),
            "act:theme" => self.cycle_theme(),
            "act:locale" => self.toggle_locale(),
            "view:skills" => self.set_center_view(CenterView::Skills),
            "view:swarm" => self.set_center_view(CenterView::Swarm),
            "view:diagnostics" => self.set_center_view(CenterView::Diagnostics),
            "view:sandbox" => self.set_center_view(CenterView::Sandbox),
            "view:terminal" => self.set_center_view(CenterView::Terminal),
            "view:worktrees" => self.set_center_view(CenterView::Worktrees),
            "view:settings" => self.set_center_view(CenterView::Settings),
            _ => {}
        }
    }

    /// Handles Inbox V2 keyboard shortcuts (`j`, `k`, `/`, `N`, `S`, `U`, `Ctrl+K`, `Esc`).
    pub fn handle_key_shortcut(&mut self, key: &str, ctrl: bool, shift: bool) -> bool {
        if ctrl && key.eq_ignore_ascii_case("k") {
            self.palette_open = !self.palette_open;
            self.capabilities_popover_open = false;
            return true;
        }
        if ctrl && shift && key.eq_ignore_ascii_case("t") {
            self.cycle_theme();
            return true;
        }
        if ctrl && !shift && key.eq_ignore_ascii_case("i") {
            self.toggle_drawer();
            return true;
        }
        if ctrl {
            return false;
        }

        match key {
            "j" => {
                self.inbox.move_selection(1);
                true
            }
            "k" => {
                self.inbox.move_selection(-1);
                true
            }
            "/" => {
                self.search_bar_open = true;
                true
            }
            "N" | "n" => {
                self.new_session();
                true
            }
            "S" | "s" => {
                let sel = self.inbox.selected_id.clone();
                let is_settled = self.inbox.selected().is_some_and(|t| t.is_settled());
                if is_settled {
                    self.inbox.unsettle_thread(&sel, Utc::now());
                } else {
                    self.inbox.settle_thread(&sel, Utc::now());
                }
                true
            }
            "U" | "u" => {
                let sel = self.inbox.selected_id.clone();
                if self.inbox.unsettle_thread(&sel, Utc::now()) {
                    return true;
                }
                // Otherwise unsettle the most recently settled thread for ergonomic undo
                if let Some(first_settled) = self
                    .inbox
                    .threads
                    .iter()
                    .find(|t| t.is_settled())
                    .map(|t| t.id.clone())
                {
                    self.inbox.unsettle_thread(&first_settled, Utc::now());
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    pub fn snooze_selected(&mut self, preset: SnoozePreset) {
        let sel = self.inbox.selected_id.clone();
        if self.inbox.snooze_thread(&sel, preset, Utc::now()).is_some() {
            self.harness
                .audit_log
                .append("inbox.snooze", &sel, preset.label());
        }
    }

    pub fn set_inbox_filter(&mut self, filter: InboxFilter) {
        self.inbox.filter = filter;
        if filter == InboxFilter::Settled {
            self.inbox.settled_expanded = true;
        }
    }
}

/// Detects the Sonic workspace root from current dir or executable ancestors.
#[must_use]
pub fn detect_workspace_root() -> PathBuf {
    if let Ok(cwd) = std::env::current_dir() {
        for anc in cwd.ancestors() {
            if is_sonic_workspace(anc) {
                return anc.to_path_buf();
            }
        }
        return cwd;
    }
    PathBuf::from(".")
}

fn is_sonic_workspace(dir: &Path) -> bool {
    dir.join("Cargo.toml").is_file() && dir.join("crates").is_dir()
}
