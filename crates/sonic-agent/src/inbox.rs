//! T3 Code Sidebar-V2 Inbox Thread Store: SQLite WAL + FTS5 persistent store for flat inbox
//! threads, reversible auto-settle sweeps, snooze presets, branching, bulk actions, and exports.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Datelike, Duration, TimeZone, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::error::AgentError;

/// Default inactivity threshold in days before `auto_settle_sweep` settles a thread.
pub const DEFAULT_AUTO_SETTLE_DAYS: i64 = 3;

/// Live lifecycle status of an inbox thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InboxStatus {
    Running,
    NeedsApproval,
    Idle,
    Failed,
    Settled,
}

impl InboxStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::NeedsApproval => "needs_approval",
            Self::Idle => "idle",
            Self::Failed => "failed",
            Self::Settled => "settled",
        }
    }

    fn from_db(raw: &str) -> Self {
        match raw {
            "running" => Self::Running,
            "needs_approval" => Self::NeedsApproval,
            "failed" => Self::Failed,
            "settled" => Self::Settled,
            _ => Self::Idle,
        }
    }

    /// Lower rank means higher urgency when sorting by status/priority.
    #[must_use]
    pub const fn urgency_rank(self) -> u8 {
        match self {
            Self::NeedsApproval => 0,
            Self::Failed => 1,
            Self::Running => 2,
            Self::Idle => 3,
            Self::Settled => 4,
        }
    }
}

/// Pull request status associated with a thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrState {
    Open,
    ChecksRunning,
    ChecksPassed,
    ReviewRequired,
    Merged,
    Closed,
}

impl PrState {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::ChecksRunning => "checks_running",
            Self::ChecksPassed => "checks_passed",
            Self::ReviewRequired => "review_required",
            Self::Merged => "merged",
            Self::Closed => "closed",
        }
    }

    fn from_db(raw: &str) -> Option<Self> {
        match raw {
            "open" => Some(Self::Open),
            "checks_running" => Some(Self::ChecksRunning),
            "checks_passed" => Some(Self::ChecksPassed),
            "review_required" => Some(Self::ReviewRequired),
            "merged" => Some(Self::Merged),
            "closed" => Some(Self::Closed),
            _ => None,
        }
    }

    #[must_use]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Merged | Self::Closed)
    }
}

/// Next suggested user action rendered on an inbox thread row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SuggestedAction {
    Approve,
    Retry,
    OpenPr,
    Settle,
    ReviewDiff,
    Resume,
    #[default]
    None,
}

impl SuggestedAction {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approve => "approve",
            Self::Retry => "retry",
            Self::OpenPr => "open_pr",
            Self::Settle => "settle",
            Self::ReviewDiff => "review_diff",
            Self::Resume => "resume",
            Self::None => "none",
        }
    }

    fn from_db(raw: &str) -> Self {
        match raw {
            "approve" => Self::Approve,
            "retry" => Self::Retry,
            "open_pr" => Self::OpenPr,
            "settle" => Self::Settle,
            "review_diff" => Self::ReviewDiff,
            "resume" => Self::Resume,
            _ => Self::None,
        }
    }
}

/// Kind of timeline entry inside an inbox thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimelineItemKind {
    User,
    Assistant,
    Reasoning,
    ToolCall,
    Diff,
    Diagnostic,
    Approval,
    Error,
}

impl TimelineItemKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Reasoning => "reasoning",
            Self::ToolCall => "tool_call",
            Self::Diff => "diff",
            Self::Diagnostic => "diagnostic",
            Self::Approval => "approval",
            Self::Error => "error",
        }
    }

    fn from_db(raw: &str) -> Self {
        match raw {
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "reasoning" => Self::Reasoning,
            "tool_call" => Self::ToolCall,
            "diff" => Self::Diff,
            "diagnostic" => Self::Diagnostic,
            "approval" => Self::Approval,
            _ => Self::Error,
        }
    }
}

/// Single timeline item stored in `inbox_messages`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimelineMessage {
    pub id: String,
    pub thread_id: String,
    pub seq: i64,
    pub kind: TimelineItemKind,
    pub content: String,
    pub metadata: Value,
    pub created_at: DateTime<Utc>,
}

/// Input payload for appending a new timeline item to a thread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewTimelineMessage {
    pub kind: TimelineItemKind,
    pub content: String,
    #[serde(default)]
    pub metadata: Value,
    pub created_at: Option<DateTime<Utc>>,
}

/// Complete inbox thread record (T3 Code Sidebar-V2 data model).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InboxThread {
    pub id: String,
    pub project: String,
    pub title: String,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    pub last_activity_at: DateTime<Utc>,
    pub status: InboxStatus,
    pub unread: bool,
    pub pinned: bool,
    pub starred: bool,
    pub archived: bool,
    pub snoozed_until: Option<DateTime<Utc>>,
    pub model: String,
    pub sandbox_profile: String,
    pub tokens_used: u64,
    pub estimated_cost_usd: f64,
    pub budget_limit_usd: Option<f64>,
    pub pr_number: Option<u64>,
    pub pr_state: Option<PrState>,
    pub tags: Vec<String>,
    pub folder: Option<String>,
    pub summary: String,
    pub suggested_action: SuggestedAction,
    pub messages: Vec<TimelineMessage>,
}

/// Input payload for creating a new inbox thread.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewInboxThread {
    pub id: Option<String>,
    pub project: String,
    pub title: String,
    pub status: InboxStatus,
    pub model: String,
    pub sandbox_profile: String,
    pub budget_limit_usd: Option<f64>,
    pub tags: Vec<String>,
    pub folder: Option<String>,
    pub summary: String,
    pub suggested_action: SuggestedAction,
    pub created_at: Option<DateTime<Utc>>,
}

impl Default for NewInboxThread {
    fn default() -> Self {
        Self {
            id: None,
            project: "default".to_owned(),
            title: "New Thread".to_owned(),
            status: InboxStatus::Idle,
            model: "gemma-4-e4b".to_owned(),
            sandbox_profile: "restricted_shell".to_owned(),
            budget_limit_usd: None,
            tags: Vec::new(),
            folder: None,
            summary: String::new(),
            suggested_action: SuggestedAction::None,
            created_at: None,
        }
    }
}

/// Snooze duration presets matching T3 Code Sidebar-V2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnoozePreset {
    OneHour,
    TomorrowNineAm,
    NextMondayNineAm,
    Custom(DateTime<Utc>),
}

/// Computes the UTC wake-up timestamp for a snooze preset relative to `now`.
#[must_use]
pub fn compute_snooze_until(preset: SnoozePreset, now: DateTime<Utc>) -> DateTime<Utc> {
    match preset {
        SnoozePreset::OneHour => now + Duration::hours(1),
        SnoozePreset::TomorrowNineAm => {
            let tomorrow = (now + Duration::days(1)).date_naive();
            Utc.with_ymd_and_hms(tomorrow.year(), tomorrow.month(), tomorrow.day(), 9, 0, 0)
                .single()
                .unwrap_or_else(|| now + Duration::days(1))
        }
        SnoozePreset::NextMondayNineAm => {
            let days_from_mon = i64::from(now.weekday().num_days_from_monday());
            let days_until_next_mon = if days_from_mon == 0 {
                7
            } else {
                7 - days_from_mon
            };
            let target_date = (now + Duration::days(days_until_next_mon)).date_naive();
            Utc.with_ymd_and_hms(
                target_date.year(),
                target_date.month(),
                target_date.day(),
                9,
                0,
                0,
            )
            .single()
            .unwrap_or_else(|| now + Duration::days(days_until_next_mon))
        }
        SnoozePreset::Custom(ts) => ts,
    }
}

/// Sidebar-V2 thread filter tabs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InboxFilter {
    All,
    Active,
    NeedsMe,
    Failed,
    Settled,
    Starred,
}

/// Sidebar-V2 sort orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InboxSort {
    Recent,
    Priority,
    Status,
}

/// Bulk action applied to a batch of thread IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum BulkAction {
    Settle,
    Archive,
    Unarchive,
    Delete,
    MarkRead,
    MarkUnread,
    AddTag { tag: String },
}

/// Summary returned by `InboxStore::bulk_action`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BulkActionReport {
    pub affected_ids: Vec<String>,
    pub missing_ids: Vec<String>,
}

/// Scored result returned by `InboxStore::search`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InboxSearchHit {
    pub thread: InboxThread,
    pub score: f64,
    pub fts_matched: bool,
    pub fuzzy_score: f64,
}

/// Query parameters for `InboxStore::query_threads`.
#[derive(Debug, Clone, Default)]
pub struct InboxQuery {
    pub filter: Option<InboxFilter>,
    pub sort: Option<InboxSort>,
    pub project: Option<String>,
    pub tag: Option<String>,
    pub folder: Option<String>,
    pub include_archived: bool,
    pub include_snoozed: bool,
    pub now: Option<DateTime<Utc>>,
}

/// SQLite WAL + FTS5 persistent store for Sonic's flat inbox threads (`inbox.db`).
#[derive(Clone)]
pub struct InboxStore {
    db_path: PathBuf,
    conn: Arc<Mutex<Connection>>,
}

impl std::fmt::Debug for InboxStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InboxStore")
            .field("db_path", &self.db_path)
            .finish()
    }
}

impl InboxStore {
    /// Opens or creates `inbox.db` inside `path` (if `path` is a directory or lacks `.db`/`.sqlite`,
    /// `<path>/inbox.db` is used; otherwise `path` itself is opened as the SQLite file).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AgentError> {
        let raw_path = path.as_ref();
        let db_path = match raw_path.extension().and_then(|e| e.to_str()) {
            Some("db" | "sqlite" | "sqlite3") => {
                if let Some(parent) = raw_path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                raw_path.to_path_buf()
            }
            _ => {
                std::fs::create_dir_all(raw_path)?;
                raw_path.join("inbox.db")
            }
        };

        let conn = Connection::open(&db_path)?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -16000;
             PRAGMA mmap_size = 67108864;
             PRAGMA wal_autocheckpoint = 4000;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;

             CREATE TABLE IF NOT EXISTS inbox_threads (
                 id TEXT PRIMARY KEY,
                 project TEXT NOT NULL,
                 title TEXT NOT NULL,
                 created_at TEXT NOT NULL,
                 updated_at TEXT NOT NULL,
                 last_activity_at TEXT NOT NULL,
                 status TEXT NOT NULL,
                 unread INTEGER NOT NULL DEFAULT 1,
                 pinned INTEGER NOT NULL DEFAULT 0,
                 starred INTEGER NOT NULL DEFAULT 0,
                 archived INTEGER NOT NULL DEFAULT 0,
                 snoozed_until TEXT,
                 model TEXT NOT NULL,
                 sandbox_profile TEXT NOT NULL,
                 tokens_used INTEGER NOT NULL DEFAULT 0,
                 estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                 budget_limit_usd REAL,
                 pr_number INTEGER,
                 pr_state TEXT,
                 tags_json TEXT NOT NULL DEFAULT '[]',
                 folder TEXT,
                 summary TEXT NOT NULL DEFAULT '',
                 suggested_action TEXT NOT NULL DEFAULT 'none'
             );

             CREATE INDEX IF NOT EXISTS idx_inbox_threads_status
                 ON inbox_threads(status, last_activity_at DESC);
             CREATE INDEX IF NOT EXISTS idx_inbox_threads_project
                 ON inbox_threads(project, archived);

             CREATE TABLE IF NOT EXISTS inbox_messages (
                 id TEXT PRIMARY KEY,
                 thread_id TEXT NOT NULL,
                 seq INTEGER NOT NULL,
                 kind TEXT NOT NULL,
                 content TEXT NOT NULL,
                 metadata_json TEXT NOT NULL DEFAULT 'null',
                 created_at TEXT NOT NULL,
                 FOREIGN KEY(thread_id) REFERENCES inbox_threads(id) ON DELETE CASCADE
             );

             CREATE INDEX IF NOT EXISTS idx_inbox_messages_thread_seq
                 ON inbox_messages(thread_id, seq ASC);

             CREATE VIRTUAL TABLE IF NOT EXISTS inbox_threads_fts USING fts5(
                 thread_id UNINDEXED,
                 title,
                 project,
                 summary,
                 tags,
                 folder,
                 messages_text
             );",
        )?;

        Ok(Self {
            db_path,
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    #[must_use]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Creates a new inbox thread and indexes it in FTS5.
    pub fn create_thread(&self, input: NewInboxThread) -> Result<InboxThread, AgentError> {
        let id = input.id.unwrap_or_else(|| Uuid::new_v4().to_string());
        let now = input.created_at.unwrap_or_else(Utc::now);
        let tags_json = serde_json::to_string(&input.tags)?;

        let conn = self.lock_conn()?;
        conn.execute_batch("BEGIN IMMEDIATE;")?;
        let tx_res = (|| -> Result<InboxThread, AgentError> {
            conn.execute(
                "INSERT INTO inbox_threads (
                     id, project, title, created_at, updated_at, last_activity_at,
                     status, unread, pinned, starred, archived, snoozed_until,
                     model, sandbox_profile, tokens_used, estimated_cost_usd, budget_limit_usd,
                     pr_number, pr_state, tags_json, folder, summary, suggested_action
                 ) VALUES (
                     ?1, ?2, ?3, ?4, ?5, ?6,
                     ?7, 1, 0, 0, 0, NULL,
                     ?8, ?9, 0, 0.0, ?10,
                     NULL, NULL, ?11, ?12, ?13, ?14
                 )",
                params![
                    id,
                    input.project,
                    input.title,
                    now.to_rfc3339(),
                    now.to_rfc3339(),
                    now.to_rfc3339(),
                    input.status.as_str(),
                    input.model,
                    input.sandbox_profile,
                    input.budget_limit_usd,
                    tags_json,
                    input.folder,
                    input.summary,
                    input.suggested_action.as_str(),
                ],
            )?;
            let rowid = conn.last_insert_rowid();
            let tags_text = input.tags.join(" ");
            let folder_text = input.folder.as_deref().unwrap_or("");
            conn.execute(
                "INSERT INTO inbox_threads_fts (rowid, thread_id, title, project, summary, tags, folder, messages_text)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, '')",
                params![
                    rowid,
                    id,
                    input.title,
                    input.project,
                    input.summary,
                    tags_text,
                    folder_text,
                ],
            )?;
            Ok(InboxThread {
                id,
                project: input.project,
                title: input.title,
                created_at: now,
                updated_at: now,
                last_activity_at: now,
                status: input.status,
                unread: true,
                pinned: false,
                starred: false,
                archived: false,
                snoozed_until: None,
                model: input.model,
                sandbox_profile: input.sandbox_profile,
                tokens_used: 0,
                estimated_cost_usd: 0.0,
                budget_limit_usd: input.budget_limit_usd,
                pr_number: None,
                pr_state: None,
                tags: input.tags,
                folder: input.folder,
                summary: input.summary,
                suggested_action: input.suggested_action,
                messages: Vec::new(),
            })
        })();
        match tx_res {
            Ok(thread) => {
                conn.execute_batch("COMMIT;")?;
                Ok(thread)
            }
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                Err(err)
            }
        }
    }

    /// Retrieves a single thread together with its full ordered timeline messages.
    pub fn get_thread(&self, thread_id: &str) -> Result<Option<InboxThread>, AgentError> {
        let conn = self.lock_conn()?;
        load_thread_by_id(&conn, thread_id)
    }

    /// Appends a timeline message to `thread_id`.
    ///
    /// Reversible auto-settle guarantee: if the thread was `Settled`, appending new activity
    /// immediately unsettles it back to active (`Idle`, or `Running` for assistant/tool/reasoning,
    /// `NeedsApproval` for approval, `Failed` for error), marks it `unread = true`, and clears snooze.
    pub fn append_message(
        &self,
        thread_id: &str,
        msg: NewTimelineMessage,
    ) -> Result<TimelineMessage, AgentError> {
        let conn = self.lock_conn()?;
        let Some(existing) = load_thread_header(&conn, thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };

        let next_seq: i64 = conn.query_row(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM inbox_messages WHERE thread_id = ?1",
            params![thread_id],
            |row| row.get(0),
        )?;

        let msg_id = Uuid::new_v4().to_string();
        let ts = msg.created_at.unwrap_or_else(Utc::now);
        let metadata_json = serde_json::to_string(&msg.metadata)?;

        // Reversible settle: any new activity on a settled thread wakes it back up!
        let next_status = match (existing.status, msg.kind) {
            (_, TimelineItemKind::Approval) => InboxStatus::NeedsApproval,
            (_, TimelineItemKind::Error) => InboxStatus::Failed,
            (InboxStatus::Settled, TimelineItemKind::User) => InboxStatus::Idle,
            (InboxStatus::Settled, _) => InboxStatus::Running,
            (other, _) => other,
        };
        let next_action = match next_status {
            InboxStatus::NeedsApproval => SuggestedAction::Approve,
            InboxStatus::Failed => SuggestedAction::Retry,
            _ => existing.suggested_action,
        };

        conn.execute_batch("BEGIN IMMEDIATE;")?;
        let tx_res = (|| -> Result<(), AgentError> {
            conn.execute(
                "INSERT INTO inbox_messages (id, thread_id, seq, kind, content, metadata_json, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    msg_id,
                    thread_id,
                    next_seq,
                    msg.kind.as_str(),
                    msg.content,
                    metadata_json,
                    ts.to_rfc3339(),
                ],
            )?;

            conn.execute(
                "UPDATE inbox_threads
                 SET updated_at = ?1,
                     last_activity_at = ?2,
                     status = ?3,
                     unread = 1,
                     snoozed_until = NULL,
                     suggested_action = ?4
                 WHERE id = ?5",
                params![
                    ts.to_rfc3339(),
                    ts.to_rfc3339(),
                    next_status.as_str(),
                    next_action.as_str(),
                    thread_id,
                ],
            )?;

            reindex_thread_fts(&conn, thread_id)?;
            Ok(())
        })();
        match tx_res {
            Ok(()) => conn.execute_batch("COMMIT;")?,
            Err(err) => {
                let _ = conn.execute_batch("ROLLBACK;");
                return Err(err);
            }
        }

        Ok(TimelineMessage {
            id: msg_id,
            thread_id: thread_id.to_owned(),
            seq: next_seq,
            kind: msg.kind,
            content: msg.content,
            metadata: msg.metadata,
            created_at: ts,
        })
    }

    /// Updates a thread's status and suggested action.
    pub fn set_status(
        &self,
        thread_id: &str,
        status: InboxStatus,
        suggested_action: Option<SuggestedAction>,
    ) -> Result<InboxThread, AgentError> {
        let conn = self.lock_conn()?;
        let now = Utc::now().to_rfc3339();
        let rows = if let Some(action) = suggested_action {
            conn.execute(
                "UPDATE inbox_threads SET status = ?1, suggested_action = ?2, updated_at = ?3 WHERE id = ?4",
                params![status.as_str(), action.as_str(), now, thread_id],
            )?
        } else {
            conn.execute(
                "UPDATE inbox_threads SET status = ?1, updated_at = ?2 WHERE id = ?3",
                params![status.as_str(), now, thread_id],
            )?
        };
        if rows == 0 {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        }
        load_thread_by_id(&conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Updates thread boolean flags (`unread`, `pinned`, `starred`, `archived`).
    pub fn set_flags(
        &self,
        thread_id: &str,
        unread: Option<bool>,
        pinned: Option<bool>,
        starred: Option<bool>,
        archived: Option<bool>,
    ) -> Result<InboxThread, AgentError> {
        let conn = self.lock_conn()?;
        let Some(existing) = load_thread_header(&conn, thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        let now = Utc::now().to_rfc3339();
        conn.execute(
            "UPDATE inbox_threads
             SET unread = ?1, pinned = ?2, starred = ?3, archived = ?4, updated_at = ?5
             WHERE id = ?6",
            params![
                i32::from(unread.unwrap_or(existing.unread)),
                i32::from(pinned.unwrap_or(existing.pinned)),
                i32::from(starred.unwrap_or(existing.starred)),
                i32::from(archived.unwrap_or(existing.archived)),
                now,
                thread_id,
            ],
        )?;
        load_thread_by_id(&conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Updates token usage and estimated USD cost for a thread.
    pub fn record_usage(
        &self,
        thread_id: &str,
        additional_tokens: u64,
        additional_cost_usd: f64,
    ) -> Result<InboxThread, AgentError> {
        let conn = self.lock_conn()?;
        let now = Utc::now().to_rfc3339();
        let rows = conn.execute(
            "UPDATE inbox_threads
             SET tokens_used = tokens_used + ?1,
                 estimated_cost_usd = estimated_cost_usd + ?2,
                 updated_at = ?3
             WHERE id = ?4",
            params![
                additional_tokens as i64,
                additional_cost_usd,
                now,
                thread_id
            ],
        )?;
        if rows == 0 {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        }
        load_thread_by_id(&conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Updates tags, folder, or summary and refreshes FTS5 index.
    pub fn update_organization(
        &self,
        thread_id: &str,
        tags: Option<Vec<String>>,
        folder: Option<Option<String>>,
        summary: Option<String>,
    ) -> Result<InboxThread, AgentError> {
        let conn = self.lock_conn()?;
        let Some(existing) = load_thread_header(&conn, thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        let next_tags = tags.unwrap_or(existing.tags);
        let next_folder = folder.unwrap_or(existing.folder);
        let next_summary = summary.unwrap_or(existing.summary);
        let tags_json = serde_json::to_string(&next_tags)?;
        let now = Utc::now().to_rfc3339();

        conn.execute(
            "UPDATE inbox_threads
             SET tags_json = ?1, folder = ?2, summary = ?3, updated_at = ?4
             WHERE id = ?5",
            params![tags_json, next_folder, next_summary, now, thread_id],
        )?;
        reindex_thread_fts(&conn, thread_id)?;
        load_thread_by_id(&conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Updates the PR number and PR state. Whenever `pr_state` transitions to `Merged` or `Closed`,
    /// the thread is automatically settled!
    pub fn set_pr_state(
        &self,
        thread_id: &str,
        pr_number: Option<u64>,
        pr_state: PrState,
    ) -> Result<InboxThread, AgentError> {
        let conn = self.lock_conn()?;
        let Some(existing) = load_thread_header(&conn, thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        let next_pr_num = pr_number.or(existing.pr_number).map(|n| n as i64);
        let (next_status, next_action) = if pr_state.is_terminal() {
            (InboxStatus::Settled, SuggestedAction::None)
        } else {
            let act = match pr_state {
                PrState::ChecksPassed => SuggestedAction::OpenPr,
                PrState::ReviewRequired => SuggestedAction::ReviewDiff,
                _ => existing.suggested_action,
            };
            (existing.status, act)
        };
        let now = Utc::now().to_rfc3339();

        conn.execute(
            "UPDATE inbox_threads
             SET pr_number = ?1,
                 pr_state = ?2,
                 status = ?3,
                 suggested_action = ?4,
                 updated_at = ?5
             WHERE id = ?6",
            params![
                next_pr_num,
                pr_state.as_str(),
                next_status.as_str(),
                next_action.as_str(),
                now,
                thread_id,
            ],
        )?;
        load_thread_by_id(&conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Runs the auto-settle sweep:
    /// 1. Settles non-settled threads inactive for `>= inactive_days` days (default 3 days).
    /// 2. Settles any non-settled thread whose `pr_state` is `Merged` or `Closed`.
    ///
    /// Returns the list of newly settled thread IDs.
    pub fn auto_settle_sweep(
        &self,
        inactive_days: i64,
        now: DateTime<Utc>,
    ) -> Result<Vec<String>, AgentError> {
        let cutoff = now - Duration::days(inactive_days.max(0));
        let cutoff_str = cutoff.to_rfc3339();
        let now_str = now.to_rfc3339();
        let conn = self.lock_conn()?;

        let mut stmt = conn.prepare_cached(
            "UPDATE inbox_threads
             SET status = 'settled', suggested_action = 'none', updated_at = ?1
             WHERE status != 'settled'
               AND archived = 0
               AND (pr_state IN ('merged', 'closed') OR last_activity_at <= ?2)
             RETURNING id",
        )?;
        let settled_ids = stmt
            .query_map(params![now_str, cutoff_str], |row| row.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(settled_ids)
    }

    /// Snoozes a thread using a preset (`1h`, `tomorrow 9:00`, `next Monday 9:00`, or custom UTC).
    pub fn snooze_thread(
        &self,
        thread_id: &str,
        preset: SnoozePreset,
        now: DateTime<Utc>,
    ) -> Result<InboxThread, AgentError> {
        let until = compute_snooze_until(preset, now);
        let conn = self.lock_conn()?;
        let rows = conn.execute(
            "UPDATE inbox_threads SET snoozed_until = ?1, updated_at = ?2 WHERE id = ?3",
            params![until.to_rfc3339(), now.to_rfc3339(), thread_id],
        )?;
        if rows == 0 {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        }
        load_thread_by_id(&conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Wakes up snoozed threads whose `snoozed_until <= now`, marking them unread.
    pub fn unsnooze_due_threads(&self, now: DateTime<Utc>) -> Result<Vec<String>, AgentError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, snoozed_until FROM inbox_threads WHERE snoozed_until IS NOT NULL",
        )?;
        let rows: Vec<(String, String)> = stmt
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;
        drop(stmt);

        let mut woke = Vec::new();
        for (id, until_str) in rows {
            if parse_dt(&until_str) <= now {
                conn.execute(
                    "UPDATE inbox_threads SET snoozed_until = NULL, unread = 1, updated_at = ?1 WHERE id = ?2",
                    params![now.to_rfc3339(), id],
                )?;
                woke.push(id);
            }
        }
        Ok(woke)
    }

    /// Branches a brand-new thread from any message in an existing thread, copying metadata
    /// and all timeline messages up to and including `message_id`.
    pub fn fork_from_message(
        &self,
        thread_id: &str,
        message_id: &str,
        new_title: Option<&str>,
    ) -> Result<InboxThread, AgentError> {
        let conn = self.lock_conn()?;
        let Some(orig) = load_thread_by_id(&conn, thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        let Some(pos) = orig.messages.iter().position(|m| m.id == message_id) else {
            return Err(AgentError::InboxNotFound(format!(
                "message `{message_id}` not found in thread `{thread_id}`"
            )));
        };

        let forked_id = Uuid::new_v4().to_string();
        let now = Utc::now();
        let title = new_title
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{} (fork)", orig.title));
        let tags_json = serde_json::to_string(&orig.tags)?;

        conn.execute(
            "INSERT INTO inbox_threads (
                 id, project, title, created_at, updated_at, last_activity_at,
                 status, unread, pinned, starred, archived, snoozed_until,
                 model, sandbox_profile, tokens_used, estimated_cost_usd, budget_limit_usd,
                 pr_number, pr_state, tags_json, folder, summary, suggested_action
             ) VALUES (
                 ?1, ?2, ?3, ?4, ?5, ?6,
                 'idle', 1, 0, 0, 0, NULL,
                 ?7, ?8, 0, 0.0, ?9,
                 NULL, NULL, ?10, ?11, ?12, 'resume'
             )",
            params![
                forked_id,
                orig.project,
                title,
                now.to_rfc3339(),
                now.to_rfc3339(),
                now.to_rfc3339(),
                orig.model,
                orig.sandbox_profile,
                orig.budget_limit_usd,
                tags_json,
                orig.folder,
                orig.summary,
            ],
        )?;

        for (idx, msg) in orig.messages[..=pos].iter().enumerate() {
            let new_msg_id = Uuid::new_v4().to_string();
            let meta_json = serde_json::to_string(&msg.metadata)?;
            conn.execute(
                "INSERT INTO inbox_messages (id, thread_id, seq, kind, content, metadata_json, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![
                    new_msg_id,
                    forked_id,
                    (idx as i64) + 1,
                    msg.kind.as_str(),
                    msg.content,
                    meta_json,
                    msg.created_at.to_rfc3339(),
                ],
            )?;
        }

        reindex_thread_fts(&conn, &forked_id)?;
        load_thread_by_id(&conn, &forked_id)?.ok_or_else(|| AgentError::InboxNotFound(forked_id))
    }

    /// Executes a bulk mutation (`Settle`, `Archive`, `Unarchive`, `Delete`, `MarkRead`, `MarkUnread`, `AddTag`).
    pub fn bulk_action(
        &self,
        thread_ids: &[String],
        action: BulkAction,
    ) -> Result<BulkActionReport, AgentError> {
        let conn = self.lock_conn()?;
        let now = Utc::now().to_rfc3339();
        let mut affected_ids = Vec::new();
        let mut missing_ids = Vec::new();

        for id in thread_ids {
            let exists = load_thread_header(&conn, id)?;
            let Some(thread) = exists else {
                missing_ids.push(id.clone());
                continue;
            };
            match &action {
                BulkAction::Settle => {
                    conn.execute(
                        "UPDATE inbox_threads SET status = 'settled', suggested_action = 'none', updated_at = ?1 WHERE id = ?2",
                        params![now, id],
                    )?;
                }
                BulkAction::Archive => {
                    conn.execute(
                        "UPDATE inbox_threads SET archived = 1, updated_at = ?1 WHERE id = ?2",
                        params![now, id],
                    )?;
                }
                BulkAction::Unarchive => {
                    conn.execute(
                        "UPDATE inbox_threads SET archived = 0, updated_at = ?1 WHERE id = ?2",
                        params![now, id],
                    )?;
                }
                BulkAction::Delete => {
                    conn.execute(
                        "DELETE FROM inbox_threads_fts WHERE rowid = (SELECT rowid FROM inbox_threads WHERE id = ?1)",
                        params![id],
                    )?;
                    conn.execute("DELETE FROM inbox_threads WHERE id = ?1", params![id])?;
                }
                BulkAction::MarkRead => {
                    conn.execute(
                        "UPDATE inbox_threads SET unread = 0, updated_at = ?1 WHERE id = ?2",
                        params![now, id],
                    )?;
                }
                BulkAction::MarkUnread => {
                    conn.execute(
                        "UPDATE inbox_threads SET unread = 1, updated_at = ?1 WHERE id = ?2",
                        params![now, id],
                    )?;
                }
                BulkAction::AddTag { tag } => {
                    let mut tags = thread.tags;
                    if !tags.contains(tag) {
                        tags.push(tag.clone());
                    }
                    let tags_json = serde_json::to_string(&tags)?;
                    conn.execute(
                        "UPDATE inbox_threads SET tags_json = ?1, updated_at = ?2 WHERE id = ?3",
                        params![tags_json, now, id],
                    )?;
                    reindex_thread_fts(&conn, id)?;
                }
            }
            affected_ids.push(id.clone());
        }

        Ok(BulkActionReport {
            affected_ids,
            missing_ids,
        })
    }

    /// Exports a single thread (with full timeline) to Markdown.
    pub fn export_thread_markdown(&self, thread_id: &str) -> Result<String, AgentError> {
        let Some(thread) = self.get_thread(thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        Ok(render_thread_markdown(&thread))
    }

    /// Exports a single thread to formatted JSON.
    pub fn export_thread_json(&self, thread_id: &str) -> Result<String, AgentError> {
        let Some(thread) = self.get_thread(thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        Ok(serde_json::to_string_pretty(&thread)?)
    }

    /// Bulk exports multiple threads as a JSON array.
    pub fn bulk_export_json(&self, thread_ids: &[String]) -> Result<String, AgentError> {
        let mut threads = Vec::with_capacity(thread_ids.len());
        for id in thread_ids {
            if let Some(t) = self.get_thread(id)? {
                threads.push(t);
            }
        }
        Ok(serde_json::to_string_pretty(&threads)?)
    }

    /// Bulk exports multiple threads into a single Markdown document.
    pub fn bulk_export_markdown(&self, thread_ids: &[String]) -> Result<String, AgentError> {
        let mut sections = Vec::with_capacity(thread_ids.len());
        for id in thread_ids {
            if let Some(t) = self.get_thread(id)? {
                sections.push(render_thread_markdown(&t));
            }
        }
        Ok(sections.join("\n---\n\n"))
    }

    /// Lists threads matching Sidebar-V2 filters (`All`, `Active`, `NeedsMe`, `Failed`, `Settled`, `Starred`)
    /// and sorts them by `Recent`, `Priority`, or `Status`.
    pub fn query_threads(&self, query: InboxQuery) -> Result<Vec<InboxThread>, AgentError> {
        let conn = self.lock_conn()?;
        let now = query.now.unwrap_or_else(Utc::now);
        let filter = query.filter.unwrap_or(InboxFilter::All);
        let sort = query.sort.unwrap_or(InboxSort::Recent);

        let all_ids: Vec<String> = {
            let mut stmt = conn.prepare("SELECT id FROM inbox_threads")?;
            let mapped = stmt.query_map([], |row| row.get(0))?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };

        let mut threads = Vec::new();
        for id in all_ids {
            if let Some(t) = load_thread_by_id(&conn, &id)? {
                if !query.include_archived && t.archived {
                    continue;
                }
                if !query.include_snoozed && t.snoozed_until.is_some_and(|until| until > now) {
                    continue;
                }
                if let Some(ref proj) = query.project
                    && t.project != *proj
                {
                    continue;
                }
                if let Some(ref folder) = query.folder
                    && t.folder.as_deref() != Some(folder.as_str())
                {
                    continue;
                }
                if let Some(ref tag) = query.tag
                    && !t.tags.iter().any(|x| x == tag)
                {
                    continue;
                }

                let matches_filter = match filter {
                    InboxFilter::All => true,
                    InboxFilter::Active => t.status != InboxStatus::Settled,
                    InboxFilter::NeedsMe => {
                        t.status == InboxStatus::NeedsApproval
                            || t.status == InboxStatus::Failed
                            || t.pr_state == Some(PrState::ReviewRequired)
                            || t.suggested_action == SuggestedAction::Approve
                    }
                    InboxFilter::Failed => t.status == InboxStatus::Failed,
                    InboxFilter::Settled => t.status == InboxStatus::Settled,
                    InboxFilter::Starred => t.starred,
                };
                if matches_filter {
                    threads.push(t);
                }
            }
        }

        match sort {
            InboxSort::Recent => {
                threads.sort_by(|a, b| {
                    b.pinned
                        .cmp(&a.pinned)
                        .then_with(|| b.last_activity_at.cmp(&a.last_activity_at))
                });
            }
            InboxSort::Priority => {
                threads.sort_by(|a, b| {
                    b.pinned
                        .cmp(&a.pinned)
                        .then_with(|| a.status.urgency_rank().cmp(&b.status.urgency_rank()))
                        .then_with(|| b.unread.cmp(&a.unread))
                        .then_with(|| b.starred.cmp(&a.starred))
                        .then_with(|| b.last_activity_at.cmp(&a.last_activity_at))
                });
            }
            InboxSort::Status => {
                threads.sort_by(|a, b| {
                    a.status
                        .urgency_rank()
                        .cmp(&b.status.urgency_rank())
                        .then_with(|| b.last_activity_at.cmp(&a.last_activity_at))
                });
            }
        }

        Ok(threads)
    }

    /// Hybrid SQLite FTS5 + fuzzy search across titles, projects, tags, summaries, folders, and timelines.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<InboxSearchHit>, AgentError> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let conn = self.lock_conn()?;
        let mut fts_scores: HashMap<String, f64> = HashMap::new();
        let fts_expr = build_fts_query(trimmed);
        if !fts_expr.is_empty() {
            let mut stmt = conn.prepare(
                "SELECT thread_id, bm25(inbox_threads_fts) AS rank
                 FROM inbox_threads_fts
                 WHERE inbox_threads_fts MATCH ?1
                 ORDER BY rank ASC
                 LIMIT ?2",
            )?;
            let rows = stmt.query_map(params![fts_expr, (limit * 4) as i64], |row| {
                let tid: String = row.get(0)?;
                let bm25: f64 = row.get(1)?;
                Ok((tid, bm25))
            })?;
            for row in rows.flatten() {
                let normalized = 1.0 / (1.0 + row.1.abs());
                fts_scores.insert(row.0, normalized);
            }
        }

        let mut hits = Vec::new();
        if fts_scores.len() >= limit {
            let mut ranked_fts: Vec<(String, f64)> = fts_scores.into_iter().collect();
            ranked_fts.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            ranked_fts.truncate(limit.saturating_mul(2));
            for (id, fts_score) in ranked_fts {
                let Some(thread) = load_thread_by_id(&conn, &id)? else {
                    continue;
                };
                let fuzzy_score = compute_thread_header_fuzzy_score(&thread, trimmed);
                let combined = fts_score * 0.65 + fuzzy_score * 0.35;
                hits.push(InboxSearchHit {
                    thread,
                    score: combined,
                    fts_matched: true,
                    fuzzy_score,
                });
            }
        } else {
            let mut stmt = conn.prepare(
                "SELECT id, title, project, summary, tags_json, folder FROM inbox_threads",
            )?;
            let header_rows: Vec<(String, String, String, String, String, Option<String>)> = stmt
                .query_map([], |row| {
                    Ok((
                        row.get(0)?,
                        row.get(1)?,
                        row.get(2)?,
                        row.get(3)?,
                        row.get(4)?,
                        row.get(5)?,
                    ))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            drop(stmt);

            let q_lower = trimmed.to_ascii_lowercase();
            let mut candidates: Vec<(String, f64, bool, f64)> = Vec::new();
            for (id, title, project, summary, tags_json, folder) in header_rows {
                let fts_score = fts_scores.get(&id).copied().unwrap_or(0.0);
                let fts_matched = fts_score > 0.0;
                let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
                let fuzzy_score = compute_fields_fuzzy_score(
                    &q_lower,
                    &title,
                    &project,
                    &summary,
                    folder.as_deref().unwrap_or(""),
                    &tags,
                );
                if !fts_matched && fuzzy_score < 0.25 {
                    continue;
                }
                let combined = fts_score * 0.65 + fuzzy_score * 0.35;
                candidates.push((id, combined, fts_matched, fuzzy_score));
            }
            candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            candidates.truncate(limit);

            for (id, combined, fts_matched, fuzzy_score) in candidates {
                if let Some(thread) = load_thread_by_id(&conn, &id)? {
                    hits.push(InboxSearchHit {
                        thread,
                        score: combined,
                        fts_matched,
                        fuzzy_score,
                    });
                }
            }
        }

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.thread.last_activity_at.cmp(&a.thread.last_activity_at))
        });
        hits.truncate(limit);
        Ok(hits)
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>, AgentError> {
        self.conn
            .lock()
            .map_err(|_| AgentError::Io(std::io::Error::other("inbox SQLite lock poisoned")))
    }
}

fn load_thread_header(conn: &Connection, id: &str) -> Result<Option<InboxThread>, AgentError> {
    conn.query_row(
        "SELECT id, project, title, created_at, updated_at, last_activity_at,
                status, unread, pinned, starred, archived, snoozed_until,
                model, sandbox_profile, tokens_used, estimated_cost_usd, budget_limit_usd,
                pr_number, pr_state, tags_json, folder, summary, suggested_action
         FROM inbox_threads WHERE id = ?1",
        params![id],
        |row| {
            let created_str: String = row.get(3)?;
            let updated_str: String = row.get(4)?;
            let last_act_str: String = row.get(5)?;
            let status_str: String = row.get(6)?;
            let snoozed_str: Option<String> = row.get(11)?;
            let pr_num: Option<i64> = row.get(17)?;
            let pr_state_str: Option<String> = row.get(18)?;
            let tags_json: String = row.get(19)?;
            let action_str: String = row.get(22)?;
            let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();

            Ok(InboxThread {
                id: row.get(0)?,
                project: row.get(1)?,
                title: row.get(2)?,
                created_at: parse_dt(&created_str),
                updated_at: parse_dt(&updated_str),
                last_activity_at: parse_dt(&last_act_str),
                status: InboxStatus::from_db(&status_str),
                unread: row.get::<_, i32>(7)? != 0,
                pinned: row.get::<_, i32>(8)? != 0,
                starred: row.get::<_, i32>(9)? != 0,
                archived: row.get::<_, i32>(10)? != 0,
                snoozed_until: snoozed_str.as_deref().map(parse_dt),
                model: row.get(12)?,
                sandbox_profile: row.get(13)?,
                tokens_used: row.get::<_, i64>(14)?.max(0) as u64,
                estimated_cost_usd: row.get(15)?,
                budget_limit_usd: row.get(16)?,
                pr_number: pr_num.map(|n| n.max(0) as u64),
                pr_state: pr_state_str.as_deref().and_then(PrState::from_db),
                tags,
                folder: row.get(20)?,
                summary: row.get(21)?,
                suggested_action: SuggestedAction::from_db(&action_str),
                messages: Vec::new(),
            })
        },
    )
    .optional()
    .map_err(AgentError::Sqlite)
}

fn load_thread_by_id(conn: &Connection, id: &str) -> Result<Option<InboxThread>, AgentError> {
    let Some(mut thread) = load_thread_header(conn, id)? else {
        return Ok(None);
    };
    let mut stmt = conn.prepare(
        "SELECT id, thread_id, seq, kind, content, metadata_json, created_at
         FROM inbox_messages
         WHERE thread_id = ?1
         ORDER BY seq ASC",
    )?;
    let msgs = stmt
        .query_map(params![id], |row| {
            let kind_str: String = row.get(3)?;
            let meta_json: String = row.get(5)?;
            let created_str: String = row.get(6)?;
            Ok(TimelineMessage {
                id: row.get(0)?,
                thread_id: row.get(1)?,
                seq: row.get(2)?,
                kind: TimelineItemKind::from_db(&kind_str),
                content: row.get(4)?,
                metadata: serde_json::from_str(&meta_json).unwrap_or(Value::Null),
                created_at: parse_dt(&created_str),
            })
        })?
        .collect::<Result<Vec<_>, _>>()?;
    thread.messages = msgs;
    Ok(Some(thread))
}

fn reindex_thread_fts(conn: &Connection, thread_id: &str) -> Result<(), AgentError> {
    let header: Option<(i64, String, String, String, String, Option<String>)> = conn
        .query_row(
            "SELECT rowid, title, project, summary, tags_json, folder
             FROM inbox_threads WHERE id = ?1",
            params![thread_id],
            |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                ))
            },
        )
        .optional()?;
    let Some((rowid, title, project, summary, tags_json, folder)) = header else {
        return Ok(());
    };
    let messages_text: String = conn.query_row(
        "SELECT COALESCE(group_concat(content, char(10)), '')
         FROM (SELECT content FROM inbox_messages WHERE thread_id = ?1 ORDER BY seq ASC)",
        params![thread_id],
        |r| r.get(0),
    )?;
    let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
    let tags_text = tags.join(" ");
    let folder_text = folder.unwrap_or_default();

    conn.execute(
        "DELETE FROM inbox_threads_fts WHERE rowid = ?1",
        params![rowid],
    )?;
    conn.execute(
        "INSERT INTO inbox_threads_fts (rowid, thread_id, title, project, summary, tags, folder, messages_text)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            rowid,
            thread_id,
            title,
            project,
            summary,
            tags_text,
            folder_text,
            messages_text,
        ],
    )?;
    Ok(())
}

fn parse_dt(raw: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now())
}

fn render_thread_markdown(thread: &InboxThread) -> String {
    let mut out = format!("# {}\n\n", thread.title);
    out.push_str(&format!("- **ID:** `{}`\n", thread.id));
    out.push_str(&format!("- **Project:** `{}`\n", thread.project));
    out.push_str(&format!("- **Status:** `{}`\n", thread.status.as_str()));
    out.push_str(&format!("- **Model:** `{}`\n", thread.model));
    out.push_str(&format!(
        "- **Sandbox Profile:** `{}`\n",
        thread.sandbox_profile
    ));
    out.push_str(&format!(
        "- **Usage:** {} tokens (${:.4})\n",
        thread.tokens_used, thread.estimated_cost_usd
    ));
    if let Some(pr) = thread.pr_number {
        let state = thread.pr_state.map_or("unknown", PrState::as_str);
        out.push_str(&format!("- **PR:** #{pr} ({state})\n"));
    }
    if !thread.tags.is_empty() {
        out.push_str(&format!("- **Tags:** {}\n", thread.tags.join(", ")));
    }
    if !thread.summary.is_empty() {
        out.push_str(&format!("\n## Summary\n{}\n", thread.summary));
    }
    out.push_str("\n## Timeline\n");
    for msg in &thread.messages {
        out.push_str(&format!(
            "\n### [{}] {} ({})\n{}\n",
            msg.seq,
            msg.kind.as_str(),
            msg.created_at.to_rfc3339(),
            msg.content
        ));
    }
    out
}

fn build_fts_query(raw: &str) -> String {
    raw.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .map(str::trim)
        .filter(|tok| !tok.is_empty())
        .map(|tok| format!("\"{}\"*", tok.replace('"', "")))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn compute_thread_header_fuzzy_score(thread: &InboxThread, query: &str) -> f64 {
    compute_fields_fuzzy_score(
        &query.to_ascii_lowercase(),
        &thread.title,
        &thread.project,
        &thread.summary,
        thread.folder.as_deref().unwrap_or(""),
        &thread.tags,
    )
}

fn compute_fields_fuzzy_score(
    q: &str,
    title: &str,
    project: &str,
    summary: &str,
    folder: &str,
    tags: &[String],
) -> f64 {
    let mut best = 0.0f64;

    let weighted_fields = [
        (title, 1.0),
        (project, 0.85),
        (summary, 0.80),
        (folder, 0.70),
    ];
    for (field, weight) in weighted_fields {
        let s = fuzzy_match_score(q, &field.to_ascii_lowercase()) * weight;
        if s > best {
            best = s;
        }
    }
    for tag in tags {
        let s = fuzzy_match_score(q, &tag.to_ascii_lowercase()) * 0.90;
        if s > best {
            best = s;
        }
    }
    best
}

fn fuzzy_match_score(needle: &str, haystack: &str) -> f64 {
    if needle.is_empty() || haystack.is_empty() {
        return 0.0;
    }
    if haystack.contains(needle) {
        return 1.0;
    }

    // Ordered subsequence check + token overlap
    let mut h_chars = haystack.chars();
    let mut matched = 0usize;
    let total = needle.chars().count();
    for nc in needle.chars() {
        if h_chars.by_ref().any(|hc| hc == nc) {
            matched += 1;
        } else {
            break;
        }
    }
    let subseq_score = if matched == total {
        0.75 * (total as f64 / (haystack.chars().count().max(total) as f64)).sqrt()
    } else {
        0.0
    };

    // Word-level edit-distance tolerance for typos (e.g. "flshdecod" -> "flashdecoding")
    let mut best_word = 0.0f64;
    for word in haystack.split(|c: char| !c.is_alphanumeric()) {
        if word.len() < 2 {
            continue;
        }
        let dist = levenshtein_distance(needle, word);
        let max_len = needle.len().max(word.len());
        if max_len > 0 {
            let sim = 1.0 - (dist as f64 / max_len as f64);
            if sim > best_word {
                best_word = sim;
            }
        }
    }

    subseq_score.max(if best_word >= 0.65 { best_word } else { 0.0 })
}

fn levenshtein_distance(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}
