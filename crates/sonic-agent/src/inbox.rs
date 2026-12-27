//! T3 Code Sidebar-V2 Inbox Thread Store: SQLite WAL + FTS5 persistent store for flat inbox
//! threads, reversible auto-settle sweeps, snooze presets, branching, bulk actions, and exports.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Datelike, Duration, TimeZone, Utc};
use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::error::AgentError;

/// Default inactivity threshold in days before `auto_settle_sweep` settles a thread.
pub const DEFAULT_AUTO_SETTLE_DAYS: i64 = 3;

/// Disjoint FTS5 `rowid` base for incremental message rows (`inbox_threads.rowid` occupies `< 2^48`).
const MESSAGE_FTS_ROWID_BASE: i64 = 1_i64 << 48;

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

enum PendingFtsOp {
    InsertHeader {
        thread_rowid: i64,
        thread_id: String,
        title: String,
        project: String,
        summary: String,
        tags_text: String,
        folder_text: String,
    },
    InsertMessage {
        msg_rowid: i64,
        thread_id: String,
        content: String,
    },
    UpdateHeader {
        thread_id: String,
        title: String,
        project: String,
        summary: String,
        tags_text: String,
        folder_text: String,
    },
    DeleteThread {
        thread_rowid: i64,
        thread_id: String,
    },
}

struct InboxConnState {
    conn: Connection,
    pending_fts: Vec<PendingFtsOp>,
    fts_marked_dirty: bool,
    next_msg_fts_offset: i64,
}

impl InboxConnState {
    fn mark_fts_dirty_in_tx(tx: &Connection, marked: &mut bool) -> Result<(), AgentError> {
        if !*marked {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO inbox_meta (key, int_val) VALUES ('fts_dirty', 1)
                 ON CONFLICT(key) DO UPDATE SET int_val = 1",
            )?;
            stmt.execute([])?;
            *marked = true;
        }
        Ok(())
    }

    fn flush_pending_fts(&mut self) -> Result<(), AgentError> {
        if self.pending_fts.is_empty() {
            return Ok(());
        }
        let ops = std::mem::take(&mut self.pending_fts);
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        for op in ops {
            match op {
                PendingFtsOp::InsertHeader {
                    thread_rowid,
                    thread_id,
                    title,
                    project,
                    summary,
                    tags_text,
                    folder_text,
                } => {
                    insert_fts_header_row(
                        &tx,
                        thread_rowid,
                        &FtsHeaderRow {
                            thread_id: &thread_id,
                            title: &title,
                            project: &project,
                            summary: &summary,
                            tags_text: &tags_text,
                            folder_text: &folder_text,
                        },
                    )?;
                }
                PendingFtsOp::InsertMessage {
                    msg_rowid,
                    thread_id,
                    content,
                } => {
                    insert_fts_message_row(&tx, msg_rowid, &thread_id, &content)?;
                }
                PendingFtsOp::UpdateHeader {
                    thread_id,
                    title,
                    project,
                    summary,
                    tags_text,
                    folder_text,
                } => {
                    update_fts_header_row(
                        &tx,
                        &FtsHeaderRow {
                            thread_id: &thread_id,
                            title: &title,
                            project: &project,
                            summary: &summary,
                            tags_text: &tags_text,
                            folder_text: &folder_text,
                        },
                    )?;
                }
                PendingFtsOp::DeleteThread {
                    thread_rowid,
                    thread_id,
                } => {
                    let mut del_hdr =
                        tx.prepare_cached("DELETE FROM inbox_threads_fts WHERE rowid = ?1")?;
                    del_hdr.execute(params![thread_rowid])?;
                    let mut del_msgs = tx.prepare_cached(
                        "DELETE FROM inbox_threads_fts WHERE rowid >= ?1 AND thread_id = ?2",
                    )?;
                    del_msgs.execute(params![MESSAGE_FTS_ROWID_BASE, &thread_id])?;
                }
            }
        }
        {
            let mut clr = tx.prepare_cached(
                "INSERT INTO inbox_meta (key, int_val) VALUES ('fts_dirty', 0)
                 ON CONFLICT(key) DO UPDATE SET int_val = 0",
            )?;
            clr.execute([])?;
        }
        tx.commit()?;
        self.fts_marked_dirty = false;
        Ok(())
    }
}

impl Drop for InboxConnState {
    fn drop(&mut self) {
        let _ = self.flush_pending_fts();
    }
}

/// SQLite WAL + FTS5 persistent store for Sonic's flat inbox threads (`inbox.db`).
#[derive(Clone)]
pub struct InboxStore {
    db_path: PathBuf,
    state: Arc<Mutex<InboxConnState>>,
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
    ///
    /// Uses `PRAGMA locking_mode = EXCLUSIVE` over WAL (`PRAGMA synchronous = NORMAL`) to eliminate
    /// per-transaction Win32 `.db-shm` `LockFileEx` syscalls for single-owner local daemon/CLI use.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AgentError> {
        Self::open_with_locking_mode(path, true)
    }

    /// Opens or creates `inbox.db` in multi-process shared WAL mode (`PRAGMA locking_mode = NORMAL`).
    pub fn open_shared(path: impl AsRef<Path>) -> Result<Self, AgentError> {
        Self::open_with_locking_mode(path, false)
    }

    fn open_with_locking_mode(
        path: impl AsRef<Path>,
        exclusive_lock: bool,
    ) -> Result<Self, AgentError> {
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

        let is_new_db = !db_path.exists();
        let conn = Connection::open(&db_path)?;
        conn.set_prepared_statement_cache_capacity(64);
        if is_new_db {
            conn.execute_batch("PRAGMA page_size = 1024;")?;
        }
        // Enter WAL mode FIRST, then set locking_mode = EXCLUSIVE so SQLite disables `.db-shm` locking!
        conn.execute_batch("PRAGMA journal_mode = WAL;")?;
        if exclusive_lock {
            conn.execute_batch("PRAGMA locking_mode = EXCLUSIVE;")?;
        } else {
            conn.execute_batch("PRAGMA locking_mode = NORMAL;")?;
        }
        conn.execute_batch(
            "PRAGMA synchronous = NORMAL;
             PRAGMA wal_autocheckpoint = 8192;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -16000;
             PRAGMA mmap_size = 67108864;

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
             CREATE INDEX IF NOT EXISTS idx_inbox_threads_active_pr_terminal
                 ON inbox_threads(id)
                 WHERE archived = 0 AND status != 'settled' AND pr_state IN ('merged', 'closed');

             CREATE TABLE IF NOT EXISTS inbox_messages (
                 id TEXT NOT NULL,
                 thread_id TEXT NOT NULL,
                 seq INTEGER NOT NULL,
                 kind TEXT NOT NULL,
                 content TEXT NOT NULL,
                 metadata_json TEXT NOT NULL DEFAULT 'null',
                 created_at TEXT NOT NULL,
                 PRIMARY KEY (thread_id, seq),
                 FOREIGN KEY(thread_id) REFERENCES inbox_threads(id) ON DELETE CASCADE
             ) WITHOUT ROWID;

             CREATE VIRTUAL TABLE IF NOT EXISTS inbox_threads_fts USING fts5(
                 thread_id UNINDEXED,
                 title,
                 project,
                 summary,
                 tags,
                 folder,
                 messages_text
             );

             CREATE TABLE IF NOT EXISTS inbox_meta (
                 key TEXT PRIMARY KEY,
                 int_val INTEGER NOT NULL DEFAULT 0
             ) WITHOUT ROWID;",
        )?;

        let was_dirty: i64 = conn
            .query_row(
                "SELECT int_val FROM inbox_meta WHERE key = 'fts_dirty'",
                [],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0);
        if was_dirty != 0 {
            rebuild_all_fts(&conn)?;
        }
        let max_fts_rowid: i64 = conn
            .query_row(
                "SELECT COALESCE(MAX(rowid), ?1) FROM inbox_threads_fts WHERE rowid >= ?1",
                params![MESSAGE_FTS_ROWID_BASE],
                |r| r.get(0),
            )
            .unwrap_or(MESSAGE_FTS_ROWID_BASE);
        let next_msg_fts_offset = (max_fts_rowid - MESSAGE_FTS_ROWID_BASE) + 1;

        Ok(Self {
            db_path,
            state: Arc::new(Mutex::new(InboxConnState {
                conn,
                pending_fts: Vec::with_capacity(64),
                fts_marked_dirty: false,
                next_msg_fts_offset,
            })),
        })
    }

    #[must_use]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Creates a new inbox thread and queues its header for batched FTS5 indexing.
    pub fn create_thread(&self, input: NewInboxThread) -> Result<InboxThread, AgentError> {
        let id = input.id.unwrap_or_else(|| Uuid::new_v4().to_string());
        let now = input.created_at.unwrap_or_else(Utc::now);
        let now_rfc3339 = now.to_rfc3339();
        let tags_json = serde_json::to_string(&input.tags)?;

        let mut state = self.lock_state()?;
        let InboxConnState {
            ref mut conn,
            ref mut pending_fts,
            ref mut fts_marked_dirty,
            ..
        } = *state;
        let thread_rowid = if !*fts_marked_dirty {
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let rowid = {
                let mut stmt = tx.prepare_cached(
                    "INSERT INTO inbox_threads (
                         id, project, title, created_at, updated_at, last_activity_at,
                         status, unread, pinned, starred, archived, snoozed_until,
                         model, sandbox_profile, tokens_used, estimated_cost_usd, budget_limit_usd,
                         pr_number, pr_state, tags_json, folder, summary, suggested_action
                     ) VALUES (
                         ?1, ?2, ?3, ?4, ?4, ?4,
                         ?5, 1, 0, 0, 0, NULL,
                         ?6, ?7, 0, 0.0, ?8,
                         NULL, NULL, ?9, ?10, ?11, ?12
                     )",
                )?;
                stmt.execute(params![
                    &id,
                    &input.project,
                    &input.title,
                    &now_rfc3339,
                    input.status.as_str(),
                    &input.model,
                    &input.sandbox_profile,
                    input.budget_limit_usd,
                    &tags_json,
                    &input.folder,
                    &input.summary,
                    input.suggested_action.as_str(),
                ])?;
                tx.last_insert_rowid()
            };
            InboxConnState::mark_fts_dirty_in_tx(&tx, fts_marked_dirty)?;
            tx.commit()?;
            rowid
        } else {
            let mut stmt = conn.prepare_cached(
                "INSERT INTO inbox_threads (
                     id, project, title, created_at, updated_at, last_activity_at,
                     status, unread, pinned, starred, archived, snoozed_until,
                     model, sandbox_profile, tokens_used, estimated_cost_usd, budget_limit_usd,
                     pr_number, pr_state, tags_json, folder, summary, suggested_action
                 ) VALUES (
                     ?1, ?2, ?3, ?4, ?4, ?4,
                     ?5, 1, 0, 0, 0, NULL,
                     ?6, ?7, 0, 0.0, ?8,
                     NULL, NULL, ?9, ?10, ?11, ?12
                 )",
            )?;
            stmt.execute(params![
                &id,
                &input.project,
                &input.title,
                &now_rfc3339,
                input.status.as_str(),
                &input.model,
                &input.sandbox_profile,
                input.budget_limit_usd,
                &tags_json,
                &input.folder,
                &input.summary,
                input.suggested_action.as_str(),
            ])?;
            conn.last_insert_rowid()
        };

        pending_fts.push(PendingFtsOp::InsertHeader {
            thread_rowid,
            thread_id: id.clone(),
            title: input.title.clone(),
            project: input.project.clone(),
            summary: input.summary.clone(),
            tags_text: input.tags.join(" "),
            folder_text: input.folder.clone().unwrap_or_default(),
        });
        if pending_fts.len() >= 2048 {
            state.flush_pending_fts()?;
        }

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
    }

    /// Retrieves a single thread together with its full ordered timeline messages.
    pub fn get_thread(&self, thread_id: &str) -> Result<Option<InboxThread>, AgentError> {
        let state = self.lock_state()?;
        load_thread_by_id(&state.conn, thread_id)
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
        let mut state = self.lock_state()?;
        let InboxConnState {
            ref mut conn,
            ref mut pending_fts,
            ref mut fts_marked_dirty,
            ref mut next_msg_fts_offset,
        } = *state;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let state_row: Option<(String, String, i64)> = {
            let mut stmt = tx.prepare_cached(
                "SELECT status, suggested_action,
                        COALESCE((SELECT MAX(seq) FROM inbox_messages WHERE thread_id = inbox_threads.id), 0) + 1
                 FROM inbox_threads
                 WHERE id = ?1",
            )?;
            stmt.query_row(params![thread_id], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })
            .optional()?
        };
        let Some((status_raw, action_raw, next_seq)) = state_row else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        let existing_status = InboxStatus::from_db(&status_raw);
        let existing_action = SuggestedAction::from_db(&action_raw);

        let msg_id = Uuid::new_v4().to_string();
        let ts = msg.created_at.unwrap_or_else(Utc::now);
        let ts_rfc3339 = ts.to_rfc3339();
        let metadata_json = serde_json::to_string(&msg.metadata)?;

        // Reversible settle: any new activity on a settled thread wakes it back up!
        let next_status = match (existing_status, msg.kind) {
            (_, TimelineItemKind::Approval) => InboxStatus::NeedsApproval,
            (_, TimelineItemKind::Error) => InboxStatus::Failed,
            (InboxStatus::Settled, TimelineItemKind::User) => InboxStatus::Idle,
            (InboxStatus::Settled, _) => InboxStatus::Running,
            (other, _) => other,
        };
        let next_action = match next_status {
            InboxStatus::NeedsApproval => SuggestedAction::Approve,
            InboxStatus::Failed => SuggestedAction::Retry,
            _ => existing_action,
        };

        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO inbox_messages (id, thread_id, seq, kind, content, metadata_json, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            stmt.execute(params![
                &msg_id,
                thread_id,
                next_seq,
                msg.kind.as_str(),
                &msg.content,
                &metadata_json,
                &ts_rfc3339,
            ])?;
        }
        let msg_rowid = *next_msg_fts_offset;
        *next_msg_fts_offset += 1;

        {
            let mut stmt = tx.prepare_cached(
                "UPDATE inbox_threads
                 SET updated_at = ?1,
                     last_activity_at = ?1,
                     status = ?2,
                     unread = 1,
                     snoozed_until = NULL,
                     suggested_action = ?3
                 WHERE id = ?4",
            )?;
            stmt.execute(params![
                &ts_rfc3339,
                next_status.as_str(),
                next_action.as_str(),
                thread_id,
            ])?;
        }

        if !msg.content.trim().is_empty() {
            InboxConnState::mark_fts_dirty_in_tx(&tx, fts_marked_dirty)?;
        }
        tx.commit()?;

        if !msg.content.trim().is_empty() {
            pending_fts.push(PendingFtsOp::InsertMessage {
                msg_rowid,
                thread_id: thread_id.to_owned(),
                content: msg.content.clone(),
            });
            if pending_fts.len() >= 2048 {
                state.flush_pending_fts()?;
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
        let state = self.lock_state()?;
        let conn = &state.conn;
        let now = Utc::now().to_rfc3339();
        let rows = if let Some(action) = suggested_action {
            let mut stmt = conn.prepare_cached(
                "UPDATE inbox_threads SET status = ?1, suggested_action = ?2, updated_at = ?3 WHERE id = ?4",
            )?;
            stmt.execute(params![status.as_str(), action.as_str(), now, thread_id])?
        } else {
            let mut stmt = conn.prepare_cached(
                "UPDATE inbox_threads SET status = ?1, updated_at = ?2 WHERE id = ?3",
            )?;
            stmt.execute(params![status.as_str(), now, thread_id])?
        };
        if rows == 0 {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        }
        load_thread_by_id(conn, thread_id)?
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
        let state = self.lock_state()?;
        let conn = &state.conn;
        let Some(existing) = load_thread_header(conn, thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        let now = Utc::now().to_rfc3339();
        {
            let mut stmt = conn.prepare_cached(
                "UPDATE inbox_threads
                 SET unread = ?1, pinned = ?2, starred = ?3, archived = ?4, updated_at = ?5
                 WHERE id = ?6",
            )?;
            stmt.execute(params![
                i32::from(unread.unwrap_or(existing.unread)),
                i32::from(pinned.unwrap_or(existing.pinned)),
                i32::from(starred.unwrap_or(existing.starred)),
                i32::from(archived.unwrap_or(existing.archived)),
                now,
                thread_id,
            ])?;
        }
        load_thread_by_id(conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Updates token usage and estimated USD cost for a thread.
    pub fn record_usage(
        &self,
        thread_id: &str,
        additional_tokens: u64,
        additional_cost_usd: f64,
    ) -> Result<InboxThread, AgentError> {
        let state = self.lock_state()?;
        let conn = &state.conn;
        let now = Utc::now().to_rfc3339();
        let rows = {
            let mut stmt = conn.prepare_cached(
                "UPDATE inbox_threads
                 SET tokens_used = tokens_used + ?1,
                     estimated_cost_usd = estimated_cost_usd + ?2,
                     updated_at = ?3
                 WHERE id = ?4",
            )?;
            stmt.execute(params![
                additional_tokens as i64,
                additional_cost_usd,
                now,
                thread_id
            ])?
        };
        if rows == 0 {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        }
        load_thread_by_id(conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Updates tags, folder, or summary and refreshes the thread's header FTS5 row.
    pub fn update_organization(
        &self,
        thread_id: &str,
        tags: Option<Vec<String>>,
        folder: Option<Option<String>>,
        summary: Option<String>,
    ) -> Result<InboxThread, AgentError> {
        let mut state = self.lock_state()?;
        let Some(existing) = load_thread_header(&state.conn, thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        let next_tags = tags.unwrap_or(existing.tags);
        let next_folder = folder.unwrap_or(existing.folder);
        let next_summary = summary.unwrap_or(existing.summary);
        let tags_json = serde_json::to_string(&next_tags)?;
        let tags_text = next_tags.join(" ");
        let now = Utc::now().to_rfc3339();

        {
            let InboxConnState {
                ref mut conn,
                ref mut pending_fts,
                ref mut fts_marked_dirty,
                ..
            } = *state;
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            {
                let mut stmt = tx.prepare_cached(
                    "UPDATE inbox_threads
                     SET tags_json = ?1, folder = ?2, summary = ?3, updated_at = ?4
                     WHERE id = ?5",
                )?;
                stmt.execute(params![
                    &tags_json,
                    &next_folder,
                    &next_summary,
                    &now,
                    thread_id
                ])?;
            }
            InboxConnState::mark_fts_dirty_in_tx(&tx, fts_marked_dirty)?;
            tx.commit()?;
            pending_fts.push(PendingFtsOp::UpdateHeader {
                thread_id: thread_id.to_owned(),
                title: existing.title,
                project: existing.project,
                summary: next_summary,
                tags_text,
                folder_text: next_folder.unwrap_or_default(),
            });
        }
        load_thread_by_id(&state.conn, thread_id)?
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
        let state = self.lock_state()?;
        let conn = &state.conn;
        let Some(existing) = load_thread_header(conn, thread_id)? else {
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

        {
            let mut stmt = conn.prepare_cached(
                "UPDATE inbox_threads
                 SET pr_number = ?1,
                     pr_state = ?2,
                     status = ?3,
                     suggested_action = ?4,
                     updated_at = ?5
                 WHERE id = ?6",
            )?;
            stmt.execute(params![
                next_pr_num,
                pr_state.as_str(),
                next_status.as_str(),
                next_action.as_str(),
                now,
                thread_id,
            ])?;
        }
        load_thread_by_id(conn, thread_id)?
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
        let state = self.lock_state()?;

        let mut stmt = state.conn.prepare_cached(
            "UPDATE inbox_threads
             SET status = 'settled', suggested_action = 'none', updated_at = ?1
             WHERE archived = 0
               AND status IN ('running', 'needs_approval', 'idle', 'failed')
               AND (last_activity_at <= ?2 OR pr_state IN ('merged', 'closed'))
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
        let state = self.lock_state()?;
        let conn = &state.conn;
        let rows = {
            let mut stmt = conn.prepare_cached(
                "UPDATE inbox_threads SET snoozed_until = ?1, updated_at = ?2 WHERE id = ?3",
            )?;
            stmt.execute(params![until.to_rfc3339(), now.to_rfc3339(), thread_id])?
        };
        if rows == 0 {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        }
        load_thread_by_id(conn, thread_id)?
            .ok_or_else(|| AgentError::InboxNotFound(thread_id.to_owned()))
    }

    /// Wakes up snoozed threads whose `snoozed_until <= now`, marking them unread.
    pub fn unsnooze_due_threads(&self, now: DateTime<Utc>) -> Result<Vec<String>, AgentError> {
        let state = self.lock_state()?;
        let now_str = now.to_rfc3339();
        let mut stmt = state.conn.prepare_cached(
            "UPDATE inbox_threads
             SET snoozed_until = NULL, unread = 1, updated_at = ?1
             WHERE snoozed_until IS NOT NULL AND snoozed_until <= ?1
             RETURNING id",
        )?;
        let woke = stmt
            .query_map(params![now_str], |row| row.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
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
        let mut state = self.lock_state()?;
        let Some(orig) = load_thread_by_id(&state.conn, thread_id)? else {
            return Err(AgentError::InboxNotFound(thread_id.to_owned()));
        };
        let Some(pos) = orig.messages.iter().position(|m| m.id == message_id) else {
            return Err(AgentError::InboxNotFound(format!(
                "message `{message_id}` not found in thread `{thread_id}`"
            )));
        };

        let forked_id = Uuid::new_v4().to_string();
        let now = Utc::now();
        let now_rfc3339 = now.to_rfc3339();
        let title = new_title
            .map(str::to_owned)
            .unwrap_or_else(|| format!("{} (fork)", orig.title));
        let tags_json = serde_json::to_string(&orig.tags)?;
        let tags_text = orig.tags.join(" ");
        let mut forked_messages = Vec::with_capacity(pos + 1);

        {
            let InboxConnState {
                ref mut conn,
                ref mut pending_fts,
                ref mut fts_marked_dirty,
                ref mut next_msg_fts_offset,
            } = *state;
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            let thread_rowid = {
                let mut stmt = tx.prepare_cached(
                    "INSERT INTO inbox_threads (
                         id, project, title, created_at, updated_at, last_activity_at,
                         status, unread, pinned, starred, archived, snoozed_until,
                         model, sandbox_profile, tokens_used, estimated_cost_usd, budget_limit_usd,
                         pr_number, pr_state, tags_json, folder, summary, suggested_action
                     ) VALUES (
                         ?1, ?2, ?3, ?4, ?4, ?4,
                         'idle', 1, 0, 0, 0, NULL,
                         ?5, ?6, 0, 0.0, ?7,
                         NULL, NULL, ?8, ?9, ?10, 'resume'
                     )",
                )?;
                stmt.execute(params![
                    &forked_id,
                    &orig.project,
                    &title,
                    &now_rfc3339,
                    &orig.model,
                    &orig.sandbox_profile,
                    orig.budget_limit_usd,
                    &tags_json,
                    &orig.folder,
                    &orig.summary,
                ])?;
                tx.last_insert_rowid()
            };

            pending_fts.push(PendingFtsOp::InsertHeader {
                thread_rowid,
                thread_id: forked_id.clone(),
                title: title.clone(),
                project: orig.project.clone(),
                summary: orig.summary.clone(),
                tags_text,
                folder_text: orig.folder.clone().unwrap_or_default(),
            });

            {
                let mut insert_msg = tx.prepare_cached(
                    "INSERT INTO inbox_messages (id, thread_id, seq, kind, content, metadata_json, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                )?;
                for (idx, msg) in orig.messages[..=pos].iter().enumerate() {
                    let new_msg_id = Uuid::new_v4().to_string();
                    let seq = (idx as i64) + 1;
                    let meta_json = serde_json::to_string(&msg.metadata)?;
                    insert_msg.execute(params![
                        &new_msg_id,
                        &forked_id,
                        seq,
                        msg.kind.as_str(),
                        &msg.content,
                        &meta_json,
                        msg.created_at.to_rfc3339(),
                    ])?;
                    if !msg.content.trim().is_empty() {
                        let msg_rowid = *next_msg_fts_offset;
                        *next_msg_fts_offset += 1;
                        pending_fts.push(PendingFtsOp::InsertMessage {
                            msg_rowid,
                            thread_id: forked_id.clone(),
                            content: msg.content.clone(),
                        });
                    }
                    forked_messages.push(TimelineMessage {
                        id: new_msg_id,
                        thread_id: forked_id.clone(),
                        seq,
                        kind: msg.kind,
                        content: msg.content.clone(),
                        metadata: msg.metadata.clone(),
                        created_at: msg.created_at,
                    });
                }
            }
            InboxConnState::mark_fts_dirty_in_tx(&tx, fts_marked_dirty)?;
            tx.commit()?;
        }

        Ok(InboxThread {
            id: forked_id,
            project: orig.project,
            title,
            created_at: now,
            updated_at: now,
            last_activity_at: now,
            status: InboxStatus::Idle,
            unread: true,
            pinned: false,
            starred: false,
            archived: false,
            snoozed_until: None,
            model: orig.model,
            sandbox_profile: orig.sandbox_profile,
            tokens_used: 0,
            estimated_cost_usd: 0.0,
            budget_limit_usd: orig.budget_limit_usd,
            pr_number: None,
            pr_state: None,
            tags: orig.tags,
            folder: orig.folder,
            summary: orig.summary,
            suggested_action: SuggestedAction::Resume,
            messages: forked_messages,
        })
    }

    /// Executes a bulk mutation (`Settle`, `Archive`, `Unarchive`, `Delete`, `MarkRead`, `MarkUnread`, `AddTag`).
    pub fn bulk_action(
        &self,
        thread_ids: &[String],
        action: BulkAction,
    ) -> Result<BulkActionReport, AgentError> {
        if thread_ids.is_empty() {
            return Ok(BulkActionReport {
                affected_ids: Vec::new(),
                missing_ids: Vec::new(),
            });
        }
        let mut state = self.lock_state()?;
        let now = Utc::now().to_rfc3339();
        let mut affected_ids = Vec::with_capacity(thread_ids.len());
        let mut missing_ids = Vec::new();

        {
            let InboxConnState {
                ref mut conn,
                ref mut pending_fts,
                ref mut fts_marked_dirty,
                ..
            } = *state;
            let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
            for id in thread_ids {
                let exists = load_thread_header(&tx, id)?;
                let Some(thread) = exists else {
                    missing_ids.push(id.clone());
                    continue;
                };
                match &action {
                    BulkAction::Settle => {
                        let mut stmt = tx.prepare_cached(
                            "UPDATE inbox_threads SET status = 'settled', suggested_action = 'none', updated_at = ?1 WHERE id = ?2",
                        )?;
                        stmt.execute(params![&now, id])?;
                    }
                    BulkAction::Archive => {
                        let mut stmt = tx.prepare_cached(
                            "UPDATE inbox_threads SET archived = 1, updated_at = ?1 WHERE id = ?2",
                        )?;
                        stmt.execute(params![&now, id])?;
                    }
                    BulkAction::Unarchive => {
                        let mut stmt = tx.prepare_cached(
                            "UPDATE inbox_threads SET archived = 0, updated_at = ?1 WHERE id = ?2",
                        )?;
                        stmt.execute(params![&now, id])?;
                    }
                    BulkAction::Delete => {
                        let thread_rowid: Option<i64> = {
                            let mut s =
                                tx.prepare_cached("SELECT rowid FROM inbox_threads WHERE id = ?1")?;
                            s.query_row(params![id], |r| r.get(0)).optional()?
                        };
                        let mut stmt =
                            tx.prepare_cached("DELETE FROM inbox_threads WHERE id = ?1")?;
                        stmt.execute(params![id])?;
                        if let Some(tr) = thread_rowid {
                            InboxConnState::mark_fts_dirty_in_tx(&tx, fts_marked_dirty)?;
                            pending_fts.push(PendingFtsOp::DeleteThread {
                                thread_rowid: tr,
                                thread_id: id.clone(),
                            });
                        }
                    }
                    BulkAction::MarkRead => {
                        let mut stmt = tx.prepare_cached(
                            "UPDATE inbox_threads SET unread = 0, updated_at = ?1 WHERE id = ?2",
                        )?;
                        stmt.execute(params![&now, id])?;
                    }
                    BulkAction::MarkUnread => {
                        let mut stmt = tx.prepare_cached(
                            "UPDATE inbox_threads SET unread = 1, updated_at = ?1 WHERE id = ?2",
                        )?;
                        stmt.execute(params![&now, id])?;
                    }
                    BulkAction::AddTag { tag } => {
                        let mut tags = thread.tags;
                        if !tags.contains(tag) {
                            tags.push(tag.clone());
                        }
                        let tags_json = serde_json::to_string(&tags)?;
                        let tags_text = tags.join(" ");
                        {
                            let mut stmt = tx.prepare_cached(
                                "UPDATE inbox_threads SET tags_json = ?1, updated_at = ?2 WHERE id = ?3",
                            )?;
                            stmt.execute(params![&tags_json, &now, id])?;
                        }
                        InboxConnState::mark_fts_dirty_in_tx(&tx, fts_marked_dirty)?;
                        pending_fts.push(PendingFtsOp::UpdateHeader {
                            thread_id: id.clone(),
                            title: thread.title,
                            project: thread.project,
                            summary: thread.summary,
                            tags_text,
                            folder_text: thread.folder.unwrap_or_default(),
                        });
                    }
                }
                affected_ids.push(id.clone());
            }
            tx.commit()?;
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
        let state = self.lock_state()?;
        let conn = &state.conn;
        let now = query.now.unwrap_or_else(Utc::now);
        let filter = query.filter.unwrap_or(InboxFilter::All);
        let sort = query.sort.unwrap_or(InboxSort::Recent);

        let raw_headers = load_matching_thread_headers(conn, &query, filter)?;
        let mut threads = Vec::with_capacity(raw_headers.len());
        for t in raw_headers {
            if !query.include_snoozed && t.snoozed_until.is_some_and(|until| until > now) {
                continue;
            }
            if let Some(ref tag) = query.tag
                && !t.tags.iter().any(|x| x == tag)
            {
                continue;
            }
            threads.push(t);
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

        hydrate_threads_messages(conn, &mut threads)?;
        Ok(threads)
    }

    /// Hybrid SQLite FTS5 + fuzzy search across titles, projects, tags, summaries, folders, and timelines.
    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<InboxSearchHit>, AgentError> {
        let trimmed = query.trim();
        if trimmed.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }

        let mut state = self.lock_state()?;
        state.flush_pending_fts()?;
        let conn = &state.conn;
        let mut fts_scores: HashMap<String, f64> = HashMap::new();
        let fts_expr = build_fts_query(trimmed);
        if !fts_expr.is_empty() {
            let mut stmt = conn.prepare_cached(
                "SELECT thread_id, bm25(inbox_threads_fts) AS rank
                 FROM inbox_threads_fts
                 WHERE inbox_threads_fts MATCH ?1
                 ORDER BY rank ASC
                 LIMIT ?2",
            )?;
            let fast_cap = limit.saturating_mul(4).max(16) as i64;
            let mut row_count = 0usize;
            {
                let rows = stmt.query_map(params![&fts_expr, fast_cap], |row| {
                    let tid: String = row.get(0)?;
                    let bm25: f64 = row.get(1)?;
                    Ok((tid, bm25))
                })?;
                for row in rows.flatten() {
                    row_count += 1;
                    let normalized = 1.0 / (1.0 + row.1.abs());
                    let entry = fts_scores.entry(row.0).or_insert(0.0);
                    *entry = 1.0 - (1.0 - *entry) * (1.0 - normalized);
                }
            }
            if fts_scores.len() < limit && row_count == fast_cap as usize {
                fts_scores.clear();
                let wide_cap = limit.saturating_mul(32).max(128) as i64;
                let rows = stmt.query_map(params![&fts_expr, wide_cap], |row| {
                    let tid: String = row.get(0)?;
                    let bm25: f64 = row.get(1)?;
                    Ok((tid, bm25))
                })?;
                for row in rows.flatten() {
                    let normalized = 1.0 / (1.0 + row.1.abs());
                    let entry = fts_scores.entry(row.0).or_insert(0.0);
                    *entry = 1.0 - (1.0 - *entry) * (1.0 - normalized);
                }
            }
        }

        let mut scorer = FuzzyScorer::new(trimmed);
        let mut candidates: Vec<(String, f64, bool, f64, String)> = Vec::new();
        if fts_scores.len() >= limit {
            let mut ranked_fts: Vec<(String, f64)> = fts_scores.into_iter().collect();
            ranked_fts.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            ranked_fts.truncate(limit.saturating_mul(2));
            let mut lite_stmt = conn.prepare_cached(
                "SELECT title, project, summary, tags_json, folder, last_activity_at
                 FROM inbox_threads WHERE id = ?1",
            )?;
            for (id, fts_score) in ranked_fts {
                let Some((title, project, summary, tags_json, folder, last_act)) = lite_stmt
                    .query_row(params![&id], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, String>(2)?,
                            row.get::<_, String>(3)?,
                            row.get::<_, Option<String>>(4)?,
                            row.get::<_, String>(5)?,
                        ))
                    })
                    .optional()?
                else {
                    continue;
                };
                let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
                let fuzzy_score = scorer.score_fields(
                    &title,
                    &project,
                    &summary,
                    folder.as_deref().unwrap_or(""),
                    &tags,
                );
                let combined = fts_score * 0.65 + fuzzy_score * 0.35;
                candidates.push((id, combined, true, fuzzy_score, last_act));
            }
        } else {
            let header_rows: Vec<LiteSearchHeader> = {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, title, project, summary, tags_json, folder, last_activity_at
                     FROM inbox_threads",
                )?;
                let mapped = stmt.query_map([], |row| {
                    Ok(LiteSearchHeader {
                        id: row.get(0)?,
                        title: row.get(1)?,
                        project: row.get(2)?,
                        summary: row.get(3)?,
                        tags_json: row.get(4)?,
                        folder: row.get(5)?,
                        last_activity_at: row.get(6)?,
                    })
                })?;
                mapped.collect::<Result<Vec<_>, _>>()?
            };

            for h in header_rows {
                let fts_score = fts_scores.get(&h.id).copied().unwrap_or(0.0);
                let fts_matched = fts_score > 0.0;
                let tags: Vec<String> = serde_json::from_str(&h.tags_json).unwrap_or_default();
                let fuzzy_score = scorer.score_fields(
                    &h.title,
                    &h.project,
                    &h.summary,
                    h.folder.as_deref().unwrap_or(""),
                    &tags,
                );
                if !fts_matched && fuzzy_score < 0.25 {
                    continue;
                }
                let combined = fts_score * 0.65 + fuzzy_score * 0.35;
                candidates.push((h.id, combined, fts_matched, fuzzy_score, h.last_activity_at));
            }
        }

        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.4.cmp(&a.4))
        });
        candidates.truncate(limit);

        let mut hits = Vec::with_capacity(candidates.len());
        for (id, score, fts_matched, fuzzy_score, _) in candidates {
            if let Some(thread) = load_thread_by_id(conn, &id)? {
                hits.push(InboxSearchHit {
                    thread,
                    score,
                    fts_matched,
                    fuzzy_score,
                });
            }
        }
        Ok(hits)
    }

    fn lock_state(&self) -> Result<std::sync::MutexGuard<'_, InboxConnState>, AgentError> {
        self.state
            .lock()
            .map_err(|_| AgentError::Io(std::io::Error::other("inbox SQLite lock poisoned")))
    }
}

struct LiteSearchHeader {
    id: String,
    title: String,
    project: String,
    summary: String,
    tags_json: String,
    folder: Option<String>,
    last_activity_at: String,
}

const THREAD_HEADER_COLUMNS: &str = "id, project, title, created_at, updated_at, last_activity_at,
                status, unread, pinned, starred, archived, snoozed_until,
                model, sandbox_profile, tokens_used, estimated_cost_usd, budget_limit_usd,
                pr_number, pr_state, tags_json, folder, summary, suggested_action";

const SELECT_THREAD_HEADER_BY_ID: &str =
    "SELECT id, project, title, created_at, updated_at, last_activity_at,
                status, unread, pinned, starred, archived, snoozed_until,
                model, sandbox_profile, tokens_used, estimated_cost_usd, budget_limit_usd,
                pr_number, pr_state, tags_json, folder, summary, suggested_action
         FROM inbox_threads WHERE id = ?1";

fn decode_thread_header_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<InboxThread> {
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
}

fn decode_message_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TimelineMessage> {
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
}

fn load_thread_header(conn: &Connection, id: &str) -> Result<Option<InboxThread>, AgentError> {
    let mut stmt = conn.prepare_cached(SELECT_THREAD_HEADER_BY_ID)?;
    stmt.query_row(params![id], decode_thread_header_row)
        .optional()
        .map_err(AgentError::Sqlite)
}

fn load_matching_thread_headers(
    conn: &Connection,
    query: &InboxQuery,
    filter: InboxFilter,
) -> Result<Vec<InboxThread>, AgentError> {
    let mut sql = format!("SELECT {THREAD_HEADER_COLUMNS} FROM inbox_threads WHERE 1=1");
    let mut bind_strings: Vec<String> = Vec::new();

    if !query.include_archived {
        sql.push_str(" AND archived = 0");
    }
    if let Some(ref proj) = query.project {
        bind_strings.push(proj.clone());
        sql.push_str(&format!(" AND project = ?{}", bind_strings.len()));
    }
    if let Some(ref folder) = query.folder {
        bind_strings.push(folder.clone());
        sql.push_str(&format!(" AND folder = ?{}", bind_strings.len()));
    }
    match filter {
        InboxFilter::All => {}
        InboxFilter::Active => sql.push_str(" AND status != 'settled'"),
        InboxFilter::NeedsMe => sql.push_str(
            " AND (status IN ('needs_approval', 'failed') OR pr_state = 'review_required' OR suggested_action = 'approve')",
        ),
        InboxFilter::Failed => sql.push_str(" AND status = 'failed'"),
        InboxFilter::Settled => sql.push_str(" AND status = 'settled'"),
        InboxFilter::Starred => sql.push_str(" AND starred != 0"),
    }

    let mut stmt = conn.prepare(&sql)?;
    let refs: Vec<&dyn rusqlite::ToSql> = bind_strings
        .iter()
        .map(|s| s as &dyn rusqlite::ToSql)
        .collect();
    let mapped = stmt.query_map(refs.as_slice(), decode_thread_header_row)?;
    mapped
        .collect::<Result<Vec<_>, _>>()
        .map_err(AgentError::Sqlite)
}

fn load_thread_by_id(conn: &Connection, id: &str) -> Result<Option<InboxThread>, AgentError> {
    let Some(mut thread) = load_thread_header(conn, id)? else {
        return Ok(None);
    };
    let mut stmt = conn.prepare_cached(
        "SELECT id, thread_id, seq, kind, content, metadata_json, created_at
         FROM inbox_messages
         WHERE thread_id = ?1
         ORDER BY seq ASC",
    )?;
    let msgs = stmt
        .query_map(params![id], decode_message_row)?
        .collect::<Result<Vec<_>, _>>()?;
    thread.messages = msgs;
    Ok(Some(thread))
}

fn hydrate_threads_messages(
    conn: &Connection,
    threads: &mut [InboxThread],
) -> Result<(), AgentError> {
    if threads.is_empty() {
        return Ok(());
    }
    if threads.len() <= 8 {
        let mut stmt = conn.prepare_cached(
            "SELECT id, thread_id, seq, kind, content, metadata_json, created_at
             FROM inbox_messages
             WHERE thread_id = ?1
             ORDER BY seq ASC",
        )?;
        for thread in threads.iter_mut() {
            let msgs = stmt
                .query_map(params![&thread.id], decode_message_row)?
                .collect::<Result<Vec<_>, _>>()?;
            thread.messages = msgs;
        }
        return Ok(());
    }

    for chunk in threads.chunks_mut(250) {
        let mut index_by_id: HashMap<String, usize> = HashMap::with_capacity(chunk.len());
        let mut placeholders = String::with_capacity(chunk.len() * 4);
        for (idx, t) in chunk.iter().enumerate() {
            index_by_id.insert(t.id.clone(), idx);
            if idx > 0 {
                placeholders.push_str(", ");
            }
            placeholders.push('?');
            placeholders.push_str(&(idx + 1).to_string());
        }
        let sql = format!(
            "SELECT id, thread_id, seq, kind, content, metadata_json, created_at
             FROM inbox_messages
             WHERE thread_id IN ({placeholders})
             ORDER BY thread_id ASC, seq ASC"
        );
        let mut stmt = conn.prepare(&sql)?;
        let refs: Vec<&dyn rusqlite::ToSql> = chunk
            .iter()
            .map(|t| &t.id as &dyn rusqlite::ToSql)
            .collect();
        let rows = stmt.query_map(refs.as_slice(), decode_message_row)?;
        for row in rows {
            let msg = row?;
            if let Some(&idx) = index_by_id.get(&msg.thread_id) {
                chunk[idx].messages.push(msg);
            }
        }
    }
    Ok(())
}

struct FtsHeaderRow<'a> {
    thread_id: &'a str,
    title: &'a str,
    project: &'a str,
    summary: &'a str,
    tags_text: &'a str,
    folder_text: &'a str,
}

fn insert_fts_header_row(
    conn: &Connection,
    thread_rowid: i64,
    hdr: &FtsHeaderRow<'_>,
) -> Result<(), AgentError> {
    let mut fts_stmt = conn.prepare_cached(
        "INSERT INTO inbox_threads_fts (rowid, thread_id, title, project, summary, tags, folder, messages_text)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, '')",
    )?;
    fts_stmt.execute(params![
        thread_rowid,
        hdr.thread_id,
        hdr.title,
        hdr.project,
        hdr.summary,
        hdr.tags_text,
        hdr.folder_text,
    ])?;
    Ok(())
}

fn insert_fts_message_row(
    conn: &Connection,
    msg_rowid: i64,
    thread_id: &str,
    message_text: &str,
) -> Result<(), AgentError> {
    if message_text.trim().is_empty() {
        return Ok(());
    }
    let fts_rowid = MESSAGE_FTS_ROWID_BASE + msg_rowid;
    let mut fts_stmt = conn.prepare_cached(
        "INSERT INTO inbox_threads_fts (rowid, thread_id, title, project, summary, tags, folder, messages_text)
         VALUES (?1, ?2, '', '', '', '', '', ?3)",
    )?;
    fts_stmt.execute(params![fts_rowid, thread_id, message_text])?;
    Ok(())
}

fn update_fts_header_row(conn: &Connection, hdr: &FtsHeaderRow<'_>) -> Result<(), AgentError> {
    let thread_rowid: Option<i64> = {
        let mut stmt =
            conn.prepare_cached("SELECT rowid FROM inbox_threads WHERE id = ?1 LIMIT 1")?;
        stmt.query_row(params![hdr.thread_id], |r| r.get(0))
            .optional()?
    };
    if let Some(rowid) = thread_rowid {
        let updated = {
            let mut upd = conn.prepare_cached(
                "UPDATE inbox_threads_fts
                 SET title = ?1, project = ?2, summary = ?3, tags = ?4, folder = ?5
                 WHERE rowid = ?6",
            )?;
            upd.execute(params![
                hdr.title,
                hdr.project,
                hdr.summary,
                hdr.tags_text,
                hdr.folder_text,
                rowid,
            ])?
        };
        if updated == 0 {
            insert_fts_header_row(conn, rowid, hdr)?;
        }
    }
    Ok(())
}

fn rebuild_all_fts(conn: &Connection) -> Result<(), AgentError> {
    conn.execute_batch(
        "BEGIN IMMEDIATE;
         DELETE FROM inbox_threads_fts;
         INSERT INTO inbox_threads_fts (rowid, thread_id, title, project, summary, tags, folder, messages_text)
         SELECT rowid, id, title, project, summary, tags_json, COALESCE(folder, ''), ''
         FROM inbox_threads;
         INSERT INTO inbox_threads_fts (rowid, thread_id, title, project, summary, tags, folder, messages_text)
         SELECT (281474976710656 + ROW_NUMBER() OVER ()), thread_id, '', '', '', '', '', content
         FROM inbox_messages
         WHERE TRIM(content) != '';
         INSERT INTO inbox_meta (key, int_val) VALUES ('fts_dirty', 0)
         ON CONFLICT(key) DO UPDATE SET int_val = 0;
         COMMIT;",
    )?;
    Ok(())
}

fn parse_two_digits(b0: u8, b1: u8) -> Option<u32> {
    if b0.is_ascii_digit() && b1.is_ascii_digit() {
        Some(u32::from(b0 - b'0') * 10 + u32::from(b1 - b'0'))
    } else {
        None
    }
}

fn parse_utc_rfc3339_fast(raw: &str) -> Option<DateTime<Utc>> {
    let b = raw.as_bytes();
    if b.len() < 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
    {
        return None;
    }
    let year =
        i32::try_from(parse_two_digits(b[0], b[1])? * 100 + parse_two_digits(b[2], b[3])?).ok()?;
    let month = parse_two_digits(b[5], b[6])?;
    let day = parse_two_digits(b[8], b[9])?;
    let hour = parse_two_digits(b[11], b[12])?;
    let min = parse_two_digits(b[14], b[15])?;
    let sec = parse_two_digits(b[17], b[18])?;

    let mut pos = 19usize;
    let mut nanos = 0u32;
    if b.get(pos) == Some(&b'.') {
        pos += 1;
        let mut scale = 100_000_000u32;
        while pos < b.len() && b[pos].is_ascii_digit() {
            if scale > 0 {
                nanos += u32::from(b[pos] - b'0') * scale;
                scale /= 10;
            }
            pos += 1;
        }
    }
    let tz = &b[pos..];
    if tz != b"Z" && tz != b"+00:00" {
        return None;
    }
    let date = chrono::NaiveDate::from_ymd_opt(year, month, day)?;
    let time = date.and_hms_nano_opt(hour, min, sec, nanos)?;
    Some(Utc.from_utc_datetime(&time))
}

fn parse_dt(raw: &str) -> DateTime<Utc> {
    if let Some(fast) = parse_utc_rfc3339_fast(raw) {
        return fast;
    }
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

struct FuzzyScorer {
    needle: String,
    needle_chars: Vec<char>,
    hay_lower: String,
    word_chars: Vec<char>,
    prev: Vec<usize>,
    curr: Vec<usize>,
}

impl FuzzyScorer {
    fn new(query: &str) -> Self {
        let needle = query.to_ascii_lowercase();
        let needle_chars: Vec<char> = needle.chars().collect();
        Self {
            needle,
            needle_chars,
            hay_lower: String::with_capacity(128),
            word_chars: Vec::with_capacity(32),
            prev: Vec::with_capacity(64),
            curr: Vec::with_capacity(64),
        }
    }

    fn score_fields(
        &mut self,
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
            if weight <= best {
                continue;
            }
            let s = self.score_haystack(field) * weight;
            if s > best {
                best = s;
            }
        }
        if 0.90 > best {
            for tag in tags {
                let s = self.score_haystack(tag) * 0.90;
                if s > best {
                    best = s;
                }
            }
        }
        best
    }

    fn score_haystack(&mut self, raw_haystack: &str) -> f64 {
        if self.needle.is_empty() || raw_haystack.is_empty() {
            return 0.0;
        }
        self.hay_lower.clear();
        self.hay_lower.push_str(raw_haystack);
        self.hay_lower.make_ascii_lowercase();

        if self.hay_lower.contains(&self.needle) {
            return 1.0;
        }

        let total = self.needle_chars.len();
        let subseq_score = {
            let mut h_chars = self.hay_lower.chars();
            let mut matched = 0usize;
            for &nc in &self.needle_chars {
                if h_chars.by_ref().any(|hc| hc == nc) {
                    matched += 1;
                } else {
                    break;
                }
            }
            if matched == total {
                let hay_char_len = self.hay_lower.chars().count().max(total);
                0.75 * (total as f64 / hay_char_len as f64).sqrt()
            } else {
                0.0
            }
        };

        let needle_byte_len = self.needle.len();
        let mut best_word = 0.0f64;
        let hay_len = self.hay_lower.len();
        let mut start = 0usize;
        while start < hay_len {
            let rest = &self.hay_lower[start..];
            let Some((rel, ch)) = rest.char_indices().next() else {
                break;
            };
            let idx = start + rel;
            if !ch.is_alphanumeric() {
                start = idx + ch.len_utf8();
                continue;
            }
            let word_start = idx;
            let mut word_end = hay_len;
            for (r2, c2) in self.hay_lower[word_start..].char_indices() {
                if !c2.is_alphanumeric() {
                    word_end = word_start + r2;
                    break;
                }
            }
            start = word_end;
            let word_byte_len = word_end - word_start;
            if word_byte_len < 2 {
                continue;
            }
            let max_len = needle_byte_len.max(word_byte_len);
            if max_len == 0 {
                continue;
            }
            self.word_chars.clear();
            self.word_chars
                .extend(self.hay_lower[word_start..word_end].chars());
            let m = total;
            let n = self.word_chars.len();
            let min_possible_dist = m.abs_diff(n);
            let upper_bound_sim = 1.0 - (min_possible_dist as f64 / max_len as f64);
            if upper_bound_sim < 0.65 || upper_bound_sim <= best_word {
                continue;
            }

            let dist = levenshtein_buffered(
                &self.needle_chars,
                &self.word_chars,
                &mut self.prev,
                &mut self.curr,
            );
            let sim = 1.0 - (dist as f64 / max_len as f64);
            if sim > best_word {
                best_word = sim;
            }
        }

        subseq_score.max(if best_word >= 0.65 { best_word } else { 0.0 })
    }
}

fn levenshtein_buffered(
    a_chars: &[char],
    b_chars: &[char],
    prev: &mut Vec<usize>,
    curr: &mut Vec<usize>,
) -> usize {
    let m = a_chars.len();
    let n = b_chars.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    prev.clear();
    prev.extend(0..=n);
    curr.resize(n + 1, 0);
    for (i, &ac) in a_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b_chars.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(prev, curr);
    }
    prev[n]
}
