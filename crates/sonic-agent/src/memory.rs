use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::error::AgentError;

/// Hermes-style memory hierarchy layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLayer {
    /// Curated workspace/project facts mirrored to `MEMORY.md`.
    Core,
    /// User preferences & profile mirrored to `USER.md`.
    User,
    /// Chronological session episodes.
    Episodic,
    /// Extracted semantic facts and architecture insights.
    Semantic,
}

impl MemoryLayer {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::User => "user",
            Self::Episodic => "episodic",
            Self::Semantic => "semantic",
        }
    }

    fn from_str(raw: &str) -> Self {
        match raw {
            "core" => Self::Core,
            "user" => Self::User,
            "episodic" => Self::Episodic,
            _ => Self::Semantic,
        }
    }
}

/// Persistent memory record stored in SQLite (with optional dense embedding vector).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub layer: MemoryLayer,
    pub title: String,
    pub content: String,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub importance: f32,
    pub source_session: Option<String>,
    pub embedding: Option<Vec<f32>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

/// Input payload for creating a new memory entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewMemory {
    pub layer: MemoryLayer,
    pub title: String,
    pub content: String,
    pub tags: Vec<String>,
    pub pinned: bool,
    pub importance: f32,
    pub source_session: Option<String>,
    pub embedding: Option<Vec<f32>>,
}

/// Scored search hit returned by hybrid FTS5 + vector recall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemorySearchHit {
    pub entry: MemoryEntry,
    pub score: f64,
    pub fts_score: f64,
    pub vector_score: f64,
}

/// Chronological episodic session log record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeLog {
    pub id: String,
    pub session_id: String,
    pub role: String,
    pub content: String,
    pub summary: Option<String>,
    pub created_at: DateTime<Utc>,
}

struct CachedDocTfidf {
    entry: MemoryEntry,
    sparse_vec: HashMap<String, f64>,
    sparse_norm: f64,
}

struct CachedTfidfCorpus {
    generation: u64,
    layer_filter: Option<MemoryLayer>,
    idf: HashMap<String, f64>,
    docs: Vec<CachedDocTfidf>,
}

/// Hermes-style layered persistent memory combining `MEMORY.md`, `USER.md`, and SQLite FTS5 + vector recall.
#[derive(Clone)]
pub struct MemoryStore {
    root_dir: PathBuf,
    memory_md_path: PathBuf,
    user_md_path: PathBuf,
    conn: Arc<Mutex<Connection>>,
    generation: Arc<AtomicU64>,
    tfidf_cache: Arc<Mutex<Option<CachedTfidfCorpus>>>,
}

impl std::fmt::Debug for MemoryStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryStore")
            .field("root_dir", &self.root_dir)
            .field("memory_md_path", &self.memory_md_path)
            .field("user_md_path", &self.user_md_path)
            .finish()
    }
}

impl MemoryStore {
    /// Opens or initializes a `MemoryStore` inside `root_dir` (`memory.db`, `MEMORY.md`, `USER.md`).
    pub fn open(root_dir: impl AsRef<Path>) -> Result<Self, AgentError> {
        let dir = root_dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;

        let db_path = dir.join("memory.db");
        let conn = Connection::open(&db_path)?;
        init_schema(&conn)?;

        let memory_md_path = dir.join("MEMORY.md");
        let user_md_path = dir.join("USER.md");
        if !memory_md_path.exists() {
            std::fs::write(
                &memory_md_path,
                "# Sonic Memory\n\nPinned project facts and conventions.\n",
            )?;
        }
        if !user_md_path.exists() {
            std::fs::write(
                &user_md_path,
                "# User Profile\n\nPersistent user preferences and workflow rules.\n",
            )?;
        }

        Ok(Self {
            root_dir: dir,
            memory_md_path,
            user_md_path,
            conn: Arc::new(Mutex::new(conn)),
            generation: Arc::new(AtomicU64::new(1)),
            tfidf_cache: Arc::new(Mutex::new(None)),
        })
    }

    #[must_use]
    pub fn memory_md_path(&self) -> &Path {
        &self.memory_md_path
    }

    #[must_use]
    pub fn user_md_path(&self) -> &Path {
        &self.user_md_path
    }

    pub fn read_memory_md(&self) -> Result<String, AgentError> {
        Ok(std::fs::read_to_string(&self.memory_md_path)?)
    }

    pub fn write_memory_md(&self, content: &str) -> Result<(), AgentError> {
        Ok(std::fs::write(&self.memory_md_path, content)?)
    }

    pub fn read_user_md(&self) -> Result<String, AgentError> {
        Ok(std::fs::read_to_string(&self.user_md_path)?)
    }

    pub fn write_user_md(&self, content: &str) -> Result<(), AgentError> {
        Ok(std::fs::write(&self.user_md_path, content)?)
    }

    /// Inserts a memory entry into SQLite + FTS5 index and syncs pinned Core/User entries to Markdown.
    pub fn add_memory(&self, new: NewMemory) -> Result<MemoryEntry, AgentError> {
        let now = Utc::now();
        let entry = MemoryEntry {
            id: Uuid::new_v4().to_string(),
            layer: new.layer,
            title: new.title,
            content: new.content,
            tags: new.tags,
            pinned: new.pinned,
            importance: new.importance.clamp(0.0, 1.0),
            source_session: new.source_session,
            embedding: new.embedding,
            created_at: now,
            updated_at: now,
        };

        let tags_json = serde_json::to_string(&entry.tags)?;
        let tags_text = entry.tags.join(" ");
        let emb_blob = entry.embedding.as_deref().map(encode_embedding_blob);

        {
            let conn = self.lock_conn()?;
            conn.execute_batch("BEGIN IMMEDIATE;")?;
            let tx_res = (|| -> Result<(), AgentError> {
                let mut ins_stmt = conn.prepare_cached(
                    "INSERT INTO memories (id, layer, title, content, tags_json, pinned, importance, source_session, embedding_json, embedding_blob, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, NULL, ?9, ?10, ?11)",
                )?;
                ins_stmt.execute(params![
                    entry.id,
                    entry.layer.as_str(),
                    entry.title,
                    entry.content,
                    tags_json,
                    i64::from(entry.pinned),
                    f64::from(entry.importance),
                    entry.source_session,
                    emb_blob,
                    entry.created_at.to_rfc3339(),
                    entry.updated_at.to_rfc3339(),
                ])?;
                let mut fts_stmt = conn.prepare_cached(
                    "INSERT INTO memories_fts (id, title, content, tags) VALUES (?1, ?2, ?3, ?4)",
                )?;
                fts_stmt.execute(params![entry.id, entry.title, entry.content, tags_text])?;
                Ok(())
            })();
            match tx_res {
                Ok(()) => conn.execute_batch("COMMIT;")?,
                Err(err) => {
                    let _ = conn.execute_batch("ROLLBACK;");
                    return Err(err);
                }
            }
        }
        self.generation.fetch_add(1, Ordering::AcqRel);

        if entry.pinned && matches!(entry.layer, MemoryLayer::Core | MemoryLayer::User) {
            self.sync_pinned_to_markdown()?;
        }

        Ok(entry)
    }

    /// Retrieves a memory entry by ID.
    pub fn get_memory(&self, id: &str) -> Result<Option<MemoryEntry>, AgentError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, layer, title, content, tags_json, pinned, importance, source_session, embedding_json, created_at, updated_at, embedding_blob
             FROM memories WHERE id = ?1",
        )?;
        stmt.query_row(params![id], row_to_memory_entry)
            .optional()
            .map_err(AgentError::from)
    }

    /// Updates a memory entry's title, content, tags, pinned flag, or importance.
    pub fn update_memory(
        &self,
        id: &str,
        title: Option<String>,
        content: Option<String>,
        tags: Option<Vec<String>>,
        pinned: Option<bool>,
        importance: Option<f32>,
    ) -> Result<MemoryEntry, AgentError> {
        let mut existing = self
            .get_memory(id)?
            .ok_or_else(|| AgentError::MemoryNotFound(id.to_owned()))?;

        if let Some(t) = title {
            existing.title = t;
        }
        if let Some(c) = content {
            existing.content = c;
        }
        if let Some(tg) = tags {
            existing.tags = tg;
        }
        if let Some(p) = pinned {
            existing.pinned = p;
        }
        if let Some(imp) = importance {
            existing.importance = imp.clamp(0.0, 1.0);
        }
        existing.updated_at = Utc::now();

        let tags_json = serde_json::to_string(&existing.tags)?;
        let tags_text = existing.tags.join(" ");

        {
            let conn = self.lock_conn()?;
            conn.execute(
                "UPDATE memories
                 SET title = ?2, content = ?3, tags_json = ?4, pinned = ?5, importance = ?6, updated_at = ?7
                 WHERE id = ?1",
                params![
                    existing.id,
                    existing.title,
                    existing.content,
                    tags_json,
                    i64::from(existing.pinned),
                    f64::from(existing.importance),
                    existing.updated_at.to_rfc3339(),
                ],
            )?;
            conn.execute(
                "DELETE FROM memories_fts WHERE id = ?1",
                params![existing.id],
            )?;
            conn.execute(
                "INSERT INTO memories_fts (id, title, content, tags) VALUES (?1, ?2, ?3, ?4)",
                params![existing.id, existing.title, existing.content, tags_text],
            )?;
        }
        self.generation.fetch_add(1, Ordering::AcqRel);

        if matches!(existing.layer, MemoryLayer::Core | MemoryLayer::User) {
            self.sync_pinned_to_markdown()?;
        }

        Ok(existing)
    }

    /// Deletes a memory entry from SQLite and FTS5.
    pub fn delete_memory(&self, id: &str) -> Result<bool, AgentError> {
        let affected = {
            let conn = self.lock_conn()?;
            conn.execute("DELETE FROM memories_fts WHERE id = ?1", params![id])?;
            conn.execute("DELETE FROM memories WHERE id = ?1", params![id])?
        };
        if affected > 0 {
            self.generation.fetch_add(1, Ordering::AcqRel);
        }
        Ok(affected > 0)
    }

    /// Lists memory entries optionally filtered by layer and pinned flag.
    pub fn list_memories(
        &self,
        layer: Option<MemoryLayer>,
        pinned_only: bool,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>, AgentError> {
        let conn = self.lock_conn()?;
        let mut sql = String::from(
            "SELECT id, layer, title, content, tags_json, pinned, importance, source_session, embedding_json, created_at, updated_at, embedding_blob
             FROM memories WHERE 1=1",
        );
        if let Some(l) = layer {
            sql.push_str(&format!(" AND layer = '{}'", l.as_str()));
        }
        if pinned_only {
            sql.push_str(" AND pinned = 1");
        }
        sql.push_str(" ORDER BY pinned DESC, updated_at DESC LIMIT ?1");

        let mut stmt = conn.prepare_cached(&sql)?;
        let rows = stmt
            .query_map(
                params![i64::try_from(limit).unwrap_or(100)],
                row_to_memory_entry,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Hybrid FTS5 BM25 + generation-cached TF-IDF / dense cosine vector recall across persistent memories.
    pub fn hybrid_search(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        layer_filter: Option<MemoryLayer>,
        limit: usize,
    ) -> Result<Vec<MemorySearchHit>, AgentError> {
        let cur_gen = self.generation.load(Ordering::Acquire);
        let fts_scores = self.query_fts_scores(query)?;
        let query_tokens = tokenize_for_tfidf(query);

        // Reuse generation-cached corpus IDF & per-document sparse TF-IDF vectors when unchanged.
        let mut cache_guard = self
            .tfidf_cache
            .lock()
            .map_err(|_| AgentError::Io(std::io::Error::other("tfidf cache lock poisoned")))?;

        let needs_rebuild = cache_guard
            .as_ref()
            .is_none_or(|c| c.generation != cur_gen || c.layer_filter != layer_filter);

        if needs_rebuild {
            let all_entries = self.list_memories(layer_filter, false, 1000)?;
            let doc_tokens: Vec<Vec<String>> = all_entries
                .iter()
                .map(|e| {
                    tokenize_for_tfidf(&format!("{} {} {}", e.title, e.content, e.tags.join(" ")))
                })
                .collect();
            let idf = compute_idf(&doc_tokens);
            let docs: Vec<CachedDocTfidf> = all_entries
                .into_iter()
                .zip(doc_tokens)
                .map(|(entry, tokens)| {
                    let sparse_vec = tfidf_vector(&tokens, &idf);
                    let sparse_norm = sparse_vec.values().map(|v| v * v).sum::<f64>().sqrt();
                    CachedDocTfidf {
                        entry,
                        sparse_vec,
                        sparse_norm,
                    }
                })
                .collect();
            *cache_guard = Some(CachedTfidfCorpus {
                generation: cur_gen,
                layer_filter,
                idf,
                docs,
            });
        }

        let Some(corpus) = cache_guard.as_ref() else {
            return Ok(Vec::new());
        };
        if corpus.docs.is_empty() {
            return Ok(Vec::new());
        }

        let query_vec = tfidf_vector(&query_tokens, &corpus.idf);
        let query_norm = query_vec.values().map(|v| v * v).sum::<f64>().sqrt();

        let mut hits: Vec<MemorySearchHit> = corpus
            .docs
            .iter()
            .filter_map(|doc| {
                let fts_score = fts_scores.get(&doc.entry.id).copied().unwrap_or(0.0);
                let vector_score = match (query_embedding, doc.entry.embedding.as_deref()) {
                    (Some(q), Some(e)) if q.len() == e.len() && !q.is_empty() => cosine_dense(q, e),
                    _ => cosine_sparse_prenormed(
                        &query_vec,
                        query_norm,
                        &doc.sparse_vec,
                        doc.sparse_norm,
                    ),
                };
                if fts_score <= 0.0 && vector_score <= 0.01 {
                    return None;
                }
                let pin_boost = if doc.entry.pinned { 0.15 } else { 0.0 };
                let imp_boost = f64::from(doc.entry.importance) * 0.10;
                let combined = (fts_score * 0.50) + (vector_score * 0.50) + pin_boost + imp_boost;
                Some(MemorySearchHit {
                    entry: doc.entry.clone(),
                    score: combined,
                    fts_score,
                    vector_score,
                })
            })
            .collect();

        drop(cache_guard);

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(limit);
        Ok(hits)
    }

    /// Appends an episodic session turn to SQLite.
    pub fn record_episode(
        &self,
        session_id: &str,
        role: &str,
        content: &str,
        summary: Option<&str>,
    ) -> Result<EpisodeLog, AgentError> {
        let log = EpisodeLog {
            id: Uuid::new_v4().to_string(),
            session_id: session_id.to_owned(),
            role: role.to_owned(),
            content: content.to_owned(),
            summary: summary.map(ToOwned::to_owned),
            created_at: Utc::now(),
        };
        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO episode_logs (id, session_id, role, content, summary, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                log.id,
                log.session_id,
                log.role,
                log.content,
                log.summary,
                log.created_at.to_rfc3339(),
            ],
        )?;
        Ok(log)
    }

    /// Lists chronological episodic logs for a session.
    pub fn list_episodes(
        &self,
        session_id: &str,
        limit: usize,
    ) -> Result<Vec<EpisodeLog>, AgentError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, session_id, role, content, summary, created_at
             FROM episode_logs WHERE session_id = ?1 ORDER BY created_at ASC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(
                params![session_id, i64::try_from(limit).unwrap_or(200)],
                |row| {
                    let created_raw: String = row.get(5)?;
                    let created_at = DateTime::parse_from_rfc3339(&created_raw)
                        .map(|dt| dt.with_timezone(&Utc))
                        .unwrap_or_else(|_| Utc::now());
                    Ok(EpisodeLog {
                        id: row.get(0)?,
                        session_id: row.get(1)?,
                        role: row.get(2)?,
                        content: row.get(3)?,
                        summary: row.get(4)?,
                        created_at,
                    })
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Rewrites `MEMORY.md` (Core pinned entries) and `USER.md` (User pinned entries) deterministically.
    pub fn sync_pinned_to_markdown(&self) -> Result<(), AgentError> {
        let core = self.list_memories(Some(MemoryLayer::Core), true, 200)?;
        let mut mem_md = String::from("# Sonic Memory\n\n");
        for item in &core {
            mem_md.push_str(&format!("## {}\n{}\n\n", item.title, item.content));
        }
        std::fs::write(&self.memory_md_path, mem_md)?;

        let user = self.list_memories(Some(MemoryLayer::User), true, 200)?;
        let mut user_md = String::from("# User Profile\n\n");
        for item in &user {
            user_md.push_str(&format!("## {}\n{}\n\n", item.title, item.content));
        }
        std::fs::write(&self.user_md_path, user_md)?;

        Ok(())
    }

    /// Automatically extracts durable user preferences and project facts from conversation messages.
    pub fn extract_memories_from_messages(
        &self,
        session_id: &str,
        messages: &[(String, String)],
    ) -> Result<Vec<MemoryEntry>, AgentError> {
        let mut seen_contents: HashSet<String> = self
            .list_memories(None, false, 500)?
            .into_iter()
            .map(|e| e.content.to_lowercase())
            .collect();

        let now = Utc::now();
        let mut pending: Vec<MemoryEntry> = Vec::new();
        for (role, text) in messages {
            if role != "user" && role != "assistant" {
                continue;
            }
            for sentence in text
                .split(['\n', '.'])
                .map(str::trim)
                .filter(|s| s.len() >= 12)
            {
                let lower = sentence.to_lowercase();
                if seen_contents.contains(&lower) {
                    continue;
                }

                let candidate = if lower.contains("i prefer ")
                    || lower.contains("always use ")
                    || lower.contains("never use ")
                    || lower.contains("my favorite ")
                {
                    Some((
                        MemoryLayer::User,
                        "User Preference",
                        vec!["preference".to_owned(), "auto-extracted".to_owned()],
                        true,
                        0.85f32,
                    ))
                } else if lower.contains("remember that ")
                    || lower.contains("architecture:")
                    || lower.contains("convention:")
                    || lower.contains("build command")
                {
                    Some((
                        MemoryLayer::Core,
                        "Project Fact",
                        vec!["project".to_owned(), "auto-extracted".to_owned()],
                        true,
                        0.80f32,
                    ))
                } else {
                    None
                };

                if let Some((layer, title, tags, pinned, importance)) = candidate {
                    seen_contents.insert(lower);
                    pending.push(MemoryEntry {
                        id: Uuid::new_v4().to_string(),
                        layer,
                        title: title.to_owned(),
                        content: sentence.to_owned(),
                        tags,
                        pinned,
                        importance,
                        source_session: Some(session_id.to_owned()),
                        embedding: None,
                        created_at: now,
                        updated_at: now,
                    });
                }
            }
        }

        if pending.is_empty() {
            return Ok(Vec::new());
        }

        let mut needs_md_sync = false;
        {
            let conn = self.lock_conn()?;
            conn.execute_batch("BEGIN IMMEDIATE;")?;
            let tx_res = (|| -> Result<(), AgentError> {
                let mut ins_stmt = conn.prepare_cached(
                    "INSERT INTO memories (id, layer, title, content, tags_json, pinned, importance, source_session, embedding_json, embedding_blob, created_at, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, NULL, NULL, ?9, ?10)",
                )?;
                let mut fts_stmt = conn.prepare_cached(
                    "INSERT INTO memories_fts (id, title, content, tags) VALUES (?1, ?2, ?3, ?4)",
                )?;
                let now_str = now.to_rfc3339();
                for entry in &pending {
                    let tags_json = serde_json::to_string(&entry.tags)?;
                    let tags_text = entry.tags.join(" ");
                    ins_stmt.execute(params![
                        entry.id,
                        entry.layer.as_str(),
                        entry.title,
                        entry.content,
                        tags_json,
                        i64::from(entry.pinned),
                        f64::from(entry.importance),
                        entry.source_session,
                        now_str,
                        now_str,
                    ])?;
                    fts_stmt.execute(params![entry.id, entry.title, entry.content, tags_text])?;
                    if entry.pinned && matches!(entry.layer, MemoryLayer::Core | MemoryLayer::User)
                    {
                        needs_md_sync = true;
                    }
                }
                Ok(())
            })();
            match tx_res {
                Ok(()) => conn.execute_batch("COMMIT;")?,
                Err(err) => {
                    let _ = conn.execute_batch("ROLLBACK;");
                    return Err(err);
                }
            }
        }
        self.generation.fetch_add(1, Ordering::AcqRel);
        if needs_md_sync {
            self.sync_pinned_to_markdown()?;
        }

        Ok(pending)
    }

    fn query_fts_scores(&self, query: &str) -> Result<HashMap<String, f64>, AgentError> {
        let terms: Vec<String> = tokenize_for_tfidf(query)
            .into_iter()
            .map(|t| format!("\"{}\"", t.replace('"', "")))
            .collect();
        if terms.is_empty() {
            return Ok(HashMap::new());
        }
        let fts_expr = terms.join(" OR ");
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare_cached(
            "SELECT id, bm25(memories_fts) AS rank FROM memories_fts WHERE memories_fts MATCH ?1 ORDER BY rank LIMIT 100",
        )?;
        let mut scores = HashMap::new();
        let rows = stmt.query_map(params![fts_expr], |row| {
            let id: String = row.get(0)?;
            let bm25: f64 = row.get(1)?;
            Ok((id, bm25))
        })?;
        for row in rows.flatten() {
            // SQLite bm25 returns negative values where more negative = better match.
            let norm = 1.0 / (1.0 + row.1.abs());
            scores.insert(row.0, norm);
        }
        Ok(scores)
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>, AgentError> {
        self.conn
            .lock()
            .map_err(|_| AgentError::Io(std::io::Error::other("memory SQLite mutex poisoned")))
    }
}

fn init_schema(conn: &Connection) -> Result<(), rusqlite::Error> {
    conn.execute_batch(
        "
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA temp_store = MEMORY;
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            layer TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            pinned INTEGER NOT NULL DEFAULT 0,
            importance REAL NOT NULL DEFAULT 0.5,
            source_session TEXT,
            embedding_json TEXT,
            embedding_blob BLOB,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            id UNINDEXED,
            title,
            content,
            tags,
            tokenize='porter unicode61'
        );
        CREATE TABLE IF NOT EXISTS episode_logs (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            summary TEXT,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_episode_session ON episode_logs(session_id, created_at);
        ",
    )?;
    // Backwards-compatible migration for existing memory.db files created prior to `embedding_blob`.
    let _ = conn.execute("ALTER TABLE memories ADD COLUMN embedding_blob BLOB", []);
    Ok(())
}

fn encode_embedding_blob(emb: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(emb.len() * 4);
    for &val in emb {
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    bytes
}

fn decode_embedding_blob(blob: &[u8]) -> Option<Vec<f32>> {
    if blob.is_empty() || !blob.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(blob.len() / 4);
    for &chunk in blob.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Some(out)
}

fn row_to_memory_entry(row: &rusqlite::Row<'_>) -> Result<MemoryEntry, rusqlite::Error> {
    let layer_str: String = row.get(1)?;
    let tags_json: String = row.get(4)?;
    let pinned_int: i64 = row.get(5)?;
    let importance: f64 = row.get(6)?;
    let created_raw: String = row.get(9)?;
    let updated_raw: String = row.get(10)?;
    let emb_blob: Option<Vec<u8>> = row.get(11).unwrap_or(None);

    let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
    let embedding: Option<Vec<f32>> = match emb_blob.as_deref().and_then(decode_embedding_blob) {
        Some(vec) => Some(vec),
        None => {
            let emb_json: Option<String> = row.get(8)?;
            emb_json.and_then(|s| serde_json::from_str(&s).ok())
        }
    };
    let created_at = DateTime::parse_from_rfc3339(&created_raw)
        .map(|d| d.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());
    let updated_at = DateTime::parse_from_rfc3339(&updated_raw)
        .map(|d| d.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now());

    Ok(MemoryEntry {
        id: row.get(0)?,
        layer: MemoryLayer::from_str(&layer_str),
        title: row.get(2)?,
        content: row.get(3)?,
        tags,
        pinned: pinned_int != 0,
        importance: importance as f32,
        source_session: row.get(7)?,
        embedding,
        created_at,
        updated_at,
    })
}

fn tokenize_for_tfidf(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .map(str::to_lowercase)
        .filter(|tok| tok.len() >= 2)
        .collect()
}

fn compute_idf(docs: &[Vec<String>]) -> HashMap<String, f64> {
    let n = docs.len() as f64;
    let mut df: HashMap<String, usize> = HashMap::new();
    for doc in docs {
        let unique: HashSet<&String> = doc.iter().collect();
        for term in unique {
            *df.entry(term.clone()).or_insert(0) += 1;
        }
    }
    df.into_iter()
        .map(|(term, count)| (term, ((n + 1.0) / (count as f64 + 1.0)).ln() + 1.0))
        .collect()
}

fn tfidf_vector(tokens: &[String], idf: &HashMap<String, f64>) -> HashMap<String, f64> {
    if tokens.is_empty() {
        return HashMap::new();
    }
    let mut tf: HashMap<String, usize> = HashMap::new();
    for tok in tokens {
        *tf.entry(tok.clone()).or_insert(0) += 1;
    }
    let len = tokens.len() as f64;
    tf.into_iter()
        .map(|(tok, count)| {
            let weight = (count as f64 / len) * idf.get(&tok).copied().unwrap_or(1.0);
            (tok, weight)
        })
        .collect()
}

fn cosine_sparse_prenormed(
    a: &HashMap<String, f64>,
    norm_a: f64,
    b: &HashMap<String, f64>,
    norm_b: f64,
) -> f64 {
    if norm_a == 0.0 || norm_b == 0.0 || a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut dot = 0.0;
    for (k, va) in smaller {
        if let Some(vb) = larger.get(k) {
            dot += va * vb;
        }
    }
    dot / (norm_a * norm_b)
}

fn cosine_dense(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        0.0
    } else {
        (dot / denom).max(0.0)
    }
}
