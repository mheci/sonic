use std::path::Path;
use std::str::FromStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use cron::Schedule;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::agent::BoxFuture;
use crate::error::AgentError;

/// Persistent scheduled automation job stored in SQLite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledJob {
    pub id: String,
    pub name: String,
    pub cron_expr: String,
    pub prompt: String,
    pub skill_id: Option<String>,
    pub workspace_path: Option<String>,
    pub paused: bool,
    pub created_at: DateTime<Utc>,
    pub last_run_at: Option<DateTime<Utc>>,
    pub next_run_at: Option<DateTime<Utc>>,
}

/// Input payload for creating a new scheduled job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NewScheduledJob {
    pub name: String,
    pub cron_expr: String,
    pub prompt: String,
    pub skill_id: Option<String>,
    pub workspace_path: Option<String>,
    pub paused: bool,
}

/// Status of an executed scheduled job run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobRunStatus {
    Success,
    Failed,
}

/// Persisted execution history record for a scheduled job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobRunRecord {
    pub id: String,
    pub job_id: String,
    pub started_at: DateTime<Utc>,
    pub finished_at: DateTime<Utc>,
    pub status: JobRunStatus,
    pub output: String,
    pub error: Option<String>,
}

/// Async callback executed when a scheduled job fires.
pub trait JobExecutor: Send + Sync {
    fn execute(&self, job: &ScheduledJob) -> BoxFuture<'_, Result<String, String>>;
}

/// Handle controlling a running background Tokio cron scheduler loop.
pub struct SchedulerHandle {
    shutdown_tx: watch::Sender<bool>,
    task: JoinHandle<()>,
}

impl SchedulerHandle {
    /// Signals the background loop to exit cleanly and awaits its termination.
    pub async fn stop(self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.task.await;
    }
}

/// SQLite-backed local cron scheduler supporting 5-, 6-, and 7-field cron expressions.
#[derive(Clone)]
pub struct CronScheduler {
    conn: Arc<Mutex<Connection>>,
    executor: Arc<dyn JobExecutor>,
}

impl CronScheduler {
    /// Opens or initializes the SQLite scheduler database at `db_path`.
    pub fn open(
        db_path: impl AsRef<Path>,
        executor: Arc<dyn JobExecutor>,
    ) -> Result<Self, AgentError> {
        if let Some(parent) = db_path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path.as_ref())?;
        init_scheduler_schema(&conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            executor,
        })
    }

    /// Parses and validates a cron expression (accepts standard 5-field POSIX or 6/7-field `cron` syntax).
    pub fn parse_schedule(expr: &str) -> Result<Schedule, AgentError> {
        let normalized = normalize_cron_expr(expr);
        Schedule::from_str(&normalized).map_err(|err| {
            AgentError::Scheduler(format!("invalid cron expression `{expr}`: {err}"))
        })
    }

    /// Computes the next UTC trigger timestamp after `after` for `expr`.
    pub fn next_trigger(
        expr: &str,
        after: DateTime<Utc>,
    ) -> Result<Option<DateTime<Utc>>, AgentError> {
        let schedule = Self::parse_schedule(expr)?;
        Ok(schedule.after(&after).next())
    }

    /// Creates and persists a new scheduled job.
    pub fn add_job(&self, new: NewScheduledJob) -> Result<ScheduledJob, AgentError> {
        let now = Utc::now();
        let next_run_at = if new.paused {
            None
        } else {
            Self::next_trigger(&new.cron_expr, now)?
        };

        let job = ScheduledJob {
            id: Uuid::new_v4().to_string(),
            name: new.name,
            cron_expr: new.cron_expr,
            prompt: new.prompt,
            skill_id: new.skill_id,
            workspace_path: new.workspace_path,
            paused: new.paused,
            created_at: now,
            last_run_at: None,
            next_run_at,
        };

        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO scheduled_jobs (id, name, cron_expr, prompt, skill_id, workspace_path, paused, created_at, last_run_at, next_run_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                job.id,
                job.name,
                job.cron_expr,
                job.prompt,
                job.skill_id,
                job.workspace_path,
                i64::from(job.paused),
                job.created_at.to_rfc3339(),
                job.last_run_at.map(|d| d.to_rfc3339()),
                job.next_run_at.map(|d| d.to_rfc3339()),
            ],
        )?;
        Ok(job)
    }

    /// Retrieves a job by ID.
    pub fn get_job(&self, job_id: &str) -> Result<Option<ScheduledJob>, AgentError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, name, cron_expr, prompt, skill_id, workspace_path, paused, created_at, last_run_at, next_run_at
             FROM scheduled_jobs WHERE id = ?1",
        )?;
        stmt.query_row(params![job_id], row_to_job)
            .optional()
            .map_err(AgentError::from)
    }

    /// Lists all persisted jobs.
    pub fn list_jobs(&self) -> Result<Vec<ScheduledJob>, AgentError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, name, cron_expr, prompt, skill_id, workspace_path, paused, created_at, last_run_at, next_run_at
             FROM scheduled_jobs ORDER BY created_at ASC",
        )?;
        let rows = stmt
            .query_map([], row_to_job)?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Pauses a job so it will not trigger on schedule.
    pub fn pause_job(&self, job_id: &str) -> Result<ScheduledJob, AgentError> {
        let mut job = self
            .get_job(job_id)?
            .ok_or_else(|| AgentError::Scheduler(format!("job not found: {job_id}")))?;
        job.paused = true;
        job.next_run_at = None;
        let conn = self.lock_conn()?;
        conn.execute(
            "UPDATE scheduled_jobs SET paused = 1, next_run_at = NULL WHERE id = ?1",
            params![job_id],
        )?;
        Ok(job)
    }

    /// Resumes a paused job and recomputes its next UTC trigger time.
    pub fn resume_job(&self, job_id: &str) -> Result<ScheduledJob, AgentError> {
        let mut job = self
            .get_job(job_id)?
            .ok_or_else(|| AgentError::Scheduler(format!("job not found: {job_id}")))?;
        job.paused = false;
        job.next_run_at = Self::next_trigger(&job.cron_expr, Utc::now())?;
        let conn = self.lock_conn()?;
        conn.execute(
            "UPDATE scheduled_jobs SET paused = 0, next_run_at = ?2 WHERE id = ?1",
            params![job_id, job.next_run_at.map(|d| d.to_rfc3339())],
        )?;
        Ok(job)
    }

    /// Deletes a job and its run history.
    pub fn delete_job(&self, job_id: &str) -> Result<bool, AgentError> {
        let conn = self.lock_conn()?;
        conn.execute("DELETE FROM job_runs WHERE job_id = ?1", params![job_id])?;
        let rows = conn.execute("DELETE FROM scheduled_jobs WHERE id = ?1", params![job_id])?;
        Ok(rows > 0)
    }

    /// Executes a job immediately regardless of its next scheduled time and records its run history.
    pub async fn run_now(&self, job_id: &str) -> Result<JobRunRecord, AgentError> {
        let job = self
            .get_job(job_id)?
            .ok_or_else(|| AgentError::Scheduler(format!("job not found: {job_id}")))?;
        self.execute_and_record(&job).await
    }

    /// Checks for all unpaused due jobs as of `now` and runs them sequentially.
    pub async fn tick_due_jobs(&self, now: DateTime<Utc>) -> Result<Vec<JobRunRecord>, AgentError> {
        let jobs = self.list_jobs()?;
        let mut records = Vec::new();
        for job in jobs {
            if job.paused {
                continue;
            }
            if let Some(next_at) = job.next_run_at
                && next_at <= now
            {
                let rec = self.execute_and_record(&job).await?;
                records.push(rec);
            }
        }
        Ok(records)
    }

    /// Lists recorded run history for a job, newest first.
    pub fn list_runs(&self, job_id: &str, limit: usize) -> Result<Vec<JobRunRecord>, AgentError> {
        let conn = self.lock_conn()?;
        let mut stmt = conn.prepare(
            "SELECT id, job_id, started_at, finished_at, status, output, error
             FROM job_runs WHERE job_id = ?1 ORDER BY started_at DESC LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(
                params![job_id, i64::try_from(limit).unwrap_or(50)],
                row_to_run,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Spawns a Tokio background loop polling every `poll_interval` for due jobs.
    #[must_use]
    pub fn start_background_loop(&self, poll_interval: Duration) -> SchedulerHandle {
        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let scheduler = self.clone();
        let interval = poll_interval.max(Duration::from_millis(50));

        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            loop {
                tokio::select! {
                    _ = ticker.tick() => {
                        let _ = scheduler.tick_due_jobs(Utc::now()).await;
                    }
                    changed = shutdown_rx.changed() => {
                        if changed.is_err() || *shutdown_rx.borrow() {
                            break;
                        }
                    }
                }
            }
        });

        SchedulerHandle { shutdown_tx, task }
    }

    async fn execute_and_record(&self, job: &ScheduledJob) -> Result<JobRunRecord, AgentError> {
        let started_at = Utc::now();
        let exec_result = self.executor.execute(job).await;
        let finished_at = Utc::now();

        let (status, output, error) = match exec_result {
            Ok(out) => (JobRunStatus::Success, out, None),
            Err(err) => (JobRunStatus::Failed, String::new(), Some(err)),
        };

        let record = JobRunRecord {
            id: Uuid::new_v4().to_string(),
            job_id: job.id.clone(),
            started_at,
            finished_at,
            status,
            output,
            error,
        };

        let next_run_at = if job.paused {
            None
        } else {
            Self::next_trigger(&job.cron_expr, finished_at)?
        };

        let conn = self.lock_conn()?;
        conn.execute(
            "INSERT INTO job_runs (id, job_id, started_at, finished_at, status, output, error)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                record.id,
                record.job_id,
                record.started_at.to_rfc3339(),
                record.finished_at.to_rfc3339(),
                match record.status {
                    JobRunStatus::Success => "success",
                    JobRunStatus::Failed => "failed",
                },
                record.output,
                record.error,
            ],
        )?;
        conn.execute(
            "UPDATE scheduled_jobs SET last_run_at = ?2, next_run_at = ?3 WHERE id = ?1",
            params![
                job.id,
                finished_at.to_rfc3339(),
                next_run_at.map(|d| d.to_rfc3339()),
            ],
        )?;

        Ok(record)
    }

    fn lock_conn(&self) -> Result<std::sync::MutexGuard<'_, Connection>, AgentError> {
        self.conn
            .lock()
            .map_err(|_| AgentError::Scheduler("scheduler SQLite mutex poisoned".to_owned()))
    }
}

fn normalize_cron_expr(expr: &str) -> String {
    let trimmed = expr.trim();
    let fields: Vec<&str> = trimmed.split_whitespace().collect();
    if fields.len() == 5 {
        format!("0 {trimmed}")
    } else {
        trimmed.to_owned()
    }
}

fn init_scheduler_schema(conn: &Connection) -> Result<(), rusqlite::Error> {
    conn.execute_batch(
        "
        PRAGMA journal_mode = WAL;
        CREATE TABLE IF NOT EXISTS scheduled_jobs (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            cron_expr TEXT NOT NULL,
            prompt TEXT NOT NULL,
            skill_id TEXT,
            workspace_path TEXT,
            paused INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            last_run_at TEXT,
            next_run_at TEXT
        );
        CREATE TABLE IF NOT EXISTS job_runs (
            id TEXT PRIMARY KEY,
            job_id TEXT NOT NULL,
            started_at TEXT NOT NULL,
            finished_at TEXT NOT NULL,
            status TEXT NOT NULL,
            output TEXT NOT NULL,
            error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_job_runs_job ON job_runs(job_id, started_at DESC);
        ",
    )
}

fn parse_dt(raw: String) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(&raw)
        .map(|d| d.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now())
}

fn row_to_job(row: &rusqlite::Row<'_>) -> Result<ScheduledJob, rusqlite::Error> {
    let paused_int: i64 = row.get(6)?;
    let created_raw: String = row.get(7)?;
    let last_raw: Option<String> = row.get(8)?;
    let next_raw: Option<String> = row.get(9)?;

    Ok(ScheduledJob {
        id: row.get(0)?,
        name: row.get(1)?,
        cron_expr: row.get(2)?,
        prompt: row.get(3)?,
        skill_id: row.get(4)?,
        workspace_path: row.get(5)?,
        paused: paused_int != 0,
        created_at: parse_dt(created_raw),
        last_run_at: last_raw.map(parse_dt),
        next_run_at: next_raw.map(parse_dt),
    })
}

fn row_to_run(row: &rusqlite::Row<'_>) -> Result<JobRunRecord, rusqlite::Error> {
    let started_raw: String = row.get(2)?;
    let finished_raw: String = row.get(3)?;
    let status_raw: String = row.get(4)?;
    Ok(JobRunRecord {
        id: row.get(0)?,
        job_id: row.get(1)?,
        started_at: parse_dt(started_raw),
        finished_at: parse_dt(finished_raw),
        status: if status_raw == "success" {
            JobRunStatus::Success
        } else {
            JobRunStatus::Failed
        },
        output: row.get(5)?,
        error: row.get(6)?,
    })
}
