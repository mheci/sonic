use thiserror::Error;

/// Unified error type for `sonic-agent`.
#[derive(Debug, Error)]
pub enum AgentError {
    #[error("git command failed ({command}): {stderr}")]
    Git { command: String, stderr: String },

    #[error("worktree not found: {0}")]
    WorktreeNotFound(String),

    #[error("SQLite storage error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("memory entry not found: {0}")]
    MemoryNotFound(String),

    #[error("context node or branch not found: {0}")]
    ContextNotFound(String),

    #[error("skill error: {0}")]
    Skill(String),

    #[error("MCP client error: {0}")]
    Mcp(String),

    #[error("tool `{tool}` failed: {message}")]
    ToolExecution { tool: String, message: String },

    #[error("scheduler error: {0}")]
    Scheduler(String),

    #[error("inbox thread or message not found: {0}")]
    InboxNotFound(String),

    #[error("provider routing error: {0}")]
    Provider(String),

    #[error("swarm error: {0}")]
    Swarm(String),

    #[error("sub-agent roster error: {0}")]
    Roster(String),

    #[error("agent cancelled")]
    Cancelled,

    #[error("sandbox error: {0}")]
    Sandbox(#[from] sonic_sandbox::SandboxError),

    #[error("protocol error: {0}")]
    Protocol(#[from] sonic_protocol::ProtocolError),

    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
