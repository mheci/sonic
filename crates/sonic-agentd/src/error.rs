//! Structured error types and Axum HTTP error responses for `sonic-agentd`.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use thiserror::Error;

/// Unified result alias for daemon operations.
pub type DaemonResult<T> = Result<T, DaemonError>;

/// Errors surfaced by `sonic-agentd` endpoints and background services.
#[derive(Debug, Error)]
pub enum DaemonError {
    #[error("bad request: {0}")]
    BadRequest(String),

    #[error("not found: {0}")]
    NotFound(String),

    #[error("conflict: {0}")]
    Conflict(String),

    #[error("upstream catalog error ({source_name}): {message}")]
    Upstream {
        source_name: String,
        message: String,
    },

    #[error("download error: {0}")]
    Download(String),

    #[error("agent runtime error: {0}")]
    Agent(#[from] sonic_agent::AgentError),

    #[error("sandbox error: {0}")]
    Sandbox(#[from] sonic_sandbox::SandboxError),

    #[error("extension error: {0}")]
    Extension(#[from] sonic_ext::ExtError),

    #[error("LSP error: {0}")]
    Lsp(#[from] sonic_lsp::LspError),

    #[error("checker error: {0}")]
    Checker(#[from] sonic_checkers::CheckerError),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("http client error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("internal error: {0}")]
    Internal(String),
}

impl DaemonError {
    fn status_and_code(&self) -> (StatusCode, &'static str) {
        match self {
            Self::BadRequest(_) => (StatusCode::BAD_REQUEST, "bad_request"),
            Self::NotFound(_) => (StatusCode::NOT_FOUND, "not_found"),
            Self::Conflict(_) => (StatusCode::CONFLICT, "conflict"),
            Self::Upstream { .. } => (StatusCode::BAD_GATEWAY, "upstream_error"),
            Self::Download(_) => (StatusCode::BAD_GATEWAY, "download_error"),
            Self::Agent(err) => match err {
                sonic_agent::AgentError::MemoryNotFound(_)
                | sonic_agent::AgentError::ContextNotFound(_)
                | sonic_agent::AgentError::InboxNotFound(_) => (StatusCode::NOT_FOUND, "not_found"),
                _ => (StatusCode::BAD_REQUEST, "agent_error"),
            },
            Self::Sandbox(err) => match err {
                sonic_sandbox::SandboxError::CommandDenied { .. }
                | sonic_sandbox::SandboxError::PathDenied { .. }
                | sonic_sandbox::SandboxError::ApprovalDenied { .. } => {
                    (StatusCode::FORBIDDEN, "sandbox_denied")
                }
                _ => (StatusCode::BAD_REQUEST, "sandbox_error"),
            },
            Self::Extension(err) => match err {
                sonic_ext::ExtError::ThemeNotFound(_)
                | sonic_ext::ExtError::PluginNotFound(_)
                | sonic_ext::ExtError::PanelNotFound(_) => (StatusCode::NOT_FOUND, "not_found"),
                sonic_ext::ExtError::UnknownTool(_)
                | sonic_ext::ExtError::InvalidToolArguments { .. }
                | sonic_ext::ExtError::Validation(_) => (StatusCode::BAD_REQUEST, "ext_error"),
                _ => (StatusCode::INTERNAL_SERVER_ERROR, "ext_error"),
            },
            Self::Lsp(_) => (StatusCode::BAD_REQUEST, "lsp_error"),
            Self::Checker(_) => (StatusCode::BAD_REQUEST, "checker_error"),
            Self::Json(_) => (StatusCode::BAD_REQUEST, "json_error"),
            Self::Http(_) => (StatusCode::BAD_GATEWAY, "http_error"),
            Self::Io(_) | Self::Internal(_) => {
                (StatusCode::INTERNAL_SERVER_ERROR, "internal_error")
            }
        }
    }
}

impl IntoResponse for DaemonError {
    fn into_response(self) -> Response {
        let (status, code) = self.status_and_code();
        let body = Json(json!({
            "error": self.to_string(),
            "code": code,
            "status": status.as_u16(),
        }));
        (status, body).into_response()
    }
}
