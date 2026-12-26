use thiserror::Error;

/// Unified error type for `sonic-protocol`.
#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("invalid IPC magic: expected 0x{expected:08X}, got 0x{actual:08X}")]
    InvalidMagic { expected: u32, actual: u32 },

    #[error("unsupported IPC protocol version: {0}")]
    UnsupportedVersion(u16),

    #[error("unknown IPC frame type: {0}")]
    UnknownFrameType(u16),

    #[error("frame header truncated: expected {expected} bytes, got {actual}")]
    TruncatedHeader { expected: usize, actual: usize },

    #[error("frame payload truncated: expected {expected} bytes, got {actual}")]
    TruncatedPayload { expected: usize, actual: usize },

    #[error("frame payload too large: {actual} bytes exceeds max {max}")]
    PayloadTooLarge { actual: usize, max: usize },

    #[error("remote engine error (code {code}): {message}")]
    RemoteError { code: i32, message: String },

    #[error("unexpected IPC frame type: expected {expected}, got {actual}")]
    UnexpectedFrame { expected: String, actual: String },

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("HTTP transport error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("HTTP status error {status}: {body}")]
    HttpStatus { status: u16, body: String },

    #[error("server process error: {0}")]
    ServerProcess(String),

    #[error("operation timed out: {0}")]
    Timeout(String),
}
