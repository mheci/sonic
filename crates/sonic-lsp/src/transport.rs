//! LSP JSON-RPC 2.0 `Content-Length` framed stdio transport.

use crate::error::LspError;
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

/// Upper bound on a single JSON-RPC frame payload (64 MiB) to guard against malformed headers.
pub const MAX_LSP_FRAME_BYTES: usize = 64 * 1024 * 1024;

/// Encodes a JSON-RPC payload with standard LSP `Content-Length` framing.
#[must_use]
pub fn encode_frame(payload: &[u8]) -> Vec<u8> {
    let header = format!("Content-Length: {}\r\n\r\n", payload.len());
    let mut out = Vec::with_capacity(header.len() + payload.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(payload);
    out
}

/// Writes a framed JSON-RPC payload to an async writer and flushes immediately without copying `payload`.
pub async fn write_frame<W: AsyncWrite + Unpin>(
    writer: &mut W,
    payload: &[u8],
) -> Result<(), LspError> {
    let mut header = [0u8; 48];
    let header_len = {
        let mut cursor = &mut header[..];
        std::io::Write::write_fmt(
            &mut cursor,
            format_args!("Content-Length: {}\r\n\r\n", payload.len()),
        )?;
        let remaining = cursor.len();
        48 - remaining
    };
    writer.write_all(&header[..header_len]).await?;
    writer.write_all(payload).await?;
    writer.flush().await?;
    Ok(())
}

/// Reads the next `Content-Length` framed JSON-RPC message from an async buffered reader.
///
/// Returns `Ok(None)` on clean EOF before any header bytes are read.
pub async fn read_frame<R: AsyncBufRead + Unpin>(
    reader: &mut R,
) -> Result<Option<Vec<u8>>, LspError> {
    let mut content_length: Option<usize> = None;
    let mut saw_any_header = false;
    let mut line = String::new();

    loop {
        line.clear();
        let bytes_read = reader.read_line(&mut line).await?;
        if bytes_read == 0 {
            if saw_any_header {
                return Err(LspError::Framing(
                    "unexpected EOF while reading LSP headers".to_owned(),
                ));
            }
            return Ok(None);
        }

        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if saw_any_header {
                break;
            }
            continue;
        }

        saw_any_header = true;
        if let Some((name, value)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                let parsed = value.trim().parse::<usize>().map_err(|err| {
                    LspError::Framing(format!("invalid Content-Length value '{value}': {err}"))
                })?;
                if parsed > MAX_LSP_FRAME_BYTES {
                    return Err(LspError::Framing(format!(
                        "Content-Length {parsed} exceeds maximum frame limit {MAX_LSP_FRAME_BYTES}"
                    )));
                }
                content_length = Some(parsed);
            }
        } else {
            return Err(LspError::Framing(format!(
                "malformed LSP header line: '{trimmed}'"
            )));
        }
    }

    let length = content_length.ok_or_else(|| {
        LspError::Framing("missing Content-Length header before message body".to_owned())
    })?;

    let mut body = vec![0u8; length];
    reader.read_exact(&mut body).await?;
    Ok(Some(body))
}
