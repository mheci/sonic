use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::error::ProtocolError;
use crate::telemetry::{BenchmarkResult, KVCacheDType, MemoryTierMode, TelemetrySnapshot};

/// Magic header constant matching `sonic::ipc::IPC_MAGIC` (`"SONC"`).
pub const IPC_MAGIC: u32 = 0x534F_4E43;

/// Protocol version matching `sonic::ipc::IPC_VERSION`.
pub const IPC_VERSION: u16 = 1;

/// Fixed binary header length in bytes (`static_assert(sizeof(FrameHeader) == 24)`).
pub const FRAME_HEADER_LEN: usize = 24;

/// Maximum permitted frame payload size (64 MiB).
pub const MAX_FRAME_PAYLOAD_LEN: usize = 64 * 1024 * 1024;

/// Default Windows Named Pipe path for `sonic-server`.
pub const DEFAULT_WINDOWS_PIPE: &str = r"\\.\pipe\sonic-ipc";

/// Default Linux/Unix domain socket path for `sonic-server`.
pub const DEFAULT_UNIX_SOCKET: &str = "/tmp/sonic-ipc.sock";

/// Returns the platform-default IPC endpoint path.
#[must_use]
pub fn default_ipc_endpoint() -> &'static str {
    #[cfg(windows)]
    {
        DEFAULT_WINDOWS_PIPE
    }
    #[cfg(not(windows))]
    {
        DEFAULT_UNIX_SOCKET
    }
}

/// Binary IPC frame types matching `sonic::ipc::FrameType` in `engine/include/sonic/ipc.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u16)]
pub enum FrameType {
    Ping = 1,
    Pong = 2,
    LoadModelReq = 10,
    LoadModelResp = 11,
    UnloadModelReq = 12,
    GenerateReq = 20,
    TokenDelta = 21,
    GenerateDone = 22,
    CancelReq = 23,
    TelemetrySub = 30,
    TelemetryFrame = 31,
    KvControlReq = 40,
    KvControlResp = 41,
    BenchReq = 50,
    BenchProgress = 51,
    BenchDone = 52,
    ErrorFrame = 255,
}

impl FrameType {
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

impl TryFrom<u16> for FrameType {
    type Error = ProtocolError;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            1 => Ok(Self::Ping),
            2 => Ok(Self::Pong),
            10 => Ok(Self::LoadModelReq),
            11 => Ok(Self::LoadModelResp),
            12 => Ok(Self::UnloadModelReq),
            20 => Ok(Self::GenerateReq),
            21 => Ok(Self::TokenDelta),
            22 => Ok(Self::GenerateDone),
            23 => Ok(Self::CancelReq),
            30 => Ok(Self::TelemetrySub),
            31 => Ok(Self::TelemetryFrame),
            40 => Ok(Self::KvControlReq),
            41 => Ok(Self::KvControlResp),
            50 => Ok(Self::BenchReq),
            51 => Ok(Self::BenchProgress),
            52 => Ok(Self::BenchDone),
            255 => Ok(Self::ErrorFrame),
            other => Err(ProtocolError::UnknownFrameType(other)),
        }
    }
}

/// 24-byte packed little-endian frame header matching `sonic::ipc::FrameHeader`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub magic: u32,
    pub version: u16,
    pub frame_type: FrameType,
    pub request_id: u64,
    pub payload_len: u32,
    pub flags: u32,
}

impl FrameHeader {
    #[must_use]
    pub const fn new(frame_type: FrameType, request_id: u64, payload_len: u32, flags: u32) -> Self {
        Self {
            magic: IPC_MAGIC,
            version: IPC_VERSION,
            frame_type,
            request_id,
            payload_len,
            flags,
        }
    }

    /// Serializes this header into its exact 24-byte little-endian wire layout.
    #[must_use]
    pub fn encode(&self) -> [u8; FRAME_HEADER_LEN] {
        let mut buf = [0u8; FRAME_HEADER_LEN];
        buf[0..4].copy_from_slice(&self.magic.to_le_bytes());
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.frame_type.as_u16().to_le_bytes());
        buf[8..16].copy_from_slice(&self.request_id.to_le_bytes());
        buf[16..20].copy_from_slice(&self.payload_len.to_le_bytes());
        buf[20..24].copy_from_slice(&self.flags.to_le_bytes());
        buf
    }

    /// Decodes a 24-byte header slice and validates magic, version, and frame type.
    pub fn decode(bytes: &[u8]) -> Result<Self, ProtocolError> {
        if bytes.len() < FRAME_HEADER_LEN {
            return Err(ProtocolError::TruncatedHeader {
                expected: FRAME_HEADER_LEN,
                actual: bytes.len(),
            });
        }

        let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic != IPC_MAGIC {
            return Err(ProtocolError::InvalidMagic {
                expected: IPC_MAGIC,
                actual: magic,
            });
        }

        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != IPC_VERSION {
            return Err(ProtocolError::UnsupportedVersion(version));
        }

        let raw_type = u16::from_le_bytes([bytes[6], bytes[7]]);
        let frame_type = FrameType::try_from(raw_type)?;
        let request_id = u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let payload_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let flags = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);

        if (payload_len as usize) > MAX_FRAME_PAYLOAD_LEN {
            return Err(ProtocolError::PayloadTooLarge {
                actual: payload_len as usize,
                max: MAX_FRAME_PAYLOAD_LEN,
            });
        }

        Ok(Self {
            magic,
            version,
            frame_type,
            request_id,
            payload_len,
            flags,
        })
    }
}

/// Complete binary IPC frame (24-byte header + raw payload bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IpcFrame {
    pub header: FrameHeader,
    pub payload: Vec<u8>,
}

impl IpcFrame {
    pub fn new(
        frame_type: FrameType,
        request_id: u64,
        flags: u32,
        payload: Vec<u8>,
    ) -> Result<Self, ProtocolError> {
        if payload.len() > MAX_FRAME_PAYLOAD_LEN {
            return Err(ProtocolError::PayloadTooLarge {
                actual: payload.len(),
                max: MAX_FRAME_PAYLOAD_LEN,
            });
        }
        let payload_len =
            u32::try_from(payload.len()).map_err(|_| ProtocolError::PayloadTooLarge {
                actual: payload.len(),
                max: MAX_FRAME_PAYLOAD_LEN,
            })?;
        Ok(Self {
            header: FrameHeader::new(frame_type, request_id, payload_len, flags),
            payload,
        })
    }

    pub fn json<T: Serialize>(
        frame_type: FrameType,
        request_id: u64,
        value: &T,
    ) -> Result<Self, ProtocolError> {
        let payload = serde_json::to_vec(value)?;
        Self::new(frame_type, request_id, 0, payload)
    }

    /// Serializes this complete binary frame (24-byte header + payload) into `out` without extra allocation.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.reserve(FRAME_HEADER_LEN + self.payload.len());
        out.extend_from_slice(&self.header.encode());
        out.extend_from_slice(&self.payload);
    }

    /// Serializes `value` directly into `out[24..]` and writes the 24-byte `FrameHeader` in place,
    /// avoiding any intermediate `Vec<u8>` allocation.
    pub fn encode_json_into<T: Serialize>(
        frame_type: FrameType,
        request_id: u64,
        flags: u32,
        value: &T,
        out: &mut Vec<u8>,
    ) -> Result<(), ProtocolError> {
        out.clear();
        out.extend_from_slice(&[0u8; FRAME_HEADER_LEN]);
        serde_json::to_writer(&mut *out, value)?;
        let payload_len = out.len() - FRAME_HEADER_LEN;
        if payload_len > MAX_FRAME_PAYLOAD_LEN {
            out.clear();
            return Err(ProtocolError::PayloadTooLarge {
                actual: payload_len,
                max: MAX_FRAME_PAYLOAD_LEN,
            });
        }
        let len_u32 = u32::try_from(payload_len).map_err(|_| ProtocolError::PayloadTooLarge {
            actual: payload_len,
            max: MAX_FRAME_PAYLOAD_LEN,
        })?;
        let header = FrameHeader::new(frame_type, request_id, len_u32, flags).encode();
        out[..FRAME_HEADER_LEN].copy_from_slice(&header);
        Ok(())
    }

    pub fn empty(frame_type: FrameType, request_id: u64) -> Self {
        Self {
            header: FrameHeader::new(frame_type, request_id, 0, 0),
            payload: Vec::new(),
        }
    }

    pub fn decode_json<T: DeserializeOwned>(&self) -> Result<T, ProtocolError> {
        Ok(serde_json::from_slice(&self.payload)?)
    }

    #[must_use]
    pub fn encode_to_vec(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FRAME_HEADER_LEN + self.payload.len());
        out.extend_from_slice(&self.header.encode());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn decode_from_slice(bytes: &[u8]) -> Result<(Self, usize), ProtocolError> {
        let header = FrameHeader::decode(bytes)?;
        let payload_len = header.payload_len as usize;
        let total_len = FRAME_HEADER_LEN + payload_len;
        if bytes.len() < total_len {
            return Err(ProtocolError::TruncatedPayload {
                expected: payload_len,
                actual: bytes.len().saturating_sub(FRAME_HEADER_LEN),
            });
        }
        let payload = bytes[FRAME_HEADER_LEN..total_len].to_vec();
        Ok((Self { header, payload }, total_len))
    }

    pub async fn write_to<W: AsyncWrite + Unpin>(
        &self,
        writer: &mut W,
    ) -> Result<(), ProtocolError> {
        const STACK_COALESCE_CAP: usize = 4096;
        let header_bytes = self.header.encode();
        if self.payload.is_empty() {
            writer.write_all(&header_bytes).await?;
        } else if FRAME_HEADER_LEN + self.payload.len() <= STACK_COALESCE_CAP {
            let mut stack_buf = [0u8; STACK_COALESCE_CAP];
            let total = FRAME_HEADER_LEN + self.payload.len();
            stack_buf[..FRAME_HEADER_LEN].copy_from_slice(&header_bytes);
            stack_buf[FRAME_HEADER_LEN..total].copy_from_slice(&self.payload);
            writer.write_all(&stack_buf[..total]).await?;
        } else {
            writer.write_all(&header_bytes).await?;
            writer.write_all(&self.payload).await?;
        }
        writer.flush().await?;
        Ok(())
    }

    pub async fn read_from<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Self, ProtocolError> {
        let mut header_bytes = [0u8; FRAME_HEADER_LEN];
        reader.read_exact(&mut header_bytes).await?;
        let header = FrameHeader::decode(&header_bytes)?;
        let mut payload = vec![0u8; header.payload_len as usize];
        if !payload.is_empty() {
            reader.read_exact(&mut payload).await?;
        }
        Ok(Self { header, payload })
    }
}

/// Typed payload for `FrameType::LoadModelReq` and `POST /sonic/v1/model/load`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadModelRequest {
    pub model_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eagle_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_discover_companions: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lm_head_q4: Option<bool>,
    pub tier_mode: MemoryTierMode,
    pub kv_dtype: KVCacheDType,
    #[serde(rename = "max_context", alias = "context_length")]
    pub context_length: u32,
    #[serde(default)]
    pub enable_cuda_graphs: bool,
}

impl Default for LoadModelRequest {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            lora_path: None,
            lora_scale: None,
            mmproj_path: None,
            mtp_path: None,
            eagle_path: None,
            auto_discover_companions: None,
            lm_head_q4: None,
            tier_mode: MemoryTierMode::Auto,
            kv_dtype: KVCacheDType::F16,
            context_length: 4096,
            enable_cuda_graphs: true,
        }
    }
}

/// Typed payload for `FrameType::LoadModelResp` and `POST /sonic/v1/model/load`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct LoadModelResponse {
    pub ok: bool,
    pub model_id: String,
    pub vram_allocated_bytes: u64,
    pub ram_allocated_bytes: u64,
    pub message: Option<String>,
}

/// Typed payload for `FrameType::GenerateReq`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub image_paths: Vec<String>,
    pub audio_paths: Vec<String>,
    pub prefix_slot: Option<String>,
}

/// Typed payload for `FrameType::TokenDelta`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenDelta {
    pub token_id: u32,
    pub text: String,
    #[serde(default)]
    pub is_eos: bool,
    #[serde(default)]
    pub is_mtp_accepted: bool,
    #[serde(default)]
    pub logprob: Option<f32>,
}

/// Typed payload for `FrameType::GenerateDone`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerateDone {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub finish_reason: String,
}

/// Typed payload for `FrameType::CancelReq`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CancelRequest {
    pub target_request_id: u64,
}

/// Typed payload for `FrameType::KvControlReq`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum KvControlRequest {
    Stats,
    Save {
        slot_id: String,
        path: Option<String>,
    },
    Load {
        slot_id: String,
        path: Option<String>,
    },
    Clear {
        slot_id: Option<String>,
    },
}

/// Typed payload for `FrameType::KvControlResp`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KvControlResponse {
    pub ok: bool,
    pub message: Option<String>,
    pub payload: serde_json::Value,
}

/// Typed payload for `FrameType::BenchReq`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchRequest {
    pub prompt_lengths: Vec<u32>,
    pub gen_lengths: Vec<u32>,
    pub tier_mode: MemoryTierMode,
    pub kv_dtype: KVCacheDType,
    pub enable_mtp: bool,
}

/// Typed payload for `FrameType::BenchProgress`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchProgress {
    pub current_case: String,
    pub completed: u32,
    pub total: u32,
    pub percent: f32,
}

/// Typed payload for `FrameType::ErrorFrame`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorPayload {
    #[serde(default)]
    pub code: i32,
    #[serde(alias = "error")]
    pub message: String,
}

/// Typed wrapper around decoded telemetry or benchmark IPC frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum IpcEvent {
    Telemetry(Box<TelemetrySnapshot>),
    Token(TokenDelta),
    Done(GenerateDone),
    BenchProgress(BenchProgress),
    BenchDone(Box<BenchmarkResult>),
    Error(ErrorPayload),
}

#[cfg(windows)]
type PlatformStream = tokio::net::windows::named_pipe::NamedPipeClient;

#[cfg(unix)]
type PlatformStream = tokio::net::UnixStream;

/// Async binary IPC client talking to `sonic-server` over Windows Named Pipe or Unix socket.
pub struct IpcClient {
    stream: PlatformStream,
    next_request_id: u64,
    write_buf: Vec<u8>,
}

impl IpcClient {
    /// Connects to a `sonic-server` binary IPC endpoint.
    #[cfg(windows)]
    pub async fn connect(endpoint: impl AsRef<str>) -> Result<Self, ProtocolError> {
        let client =
            tokio::net::windows::named_pipe::ClientOptions::new().open(endpoint.as_ref())?;
        Ok(Self {
            stream: client,
            next_request_id: 1,
            write_buf: Vec::with_capacity(4096),
        })
    }

    /// Connects to a `sonic-server` binary IPC Unix domain socket.
    #[cfg(unix)]
    pub async fn connect(endpoint: impl AsRef<str>) -> Result<Self, ProtocolError> {
        let stream = tokio::net::UnixStream::connect(endpoint.as_ref()).await?;
        Ok(Self {
            stream,
            next_request_id: 1,
            write_buf: Vec::with_capacity(4096),
        })
    }

    /// Allocates a monotonically increasing request ID.
    pub fn alloc_request_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        id
    }

    /// Sends a single binary IPC frame in one coalesced write syscall.
    pub async fn send_frame(&mut self, frame: &IpcFrame) -> Result<(), ProtocolError> {
        frame.encode_into(&mut self.write_buf);
        self.stream.write_all(&self.write_buf).await?;
        self.stream.flush().await?;
        Ok(())
    }

    /// Reads the next binary IPC frame from the transport.
    pub async fn recv_frame(&mut self) -> Result<IpcFrame, ProtocolError> {
        IpcFrame::read_from(&mut self.stream).await
    }

    /// Sends a request frame and waits for the matching response frame, mapping `ErrorFrame`.
    pub async fn request_response(
        &mut self,
        req_type: FrameType,
        expected_resp: FrameType,
        payload: Vec<u8>,
    ) -> Result<IpcFrame, ProtocolError> {
        let req_id = self.alloc_request_id();
        let req = IpcFrame::new(req_type, req_id, 0, payload)?;
        self.send_frame(&req).await?;
        let resp = self.recv_frame().await?;
        if resp.header.frame_type == FrameType::ErrorFrame {
            let err: ErrorPayload = resp.decode_json().unwrap_or(ErrorPayload {
                code: -1,
                message: String::from_utf8_lossy(&resp.payload).into_owned(),
            });
            return Err(ProtocolError::RemoteError {
                code: err.code,
                message: err.message,
            });
        }
        if resp.header.frame_type != expected_resp {
            return Err(ProtocolError::UnexpectedFrame {
                expected: format!("{expected_resp:?}"),
                actual: format!("{:?}", resp.header.frame_type),
            });
        }
        Ok(resp)
    }

    /// Sends a `Ping` frame and verifies a `Pong` response.
    pub async fn ping(&mut self) -> Result<(), ProtocolError> {
        let _ = self
            .request_response(FrameType::Ping, FrameType::Pong, Vec::new())
            .await?;
        Ok(())
    }

    /// Subscribes to live 60 Hz telemetry frames and returns the first snapshot.
    pub async fn request_telemetry_snapshot(&mut self) -> Result<TelemetrySnapshot, ProtocolError> {
        let resp = self
            .request_response(
                FrameType::TelemetrySub,
                FrameType::TelemetryFrame,
                Vec::new(),
            )
            .await?;
        resp.decode_json()
    }
}
