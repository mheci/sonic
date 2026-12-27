//! Shared protocol types for Sonic IPC, OpenAI/Anthropic HTTP APIs, telemetry, and UI control.

pub mod anthropic;
pub mod client;
pub mod error;
pub mod ipc;
pub mod openai;
pub mod telemetry;
pub mod ui;

pub use anthropic::{
    AnthropicContent, AnthropicContentBlock, AnthropicMessage, AnthropicRole, AnthropicStreamError,
    AnthropicStreamEvent, AnthropicTool, AnthropicToolChoice, AnthropicUsage,
    ContentBlockDeltaPayload, ImageSource, MessageDeltaPayload, MessagesRequest, MessagesResponse,
    StopReason,
};
pub use client::{
    ChatChunkStream, DEFAULT_SERVER_BASE_URL, EngineClient, EngineClientConfig, ServerProcess,
};
pub use error::ProtocolError;
pub use ipc::{
    BenchProgress, BenchRequest, CancelRequest, DEFAULT_UNIX_SOCKET, DEFAULT_WINDOWS_PIPE,
    ErrorPayload, FRAME_HEADER_LEN, FrameHeader, FrameType, GenerateDone, GenerateRequest,
    IPC_MAGIC, IPC_VERSION, IpcClient, IpcEvent, IpcFrame, KvControlRequest, KvControlResponse,
    LoadModelRequest, LoadModelResponse, MAX_FRAME_PAYLOAD_LEN, TokenDelta, default_ipc_endpoint,
};
pub use openai::{
    ChatChoice, ChatChunkChoice, ChatChunkDelta, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatMessage, ChatRole, ContentPart, EmbeddingInput, EmbeddingObject,
    EmbeddingRequest, EmbeddingResponse, FinishReason, FunctionCall, FunctionCallDelta,
    FunctionDefinition, ImageUrl, InputAudio, MessageContent, ModelListResponse, ModelObject,
    NamedFunctionChoice, SseDataLine, SseDataLineRef, ToolCall, ToolCallDelta, ToolChoice,
    ToolDefinition, Usage, parse_sse_data_line, parse_sse_data_line_ref,
};
pub use telemetry::{
    BenchmarkCaseResult, BenchmarkResult, DType, KVCacheDType, KvPersistRequest, KvPersistResponse,
    KvStats, MemoryTierMode, ModelArch, ServerHealth, TelemetrySnapshot,
};
pub use ui::{UiCommand, UiCommandResult, UiDockArea, UiEvent, UiNotificationLevel};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn ipc_frame_header_roundtrip_and_layout() {
        let header = FrameHeader::new(FrameType::TelemetryFrame, 0x0102_0304_0506_0708, 42, 7);
        let bytes = header.encode();
        assert_eq!(bytes.len(), FRAME_HEADER_LEN);
        assert_eq!(&bytes[0..4], &IPC_MAGIC.to_le_bytes());
        assert_eq!(&bytes[4..6], &IPC_VERSION.to_le_bytes());
        assert_eq!(&bytes[6..8], &(31u16).to_le_bytes());
        let decoded = FrameHeader::decode(&bytes).expect("valid header must decode");
        assert_eq!(decoded, header);
    }

    #[test]
    fn ipc_frame_all_variants_roundtrip() {
        let all = [
            FrameType::Ping,
            FrameType::Pong,
            FrameType::LoadModelReq,
            FrameType::LoadModelResp,
            FrameType::UnloadModelReq,
            FrameType::GenerateReq,
            FrameType::TokenDelta,
            FrameType::GenerateDone,
            FrameType::CancelReq,
            FrameType::TelemetrySub,
            FrameType::TelemetryFrame,
            FrameType::KvControlReq,
            FrameType::KvControlResp,
            FrameType::BenchReq,
            FrameType::BenchProgress,
            FrameType::BenchDone,
            FrameType::ErrorFrame,
        ];
        for variant in all {
            let parsed = FrameType::try_from(variant.as_u16()).expect("variant must parse");
            assert_eq!(parsed, variant);
        }
        assert!(FrameType::try_from(999).is_err());
    }

    #[test]
    fn ipc_frame_json_encode_decode() {
        let snap = TelemetrySnapshot {
            vram_used_bytes: 4_000_000_000,
            vram_total_bytes: 8_000_000_000,
            decode_tok_per_sec: 142.5,
            tier_mode: MemoryTierMode::GpuRamNvme,
            kv_dtype: KVCacheDType::Fp8E4m3,
            model_loaded: true,
            ..TelemetrySnapshot::default()
        };
        assert!((snap.vram_utilization_pct() - 50.0).abs() < 1e-6);

        let frame = IpcFrame::json(FrameType::TelemetryFrame, 99, &snap).expect("frame json");
        let wire = frame.encode_to_vec();
        let (decoded, consumed) = IpcFrame::decode_from_slice(&wire).expect("decode slice");
        assert_eq!(consumed, wire.len());
        assert_eq!(decoded.header.request_id, 99);
        let decoded_snap: TelemetrySnapshot = decoded.decode_json().expect("decode snapshot");
        assert_eq!(decoded_snap, snap);
    }

    #[tokio::test]
    async fn ipc_frame_async_duplex_roundtrip() {
        let (mut client, mut server) = tokio::io::duplex(4096);
        let req = IpcFrame::json(
            FrameType::TokenDelta,
            7,
            &TokenDelta {
                token_id: 123,
                text: "hello".to_owned(),
                is_mtp_accepted: true,
                logprob: Some(-0.15),
            },
        )
        .expect("json frame");

        req.write_to(&mut client).await.expect("write");
        let received = IpcFrame::read_from(&mut server).await.expect("read");
        assert_eq!(received.header.frame_type, FrameType::TokenDelta);
        let delta: TokenDelta = received.decode_json().expect("decode delta");
        assert_eq!(delta.text, "hello");
        assert!(delta.is_mtp_accepted);
    }

    #[test]
    fn openai_multimodal_and_sse_roundtrip() {
        let req = ChatCompletionRequest {
            model: "gemma-4-e4b".to_owned(),
            messages: vec![ChatMessage {
                role: ChatRole::User,
                content: Some(MessageContent::Parts(vec![
                    ContentPart::Text {
                        text: "Describe this image and audio".to_owned(),
                    },
                    ContentPart::ImageUrl {
                        image_url: ImageUrl {
                            url: "data:image/png;base64,AAAA".to_owned(),
                            detail: Some("high".to_owned()),
                        },
                    },
                    ContentPart::InputAudio {
                        input_audio: InputAudio {
                            data: "UklGRg==".to_owned(),
                            format: "wav".to_owned(),
                            path: None,
                        },
                    },
                ])),
                name: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            tools: Some(vec![ToolDefinition::function(
                "fs.read_file",
                "Read a file",
                json!({"type": "object", "properties": {"path": {"type": "string"}}}),
            )]),
            tool_choice: Some(ToolChoice::Mode("auto".to_owned())),
            temperature: Some(0.2),
            top_p: Some(0.95),
            max_tokens: Some(512),
            stream: Some(true),
            stop: None,
            seed: Some(42),
            kv_prefix_slot: Some("agent-main".to_owned()),
            enable_thinking: Some(false),
        };

        let raw = serde_json::to_string(&req).expect("serialize openai req");
        let parsed: ChatCompletionRequest =
            serde_json::from_str(&raw).expect("deserialize openai req");
        assert_eq!(parsed, req);

        assert_eq!(parse_sse_data_line("data: [DONE]\r\n"), SseDataLine::Done);
        assert_eq!(
            parse_sse_data_line("data: {\"ok\":true}"),
            SseDataLine::Data("{\"ok\":true}".to_owned())
        );
        assert_eq!(parse_sse_data_line(": keepalive"), SseDataLine::Ignore);
    }

    #[test]
    fn anthropic_messages_and_ui_protocol_roundtrip() {
        let req = MessagesRequest {
            model: "gemma-4-e4b".to_owned(),
            max_tokens: 256,
            messages: vec![AnthropicMessage {
                role: AnthropicRole::User,
                content: AnthropicContent::Blocks(vec![
                    AnthropicContentBlock::Text {
                        text: "Inspect layout".to_owned(),
                    },
                    AnthropicContentBlock::Image {
                        source: ImageSource::Base64 {
                            media_type: "image/png".to_owned(),
                            data: "AAAA".to_owned(),
                        },
                    },
                ]),
            }],
            system: Some("You are Sonic.".to_owned()),
            tools: Some(vec![AnthropicTool {
                name: "ui.set_theme".to_owned(),
                description: Some("Switch theme".to_owned()),
                input_schema: json!({"type": "object"}),
            }]),
            tool_choice: Some(AnthropicToolChoice::Auto),
            temperature: Some(0.0),
            top_p: None,
            top_k: None,
            stop_sequences: None,
            stream: Some(true),
        };
        let raw = serde_json::to_string(&req).expect("serialize anthropic req");
        let back: MessagesRequest = serde_json::from_str(&raw).expect("deserialize anthropic req");
        assert_eq!(back, req);

        let cmd = UiCommand::RegisterPanel {
            panel_id: "vram-monitor".to_owned(),
            title: "VRAM".to_owned(),
            dock: UiDockArea::Right,
            spec: json!({"type": "card", "title": "VRAM"}),
        };
        let cmd_json = serde_json::to_string(&cmd).expect("serialize ui cmd");
        let cmd_back: UiCommand = serde_json::from_str(&cmd_json).expect("deserialize ui cmd");
        assert_eq!(cmd_back, cmd);
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn ipc_client_windows_named_pipe_roundtrip() {
        let pipe_name = format!(r"\\.\pipe\sonic-ipc-test-{}", std::process::id());
        let mut server = tokio::net::windows::named_pipe::ServerOptions::new()
            .first_pipe_instance(true)
            .create(&pipe_name)
            .expect("create named pipe server");

        let server_task = tokio::spawn(async move {
            server.connect().await.expect("accept pipe client");
            let ping = IpcFrame::read_from(&mut server).await.expect("read ping");
            assert_eq!(ping.header.frame_type, FrameType::Ping);
            let pong = IpcFrame::empty(FrameType::Pong, ping.header.request_id);
            pong.write_to(&mut server).await.expect("write pong");
        });

        let mut client = IpcClient::connect(&pipe_name).await.expect("connect pipe");
        client.ping().await.expect("ping-pong over named pipe");
        server_task.await.expect("server join");
    }

    #[test]
    fn ipc_and_sse_zero_alloc_hot_path_microbenchmark() {
        let delta = TokenDelta {
            token_id: 4242,
            text: "fn kernel_flash_decoding()".to_owned(),
            is_mtp_accepted: true,
            logprob: Some(-0.03125),
        };
        let mut wire_buf = Vec::with_capacity(256);
        let sse_line = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":1700000000,\"model\":\"gemma-4-e4b\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tok\"},\"finish_reason\":null}]}\r\n";

        let started = std::time::Instant::now();
        for req_id in 1..=10_000u64 {
            IpcFrame::encode_json_into(FrameType::TokenDelta, req_id, 0, &delta, &mut wire_buf)
                .expect("encode_json_into");
            let header = FrameHeader::decode(&wire_buf).expect("decode header");
            assert_eq!(header.request_id, req_id);
            let parsed_delta: TokenDelta =
                serde_json::from_slice(&wire_buf[FRAME_HEADER_LEN..]).expect("decode payload");
            assert_eq!(parsed_delta.token_id, 4242);

            match parse_sse_data_line_ref(sse_line) {
                SseDataLineRef::Data(json_slice) => {
                    assert_eq!(json_slice.as_ptr(), sse_line[6..].as_ptr());
                }
                other => panic!("unexpected SSE parse result: {other:?}"),
            }
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "10k IPC+SSE hot-path iterations took {elapsed:?}"
        );
    }
}
