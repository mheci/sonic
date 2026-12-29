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
    ChatCompletionResponse, ChatMessage, ChatRole, CompletionTimings, ContentPart, EmbeddingInput,
    EmbeddingObject, EmbeddingRequest, EmbeddingResponse, FinishReason, FunctionCall,
    FunctionCallDelta, FunctionDefinition, ImageUrl, InputAudio, MessageContent, ModelListResponse,
    ModelObject, NamedFunctionChoice, SseDataLine, SseDataLineRef, TextCompletionChoice,
    TextCompletionRequest, TextCompletionResponse, ToolCall, ToolCallDelta, ToolChoice,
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
                is_eos: false,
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
            stop: Some(vec!["\ndef ".to_owned(), "\nclass ".to_owned()]),
            seed: Some(42),
            kv_prefix_slot: Some("agent-main".to_owned()),
            enable_thinking: Some(false),
            ..ChatCompletionRequest::default()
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
            is_eos: false,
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

    #[tokio::test]
    async fn muse_glimmer_wave11_sse_timings_vision_stop_and_telemetry_roundtrip() {
        use futures::StreamExt;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        // 1. Verify single-string and array `stop` deserialization + repetition_penalty alias
        let req_single_stop: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "Muse-Glimmer-1.5-30B",
            "messages": [{"role": "user", "content": "def add(a, b):"}],
            "stop": "\ndef ",
            "repetition_penalty": 1.05,
            "max_completion_tokens": 512,
            "enable_thinking": false
        }))
        .expect("deserialize single-string stop");
        assert_eq!(req_single_stop.stop, Some(vec!["\ndef ".to_owned()]));
        assert_eq!(req_single_stop.repeat_penalty, Some(1.05));
        assert_eq!(req_single_stop.max_completion_tokens, Some(512));

        // 2. Verify ModelArch::MuseGlimmer, KVCacheDType::Q4_0, DType IQ/TQ/Q2_0, LoadModelRequest LoRA+EAGLE
        let load_req = LoadModelRequest {
            model_path: "Muse-Glimmer-1.5-30B-muse-vq8.sonic".to_owned(),
            lora_path: Some("Muse-Glimmer-LoRA.gguf".to_owned()),
            lora_scale: Some(1.0),
            mmproj_path: Some("mmproj-Muse-Glimmer-Q8_0.gguf".to_owned()),
            eagle_path: Some("muse_eagle_v6.bin".to_owned()),
            tier_mode: MemoryTierMode::GpuRam,
            kv_dtype: KVCacheDType::Q4_0,
            context_length: 32_768,
            ..LoadModelRequest::default()
        };
        let load_val = serde_json::to_value(&load_req).expect("serialize load_req");
        assert_eq!(load_val["max_context"], 32_768);
        assert_eq!(load_val["lora_path"], "Muse-Glimmer-LoRA.gguf");
        assert_eq!(load_val["eagle_path"], "muse_eagle_v6.bin");
        assert_eq!(KVCacheDType::Q4_0.as_cli_str(), "q4");
        assert_eq!(
            serde_json::from_str::<ModelArch>("\"muse-glimmer\"").expect("muse arch"),
            ModelArch::MuseGlimmer
        );
        assert_eq!(
            serde_json::from_str::<DType>("\"IQ1_S\"").expect("iq1_s"),
            DType::Iq1S
        );
        assert_eq!(
            serde_json::from_str::<DType>("\"Q2_0\"").expect("q2_0"),
            DType::Q2_0
        );

        // 3. Spin up an ephemeral loopback mock mirroring Wave-11 `engine/src/server_http.cpp`
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let srv = tokio::spawn(async move {
            for _ in 0..4 {
                let (mut sock, _) = listener.accept().await.expect("accept");
                let mut buf = vec![0u8; 16_384];
                let n = sock.read(&mut buf).await.expect("read");
                let raw = String::from_utf8_lossy(&buf[..n]);
                let first_line = raw.lines().next().unwrap_or("");
                if first_line.starts_with("GET /sonic/v1/telemetry") {
                    let body = json!({
                        "vram_used_bytes": 6_563_000_000u64,
                        "vram_total_bytes": 8_585_740_288u64,
                        "decode_tok_per_sec": 84.2,
                        "mtp_acceptance_rate": 0.78,
                        "mtp_speedup": 3.45,
                        "model_loaded": true,
                        "mmproj_loaded": true,
                        "mtp_loaded": false,
                        "eagle_loaded": true
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write");
                } else if first_line.starts_with("POST /v1/chat/completions") {
                    let body_str = raw.split("\r\n\r\n").nth(1).unwrap_or("");
                    let req_json: serde_json::Value =
                        serde_json::from_str(body_str).unwrap_or_default();
                    let is_stream = req_json
                        .get("stream")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    if is_stream {
                        let sse = concat!(
                            "data: {\"id\":\"chatcmpl-sonic-1\",\"object\":\"chat.completion.chunk\",\"created\":1767000000,\"model\":\"Muse-Glimmer-1.5-30B\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"    return a + b\"},\"finish_reason\":null}]}\n\n",
                            "data: {\"id\":\"chatcmpl-sonic-1\",\"object\":\"chat.completion.chunk\",\"created\":1767000000,\"model\":\"Muse-Glimmer-1.5-30B\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":8,\"total_tokens\":72},\"timings\":{\"prompt_n\":64,\"prompt_cached_n\":0,\"prompt_ms\":42.5,\"prompt_per_second\":1505.8,\"predicted_n\":8,\"predicted_ms\":95.0,\"predicted_per_second\":84.21,\"vision_encode_ms\":612.4,\"audio_encode_ms\":0.0,\"eagle_acceptance_rate\":0.79,\"eagle_tau\":3.42}}\n\n",
                            "data: [DONE]\n\n"
                        );
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                            sse.len()
                        );
                        sock.write_all(resp.as_bytes()).await.expect("write sse");
                    } else {
                        let body = json!({
                            "id": "chatcmpl-sonic-2",
                            "object": "chat.completion",
                            "created": 1767000001,
                            "model": "Muse-Glimmer-1.5-30B",
                            "choices": [{
                                "index": 0,
                                "message": {"role": "assistant", "content": "blue square"},
                                "finish_reason": "stop"
                            }],
                            "usage": {"prompt_tokens": 300, "completion_tokens": 2, "total_tokens": 302},
                            "timings": {
                                "prompt_n": 300,
                                "prompt_cached_n": 0,
                                "prompt_ms": 110.0,
                                "prompt_per_second": 2727.2,
                                "predicted_n": 2,
                                "predicted_ms": 24.0,
                                "predicted_per_second": 83.33,
                                "vision_encode_ms": 598.0,
                                "audio_encode_ms": 0.0,
                                "eagle_acceptance_rate": 0.76,
                                "eagle_tau": 3.31
                            }
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        sock.write_all(resp.as_bytes()).await.expect("write json");
                    }
                } else if first_line.starts_with("POST /v1/completions") {
                    let body = json!({
                        "id": "cmpl-sonic-1",
                        "object": "text_completion",
                        "created": 1767000002,
                        "model": "Muse-Glimmer-1.5-30B",
                        "choices": [{"index": 0, "text": "    return a + b\n", "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
                        "timings": {"predicted_per_second": 85.0, "eagle_tau": 3.5}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    sock.write_all(resp.as_bytes()).await.expect("write cmpl");
                }
            }
        });

        let client = EngineClient::new(EngineClientConfig {
            base_url: format!("http://{addr}"),
            prefer_ipc: false,
            ..EngineClientConfig::default()
        })
        .expect("client");

        let telem = client.telemetry().await.expect("telemetry");
        assert!(telem.eagle_loaded);
        assert!(telem.mmproj_loaded);
        assert!((telem.decode_tok_per_sec - 84.2).abs() < 1e-4);

        let stream_req = ChatCompletionRequest {
            model: "Muse-Glimmer-1.5-30B".to_owned(),
            messages: vec![ChatMessage::user(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "Complete def add(a, b):".to_owned(),
                },
                ContentPart::from_image_bytes("image/png", &[0x89, b'P', b'N', b'G']),
            ]))],
            stop: Some(vec!["\ndef ".to_owned(), "\nclass ".to_owned()]),
            max_tokens: Some(128),
            enable_thinking: Some(false),
            ..ChatCompletionRequest::default()
        };
        let mut stream = client
            .chat_completions_stream(&stream_req)
            .await
            .expect("stream");
        let mut text = String::new();
        let mut final_usage = None;
        let mut final_timings = None;
        while let Some(chunk) = stream.next().await {
            let c = chunk.expect("chunk ok");
            if let Some(ch) = c.choices.first()
                && let Some(ref delta) = ch.delta.content
            {
                text.push_str(delta);
            }
            if c.usage.is_some() {
                final_usage = c.usage;
            }
            if c.timings.is_some() {
                final_timings = c.timings;
            }
        }
        assert_eq!(text, "    return a + b");
        assert_eq!(final_usage.expect("usage").completion_tokens, 8);
        let tm = final_timings.expect("timings");
        assert!((tm.predicted_per_second - 84.21).abs() < 1e-3);
        assert!((tm.eagle_tau - 3.42).abs() < 1e-3);
        assert!((tm.vision_encode_ms - 612.4).abs() < 1e-3);

        let non_stream = client
            .chat_completions(&stream_req)
            .await
            .expect("non-stream");
        assert_eq!(
            non_stream.timings.expect("non-stream timings").eagle_tau,
            3.31
        );

        let raw_cmpl = client
            .completions(&TextCompletionRequest {
                model: "Muse-Glimmer-1.5-30B".to_owned(),
                prompt: "def add(a, b):\n".to_owned(),
                stop: Some(vec!["\ndef ".to_owned()]),
                ..TextCompletionRequest::default()
            })
            .await
            .expect("completions");
        assert_eq!(raw_cmpl.choices[0].text, "    return a + b\n");
        assert_eq!(raw_cmpl.timings.expect("cmpl timings").eagle_tau, 3.5);

        srv.await.expect("server join");
    }
}
