//! Managed built-in Language Server Protocol (LSP) engine for Sonic.
//!
//! Provides a catalog of 20 built-in language servers, system binary detection, `.sonic/lsp.toml`
//! project overrides, workspace root detection, real `Content-Length` framed JSON-RPC 2.0 transport,
//! crash-supervised lazy startup with exponential backoff, latency/memory telemetry, and a
//! lightweight fallback symbol/outline parser covering 55+ file extensions.

pub mod catalog;
pub mod client;
pub mod config;
pub mod detect;
pub mod error;
pub mod fallback;
pub mod manager;
pub mod protocol;
pub mod telemetry;
pub mod transport;

pub use catalog::{BUILTIN_SERVERS, ServerCatalog, ServerSpec};
pub use client::LspClient;
pub use config::{LspProjectConfig, PROJECT_LSP_CONFIG_REL, ResolvedServerConfig, ServerOverride};
pub use detect::{
    DetectedServer, GENERIC_ROOT_MARKERS, detect_all_servers, detect_server, detect_workspace_root,
    find_binary_in_path, probe_binary_version,
};
pub use error::LspError;
pub use fallback::{
    FALLBACK_SUPPORTED_EXTENSIONS, FALLBACK_SUPPORTED_FILENAMES, OutlineSymbol,
    extract_document_symbols, extract_outline, supports_path,
};
pub use manager::{LspManager, RestartPolicy};
pub use protocol::{
    CodeAction, DocumentSymbol, Hover, InitializeResult, InlayHint, JSONRPC_VERSION, JsonRpcError,
    JsonRpcNotification, JsonRpcRequest, JsonRpcResponse, Location, LocationLink, LspDiagnostic,
    LspDiagnosticSeverity, Position, PublishDiagnosticsParams, Range, ServerInfo,
    SymbolInformation, SymbolKind, TextDocumentContentChangeEvent, TextDocumentIdentifier,
    TextDocumentItem, TextEdit, VersionedTextDocumentIdentifier, WorkspaceEdit, file_uri_to_path,
    path_to_file_uri,
};
pub use telemetry::{LspTelemetry, LspTelemetrySnapshot, ServerState};
pub use transport::{MAX_LSP_FRAME_BYTES, encode_frame, read_frame, write_frame};

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::path::{Path, PathBuf};
    use std::time::Duration;
    use tokio::io::BufReader;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("sonic-lsp-{label}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    #[test]
    fn catalog_contains_all_20_required_servers_and_metadata() {
        let catalog = ServerCatalog::new();
        assert!(
            catalog.all().len() >= 20,
            "expected at least 20 built-in servers, found {}",
            catalog.all().len()
        );

        let required_names = [
            "clangd",
            "rust-analyzer",
            "gopls",
            "pyright",
            "typescript-language-server",
            "tsserver",
            "csharp-ls",
            "OmniSharp",
            "jdtls",
            "lua-language-server",
            "bash-language-server",
            "yaml-language-server",
            "vscode-json-languageserver",
            "jsonls",
            "html-languageserver",
            "css-languageserver",
            "texlab",
            "nixd",
            "terraform-ls",
            "dockerfile-language-server",
            "svelte-language-server",
            "astro-language-server",
            "kotlin-language-server",
        ];

        for name in required_names {
            let spec = catalog
                .find_by_name(name)
                .unwrap_or_else(|| panic!("missing required LSP server or alias '{name}'"));
            assert!(!spec.binary.is_empty(), "empty binary for {}", spec.id);
            assert!(
                !spec.language_ids.is_empty(),
                "empty language_ids for {}",
                spec.id
            );
            assert!(
                !spec.extensions.is_empty() || !spec.filenames.is_empty(),
                "no extensions or filenames for {}",
                spec.id
            );
            assert!(
                !spec.install_cmd.is_empty(),
                "empty install_cmd for {}",
                spec.id
            );
            assert!(!spec.pin_cmd.is_empty(), "empty pin_cmd for {}", spec.id);
        }

        // Verify fallback binaries for csharp-ls (OmniSharp) and typescript-language-server (tsserver).
        let csharp = catalog.find_by_name("csharp-ls").expect("csharp-ls");
        assert!(csharp.fallback_binaries.contains(&"OmniSharp"));
        let ts = catalog
            .find_by_name("typescript-language-server")
            .expect("typescript-language-server");
        assert!(ts.fallback_binaries.contains(&"tsserver"));

        // Verify path-based resolution across representative files.
        assert_eq!(
            catalog
                .find_for_path(Path::new("src/main.rs"))
                .map(|s| s.id),
            Some("rust-analyzer")
        );
        assert_eq!(
            catalog
                .find_for_path(Path::new("engine/kernels.cu"))
                .map(|s| s.id),
            Some("clangd")
        );
        assert_eq!(
            catalog
                .find_for_path(Path::new("docker/Dockerfile"))
                .map(|s| s.id),
            Some("dockerfile-language-server")
        );
        assert_eq!(
            catalog
                .find_for_path(Path::new("web/Page.svelte"))
                .map(|s| s.id),
            Some("svelte-language-server")
        );
        assert_eq!(
            catalog
                .find_for_path(Path::new("site/index.astro"))
                .map(|s| s.id),
            Some("astro-language-server")
        );
    }

    #[test]
    fn project_toml_overrides_and_workspace_root_detection() {
        let root = unique_temp_dir("config");
        let sonic_dir = root.join(".sonic");
        std::fs::create_dir_all(&sonic_dir).expect("create .sonic");
        std::fs::write(
            sonic_dir.join("lsp.toml"),
            r#"
auto_start = true
max_concurrent_servers = 4
restart_base_backoff_ms = 250
restart_max_backoff_ms = 8000
default_max_restarts = 3
default_request_timeout_ms = 9000

[servers.clangd]
command = "/opt/llvm/bin/clangd"
extra_args = ["--query-driver=/usr/bin/g++"]
root_markers = ["build/compile_commands.json"]
pinned_version = "19.1.0"
request_timeout_ms = 20000

[servers.clangd.env]
CLANGD_FLAGS = "-j4"

[servers.clangd.initialization_options]
clangdFileStatus = true

[servers.jsonls]
enabled = false
"#,
        )
        .expect("write .sonic/lsp.toml");

        let cfg = LspProjectConfig::load_from_workspace(&root).expect("load .sonic/lsp.toml");
        assert_eq!(cfg.max_concurrent_servers, 4);
        assert_eq!(cfg.restart_base_backoff_ms, 250);

        let catalog = ServerCatalog::new();
        let clangd = cfg
            .resolve_by_name(&catalog, "clangd")
            .expect("resolve clangd");
        assert!(clangd.enabled);
        assert_eq!(clangd.candidate_binaries, vec!["/opt/llvm/bin/clangd"]);
        assert!(clangd.args.iter().any(|a| a == "--background-index"));
        assert!(
            clangd
                .args
                .iter()
                .any(|a| a == "--query-driver=/usr/bin/g++")
        );
        assert_eq!(
            clangd.env.get("CLANGD_FLAGS").map(String::as_str),
            Some("-j4")
        );
        assert_eq!(clangd.pinned_version.as_deref(), Some("19.1.0"));
        assert_eq!(clangd.request_timeout_ms, 20_000);
        assert_eq!(
            clangd.root_markers.first().map(String::as_str),
            Some("build/compile_commands.json")
        );
        assert_eq!(
            clangd
                .initialization_options
                .as_ref()
                .and_then(|v| v.get("clangdFileStatus"))
                .and_then(Value::as_bool),
            Some(true)
        );

        // Alias override (`jsonls` -> `vscode-json-languageserver`).
        let jsonls = cfg
            .resolve_by_name(&catalog, "vscode-json-languageserver")
            .expect("resolve jsonls");
        assert!(!jsonls.enabled);

        // Workspace root detection for compile_commands.json / Cargo.toml / go.mod / pyproject.toml / tsconfig.json.
        let nested_cpp = root.join("cpp_proj").join("src").join("deep");
        std::fs::create_dir_all(&nested_cpp).expect("mkdir nested_cpp");
        std::fs::write(root.join("cpp_proj").join("compile_commands.json"), "[]")
            .expect("write compile_commands.json");
        let cpp_file = nested_cpp.join("main.cpp");
        std::fs::write(&cpp_file, "int main() { return 0; }").expect("write main.cpp");

        let detected_root = detect_workspace_root(&cpp_file, &["compile_commands.json".to_owned()]);
        assert_eq!(detected_root, root.join("cpp_proj"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn framing_and_mock_jsonrpc_full_lsp_roundtrip() {
        // Test Content-Length framing encode/decode directly first.
        let payload = br#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let framed = encode_frame(payload);
        assert!(framed.starts_with(b"Content-Length: 40\r\n\r\n"));
        let mut cursor = BufReader::new(&framed[..]);
        let decoded = read_frame(&mut cursor)
            .await
            .expect("read frame")
            .expect("some payload");
        assert_eq!(decoded, payload);
        assert!(read_frame(&mut cursor).await.expect("eof").is_none());

        // Full duplex mock LSP server verifying every required LSP method + publishDiagnostics.
        let (client_stream, server_stream) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_stream);
        let (server_read, mut server_write) = tokio::io::split(server_stream);

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_read);
            let mut opened_docs: Vec<String> = Vec::new();
            let mut change_count = 0usize;

            while let Ok(Some(body)) = read_frame(&mut reader).await {
                let msg: Value = serde_json::from_slice(&body).expect("valid jsonrpc");
                let method = msg
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let id = msg.get("id").cloned();

                match method {
                    "initialize" => {
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "capabilities": {
                                    "hoverProvider": true,
                                    "definitionProvider": true,
                                    "referencesProvider": true,
                                    "documentSymbolProvider": true,
                                    "workspaceSymbolProvider": true,
                                    "renameProvider": true,
                                    "codeActionProvider": true,
                                    "inlayHintProvider": true
                                },
                                "serverInfo": { "name": "mock-lsp", "version": "1.0.0" }
                            }
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "initialized" => {}
                    "textDocument/didOpen" => {
                        let uri = msg["params"]["textDocument"]["uri"]
                            .as_str()
                            .unwrap()
                            .to_owned();
                        opened_docs.push(uri.clone());
                        // Immediately publish a diagnostic back to the client.
                        let notif = json!({
                            "jsonrpc": "2.0",
                            "method": "textDocument/publishDiagnostics",
                            "params": {
                                "uri": uri,
                                "version": 1,
                                "diagnostics": [{
                                    "range": {
                                        "start": { "line": 2, "character": 4 },
                                        "end": { "line": 2, "character": 10 }
                                    },
                                    "severity": 2,
                                    "code": "unused_var",
                                    "source": "mock-lsp",
                                    "message": "unused variable `x`"
                                }]
                            }
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&notif).unwrap())
                            .await
                            .unwrap();
                    }
                    "textDocument/didChange" => {
                        change_count += 1;
                    }
                    "textDocument/definition" => {
                        let uri = msg["params"]["textDocument"]["uri"].as_str().unwrap();
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": [{
                                "uri": uri,
                                "range": {
                                    "start": { "line": 0, "character": 0 },
                                    "end": { "line": 0, "character": 7 }
                                }
                            }]
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "textDocument/references" => {
                        let uri = msg["params"]["textDocument"]["uri"].as_str().unwrap();
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": [
                                {
                                    "uri": uri,
                                    "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 3 } }
                                },
                                {
                                    "uri": uri,
                                    "range": { "start": { "line": 4, "character": 2 }, "end": { "line": 4, "character": 5 } }
                                }
                            ]
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "textDocument/documentSymbol" => {
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": [{
                                "name": "compute",
                                "detail": "fn(i32) -> i32",
                                "kind": 12,
                                "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 5, "character": 1 } },
                                "selectionRange": { "start": { "line": 0, "character": 3 }, "end": { "line": 0, "character": 10 } },
                                "children": []
                            }]
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "workspace/symbol" => {
                        let uri = opened_docs
                            .first()
                            .cloned()
                            .unwrap_or_else(|| "file:///tmp/lib.rs".to_owned());
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": [{
                                "name": "EngineConfig",
                                "kind": 23,
                                "location": {
                                    "uri": uri,
                                    "range": { "start": { "line": 10, "character": 0 }, "end": { "line": 10, "character": 12 } }
                                }
                            }]
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "textDocument/rename" => {
                        let uri = msg["params"]["textDocument"]["uri"].as_str().unwrap();
                        let new_name = msg["params"]["newName"].as_str().unwrap();
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "changes": {
                                    uri: [{
                                        "range": { "start": { "line": 0, "character": 3 }, "end": { "line": 0, "character": 10 } },
                                        "newText": new_name
                                    }]
                                }
                            }
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "textDocument/codeAction" => {
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": [{
                                "title": "Prefix unused variable with `_`",
                                "kind": "quickfix",
                                "isPreferred": true
                            }]
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "textDocument/hover" => {
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": {
                                "contents": { "kind": "markdown", "value": "```rust\nfn compute(n: i32) -> i32\n```" }
                            }
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "textDocument/inlayHint" => {
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": [{
                                "position": { "line": 1, "character": 12 },
                                "label": ": i32",
                                "kind": 1
                            }]
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "shutdown" => {
                        let resp = json!({ "jsonrpc": "2.0", "id": id, "result": null });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "exit" => break,
                    _ => {}
                }
            }
            (opened_docs.len(), change_count)
        });

        let telemetry = LspTelemetry::new("rust-analyzer");
        let client = LspClient::from_streams(
            "rust-analyzer",
            client_read,
            client_write,
            Duration::from_secs(5),
            telemetry.clone(),
        );
        let mut diag_rx = client.subscribe_diagnostics();

        let workspace = std::env::temp_dir();
        let init = client
            .initialize(&workspace, None)
            .await
            .expect("initialize");
        assert_eq!(
            init.server_info.as_ref().map(|i| i.name.as_str()),
            Some("mock-lsp")
        );
        client.initialized().expect("initialized");

        let doc_uri = path_to_file_uri(&workspace.join("lib.rs")).expect("uri");
        client
            .did_open(&doc_uri, "rust", 1, "fn compute(n: i32) -> i32 { n }")
            .expect("did_open");
        client
            .did_change(&doc_uri, 2, "fn compute(n: i32) -> i32 { n + 1 }")
            .expect("did_change");

        let published = tokio::time::timeout(Duration::from_secs(2), diag_rx.recv())
            .await
            .expect("diag timeout")
            .expect("diag recv");
        assert_eq!(published.diagnostics.len(), 1);
        assert_eq!(published.diagnostics[0].message, "unused variable `x`");
        assert_eq!(client.diagnostics_for(&doc_uri).len(), 1);

        let pos = Position {
            line: 0,
            character: 4,
        };
        let range = Range {
            start: Position {
                line: 0,
                character: 0,
            },
            end: Position {
                line: 5,
                character: 0,
            },
        };

        let defs = client.definition(&doc_uri, pos).await.expect("definition");
        assert_eq!(defs.len(), 1);

        let refs = client
            .references(&doc_uri, pos, true)
            .await
            .expect("references");
        assert_eq!(refs.len(), 2);

        let doc_syms = client
            .document_symbol(&doc_uri)
            .await
            .expect("document_symbol");
        assert_eq!(doc_syms[0].name, "compute");

        let ws_syms = client
            .workspace_symbol("Engine")
            .await
            .expect("workspace_symbol");
        assert_eq!(ws_syms[0].name, "EngineConfig");

        let edit = client
            .rename(&doc_uri, pos, "evaluate")
            .await
            .expect("rename")
            .expect("workspace edit");
        assert_eq!(edit.changes[&doc_uri][0].new_text, "evaluate");

        let actions = client
            .code_action(&doc_uri, range, published.diagnostics)
            .await
            .expect("code_action");
        assert_eq!(actions[0].title, "Prefix unused variable with `_`");

        let hover = client
            .hover(&doc_uri, pos)
            .await
            .expect("hover")
            .expect("some hover");
        assert!(hover.plain_text().contains("fn compute"));

        let hints = client
            .inlay_hint(&doc_uri, range)
            .await
            .expect("inlay_hint");
        assert_eq!(hints[0].label_text(), ": i32");

        let snap = telemetry.snapshot();
        assert!(snap.requests_sent >= 9);
        assert_eq!(snap.requests_failed, 0);
        assert_eq!(snap.notifications_received, 1);
        assert_eq!(snap.state, ServerState::Running);

        client.shutdown().await.expect("shutdown");
        let (opened, changed) = server_task.await.expect("mock server exit");
        assert_eq!(opened, 1);
        assert_eq!(changed, 1);
    }

    #[test]
    fn fallback_symbol_extractor_covers_50_plus_extensions() {
        assert!(
            FALLBACK_SUPPORTED_EXTENSIONS.len() >= 55,
            "expected >=55 supported extensions, got {}",
            FALLBACK_SUPPORTED_EXTENSIONS.len()
        );
        for ext in FALLBACK_SUPPORTED_EXTENSIONS {
            let p = PathBuf::from(format!("sample.{ext}"));
            assert!(supports_path(&p), "extension '{ext}' should be supported");
        }

        let rust_syms = extract_outline(
            Path::new("engine.rs"),
            "pub struct Runner {}\npub async fn execute(x: i32) -> i32 { x }\nenum Mode { Fast }\n",
        );
        let names: Vec<&str> = rust_syms.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, vec!["Runner", "execute", "Mode"]);

        let py_syms = extract_outline(
            Path::new("app.py"),
            "MAX_RETRIES = 5\nclass Service:\n    async def handle(self):\n        pass\n",
        );
        let py_names: Vec<&str> = py_syms.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(py_names, vec!["MAX_RETRIES", "Service", "handle"]);

        let ts_syms = extract_outline(
            Path::new("ui.tsx"),
            "export interface Props { id: string }\nexport class Panel {}\nexport const renderItem = (id: string) => id;\n",
        );
        let ts_names: Vec<&str> = ts_syms.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(ts_names, vec!["Props", "Panel", "renderItem"]);

        let go_syms = extract_outline(
            Path::new("server.go"),
            "package main\ntype Server struct {}\nfunc (s *Server) Start() {}\n",
        );
        let go_names: Vec<&str> = go_syms.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(go_names, vec!["main", "Server", "Start"]);

        let tf_syms = extract_outline(
            Path::new("infra.tf"),
            "resource \"aws_s3_bucket\" \"logs\" {}\nvariable \"region\" {}\n",
        );
        let tf_names: Vec<&str> = tf_syms.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(tf_names, vec!["aws_s3_bucket", "region"]);
    }

    #[test]
    fn exponential_backoff_restart_policy_scales_and_caps() {
        let policy = RestartPolicy {
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(5),
            max_restarts: 4,
        };
        assert_eq!(policy.backoff_for_attempt(0), None);
        assert_eq!(
            policy.backoff_for_attempt(1),
            Some(Duration::from_millis(500))
        );
        assert_eq!(
            policy.backoff_for_attempt(2),
            Some(Duration::from_millis(1000))
        );
        assert_eq!(
            policy.backoff_for_attempt(3),
            Some(Duration::from_millis(2000))
        );
        assert_eq!(
            policy.backoff_for_attempt(4),
            Some(Duration::from_millis(4000))
        );
        assert_eq!(policy.backoff_for_attempt(5), None);
    }

    #[tokio::test]
    async fn manager_falls_back_to_outline_when_binary_missing() {
        let root = unique_temp_dir("fallback-mgr");
        let cfg = LspProjectConfig::from_toml_str(
            r#"
[servers.rust-analyzer]
command = "definitely-nonexistent-sonic-lsp-binary-xyz"
"#,
        )
        .expect("parse cfg");
        let manager = LspManager::with_config(&root, cfg);
        let file = root.join("main.rs");
        let source = "pub fn boot() {}\nstruct State;\n";
        let syms = manager
            .document_symbols_with_fallback(&file, source)
            .await
            .expect("fallback symbols");
        assert_eq!(syms.len(), 2);
        assert_eq!(syms[0].name, "boot");
        assert_eq!(syms[1].name, "State");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[tokio::test]
    async fn lsp_client_flat_symbol_information_and_location_link_zero_clone_dispatch() {
        let (client_stream, server_stream) = tokio::io::duplex(64 * 1024);
        let (client_read, client_write) = tokio::io::split(client_stream);
        let (server_read, mut server_write) = tokio::io::split(server_stream);

        let server_task = tokio::spawn(async move {
            let mut reader = BufReader::new(server_read);
            while let Ok(Some(body)) = read_frame(&mut reader).await {
                let msg: Value = serde_json::from_slice(&body).expect("valid jsonrpc");
                let method = msg
                    .get("method")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let id = msg.get("id").cloned();

                match method {
                    "textDocument/documentSymbol" => {
                        let uri = msg["params"]["textDocument"]["uri"].as_str().unwrap();
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": [{
                                "name": "FlatKernelSymbol",
                                "kind": 12,
                                "containerName": "kernels",
                                "location": {
                                    "uri": uri,
                                    "range": {
                                        "start": { "line": 10, "character": 0 },
                                        "end": { "line": 14, "character": 1 }
                                    }
                                }
                            }]
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "textDocument/definition" => {
                        let uri = msg["params"]["textDocument"]["uri"].as_str().unwrap();
                        let resp = json!({
                            "jsonrpc": "2.0",
                            "id": id,
                            "result": [{
                                "targetUri": uri,
                                "targetRange": {
                                    "start": { "line": 10, "character": 0 },
                                    "end": { "line": 14, "character": 1 }
                                },
                                "targetSelectionRange": {
                                    "start": { "line": 10, "character": 4 },
                                    "end": { "line": 10, "character": 20 }
                                }
                            }]
                        });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "shutdown" => {
                        let resp = json!({ "jsonrpc": "2.0", "id": id, "result": null });
                        write_frame(&mut server_write, &serde_json::to_vec(&resp).unwrap())
                            .await
                            .unwrap();
                    }
                    "exit" => break,
                    _ => {}
                }
            }
        });

        let telemetry = LspTelemetry::new("clangd");
        let client = LspClient::from_streams(
            "clangd",
            client_read,
            client_write,
            Duration::from_secs(5),
            telemetry,
        );
        let uri = "file:///tmp/kernels.cu";
        client
            .did_open(uri, "cuda-cpp", 1, "__global__ void FlatKernelSymbol() {}")
            .expect("borrowed did_open");
        client
            .did_change(
                uri,
                2,
                "__global__ void FlatKernelSymbol(int n) { (void)n; }",
            )
            .expect("borrowed did_change");

        let syms = client
            .document_symbol(uri)
            .await
            .expect("flat document_symbol");
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0].name, "FlatKernelSymbol");
        assert_eq!(syms[0].detail.as_deref(), Some("kernels"));
        assert_eq!(syms[0].range.start.line, 10);

        let defs = client
            .definition(
                uri,
                Position {
                    line: 10,
                    character: 5,
                },
            )
            .await
            .expect("location_link definition");
        assert_eq!(defs.len(), 1);
        assert_eq!(defs[0].uri, uri);
        assert_eq!(defs[0].range.start.character, 4);

        client.shutdown().await.expect("shutdown");
        server_task.await.expect("server join");
    }
}
