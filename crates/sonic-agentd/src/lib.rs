//! `sonic-agentd`: native Rust local HTTP/JSON + SSE backend daemon for Sonic Studio,
//! exposing a 4-source unified Model Catalog, resumable multi-connection downloader,
//! and all Sonic agent, worktree, memory, context, skills, MCP, sandbox, cron, extensibility,
//! and benchmark capabilities.

pub mod autotune;
pub mod benchmarks;
pub mod catalog;
pub mod downloader;
pub mod error;
pub(crate) mod harness_routes;
pub mod server;
pub mod state;

pub use autotune::*;
pub use benchmarks::{
    BenchmarkLogEvent, BenchmarkReport, BenchmarkRunSnapshot, BenchmarkRunState, BenchmarkRunner,
    HardwareSpecEntry, HeadToHeadBenchmarkRow, MemoryTierBenchmarkRow, OptimizationIterationRow,
    RunBenchmarksRequest, parse_benchmarks_markdown, parse_optimization_log_markdown,
};
pub use catalog::{
    CatalogEndpoints, CatalogFile, CatalogModel, CatalogSearchResponse, CatalogService,
    CatalogSource, CompanionKind, DetectedLocalModel, DetectedModule, HardwareFitEstimate,
    HardwareProfile, LocalModelsResponse, ModelFilesResponse, OpenFaceStats, PirateFaceCategory,
    PirateFaceSwarm, PirateFaceTorrentInfo, SourceQueryError, VramFitTier, compute_hardware_fit,
    default_local_model_dirs, format_bytes_human, inspect_local_model_path, parse_hf_models_json,
    parse_hf_tree_json, parse_huggingbay_download_plan_json, parse_huggingbay_search_json,
    parse_openface_repos_json, parse_openface_stats_json, parse_pirateface_cards_json,
    parse_pirateface_categories_json, parse_pirateface_detail_json, parse_pirateface_home_json,
    parse_pirateface_swarms_json, parse_pirateface_torrents_json, scan_local_models,
};
pub use downloader::{
    CompanionDownloadSpec, DownloadManager, DownloadStatus, DownloadTaskInfo, StartDownloadRequest,
    StartDownloadResponse, compute_file_sha256,
};
pub use error::{DaemonError, DaemonResult};
pub use server::{DEFAULT_BIND_ADDR, build_router, run_daemon, serve_on, spawn_ephemeral_server};
pub use state::{DaemonConfig, DaemonState};

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use axum::Router;
    use axum::body::Body;
    use axum::extract::State as AxumState;
    use axum::http::{HeaderMap, StatusCode, header};
    use axum::response::Response;
    use axum::routing::get;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};
    use sonic_sandbox::ApprovalMode;
    use tokio::net::TcpListener;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sonic_agentd_test_{}_{}",
            label,
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn init_temp_git_workspace(label: &str) -> PathBuf {
        let dir = temp_dir(label);
        let run = |args: &[&str]| {
            let st = Command::new("git")
                .current_dir(&dir)
                .args(args)
                .status()
                .expect("run git");
            assert!(st.success(), "git {args:?} failed");
        };
        run(&["init", "-b", "main"]);
        run(&["config", "user.email", "sonic@test.local"]);
        run(&["config", "user.name", "Sonic Test"]);
        std::fs::write(dir.join("README.md"), "# Sonic Daemon Test\n").expect("write readme");
        std::fs::create_dir_all(dir.join("docs")).expect("create docs");
        let bench_md = std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("docs")
                .join("BENCHMARKS.md"),
        )
        .expect("read repo BENCHMARKS.md");
        let opt_md = std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("docs")
                .join("OPTIMIZATION_LOG.md"),
        )
        .expect("read repo OPTIMIZATION_LOG.md");
        std::fs::write(dir.join("docs").join("BENCHMARKS.md"), bench_md)
            .expect("write test BENCHMARKS.md");
        std::fs::write(dir.join("docs").join("OPTIMIZATION_LOG.md"), opt_md)
            .expect("write test OPTIMIZATION_LOG.md");
        run(&["add", "-A"]);
        run(&["commit", "-m", "initial commit"]);
        dir
    }

    fn sha256_hex(data: &[u8]) -> String {
        let digest = Sha256::digest(data);
        let mut out = String::with_capacity(64);
        for b in digest {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    #[test]
    fn parses_all_four_catalog_sources_with_real_api_shapes() {
        let hw = HardwareProfile::default(); // RTX 4060 8 GiB

        // 1. Hugging Face models + recursive tree
        let hf_models_raw = r#"[
            {
                "_id": "69cd2ed58fcb50f877e8912d",
                "id": "unsloth/gemma-4-26B-A4B-it-GGUF",
                "likes": 1439,
                "downloads": 4825950,
                "tags": ["gguf", "gemma4", "license:apache-2.0", "image-text-to-text"],
                "pipeline_tag": "image-text-to-text",
                "createdAt": "2026-04-01T14:42:29.000Z"
            }
        ]"#;
        let hf_models = parse_hf_models_json(hf_models_raw, &hw).expect("parse hf models");
        assert_eq!(hf_models.len(), 1);
        assert_eq!(hf_models[0].source, CatalogSource::HuggingFace);
        assert_eq!(hf_models[0].license.as_deref(), Some("apache-2.0"));
        assert!(hf_models[0].formats.contains(&"gguf".to_owned()));

        let hf_tree_raw = r#"[
            {"type":"file","size":1700,"path":"README.md"},
            {"type":"file","size":5302272352,"lfs":{"oid":"8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135","size":5302272352},"path":"gemma-4-E4B-Q4_K_M.gguf"},
            {"type":"file","size":991552000,"lfs":{"oid":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","size":991552000},"path":"mmproj-model-bf16.gguf"},
            {"type":"file","size":171784672,"lfs":{"oid":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","size":171784672},"path":"mtp-ggml-model-bf16.gguf"}
        ]"#;
        let (hf_files, hf_companions) =
            parse_hf_tree_json("unsloth/gemma-4-E4B-GGUF", "main", hf_tree_raw, &hw)
                .expect("parse hf tree");
        assert_eq!(hf_files.len(), 3);
        assert_eq!(hf_companions.len(), 2);
        assert_eq!(hf_files[0].quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(hf_files[0].fit.tier, VramFitTier::FitsGpuOnly);
        assert_eq!(
            hf_files[0].download_url.as_deref(),
            Some(
                "https://huggingface.co/unsloth/gemma-4-E4B-GGUF/resolve/main/gemma-4-E4B-Q4_K_M.gguf"
            )
        );

        // 2. OpenFace repos + stats + BEP-19 webseeds + regional mirrors
        let of_repos_raw = r#"{
            "items": [{
                "seeder_count": 42,
                "tracker_leechers": 7,
                "health": "immortal",
                "verified_org": true,
                "min_quant_bytes": 806058240,
                "updated_at": "2026-12-20T00:00:00Z",
                "manifest": {
                    "repo_id": "ggml-org/gemma-3-1b-it-GGUF",
                    "revision": "f9c28bcd85737ffc5aef028638d3341d49869c27",
                    "license": "gemma",
                    "tags": ["gguf", "conversational"],
                    "total_size_bytes": 3881961699,
                    "infohash_v2": "f55bc21d85c957dc3ff8b7065babaffac706c587c885454e12827586998e2d5a",
                    "magnet_uri": "magnet:?xt=urn:btmh:1220f55bc21d85c957dc3ff8b7065babaffac706c587c885454e12827586998e2d5a",
                    "webseeds": [
                        "https://openface.co/ws/model/ggml-org/gemma-3-1b-it-GGUF/f9c28bcd85737ffc5aef028638d3341d49869c27/",
                        "https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/f9c28bcd85737ffc5aef028638d3341d49869c27/"
                    ],
                    "security": {"status": "safe", "has_pickle_files": false, "notes": "Clean GGUF weights"},
                    "files": [
                        {"path": "README.md", "size_bytes": 21823, "sha256": "deadbeef", "format": "md"},
                        {"path": "gemma-3-1b-it-Q4_K_M.gguf", "size_bytes": 806058240, "sha256": "8ccc5cd1f1b3602548715ae25a66ed73fd5dc68a210412eea643eb20eb75a135", "format": "gguf"}
                    ]
                }
            }]
        }"#;
        let of_models = parse_openface_repos_json(of_repos_raw, &hw).expect("parse openface");
        assert_eq!(of_models.len(), 1);
        assert_eq!(of_models[0].seeder_count, Some(42));
        assert_eq!(of_models[0].swarm_health.as_deref(), Some("immortal"));
        assert_eq!(of_models[0].verified_org, Some(true));
        assert_eq!(of_models[0].files.len(), 1);
        assert_eq!(
            of_models[0].files[0].download_url.as_deref(),
            Some(
                "https://openface.co/ws/model/ggml-org/gemma-3-1b-it-GGUF/f9c28bcd85737ffc5aef028638d3341d49869c27/gemma-3-1b-it-Q4_K_M.gguf"
            )
        );
        assert!(
            of_models[0].files[0]
                .mirror_urls
                .iter()
                .any(|m| m.starts_with("https://us.mirror.openface.co/"))
        );

        let of_stats = parse_openface_stats_json(
            r#"{"total_repos":2922,"verified_repos":2920,"immortal_count":37,"active_swarm_seeders":2134}"#,
        )
        .expect("parse openface stats");
        assert_eq!(of_stats.total_repos, 2922);
        assert_eq!(of_stats.immortal_count, 37);

        // 3. PirateFace home + detail + swarms + torrents + categories
        let pf_home_raw = r#"{
            "makers": [{
                "id": "benthecarman/Qwen4-35B-A3B-uncensored-GGUF",
                "author": "benthecarman",
                "name": "Qwen4-35B-A3B-uncensored-GGUF",
                "task": "image-text-to-text",
                "license": "apache-2.0",
                "sizeBytes": 20000000000,
                "format": "GGUF",
                "downloads": 1855523,
                "likes": 78,
                "revision": "78ee65098cb95e2d150def04d6f16ec98f467e79",
                "seed": 15,
                "leech": 19,
                "seeded": true
            }]
        }"#;
        let pf_models =
            parse_pirateface_home_json(pf_home_raw, "qwen4", &hw).expect("parse pf home");
        assert_eq!(pf_models.len(), 1);
        assert_eq!(pf_models[0].seeder_count, Some(15));
        assert_eq!(pf_models[0].fit.tier, VramFitTier::FitsGpuRam);

        let pf_detail_raw = r#"{
            "model": {
                "id": "benthecarman/Qwen4-35B-A3B-uncensored-GGUF",
                "files": [
                    {"path":"Qwen4-35B-A3B-Q4_K_M.gguf","size":21000000000,"sha256":"0b6e3e2a6f8783bff0226a951f9e0c6e1ee468fede2215706648889f1d52dc36","webSeedUrl":"https://huggingface.co/benthecarman/Qwen4-35B-A3B-uncensored-GGUF/resolve/78ee/Qwen4-35B-A3B-Q4_K_M.gguf"},
                    {"path":"mmproj-BF16.gguf","size":900000000,"sha256":"440b01e88804b1e0b3063383347ab1c602248ea56974235c5b11f7d6cc2e6696"}
                ]
            }
        }"#;
        let pf_files = parse_pirateface_detail_json(
            "benthecarman/Qwen4-35B-A3B-uncensored-GGUF",
            pf_detail_raw,
            &hw,
        )
        .expect("parse pf detail");
        assert_eq!(pf_files.len(), 2);
        assert_eq!(pf_files[1].role, "mmproj");

        let pf_swarms = parse_pirateface_swarms_json(
            r#"[{"id":"s1","revision":"1ed9","magnet":"magnet:?xt=urn:btih:abc&ws=https%3A%2F%2Fpirateface.co%2Fapi%2Fws%2Fbenthecarman%2FQwen4%2F1ed9%2F","infohash":"abc","infohashV2":"def","servedSpec":"v1.1"}]"#,
        )
        .expect("parse pf swarms");
        assert_eq!(
            pf_swarms[0].webseed_base.as_deref(),
            Some("https://pirateface.co/api/ws/benthecarman/Qwen4/1ed9/")
        );

        let pf_tor = parse_pirateface_torrents_json(
            r#"{"repoId":"benthecarman/Qwen4","seeders":14,"leechers":20,"files":[{"path":"mtp-Qwen4-BF16.gguf","sha256":"df52"}]}"#,
        )
        .expect("parse pf torrents");
        assert_eq!(pf_tor.seeders, Some(14));
        assert_eq!(
            pf_tor
                .file_hashes
                .get("mtp-Qwen4-BF16.gguf")
                .map(String::as_str),
            Some("df52")
        );

        // 4. HuggingBay search + download-plan
        let hb_search_raw = r#"{
            "rows": [{
                "id": "hf-model-unsloth-gemma-3-270m-it-gguf",
                "repo": "unsloth/gemma-3-270m-it-GGUF",
                "owner": "unsloth",
                "name": "gemma-3-270m-it-GGUF",
                "task": "text-generation",
                "summary": "Gemma 3 270M GGUF",
                "license": "gemma",
                "tags": ["gguf", "gemma3"],
                "formats": ["gguf", "md"],
                "downloadCount": 70281,
                "stars": 176,
                "sizeBytes": 1200000000,
                "defaultDownloadBytes": 253115424,
                "verificationStatus": "verified",
                "scanStatus": "clean",
                "webUrl": "https://huggingbay.xyz/models/hf-model-unsloth-gemma-3-270m-it-gguf"
            }]
        }"#;
        let hb_models = parse_huggingbay_search_json(hb_search_raw, &hw).expect("parse hb search");
        assert_eq!(hb_models.len(), 1);
        assert_eq!(
            hb_models[0].artifact_id.as_deref(),
            Some("hf-model-unsloth-gemma-3-270m-it-gguf")
        );
        assert_eq!(
            hb_models[0].verification_status.as_deref(),
            Some("verified")
        );

        let hb_plan_raw = r#"{
            "files": [{
                "path": "gemma-3-270m-it-Q4_K_M.gguf",
                "sizeBytes": 253115424,
                "sha256": "b1baabd6b729e4041822220d3e648e00d99cac5df86b10dffb77bcccf0688e39",
                "downloadUrl": "https://huggingbay.xyz/api/downloads/hf-model-unsloth-gemma-3-270m-it-gguf/gemma-3-270m-it-Q4_K_M.gguf",
                "verifiedDownloadUrl": "https://huggingbay.xyz/api/downloads/hf-model-unsloth-gemma-3-270m-it-gguf/gemma-3-270m-it-Q4_K_M.gguf/verified?receipt=rcpt_123"
            }]
        }"#;
        let (hb_files, _) =
            parse_huggingbay_download_plan_json("unsloth/gemma-3-270m-it-GGUF", hb_plan_raw, &hw)
                .expect("parse hb plan");
        assert_eq!(hb_files.len(), 1);
        assert!(
            hb_files[0]
                .download_url
                .as_deref()
                .unwrap_or("")
                .contains("/verified?receipt=rcpt_123")
        );
        assert!(
            hb_files[0]
                .mirror_urls
                .iter()
                .any(|u| u.starts_with("https://hf.huggingbay.xyz/"))
        );

        // Hardware VRAM Fit Tiers check (8 GiB GPU + 32 GiB RAM)
        assert_eq!(
            compute_hardware_fit(5_302_272_352, &hw).tier,
            VramFitTier::FitsGpuOnly
        );
        assert_eq!(
            compute_hardware_fit(18_000_000_000, &hw).tier,
            VramFitTier::FitsGpuRam
        );
        assert_eq!(
            compute_hardware_fit(60_000_000_000, &hw).tier,
            VramFitTier::NeedsGpuNvme
        );
        assert_eq!(
            compute_hardware_fit(200_000_000_000, &hw).tier,
            VramFitTier::ExceedsTier
        );
    }

    #[test]
    fn local_scanner_detects_companions_and_benchmark_parser_reads_real_docs() {
        let dir = temp_dir("local_scan");
        let model_dir = dir.join("Huihui-gemma-4-E4B-it-qat");
        std::fs::create_dir_all(&model_dir).expect("mkdir");
        std::fs::write(model_dir.join("gemma-4-E4B-Q4_K.gguf"), vec![0u8; 4096]).expect("weight");
        std::fs::write(model_dir.join("mmproj-model-bf16.gguf"), vec![0u8; 1024]).expect("mmproj");
        std::fs::write(model_dir.join("mtp-ggml-model-bf16.gguf"), vec![0u8; 512]).expect("mtp");

        let hw = HardwareProfile::default();
        let scanned = scan_local_models(std::slice::from_ref(&dir), &hw);
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].files.len(), 3);
        assert_eq!(scanned[0].companions.len(), 2);
        assert_eq!(scanned[0].fit.badge, "Fits GPU-Only");

        let bench_md = std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("docs")
                .join("BENCHMARKS.md"),
        )
        .expect("read BENCHMARKS.md");
        let (hw_specs, h2h, tiers) = parse_benchmarks_markdown(&bench_md);
        assert!(!hw_specs.is_empty());
        assert!(h2h.len() >= 8);
        assert_eq!(tiers.len(), 4);
        assert!(h2h.iter().any(|r| r.benchmark.contains("pp2048")));

        let opt_md = std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("docs")
                .join("OPTIMIZATION_LOG.md"),
        )
        .expect("read OPTIMIZATION_LOG.md");
        let iters = parse_optimization_log_markdown(&opt_md);
        assert!(iters.len() >= 9);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn parallel_range_downloader_resumes_verifies_sha256_and_downloads_companions() {
        let payload: Arc<Vec<u8>> = Arc::new((0..(128 * 1024)).map(|i| (i % 251) as u8).collect());
        let companion_payload: Arc<Vec<u8>> =
            Arc::new((0..(16 * 1024)).map(|i| ((i * 7) % 239) as u8).collect());
        let expected_sha = sha256_hex(&payload);
        let companion_sha = sha256_hex(&companion_payload);
        let range_requests = Arc::new(AtomicUsize::new(0));

        #[derive(Clone)]
        struct MockFileServer {
            main_bytes: Arc<Vec<u8>>,
            comp_bytes: Arc<Vec<u8>>,
            range_hits: Arc<AtomicUsize>,
        }

        async fn serve_bytes(
            data: &[u8],
            headers: &HeaderMap,
            range_hits: &AtomicUsize,
            head_only: bool,
        ) -> Response {
            let total = data.len();
            if let Some(range_hdr) = headers.get(header::RANGE).and_then(|v| v.to_str().ok())
                && let Some(spec) = range_hdr.strip_prefix("bytes=")
                && let Some((start_s, end_s)) = spec.split_once('-')
                && let Ok(start) = start_s.parse::<usize>()
            {
                let end = if end_s.is_empty() {
                    total.saturating_sub(1)
                } else {
                    end_s.parse::<usize>().unwrap_or(total - 1).min(total - 1)
                };
                if start <= end && end < total {
                    range_hits.fetch_add(1, Ordering::SeqCst);
                    let slice = data[start..=end].to_vec();
                    let body = if head_only {
                        Body::empty()
                    } else {
                        Body::from(slice)
                    };
                    return Response::builder()
                        .status(StatusCode::PARTIAL_CONTENT)
                        .header(header::ACCEPT_RANGES, "bytes")
                        .header(header::CONTENT_LENGTH, (end - start + 1).to_string())
                        .header(
                            header::CONTENT_RANGE,
                            format!("bytes {start}-{end}/{total}"),
                        )
                        .body(body)
                        .expect("partial response");
                }
            }
            let body = if head_only {
                Body::empty()
            } else {
                Body::from(data.to_vec())
            };
            Response::builder()
                .status(StatusCode::OK)
                .header(header::ACCEPT_RANGES, "bytes")
                .header(header::CONTENT_LENGTH, total.to_string())
                .body(body)
                .expect("full response")
        }

        let app = Router::new()
            .route(
                "/model.gguf",
                get(
                    |AxumState(st): AxumState<MockFileServer>, h: HeaderMap| async move {
                        serve_bytes(&st.main_bytes, &h, &st.range_hits, false).await
                    },
                )
                .head(
                    |AxumState(st): AxumState<MockFileServer>, h: HeaderMap| async move {
                        serve_bytes(&st.main_bytes, &h, &st.range_hits, true).await
                    },
                ),
            )
            .route(
                "/mmproj.gguf",
                get(
                    |AxumState(st): AxumState<MockFileServer>, h: HeaderMap| async move {
                        serve_bytes(&st.comp_bytes, &h, &st.range_hits, false).await
                    },
                )
                .head(
                    |AxumState(st): AxumState<MockFileServer>, h: HeaderMap| async move {
                        serve_bytes(&st.comp_bytes, &h, &st.range_hits, true).await
                    },
                ),
            )
            .with_state(MockFileServer {
                main_bytes: Arc::clone(&payload),
                comp_bytes: Arc::clone(&companion_payload),
                range_hits: Arc::clone(&range_requests),
            });

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let srv = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dest = temp_dir("dl_parallel");
        // Lower min_parallel_bytes to 32 KiB so our 128 KiB payload exercises 4 parallel Range connections!
        let mgr = Arc::new(
            DownloadManager::with_min_parallel_bytes(dest.clone(), 32 * 1024).expect("dl mgr"),
        );

        let started = mgr
            .start(StartDownloadRequest {
                url: format!("http://{addr}/model.gguf"),
                filename: Some("model.gguf".to_owned()),
                dest_dir: Some(dest.clone()),
                model_repo: Some("test/model".to_owned()),
                source: Some(CatalogSource::OpenFace),
                expected_sha256: Some(expected_sha.clone()),
                connections: Some(4),
                mirror_urls: Vec::new(),
                companions: vec![CompanionDownloadSpec {
                    url: format!("http://{addr}/mmproj.gguf"),
                    filename: Some("mmproj.gguf".to_owned()),
                    expected_sha256: Some(companion_sha.clone()),
                    mirror_urls: Vec::new(),
                }],
                auth_token: None,
            })
            .await
            .expect("start download");

        assert_eq!(started.companions.len(), 1);
        let main_id = started.download.id.clone();
        let comp_id = started.companions[0].id.clone();

        for _ in 0..80 {
            let m = mgr.get(&main_id).await.expect("main info");
            let c = mgr.get(&comp_id).await.expect("comp info");
            if m.status == DownloadStatus::Completed && c.status == DownloadStatus::Completed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let final_main = mgr.get(&main_id).await.expect("final main");
        let final_comp = mgr.get(&comp_id).await.expect("final comp");
        assert_eq!(final_main.status, DownloadStatus::Completed);
        assert_eq!(final_main.checksum_verified, Some(true));
        assert_eq!(
            final_main.actual_sha256.as_deref(),
            Some(expected_sha.as_str())
        );
        assert_eq!(final_comp.status, DownloadStatus::Completed);
        assert_eq!(final_comp.checksum_verified, Some(true));
        assert!(
            range_requests.load(Ordering::SeqCst) >= 4,
            "expected >=4 parallel HTTP Range requests"
        );
        assert_eq!(
            std::fs::read(dest.join("model.gguf")).expect("read downloaded"),
            *payload
        );

        // Verify SHA-256 mismatch fails cleanly
        let bad = mgr
            .start(StartDownloadRequest {
                url: format!("http://{addr}/mmproj.gguf"),
                filename: Some("bad_hash.gguf".to_owned()),
                dest_dir: Some(dest.clone()),
                model_repo: None,
                source: None,
                expected_sha256: Some("0".repeat(64)),
                connections: Some(1),
                mirror_urls: Vec::new(),
                companions: Vec::new(),
                auth_token: None,
            })
            .await
            .expect("start bad hash");

        for _ in 0..80 {
            let info = mgr.get(&bad.download.id).await.expect("bad info");
            if info.status == DownloadStatus::Failed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let bad_final = mgr.get(&bad.download.id).await.expect("bad final");
        assert_eq!(bad_final.status, DownloadStatus::Failed);
        assert_eq!(bad_final.checksum_verified, Some(false));

        // Verify single-stream `.part` resume on restart
        let resume_part = dest.join("resumed.gguf.part");
        std::fs::write(&resume_part, &companion_payload[..4096]).expect("seed partial .part");
        let resumed = mgr
            .start(StartDownloadRequest {
                url: format!("http://{addr}/mmproj.gguf"),
                filename: Some("resumed.gguf".to_owned()),
                dest_dir: Some(dest.clone()),
                model_repo: None,
                source: None,
                expected_sha256: Some(companion_sha),
                connections: Some(1),
                mirror_urls: Vec::new(),
                companions: Vec::new(),
                auth_token: None,
            })
            .await
            .expect("start resumed");
        for _ in 0..80 {
            let info = mgr.get(&resumed.download.id).await.expect("resumed info");
            if info.status == DownloadStatus::Completed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let resumed_final = mgr.get(&resumed.download.id).await.expect("resumed final");
        assert_eq!(resumed_final.status, DownloadStatus::Completed);
        assert_eq!(
            std::fs::read(dest.join("resumed.gguf")).expect("read resumed"),
            *companion_payload
        );

        srv.abort();
        let _ = std::fs::remove_dir_all(&dest);
    }

    #[tokio::test]
    async fn end_to_end_http_and_sse_endpoints_work_on_ephemeral_port() {
        let ws = init_temp_git_workspace("e2e");
        let data_dir = temp_dir("e2e_data");
        let local_models_dir = temp_dir("e2e_local_models");
        let gemma_dir = local_models_dir.join("Gemma-4-E4B");
        std::fs::create_dir_all(&gemma_dir).expect("mkdir gemma");
        std::fs::write(gemma_dir.join("gemma-4-Q4_K.gguf"), vec![1u8; 2048]).expect("gguf");
        std::fs::write(gemma_dir.join("mmproj-bf16.gguf"), vec![2u8; 512]).expect("mmproj");

        let config = DaemonConfig {
            workspace_root: ws.clone(),
            data_dir: data_dir.clone(),
            local_model_dirs: vec![local_models_dir.clone()],
            catalog_endpoints: CatalogEndpoints::default(),
            hardware: HardwareProfile::default(),
            enable_hot_reload: false,
            enable_cron_loop: false,
            default_approval_mode: ApprovalMode::FullAuto,
        };
        let state = DaemonState::initialize(config).expect("init state");
        let (addr, server_handle) = spawn_ephemeral_server(Arc::clone(&state))
            .await
            .expect("spawn server");
        let base = format!("http://{addr}");
        let http = reqwest::Client::new();

        // 1. Health
        let health: Value = http
            .get(format!("{base}/api/health"))
            .send()
            .await
            .expect("health")
            .json()
            .await
            .expect("health json");
        assert_eq!(health["status"], "ok");
        assert_eq!(health["subsystems"]["git_worktrees"], true);

        // 2. Local models & search
        let local: Value = http
            .get(format!("{base}/api/models/local"))
            .send()
            .await
            .expect("local")
            .json()
            .await
            .expect("local json");
        assert_eq!(local["models"].as_array().expect("models").len(), 1);

        let search_local: Value = http
            .get(format!(
                "{base}/api/models/search?source=local&q=gemma&format=gguf"
            ))
            .send()
            .await
            .expect("search local")
            .json()
            .await
            .expect("search json");
        assert_eq!(search_local["total"], 1);

        // 3. Worktrees create -> diff -> commit -> delete
        let wt: Value = http
            .post(format!("{base}/api/worktrees"))
            .json(&json!({ "name": "api-test", "base_branch": "main" }))
            .send()
            .await
            .expect("create wt")
            .json()
            .await
            .expect("wt json");
        let wt_path = wt["path"].as_str().expect("wt path").to_owned();
        let wt_branch = wt["branch"].as_str().expect("wt branch").to_owned();
        std::fs::write(PathBuf::from(&wt_path).join("hello.txt"), "hello daemon\n")
            .expect("write file in wt");

        let diff: Value = http
            .get(format!("{base}/api/worktrees/diff"))
            .query(&[("path", wt_path.as_str())])
            .send()
            .await
            .expect("diff")
            .json()
            .await
            .expect("diff json");
        assert_eq!(diff["files"].as_array().expect("diff files").len(), 1);

        let commit: Value = http
            .post(format!("{base}/api/worktrees/commit"))
            .json(&json!({ "path": wt_path, "message": "add hello.txt" }))
            .send()
            .await
            .expect("commit")
            .json()
            .await
            .expect("commit json");
        assert!(!commit["commit_sha"].as_str().unwrap_or("").is_empty());

        let del: Value = http
            .delete(format!("{base}/api/worktrees"))
            .json(&json!({ "path": wt_path, "branch": wt_branch, "force": true }))
            .send()
            .await
            .expect("delete wt")
            .json()
            .await
            .expect("del json");
        assert_eq!(del["removed"], true);

        // 4. Hermes Memory files + entries + hybrid search + delete
        let entry: Value = http
            .post(format!("{base}/api/memory/entries"))
            .json(&json!({
                "layer": "core",
                "title": "Daemon Port",
                "content": "sonic-agentd binds 127.0.0.1:11436 by default",
                "tags": ["daemon", "http"],
                "pinned": true
            }))
            .send()
            .await
            .expect("add mem")
            .json()
            .await
            .expect("mem json");
        let mem_id = entry["id"].as_str().expect("mem id").to_owned();

        let mem_search: Value = http
            .get(format!("{base}/api/memory/search?q=11436+daemon"))
            .send()
            .await
            .expect("mem search")
            .json()
            .await
            .expect("mem search json");
        assert!(!mem_search["hits"].as_array().expect("hits").is_empty());

        let mem_del = http
            .delete(format!("{base}/api/memory/entries/{mem_id}"))
            .send()
            .await
            .expect("mem del");
        assert_eq!(mem_del.status(), StatusCode::OK);

        // 5. Context Manager append -> pin -> fork -> compact -> rewind
        let m1: Value = http
            .post(format!("{base}/api/context/message"))
            .json(&json!({ "role": "user", "content": "Hello Sonic", "checkpoint_label": "cp1" }))
            .send()
            .await
            .expect("ctx msg1")
            .json()
            .await
            .expect("ctx msg1 json");
        let n1 = m1["node_id"].as_str().expect("n1").to_owned();
        let _ = http
            .post(format!("{base}/api/context/message"))
            .json(&json!({ "role": "assistant", "content": "Hi there!" }))
            .send()
            .await
            .expect("ctx msg2");

        let pinned: Value = http
            .post(format!("{base}/api/context/pin"))
            .json(&json!({ "node_id": n1, "pinned": true }))
            .send()
            .await
            .expect("pin")
            .json()
            .await
            .expect("pin json");
        assert_eq!(pinned["pinned"], true);

        let forked: Value = http
            .post(format!("{base}/api/context/fork"))
            .json(&json!({ "branch_name": "alt", "from_node_id": n1 }))
            .send()
            .await
            .expect("fork")
            .json()
            .await
            .expect("fork json");
        assert_eq!(forked["active_branch"], "alt");

        let rewound: Value = http
            .post(format!("{base}/api/context/rewind"))
            .json(&json!({ "node_id": n1 }))
            .send()
            .await
            .expect("rewind")
            .json()
            .await
            .expect("rewind json");
        assert_eq!(rewound["active_head_id"], n1);

        // 6. Skills create -> toggle -> distill
        let skill: Value = http
            .post(format!("{base}/api/skills"))
            .json(&json!({
                "name": "daemon-verify",
                "description": "Verify daemon endpoints",
                "body": "Run cargo test --workspace",
                "tags": ["rust"]
            }))
            .send()
            .await
            .expect("create skill")
            .json()
            .await
            .expect("skill json");
        assert_eq!(skill["id"], "daemon-verify");

        let toggled: Value = http
            .post(format!("{base}/api/skills/toggle"))
            .json(&json!({ "id": "daemon-verify", "enabled": false }))
            .send()
            .await
            .expect("toggle skill")
            .json()
            .await
            .expect("toggle json");
        assert_eq!(toggled["enabled"], false);

        // 7. Sandbox policy + exec
        let policy: Value = http
            .get(format!("{base}/api/sandbox/policy"))
            .send()
            .await
            .expect("policy")
            .json()
            .await
            .expect("policy json");
        assert_eq!(policy["approval_mode"], "full_auto");

        let exec_out: Value = http
            .post(format!("{base}/api/sandbox/exec"))
            .json(&json!({ "shell_command": "echo sonic_daemon_ok" }))
            .send()
            .await
            .expect("sandbox exec")
            .json()
            .await
            .expect("exec json");
        assert_eq!(exec_out["exit_code"], 0);
        assert!(
            exec_out["stdout"]
                .as_str()
                .unwrap_or("")
                .contains("sonic_daemon_ok")
        );

        // 8. Cron create -> toggle -> run
        let job: Value = http
            .post(format!("{base}/api/cron/jobs"))
            .json(&json!({
                "name": "nightly-check",
                "cron_expr": "*/10 * * * *",
                "prompt": "Check workspace status"
            }))
            .send()
            .await
            .expect("cron create")
            .json()
            .await
            .expect("cron json");
        let job_id = job["id"].as_str().expect("job id").to_owned();

        let job_run: Value = http
            .post(format!("{base}/api/cron/jobs/{job_id}/run"))
            .send()
            .await
            .expect("cron run")
            .json()
            .await
            .expect("cron run json");
        assert_eq!(job_run["status"], "success");

        // 9. Extensibility: state, ui.set_theme, rhai-eval, AND live SSE stream!
        let mut sse_resp = http
            .get(format!("{base}/api/ext/events"))
            .send()
            .await
            .expect("open ext sse");
        assert_eq!(sse_resp.status(), StatusCode::OK);
        let first_chunk = sse_resp
            .chunk()
            .await
            .expect("sse chunk 1")
            .expect("some bytes");
        assert!(String::from_utf8_lossy(&first_chunk).contains("subscribed"));

        let theme_res: Value = http
            .post(format!("{base}/api/ext/ui-tool"))
            .json(&json!({
                "tool": "ui.set_theme",
                "arguments": { "theme_id": "phosphor-amber" }
            }))
            .send()
            .await
            .expect("ui.set_theme")
            .json()
            .await
            .expect("theme json");
        assert_eq!(theme_res["success"], true);

        let second_chunk = tokio::time::timeout(Duration::from_secs(3), sse_resp.chunk())
            .await
            .expect("sse timeout")
            .expect("sse chunk 2")
            .expect("some bytes");
        let sse_text = String::from_utf8_lossy(&second_chunk);
        assert!(
            sse_text.contains("phosphor-amber"),
            "expected SSE event for theme change, got: {sse_text}"
        );

        let rhai_res: Value = http
            .post(format!("{base}/api/ext/rhai-eval"))
            .json(&json!({
                "script": r#"card("Live Card", [text("hello from rhai")])"#,
                "panel_id": "rhai-panel",
                "panel_title": "Rhai Panel"
            }))
            .send()
            .await
            .expect("rhai eval")
            .json()
            .await
            .expect("rhai json");
        assert_eq!(rhai_res["success"], true);
        assert_eq!(rhai_res["data"]["mounted_panel_id"], "rhai-panel");

        // 10. Benchmarks report parsed from docs/BENCHMARKS.md + docs/OPTIMIZATION_LOG.md
        let bench: Value = http
            .get(format!("{base}/api/benchmarks"))
            .send()
            .await
            .expect("benchmarks")
            .json()
            .await
            .expect("bench json");
        assert!(!bench["head_to_head"].as_array().expect("h2h").is_empty());
        assert_eq!(bench["memory_tiers"].as_array().expect("tiers").len(), 4);
        assert!(!bench["iterations"].as_array().expect("iters").is_empty());

        server_handle.abort();
        state.shutdown().await;
        let _ = std::fs::remove_dir_all(&ws);
        let _ = std::fs::remove_dir_all(&data_dir);
        let _ = std::fs::remove_dir_all(&local_models_dir);
    }

    #[tokio::test]
    async fn federated_four_source_http_adapters_and_download_controls_work_end_to_end() {
        let mock_upstreams = Router::new()
            .route(
                "/api/models",
                get(|| async {
                    axum::Json(json!([{
                        "id": "unsloth/gemma-4-E4B-it-GGUF",
                        "downloads": 123456,
                        "likes": 456,
                        "tags": ["gguf", "gemma4", "license:apache-2.0"],
                        "pipeline_tag": "text-generation"
                    }]))
                }),
            )
            .route(
                "/api/models/unsloth/gemma-4-E4B-it-GGUF/tree/main",
                get(|| async {
                    axum::Json(json!([
                        {
                            "type": "file",
                            "path": "gemma-4-E4B-Q4_K_M.gguf",
                            "size": 5302272352u64,
                            "lfs": {"oid": "1111111111111111111111111111111111111111111111111111111111111111", "size": 5302272352u64}
                        }
                    ]))
                }),
            )
            .route(
                "/api/v1/repos",
                get(|| async {
                    axum::Json(json!({
                        "items": [{
                            "seeder_count": 25,
                            "health": "immortal",
                            "verified_org": true,
                            "min_quant_bytes": 5302272352u64,
                            "manifest": {
                                "repo_id": "ggml-org/gemma-4-E4B-GGUF",
                                "revision": "abc123",
                                "license": "apache-2.0",
                                "tags": ["gguf"],
                                "total_size_bytes": 5302272352u64,
                                "magnet_uri": "magnet:?xt=urn:btmh:1220abcd",
                                "webseeds": ["https://openface.co/ws/model/ggml-org/gemma-4-E4B-GGUF/abc123/"],
                                "files": [{"path": "gemma-4-Q4_K.gguf", "size_bytes": 5302272352u64, "sha256": "abcd", "format": "gguf"}]
                            }
                        }]
                    }))
                }),
            )
            .route(
                "/api/v1/stats",
                get(|| async {
                    axum::Json(json!({ "total_repos": 2922, "immortal_count": 37, "active_swarm_seeders": 2134 }))
                }),
            )
            .route(
                "/api/home",
                get(|| async {
                    axum::Json(json!({
                        "makers": [{
                            "id": "pf/gemma-4-E4B-GGUF",
                            "author": "pf",
                            "name": "gemma-4-E4B-GGUF",
                            "format": "GGUF",
                            "sizeBytes": 5302272352u64,
                            "seed": 12,
                            "leech": 2,
                            "seeded": true
                        }]
                    }))
                }),
            )
            .route(
                "/api/swarm/categories",
                get(|| async { axum::Json(json!([])) }),
            )
            .route(
                "/api/models/pf/gemma-4-E4B-GGUF/detail",
                get(|| async {
                    axum::Json(json!({
                        "model": {
                            "id": "pf/gemma-4-E4B-GGUF",
                            "files": [{"path": "gemma-4-Q4_K.gguf", "size": 5302272352u64, "sha256": "9999"}]
                        }
                    }))
                }),
            )
            .route(
                "/api/models/pf/gemma-4-E4B-GGUF/swarms",
                get(|| async {
                    axum::Json(json!([{
                        "id": "sw1",
                        "revision": "rev1",
                        "magnet": "magnet:?xt=urn:btih:123&ws=https%3A%2F%2Fpirateface.co%2Fapi%2Fws%2Fpf%2Fgemma-4-E4B-GGUF%2Frev1%2F",
                        "infohash": "123",
                        "seeders": 12
                    }]))
                }),
            )
            .route(
                "/api/torrents",
                get(|| async {
                    axum::Json(json!({
                        "repoId": "pf/gemma-4-E4B-GGUF",
                        "seeders": 12,
                        "files": [{"path": "gemma-4-Q4_K.gguf", "sha256": "9999"}]
                    }))
                }),
            )
            .route(
                "/api/v1/search",
                get(|| async {
                    axum::Json(json!({
                        "rows": [{
                            "id": "hb-gemma-4",
                            "repo": "hb/gemma-4-E4B-GGUF",
                            "owner": "hb",
                            "name": "gemma-4-E4B-GGUF",
                            "formats": ["gguf"],
                            "downloadCount": 900,
                            "stars": 50,
                            "sizeBytes": 5302272352u64,
                            "defaultDownloadBytes": 5302272352u64,
                            "verificationStatus": "verified",
                            "scanStatus": "clean"
                        }]
                    }))
                }),
            )
            .route(
                "/api/v1/artifacts/hb-gemma-4/download-plan",
                get(|| async {
                    axum::Json(json!({
                        "files": [{
                            "path": "gemma-4-Q4_K.gguf",
                            "sizeBytes": 5302272352u64,
                            "sha256": "feedface",
                            "verifiedDownloadUrl": "https://huggingbay.xyz/api/downloads/hb-gemma-4/gemma-4-Q4_K.gguf/verified?receipt=r1"
                        }]
                    }))
                }),
            );

        let mock_listener = TcpListener::bind("127.0.0.1:0").await.expect("bind mock");
        let mock_addr = mock_listener.local_addr().expect("mock addr");
        let mock_handle = tokio::spawn(async move {
            let _ = axum::serve(mock_listener, mock_upstreams).await;
        });
        let mock_base = format!("http://{mock_addr}");

        let ws = temp_dir("fed_ws");
        let data_dir = temp_dir("fed_data");
        let config = DaemonConfig {
            workspace_root: ws.clone(),
            data_dir: data_dir.clone(),
            local_model_dirs: Vec::new(),
            catalog_endpoints: CatalogEndpoints {
                huggingface_base: mock_base.clone(),
                openface_base: mock_base.clone(),
                pirateface_base: mock_base.clone(),
                huggingbay_base: mock_base.clone(),
            },
            hardware: HardwareProfile::default(),
            enable_hot_reload: false,
            enable_cron_loop: false,
            default_approval_mode: ApprovalMode::AutoSafe,
        };
        let state = DaemonState::initialize(config).expect("init fed state");
        let (addr, srv_handle) = spawn_ephemeral_server(Arc::clone(&state))
            .await
            .expect("spawn fed server");
        let base = format!("http://{addr}");
        let http = reqwest::Client::new();

        // Federated search across all 4 remote sources
        let all: Value = http
            .get(format!(
                "{base}/api/models/search?source=all&q=gemma&format=gguf&limit=10"
            ))
            .send()
            .await
            .expect("fed search")
            .json()
            .await
            .expect("fed json");
        assert_eq!(all["total"], 4);
        assert!(all["source_errors"].as_array().expect("errs").is_empty());

        // Per-source file listing for all 4 remote sources
        for (src, repo, extra) in [
            ("huggingface", "unsloth/gemma-4-E4B-it-GGUF", ""),
            ("openface", "ggml-org/gemma-4-E4B-GGUF", ""),
            ("pirateface", "pf/gemma-4-E4B-GGUF", ""),
            (
                "huggingbay",
                "hb/gemma-4-E4B-GGUF",
                "&artifact_id=hb-gemma-4",
            ),
        ] {
            let files: Value = http
                .get(format!(
                    "{base}/api/models/files?source={src}&repo={repo}{extra}"
                ))
                .send()
                .await
                .expect("fetch files")
                .json()
                .await
                .expect("files json");
            assert_eq!(
                files["files"].as_array().expect("files arr").len(),
                1,
                "source {src} should return 1 file"
            );
        }

        // OpenFace stats endpoint
        let stats: Value = http
            .get(format!("{base}/api/models/openface/stats"))
            .send()
            .await
            .expect("of stats")
            .json()
            .await
            .expect("stats json");
        assert_eq!(stats["total_repos"], 2922);

        // Register panel via ui.register_panel and dispatch action via /api/ext/action
        let reg: Value = http
            .post(format!("{base}/api/ext/ui-tool"))
            .json(&json!({
                "tool": "ui.register_panel",
                "arguments": {
                    "panel_id": "quick-actions",
                    "title": "Quick Actions",
                    "slot": "inspector",
                    "root": {
                        "kind": "button",
                        "label": "Run Audit",
                        "action_id": "run_audit",
                        "payload": { "emit_prompt": "Audit the workspace" }
                    }
                }
            }))
            .send()
            .await
            .expect("register panel")
            .json()
            .await
            .expect("reg json");
        assert_eq!(reg["success"], true);

        let act: Value = http
            .post(format!("{base}/api/ext/action"))
            .json(&json!({
                "panel_id": "quick-actions",
                "action_id": "run_audit"
            }))
            .send()
            .await
            .expect("dispatch action")
            .json()
            .await
            .expect("act json");
        assert_eq!(act["result"]["effects"][0]["effect"], "emit_prompt");
        assert_eq!(act["result"]["effects"][0]["prompt"], "Audit the workspace");

        srv_handle.abort();
        mock_handle.abort();
        state.shutdown().await;
        let _ = std::fs::remove_dir_all(&ws);
        let _ = std::fs::remove_dir_all(&data_dir);
    }
}
