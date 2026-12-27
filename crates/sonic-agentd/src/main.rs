//! `sonic-agentd` binary entrypoint — local HTTP/JSON + SSE backend daemon for Sonic Studio.

use std::net::SocketAddr;
use std::path::PathBuf;

use sonic_agentd::{DaemonConfig, DaemonState, build_router};
use tokio::net::TcpListener;
use tracing_subscriber::EnvFilter;

fn print_help() {
    println!(
        "sonic-agentd {} — Sonic local agent & desktop harness daemon\n\n\
         USAGE:\n  sonic-agentd [--host 127.0.0.1] [--port 11436] [--workspace <dir>] [--data-dir <dir>]\n\n\
         OPTIONS:\n  -V, --version          Print version information and exit\n  \
         -h, --help             Print help information and exit\n  \
         --host <addr>          Bind address (default: 127.0.0.1)\n  \
         --port <port>          Bind port (default: 11436)\n  \
         --workspace <dir>      Workspace directory (default: current directory)\n  \
         --data-dir <dir>       Daemon data directory (default: ~/.sonic)",
        env!("CARGO_PKG_VERSION")
    );
}

#[tokio::main]
async fn main() {
    // Handle --version / -V and --help / -h immediately before starting tracing or daemon state.
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--version" | "-V" => {
                println!("sonic-agentd {}", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--help" | "-h" => {
                print_help();
                return;
            }
            _ => {}
        }
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("sonic_agentd=info,info")),
        )
        .init();

    if let Err(err) = run().await {
        tracing::error!("sonic-agentd fatal error: {err}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut host = "127.0.0.1".to_owned();
    let mut port: u16 = 11436;
    let mut workspace: Option<PathBuf> = None;
    let mut data_dir: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--host" => {
                if let Some(val) = args.next() {
                    host = val;
                }
            }
            "--port" => {
                if let Some(val) = args.next() {
                    port = val.parse()?;
                }
            }
            "--workspace" => {
                if let Some(val) = args.next() {
                    workspace = Some(PathBuf::from(val));
                }
            }
            "--data-dir" => {
                if let Some(val) = args.next() {
                    data_dir = Some(PathBuf::from(val));
                }
            }
            "--version" | "-V" => {
                println!("sonic-agentd {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            "--help" | "-h" => {
                print_help();
                return Ok(());
            }
            other => {
                tracing::warn!("ignoring unrecognized CLI flag '{other}'");
            }
        }
    }

    let workspace_root = match workspace {
        Some(p) => p,
        None => std::env::current_dir()?,
    };
    let mut config = DaemonConfig::for_workspace(workspace_root);
    if let Some(dir) = data_dir {
        config.data_dir = dir;
    }

    let state = DaemonState::initialize(config)?;
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(
        "sonic-agentd listening on http://{} (workspace: {})",
        listener.local_addr()?,
        state.workspace_root.display()
    );

    let router = build_router(state.clone());
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("received shutdown signal, stopping sonic-agentd");
        })
        .await?;

    state.shutdown().await;
    Ok(())
}
