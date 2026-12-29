//! Unified single binary (`sonic` / `sonic.exe`):
//! - Defaults to the interactive local CLI engine when launched with no subcommand
//! - `sonic desktop` launches the native GPU-rendered desktop workstation
//! - `sonic benchmark` runs local speed & memory benchmarks
//! - `sonic models` provides plain-English model install, load, swap, unload, and memory/offload controls
//! - `sonic serve` runs the local-only background server (`127.0.0.1:11436`)
//! - `sonic settings`, `sonic folders`, `sonic safety`, `sonic check`, `sonic doctor`, etc.

pub mod acp;
pub mod bench;
pub mod commands;
pub mod doctor;
pub mod ops_commands;
pub mod tui;

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use thiserror::Error;

use crate::acp::{AcpConfig, run_acp_stdio};
use crate::commands::{
    CheckOptions, ConfigCommand, HeadlessTurnOptions, LspCommand, ModelsCommand, ProjectsCommand,
    SandboxCommand, SandboxProfileArg, SessionsCommand, SkillsCommand, SwarmCommand,
    run_check_command, run_config_command, run_headless_turn, run_interactive_cli_engine,
    run_lsp_command, run_models_command, run_projects_command, run_sandbox_command,
    run_sessions_command, run_skills_command, run_swarm_command,
};
use crate::ops_commands::{
    AutotuneOptions, ConvertOptions, ConvertProfileArg, DebugCommand, McpCommand, MemoryCommand,
    PermissionsCommand, ServiceCommand, SessionCommand, run_autotune_command, run_convert_command,
    run_debug_command, run_mcp_command, run_memory_command, run_permissions_command,
    run_service_command, run_session_command, run_stats_command,
};
use crate::tui::{TuiOptions, run_tui};

/// Unified error type returned by CLI subcommands.
#[derive(Debug, Error)]
pub enum CliError {
    #[error("{0}")]
    Message(String),

    #[error("performance budget exceeded: {0}")]
    BudgetExceeded(String),

    #[error("agent error: {0}")]
    Agent(#[from] sonic_agent::AgentError),

    #[error("sandbox error: {0}")]
    Sandbox(#[from] sonic_sandbox::SandboxError),

    #[error("LSP error: {0}")]
    Lsp(#[from] sonic_lsp::LspError),

    #[error("checker error: {0}")]
    Checker(#[from] sonic_checkers::CheckerError),

    #[error("protocol error: {0}")]
    Protocol(#[from] sonic_protocol::ProtocolError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

/// Top-level `sonic` unified CLI parser (single binary for CLI, Desktop GUI, Server, and Benchmarks).
#[derive(Debug, Parser)]
#[command(
    name = "sonic",
    version = env!("CARGO_PKG_VERSION"),
    about = "Sonic — Local AI coding engine (runs in CLI by default, with desktop, benchmark, and model tools)"
)]
pub struct Cli {
    /// Use a specific project folder (defaults to the current directory).
    #[arg(long, alias = "folder", global = true)]
    pub workspace: Option<PathBuf>,

    /// Override home directory (useful for isolated settings/skills environments).
    #[arg(long, global = true)]
    pub home: Option<PathBuf>,

    /// Override Inbox SQLite database path for `sonic sessions`.
    #[arg(long, global = true)]
    pub inbox_db: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Open the Sonic desktop app (native GPU workstation).
    #[command(visible_aliases = ["gui", "ui", "app"])]
    Desktop {
        /// Run a quick headless health check of themes, layout, and sandbox without opening a window.
        #[arg(long, alias = "headless-check")]
        check: bool,
        /// Render a 1440x900 headless PNG snapshot to this path and exit.
        #[arg(long)]
        screenshot: Option<PathBuf>,
        /// Optional named scene when capturing a screenshot (e.g. reference, settings, light).
        #[arg(long)]
        scene: Option<String>,
    },
    /// Find, install, load, swap, unload, and control memory/offloading for local AI models.
    #[command(visible_aliases = ["model"])]
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    /// Run Sonic speed and memory benchmarks.
    #[command(visible_aliases = ["bench"])]
    Benchmark {
        #[arg(long)]
        json: bool,
        #[arg(long = "check-budgets")]
        check_budgets: bool,
    },
    /// Start the local background server (127.0.0.1 only) for the desktop app and tools.
    #[command(visible_aliases = ["daemon", "server", "engine"])]
    Serve {
        /// Local address to listen on (must stay local loopback).
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Local port to listen on.
        #[arg(long, default_value_t = 11436)]
        port: u16,
        /// Optional data directory override (default: ~/.sonic).
        #[arg(long)]
        data_dir: Option<PathBuf>,
    },
    /// View or change simple plain-English settings (speed, memory, safety, folders).
    #[command(visible_aliases = ["config"])]
    Settings {
        #[command(subcommand)]
        command: ConfigCommand,
    },
    /// Manage project folders and per-folder safety rules.
    #[command(visible_aliases = ["projects"])]
    Folders {
        #[command(subcommand)]
        command: ProjectsCommand,
    },
    /// Inspect safety profiles, sandbox permissions, and activity audit logs.
    #[command(visible_aliases = ["sandbox"])]
    Safety {
        #[command(subcommand)]
        command: SandboxCommand,
    },
    /// Ask the local engine a single question or run a one-shot coding task.
    Run {
        prompt: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, alias = "safety", value_enum)]
        sandbox: Option<SandboxProfileArg>,
        /// Enable model thinking / reasoning mode (default: off).
        #[arg(long, conflicts_with = "no_thinking")]
        thinking: bool,
        /// Explicitly disable model thinking / reasoning mode (default).
        #[arg(long = "no-thinking", conflicts_with = "thinking")]
        no_thinking: bool,
        /// Attach one or more local image files (PNG/JPEG/WebP/PPM) for Vision models.
        #[arg(long = "image")]
        images: Vec<PathBuf>,
        /// Stop sequences (repeatable, up to 8) forwarded to `/v1/chat/completions`.
        #[arg(long = "stop")]
        stop: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Check system health, GPU, language servers, checkers, and local runtimes.
    Doctor {
        #[arg(long)]
        json: bool,
    },
    /// Run code checkers, linters, formatters, and auto-fixes.
    Check {
        paths: Vec<PathBuf>,
        #[arg(long = "checker")]
        checkers: Vec<String>,
        #[arg(long)]
        fix: bool,
        #[arg(long)]
        delta: bool,
        #[arg(long)]
        ci: bool,
        #[arg(long)]
        json: bool,
    },
    /// Manage SKILL.md skills with full skills.sh parity.
    Skills {
        #[command(subcommand)]
        command: SkillsCommand,
    },
    /// Inspect the 15-agent helper roster, presets, or run a structured debate.
    Swarm {
        #[command(subcommand)]
        command: SwarmCommand,
    },
    /// Manage built-in language servers and symbol outlines.
    Lsp {
        #[command(subcommand)]
        command: LspCommand,
    },
    /// Manage saved chat sessions in the local inbox database.
    Sessions {
        #[command(subcommand)]
        command: SessionsCommand,
    },
    /// Run the Agent Client Protocol (ACP) JSON-RPC 2.0 server over stdio.
    Acp {
        /// Default local model name used for new ACP sessions.
        #[arg(long)]
        model: Option<String>,
        /// Loopback URL for local `sonic-server` (default: http://127.0.0.1:11435).
        #[arg(long = "server-url")]
        server_url: Option<String>,
    },
    /// Launch the interactive local Terminal UI / rich REPL with streaming tok/s & slash commands.
    Tui {
        /// Local model name to use in this TUI session.
        #[arg(long)]
        model: Option<String>,
        /// Context window size in K tokens (e.g. 128) or total tokens (e.g. 131072).
        #[arg(long)]
        ctx: Option<u32>,
        /// Enable model thinking / reasoning mode.
        #[arg(long, conflicts_with = "no_thinking")]
        thinking: bool,
        /// Disable model thinking / reasoning mode (default).
        #[arg(long = "no-thinking", conflicts_with = "thinking")]
        no_thinking: bool,
        /// Loopback URL for local `sonic-server` (default: http://127.0.0.1:11435).
        #[arg(long = "server-url")]
        server_url: Option<String>,
    },
    /// Probe, start, stop, or restart local loopback `sonic-server` and `sonic-agentd`.
    Service {
        #[command(subcommand)]
        command: ServiceCommand,
    },
    /// List, search, export, import, or delete local sessions in `~/.sonic/sessions.json`.
    Session {
        #[command(subcommand)]
        command: SessionCommand,
    },
    /// Manage local loopback HTTP and stdio MCP servers in `~/.sonic/config.toml`.
    Mcp {
        #[command(subcommand)]
        command: McpCommand,
    },
    /// Inspect or edit guarded Hermes memory (`~/.sonic/MEMORY.md` and `~/.sonic/USER.md`).
    Memory {
        #[command(subcommand)]
        command: MemoryCommand,
    },
    /// Show aggregate local usage, token counts, tool success rate, and tok/s statistics.
    Stats {
        #[arg(long)]
        json: bool,
    },
    /// Inspect redacted config, canonical Sonic paths, built-in agents, or test secret redaction.
    Debug {
        #[command(subcommand)]
        command: DebugCommand,
    },
    /// Inspect a local `.sonic`/`.gguf`/Safetensors model + GPU and compute/apply optimal CUDA & sampling defaults.
    Autotune {
        /// Path to a local `.sonic`/`.gguf` file or Safetensors model directory.
        model_path: PathBuf,
        /// Target context window in K tokens (e.g. 128) or total tokens (e.g. 131072).
        #[arg(long)]
        ctx: Option<u32>,
        /// Include companion vision projector (`mmproj`) in VRAM budget.
        #[arg(long)]
        vision: bool,
        /// Disable companion MTP-Tree speculative drafter even when present.
        #[arg(long = "no-mtp")]
        no_mtp: bool,
        /// Write the recommended CUDA and sampling defaults into `~/.sonic/config.toml`.
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect, test, and manage 50x Permission Engine rules (`~/.sonic/permissions.toml`).
    #[command(visible_aliases = ["perm", "perms"])]
    Permissions {
        #[command(subcommand)]
        command: PermissionsCommand,
    },
    /// Convert a `.gguf` model into zero-copy 4 KiB-aligned `.sonic` (`SNCM v1`) CUDA format.
    Convert {
        /// Path to source `.gguf` model file.
        input: PathBuf,
        /// Path to destination `.sonic` file.
        output: PathBuf,
        /// Mixed-bit packing profile (`lossless`, `balanced`, `turbo`, `muse-q2`, `muse-hyper`, or `muse-vq8`).
        #[arg(long, value_enum, default_value_t = ConvertProfileArg::Balanced)]
        profile: ConvertProfileArg,
        /// Verify all tensor CRC32 checksums and embedded tokenizer after conversion.
        #[arg(long)]
        verify: bool,
        /// Force CPU-only quantization path instead of GPU-assisted packing.
        #[arg(long)]
        cpu: bool,
        /// Reduce converter progress output.
        #[arg(long)]
        quiet: bool,
    },
}

/// Executes `sonic desktop` synchronously on the main OS thread.
pub fn run_desktop_sync(
    check: bool,
    screenshot: Option<PathBuf>,
    scene: Option<String>,
) -> Result<(), CliError> {
    if check {
        let report = sonic_desktop::run_headless_check().map_err(CliError::Message)?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    if let Some(path) = screenshot {
        sonic_desktop::render_headless_screenshot_scene(&path, scene.as_deref())
            .map_err(CliError::Message)?;
        println!("wrote screenshot: {}", path.display());
        return Ok(());
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("sonic_desktop=info,info")),
        )
        .init();
    sonic_desktop::launch_desktop_gui();
    Ok(())
}

/// Dispatches a parsed `Cli` invocation.
pub async fn run_cli(cli: Cli) -> Result<(), CliError> {
    let workspace = match cli.workspace {
        Some(ws) => ws,
        None => std::env::current_dir()?,
    };

    let Some(command) = cli.command else {
        return run_interactive_cli_engine(&workspace, cli.home).await;
    };

    match command {
        Command::Desktop {
            check,
            screenshot,
            scene,
        } => run_desktop_sync(check, screenshot, scene),
        Command::Models { command } => run_models_command(&workspace, cli.home, command).await,
        Command::Benchmark {
            json,
            check_budgets,
        } => bench::run_bench(json, check_budgets),
        Command::Serve {
            host,
            port,
            data_dir,
        } => {
            if !matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1") {
                return Err(CliError::Message(format!(
                    "refusing non-local host `{host}`; Sonic only binds to local loopback (127.0.0.1)"
                )));
            }
            let _ = tracing_subscriber::fmt()
                .with_env_filter(
                    tracing_subscriber::EnvFilter::try_from_default_env()
                        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("sonic=info,info")),
                )
                .try_init();
            sonic_agentd::run_daemon(&host, port, workspace, data_dir)
                .await
                .map_err(|e| CliError::Message(e.to_string()))
        }
        Command::Settings { command } => run_config_command(&workspace, cli.home, command),
        Command::Folders { command } => run_projects_command(&workspace, cli.home, command),
        Command::Safety { command } => run_sandbox_command(&workspace, command),
        Command::Run {
            prompt,
            model,
            sandbox,
            thinking,
            no_thinking,
            images,
            stop,
            json,
        } => {
            let enable_thinking = if thinking {
                Some(true)
            } else if no_thinking {
                Some(false)
            } else {
                None
            };
            run_headless_turn(
                &workspace,
                cli.home.as_deref(),
                &prompt,
                &HeadlessTurnOptions {
                    model: model.as_deref(),
                    sandbox,
                    thinking_override: enable_thinking,
                    images: &images,
                    stop: &stop,
                    json_output: json,
                },
            )
            .await
        }
        Command::Doctor { json } => doctor::run_doctor(&workspace, json).await,
        Command::Check {
            paths,
            checkers,
            fix,
            delta,
            ci,
            json,
        } => {
            run_check_command(
                &workspace,
                CheckOptions {
                    paths,
                    checkers,
                    fix,
                    delta,
                    ci,
                    json,
                },
            )
            .await
        }
        Command::Skills { command } => run_skills_command(&workspace, cli.home, command).await,
        Command::Swarm { command } => run_swarm_command(command).await,
        Command::Lsp { command } => run_lsp_command(&workspace, command).await,
        Command::Sessions { command } => run_sessions_command(&workspace, cli.inbox_db, command),
        Command::Acp { model, server_url } => {
            let mut cfg = AcpConfig::new(workspace, cli.home);
            if let Some(m) = model {
                cfg.default_model = m;
            }
            if let Some(url) = server_url {
                cfg.server_url = url;
            }
            run_acp_stdio(cfg).await
        }
        Command::Tui {
            model,
            ctx,
            thinking,
            no_thinking,
            server_url,
        } => {
            let enable_thinking = if thinking {
                Some(true)
            } else if no_thinking {
                Some(false)
            } else {
                None
            };
            run_tui(TuiOptions {
                workspace,
                home_dir: cli.home,
                model,
                ctx,
                enable_thinking,
                server_url,
            })
            .await
        }
        Command::Service { command } => run_service_command(&workspace, cli.home, command).await,
        Command::Session { command } => run_session_command(&workspace, cli.home, command),
        Command::Mcp { command } => run_mcp_command(&workspace, cli.home, command).await,
        Command::Memory { command } => run_memory_command(cli.home, command),
        Command::Stats { json } => run_stats_command(&workspace, cli.home, json),
        Command::Debug { command } => run_debug_command(&workspace, cli.home, command),
        Command::Autotune {
            model_path,
            ctx,
            vision,
            no_mtp,
            apply,
            json,
        } => run_autotune_command(
            &workspace,
            cli.home,
            AutotuneOptions {
                model_path,
                ctx,
                vision,
                no_mtp,
                apply,
                json_output: json,
            },
        ),
        Command::Permissions { command } => run_permissions_command(&workspace, cli.home, command),
        Command::Convert {
            input,
            output,
            profile,
            verify,
            cpu,
            quiet,
        } => run_convert_command(
            &workspace,
            ConvertOptions {
                input,
                output,
                profile,
                verify,
                cpu,
                quiet,
            },
        ),
    }
}
