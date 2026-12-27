//! Unified single binary (`sonic` / `sonic.exe`):
//! - Defaults to the interactive local CLI engine when launched with no subcommand
//! - `sonic desktop` launches the native GPU-rendered desktop workstation
//! - `sonic benchmark` runs local speed & memory benchmarks
//! - `sonic models` provides plain-English model install, load, swap, unload, and memory/offload controls
//! - `sonic serve` runs the local-only background server (`127.0.0.1:11436`)
//! - `sonic settings`, `sonic folders`, `sonic safety`, `sonic check`, `sonic doctor`, etc.

pub mod bench;
pub mod commands;
pub mod doctor;

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use thiserror::Error;

use crate::commands::{
    CheckOptions, ConfigCommand, LspCommand, ModelsCommand, ProjectsCommand, SandboxCommand,
    SandboxProfileArg, SessionsCommand, SkillsCommand, SwarmCommand, run_check_command,
    run_config_command, run_headless_turn, run_interactive_cli_engine, run_lsp_command,
    run_models_command, run_projects_command, run_sandbox_command, run_sessions_command,
    run_skills_command, run_swarm_command,
};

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
                model.as_deref(),
                sandbox,
                enable_thinking,
                json,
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
    }
}
