//! Sonic headless CLI (`sonic`) — doctor, micro-benchmarks, skills.sh parity,
//! 15-agent swarm tools, managed LSPs, 32 code checkers, per-session sandbox, and inbox sessions.

pub mod bench;
pub mod commands;
pub mod doctor;

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use thiserror::Error;

use crate::commands::{
    CheckOptions, ConfigCommand, LspCommand, ProjectsCommand, SandboxCommand, SandboxProfileArg,
    SessionsCommand, SkillsCommand, SwarmCommand, run_check_command, run_config_command,
    run_headless_turn, run_lsp_command, run_projects_command, run_sandbox_command,
    run_sessions_command, run_skills_command, run_swarm_command,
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

/// Top-level `sonic` CLI argument parser.
#[derive(Debug, Parser)]
#[command(
    name = "sonic",
    version = env!("CARGO_PKG_VERSION"),
    about = "Sonic — Local-first native agentic coding harness CLI"
)]
pub struct Cli {
    /// Override workspace root directory (defaults to current working directory).
    #[arg(long, global = true)]
    pub workspace: Option<PathBuf>,

    /// Override home directory (useful for isolated skills/config environments).
    #[arg(long, global = true)]
    pub home: Option<PathBuf>,

    /// Override Inbox SQLite database path for `sonic sessions`.
    #[arg(long, global = true)]
    pub inbox_db: Option<PathBuf>,

    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Inspect host environment, toolchains, 20 LSP servers, 32 checkers, and local runtimes.
    Doctor {
        #[arg(long)]
        json: bool,
    },
    /// Run Sonic harness micro-benchmarks and enforce performance budgets.
    Bench {
        #[arg(long)]
        json: bool,
        #[arg(long = "check-budgets")]
        check_budgets: bool,
    },
    /// Manage SKILL.md skills with full skills.sh / npx skills parity.
    Skills {
        #[command(subcommand)]
        command: SkillsCommand,
    },
    /// Inspect the 15-agent swarm roster, presets, or run a structured debate.
    Swarm {
        #[command(subcommand)]
        command: SwarmCommand,
    },
    /// Manage built-in language servers and fallback symbol outlines.
    Lsp {
        #[command(subcommand)]
        command: LspCommand,
    },
    /// Run parallel code checkers, linters, formatters, and security scanners.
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
    /// Inspect per-session sandbox profiles, capabilities, and hash-chained audit logs.
    Sandbox {
        #[command(subcommand)]
        command: SandboxCommand,
    },
    /// Manage Inbox Sidebar-V2 sessions persisted in SQLite WAL (`inbox.db`).
    Sessions {
        #[command(subcommand)]
        command: SessionsCommand,
    },
    /// Read and update local LLM performance & runtime sandbox settings (`~/.sonic/config.toml`).
    Config {
        #[command(subcommand)]
        command: ConfigCommand,
    },
    /// Manage registered local project directories and per-project sandbox overrides.
    Projects {
        #[command(subcommand)]
        command: ProjectsCommand,
    },
    /// Execute a headless local agent turn (or structured offline summary when offline).
    Run {
        prompt: String,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, value_enum)]
        sandbox: Option<SandboxProfileArg>,
        #[arg(long)]
        json: bool,
    },
}

/// Dispatches a parsed `Cli` invocation.
pub async fn run_cli(cli: Cli) -> Result<(), CliError> {
    let workspace = match cli.workspace {
        Some(ws) => ws,
        None => std::env::current_dir()?,
    };

    match cli.command {
        Command::Doctor { json } => doctor::run_doctor(&workspace, json).await,
        Command::Bench {
            json,
            check_budgets,
        } => bench::run_bench(json, check_budgets),
        Command::Skills { command } => run_skills_command(&workspace, cli.home, command).await,
        Command::Swarm { command } => run_swarm_command(command).await,
        Command::Lsp { command } => run_lsp_command(&workspace, command).await,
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
        Command::Sandbox { command } => run_sandbox_command(&workspace, command),
        Command::Sessions { command } => run_sessions_command(&workspace, cli.inbox_db, command),
        Command::Config { command } => run_config_command(&workspace, cli.home, command),
        Command::Projects { command } => run_projects_command(&workspace, cli.home, command),
        Command::Run {
            prompt,
            model,
            sandbox,
            json,
        } => run_headless_turn(&workspace, &prompt, model.as_deref(), sandbox, json).await,
    }
}
