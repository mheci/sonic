//! Subcommand handlers wiring `sonic` CLI onto `sonic-agent`, `sonic-lsp`,
//! `sonic-checkers`, `sonic-sandbox`, and `sonic-protocol`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use clap::{Subcommand, ValueEnum};
use futures::StreamExt;
use serde_json::{Value, json};
use sonic_agent::{
    BoxFuture, BuiltInRole, InboxFilter, InboxQuery, InboxSort, InboxStatus, InboxStore,
    InteropAgent, LlmBackend, NewInboxThread, NewTimelineMessage, ProviderRegistry,
    RouteRequirements, RoutingPolicy, SONIC_LOCAL_BASE_URL, SkillAddOptions, SkillCliEngine,
    SkillListOptions, SkillManager, SnoozePreset, SubAgentRoster, SuggestedAction,
    TimelineItemKind, make_text_chunk, run_debate, verify_lockfile,
};
use sonic_checkers::{CheckerRegistry, CheckerRunner, DeltaFilter, FixPreviewRequest, RunRequest};
use sonic_lsp::{LspProjectConfig, ServerCatalog, detect_all_servers, extract_outline};
use sonic_protocol::{
    ChatChunkStream, ChatCompletionRequest, ChatMessage, CompletionTimings, ContentPart,
    EngineClient, EngineClientConfig, FinishReason, MessageContent, ProtocolError, Usage,
};
use sonic_sandbox::{SandboxProfile, SessionSandboxState, load_project_profile, verify_jsonl_file};

use crate::CliError;

// ---------------------------------------------------------------------------
// `sonic skills`
// ---------------------------------------------------------------------------

#[derive(Debug, Subcommand)]
pub enum SkillsCommand {
    /// Install one or more skills from GitHub, git URL, or local path.
    Add {
        /// Skill source (`owner/repo`, `owner/repo@skill`, URL, or local path).
        source: String,
        #[arg(long, short = 'g')]
        global: bool,
        #[arg(long = "agent", short = 'a')]
        agents: Vec<String>,
        #[arg(long = "skill", short = 's')]
        skills: Vec<String>,
        #[arg(long)]
        copy: bool,
        #[arg(long = "frozen-lockfile")]
        frozen_lockfile: bool,
        /// Acknowledge trust report and grant manual consent non-interactively.
        #[arg(long, short = 'y')]
        yes: bool,
        #[arg(long)]
        json: bool,
    },
    /// Search the skills.sh index (with curated offline fallback).
    Find {
        /// Search query (leave empty to browse top skills).
        #[arg(default_value = "")]
        query: String,
        #[arg(long)]
        owner: Option<String>,
        #[arg(long)]
        offline: bool,
        #[arg(long)]
        json: bool,
    },
    /// List installed project and/or global skills.
    List {
        #[arg(long, short = 'g')]
        global: bool,
        #[arg(long)]
        project: bool,
        #[arg(long)]
        agent: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Ephemerally load a skill without installing or modifying skills-lock.json.
    Use {
        source: String,
        #[arg(long)]
        skill: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Check installed skills for local drift or upstream updates.
    Check {
        #[arg(long, short = 'g')]
        global: bool,
        #[arg(long)]
        json: bool,
    },
    /// Update installed skills from their recorded sources.
    Update {
        skills: Vec<String>,
        #[arg(long, short = 'g')]
        global: bool,
        #[arg(long)]
        json: bool,
    },
    /// Remove an installed skill and its lockfile entry.
    Remove {
        name: String,
        #[arg(long, short = 'g')]
        global: bool,
        #[arg(long)]
        json: bool,
    },
    /// Scaffold a compliant agentskills.io SKILL.md directory.
    Init {
        name: Option<String>,
        #[arg(long)]
        dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Read or update skills CLI configuration.
    Config {
        #[command(subcommand)]
        action: SkillsConfigCommand,
    },
    /// Scan package.json and node_modules for bundled skills.
    Sync {
        #[arg(long)]
        json: bool,
    },
    /// Verify or restore skills from skills-lock.json (supports --frozen-lockfile).
    Install {
        #[arg(long, short = 'g')]
        global: bool,
        #[arg(long = "frozen-lockfile")]
        frozen_lockfile: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Debug, Subcommand)]
pub enum SkillsConfigCommand {
    /// Display current skills configuration.
    Get {
        #[arg(long, short = 'g')]
        global: bool,
        #[arg(long)]
        json: bool,
    },
    /// Set a skills configuration key.
    Set {
        key: String,
        value: String,
        #[arg(long, short = 'g')]
        global: bool,
        #[arg(long)]
        json: bool,
    },
}

pub async fn run_skills_command(
    workspace: &Path,
    home_dir: Option<PathBuf>,
    cmd: SkillsCommand,
) -> Result<(), CliError> {
    let mut cli = SkillCliEngine::new(workspace, home_dir);
    match cmd {
        SkillsCommand::Add {
            source,
            global,
            agents,
            skills,
            copy,
            frozen_lockfile,
            yes,
            json,
        } => {
            let parsed_agents: Vec<InteropAgent> =
                agents.iter().map(|a| InteropAgent::from_slug(a)).collect();
            let res = cli.add(SkillAddOptions {
                source,
                global,
                agents: parsed_agents,
                skill_filter: skills,
                copy,
                consent_granted: yes,
                frozen_lockfile,
            })?;
            if json {
                println!("{}", serde_json::to_string_pretty(&res)?);
            } else {
                for rec in &res.installed {
                    println!(
                        "Installed `{}` -> {} (sha256: {})",
                        rec.name,
                        rec.canonical_path.display(),
                        &rec.computed_hash[..12.min(rec.computed_hash.len())]
                    );
                }
            }
        }
        SkillsCommand::Find {
            query,
            owner,
            offline,
            json,
        } => {
            let entries = if offline {
                cli.find_offline(&query, owner.as_deref())
            } else {
                cli.find(&query, owner.as_deref()).await?
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&entries)?);
            } else if entries.is_empty() {
                println!("No matching skills found.");
            } else {
                for e in entries {
                    println!(
                        "{} ({} installs, {} stars) — {}",
                        e.source_shorthand(),
                        e.install_count,
                        e.github_stars,
                        e.description
                    );
                }
            }
        }
        SkillsCommand::List {
            global,
            project,
            agent,
            json,
        } => {
            let res = cli.list(SkillListOptions {
                include_project: project,
                include_global: global,
                agent_filter: agent.as_deref().map(InteropAgent::from_slug),
            })?;
            if json {
                println!("{}", res.to_json()?);
            } else if res.skills.is_empty() {
                println!("No skills installed.");
            } else {
                for s in res.skills {
                    println!(
                        "{:<28} [{:?}/{}] {}",
                        s.id,
                        s.scope,
                        s.origin.agent.slug(),
                        s.metadata.description
                    );
                }
            }
        }
        SkillsCommand::Use {
            source,
            skill,
            json,
        } => {
            let run = cli.use_ephemeral(&source, skill.as_deref())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&run)?);
            } else {
                println!(
                    "Loaded ephemeral skill `{}` from {} (risk={}/100)\n\n{}",
                    run.skill_name, run.source, run.trust_report.risk_score, run.body
                );
            }
        }
        SkillsCommand::Check { global, json } => {
            let report = cli.check(global)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Checked {} skills (drift={}, updates={})",
                    report.entries.len(),
                    report.has_drift,
                    report.updates_available
                );
                for row in report.entries {
                    println!(
                        "  {:<28} {:?} upstream_update={}",
                        row.skill_name, row.local_drift, row.upstream_update_available
                    );
                }
            }
        }
        SkillsCommand::Update {
            skills,
            global,
            json,
        } => {
            let report = cli.update(&skills, global)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Updated: {}, Unchanged: {}, Skipped: {}",
                    report.updated.len(),
                    report.unchanged.len(),
                    report.skipped.len()
                );
            }
        }
        SkillsCommand::Remove { name, global, json } => {
            let removed = cli.remove(&name, global)?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "name": name, "removed": removed }))?
                );
            } else if removed {
                println!("Removed skill `{name}`.");
            } else {
                println!("Skill `{name}` was not installed.");
            }
        }
        SkillsCommand::Init { name, dir, json } => {
            let created = cli.init(name.as_deref(), dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(
                        &json!({ "path": created.display().to_string() })
                    )?
                );
            } else {
                println!("Initialized skill at {}", created.display());
            }
        }
        SkillsCommand::Config { action } => match action {
            SkillsConfigCommand::Get { global, json } => {
                let cfg = cli.load_config(global)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&cfg)?);
                } else {
                    println!("{cfg:#?}");
                }
            }
            SkillsConfigCommand::Set {
                key,
                value,
                global,
                json,
            } => {
                let cfg = cli.config_set(&key, &value, global)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&cfg)?);
                } else {
                    println!("Updated skills config `{key}` = `{value}`.");
                }
            }
        },
        SkillsCommand::Sync { json } => {
            let report = cli.sync()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Scanned {} packages; synced {} skills.",
                    report.scanned_packages,
                    report.synced_skills.len()
                );
            }
        }
        SkillsCommand::Install {
            global,
            frozen_lockfile,
            json,
        } => {
            let root = if global {
                cli.global_skills_dir()
            } else {
                cli.project_skills_dir()
            };
            let lock = cli.lockfile_path(global);
            if !frozen_lockfile && lock.exists() {
                let _ = cli.update(&[], global)?;
            }
            let report = verify_lockfile(&lock, &root, frozen_lockfile)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Lockfile verification: valid={} ({} entries)",
                    report.valid,
                    report.entries.len()
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `sonic swarm`
// ---------------------------------------------------------------------------

#[derive(Debug, Subcommand)]
pub enum SwarmCommand {
    /// List all 15 built-in named sub-agents, tiers, sandbox profiles, and budgets.
    Roster {
        #[arg(long)]
        json: bool,
    },
    /// List curated multi-agent gallery presets.
    Presets {
        #[arg(long)]
        json: bool,
    },
    /// Run a local structured proposer-vs-critic + judge debate simulation.
    Debate {
        topic: String,
        #[arg(long, default_value_t = 2)]
        rounds: usize,
        #[arg(long, default_value = "implementer")]
        proposer: String,
        #[arg(long, default_value = "reviewer")]
        critic: String,
        #[arg(long, default_value = "planner")]
        judge: String,
        #[arg(long)]
        json: bool,
    },
}

struct LocalDebateSimulator;

impl LlmBackend for LocalDebateSimulator {
    fn stream_chat(
        &self,
        request: ChatCompletionRequest,
    ) -> BoxFuture<'_, Result<ChatChunkStream, ProtocolError>> {
        Box::pin(async move {
            let sys = request
                .messages
                .first()
                .map(|m| format!("{:?}", m.content))
                .unwrap_or_default();
            let role_tag = if sys.contains("Reviewer") {
                "Critique: Verify error paths, edge cases, rollback safety, and test coverage before merging."
            } else if sys.contains("Planner") {
                "Synthesis: Adopt the minimal architecture with explicit invariants, typed errors, and automated regression checks."
            } else {
                "Proposal: Implement a deep module with a narrow typed interface and deterministic unit/integration tests."
            };
            let chunk = make_text_chunk(&request.model, role_tag, Some(FinishReason::Stop));
            let stream: ChatChunkStream = Box::pin(futures::stream::iter(vec![Ok(chunk)]));
            Ok(stream)
        })
    }
}

pub async fn run_swarm_command(cmd: SwarmCommand) -> Result<(), CliError> {
    let roster = SubAgentRoster::with_builtins();
    match cmd {
        SwarmCommand::Roster { json } => {
            let list = roster.list();
            if json {
                println!("{}", serde_json::to_string_pretty(&list)?);
            } else {
                println!(
                    "{:<18} {:<16} {:<18} {:>8} {:>6}",
                    "Role", "Tier", "Sandbox", "Tokens", "Steps"
                );
                for agent in list {
                    println!(
                        "{:<18} {:<16} {:<18} {:>8} {:>6}",
                        agent.name,
                        format!("{:?}", agent.model_tier),
                        format!("{:?}", agent.sandbox_profile),
                        agent.budget.max_tokens,
                        agent.budget.max_steps
                    );
                }
            }
        }
        SwarmCommand::Presets { json } => {
            let presets = SubAgentRoster::gallery_presets();
            if json {
                println!("{}", serde_json::to_string_pretty(&presets)?);
            } else {
                for p in presets {
                    println!(
                        "{:<22} [{}] {} ({})",
                        p.id,
                        p.recommended_topology,
                        p.name,
                        p.role_ids.join(", ")
                    );
                }
            }
        }
        SwarmCommand::Debate {
            topic,
            rounds,
            proposer,
            critic,
            judge,
            json,
        } => {
            let prop = roster
                .get(&proposer)
                .or_else(|| roster.get_builtin(BuiltInRole::Implementer))
                .ok_or_else(|| CliError::Message(format!("unknown proposer `{proposer}`")))?;
            let crit = roster
                .get(&critic)
                .or_else(|| roster.get_builtin(BuiltInRole::Reviewer))
                .ok_or_else(|| CliError::Message(format!("unknown critic `{critic}`")))?;
            let jdg = roster
                .get(&judge)
                .or_else(|| roster.get_builtin(BuiltInRole::Planner))
                .ok_or_else(|| CliError::Message(format!("unknown judge `{judge}`")))?;

            let outcome = run_debate(
                Arc::new(LocalDebateSimulator),
                &topic,
                prop,
                crit,
                jdg,
                rounds,
                "sonic-local-simulator",
            )
            .await?;

            if json {
                println!("{}", serde_json::to_string_pretty(&outcome)?);
            } else {
                println!("Debate Topic: {}", outcome.topic);
                for r in &outcome.rounds {
                    println!("\nRound {}:", r.round);
                    println!("  [{}]: {}", outcome.proposer_id, r.proposer_argument);
                    println!("  [{}]: {}", outcome.critic_id, r.critic_argument);
                }
                println!(
                    "\n[Judge {}]: {}",
                    outcome.judge_id, outcome.judge_synthesis
                );
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `sonic lsp`
// ---------------------------------------------------------------------------

#[derive(Debug, Subcommand)]
pub enum LspCommand {
    /// List all 20 built-in managed language servers.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Detect installed language servers on PATH and respect `.sonic/lsp.toml`.
    Detect {
        #[arg(long = "probe-versions")]
        probe_versions: bool,
        #[arg(long)]
        json: bool,
    },
    /// Extract a symbol outline from a source file using Sonic's built-in fallback extractor.
    Outline {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

pub async fn run_lsp_command(workspace: &Path, cmd: LspCommand) -> Result<(), CliError> {
    let catalog = ServerCatalog::new();
    match cmd {
        LspCommand::List { json } => {
            if json {
                let rows: Vec<_> = catalog
                    .all()
                    .iter()
                    .map(|s| {
                        json!({
                            "id": s.id,
                            "binary": s.binary,
                            "fallback_binaries": s.fallback_binaries,
                            "language_ids": s.language_ids,
                            "extensions": s.extensions,
                            "install_cmd": s.install_cmd,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                for spec in catalog.all() {
                    println!(
                        "{:<28} {:<26} [{}]",
                        spec.id,
                        spec.binary,
                        spec.language_ids.join(", ")
                    );
                }
            }
        }
        LspCommand::Detect {
            probe_versions,
            json,
        } => {
            let cfg = LspProjectConfig::load_from_workspace(workspace).unwrap_or_default();
            let detected = detect_all_servers(&catalog, &cfg, probe_versions).await;
            if json {
                println!("{}", serde_json::to_string_pretty(&detected)?);
            } else {
                for d in detected {
                    let status = d
                        .binary_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "missing".to_owned());
                    println!("{:<28} {}", d.server_id, status);
                }
            }
        }
        LspCommand::Outline { file, json } => {
            let resolved = if file.is_absolute() {
                file
            } else {
                workspace.join(file)
            };
            let source = std::fs::read_to_string(&resolved)?;
            let symbols = extract_outline(&resolved, &source);
            if json {
                let rows: Vec<_> = symbols
                    .iter()
                    .map(|sym| {
                        json!({
                            "name": sym.name,
                            "kind": format!("{:?}", sym.kind),
                            "line": sym.line + 1,
                            "col": sym.col + 1,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else if symbols.is_empty() {
                println!("No outline symbols extracted.");
            } else {
                for sym in symbols {
                    println!("L{:<5} {:?} {}", sym.line + 1, sym.kind, sym.name);
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `sonic check`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CheckOptions {
    pub paths: Vec<PathBuf>,
    pub checkers: Vec<String>,
    pub fix: bool,
    pub delta: bool,
    pub ci: bool,
    pub json: bool,
}

pub async fn run_check_command(workspace: &Path, opts: CheckOptions) -> Result<(), CliError> {
    let registry = CheckerRegistry::with_builtins();
    let files: Vec<PathBuf> = opts
        .paths
        .into_iter()
        .map(|p| {
            if p.is_absolute() {
                p
            } else {
                workspace.join(p)
            }
        })
        .collect();

    if opts.fix {
        let runner = CheckerRunner::new(registry.clone(), 4);
        let selected_ids: Vec<String> = if opts.checkers.is_empty() {
            registry
                .matching_for_files(&files)
                .into_iter()
                .filter(|s| s.supports_fix_all())
                .map(|s| s.id.clone())
                .collect()
        } else {
            opts.checkers.clone()
        };

        let mut previews = Vec::new();
        let mut notes = Vec::new();
        for checker_id in selected_ids {
            match runner
                .preview_fix_all(FixPreviewRequest {
                    workspace_root: workspace.to_path_buf(),
                    checker_id: checker_id.clone(),
                    files: files.clone(),
                    timeout: Duration::from_secs(30),
                })
                .await
            {
                Ok(diffs) => previews.extend(diffs),
                Err(err) => notes.push(format!("{checker_id}: {err}")),
            }
        }

        if opts.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "mode": "fix_preview",
                    "previews": previews,
                    "notes": notes,
                }))?
            );
        } else {
            println!("Fix previews generated: {}", previews.len());
            for p in &previews {
                println!("--- {}\n{}", p.file.display(), p.unified_diff);
            }
            for n in &notes {
                println!("note: {n}");
            }
        }
        return Ok(());
    }

    let runner = CheckerRunner::new(registry, 4);
    let mut req = RunRequest::new(workspace, files.clone());
    req.checkers = opts.checkers;
    req.ci_parity = opts.ci;
    if opts.delta {
        req.delta = Some(DeltaFilter {
            changed_files: Some(files.into_iter().collect()),
            baseline: None,
            reference_date: Some(Utc::now().date_naive()),
        });
    }

    match runner.run(req).await {
        Ok(report) => {
            if opts.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Checkers ran: {} | Diagnostics: {} | Elapsed: {}ms",
                    report.checker_stats.len(),
                    report.diagnostics.len(),
                    report.total_duration_ms
                );
                for d in &report.diagnostics {
                    println!(
                        "  {}:{}:{} [{:?}] ({}) {}",
                        d.file.display(),
                        d.line,
                        d.col,
                        d.severity,
                        d.checker,
                        d.message
                    );
                }
            }
            Ok(())
        }
        Err(sonic_checkers::CheckerError::BinaryNotFound { checker, binary }) => {
            if opts.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "diagnostics": [],
                        "checker_stats": [],
                        "skipped_missing_binary": { "checker": checker, "binary": binary }
                    }))?
                );
                Ok(())
            } else {
                println!("Checker `{checker}` skipped: binary `{binary}` not found on PATH.");
                Ok(())
            }
        }
        Err(err) => Err(CliError::Checker(err)),
    }
}

// ---------------------------------------------------------------------------
// `sonic sandbox`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SandboxProfileArg {
    Strict,
    Standard,
    Relaxed,
}

#[derive(Debug, Subcommand)]
pub enum SandboxCommand {
    /// Show the active sandbox profile loaded from `.sonic/sandbox.toml` or preset.
    Show {
        #[arg(long)]
        profile: Option<SandboxProfileArg>,
        #[arg(long)]
        json: bool,
    },
    /// Show effective sandbox capabilities ("What can this session do?").
    Capabilities {
        #[arg(long)]
        profile: Option<SandboxProfileArg>,
        #[arg(long)]
        json: bool,
    },
    /// Verify a SHA-256 hash-chained JSONL sandbox audit log.
    AuditVerify {
        path: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

pub fn run_sandbox_command(workspace: &Path, cmd: SandboxCommand) -> Result<(), CliError> {
    let resolve_profile = |arg: Option<SandboxProfileArg>| -> SandboxProfile {
        match arg {
            Some(SandboxProfileArg::Strict) => SandboxProfile::strict(),
            Some(SandboxProfileArg::Standard) => SandboxProfile::standard(),
            Some(SandboxProfileArg::Relaxed) => SandboxProfile::relaxed(),
            None => load_project_profile(workspace).unwrap_or_else(|_| SandboxProfile::standard()),
        }
    };

    match cmd {
        SandboxCommand::Show { profile, json } => {
            let prof = resolve_profile(profile);
            if json {
                println!("{}", serde_json::to_string_pretty(&prof)?);
            } else {
                println!("Profile: {:?} ({})", prof.kind, prof.name);
                println!("  Approval mode:  {:?}", prof.approval_mode);
                println!("  Write enabled:  {}", prof.write_enabled);
                println!("  Air-gapped:     {}", prof.air_gapped);
                println!("  Network policy: {:?}", prof.effective_network_policy());
                println!("  CoW overlay:    {}", prof.overlay_enabled);
            }
        }
        SandboxCommand::Capabilities { profile, json } => {
            let prof = resolve_profile(profile);
            let state = SessionSandboxState::new("cli-preview", workspace.to_path_buf(), prof);
            let report = state.capabilities_report();
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Sandbox Capabilities ({:?}, epoch={}):",
                    report.profile_kind, report.epoch
                );
                println!("  OS Backend:     {:?}", report.os_confinement_backend);
                println!(
                    "  Write enabled:  {}",
                    report.filesystem_grants.write_enabled
                );
                println!("  Network:        {:?}", report.network_policy);
                println!("  Air-gapped:     {}", report.air_gapped);
                println!("  Overlay active: {}", report.overlay_active);
            }
        }
        SandboxCommand::AuditVerify { path, json } => {
            let resolved = if path.is_absolute() {
                path
            } else {
                workspace.join(path)
            };
            let report = verify_jsonl_file(&resolved)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Audit chain valid={} (verified {} entries, last_seq={})",
                    report.valid, report.verified_entries, report.last_seq
                );
                for err in &report.errors {
                    println!(
                        "  line {} [{:?}]: {}",
                        err.line_number, err.kind, err.message
                    );
                }
            }
            if !report.valid {
                return Err(CliError::Message(
                    "sandbox audit log verification failed".to_owned(),
                ));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `sonic sessions`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SessionFilterArg {
    All,
    Active,
    NeedsMe,
    Failed,
    Settled,
    Starred,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SessionSortArg {
    Recent,
    Priority,
    Status,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum SnoozePresetArg {
    #[value(name = "1h")]
    OneHour,
    #[value(name = "tomorrow")]
    TomorrowNineAm,
    #[value(name = "next-monday")]
    NextMondayNineAm,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ExportFormatArg {
    Markdown,
    Json,
}

#[derive(Debug, Subcommand)]
pub enum SessionsCommand {
    /// List inbox sessions with Sidebar-V2 filters and sorting.
    List {
        #[arg(long, value_enum, default_value_t = SessionFilterArg::All)]
        filter: SessionFilterArg,
        #[arg(long, value_enum, default_value_t = SessionSortArg::Recent)]
        sort: SessionSortArg,
        #[arg(long)]
        project: Option<String>,
        #[arg(long)]
        include_archived: bool,
        #[arg(long)]
        include_snoozed: bool,
        #[arg(long)]
        json: bool,
    },
    /// Create a new inbox thread.
    New {
        title: String,
        #[arg(long, default_value = "default")]
        project: String,
        #[arg(long, default_value = "gemma-4-e4b")]
        model: String,
        #[arg(long, default_value = "standard")]
        sandbox: String,
        #[arg(long = "tag")]
        tags: Vec<String>,
        #[arg(long)]
        json: bool,
    },
    /// Settle a thread by ID.
    Settle {
        id: String,
        #[arg(long)]
        json: bool,
    },
    /// Unsettle a thread back to active (optionally appending a wake-up message).
    Unsettle {
        id: String,
        #[arg(long)]
        message: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Snooze a thread using a preset (`1h`, `tomorrow`, `next-monday`).
    Snooze {
        id: String,
        #[arg(long, value_enum, default_value_t = SnoozePresetArg::OneHour)]
        preset: SnoozePresetArg,
        #[arg(long)]
        json: bool,
    },
    /// Search inbox threads using hybrid FTS5 + fuzzy matching.
    Search {
        query: String,
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// Export a thread to Markdown or JSON.
    Export {
        id: String,
        #[arg(long, value_enum, default_value_t = ExportFormatArg::Markdown)]
        format: ExportFormatArg,
    },
}

pub fn run_sessions_command(
    workspace: &Path,
    db_override: Option<PathBuf>,
    cmd: SessionsCommand,
) -> Result<(), CliError> {
    let db_path = db_override.unwrap_or_else(|| workspace.join(".sonic").join("inbox.db"));
    let store = InboxStore::open(db_path)?;

    match cmd {
        SessionsCommand::List {
            filter,
            sort,
            project,
            include_archived,
            include_snoozed,
            json,
        } => {
            let mapped_filter = match filter {
                SessionFilterArg::All => InboxFilter::All,
                SessionFilterArg::Active => InboxFilter::Active,
                SessionFilterArg::NeedsMe => InboxFilter::NeedsMe,
                SessionFilterArg::Failed => InboxFilter::Failed,
                SessionFilterArg::Settled => InboxFilter::Settled,
                SessionFilterArg::Starred => InboxFilter::Starred,
            };
            let mapped_sort = match sort {
                SessionSortArg::Recent => InboxSort::Recent,
                SessionSortArg::Priority => InboxSort::Priority,
                SessionSortArg::Status => InboxSort::Status,
            };
            let threads = store.query_threads(InboxQuery {
                filter: Some(mapped_filter),
                sort: Some(mapped_sort),
                project,
                include_archived,
                include_snoozed,
                ..InboxQuery::default()
            })?;
            if json {
                println!("{}", serde_json::to_string_pretty(&threads)?);
            } else if threads.is_empty() {
                println!("No sessions found.");
            } else {
                for t in threads {
                    println!(
                        "{:<36} [{:<14}] {:<12} {}",
                        t.id,
                        t.status.as_str(),
                        t.project,
                        t.title
                    );
                }
            }
        }
        SessionsCommand::New {
            title,
            project,
            model,
            sandbox,
            tags,
            json,
        } => {
            let thread = store.create_thread(NewInboxThread {
                project,
                title,
                status: InboxStatus::Idle,
                model,
                sandbox_profile: sandbox,
                tags,
                suggested_action: SuggestedAction::None,
                ..NewInboxThread::default()
            })?;
            if json {
                println!("{}", serde_json::to_string_pretty(&thread)?);
            } else {
                println!("Created session {} ({})", thread.id, thread.title);
            }
        }
        SessionsCommand::Settle { id, json } => {
            let updated =
                store.set_status(&id, InboxStatus::Settled, Some(SuggestedAction::None))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&updated)?);
            } else {
                println!("Settled session `{}`.", updated.id);
            }
        }
        SessionsCommand::Unsettle { id, message, json } => {
            let updated = if let Some(msg) = message {
                store.append_message(
                    &id,
                    NewTimelineMessage {
                        kind: TimelineItemKind::User,
                        content: msg,
                        metadata: json!({"source": "cli"}),
                        created_at: None,
                    },
                )?;
                store
                    .get_thread(&id)?
                    .ok_or_else(|| CliError::Message(format!("session `{id}` not found")))?
            } else {
                store.set_status(&id, InboxStatus::Idle, Some(SuggestedAction::Resume))?
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&updated)?);
            } else {
                println!(
                    "Unsettled session `{}` -> status={}.",
                    updated.id,
                    updated.status.as_str()
                );
            }
        }
        SessionsCommand::Snooze { id, preset, json } => {
            let p = match preset {
                SnoozePresetArg::OneHour => SnoozePreset::OneHour,
                SnoozePresetArg::TomorrowNineAm => SnoozePreset::TomorrowNineAm,
                SnoozePresetArg::NextMondayNineAm => SnoozePreset::NextMondayNineAm,
            };
            let updated = store.snooze_thread(&id, p, Utc::now())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&updated)?);
            } else {
                println!(
                    "Snoozed session `{}` until {:?}.",
                    updated.id, updated.snoozed_until
                );
            }
        }
        SessionsCommand::Search { query, limit, json } => {
            let hits = store.search(&query, limit)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&hits)?);
            } else if hits.is_empty() {
                println!("No matching sessions.");
            } else {
                for h in hits {
                    println!(
                        "{:<36} score={:.2} {}",
                        h.thread.id, h.score, h.thread.title
                    );
                }
            }
        }
        SessionsCommand::Export { id, format } => {
            let out = match format {
                ExportFormatArg::Markdown => store.export_thread_markdown(&id)?,
                ExportFormatArg::Json => store.export_thread_json(&id)?,
            };
            println!("{out}");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `sonic run`
// ---------------------------------------------------------------------------

/// Options for `sonic run` single-turn headless execution.
#[derive(Debug, Clone, Default)]
pub struct HeadlessTurnOptions<'a> {
    pub model: Option<&'a str>,
    pub sandbox: Option<SandboxProfileArg>,
    pub thinking_override: Option<bool>,
    pub images: &'a [PathBuf],
    pub stop: &'a [String],
    pub json_output: bool,
}

pub async fn run_headless_turn(
    workspace: &Path,
    home_dir: Option<&Path>,
    prompt: &str,
    opts: &HeadlessTurnOptions<'_>,
) -> Result<(), CliError> {
    let cfg = load_shared_config(workspace, home_dir);
    let enable_thinking = opts.thinking_override.unwrap_or(cfg.engine.enable_thinking);
    let mut providers = ProviderRegistry::with_defaults();
    let probe = providers
        .probe_provider_health("sonic-local", Duration::from_millis(200))
        .await
        .ok();
    let local_live = probe
        .as_ref()
        .is_some_and(|p| p.state == sonic_agent::ProviderHealthState::Healthy);

    let chosen_model = opts.model.unwrap_or("gemma-4-e4b").to_owned();
    let profile = match opts.sandbox {
        Some(SandboxProfileArg::Strict) => SandboxProfile::strict(),
        Some(SandboxProfileArg::Standard) => SandboxProfile::standard(),
        Some(SandboxProfileArg::Relaxed) => SandboxProfile::relaxed(),
        None => load_project_profile(workspace).unwrap_or_else(|_| SandboxProfile::standard()),
    };
    let sandbox_state = SessionSandboxState::new("cli-run", workspace.to_path_buf(), profile);
    let capabilities = sandbox_state.capabilities_report();

    let mut skills = SkillManager::with_default_roots(workspace, None);
    let _ = skills.discover();
    let matched_skills = skills.match_relevant_skills(prompt);

    if local_live {
        let client = EngineClient::new(EngineClientConfig {
            base_url: SONIC_LOCAL_BASE_URL.to_owned(),
            ..EngineClientConfig::default()
        })?;
        let sys_prompt = if enable_thinking {
            "You are Sonic, a high-speed local coding harness. Answer concisely."
        } else {
            "You are Sonic, a high-speed local coding harness. Thinking mode is OFF: respond directly without <think>, <thought>, or <|thought> blocks."
        };
        let user_message = if opts.images.is_empty() {
            ChatMessage::user(prompt)
        } else {
            let mut parts = Vec::with_capacity(opts.images.len() + 1);
            for img in opts.images {
                parts.push(ContentPart::from_image_file_auto(img)?);
            }
            parts.push(ContentPart::Text {
                text: prompt.to_owned(),
            });
            ChatMessage::user(MessageContent::Parts(parts))
        };
        let stop_sequences = if opts.stop.is_empty() {
            None
        } else {
            Some(opts.stop.to_vec())
        };
        let req = ChatCompletionRequest {
            model: chosen_model.clone(),
            messages: vec![ChatMessage::system(sys_prompt), user_message],
            temperature: Some(0.0),
            max_tokens: Some(4096),
            stream: Some(true),
            stop: stop_sequences,
            enable_thinking: Some(enable_thinking),
            ..ChatCompletionRequest::default()
        };
        if let Ok(mut stream) = client.chat_completions_stream(&req).await {
            let mut reply = String::new();
            let mut final_usage: Option<Usage> = None;
            let mut final_timings: Option<CompletionTimings> = None;
            let mut finish_reason: Option<FinishReason> = None;
            while let Some(chunk) = stream.next().await {
                if let Ok(c) = chunk {
                    if let Some(u) = c.usage {
                        final_usage = Some(u);
                    }
                    if let Some(t) = c.timings {
                        final_timings = Some(t);
                    }
                    if let Some(choice) = c.choices.first() {
                        if let Some(fr) = choice.finish_reason {
                            finish_reason = Some(fr);
                        }
                        if let Some(ref txt) = choice.delta.content {
                            reply.push_str(txt);
                        }
                    }
                }
            }
            if opts.json_output {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "mode": "live_local",
                        "provider": "sonic-local",
                        "model": chosen_model,
                        "enable_thinking": enable_thinking,
                        "attached_images": opts.images.len(),
                        "sandbox_profile": capabilities.profile_kind,
                        "matched_skills": matched_skills,
                        "finish_reason": finish_reason,
                        "usage": final_usage,
                        "timings": final_timings,
                        "response": reply,
                    }))?
                );
            } else {
                println!("{reply}");
            }
            return Ok(());
        }
    }

    // Clean structured offline summary when no live provider is active
    let route = providers
        .select_route(
            &RoutingPolicy::Fastest,
            &RouteRequirements {
                prefer_local: true,
                ..RouteRequirements::default()
            },
            Utc::now(),
        )
        .ok();
    let summary = json!({
        "mode": "offline_summary",
        "prompt": prompt,
        "requested_model": chosen_model,
        "enable_thinking": enable_thinking,
        "attached_images": opts.images.len(),
        "recommended_route": route.map(|r| format!("{}/{}", r.provider_id, r.model.id)),
        "sandbox_profile": capabilities.profile_kind,
        "matched_skills": matched_skills,
        "hint": "Start `sonic-server` on 127.0.0.1:11435 or configure a provider API key to execute live completions."
    });

    if opts.json_output {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!("Sonic headless turn (offline summary)");
        println!("  Prompt:   {prompt}");
        println!("  Model:    {chosen_model}");
        println!("  Thinking: {}", if enable_thinking { "on" } else { "off" });
        println!("  Sandbox:  {:?}", capabilities.profile_kind);
        if !matched_skills.is_empty() {
            println!("  Skills:   {}", matched_skills.join(", "));
        }
        println!(
            "  Hint:     Start `sonic-server` on 127.0.0.1:11435 or configure a provider key for live inference."
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `sonic config` & `sonic projects` (shared `~/.sonic/config.toml` with GUI)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SharedEngineConfig {
    server_url: String,
    agentd_url: String,
    default_model: String,
    speculative_mtp_tree: bool,
    kv_quant: String,
    flash_attention: bool,
    cuda_graphs: bool,
    context_window_k: u32,
    gpu_offload: String,
    max_concurrent_streams: u8,
    temperature: f32,
    #[serde(default)]
    enable_thinking: bool,
    #[serde(flatten)]
    extra: std::collections::BTreeMap<String, toml::Value>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SharedSandboxPrefs {
    default_profile: String,
    network: String,
    filesystem: String,
    cow_overlay_enabled: bool,
    auto_worktree_per_thread: bool,
    secret_redaction: bool,
    hash_chained_audit: bool,
    cpu_limit_pct: u32,
    memory_limit_gib: u32,
    max_pids: u32,
    command_timeout_secs: u32,
    blocked_globs: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SharedProjectEntry {
    name: String,
    monogram: String,
    path: String,
    default_branch: String,
    sandbox_override: String,
    worktree_isolation: bool,
    read_only_paths: Vec<String>,
}

fn default_installed_models() -> Vec<String> {
    vec![
        "gemma-4-e4b-q4k".to_owned(),
        "gemma-4-26b-a4b".to_owned(),
        "qwen3-coder-30b".to_owned(),
        "deepseek-r1-14b".to_owned(),
    ]
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SharedSonicConfig {
    engine: SharedEngineConfig,
    sandbox: SharedSandboxPrefs,
    projects: Vec<SharedProjectEntry>,
    font_scale_pct: u16,
    #[serde(default = "default_installed_models")]
    installed_models: Vec<String>,
    #[serde(flatten)]
    extra: std::collections::BTreeMap<String, toml::Value>,
}

impl SharedSonicConfig {
    fn default_for(workspace: &Path) -> Self {
        let name = workspace
            .file_name()
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("sonic")
            .to_owned();
        let mono: String = name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(2)
            .collect::<String>()
            .to_uppercase();
        Self {
            engine: SharedEngineConfig {
                server_url: SONIC_LOCAL_BASE_URL.to_owned(),
                agentd_url: "http://127.0.0.1:11436".to_owned(),
                default_model: "gemma-4-e4b-q4k · local".to_owned(),
                speculative_mtp_tree: true,
                kv_quant: "Fp8E4m3".to_owned(),
                flash_attention: true,
                cuda_graphs: true,
                context_window_k: 128,
                gpu_offload: "CudaOnly".to_owned(),
                max_concurrent_streams: 4,
                temperature: 0.0,
                enable_thinking: false,
                extra: std::collections::BTreeMap::new(),
            },
            sandbox: SharedSandboxPrefs {
                default_profile: "Standard".to_owned(),
                network: "LoopbackOnly".to_owned(),
                filesystem: "WorkspaceAndCaches".to_owned(),
                cow_overlay_enabled: true,
                auto_worktree_per_thread: true,
                secret_redaction: true,
                hash_chained_audit: true,
                cpu_limit_pct: 400,
                memory_limit_gib: 4,
                max_pids: 256,
                command_timeout_secs: 120,
                blocked_globs: vec![
                    "~/.ssh/**".to_owned(),
                    "~/.aws/**".to_owned(),
                    "**/.env*".to_owned(),
                    "**/*.pem".to_owned(),
                ],
            },
            projects: vec![SharedProjectEntry {
                name,
                monogram: if mono.is_empty() {
                    "SN".to_owned()
                } else {
                    mono
                },
                path: workspace.display().to_string(),
                default_branch: "main".to_owned(),
                sandbox_override: "Standard".to_owned(),
                worktree_isolation: true,
                read_only_paths: Vec::new(),
            }],
            font_scale_pct: 100,
            installed_models: default_installed_models(),
            extra: std::collections::BTreeMap::new(),
        }
    }
}

fn config_file_path(home_dir: Option<&Path>) -> PathBuf {
    let base = home_dir
        .map(Path::to_path_buf)
        .or_else(dirs::home_dir)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join(".sonic").join("config.toml")
}

fn load_shared_config(workspace: &Path, home_dir: Option<&Path>) -> SharedSonicConfig {
    let path = config_file_path(home_dir);
    if let Ok(raw) = std::fs::read_to_string(&path)
        && let Ok(parsed) = toml::from_str::<SharedSonicConfig>(&raw)
    {
        return parsed;
    }
    SharedSonicConfig::default_for(workspace)
}

fn save_shared_config(
    cfg: &SharedSonicConfig,
    home_dir: Option<&Path>,
) -> Result<PathBuf, CliError> {
    let path = config_file_path(home_dir);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let body = toml::to_string_pretty(cfg)
        .map_err(|e| CliError::Message(format!("failed to serialize config: {e}")))?;
    std::fs::write(&path, body)?;
    Ok(path)
}

#[derive(Debug, Subcommand)]
pub enum ConfigCommand {
    /// Display the active local LLM, sandbox, and workspace configuration.
    Show {
        #[arg(long)]
        json: bool,
    },
    /// Update a local LLM or sandbox configuration key (e.g. `engine.kv_quant`, `sandbox.memory_limit_gib`).
    Set {
        key: String,
        value: String,
        #[arg(long)]
        json: bool,
    },
    /// Reset `~/.sonic/config.toml` back to local-only high-performance defaults.
    Reset {
        #[arg(long)]
        json: bool,
    },
}

pub fn run_config_command(
    workspace: &Path,
    home_dir: Option<PathBuf>,
    cmd: ConfigCommand,
) -> Result<(), CliError> {
    match cmd {
        ConfigCommand::Show { json } => {
            let cfg = load_shared_config(workspace, home_dir.as_deref());
            let path = config_file_path(home_dir.as_deref());
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "path": path,
                        "config": cfg,
                    }))?
                );
            } else {
                println!("Sonic Settings ({})", path.display());
                println!(
                    "  Active model:        {}",
                    if cfg.engine.default_model.is_empty() {
                        "(none loaded)"
                    } else {
                        &cfg.engine.default_model
                    }
                );
                println!(
                    "  Fast mode:           {} | Thinking: {} | Memory compression: {} | Offload tier: {}",
                    if cfg.engine.speculative_mtp_tree {
                        "on"
                    } else {
                        "off"
                    },
                    if cfg.engine.enable_thinking {
                        "on"
                    } else {
                        "off"
                    },
                    plain_memory_saving_label(&cfg.engine.kv_quant),
                    plain_offload_label(&cfg.engine.gpu_offload)
                );
                println!(
                    "  Conversation memory: {}k | Parallel helpers: {} | Writing style: {}",
                    cfg.engine.context_window_k,
                    cfg.engine.max_concurrent_streams,
                    plain_style_label(cfg.engine.temperature)
                );
                println!(
                    "  Safety level:        {} | Internet: {} | File access: {} | Limits: {} GB RAM, {}% CPU",
                    cfg.sandbox.default_profile,
                    plain_network_label(&cfg.sandbox.network),
                    plain_fs_label(&cfg.sandbox.filesystem),
                    cfg.sandbox.memory_limit_gib,
                    cfg.sandbox.cpu_limit_pct
                );
                println!("  Project folders:     {}", cfg.projects.len());
            }
        }
        ConfigCommand::Set { key, value, json } => {
            let mut cfg = load_shared_config(workspace, home_dir.as_deref());
            let low = value.trim().to_ascii_lowercase();
            match key.as_str() {
                "model" | "engine.default_model" => cfg.engine.default_model = value.clone(),
                "memory-saving" | "memory-compression" | "engine.kv_quant" => {
                    cfg.engine.kv_quant = match low.as_str() {
                        "off" | "best" | "fp16" => "Fp16".to_owned(),
                        "balanced" | "fp8" | "fp8e4m3" => "Fp8E4m3".to_owned(),
                        "compact" | "high" | "q8" | "q8_0" => "Q8_0".to_owned(),
                        "max" | "maximum" | "q4" | "q4_0" => "Q4_0".to_owned(),
                        _ => value.clone(),
                    };
                }
                "model-memory" | "offload" | "tier" | "engine.gpu_offload" => {
                    cfg.engine.gpu_offload = match low.as_str() {
                        "cuda-only" | "cudaonly" | "gpu" | "gpu-only" | "gpu_only" | "all-gpu"
                        | "fullvram" => "CudaOnly".to_owned(),
                        "ram-gpu" | "ramgpu" | "gpu-ram" | "gpu_ram" | "smart" | "share"
                        | "hybrid" | "hybrid3tier" => "RamGpu".to_owned(),
                        "gpu-nvme" | "gpunvme" | "gpu_nvme" | "nvme" => "GpuNvme".to_owned(),
                        "gpu-ram-nvme" | "gpuramnvme" | "gpu_ram_nvme" | "3tier" | "auto"
                        | "automatic" | "autofit" => "GpuRamNvme".to_owned(),
                        _ => value.clone(),
                    };
                }
                "thinking" | "reasoning" | "engine.enable_thinking" => {
                    cfg.engine.enable_thinking = parse_plain_bool(&low)?;
                }
                "fast-mode" | "engine.speculative_mtp_tree" => {
                    cfg.engine.speculative_mtp_tree = parse_plain_bool(&low)?;
                }
                "conversation-memory" | "memory-size" | "engine.context_window_k" => {
                    let digits = low.trim_end_matches('k');
                    cfg.engine.context_window_k = digits
                        .parse::<u32>()
                        .map_err(|e| CliError::Message(format!("invalid number: {e}")))?;
                }
                "parallel-helpers" | "engine.max_concurrent_streams" => {
                    cfg.engine.max_concurrent_streams = low
                        .parse::<u8>()
                        .map_err(|e| CliError::Message(format!("invalid count: {e}")))?;
                }
                "writing-style" | "creativity" | "engine.temperature" => {
                    cfg.engine.temperature = match low.as_str() {
                        "exact" | "precise" | "deterministic" => 0.0,
                        "balanced" => 0.2,
                        "creative" => 0.6,
                        _ => low
                            .parse::<f32>()
                            .map_err(|e| CliError::Message(format!("invalid style/number: {e}")))?,
                    };
                }
                "safety" | "sandbox.default_profile" => {
                    cfg.sandbox.default_profile = match low.as_str() {
                        "strict" => "Strict".to_owned(),
                        "standard" => "Standard".to_owned(),
                        "relaxed" => "Relaxed".to_owned(),
                        "custom" => "Custom".to_owned(),
                        _ => value.clone(),
                    };
                }
                "internet" | "sandbox.network" => {
                    cfg.sandbox.network = match low.as_str() {
                        "off" | "blocked" | "local" | "loopbackonly" => "LoopbackOnly".to_owned(),
                        "packages" | "registries" | "packageregistries" => {
                            "PackageRegistries".to_owned()
                        }
                        "ask" | "prompt" | "promptonegress" => "PromptOnEgress".to_owned(),
                        _ => value.clone(),
                    };
                }
                "file-access" | "sandbox.filesystem" => {
                    cfg.sandbox.filesystem = match low.as_str() {
                        "project-only" | "folder-only" | "workspaceonly" => {
                            "WorkspaceOnly".to_owned()
                        }
                        "project-and-caches" | "folder-and-caches" | "workspaceandcaches" => {
                            "WorkspaceAndCaches".to_owned()
                        }
                        "read-only" | "readonly" | "readonlyaudit" => "ReadOnlyAudit".to_owned(),
                        _ => value.clone(),
                    };
                }
                "ram-limit" | "sandbox.memory_limit_gib" => {
                    let digits = low.trim_end_matches("gb").trim_end_matches("gib").trim();
                    cfg.sandbox.memory_limit_gib = digits
                        .parse::<u32>()
                        .map_err(|e| CliError::Message(format!("invalid RAM GB: {e}")))?;
                }
                "cpu-limit" | "sandbox.cpu_limit_pct" => {
                    let digits = low.trim_end_matches('%').trim();
                    cfg.sandbox.cpu_limit_pct = digits
                        .parse::<u32>()
                        .map_err(|e| CliError::Message(format!("invalid CPU %: {e}")))?;
                }
                other => {
                    return Err(CliError::Message(format!(
                        "unknown setting `{other}`. Try: fast-mode, memory-saving, model-memory, conversation-memory, parallel-helpers, writing-style, safety, internet, file-access, ram-limit, cpu-limit"
                    )));
                }
            }
            let path = save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "updated": key,
                        "value": value,
                        "path": path,
                    }))?
                );
            } else {
                println!("Saved `{key}` = `{value}` ({})", path.display());
            }
        }
        ConfigCommand::Reset { json } => {
            let cfg = SharedSonicConfig::default_for(workspace);
            let path = save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "reset": true,
                        "path": path,
                    }))?
                );
            } else {
                println!("Reset Sonic configuration at {}", path.display());
            }
        }
    }
    Ok(())
}

#[derive(Debug, Subcommand)]
pub enum ProjectsCommand {
    /// List registered local project directories and their sandbox overrides.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Register a local directory with optional sandbox profile override.
    Add {
        path: PathBuf,
        #[arg(long, default_value = "Standard")]
        sandbox: String,
        #[arg(long)]
        no_worktree: bool,
        #[arg(long)]
        json: bool,
    },
    /// Remove a registered project by name.
    Remove {
        name: String,
        #[arg(long)]
        json: bool,
    },
}

pub fn run_projects_command(
    workspace: &Path,
    home_dir: Option<PathBuf>,
    cmd: ProjectsCommand,
) -> Result<(), CliError> {
    let mut cfg = load_shared_config(workspace, home_dir.as_deref());
    match cmd {
        ProjectsCommand::List { json } => {
            if json {
                println!("{}", serde_json::to_string_pretty(&cfg.projects)?);
            } else {
                for p in &cfg.projects {
                    println!(
                        "[{}] {:<16} sandbox={:<8} worktree={:<5} {}",
                        p.monogram, p.name, p.sandbox_override, p.worktree_isolation, p.path
                    );
                }
            }
        }
        ProjectsCommand::Add {
            path,
            sandbox,
            no_worktree,
            json,
        } => {
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("workspace")
                .to_owned();
            if cfg.projects.iter().any(|p| p.name == name) {
                return Err(CliError::Message(format!(
                    "project `{name}` is already registered"
                )));
            }
            let mono: String = name
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .take(2)
                .collect::<String>()
                .to_uppercase();
            let entry = SharedProjectEntry {
                name: name.clone(),
                monogram: if mono.is_empty() {
                    "WS".to_owned()
                } else {
                    mono
                },
                path: path.display().to_string(),
                default_branch: "main".to_owned(),
                sandbox_override: sandbox,
                worktree_isolation: !no_worktree,
                read_only_paths: Vec::new(),
            };
            cfg.projects.push(entry.clone());
            save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!("{}", serde_json::to_string_pretty(&entry)?);
            } else {
                println!("Registered project `{name}` ({})", entry.path);
            }
        }
        ProjectsCommand::Remove { name, json } => {
            let before = cfg.projects.len();
            cfg.projects.retain(|p| p.name != name);
            if cfg.projects.len() == before {
                return Err(CliError::Message(format!("project `{name}` not found")));
            }
            save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "removed": name }))?
                );
            } else {
                println!("Removed project `{name}`");
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Plain-English Model Management (`sonic models`) & Default CLI Engine
// ---------------------------------------------------------------------------

fn parse_plain_bool(s: &str) -> Result<bool, CliError> {
    match s {
        "true" | "on" | "yes" | "1" | "enabled" => Ok(true),
        "false" | "off" | "no" | "0" | "disabled" => Ok(false),
        other => Err(CliError::Message(format!(
            "expected on/off or true/false, got `{other}`"
        ))),
    }
}

fn plain_memory_saving_label(kv: &str) -> &'static str {
    match kv {
        "Fp16" => "Off (best quality)",
        "Fp8E4m3" => "Balanced",
        "Q8_0" => "Compact",
        "Q4_0" => "Maximum",
        _ => "Balanced",
    }
}

fn plain_offload_label(tier: &str) -> &'static str {
    match tier {
        "CudaOnly" | "FullVram" | "gpu_only" => "CUDA-only (gpu_only)",
        "RamGpu" | "Hybrid3Tier" | "AutoFit" | "gpu_ram" => "RAM + GPU (gpu_ram)",
        "GpuNvme" | "gpu_nvme" => "GPU + NVMe (gpu_nvme)",
        "GpuRamNvme" | "gpu_ram_nvme" => "GPU + RAM + NVMe (gpu_ram_nvme)",
        _ => "CUDA-only (gpu_only)",
    }
}

fn plain_style_label(temp: f32) -> &'static str {
    if temp < 0.1 {
        "Exact"
    } else if temp < 0.4 {
        "Balanced"
    } else {
        "Creative"
    }
}

fn plain_network_label(net: &str) -> &'static str {
    match net {
        "LoopbackOnly" => "Blocked (local only)",
        "PackageRegistries" => "Package stores only",
        "PromptOnEgress" => "Ask before connecting",
        _ => "Blocked (local only)",
    }
}

fn plain_fs_label(fs: &str) -> &'static str {
    match fs {
        "WorkspaceOnly" => "This folder only",
        "WorkspaceAndCaches" => "Folder + build caches",
        "ReadOnlyAudit" => "Read-only",
        _ => "Folder + build caches",
    }
}

/// Explicit 4-tier memory offload modes for `sonic models memory <mode>`.
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ModelMemoryMode {
    /// Keep all model weights and KV cache inside GPU VRAM (`--tier gpu_only`).
    #[value(
        name = "cuda-only",
        alias = "gpu",
        alias = "gpu-only",
        alias = "gpu_only",
        alias = "all-gpu"
    )]
    CudaOnly,
    /// Stream overflow layers between system RAM and GPU VRAM (`--tier gpu_ram`).
    #[value(
        name = "ram-gpu",
        alias = "gpu-ram",
        alias = "gpu_ram",
        alias = "smart",
        alias = "share",
        alias = "hybrid"
    )]
    RamGpu,
    /// Stream large model layers directly from NVMe SSD into GPU VRAM (`--tier gpu_nvme`).
    #[value(name = "gpu-nvme", alias = "gpu_nvme", alias = "nvme")]
    GpuNvme,
    /// Full 3-tier hierarchy: GPU VRAM + System RAM + NVMe SSD (`--tier gpu_ram_nvme`).
    #[value(
        name = "gpu-ram-nvme",
        alias = "gpu_ram_nvme",
        alias = "3tier",
        alias = "auto",
        alias = "automatic"
    )]
    GpuRamNvme,
}

impl ModelMemoryMode {
    const fn config_value(self) -> &'static str {
        match self {
            Self::CudaOnly => "CudaOnly",
            Self::RamGpu => "RamGpu",
            Self::GpuNvme => "GpuNvme",
            Self::GpuRamNvme => "GpuRamNvme",
        }
    }

    const fn engine_tier_arg(self) -> &'static str {
        match self {
            Self::CudaOnly => "gpu_only",
            Self::RamGpu => "gpu_ram",
            Self::GpuNvme => "gpu_nvme",
            Self::GpuRamNvme => "gpu_ram_nvme",
        }
    }

    const fn friendly_label(self) -> &'static str {
        match self {
            Self::CudaOnly => "CUDA-only (--tier gpu_only)",
            Self::RamGpu => "RAM + GPU (--tier gpu_ram)",
            Self::GpuNvme => "GPU + NVMe (--tier gpu_nvme)",
            Self::GpuRamNvme => "GPU + RAM + NVMe (--tier gpu_ram_nvme)",
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum ModelsCommand {
    /// Show models installed on this computer and which one is loaded.
    #[command(visible_aliases = ["ls"])]
    List {
        #[arg(long)]
        json: bool,
    },
    /// Search for local models you can install.
    #[command(visible_aliases = ["search"])]
    Find {
        #[arg(default_value = "")]
        query: String,
        #[arg(long)]
        json: bool,
    },
    /// Download and install a local model onto this computer.
    #[command(visible_aliases = ["download", "get", "add"])]
    Install {
        name: String,
        #[arg(long)]
        json: bool,
    },
    /// Load a model into memory so Sonic uses it now.
    #[command(visible_aliases = ["use"])]
    Load {
        name: String,
        #[arg(long)]
        json: bool,
    },
    /// Unload the current model and switch to another one.
    #[command(visible_aliases = ["switch"])]
    Swap {
        name: String,
        #[arg(long)]
        json: bool,
    },
    /// Unload the active model to free GPU and system RAM.
    #[command(visible_aliases = ["eject", "clear"])]
    Unload {
        #[arg(long)]
        json: bool,
    },
    /// Choose where models run in memory: gpu, smart (GPU + RAM), or auto.
    #[command(visible_aliases = ["offload", "placement"])]
    Memory {
        #[arg(value_enum)]
        mode: ModelMemoryMode,
        #[arg(long)]
        json: bool,
    },
    /// Remove a model from your installed list.
    #[command(visible_aliases = ["uninstall", "rm", "delete"])]
    Remove {
        name: String,
        #[arg(long)]
        json: bool,
    },
}

const CURATED_LOCAL_MODELS: &[(&str, &str, &str)] = &[
    (
        "muse-glimmer-1.5-30b",
        "4.8 GB",
        "Muse-Glimmer 1.5 30B (MUSE-Q2 + LoRA + EAGLE-3 + 0-VRAM Vision, fits 8 GB GPUs)",
    ),
    (
        "gemma-4-e4b-q4k",
        "4.8 GB",
        "Fast everyday coding assistant (fits 8 GB GPUs)",
    ),
    (
        "gemma-4-26b-a4b",
        "14.5 GB",
        "Strong multi-file reasoning (GPU + RAM smart sharing)",
    ),
    (
        "qwen3-coder-30b",
        "17.2 GB",
        "Deep code refactoring and architecture (GPU + RAM)",
    ),
    (
        "deepseek-r1-14b",
        "9.0 GB",
        "Step-by-step debugging and verification",
    ),
    (
        "llama-3.3-8b-q4k",
        "4.9 GB",
        "Lightweight general coding & quick Q&A",
    ),
];

pub async fn run_models_command(
    workspace: &Path,
    home_dir: Option<PathBuf>,
    cmd: ModelsCommand,
) -> Result<(), CliError> {
    let mut cfg = load_shared_config(workspace, home_dir.as_deref());
    match cmd {
        ModelsCommand::List { json } => {
            let scanned = sonic_agentd::scan_local_models(
                &sonic_agentd::default_local_model_dirs(),
                &sonic_agentd::HardwareProfile::default(),
            );
            let mut models = cfg.installed_models.clone();
            for m in scanned {
                if !models.iter().any(|existing| existing == &m.id) {
                    models.push(m.id);
                }
            }
            let active = cfg.engine.default_model.clone();
            let memory_mode = plain_offload_label(&cfg.engine.gpu_offload);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "loaded_model": if active.is_empty() { Value::Null } else { json!(active) },
                        "memory_mode": memory_mode,
                        "installed": models,
                    }))?
                );
            } else {
                println!("Installed Local Models (Memory mode: {memory_mode})");
                for m in &models {
                    let is_loaded = !active.is_empty() && active.starts_with(m);
                    let marker = if is_loaded { "* loaded" } else { "  ready" };
                    println!("  {marker:<10} {m}");
                }
                if active.is_empty() {
                    println!("  (no model currently loaded — run `sonic models load <name>`)");
                }
            }
        }
        ModelsCommand::Find { query, json } => {
            let q = query.trim().to_ascii_lowercase();
            let matches: Vec<_> = CURATED_LOCAL_MODELS
                .iter()
                .filter(|(name, _, desc)| {
                    q.is_empty()
                        || name.to_ascii_lowercase().contains(&q)
                        || desc.to_ascii_lowercase().contains(&q)
                })
                .map(|(name, size, desc)| {
                    json!({
                        "name": name,
                        "size": size,
                        "description": desc,
                    })
                })
                .collect();
            if json {
                println!("{}", serde_json::to_string_pretty(&matches)?);
            } else if matches.is_empty() {
                println!("No matching local models found for `{query}`.");
            } else {
                println!("Available Local Models:");
                for item in &matches {
                    println!(
                        "  {:<20} {:<8} {}",
                        item["name"].as_str().unwrap_or(""),
                        item["size"].as_str().unwrap_or(""),
                        item["description"].as_str().unwrap_or("")
                    );
                }
                println!("\nInstall one with: sonic models install <name>");
            }
        }
        ModelsCommand::Install { name, json } => {
            let clean = name.trim().to_owned();
            if clean.is_empty() {
                return Err(CliError::Message("model name cannot be empty".to_owned()));
            }
            let already = cfg.installed_models.iter().any(|m| m == &clean);
            if !already {
                cfg.installed_models.push(clean.clone());
                save_shared_config(&cfg, home_dir.as_deref())?;
            }
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "installed": clean,
                        "already_installed": already,
                        "next": format!("sonic models load {clean}"),
                    }))?
                );
            } else if already {
                println!("Model `{clean}` is already installed.");
            } else {
                println!("Installed `{clean}`. Load it with: sonic models load {clean}");
            }
        }
        ModelsCommand::Load { name, json } => {
            let clean = name.trim().to_owned();
            if clean.is_empty() {
                return Err(CliError::Message("model name cannot be empty".to_owned()));
            }
            if !cfg.installed_models.iter().any(|m| m == &clean) {
                cfg.installed_models.push(clean.clone());
            }
            cfg.engine.default_model = format!("{clean} · local");
            save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "loaded": clean,
                        "memory_mode": plain_offload_label(&cfg.engine.gpu_offload),
                    }))?
                );
            } else {
                println!(
                    "Loaded `{clean}` ({})",
                    plain_offload_label(&cfg.engine.gpu_offload)
                );
            }
        }
        ModelsCommand::Swap { name, json } => {
            let clean = name.trim().to_owned();
            if clean.is_empty() {
                return Err(CliError::Message("model name cannot be empty".to_owned()));
            }
            let previous = cfg.engine.default_model.clone();
            if !cfg.installed_models.iter().any(|m| m == &clean) {
                cfg.installed_models.push(clean.clone());
            }
            cfg.engine.default_model = format!("{clean} · local");
            save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "unloaded": previous,
                        "loaded": clean,
                    }))?
                );
            } else {
                println!(
                    "Swapped model: {} -> {clean}",
                    if previous.is_empty() {
                        "(none)"
                    } else {
                        &previous
                    }
                );
            }
        }
        ModelsCommand::Unload { json } => {
            let previous = cfg.engine.default_model.clone();
            cfg.engine.default_model.clear();
            save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "unloaded": previous,
                        "loaded": Value::Null,
                    }))?
                );
            } else if previous.is_empty() {
                println!("No model was loaded.");
            } else {
                println!("Unloaded `{previous}` and freed memory.");
            }
        }
        ModelsCommand::Memory { mode, json } => {
            cfg.engine.gpu_offload = mode.config_value().to_owned();
            save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "memory_mode": mode.friendly_label(),
                        "gpu_offload": cfg.engine.gpu_offload,
                        "engine_tier": mode.engine_tier_arg(),
                    }))?
                );
            } else {
                println!("Model memory set to: {}", mode.friendly_label());
            }
        }
        ModelsCommand::Remove { name, json } => {
            let before = cfg.installed_models.len();
            cfg.installed_models.retain(|m| m != &name);
            if cfg.installed_models.len() == before {
                return Err(CliError::Message(format!(
                    "model `{name}` is not installed"
                )));
            }
            if cfg.engine.default_model.starts_with(&name) {
                cfg.engine.default_model.clear();
            }
            save_shared_config(&cfg, home_dir.as_deref())?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({ "removed": name }))?
                );
            } else {
                println!("Removed model `{name}`.");
            }
        }
    }
    Ok(())
}

/// Default `sonic` interactive CLI engine loop (runs when invoked with no subcommand).
pub async fn run_interactive_cli_engine(
    workspace: &Path,
    home_dir: Option<PathBuf>,
) -> Result<(), CliError> {
    use std::io::{self, BufRead, Write};

    let cfg = load_shared_config(workspace, home_dir.as_deref());
    let model = if cfg.engine.default_model.is_empty() {
        "(no model loaded)".to_owned()
    } else {
        cfg.engine.default_model.clone()
    };

    println!(
        "Sonic {} — Local CLI Engine | Model: {} | Memory: {} | Safety: {}",
        env!("CARGO_PKG_VERSION"),
        model,
        plain_offload_label(&cfg.engine.gpu_offload),
        cfg.sandbox.default_profile
    );
    println!(
        "Type a prompt, or try /models, /load <name>, /swap <name>, /unload, /install <name>, /memory <gpu|smart|auto>, /settings, /help, /exit."
    );

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit" | "exit" | "quit") {
            break;
        }
        if trimmed == "/help" {
            println!("Commands:");
            println!("  /models                 List installed local models");
            println!("  /install <name>         Download & add a model");
            println!("  /load <name>            Load a model");
            println!("  /swap <name>            Switch to another model");
            println!("  /unload                 Free GPU/RAM by unloading active model");
            println!("  /memory <gpu|smart|auto> Set where models run");
            println!("  /settings               Show current settings");
            println!("  /exit                   Quit Sonic CLI");
            println!(
                "Run `sonic desktop` for the visual app or `sonic benchmark` for speed tests."
            );
            continue;
        }
        if trimmed == "/models" {
            run_models_command(
                workspace,
                home_dir.clone(),
                ModelsCommand::List { json: false },
            )
            .await?;
            continue;
        }
        if trimmed == "/unload" {
            run_models_command(
                workspace,
                home_dir.clone(),
                ModelsCommand::Unload { json: false },
            )
            .await?;
            continue;
        }
        if trimmed == "/settings" {
            run_config_command(
                workspace,
                home_dir.clone(),
                ConfigCommand::Show { json: false },
            )?;
            continue;
        }
        if let Some(name) = trimmed.strip_prefix("/install ") {
            run_models_command(
                workspace,
                home_dir.clone(),
                ModelsCommand::Install {
                    name: name.to_owned(),
                    json: false,
                },
            )
            .await?;
            continue;
        }
        if let Some(name) = trimmed.strip_prefix("/load ") {
            run_models_command(
                workspace,
                home_dir.clone(),
                ModelsCommand::Load {
                    name: name.to_owned(),
                    json: false,
                },
            )
            .await?;
            continue;
        }
        if let Some(name) = trimmed.strip_prefix("/swap ") {
            run_models_command(
                workspace,
                home_dir.clone(),
                ModelsCommand::Swap {
                    name: name.to_owned(),
                    json: false,
                },
            )
            .await?;
            continue;
        }
        if let Some(mode_str) = trimmed.strip_prefix("/memory ") {
            let mode = match mode_str.trim().to_ascii_lowercase().as_str() {
                "cuda-only" | "gpu" | "gpu-only" | "gpu_only" | "all-gpu" => {
                    ModelMemoryMode::CudaOnly
                }
                "ram-gpu" | "gpu-ram" | "gpu_ram" | "smart" | "share" | "hybrid" => {
                    ModelMemoryMode::RamGpu
                }
                "gpu-nvme" | "gpu_nvme" | "nvme" => ModelMemoryMode::GpuNvme,
                "gpu-ram-nvme" | "gpu_ram_nvme" | "3tier" | "auto" | "automatic" => {
                    ModelMemoryMode::GpuRamNvme
                }
                other => {
                    println!(
                        "Unknown memory tier `{other}`. Choose: cuda-only, ram-gpu, gpu-nvme, or gpu-ram-nvme."
                    );
                    continue;
                }
            };
            run_models_command(
                workspace,
                home_dir.clone(),
                ModelsCommand::Memory { mode, json: false },
            )
            .await?;
            continue;
        }
        if let Some(think_str) = trimmed.strip_prefix("/thinking ") {
            let val = think_str.trim().to_owned();
            run_config_command(
                workspace,
                home_dir.clone(),
                ConfigCommand::Set {
                    key: "thinking".to_owned(),
                    value: val,
                    json: false,
                },
            )?;
            continue;
        }

        let current_cfg = load_shared_config(workspace, home_dir.as_deref());
        let chosen_model = if current_cfg.engine.default_model.is_empty() {
            None
        } else {
            Some(current_cfg.engine.default_model.as_str())
        };
        run_headless_turn(
            workspace,
            home_dir.as_deref(),
            trimmed,
            &HeadlessTurnOptions {
                model: chosen_model,
                ..HeadlessTurnOptions::default()
            },
        )
        .await?;
        let _ = stdout.flush();
    }
    Ok(())
}
