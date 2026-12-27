//! `BuildFixerLoop` orchestration contract feeding unified `Diagnostic` items into Sonic's agent or UI.

use crate::diagnostic::{Diagnostic, Severity};
use crate::error::CheckerError;
use crate::runner::{CheckerRunner, RunReport, RunRequest};
use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;

/// Configuration governing iterative checker-driven agent repair cycles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FixLoopConfig {
    /// Maximum check -> fix -> re-verify rounds before stopping.
    pub max_iterations: u32,
    /// When `true`, warnings also require resolution (not only errors).
    pub treat_warnings_as_errors: bool,
    /// Stop early if two consecutive rounds report the exact same set of diagnostic fingerprints.
    pub stop_on_stagnation: bool,
}

impl Default for FixLoopConfig {
    fn default() -> Self {
        Self {
            max_iterations: 5,
            treat_warnings_as_errors: false,
            stop_on_stagnation: true,
        }
    }
}

/// Structured payload delivered to the agent or UI on each failing iteration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixIterationInput {
    /// 1-based iteration index.
    pub iteration: u32,
    /// Remaining maximum iterations after this round.
    pub remaining_iterations: u32,
    /// Actionable unified diagnostics (`file`, `line`, `col`, `severity`, `code`, `checker`, `message`, `fix_hint`).
    pub diagnostics: Vec<Diagnostic>,
    /// Concise human/prompt summary grouped by checker.
    pub summary: String,
}

/// Action returned by the agent/UI after inspecting `FixIterationInput`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentFixAction {
    /// Agent applied edits and requests a fresh re-verification run.
    AppliedEdits {
        /// Files modified by the agent.
        modified_files: Vec<std::path::PathBuf>,
        /// Optional summary note from the agent.
        note: String,
    },
    /// Agent/user chose to abort further automated fix iterations.
    Abort {
        /// Reason for aborting.
        reason: String,
    },
}

/// Async handler contract implemented by Sonic's agent runtime or GUI bridge.
pub trait FixAgentHandler: Send + Sync {
    /// Processes the diagnostics for an iteration and returns the action taken.
    fn handle_diagnostics(
        &self,
        input: FixIterationInput,
    ) -> BoxFuture<'static, Result<AgentFixAction, CheckerError>>;
}

/// Terminal status of a `BuildFixerLoop` execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FixLoopOutcome {
    /// Zero actionable diagnostics remain.
    Clean,
    /// Reached `max_iterations` with remaining diagnostics.
    MaxIterationsReached,
    /// Consecutive iterations produced identical diagnostic fingerprints.
    Stagnated,
    /// Aborted explicitly by the agent or user.
    Aborted {
        /// Reason supplied by the handler.
        reason: String,
    },
}

/// Record of a single check-and-fix iteration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixIterationRecord {
    /// 1-based iteration number.
    pub iteration: u32,
    /// Number of actionable diagnostics seen at the start of the iteration.
    pub actionable_count: usize,
    /// Total diagnostics reported by the checkers in this iteration.
    pub total_diagnostics: usize,
    /// Action taken by the handler, if invoked.
    pub action: Option<AgentFixAction>,
}

/// Final report returned by `BuildFixerLoop::execute`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixLoopReport {
    /// Final outcome.
    pub outcome: FixLoopOutcome,
    /// Ordered history of every iteration executed.
    pub iterations: Vec<FixIterationRecord>,
    /// Final checker `RunReport`.
    pub final_report: RunReport,
    /// Total diagnostics eliminated between round 1 and the final round.
    pub diagnostics_resolved: usize,
    /// Total wall-clock duration in milliseconds.
    pub total_duration_ms: u64,
}

/// Orchestrates iterative check -> diagnose -> agent/UI fix -> re-verify loops.
pub struct BuildFixerLoop {
    runner: Arc<CheckerRunner>,
    config: FixLoopConfig,
}

impl BuildFixerLoop {
    /// Creates a new `BuildFixerLoop` wrapping a shared `CheckerRunner`.
    #[must_use]
    pub fn new(runner: Arc<CheckerRunner>, config: FixLoopConfig) -> Self {
        Self { runner, config }
    }

    /// Runs the iterative build-and-fix orchestration contract against `handler`.
    pub async fn execute(
        &self,
        base_request: RunRequest,
        handler: &dyn FixAgentHandler,
    ) -> Result<FixLoopReport, CheckerError> {
        let started = Instant::now();
        let max_iters = self.config.max_iterations.max(1);
        let mut iterations = Vec::new();
        let mut previous_fps: Option<BTreeSet<String>> = None;
        let mut initial_actionable: Option<usize> = None;

        for iter_idx in 1..=max_iters {
            let report = self.runner.run(base_request.clone()).await?;
            let actionable: Vec<Diagnostic> = report
                .diagnostics
                .iter()
                .filter(|d| self.is_actionable(d))
                .cloned()
                .collect();

            let initial = *initial_actionable.get_or_insert(actionable.len());

            if actionable.is_empty() {
                iterations.push(FixIterationRecord {
                    iteration: iter_idx,
                    actionable_count: 0,
                    total_diagnostics: report.diagnostics.len(),
                    action: None,
                });
                return Ok(FixLoopReport {
                    outcome: FixLoopOutcome::Clean,
                    iterations,
                    final_report: report,
                    diagnostics_resolved: initial,
                    total_duration_ms: u64::try_from(started.elapsed().as_millis())
                        .unwrap_or(u64::MAX),
                });
            }

            let current_fps: BTreeSet<String> =
                actionable.iter().map(Diagnostic::fingerprint).collect();
            if self.config.stop_on_stagnation
                && previous_fps
                    .as_ref()
                    .is_some_and(|prev| prev == &current_fps)
            {
                iterations.push(FixIterationRecord {
                    iteration: iter_idx,
                    actionable_count: actionable.len(),
                    total_diagnostics: report.diagnostics.len(),
                    action: None,
                });
                return Ok(FixLoopReport {
                    outcome: FixLoopOutcome::Stagnated,
                    iterations,
                    final_report: report,
                    diagnostics_resolved: initial.saturating_sub(actionable.len()),
                    total_duration_ms: u64::try_from(started.elapsed().as_millis())
                        .unwrap_or(u64::MAX),
                });
            }
            previous_fps = Some(current_fps);

            if iter_idx == max_iters {
                iterations.push(FixIterationRecord {
                    iteration: iter_idx,
                    actionable_count: actionable.len(),
                    total_diagnostics: report.diagnostics.len(),
                    action: None,
                });
                return Ok(FixLoopReport {
                    outcome: FixLoopOutcome::MaxIterationsReached,
                    iterations,
                    final_report: report,
                    diagnostics_resolved: initial.saturating_sub(actionable.len()),
                    total_duration_ms: u64::try_from(started.elapsed().as_millis())
                        .unwrap_or(u64::MAX),
                });
            }

            let summary = format_diagnostics_summary(&actionable);
            let input = FixIterationInput {
                iteration: iter_idx,
                remaining_iterations: max_iters - iter_idx,
                diagnostics: actionable.clone(),
                summary,
            };

            let action = handler.handle_diagnostics(input).await?;
            let aborted_reason = match &action {
                AgentFixAction::Abort { reason } => Some(reason.clone()),
                AgentFixAction::AppliedEdits { .. } => None,
            };

            iterations.push(FixIterationRecord {
                iteration: iter_idx,
                actionable_count: actionable.len(),
                total_diagnostics: report.diagnostics.len(),
                action: Some(action),
            });

            if let Some(reason) = aborted_reason {
                return Ok(FixLoopReport {
                    outcome: FixLoopOutcome::Aborted { reason },
                    iterations,
                    final_report: report,
                    diagnostics_resolved: initial.saturating_sub(actionable.len()),
                    total_duration_ms: u64::try_from(started.elapsed().as_millis())
                        .unwrap_or(u64::MAX),
                });
            }
        }

        unreachable!("loop terminates on clean, stagnation, abort, or iter_idx == max_iters")
    }

    #[must_use]
    fn is_actionable(&self, diag: &Diagnostic) -> bool {
        if self.config.treat_warnings_as_errors {
            matches!(diag.severity, Severity::Error | Severity::Warning)
        } else {
            diag.severity == Severity::Error
        }
    }
}

#[must_use]
fn format_diagnostics_summary(diagnostics: &[Diagnostic]) -> String {
    let mut errors = 0usize;
    let mut warnings = 0usize;
    let mut checkers = BTreeSet::new();
    for d in diagnostics {
        match d.severity {
            Severity::Error => errors += 1,
            Severity::Warning => warnings += 1,
            Severity::Info | Severity::Hint => {}
        }
        checkers.insert(d.checker.as_str());
    }
    let checker_list: Vec<&str> = checkers.into_iter().collect();
    format!(
        "{} actionable diagnostic(s) ({errors} error(s), {warnings} warning(s)) from [{}]",
        diagnostics.len(),
        checker_list.join(", ")
    )
}
