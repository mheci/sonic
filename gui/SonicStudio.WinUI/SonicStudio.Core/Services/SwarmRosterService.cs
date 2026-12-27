using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

/// <summary>
/// Manages Sonic's 15 built-in named sub-agent roles, live swarm topology,
/// per-role token/cost budgets, and multi-agent debate/consensus orchestration.
/// </summary>
public sealed class SwarmRosterService
{
    private readonly List<SubAgentRole> _roles = [];

    public IReadOnlyList<SubAgentRole> Roles => _roles;
    public SwarmDebateState Debate { get; private set; }

    public int TotalTokenBudget => _roles.Sum(r => r.TokenBudget);
    public int TotalTokensUsed => _roles.Sum(r => r.TokensUsed);
    public double TotalCostBudgetUsd => Math.Round(_roles.Sum(r => r.CostBudgetUsd), 4);
    public double TotalCostUsedUsd => Math.Round(_roles.Sum(r => r.CostUsedUsd), 4);

    public event Action? Changed;

    public SwarmRosterService()
    {
        Seed15BuiltInRoles();
        Debate = new SwarmDebateState(
            Topic: "FP8_E4M3 KV eviction policy vs pinned RAM spill threshold on 8 GB RTX 4060",
            Mode: ConsensusMode.Majority,
            MaxRounds: 3,
            CurrentRound: 1,
            IsActive: false,
            ConsensusReached: false,
            Summary: "Ready to run structured debate across Reviewer, Profiler, and Security Auditor.",
            Votes:
            [
                new SwarmDebateVote("Profiler", "Pin PLE in RAM + FP8_E4M3 KV in VRAM (134 tok/s)", 0.94),
                new SwarmDebateVote("Reviewer", "Keep fallback guard for < 6 GB GPUs", 0.88),
                new SwarmDebateVote("Security Auditor", "Zero unsafe pointer casts outside verified CUDA kernel", 0.91)
            ]);
    }

    public SubAgentRole? GetById(string roleId)
        => _roles.FirstOrDefault(r => r.Id.Equals(roleId, StringComparison.OrdinalIgnoreCase));

    public bool UpdateRoleState(string roleId, SubAgentRoleState state, string? task = null)
    {
        int idx = _roles.FindIndex(r => r.Id.Equals(roleId, StringComparison.OrdinalIgnoreCase));
        if (idx < 0) return false;
        SubAgentRole cur = _roles[idx];
        _roles[idx] = cur with
        {
            State = state,
            CurrentTask = task ?? cur.CurrentTask
        };
        Changed?.Invoke();
        return true;
    }

    public bool UpdateRoleBudget(string roleId, int tokenBudget, double costBudgetUsd)
    {
        int idx = _roles.FindIndex(r => r.Id.Equals(roleId, StringComparison.OrdinalIgnoreCase));
        if (idx < 0) return false;
        SubAgentRole cur = _roles[idx];
        _roles[idx] = cur with
        {
            TokenBudget = Math.Max(1_000, tokenBudget),
            CostBudgetUsd = Math.Max(0.0, Math.Round(costBudgetUsd, 4))
        };
        Changed?.Invoke();
        return true;
    }

    public SwarmDebateState StartDebate(string topic, ConsensusMode mode, int maxRounds = 3)
    {
        Debate = new SwarmDebateState(
            Topic: string.IsNullOrWhiteSpace(topic) ? Debate.Topic : topic.Trim(),
            Mode: mode,
            MaxRounds: Math.Clamp(maxRounds, 1, 7),
            CurrentRound: 1,
            IsActive: true,
            ConsensusReached: false,
            Summary: $"Round 1/{Math.Clamp(maxRounds, 1, 7)} started under {mode} consensus.",
            Votes:
            [
                new SwarmDebateVote("Planner", "Decompose into isolated worktree tasks", 0.89),
                new SwarmDebateVote("Reviewer", "Enforce zero-warning gate before merge", 0.95),
                new SwarmDebateVote("Security Auditor", "Keep Strict/Standard sandbox isolation", 0.93)
            ]);

        UpdateRoleState("planner", SubAgentRoleState.Debating, "Debating architecture");
        UpdateRoleState("reviewer", SubAgentRoleState.Debating, "Evaluating risk tradeoffs");
        UpdateRoleState("security-auditor", SubAgentRoleState.Debating, "Auditing capability boundary");
        Changed?.Invoke();
        return Debate;
    }

    public SwarmDebateState AdvanceDebateRound()
    {
        int nextRound = Math.Min(Debate.MaxRounds, Debate.CurrentRound + 1);
        bool reached = nextRound >= Debate.MaxRounds;
        Debate = Debate with
        {
            CurrentRound = nextRound,
            IsActive = !reached,
            ConsensusReached = reached,
            Summary = reached
                ? $"Consensus reached ({Debate.Mode}) after {nextRound} rounds: proceed with sandboxed worktree implementation."
                : $"Round {nextRound}/{Debate.MaxRounds} in progress — refining patch plan."
        };
        if (reached)
        {
            UpdateRoleState("planner", SubAgentRoleState.Completed, "Consensus plan locked");
            UpdateRoleState("reviewer", SubAgentRoleState.Idle, "Standing by for diff review");
            UpdateRoleState("security-auditor", SubAgentRoleState.Idle, "Audit checklist armed");
        }
        Changed?.Invoke();
        return Debate;
    }

    private void Seed15BuiltInRoles()
    {
        _roles.AddRange(
        [
            new("scout", "Scout", "Fast codebase recon, symbol mapping & dependency discovery", "Huihui-gemma-4-E4B-it-qat", SubAgentRoleState.Completed, "Mapped gui/SonicStudio.WinUI/ & crates/", 32_000, 8_420, 0.00, 0.00, "coordinator", 1),
            new("planner", "Planner", "Architecture specs, DAG task decomposition & risk analysis", "claude-sonnet-4.6", SubAgentRoleState.Working, "Drafting Inbox V2 & Sandbox rollout plan", 64_000, 14_200, 0.40, 0.06, "coordinator", 1),
            new("implementer", "Implementer", "Surgical feature implementation across C#, Rust & CUDA", "gpt-5.4", SubAgentRoleState.Working, "Implementing WinUI 3 Desktop Harness views", 128_000, 31_400, 0.80, 0.14, "planner", 1),
            new("refactorer", "Refactorer", "Deep module extraction, interface tightening & dead-code cleanup", "Huihui-gemma-4-E4B-it-qat", SubAgentRoleState.Idle, "Ready for post-feature cleanup", 48_000, 2_100, 0.15, 0.00, "planner", 2),
            new("debugger", "Debugger", "Root-cause isolation, crash dumps & deterministic repros", "claude-sonnet-4.6", SubAgentRoleState.Idle, "Monitoring runtime logs", 64_000, 4_800, 0.35, 0.02, "implementer", 2),
            new("tester", "Tester", "Unit, integration, property & regression test suites", "Huihui-gemma-4-E4B-it-qat", SubAgentRoleState.Working, "Verifying InboxService & CapabilitiesReport tests", 64_000, 11_900, 0.10, 0.00, "implementer", 1),
            new("reviewer", "Reviewer", "Diff review against standards, edge cases & spec parity", "claude-sonnet-4.6", SubAgentRoleState.Waiting, "Queued for pre-commit diff check", 48_000, 6_300, 0.30, 0.03, "coordinator", 2),
            new("security-auditor", "Security Auditor", "Sandbox ACLs, secret leaks, supply-chain & skill trust audits", "claude-sonnet-4.6", SubAgentRoleState.Working, "Scanning skills.sh scripts & CoW boundaries", 48_000, 9_150, 0.30, 0.04, "coordinator", 1),
            new("build-fixer", "Build Fixer", "Zero-warning compiler, linker & analyzer error resolution", "Huihui-gemma-4-E4B-it-qat", SubAgentRoleState.Idle, "Watching TreatWarningsAsErrors gate", 48_000, 3_400, 0.10, 0.00, "implementer", 1),
            new("docs-writer", "Docs Writer", "Accurate docs, specs, changelogs & inline API references", "Huihui-gemma-4-E4B-it-qat", SubAgentRoleState.Idle, "Ready for release notes update", 32_000, 1_850, 0.05, 0.00, "planner", 3),
            new("git-hand", "Git Hand", "Worktree isolation, clean commits, rebases & PR hygiene", "Huihui-gemma-4-E4B-it-qat", SubAgentRoleState.Idle, "Tracking branch swarm/winui-harness", 24_000, 1_240, 0.05, 0.00, "coordinator", 2),
            new("profiler", "Profiler", "GPU sm_89 kernels, KV latency, cold-start & memory profiling", "Huihui-gemma-4-E4B-it-qat", SubAgentRoleState.Working, "Tracking WinUI cold-start (<1000ms) & 134 tok/s", 48_000, 7_600, 0.10, 0.00, "coordinator", 2),
            new("upgrader", "Upgrader", "SDK migrations, dependency bumps & breaking-change adapters", "gpt-5.4", SubAgentRoleState.Idle, "WindowsAppSDK 1.8 & net10.0 current", 48_000, 0, 0.25, 0.00, "planner", 3),
            new("ui-agent", "UI Agent", "Malleable UI DSL, themes, RTL layout & visual polish", "claude-sonnet-4.6", SubAgentRoleState.Working, "Tuning Sonic Dark Charcoal+Cyan & Arabic RTL", 64_000, 12_800, 0.35, 0.05, "implementer", 1),
            new("packager", "Packager", "Release x64 builds, installers, symbols & artifact signing", "Huihui-gemma-4-E4B-it-qat", SubAgentRoleState.Idle, "Ready for Release x64 verification", 32_000, 920, 0.05, 0.00, "git-hand", 3)
        ]);
    }
}
