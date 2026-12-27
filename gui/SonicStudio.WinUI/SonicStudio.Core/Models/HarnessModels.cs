namespace SonicStudio.Core.Models;

public enum ThreadStatus
{
    Running,
    NeedsApproval,
    Idle,
    Failed
}

public enum SandboxProfileKind
{
    Strict,
    Standard,
    Relaxed,
    Custom
}

public enum AutonomyMode
{
    Auto,
    Supervised,
    Manual
}

public enum ReasoningEffort
{
    Low,
    Medium,
    High,
    Max
}

public enum PrStatusKind
{
    None,
    Draft,
    Open,
    ChecksPassing,
    ChecksFailing,
    Merged,
    Closed
}

public enum InboxFilterKind
{
    All,
    Active,
    NeedsMe,
    Failed,
    Settled,
    Starred
}

public enum InboxSortKind
{
    Recent,
    Priority,
    Status
}

public enum SnoozePreset
{
    OneHour,
    TomorrowNineAm,
    NextMonday
}

public enum TimelineEntryKind
{
    UserMessage,
    AssistantMessage,
    Reasoning,
    ToolCall,
    Diff,
    Approval,
    Diagnostic,
    Error
}

public sealed record ThreadTimelineEntry(
    string Id,
    TimelineEntryKind Kind,
    string Author,
    string Title,
    string Content,
    DateTimeOffset Timestamp,
    int TokenCount,
    bool IsCollapsed = false,
    int DiffAdded = 0,
    int DiffRemoved = 0,
    string? ToolName = null,
    string? DiagnosticSeverity = null,
    string? ApprovalStatus = null,
    string BranchId = "main");

public sealed record InboxThread(
    string Id,
    string Title,
    string Project,
    string ModelName,
    SandboxProfileKind SandboxProfile,
    AutonomyMode Autonomy,
    ReasoningEffort Reasoning,
    bool SpeedMode,
    ThreadStatus Status,
    int? PrNumber,
    PrStatusKind PrStatus,
    bool IsUnread,
    bool IsPinned,
    bool IsStarred,
    bool IsArchived,
    bool IsSettled,
    string? SettledReason,
    DateTimeOffset? SnoozedUntil,
    int TokensUsed,
    double EstimatedCostUsd,
    string SuggestedAction,
    string? LiveActivityText,
    DateTimeOffset LastActivityAt,
    DateTimeOffset CreatedAt,
    string BranchId,
    IReadOnlyList<ThreadTimelineEntry> Timeline);

public sealed record InboxQueryResult(
    IReadOnlyList<InboxThread> Active,
    IReadOnlyList<InboxThread> Settled,
    int SnoozedCount,
    int ArchivedCount);

public sealed record FuzzySearchHit(
    string Kind, // "thread" | "command" | "view" | "skill"
    string Id,
    string Title,
    string Subtitle,
    string RouteOrAction,
    int Score);

public sealed record CapabilitiesReport(
    SandboxProfileKind Profile,
    string Summary,
    IReadOnlyList<string> FileSystemReadRoots,
    IReadOnlyList<string> FileSystemWriteRoots,
    IReadOnlyList<string> BlockedPaths,
    string NetworkPolicy,
    IReadOnlyList<string> AllowedHosts,
    bool ShellExecAllowed,
    IReadOnlyList<string> AllowedCommands,
    IReadOnlyList<string> DeniedCommands,
    int MaxTimeoutSeconds,
    int MaxMemoryMb,
    bool CanAccessGitWrite,
    bool CanAccessGpu,
    bool CanModifyEnv,
    bool CowOverlayEnabled);

public sealed record CowOverlayEntry(
    string RelativePath,
    string ChangeKind, // "Modified" | "Added" | "Deleted"
    int LinesAdded,
    int LinesRemoved,
    string DiffPreview);

public sealed record AuditLogEntry(
    int Sequence,
    DateTimeOffset Timestamp,
    string Actor,
    string Action,
    string Target,
    string Outcome,
    string PreviousHash,
    string EntryHash);

public sealed record RegistrySkillItem(
    string Slug,
    string Name,
    string Publisher,
    string Description,
    int InstallCount,
    int Stars,
    string PublisherReputation, // "Verified" | "Trusted" | "Community"
    string AuditStatus, // "Passed" | "Reviewed" | "Unverified"
    string License,
    string Version,
    string SkillMarkdownPreview,
    string ScriptPreview,
    string Sha256,
    bool IsInstalled);

public sealed record SkillLockEntry(
    string Slug,
    string Version,
    string Sha256,
    string Source,
    DateTimeOffset InstalledAt);

public sealed record AgentInteropTarget(
    string Key,
    string FolderName,
    string DisplayName,
    bool Enabled);

public enum SubAgentRoleState
{
    Idle,
    Working,
    Waiting,
    Debating,
    Completed,
    Paused
}

public enum ConsensusMode
{
    Majority,
    Unanimous,
    Judge
}

public sealed record SubAgentRole(
    string Id,
    string Name,
    string Specialty,
    string DefaultModel,
    SubAgentRoleState State,
    string CurrentTask,
    int TokenBudget,
    int TokensUsed,
    double CostBudgetUsd,
    double CostUsedUsd,
    string ParentRoleId,
    int Priority);

public sealed record SwarmDebateVote(
    string RoleName,
    string Position,
    double Confidence);

public sealed record SwarmDebateState(
    string Topic,
    ConsensusMode Mode,
    int MaxRounds,
    int CurrentRound,
    bool IsActive,
    bool ConsensusReached,
    string Summary,
    IReadOnlyList<SwarmDebateVote> Votes);

public enum DiagnosticSeverity
{
    Error = 0,
    Warning = 1,
    Info = 2,
    Hint = 3
}

public enum DiagnosticsGroupBy
{
    Severity,
    File,
    Checker
}

public sealed record LspServerInfo(
    string Id,
    string Name,
    string Language,
    string Binary,
    string Status, // "Running" | "Idle" | "Indexing" | "Stopped"
    bool ManagedBySonic,
    int DiagnosticsCount,
    int LatencyMs);

public sealed record CodeCheckerInfo(
    string Id,
    string Name,
    string Category,
    string Languages,
    bool Enabled,
    bool AutoFixCapable,
    int IssuesFound);

public sealed record UnifiedDiagnostic(
    string Id,
    string FilePath,
    int Line,
    int Column,
    DiagnosticSeverity Severity,
    string SourceChecker,
    string Code,
    string Message,
    bool IsNewSinceBaseline,
    bool CanAutoFix,
    string? ProposedFix);

public sealed record DiagnosticGroup(
    string GroupKey,
    int Count,
    int ErrorCount,
    int WarningCount,
    IReadOnlyList<UnifiedDiagnostic> Items);

public sealed record TerminalProfile(
    string Id,
    string DisplayName,
    string Executable,
    string ArgumentsPrefix);

public sealed record SonicUriRoute(
    string Route,
    string? ThreadId,
    IReadOnlyDictionary<string, string> QueryParams,
    string RawUri);
