namespace SonicStudio.Core.Models;

public sealed record GitWorktreeInfo(
    string Path,
    string Branch,
    string HeadCommit,
    bool IsBare,
    bool IsCurrent,
    int ModifiedCount);

public enum DiffLineKind
{
    Context,
    Added,
    Removed,
    Header
}

public sealed record SplitDiffRow(
    int? LeftLineNumber,
    string LeftText,
    DiffLineKind LeftKind,
    int? RightLineNumber,
    string RightText,
    DiffLineKind RightKind);

public sealed record DiffFileEntry(
    string FilePath,
    string StatusCode,
    int Additions,
    int Deletions,
    IReadOnlyList<SplitDiffRow> Rows);

public sealed record AgentThreadStatus(
    string ThreadId,
    string Name,
    string WorktreeBranch,
    string State,
    string SharedKvPrefixHash,
    double TokensPerSec,
    int ActiveTokens);

public sealed record MemoryEntry(
    string Id,
    string Title,
    string Content,
    string Category,
    bool IsPinned,
    double RelevanceScore,
    DateTimeOffset UpdatedAt);

public sealed record MemoryFilesBundle(
    string MemoryMdPath,
    string MemoryMdContent,
    string UserMdPath,
    string UserMdContent);

public sealed record SkillDocument(
    string Id,
    string Name,
    string Description,
    string FilePath,
    string SourceScope,
    string MarkdownContent,
    bool IsEnabled,
    bool IsPinned,
    int EstimatedTokens);

public sealed record McpServerConfig(
    string Id,
    string Name,
    string Transport, // "stdio" | "http-sse"
    string EndpointOrCommand,
    bool IsConnected,
    string ApprovalMode, // "Ask" | "AutoSafe" | "FullAuto"
    IReadOnlyList<string> Tools,
    IReadOnlyList<string> Resources,
    IReadOnlyList<string> Prompts,
    IReadOnlyList<string> RecentLogs);

public sealed record SandboxPolicyModel(
    string FilePath,
    string ApprovalMode,
    int MaxCommandTimeoutSecs,
    int MaxMemoryMb,
    bool AllowNetwork,
    string RawToml);

public sealed record CronRunLog(
    DateTimeOffset Timestamp,
    bool Success,
    int DurationMs,
    string Summary);

public sealed record CronJobItem(
    string Id,
    string Name,
    string CronExpression,
    string PromptOrCommand,
    bool IsEnabled,
    string NextRunDisplay,
    IReadOnlyList<CronRunLog> History);
