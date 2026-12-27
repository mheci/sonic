using System.Globalization;
using System.Text;
using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

/// <summary>
/// Manages Sonic's flat, T3 Code-inspired Inbox thread lifecycle:
/// active/settled partitioning, configurable inactivity &amp; PR-merge auto-settle,
/// instant unsettle on new activity, snooze presets, filters, fuzzy search, bulk actions, fork, and export.
/// </summary>
public sealed class InboxService
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true
    };

    private readonly Func<DateTimeOffset> _clock;
    private readonly List<InboxThread> _threads = [];
    private int _autoSettleInactivityDays = 3;

    public int AutoSettleInactivityDays
    {
        get => _autoSettleInactivityDays;
        set
        {
            _autoSettleInactivityDays = Math.Clamp(value, 1, 90);
            ApplyAutoSettleRules();
        }
    }

    public IReadOnlyList<InboxThread> Threads => _threads;

    public event Action? Changed;

    public InboxService(Func<DateTimeOffset>? clock = null, bool seedDefaults = true)
    {
        _clock = clock ?? (() => DateTimeOffset.Now);
        if (seedDefaults)
        {
            SeedDefaultThreads();
        }
        ApplyAutoSettleRules();
    }

    public InboxThread? GetById(string threadId)
        => _threads.FirstOrDefault(t => t.Id.Equals(threadId, StringComparison.OrdinalIgnoreCase));

    public IReadOnlyList<string> GetProjects()
        => _threads
            .Where(t => !t.IsArchived)
            .Select(t => t.Project)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
            .ToList();

    public void ApplyAutoSettleRules()
    {
        DateTimeOffset now = _clock();
        TimeSpan threshold = TimeSpan.FromDays(_autoSettleInactivityDays);
        bool mutated = false;

        for (int i = 0; i < _threads.Count; i++)
        {
            InboxThread t = _threads[i];
            if (t.IsArchived || t.IsSettled) continue;

            if (t.PrStatus is PrStatusKind.Merged or PrStatusKind.Closed)
            {
                string reason = t.PrStatus == PrStatusKind.Merged
                    ? $"PR #{t.PrNumber} merged"
                    : $"PR #{t.PrNumber} closed";
                _threads[i] = t with
                {
                    IsSettled = true,
                    SettledReason = reason,
                    Status = ThreadStatus.Idle,
                    LiveActivityText = null,
                    SuggestedAction = "Unsettle"
                };
                mutated = true;
            }
            else if (t.Status == ThreadStatus.Idle && (now - t.LastActivityAt) >= threshold)
            {
                _threads[i] = t with
                {
                    IsSettled = true,
                    SettledReason = $"Inactive >= {_autoSettleInactivityDays}d",
                    LiveActivityText = null,
                    SuggestedAction = "Unsettle"
                };
                mutated = true;
            }
        }

        if (mutated)
        {
            Changed?.Invoke();
        }
    }

    public InboxThread CreateThread(
        string title,
        string project = "sonic",
        string modelName = "Huihui-gemma-4-E4B-it-qat",
        SandboxProfileKind sandbox = SandboxProfileKind.Standard)
    {
        DateTimeOffset now = _clock();
        string id = "thr-" + Guid.NewGuid().ToString("N")[..8];
        ThreadTimelineEntry welcome = new(
            Id: "ent-" + Guid.NewGuid().ToString("N")[..8],
            Kind: TimelineEntryKind.AssistantMessage,
            Author: "Sonic Harness",
            Title: "Session Initialized",
            Content: $"Started thread **{title.Trim()}** in `{project}` using `{modelName}` ({sandbox} sandbox).",
            Timestamp: now,
            TokenCount: 38);

        InboxThread created = new(
            Id: id,
            Title: string.IsNullOrWhiteSpace(title) ? "Untitled Thread" : title.Trim(),
            Project: string.IsNullOrWhiteSpace(project) ? "sonic" : project.Trim(),
            ModelName: modelName,
            SandboxProfile: sandbox,
            Autonomy: AutonomyMode.Supervised,
            Reasoning: ReasoningEffort.High,
            SpeedMode: true,
            Status: ThreadStatus.Idle,
            PrNumber: null,
            PrStatus: PrStatusKind.None,
            IsUnread: false,
            IsPinned: false,
            IsStarred: false,
            IsArchived: false,
            IsSettled: false,
            SettledReason: null,
            SnoozedUntil: null,
            TokensUsed: 38,
            EstimatedCostUsd: 0.0,
            SuggestedAction: "Settle",
            LiveActivityText: null,
            LastActivityAt: now,
            CreatedAt: now,
            BranchId: "main",
            Timeline: [welcome]);

        _threads.Insert(0, created);
        Changed?.Invoke();
        return created;
    }

    /// <summary>
    /// Appends new activity to a thread. If the thread was Settled or Snoozed, new activity instantly unsettles it back to Active.
    /// </summary>
    public InboxThread? RecordActivity(
        string threadId,
        ThreadTimelineEntry entry,
        ThreadStatus? newStatus = null,
        string? liveActivityText = null,
        double additionalCostUsd = 0.0)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return null;

        InboxThread cur = _threads[idx];
        List<ThreadTimelineEntry> updatedTimeline = [.. cur.Timeline, entry];
        ThreadStatus status = newStatus ?? cur.Status;
        string suggested = ComputeSuggestedAction(status, cur.PrStatus, isSettled: false);
        bool markUnread = entry.Kind is not TimelineEntryKind.UserMessage;

        InboxThread updated = cur with
        {
            Timeline = updatedTimeline,
            Status = status,
            IsSettled = false,
            SettledReason = null,
            SnoozedUntil = null,
            IsUnread = markUnread || cur.IsUnread,
            TokensUsed = cur.TokensUsed + Math.Max(0, entry.TokenCount),
            EstimatedCostUsd = Math.Round(cur.EstimatedCostUsd + Math.Max(0.0, additionalCostUsd), 4),
            LastActivityAt = entry.Timestamp,
            LiveActivityText = liveActivityText ?? (status == ThreadStatus.Running ? entry.Title : null),
            SuggestedAction = suggested
        };

        _threads[idx] = updated;
        Changed?.Invoke();
        return updated;
    }

    public bool UpdatePrStatus(string threadId, PrStatusKind prStatus, int? prNumber = null)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        InboxThread cur = _threads[idx];
        _threads[idx] = cur with
        {
            PrStatus = prStatus,
            PrNumber = prNumber ?? cur.PrNumber
        };
        ApplyAutoSettleRules();
        Changed?.Invoke();
        return true;
    }

    public bool Settle(string threadId, string? reason = null)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        InboxThread cur = _threads[idx];
        _threads[idx] = cur with
        {
            IsSettled = true,
            SettledReason = reason ?? "Manually settled",
            Status = cur.Status == ThreadStatus.Running ? ThreadStatus.Idle : cur.Status,
            LiveActivityText = null,
            IsUnread = false,
            SuggestedAction = "Unsettle"
        };
        Changed?.Invoke();
        return true;
    }

    public bool Unsettle(string threadId)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        InboxThread cur = _threads[idx];
        _threads[idx] = cur with
        {
            IsSettled = false,
            SettledReason = null,
            SnoozedUntil = null,
            LastActivityAt = _clock(),
            SuggestedAction = ComputeSuggestedAction(cur.Status, cur.PrStatus, isSettled: false)
        };
        Changed?.Invoke();
        return true;
    }

    public DateTimeOffset? Snooze(string threadId, SnoozePreset preset)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return null;

        DateTimeOffset now = _clock();
        DateTimeOffset until = ComputeSnoozeTarget(now, preset);
        _threads[idx] = _threads[idx] with
        {
            SnoozedUntil = until,
            IsUnread = false
        };
        Changed?.Invoke();
        return until;
    }

    public static DateTimeOffset ComputeSnoozeTarget(DateTimeOffset now, SnoozePreset preset)
    {
        return preset switch
        {
            SnoozePreset.OneHour => now.AddHours(1),
            SnoozePreset.TomorrowNineAm => new DateTimeOffset(
                now.Year, now.Month, now.Day, 9, 0, 0, now.Offset).AddDays(1),
            SnoozePreset.NextMonday => ComputeNextMondayNineAm(now),
            _ => now.AddHours(1)
        };
    }

    private static DateTimeOffset ComputeNextMondayNineAm(DateTimeOffset now)
    {
        int daysUntilMonday = ((int)DayOfWeek.Monday - (int)now.DayOfWeek + 7) % 7;
        if (daysUntilMonday == 0)
        {
            daysUntilMonday = 7;
        }
        DateTimeOffset baseMorning = new(now.Year, now.Month, now.Day, 9, 0, 0, now.Offset);
        return baseMorning.AddDays(daysUntilMonday);
    }

    public bool Rename(string threadId, string newTitle)
    {
        if (string.IsNullOrWhiteSpace(newTitle)) return false;
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        _threads[idx] = _threads[idx] with { Title = newTitle.Trim() };
        Changed?.Invoke();
        return true;
    }

    public bool SetUnread(string threadId, bool isUnread)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        _threads[idx] = _threads[idx] with { IsUnread = isUnread };
        Changed?.Invoke();
        return true;
    }

    public bool ToggleUnread(string threadId)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        _threads[idx] = _threads[idx] with { IsUnread = !_threads[idx].IsUnread };
        Changed?.Invoke();
        return true;
    }

    public bool TogglePin(string threadId)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        _threads[idx] = _threads[idx] with { IsPinned = !_threads[idx].IsPinned };
        Changed?.Invoke();
        return true;
    }

    public bool ToggleStar(string threadId)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        _threads[idx] = _threads[idx] with { IsStarred = !_threads[idx].IsStarred };
        Changed?.Invoke();
        return true;
    }

    public bool Archive(string threadId)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        _threads[idx] = _threads[idx] with { IsArchived = true, IsUnread = false };
        Changed?.Invoke();
        return true;
    }

    public bool Delete(string threadId)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        _threads.RemoveAt(idx);
        Changed?.Invoke();
        return true;
    }

    public InboxThread? ForkThread(string sourceThreadId, string? fromEntryId = null)
    {
        InboxThread? source = GetById(sourceThreadId);
        if (source is null) return null;

        DateTimeOffset now = _clock();
        List<ThreadTimelineEntry> copied = [];
        if (string.IsNullOrWhiteSpace(fromEntryId))
        {
            copied.AddRange(source.Timeline);
        }
        else
        {
            foreach (ThreadTimelineEntry entry in source.Timeline)
            {
                copied.Add(entry);
                if (entry.Id.Equals(fromEntryId, StringComparison.OrdinalIgnoreCase))
                {
                    break;
                }
            }
        }

        string forkBranch = $"fork-{now:HHmmss}";
        string id = "thr-" + Guid.NewGuid().ToString("N")[..8];
        InboxThread forked = source with
        {
            Id = id,
            Title = $"{source.Title} (Fork)",
            BranchId = forkBranch,
            Status = ThreadStatus.Idle,
            IsSettled = false,
            SettledReason = null,
            IsArchived = false,
            SnoozedUntil = null,
            IsUnread = false,
            LastActivityAt = now,
            CreatedAt = now,
            LiveActivityText = null,
            SuggestedAction = "Settle",
            Timeline = copied
        };

        _threads.Insert(0, forked);
        Changed?.Invoke();
        return forked;
    }

    public bool UpdateThreadSettings(
        string threadId,
        string? modelName = null,
        SandboxProfileKind? sandbox = null,
        AutonomyMode? autonomy = null,
        ReasoningEffort? reasoning = null,
        bool? speedMode = null)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        InboxThread cur = _threads[idx];
        _threads[idx] = cur with
        {
            ModelName = modelName ?? cur.ModelName,
            SandboxProfile = sandbox ?? cur.SandboxProfile,
            Autonomy = autonomy ?? cur.Autonomy,
            Reasoning = reasoning ?? cur.Reasoning,
            SpeedMode = speedMode ?? cur.SpeedMode
        };
        Changed?.Invoke();
        return true;
    }

    public bool ExecuteSuggestedAction(string threadId)
    {
        int idx = FindIndex(threadId);
        if (idx < 0) return false;
        InboxThread cur = _threads[idx];
        DateTimeOffset now = _clock();

        switch (cur.SuggestedAction.ToLowerInvariant())
        {
            case "approve":
                RecordActivity(threadId, new ThreadTimelineEntry(
                    "ent-" + Guid.NewGuid().ToString("N")[..8],
                    TimelineEntryKind.Approval,
                    "You",
                    "Approved pending sandbox action",
                    "Tool action approved from Inbox quick action.",
                    now,
                    12,
                    ApprovalStatus: "Approved"), ThreadStatus.Running, "Resuming after approval...");
                return true;
            case "retry":
                RecordActivity(threadId, new ThreadTimelineEntry(
                    "ent-" + Guid.NewGuid().ToString("N")[..8],
                    TimelineEntryKind.ToolCall,
                    "Sonic Harness",
                    "Retrying failed step",
                    "Re-running failed command with fresh context.",
                    now,
                    16,
                    ToolName: "build.retry"), ThreadStatus.Running, "Retrying task...");
                return true;
            case "open pr":
                UpdatePrStatus(threadId, PrStatusKind.Open, cur.PrNumber ?? 142);
                return true;
            case "unsettle":
                return Unsettle(threadId);
            default:
                return Settle(threadId, "Settled via quick action");
        }
    }

    public int BulkSettle(IEnumerable<string> threadIds)
    {
        int count = 0;
        foreach (string id in threadIds)
        {
            if (Settle(id, "Bulk settled")) count++;
        }
        return count;
    }

    public int BulkMarkRead(IEnumerable<string> threadIds)
    {
        int count = 0;
        foreach (string id in threadIds)
        {
            if (SetUnread(id, false)) count++;
        }
        return count;
    }

    public int BulkArchive(IEnumerable<string> threadIds)
    {
        int count = 0;
        foreach (string id in threadIds)
        {
            if (Archive(id)) count++;
        }
        return count;
    }

    public int BulkDelete(IEnumerable<string> threadIds)
    {
        int count = 0;
        foreach (string id in threadIds.ToList())
        {
            if (Delete(id)) count++;
        }
        return count;
    }

    public InboxQueryResult Query(
        InboxFilterKind filter = InboxFilterKind.All,
        string? projectFilter = null,
        string? searchQuery = null,
        InboxSortKind sort = InboxSortKind.Recent)
    {
        ApplyAutoSettleRules();
        DateTimeOffset now = _clock();

        int archivedCount = _threads.Count(t => t.IsArchived);
        int snoozedCount = _threads.Count(t => !t.IsArchived && t.SnoozedUntil is DateTimeOffset s && s > now);

        IEnumerable<InboxThread> visible = _threads.Where(t =>
            !t.IsArchived && (t.SnoozedUntil is null || t.SnoozedUntil <= now));

        if (!string.IsNullOrWhiteSpace(projectFilter)
            && !projectFilter.Equals("All", StringComparison.OrdinalIgnoreCase))
        {
            visible = visible.Where(t => t.Project.Equals(projectFilter, StringComparison.OrdinalIgnoreCase));
        }

        if (!string.IsNullOrWhiteSpace(searchQuery))
        {
            string q = searchQuery.Trim();
            visible = visible.Where(t => FuzzyScore($"{t.Title} {t.Project} {t.ModelName}", q) > 0);
        }

        visible = filter switch
        {
            InboxFilterKind.Active => visible.Where(t => !t.IsSettled),
            InboxFilterKind.NeedsMe => visible.Where(t => !t.IsSettled && (t.Status == ThreadStatus.NeedsApproval || t.IsUnread)),
            InboxFilterKind.Failed => visible.Where(t => t.Status == ThreadStatus.Failed),
            InboxFilterKind.Settled => visible.Where(t => t.IsSettled),
            InboxFilterKind.Starred => visible.Where(t => t.IsStarred),
            _ => visible
        };

        List<InboxThread> sorted = SortThreads(visible, sort);
        List<InboxThread> active = sorted.Where(t => !t.IsSettled).ToList();
        List<InboxThread> settled = sorted.Where(t => t.IsSettled).ToList();

        return new InboxQueryResult(active, settled, snoozedCount, archivedCount);
    }

    public IReadOnlyList<FuzzySearchHit> FuzzySearch(string query)
    {
        string q = (query ?? string.Empty).Trim();
        List<FuzzySearchHit> hits = [];

        (string Id, string Title, string Sub, string Route)[] commands =
        [
            ("cmd-new", "New Thread", "Create a fresh harness thread (N)", "action:new_thread"),
            ("cmd-inbox", "Go to Inbox", "Flat thread inbox landing view", "route:inbox"),
            ("cmd-chat", "Go to Thread Timeline", "Open active thread timeline & rich composer", "route:chat"),
            ("cmd-swarm", "Go to Sub-Agent Swarm", "15 built-in roles, topology & debate", "route:swarm"),
            ("cmd-diag", "Go to LSP & Diagnostics", "18 LSP servers & 30+ checkers", "route:diagnostics"),
            ("cmd-skills", "Go to Skills Manager", "skills.sh search, trust & SKILL.md", "route:skills"),
            ("cmd-sandbox", "Go to Sandbox & MCP", "Profiles, capabilities, CoW overlay & audit log", "route:mcp"),
            ("cmd-term", "Go to Embedded Terminal", "PowerShell 7 / cmd / bash / WSL 2", "route:terminal"),
            ("cmd-models", "Go to Model Browser", "HuggingFace, OpenFace, PirateFace, HuggingBay", "route:models"),
            ("cmd-settings", "Go to Settings Hub", "Themes, Arabic RTL, auto-settle & shortcuts", "route:settings")
        ];

        foreach ((string id, string title, string sub, string route) in commands)
        {
            int score = string.IsNullOrEmpty(q) ? 50 : FuzzyScore($"{title} {sub}", q);
            if (score > 0)
            {
                hits.Add(new FuzzySearchHit("command", id, title, sub, route, score + 10));
            }
        }

        foreach (InboxThread t in _threads.Where(t => !t.IsArchived))
        {
            int score = string.IsNullOrEmpty(q)
                ? (t.IsSettled ? 20 : 40)
                : FuzzyScore($"{t.Title} {t.Project} {t.ModelName} {t.Status}", q);
            if (score > 0)
            {
                hits.Add(new FuzzySearchHit(
                    "thread",
                    t.Id,
                    t.Title,
                    $"{t.Project} · {t.Status} · {t.ModelName}",
                    $"thread:{t.Id}",
                    score));
            }
        }

        return hits.OrderByDescending(h => h.Score).ThenBy(h => h.Title, StringComparer.OrdinalIgnoreCase).Take(25).ToList();
    }

    public string ExportThreadMarkdown(string threadId)
    {
        InboxThread? t = GetById(threadId);
        if (t is null) return string.Empty;

        StringBuilder sb = new();
        sb.AppendLine(CultureInfo.InvariantCulture, $"# {t.Title}");
        sb.AppendLine();
        sb.AppendLine(CultureInfo.InvariantCulture, $"- **Thread ID**: `{t.Id}`");
        sb.AppendLine(CultureInfo.InvariantCulture, $"- **Project**: `{t.Project}`");
        sb.AppendLine(CultureInfo.InvariantCulture, $"- **Model**: `{t.ModelName}`");
        sb.AppendLine(CultureInfo.InvariantCulture, $"- **Sandbox**: `{t.SandboxProfile}` | **Autonomy**: `{t.Autonomy}` | **Speed Mode**: `{(t.SpeedMode ? "On" : "Off")}`");
        sb.AppendLine(CultureInfo.InvariantCulture, $"- **Tokens**: {t.TokensUsed:N0} (~${t.EstimatedCostUsd:0.0000})");
        sb.AppendLine();
        sb.AppendLine("## Timeline");
        sb.AppendLine();

        foreach (ThreadTimelineEntry entry in t.Timeline)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"### [{entry.Kind}] {entry.Title} ({entry.Author} · {entry.Timestamp:u})");
            sb.AppendLine();
            sb.AppendLine(entry.Content);
            sb.AppendLine();
        }
        return sb.ToString();
    }

    public string ExportThreadJson(string threadId)
    {
        InboxThread? t = GetById(threadId);
        if (t is null) return "{}";
        return JsonSerializer.Serialize(t, JsonOpts);
    }

    public static string FormatRelativeAge(DateTimeOffset timestamp, DateTimeOffset now)
    {
        TimeSpan diff = now - timestamp;
        if (diff.TotalSeconds < 60) return "now";
        if (diff.TotalMinutes < 60) return $"{(int)diff.TotalMinutes}m";
        if (diff.TotalHours < 24) return $"{(int)diff.TotalHours}h";
        return $"{(int)diff.TotalDays}d";
    }

    public static int FuzzyScore(string haystack, string needle)
    {
        if (string.IsNullOrWhiteSpace(needle)) return 1;
        if (haystack.Contains(needle, StringComparison.OrdinalIgnoreCase))
        {
            return 100 + Math.Max(0, 40 - haystack.Length / 4);
        }

        // Subsequence fuzzy match
        int ni = 0;
        int consecutive = 0;
        int bonus = 0;
        for (int hi = 0; hi < haystack.Length && ni < needle.Length; hi++)
        {
            if (char.ToUpperInvariant(haystack[hi]) == char.ToUpperInvariant(needle[ni]))
            {
                ni++;
                consecutive++;
                bonus += consecutive * 3;
            }
            else
            {
                consecutive = 0;
            }
        }
        return ni == needle.Length ? 30 + bonus : 0;
    }

    private int FindIndex(string threadId)
        => _threads.FindIndex(t => t.Id.Equals(threadId, StringComparison.OrdinalIgnoreCase));

    private static List<InboxThread> SortThreads(IEnumerable<InboxThread> items, InboxSortKind sort)
    {
        return sort switch
        {
            InboxSortKind.Priority => items
                .OrderByDescending(t => t.IsPinned)
                .ThenBy(t => PriorityRank(t.Status))
                .ThenByDescending(t => t.IsUnread)
                .ThenByDescending(t => t.LastActivityAt)
                .ToList(),
            InboxSortKind.Status => items
                .OrderByDescending(t => t.IsPinned)
                .ThenBy(t => (int)t.Status)
                .ThenByDescending(t => t.LastActivityAt)
                .ToList(),
            _ => items
                .OrderByDescending(t => t.IsPinned)
                .ThenByDescending(t => t.LastActivityAt)
                .ToList()
        };
    }

    private static int PriorityRank(ThreadStatus status) => status switch
    {
        ThreadStatus.NeedsApproval => 0,
        ThreadStatus.Failed => 1,
        ThreadStatus.Running => 2,
        _ => 3
    };

    private static string ComputeSuggestedAction(ThreadStatus status, PrStatusKind pr, bool isSettled)
    {
        if (isSettled) return "Unsettle";
        if (status == ThreadStatus.NeedsApproval) return "Approve";
        if (status == ThreadStatus.Failed) return "Retry";
        if (pr is PrStatusKind.Open or PrStatusKind.ChecksPassing) return "Open PR";
        return "Settle";
    }

    private void SeedDefaultThreads()
    {
        DateTimeOffset now = _clock();

        _threads.Add(new InboxThread(
            Id: "thr-fp8-kv",
            Title: "Optimize FP8_E4M3 KV cache paging for Gemma 4 E4B",
            Project: "sonic-engine",
            ModelName: "Huihui-gemma-4-E4B-it-qat",
            SandboxProfile: SandboxProfileKind.Standard,
            Autonomy: AutonomyMode.Supervised,
            Reasoning: ReasoningEffort.High,
            SpeedMode: true,
            Status: ThreadStatus.Running,
            PrNumber: 148,
            PrStatus: PrStatusKind.ChecksPassing,
            IsUnread: true,
            IsPinned: true,
            IsStarred: true,
            IsArchived: false,
            IsSettled: false,
            SettledReason: null,
            SnoozedUntil: null,
            TokensUsed: 18_420,
            EstimatedCostUsd: 0.0000,
            SuggestedAction: "Open PR",
            LiveActivityText: "Profiler benchmarking tg128 kernel (134.0 tok/s)...",
            LastActivityAt: now.AddMinutes(-2),
            CreatedAt: now.AddHours(-3),
            BranchId: "feat/fp8-kv-paging",
            Timeline:
            [
                new("e-1", TimelineEntryKind.UserMessage, "You", "Prompt", "Profile the FP8_E4M3 paged attention kernel on RTX 4060 and cut KV eviction overhead below 1.2%.", now.AddMinutes(-18), 42),
                new("e-2", TimelineEntryKind.Reasoning, "Planner", "Reasoning (3.4s)", "Inspecting `kv_pool.cu` page table indirection. Switching to 128-byte aligned warp-coalesced loads avoids bank conflicts while keeping VRAM under 5.0 GiB.", now.AddMinutes(-16), 96, IsCollapsed: true),
                new("e-3", TimelineEntryKind.ToolCall, "Profiler", "sonic-bench --kv fp8_e4m3 --tg 128", "tg128: 59.46 tok/s (+22.4% vs llama.cpp q8_0)\nMTP K=4: 133.98 tok/s · Peak VRAM: 4,944 MiB", now.AddMinutes(-12), 84, ToolName: "shell.exec"),
                new("e-4", TimelineEntryKind.Diff, "Implementer", "engine/src/kv_pool.cu", "@@ -112,4 +112,6 @@\n-  float4 load = ptr[tid];\n+  __nv_fp8x4_e4m3 load = reinterpret_cast<const __nv_fp8x4_e4m3*>(ptr)[tid];\n+  __syncwarp();", now.AddMinutes(-6), 110, DiffAdded: 24, DiffRemoved: 9),
                new("e-5", TimelineEntryKind.Diagnostic, "clang-tidy", "0 errors · 0 warnings", "Clean build under -Wall -Wextra on sm_89.", now.AddMinutes(-3), 24, DiagnosticSeverity: "Info")
            ]));

        _threads.Add(new InboxThread(
            Id: "thr-sandbox-cap",
            Title: "Review CoW overlay promotion for Win11 AppContainer sandbox",
            Project: "sonic-sandbox",
            ModelName: "claude-sonnet-4.6",
            SandboxProfile: SandboxProfileKind.Strict,
            Autonomy: AutonomyMode.Manual,
            Reasoning: ReasoningEffort.Max,
            SpeedMode: false,
            Status: ThreadStatus.NeedsApproval,
            PrNumber: 151,
            PrStatus: PrStatusKind.Open,
            IsUnread: true,
            IsPinned: false,
            IsStarred: true,
            IsArchived: false,
            IsSettled: false,
            SettledReason: null,
            SnoozedUntil: null,
            TokensUsed: 32_150,
            EstimatedCostUsd: 0.1420,
            SuggestedAction: "Approve",
            LiveActivityText: "Waiting for approval: promote 3 CoW files to worktree",
            LastActivityAt: now.AddMinutes(-14),
            CreatedAt: now.AddHours(-5),
            BranchId: "feat/win11-cow-overlay",
            Timeline:
            [
                new("e-20", TimelineEntryKind.UserMessage, "You", "Prompt", "Audit the Windows AppContainer ACL rules and verify CoW overlay isolation.", now.AddMinutes(-45), 34),
                new("e-21", TimelineEntryKind.Approval, "Security Auditor", "Approval Required: Promote CoW Overlay", "3 modified files verified clean by gitleaks & semgrep. Promote changes from `.sonic/overlay/` to worktree?", now.AddMinutes(-14), 48, ToolName: "sandbox.promote", ApprovalStatus: "Pending")
            ]));

        _threads.Add(new InboxThread(
            Id: "thr-lsp-build",
            Title: "Fix rust-analyzer proc-macro drift in sonic-agentd",
            Project: "sonic-agentd",
            ModelName: "Huihui-gemma-4-E4B-it-qat",
            SandboxProfile: SandboxProfileKind.Standard,
            Autonomy: AutonomyMode.Auto,
            Reasoning: ReasoningEffort.Medium,
            SpeedMode: true,
            Status: ThreadStatus.Failed,
            PrNumber: 149,
            PrStatus: PrStatusKind.ChecksFailing,
            IsUnread: true,
            IsPinned: false,
            IsStarred: false,
            IsArchived: false,
            IsSettled: false,
            SettledReason: null,
            SnoozedUntil: null,
            TokensUsed: 12_880,
            EstimatedCostUsd: 0.0000,
            SuggestedAction: "Retry",
            LiveActivityText: null,
            LastActivityAt: now.AddHours(-2),
            CreatedAt: now.AddHours(-6),
            BranchId: "fix/proc-macro-abi",
            Timeline:
            [
                new("e-30", TimelineEntryKind.UserMessage, "You", "Prompt", "Resolve the cargo clippy warning in crates/sonic-agentd/src/ipc.rs.", now.AddHours(-2), 28),
                new("e-31", TimelineEntryKind.Error, "Build Fixer", "cargo clippy exited with code 101", "error[E0308]: mismatched types in crates/sonic-agentd/src/ipc.rs:142:18 — expected `u64`, found `usize`.", now.AddHours(-2), 45, DiagnosticSeverity: "Error")
            ]));

        _threads.Add(new InboxThread(
            Id: "thr-skills-interop",
            Title: "Wire skills.sh trust preview & multi-agent interop lockfile",
            Project: "sonic-winui",
            ModelName: "gpt-5.4",
            SandboxProfile: SandboxProfileKind.Relaxed,
            Autonomy: AutonomyMode.Supervised,
            Reasoning: ReasoningEffort.Medium,
            SpeedMode: true,
            Status: ThreadStatus.Idle,
            PrNumber: 152,
            PrStatus: PrStatusKind.Draft,
            IsUnread: false,
            IsPinned: false,
            IsStarred: false,
            IsArchived: false,
            IsSettled: false,
            SettledReason: null,
            SnoozedUntil: null,
            TokensUsed: 9_640,
            EstimatedCostUsd: 0.0385,
            SuggestedAction: "Settle",
            LiveActivityText: null,
            LastActivityAt: now.AddHours(-7),
            CreatedAt: now.AddDays(-1),
            BranchId: "feat/skills-interop",
            Timeline:
            [
                new("e-40", TimelineEntryKind.UserMessage, "You", "Prompt", "Sync .sonic, .agents, .claude, .cursor, .github, and .gemini skill roots via skills-lock.json.", now.AddHours(-7), 32),
                new("e-41", TimelineEntryKind.AssistantMessage, "Implementer", "Interop sync ready", "All 6 interop roots now map cleanly through `skills-lock.json` with SHA-256 verification.", now.AddHours(-7), 40)
            ]));

        // Will auto-settle via PR Merged rule
        _threads.Add(new InboxThread(
            Id: "thr-pr-merged",
            Title: "Add resumable multi-connection SHA-256 model downloader",
            Project: "sonic-winui",
            ModelName: "Huihui-gemma-4-E4B-it-qat",
            SandboxProfile: SandboxProfileKind.Standard,
            Autonomy: AutonomyMode.Auto,
            Reasoning: ReasoningEffort.High,
            SpeedMode: true,
            Status: ThreadStatus.Idle,
            PrNumber: 139,
            PrStatus: PrStatusKind.Merged,
            IsUnread: false,
            IsPinned: false,
            IsStarred: false,
            IsArchived: false,
            IsSettled: false,
            SettledReason: null,
            SnoozedUntil: null,
            TokensUsed: 14_210,
            EstimatedCostUsd: 0.0000,
            SuggestedAction: "Settle",
            LiveActivityText: null,
            LastActivityAt: now.AddHours(-16),
            CreatedAt: now.AddDays(-2),
            BranchId: "feat/resumable-dl",
            Timeline:
            [
                new("e-50", TimelineEntryKind.AssistantMessage, "Git Hand", "PR #139 Merged", "Merged into main with 12/12 passing tests.", now.AddHours(-16), 24)
            ]));

        // Will auto-settle via 3-day inactivity rule
        _threads.Add(new InboxThread(
            Id: "thr-old-idle",
            Title: "Benchmark QD=16 NVMe streaming on WD Blue SN580",
            Project: "sonic-engine",
            ModelName: "Huihui-gemma-4-E4B-it-qat",
            SandboxProfile: SandboxProfileKind.Standard,
            Autonomy: AutonomyMode.Auto,
            Reasoning: ReasoningEffort.Low,
            SpeedMode: true,
            Status: ThreadStatus.Idle,
            PrNumber: null,
            PrStatus: PrStatusKind.None,
            IsUnread: false,
            IsPinned: false,
            IsStarred: false,
            IsArchived: false,
            IsSettled: false,
            SettledReason: null,
            SnoozedUntil: null,
            TokensUsed: 6_120,
            EstimatedCostUsd: 0.0000,
            SuggestedAction: "Settle",
            LiveActivityText: null,
            LastActivityAt: now.AddDays(-5),
            CreatedAt: now.AddDays(-6),
            BranchId: "bench/nvme-qd16",
            Timeline:
            [
                new("e-60", TimelineEntryKind.AssistantMessage, "Profiler", "NVMe Benchmark Complete", "Sustained 2.96 GB/s at QD=16 with 0.0% frame drops.", now.AddDays(-5), 28)
            ]));
    }
}
