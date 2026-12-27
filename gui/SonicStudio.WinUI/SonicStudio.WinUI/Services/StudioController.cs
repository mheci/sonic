using System.Net.Http.Headers;
using SonicStudio.Core.Catalog;
using SonicStudio.Core.Downloads;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;

namespace SonicStudio.WinUI.Services;

/// <summary>
/// Central thread-safe coordinator shared across all Sonic Desktop Harness WinUI 3 views.
/// All network, git, filesystem, terminal, and inference work executes off the UI thread.
/// </summary>
public sealed class StudioController : IDisposable
{
    private readonly HttpClient _http;
    private readonly object _historyLock = new();
    private readonly List<double> _tokHistory = [56.8, 58.6, 59.5, 118.1, 134.0, 141.6];
    private readonly List<double> _vramHistory = [4.74, 4.80, 4.82, 4.83, 4.83, 4.83];
    private readonly List<double> _nvmeHistory = [0.4, 1.2, 2.4, 2.81, 2.96, 2.88];
    private readonly List<double> _tempHistory = [58, 61, 63, 64, 65, 64];

    public string RepoRoot { get; }
    public SonicEngineClient Engine { get; }
    public SonicAgentDaemonClient Daemon { get; }
    public UnifiedCatalogService Catalog { get; }
    public ResumableDownloadManager Downloads { get; }
    public GitWorktreeService Git { get; }
    public WorkspaceDataService Workspace { get; }
    public ThemeAndDslService Extensions { get; }
    public InboxService Inbox { get; }
    public SandboxConfigService Sandbox { get; }
    public SwarmRosterService Swarm { get; }
    public DiagnosticsAggregator Diagnostics { get; }
    public SkillsRegistryService SkillsRegistry { get; }
    public LocalizationService Localization { get; }

    public TelemetrySnapshot Telemetry { get; private set; } = TelemetrySnapshot.CreateBaselinePreview();
    public BenchmarkReport Benchmarks { get; private set; }
    public List<ChatMessageItem> ChatMessages { get; } = [];
    public string ActiveBranch { get; set; } = "main";
    public string SandboxApprovalMode { get; set; } = "AutoSafe";
    public string ActiveThreadId { get; private set; }
    public bool SonicSpeedMode { get; set; } = true;
    public long ColdStartMs { get; set; }

    public event Action<TelemetrySnapshot>? TelemetryUpdated;
    public event Action<string>? StatusNotification;
    public event Action? ExtensionsChanged;
    public event Action<string>? NavigationRequested;
    public event Action<string>? ThreadSelected;
    public event Action? CommandPaletteRequested;

    public StudioController()
    {
        RepoRoot = RepoLocator.FindRepoRoot();
        _http = new HttpClient
        {
            Timeout = TimeSpan.FromSeconds(15)
        };
        _http.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("SonicDesktopHarness", "2.0"));

        Engine = new SonicEngineClient(_http);
        Daemon = new SonicAgentDaemonClient(_http);
        Catalog = new UnifiedCatalogService(_http);
        Downloads = new ResumableDownloadManager(_http);
        Git = new GitWorktreeService(RepoRoot);
        Workspace = new WorkspaceDataService(RepoRoot);
        Extensions = new ThemeAndDslService(RepoRoot);
        Inbox = new InboxService();
        Sandbox = new SandboxConfigService(RepoRoot);
        Swarm = new SwarmRosterService();
        Diagnostics = new DiagnosticsAggregator();
        SkillsRegistry = new SkillsRegistryService();
        Localization = new LocalizationService();
        Benchmarks = BenchmarkMarkdownParser.LoadFromRepoRoot(RepoRoot);

        ActiveThreadId = Inbox.Threads.FirstOrDefault()?.Id ?? "thr-fp8-kv";
        SeedInitialChat();
    }

    public IReadOnlyList<double> GetTokHistory() { lock (_historyLock) { return _tokHistory.ToArray(); } }
    public IReadOnlyList<double> GetVramHistory() { lock (_historyLock) { return _vramHistory.ToArray(); } }
    public IReadOnlyList<double> GetNvmeHistory() { lock (_historyLock) { return _nvmeHistory.ToArray(); } }
    public IReadOnlyList<double> GetTempHistory() { lock (_historyLock) { return _tempHistory.ToArray(); } }

    public void NotifyStatus(string message) => StatusNotification?.Invoke(message);
    public void NotifyExtensionsChanged() => ExtensionsChanged?.Invoke();
    public void RequestNavigate(string route) => NavigationRequested?.Invoke(route);
    public void RequestCommandPalette() => CommandPaletteRequested?.Invoke();

    public void OpenThread(string threadId, bool navigateToTimeline = true)
    {
        InboxThread? thread = Inbox.GetById(threadId);
        if (thread is null) return;
        ActiveThreadId = thread.Id;
        ActiveBranch = thread.BranchId;
        Inbox.SetUnread(thread.Id, false);
        ThreadSelected?.Invoke(thread.Id);
        if (navigateToTimeline)
        {
            NavigationRequested?.Invoke("chat");
        }
    }

    public InboxThread? GetActiveThread() => Inbox.GetById(ActiveThreadId) ?? Inbox.Threads.FirstOrDefault();

    public void RefreshBenchmarks()
    {
        Benchmarks = BenchmarkMarkdownParser.LoadFromRepoRoot(RepoRoot);
    }

    public void UpdateLocalEngineConfig(MemoryTierMode tier, KvCacheDType kv, SpeculationMode spec, int draftK)
    {
        Telemetry = Telemetry with
        {
            TierMode = tier,
            KvDType = kv,
            Speculation = spec,
            DraftDepthK = draftK
        };
        TelemetryUpdated?.Invoke(Telemetry);
    }

    public async Task PollBackendAsync(CancellationToken ct = default)
    {
        Task<TelemetrySnapshot?> engineTask = Engine.GetTelemetryAsync(ct);
        Task<bool> daemonTask = Daemon.IsHealthyAsync(ct);

        await Task.WhenAll(engineTask, daemonTask).ConfigureAwait(false);
        TelemetrySnapshot? live = engineTask.Result;
        bool daemonUp = daemonTask.Result;

        if (live is not null)
        {
            Telemetry = live with
            {
                EngineConnected = true,
                DaemonConnected = daemonUp,
                ActiveModelName = string.IsNullOrWhiteSpace(live.ActiveModelName) ? Telemetry.ActiveModelName : live.ActiveModelName
            };
        }
        else
        {
            Telemetry = Telemetry with { EngineConnected = false, DaemonConnected = daemonUp };
        }

        lock (_historyLock)
        {
            PushBounded(_tokHistory, Telemetry.DecodeTokPerSec);
            PushBounded(_vramHistory, Telemetry.VramUsedGiB);
            PushBounded(_nvmeHistory, Telemetry.NvmeBandwidthGbps);
            PushBounded(_tempHistory, Telemetry.GpuTempC);
        }

        TelemetryUpdated?.Invoke(Telemetry);
    }

    public IReadOnlyList<ContextBucketSnapshot> ComputeContextBuckets()
    {
        int historyTokens = ChatMessages.Where(m => !m.IsPruned).Sum(m => m.TokenCount);
        int pinnedTokens = ChatMessages.Where(m => m.IsPinned && !m.IsPruned).Sum(m => m.TokenCount);
        int kvCached = Math.Max(512, (int)(Telemetry.KvPagesVram * 2));
        return new ContextBucketSnapshot[]
        {
            new("system", "System Prompt", 380, "#00D4FF"),
            new("rules", "Sandbox Rules", 240, "#3B82F6"),
            new("skills", "Active SKILL.md", 420, "#10B981"),
            new("memory", "Hermes Memory", 310, "#F59E0B"),
            new("files", "Worktree Files", 920, "#F43F5E"),
            new("tools", "MCP Schemas", 460, "#A78BFA"),
            new("history", $"Chat History ({pinnedTokens} pinned)", Math.Max(200, historyTokens), "#2DD4BF"),
            new("kv_cached", "KV Prefix Cached", kvCached, "#60A5FA")
        };
    }

    private void SeedInitialChat()
    {
        ChatMessages.Add(new ChatMessageItem(
            Id: "msg-sys-1",
            Role: "assistant",
            Content: "Sonic Desktop Harness (Native Windows 11 WinUI 3 · 120 FPS DirectComposition + Mica) is ready.\n\n" +
                     "Detected local model on NVMe: `Huihui-gemma-4-E4B-it-qat` (`Q4_K` + `mmproj` vision/audio + `mtp` speculative drafter).\n" +
                     "Press `Ctrl+K` anywhere for the unified command palette & thread search.",
            Timestamp: DateTimeOffset.Now,
            TokenCount: 74,
            IsPinned: true,
            IsPruned: false,
            BranchId: "main"));
    }

    private static void PushBounded(List<double> list, double value)
    {
        list.Add(value);
        if (list.Count > 60)
        {
            list.RemoveAt(0);
        }
    }

    public void Dispose()
    {
        Downloads.Dispose();
        Engine.StopSpawnedServer();
        _http.Dispose();
    }
}
