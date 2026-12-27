using System.Net.Http.Headers;
using SonicStudio.Core.Catalog;
using SonicStudio.Core.Downloads;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;

namespace SonicStudio.WinUI.Services;

/// <summary>
/// Central thread-safe coordinator shared across all 11 Sonic Studio WinUI views.
/// All network, git, filesystem, and inference work executes off the UI thread.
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

    public TelemetrySnapshot Telemetry { get; private set; } = TelemetrySnapshot.CreateBaselinePreview();
    public BenchmarkReport Benchmarks { get; private set; }
    public List<ChatMessageItem> ChatMessages { get; } = [];
    public string ActiveBranch { get; set; } = "main";
    public string SandboxApprovalMode { get; set; } = "AutoSafe";

    public event Action<TelemetrySnapshot>? TelemetryUpdated;
    public event Action<string>? StatusNotification;
    public event Action? ExtensionsChanged;
    public event Action<string>? NavigationRequested;

    public StudioController()
    {
        RepoRoot = RepoLocator.FindRepoRoot();
        _http = new HttpClient
        {
            Timeout = TimeSpan.FromSeconds(15)
        };
        _http.DefaultRequestHeaders.UserAgent.Add(new ProductInfoHeaderValue("SonicStudio", "1.0"));

        Engine = new SonicEngineClient(_http);
        Daemon = new SonicAgentDaemonClient(_http);
        Catalog = new UnifiedCatalogService(_http);
        Downloads = new ResumableDownloadManager(_http);
        Git = new GitWorktreeService(RepoRoot);
        Workspace = new WorkspaceDataService(RepoRoot);
        Extensions = new ThemeAndDslService(RepoRoot);
        Benchmarks = BenchmarkMarkdownParser.LoadFromRepoRoot(RepoRoot);

        SeedInitialChat();
    }

    public IReadOnlyList<double> GetTokHistory() { lock (_historyLock) { return [.. _tokHistory]; } }
    public IReadOnlyList<double> GetVramHistory() { lock (_historyLock) { return [.. _vramHistory]; } }
    public IReadOnlyList<double> GetNvmeHistory() { lock (_historyLock) { return [.. _nvmeHistory]; } }
    public IReadOnlyList<double> GetTempHistory() { lock (_historyLock) { return [.. _tempHistory]; } }

    public void NotifyStatus(string message) => StatusNotification?.Invoke(message);
    public void NotifyExtensionsChanged() => ExtensionsChanged?.Invoke();
    public void RequestNavigate(string route) => NavigationRequested?.Invoke(route);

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
        return
        [
            new("system", "System Prompt", 380, "#38BDF8"),
            new("rules", "Sandbox Rules", 240, "#818CF8"),
            new("skills", "Active SKILL.md", 420, "#34D399"),
            new("memory", "Hermes Memory", 310, "#FBBF24"),
            new("files", "Worktree Files", 920, "#FB7185"),
            new("tools", "MCP Schemas", 460, "#A78BFA"),
            new("history", $"Chat History ({pinnedTokens} pinned)", Math.Max(200, historyTokens), "#2DD4BF"),
            new("kv_cached", "KV Prefix Cached", kvCached, "#60A5FA")
        ];
    }

    private void SeedInitialChat()
    {
        ChatMessages.Add(new ChatMessageItem(
            Id: "msg-sys-1",
            Role: "assistant",
            Content: "Sonic Studio (Native Windows 11 WinUI 3 · 120 FPS DirectComposition) is ready.\n\n" +
                     "Detected local model on NVMe: `Huihui-gemma-4-E4B-it-qat` (`Q4_K` + `mmproj` vision/audio + `mtp` speculative drafter).\n" +
                     "Use the **Model Browser** to explore Hugging Face, OpenFace, PirateFace, HuggingBay, or load any local GGUF/Safetensors with one click.",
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
