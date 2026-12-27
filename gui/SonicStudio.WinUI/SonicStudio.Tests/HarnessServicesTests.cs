using System.Text.Json;
using System.Text.RegularExpressions;
using System.Xml.Linq;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using Xunit;

namespace SonicStudio.Tests;

public sealed class HarnessServicesTests
{
    [Fact]
    public void InboxAutoSettlesAfter3DaysInactivityAndOnPrMergedAndInstantlyUnsettlesOnActivity()
    {
        DateTimeOffset now = new(2026, 12, 27, 10, 0, 0, TimeSpan.Zero);
        InboxService svc = new(clock: () => now, seedDefaults: false);

        InboxThread oldIdle = svc.CreateThread("Old idle task", "sonic-engine");
        // Advance clock by 4 days -> should auto-settle (default 3 days)
        now = now.AddDays(4);
        InboxQueryResult q1 = svc.Query(InboxFilterKind.All);
        Assert.Empty(q1.Active);
        Assert.Single(q1.Settled);
        Assert.Equal(oldIdle.Id, q1.Settled[0].Id);
        Assert.Contains("Inactive", q1.Settled[0].SettledReason, StringComparison.OrdinalIgnoreCase);

        // PR Merged auto-settle
        InboxThread prThread = svc.CreateThread("PR feature", "sonic-winui");
        Assert.True(svc.UpdatePrStatus(prThread.Id, PrStatusKind.Merged, 204));
        InboxThread? afterMerge = svc.GetById(prThread.Id);
        Assert.NotNull(afterMerge);
        Assert.True(afterMerge.IsSettled);
        Assert.Contains("204", afterMerge.SettledReason, StringComparison.Ordinal);

        // New activity instantly unsettles back to Active
        ThreadTimelineEntry newMsg = new("e-wake", TimelineEntryKind.AssistantMessage, "Sonic", "Update", "Follow-up reply arrived", now.AddMinutes(5), 22);
        InboxThread? unsettled = svc.RecordActivity(oldIdle.Id, newMsg, ThreadStatus.Running);
        Assert.NotNull(unsettled);
        Assert.False(unsettled.IsSettled);
        Assert.Null(unsettled.SettledReason);
        Assert.True(unsettled.IsUnread);
        Assert.Equal(ThreadStatus.Running, unsettled.Status);
    }

    [Fact]
    public void InboxSnoozePresetsComputeAccurateTargetsAndHideUntilExpiry()
    {
        // Sunday Dec 27, 2026 at 14:30 UTC
        DateTimeOffset sunday = new(2026, 12, 27, 14, 30, 0, TimeSpan.Zero);
        Assert.Equal(sunday.AddHours(1), InboxService.ComputeSnoozeTarget(sunday, SnoozePreset.OneHour));
        Assert.Equal(new DateTimeOffset(2026, 12, 28, 9, 0, 0, TimeSpan.Zero), InboxService.ComputeSnoozeTarget(sunday, SnoozePreset.TomorrowNineAm));
        Assert.Equal(new DateTimeOffset(2026, 12, 28, 9, 0, 0, TimeSpan.Zero), InboxService.ComputeSnoozeTarget(sunday, SnoozePreset.NextMonday));

        // Monday -> Next Monday is +7 days
        DateTimeOffset monday = new(2026, 12, 28, 10, 0, 0, TimeSpan.Zero);
        Assert.Equal(new DateTimeOffset(2027, 1, 4, 9, 0, 0, TimeSpan.Zero), InboxService.ComputeSnoozeTarget(monday, SnoozePreset.NextMonday));

        DateTimeOffset clock = sunday;
        InboxService svc = new(clock: () => clock, seedDefaults: false);
        InboxThread t = svc.CreateThread("Snooze me", "sonic");
        svc.Snooze(t.Id, SnoozePreset.OneHour);

        InboxQueryResult duringSnooze = svc.Query();
        Assert.Empty(duringSnooze.Active);
        Assert.Equal(1, duringSnooze.SnoozedCount);

        clock = clock.AddHours(2);
        InboxQueryResult afterSnooze = svc.Query();
        Assert.Single(afterSnooze.Active);
        Assert.Equal(0, afterSnooze.SnoozedCount);
    }

    [Fact]
    public void InboxFiltersSearchSortBulkActionsForkAndExportWorkEndToEnd()
    {
        DateTimeOffset now = new(2026, 12, 27, 12, 0, 0, TimeSpan.Zero);
        InboxService svc = new(clock: () => now, seedDefaults: true);

        // Filters
        InboxQueryResult needsMe = svc.Query(InboxFilterKind.NeedsMe);
        Assert.NotEmpty(needsMe.Active);
        Assert.All(needsMe.Active, t => Assert.True(t.Status == ThreadStatus.NeedsApproval || t.IsUnread));

        InboxQueryResult failed = svc.Query(InboxFilterKind.Failed);
        Assert.Single(failed.Active);
        Assert.Equal(ThreadStatus.Failed, failed.Active[0].Status);

        InboxQueryResult starred = svc.Query(InboxFilterKind.Starred);
        Assert.All(starred.Active, t => Assert.True(t.IsStarred));

        // Project filter
        InboxQueryResult engineOnly = svc.Query(InboxFilterKind.All, projectFilter: "sonic-engine");
        Assert.All(engineOnly.Active.Concat(engineOnly.Settled), t => Assert.Equal("sonic-engine", t.Project));

        // Priority sort puts NeedsApproval before Idle (respecting pins)
        InboxQueryResult prio = svc.Query(InboxFilterKind.Active, sort: InboxSortKind.Priority);
        Assert.True(prio.Active[0].IsPinned);

        // Fuzzy search
        IReadOnlyList<FuzzySearchHit> hits = svc.FuzzySearch("fp8");
        Assert.Contains(hits, h => h.Kind == "thread" && h.Id == "thr-fp8-kv");

        // Fork from specific timeline entry
        InboxThread? original = svc.GetById("thr-fp8-kv");
        Assert.NotNull(original);
        Assert.True(original.Timeline.Count >= 3);
        InboxThread? forked = svc.ForkThread(original.Id, original.Timeline[1].Id);
        Assert.NotNull(forked);
        Assert.Equal(2, forked.Timeline.Count);
        Assert.EndsWith("(Fork)", forked.Title, StringComparison.Ordinal);

        // Export Markdown & JSON
        string md = svc.ExportThreadMarkdown(original.Id);
        Assert.Contains(original.Title, md, StringComparison.Ordinal);
        Assert.Contains("## Timeline", md, StringComparison.Ordinal);

        string json = svc.ExportThreadJson(original.Id);
        using JsonDocument parsed = JsonDocument.Parse(json);
        Assert.Equal(original.Id, parsed.RootElement.GetProperty("Id").GetString());

        // Rename & Bulk actions
        Assert.True(svc.Rename(forked.Id, "Renamed Fork"));
        Assert.Equal("Renamed Fork", svc.GetById(forked.Id)?.Title);

        InboxThread bulk1 = svc.CreateThread("Bulk A", "sonic");
        InboxThread bulk2 = svc.CreateThread("Bulk B", "sonic");
        Assert.Equal(2, svc.BulkSettle([bulk1.Id, bulk2.Id]));
        Assert.True(svc.GetById(bulk1.Id)?.IsSettled);
        Assert.Equal(2, svc.BulkMarkRead([bulk1.Id, bulk2.Id]));
        Assert.Equal(1, svc.BulkArchive([bulk1.Id]));
        Assert.True(svc.GetById(bulk1.Id)?.IsArchived);
        Assert.Equal(1, svc.BulkDelete([bulk2.Id]));
        Assert.Null(svc.GetById(bulk2.Id));
    }

    [Fact]
    public void CapabilitiesReportAndSandboxAuditChainVerifyAndDetectTampering()
    {
        SandboxConfigService svc = new(@"C:\workspace\sonic");

        CapabilitiesReport strict = svc.SetProfile(SandboxProfileKind.Strict);
        Assert.False(strict.ShellExecAllowed);
        Assert.False(strict.CanAccessGitWrite);
        Assert.True(strict.CowOverlayEnabled);

        CapabilitiesReport standard = svc.SetProfile(SandboxProfileKind.Standard);
        Assert.True(standard.ShellExecAllowed);
        Assert.True(standard.CowOverlayEnabled);

        CapabilitiesReport relaxed = svc.SetProfile(SandboxProfileKind.Relaxed);
        Assert.True(relaxed.ShellExecAllowed);
        Assert.False(relaxed.CowOverlayEnabled);
        Assert.True(relaxed.CanModifyEnv);

        SandboxPolicyModel customPolicy = new("default.toml", "auto_safe", 95, 3072, true, "allow_network = true");
        CapabilitiesReport custom = svc.SetProfile(SandboxProfileKind.Custom, customPolicy);
        Assert.Equal(95, custom.MaxTimeoutSeconds);
        Assert.Equal(3072, custom.MaxMemoryMb);

        // CoW overlay promote clears staged files & logs audit
        Assert.NotEmpty(svc.OverlayEntries);
        int promoted = svc.PromoteOverlay();
        Assert.True(promoted > 0);
        Assert.Empty(svc.OverlayEntries);

        // Hash-chained audit log integrity check
        (bool valid, int count, string? reason) = SandboxConfigService.VerifyAuditChain(svc.AuditLog);
        Assert.True(valid, reason);
        Assert.Equal(svc.AuditLog.Count, count);

        // Tamper detection
        List<AuditLogEntry> tampered = svc.AuditLog.ToList();
        tampered[1] = tampered[1] with { Outcome = "TAMPERED" };
        (bool tamperedValid, _, string? failReason) = SandboxConfigService.VerifyAuditChain(tampered);
        Assert.False(tamperedValid);
        Assert.NotNull(failReason);
    }

    [Fact]
    public void LocalizationServiceHasCompleteEnArParityRtlSwitchingAndValidReswFiles()
    {
        LocalizationService loc = new();
        Assert.Equal(LocalizationService.EnglishCulture, loc.CurrentCulture);
        Assert.False(loc.IsRtl);
        Assert.Equal("SONIC", loc.Get("AppBrand"));

        IReadOnlyCollection<string> enKeys = LocalizationService.GetAllKeys(LocalizationService.EnglishCulture);
        IReadOnlyCollection<string> arKeys = LocalizationService.GetAllKeys(LocalizationService.ArabicCulture);
        Assert.Equal(enKeys.Count, arKeys.Count);
        foreach (string key in enKeys)
        {
            Assert.Contains(key, arKeys);
            Assert.False(string.IsNullOrWhiteSpace(LocalizationService.Get(key, LocalizationService.ArabicCulture)));
        }

        string? notified = null;
        loc.CultureChanged += c => notified = c;
        Assert.True(loc.SetCulture("ar-SA"));
        Assert.True(loc.IsRtl);
        Assert.Equal("ar-SA", notified);
        Assert.Equal("سونيك", loc.Get("AppBrand"));

        // Verify on-disk .resw files in SonicStudio.WinUI/Strings/
        string repoRoot = RepoLocator.FindRepoRoot();
        string enReswPath = Path.Combine(repoRoot, "gui", "SonicStudio.WinUI", "SonicStudio.WinUI", "Strings", "en-US", "Resources.resw");
        string arReswPath = Path.Combine(repoRoot, "gui", "SonicStudio.WinUI", "SonicStudio.WinUI", "Strings", "ar-SA", "Resources.resw");
        Assert.True(File.Exists(enReswPath), $"Missing {enReswPath}");
        Assert.True(File.Exists(arReswPath), $"Missing {arReswPath}");

        Dictionary<string, string> enResw = LocalizationService.ParseReswXml(File.ReadAllText(enReswPath));
        Dictionary<string, string> arResw = LocalizationService.ParseReswXml(File.ReadAllText(arReswPath));
        Assert.Equal(enResw.Count, arResw.Count);
        Assert.Equal("SONIC", enResw["AppBrand"]);
        Assert.Equal("سونيك", arResw["AppBrand"]);
    }

    [Fact]
    public void SwarmRosterServiceProvidesAll15BuiltInNamedRolesAndDebateConsensus()
    {
        SwarmRosterService swarm = new();
        Assert.Equal(15, swarm.Roles.Count);

        string[] expectedNames =
        [
            "Scout", "Planner", "Implementer", "Refactorer", "Debugger",
            "Tester", "Reviewer", "Security Auditor", "Build Fixer", "Docs Writer",
            "Git Hand", "Profiler", "Upgrader", "UI Agent", "Packager"
        ];
        foreach (string name in expectedNames)
        {
            Assert.Contains(swarm.Roles, r => r.Name.Equals(name, StringComparison.Ordinal));
        }

        Assert.True(swarm.TotalTokenBudget > 0);
        Assert.True(swarm.UpdateRoleBudget("profiler", 96_000, 0.25));
        Assert.Equal(96_000, swarm.GetById("profiler")?.TokenBudget);

        SwarmDebateState started = swarm.StartDebate("Test consensus", ConsensusMode.Unanimous, maxRounds: 2);
        Assert.True(started.IsActive);
        Assert.False(started.ConsensusReached);

        SwarmDebateState completed = swarm.AdvanceDebateRound();
        Assert.True(completed.ConsensusReached);
        Assert.False(completed.IsActive);
    }

    [Fact]
    public void DiagnosticsAggregatorCovers18Lsps30PlusCheckersGroupingDeltaAndAutofix()
    {
        DiagnosticsAggregator agg = new();
        Assert.Equal(18, agg.LspServers.Count);
        Assert.True(agg.Checkers.Count >= 30);

        IReadOnlyList<DiagnosticGroup> bySeverity = agg.GroupDiagnostics(DiagnosticsGroupBy.Severity, onlyNewDelta: false);
        Assert.NotEmpty(bySeverity);

        IReadOnlyList<DiagnosticGroup> byFile = agg.GroupDiagnostics(DiagnosticsGroupBy.File, onlyNewDelta: false);
        Assert.Equal(agg.Diagnostics.Count, byFile.Sum(g => g.Count));

        IReadOnlyList<DiagnosticGroup> byChecker = agg.GroupDiagnostics(DiagnosticsGroupBy.Checker, onlyNewDelta: false);
        Assert.Contains(byChecker, g => g.GroupKey.Equals("cargo clippy", StringComparison.OrdinalIgnoreCase));

        // Delta toggle only returns new-since-baseline items
        IReadOnlyList<DiagnosticGroup> deltaOnly = agg.GroupDiagnostics(DiagnosticsGroupBy.Severity, onlyNewDelta: true);
        int deltaCount = deltaOnly.Sum(g => g.Count);
        Assert.True(deltaCount > 0 && deltaCount < agg.Diagnostics.Count);
        Assert.All(deltaOnly.SelectMany(g => g.Items), d => Assert.True(d.IsNewSinceBaseline));

        string preview = agg.BuildFixAllPreview(onlyNewDelta: true);
        Assert.Contains("Fix-All Preview", preview, StringComparison.Ordinal);

        int fixedCount = agg.ApplyAutoFixes(onlyNewDelta: true);
        Assert.Equal(deltaCount, fixedCount);
    }

    [Fact]
    public void SkillsRegistryAndSonicUriRouterAndBrandThemesWork()
    {
        SkillsRegistryService reg = new();
        Assert.Equal(6, reg.InteropTargets.Count);
        Assert.Contains(reg.InteropTargets, t => t.FolderName == ".sonic");
        Assert.Contains(reg.InteropTargets, t => t.FolderName == ".agents");
        Assert.Contains(reg.InteropTargets, t => t.FolderName == ".claude");
        Assert.Contains(reg.InteropTargets, t => t.FolderName == ".cursor");
        Assert.Contains(reg.InteropTargets, t => t.FolderName == ".github");
        Assert.Contains(reg.InteropTargets, t => t.FolderName == ".gemini");

        IReadOnlyList<RegistrySkillItem> found = reg.SearchRegistry("cuda");
        Assert.Single(found);
        Assert.Equal("Verified", found[0].PublisherReputation);
        Assert.Equal("Passed", found[0].AuditStatus);

        // URI routing
        SonicUriRoute? threadUri = SonicUriRouter.TryParse("sonic://thread/thr-fp8-kv?lang=ar-SA");
        Assert.NotNull(threadUri);
        Assert.Equal("chat", threadUri.Route);
        Assert.Equal("thr-fp8-kv", threadUri.ThreadId);
        Assert.Equal("ar-SA", threadUri.QueryParams["lang"]);

        SonicUriRoute? sandboxUri = SonicUriRouter.TryParse("sonic://sandbox");
        Assert.NotNull(sandboxUri);
        Assert.Equal("mcp", sandboxUri.Route);

        // Sonic Brand Palettes
        ThemeAndDslService themes = new(RepoLocator.FindRepoRoot());
        Assert.Equal("sonic-dark", themes.ActiveTheme.Id);
        Assert.Equal("#0B0F17", themes.ActiveTheme.Palette.Bg);
        Assert.Equal("#0A1628", themes.ActiveTheme.Palette.Surface);
        Assert.Equal("#00D4FF", themes.ActiveTheme.Palette.Accent);
        Assert.Contains(themes.Themes, t => t.Id == "sonic-light");
        Assert.Contains(themes.Themes, t => t.Id == "sonic-high-contrast");
        Assert.Contains(themes.Themes, t => t.Id == "sonic-colorblind");
    }

    [Fact]
    public void MainWindowXamlUsesOnlyValidWinUiSymbolsAndDefinedResources()
    {
        string repoRoot = RepoLocator.FindRepoRoot();
        string appXamlPath = Path.Combine(repoRoot, "gui", "SonicStudio.WinUI", "SonicStudio.WinUI", "App.xaml");
        string mainXamlPath = Path.Combine(repoRoot, "gui", "SonicStudio.WinUI", "SonicStudio.WinUI", "MainWindow.xaml");

        string appXaml = File.ReadAllText(appXamlPath);
        string mainXaml = File.ReadAllText(mainXamlPath);

        HashSet<string> definedKeys = new(StringComparer.Ordinal);
        foreach (Match m in Regex.Matches(appXaml, @"x:Key=""(\w+)"""))
        {
            definedKeys.Add(m.Groups[1].Value);
        }

        foreach (Match m in Regex.Matches(mainXaml, @"\{StaticResource\s+(\w+)\}"))
        {
            string key = m.Groups[1].Value;
            Assert.Contains(key, definedKeys);
        }

        // Known valid Microsoft.UI.Xaml.Controls.Symbol values used by NavigationViewItem Icon="..."
        HashSet<string> validSymbols = new(StringComparer.Ordinal)
        {
            "Mail", "Message", "People", "Repair", "Page2", "Permissions",
            "Download", "Remote", "Library", "Bookmarks", "Clock",
            "FourBars", "Flag", "Edit", "Setting", "Home", "Folder",
            "Document", "Keyboard", "Find", "Play", "Refresh", "Globe"
        };

        XDocument doc = XDocument.Parse(mainXaml);
        foreach (XElement item in doc.Descendants().Where(e => e.Name.LocalName == "NavigationViewItem"))
        {
            string? iconAttr = item.Attribute("Icon")?.Value;
            if (!string.IsNullOrWhiteSpace(iconAttr))
            {
                Assert.Contains(iconAttr, validSymbols);
            }
        }
    }
}
