using System.Diagnostics;
using System.Globalization;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Input;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Rendering;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;
using SonicStudio.WinUI.Views;
using Windows.Graphics;
using Windows.System;
using Windows.UI.Core;
using WinRT.Interop;

namespace SonicStudio.WinUI;

public sealed partial class MainWindow : Window
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly DslVisualBuilder _inspectorDsl;
    private readonly Dictionary<string, UserControl> _viewCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<ThemeSheet> _themeList = [];
    private readonly Microsoft.UI.Dispatching.DispatcherQueueTimer _pollTimer;
    private readonly Stopwatch? _coldStartWatch;
    private bool _suppressThemeEvent;
    private bool _inspectorOpen = true;
    private bool _paletteOpen;

    public MainWindow(
        StudioController ctrl,
        ThemeManager theme,
        SonicUriRoute? initialUri = null,
        Stopwatch? coldStartWatch = null)
    {
        _ctrl = ctrl;
        _theme = theme;
        _coldStartWatch = coldStartWatch;
        _inspectorDsl = new DslVisualBuilder(_theme, OnInspectorDslAction);

        InitializeComponent();
        Title = "SONIC — Desktop Harness";
        SystemBackdrop = new MicaBackdrop();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);

        ConfigureWindowSize();
        PopulateThemePicker();
        _theme.Apply(_ctrl.Extensions.ActiveTheme, RootGrid);

        // Global keyboard handler (Ctrl+K command palette anywhere)
        RootGrid.KeyDown += OnGlobalKeyDown;
        RootGrid.Loaded += OnRootGridLoaded;

        _ctrl.TelemetryUpdated += snap => DispatcherQueue.TryEnqueue(() => UpdateStatusChrome(snap));
        _ctrl.StatusNotification += msg => DispatcherQueue.TryEnqueue(() => StatusToastText.Text = msg);
        _ctrl.ExtensionsChanged += () => DispatcherQueue.TryEnqueue(() =>
        {
            PopulateThemePicker();
            RebuildInspectorDock();
        });
        _ctrl.NavigationRequested += route => DispatcherQueue.TryEnqueue(() => NavigateTo(route));
        _ctrl.CommandPaletteRequested += () => DispatcherQueue.TryEnqueue(() => _ = ShowCommandPaletteAsync());
        _ctrl.Sandbox.Changed += () => DispatcherQueue.TryEnqueue(() => UpdateStatusChrome(_ctrl.Telemetry));
        _ctrl.Localization.CultureChanged += _ => DispatcherQueue.TryEnqueue(ApplyLocalizationAndDirection);

        // Background telemetry poller (non-blocking async off UI thread)
        _pollTimer = DispatcherQueue.CreateTimer();
        _pollTimer.Interval = TimeSpan.FromSeconds(1.5);
        _pollTimer.Tick += (_, _) => _ = Task.Run(() => _ctrl.PollBackendAsync());
        _pollTimer.Start();

        Closed += (_, _) => _pollTimer.Stop();

        UpdateStatusChrome(_ctrl.Telemetry);
        RebuildInspectorDock();

        // Handle sonic:// URI activation if provided, otherwise land on Inbox V2
        if (initialUri is not null)
        {
            ApplyUriActivation(initialUri);
        }
        else
        {
            NavigateTo("inbox");
        }
    }

    private void OnRootGridLoaded(object sender, RoutedEventArgs e)
    {
        if (_coldStartWatch is not null && _coldStartWatch.IsRunning)
        {
            _coldStartWatch.Stop();
            _ctrl.ColdStartMs = _coldStartWatch.ElapsedMilliseconds;
            StatusToastText.Text = string.Create(
                CultureInfo.InvariantCulture,
                $"Ready · Cold-start {_ctrl.ColdStartMs}ms · 120 FPS DirectComposition + Mica");
            if (_viewCache.TryGetValue("settings", out UserControl? settingsView) && settingsView is SettingsView sv)
            {
                sv.RefreshDynamicReadouts();
            }
        }
    }

    private void ApplyUriActivation(SonicUriRoute uri)
    {
        if (uri.QueryParams.TryGetValue("lang", out string? lang))
        {
            _ctrl.Localization.SetCulture(lang);
        }
        if (uri.QueryParams.TryGetValue("theme", out string? themeId) && _ctrl.Extensions.SwitchTheme(themeId))
        {
            ApplyThemeLive(_ctrl.Extensions.ActiveTheme);
            PopulateThemePicker();
        }
        if (!string.IsNullOrWhiteSpace(uri.ThreadId))
        {
            _ctrl.OpenThread(uri.ThreadId, navigateToTimeline: true);
            _ctrl.NotifyStatus($"Activated {uri.RawUri}");
            return;
        }
        NavigateTo(uri.Route);
        _ctrl.NotifyStatus($"Activated {uri.RawUri}");
    }

    private void ConfigureWindowSize()
    {
        nint hwnd = WindowNative.GetWindowHandle(this);
        Microsoft.UI.WindowId id = Microsoft.UI.Win32Interop.GetWindowIdFromWindow(hwnd);
        AppWindow? appWindow = AppWindow.GetFromWindowId(id);
        appWindow?.Resize(new SizeInt32(1500, 940));
    }

    private void PopulateThemePicker()
    {
        _suppressThemeEvent = true;
        _themeList.Clear();
        TitleThemePicker.Items.Clear();

        int selectedIdx = 0;
        int idx = 0;
        foreach (ThemeSheet sheet in _ctrl.Extensions.Themes)
        {
            _themeList.Add(sheet);
            TitleThemePicker.Items.Add(sheet.Name);
            if (sheet.Id.Equals(_ctrl.Extensions.ActiveTheme.Id, StringComparison.OrdinalIgnoreCase))
            {
                selectedIdx = idx;
            }
            idx++;
        }

        if (_themeList.Count > 0)
        {
            TitleThemePicker.SelectedIndex = selectedIdx;
        }
        _suppressThemeEvent = false;
    }

    private void OnTitleThemeChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressThemeEvent) return;
        int idx = TitleThemePicker.SelectedIndex;
        if (idx < 0 || idx >= _themeList.Count) return;

        ThemeSheet chosen = _themeList[idx];
        if (_ctrl.Extensions.SwitchTheme(chosen.Id))
        {
            ApplyThemeLive(chosen);
            _ctrl.NotifyExtensionsChanged();
            _ctrl.NotifyStatus($"Theme switched -> {chosen.Name}");
        }
    }

    private void ApplyThemeLive(ThemeSheet sheet)
    {
        _theme.Apply(sheet, RootGrid);
        RebuildInspectorDock();
    }

    private void OnLanguageToggleClick(object sender, RoutedEventArgs e)
    {
        string next = _ctrl.Localization.IsRtl
            ? LocalizationService.EnglishCulture
            : LocalizationService.ArabicCulture;
        _ctrl.Localization.SetCulture(next);
        _ctrl.NotifyStatus(_ctrl.Localization.IsRtl
            ? "Switched UI -> العربية (ar-SA · RTL)"
            : "Switched UI -> English (en-US · LTR)");
    }

    private void ApplyLocalizationAndDirection()
    {
        LocalizationService loc = _ctrl.Localization;
        RootGrid.FlowDirection = loc.IsRtl ? FlowDirection.RightToLeft : FlowDirection.LeftToRight;

        TitleBrandText.Text = loc.Get("AppBrand");
        TitleSubtitleText.Text = loc.Get("AppSubtitle");
        CommandPaletteBtn.Content = loc.Get("InboxCommandPalette");
        InspectorToggleBtn.Content = loc.Get("InspectorToggle");

        NavInbox.Content = loc.Get("NavInbox");
        NavChat.Content = loc.Get("NavTimeline");
        NavSwarm.Content = loc.Get("NavSwarm");
        NavDiagnostics.Content = loc.Get("NavDiagnostics");
        NavSkills.Content = loc.Get("NavSkills");
        NavSandbox.Content = loc.Get("NavSandbox");
        NavTerminal.Content = loc.Get("NavTerminal");
        NavModels.Content = loc.Get("NavModels");
        NavWorktrees.Content = loc.Get("NavWorktrees");
        NavContext.Content = loc.Get("NavContext");
        NavMemory.Content = loc.Get("NavMemory");
        NavCron.Content = loc.Get("NavAutomations");
        NavTelemetry.Content = loc.Get("NavTelemetry");
        NavBenchmarks.Content = loc.Get("NavBenchmarks");
        NavStudio.Content = loc.Get("NavStudio");
        NavSettings.Content = loc.Get("NavSettings");
    }

    private void OnCommandPaletteClick(object sender, RoutedEventArgs e)
    {
        _ = ShowCommandPaletteAsync();
    }

    private void OnGlobalKeyDown(object sender, KeyRoutedEventArgs e)
    {
        bool ctrlDown = InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control).HasFlag(CoreVirtualKeyStates.Down);
        if (ctrlDown && e.Key == VirtualKey.K)
        {
            e.Handled = true;
            _ = ShowCommandPaletteAsync();
        }
    }

    private async Task ShowCommandPaletteAsync()
    {
        if (_paletteOpen || RootGrid.XamlRoot is null) return;
        _paletteOpen = true;
        try
        {
            StackPanel content = new() { Spacing = 8, Width = 520 };
            TextBox queryBox = new()
            {
                PlaceholderText = "Fuzzy search threads, views, or commands (e.g. fp8, swarm, sandbox, rtl)..."
            };
            ListView resultsList = new()
            {
                Height = 320,
                SelectionMode = ListViewSelectionMode.Single
            };

            List<FuzzySearchHit> currentHits = [];

            void RefreshHits()
            {
                currentHits = _ctrl.Inbox.FuzzySearch(queryBox.Text).ToList();
                resultsList.Items.Clear();
                foreach (FuzzySearchHit hit in currentHits)
                {
                    StackPanel row = new() { Spacing = 2, Padding = new Thickness(4) };
                    StackPanel top = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
                    top.Children.Add(UiHelpers.MakeBadge(_theme, hit.Kind.ToUpperInvariant(), hit.Kind == "thread" ? "accent" : "accent_secondary"));
                    top.Children.Add(new TextBlock
                    {
                        Text = hit.Title,
                        FontSize = 13,
                        FontWeight = Microsoft.UI.Text.FontWeights.SemiBold,
                        Foreground = _theme.Brush("SonicTextBrush")
                    });
                    row.Children.Add(top);
                    row.Children.Add(new TextBlock
                    {
                        Text = hit.Subtitle,
                        FontSize = 11.5,
                        Foreground = _theme.Brush("SonicTextMutedBrush")
                    });
                    resultsList.Items.Add(row);
                }
                if (currentHits.Count > 0)
                {
                    resultsList.SelectedIndex = 0;
                }
            }

            queryBox.TextChanged += (_, _) => RefreshHits();
            content.Children.Add(queryBox);
            content.Children.Add(resultsList);
            RefreshHits();

            ContentDialog dlg = new()
            {
                Title = "Sonic Command Palette & Thread Search (Ctrl+K)",
                PrimaryButtonText = "Open",
                CloseButtonText = "Close",
                DefaultButton = ContentDialogButton.Primary,
                Content = content,
                XamlRoot = RootGrid.XamlRoot
            };

            if (await dlg.ShowAsync() == ContentDialogResult.Primary
                && resultsList.SelectedIndex >= 0
                && resultsList.SelectedIndex < currentHits.Count)
            {
                ExecutePaletteHit(currentHits[resultsList.SelectedIndex]);
            }
        }
        finally
        {
            _paletteOpen = false;
        }
    }

    private void ExecutePaletteHit(FuzzySearchHit hit)
    {
        if (hit.RouteOrAction.StartsWith("thread:", StringComparison.OrdinalIgnoreCase))
        {
            string tid = hit.RouteOrAction["thread:".Length..];
            _ctrl.OpenThread(tid);
        }
        else if (hit.RouteOrAction.StartsWith("route:", StringComparison.OrdinalIgnoreCase))
        {
            NavigateTo(hit.RouteOrAction["route:".Length..]);
        }
        else if (hit.RouteOrAction == "action:new_thread")
        {
            NavigateTo("inbox");
            if (_viewCache.TryGetValue("inbox", out UserControl? v) && v is InboxView inbox)
            {
                _ = inbox.ShowNewThreadDialogAsync();
            }
        }
    }

    private void OnToggleInspectorClick(object sender, RoutedEventArgs e)
    {
        _inspectorOpen = !_inspectorOpen;
        RightInspectorBorder.Visibility = _inspectorOpen ? Visibility.Visible : Visibility.Collapsed;
        InspectorColumn.Width = _inspectorOpen ? new GridLength(312) : new GridLength(0);
    }

    private void OnNavSelectionChanged(NavigationView sender, NavigationViewSelectionChangedEventArgs args)
    {
        if (args.SelectedItemContainer?.Tag is string tag)
        {
            ShowView(tag);
        }
    }

    public void NavigateTo(string route)
    {
        string normalized = route.Trim().ToLowerInvariant();
        foreach (object item in NavView.MenuItems)
        {
            if (item is NavigationViewItem nvi && string.Equals(nvi.Tag as string, normalized, StringComparison.OrdinalIgnoreCase))
            {
                NavView.SelectedItem = nvi;
                ShowView(normalized);
                return;
            }
        }
        ShowView(normalized);
    }

    private void ShowView(string tag)
    {
        if (!_viewCache.TryGetValue(tag, out UserControl? view))
        {
            view = tag switch
            {
                "inbox" => new InboxView(_ctrl, _theme),
                "chat" => new ChatAgentView(_ctrl, _theme, () => WindowNative.GetWindowHandle(this)),
                "swarm" => new SwarmView(_ctrl, _theme),
                "diagnostics" => new DiagnosticsView(_ctrl, _theme),
                "skills" => new SkillsView(_ctrl, _theme),
                "mcp" => new McpSandboxView(_ctrl, _theme),
                "terminal" => new TerminalView(_ctrl, _theme),
                "models" => new ModelBrowserView(_ctrl, _theme),
                "worktrees" => new WorktreesDiffView(_ctrl, _theme),
                "context" => new ContextManagerView(_ctrl, _theme),
                "memory" => new MemoryView(_ctrl, _theme),
                "cron" => new AutomationsView(_ctrl, _theme),
                "telemetry" => new TelemetryView(_ctrl, _theme),
                "benchmarks" => new BenchmarksView(_ctrl, _theme),
                "studio" => new MalleableStudioView(_ctrl, _theme, ApplyThemeLive),
                "settings" => new SettingsView(_ctrl, _theme, ApplyThemeLive),
                _ => new InboxView(_ctrl, _theme)
            };
            _viewCache[tag] = view;
        }
        ActiveViewHost.Content = view;
    }

    private void RebuildInspectorDock()
    {
        InspectorDslDock.Children.Clear();
        foreach (CustomPanelView panel in _ctrl.Extensions.GetResolvedPanels(_ctrl.Telemetry))
        {
            if (panel.Slot.Equals("inspector", StringComparison.OrdinalIgnoreCase))
            {
                InspectorDslDock.Children.Add(_inspectorDsl.BuildPanel(panel));
            }
        }
    }

    private void OnInspectorDslAction(string panelId, string actionId, string? payload)
    {
        string msg = _ctrl.Extensions.DispatchPanelAction(panelId, actionId, payload);
        _ctrl.NotifyStatus(msg);
        RebuildInspectorDock();
    }

    private void UpdateStatusChrome(TelemetrySnapshot snap)
    {
        InspModelText.Text = snap.ActiveModelName;
        InspMetricsText.Text = $"{snap.DecodeTokPerSec:0.1} tok/s · MTP {snap.MtpSpeedup:0.2}x · {snap.VramUsedGiB:0.2}/{snap.VramTotalGiB:0.1} GiB";
        InspVramBar.Value = snap.VramUtilizationPct;

        string connLabel = snap.EngineConnected
            ? (snap.DaemonConnected ? "● Engine + AgentD Live" : "● Engine Live (11435)")
            : (snap.DaemonConnected ? "● AgentD Live (11436)" : "● Standalone Ready");
        StatusConnectionText.Text = connLabel;
        StatusConnectionText.Foreground = _theme.Brush(snap.EngineConnected ? "SonicSuccessBrush" : "SonicAccentBrush");

        StatusTierText.Text = $"Tier: {snap.TierMode} · KV: {snap.KvDType}";
        StatusSpeedText.Text = $"{snap.DecodeTokPerSec:0.1} tok/s · MTP {snap.MtpSpeedup:0.2}x";
        StatusVramText.Text = $"VRAM: {snap.VramUsedGiB:0.2} / {snap.VramTotalGiB:0.1} GiB";
        StatusSandboxText.Text = $"Sandbox: {_ctrl.Sandbox.ActiveProfile} ({_ctrl.SandboxApprovalMode})";
    }
}
