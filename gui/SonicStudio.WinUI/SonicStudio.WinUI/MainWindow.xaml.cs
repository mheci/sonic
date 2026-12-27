using Microsoft.UI.Dispatching;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Rendering;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;
using SonicStudio.WinUI.Views;
using Windows.Graphics;
using WinRT.Interop;

namespace SonicStudio.WinUI;

public sealed partial class MainWindow : Window
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly DslVisualBuilder _inspectorDsl;
    private readonly Dictionary<string, UserControl> _viewCache = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<ThemeSheet> _themeList = [];
    private readonly DispatcherQueueTimer _pollTimer;
    private bool _suppressThemeEvent;
    private bool _inspectorOpen = true;

    public MainWindow(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;
        _inspectorDsl = new DslVisualBuilder(_theme, OnInspectorDslAction);

        InitializeComponent();
        Title = "Sonic Studio";
        SystemBackdrop = new MicaBackdrop();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);

        ConfigureWindowSize();
        PopulateThemePicker();
        _theme.Apply(_ctrl.Extensions.ActiveTheme, RootGrid);

        _ctrl.TelemetryUpdated += snap => DispatcherQueue.TryEnqueue(() => UpdateStatusChrome(snap));
        _ctrl.StatusNotification += msg => DispatcherQueue.TryEnqueue(() => StatusToastText.Text = msg);
        _ctrl.ExtensionsChanged += () => DispatcherQueue.TryEnqueue(() =>
        {
            PopulateThemePicker();
            RebuildInspectorDock();
        });
        _ctrl.NavigationRequested += route => DispatcherQueue.TryEnqueue(() => NavigateTo(route));

        // Background telemetry poller (non-blocking async off UI thread)
        _pollTimer = DispatcherQueue.CreateTimer();
        _pollTimer.Interval = TimeSpan.FromSeconds(1.5);
        _pollTimer.Tick += (_, _) => _ = Task.Run(() => _ctrl.PollBackendAsync());
        _pollTimer.Start();

        Closed += (_, _) => _pollTimer.Stop();

        UpdateStatusChrome(_ctrl.Telemetry);
        RebuildInspectorDock();
        NavigateTo("models");
    }

    private void ConfigureWindowSize()
    {
        nint hwnd = WindowNative.GetWindowHandle(this);
        Microsoft.UI.WindowId id = Microsoft.UI.Win32Interop.GetWindowIdFromWindow(hwnd);
        AppWindow? appWindow = AppWindow.GetFromWindowId(id);
        appWindow?.Resize(new SizeInt32(1480, 920));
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
                "models" => new ModelBrowserView(_ctrl, _theme),
                "chat" => new ChatAgentView(_ctrl, _theme, () => WindowNative.GetWindowHandle(this)),
                "worktrees" => new WorktreesDiffView(_ctrl, _theme),
                "context" => new ContextManagerView(_ctrl, _theme),
                "memory" => new MemoryView(_ctrl, _theme),
                "skills" => new SkillsView(_ctrl, _theme),
                "mcp" => new McpSandboxView(_ctrl, _theme),
                "cron" => new AutomationsView(_ctrl, _theme),
                "telemetry" => new TelemetryView(_ctrl, _theme),
                "benchmarks" => new BenchmarksView(_ctrl, _theme),
                "studio" => new MalleableStudioView(_ctrl, _theme, ApplyThemeLive),
                _ => new ModelBrowserView(_ctrl, _theme)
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
        StatusSandboxText.Text = $"Sandbox: {_ctrl.SandboxApprovalMode}";
    }
}
