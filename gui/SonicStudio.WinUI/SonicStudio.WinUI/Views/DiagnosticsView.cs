using System.Globalization;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// LSP &amp; Unified Diagnostics View:
/// managed status for all 18 LSP servers + 32 code checkers,
/// unified diagnostics grouped by Severity/File/Checker,
/// new-diagnostic delta toggle, Fix-All preview, and Build Fixer trigger.
/// </summary>
public sealed class DiagnosticsView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;

    private readonly ComboBox _groupByBox;
    private readonly ToggleSwitch _deltaToggle;
    private readonly TextBlock _kpiSummaryText;
    private readonly StackPanel _groupsPanel;
    private readonly TextBlock _fixAllPreviewText;
    private readonly StackPanel _lspListPanel;
    private readonly StackPanel _checkersListPanel;

    private DiagnosticsGroupBy _groupBy = DiagnosticsGroupBy.Severity;
    private bool _onlyNewDelta;

    public DiagnosticsView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Toolbar
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Split

        // Header
        Grid hdr = new() { ColumnSpacing = 10 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            _ctrl.Localization.Get("DiagnosticsTitle"),
            "Unified polyglot diagnostics across 18 managed LSP servers and 32 static checkers with delta tracking & auto-fix"));

        StackPanel hdrBtns = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        hdrBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Apply Safe Fix-All", (_, _) =>
        {
            int fixedCount = _ctrl.Diagnostics.ApplyAutoFixes(_onlyNewDelta);
            _ctrl.NotifyStatus($"Applied {fixedCount} safe auto-fix(es)");
        }));
        hdrBtns.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Trigger Build Fixer", (_, _) =>
        {
            string summary = _ctrl.Diagnostics.TriggerBuildFixerSummary(_onlyNewDelta);
            _ctrl.Swarm.UpdateRoleState("build-fixer", SubAgentRoleState.Working, summary);
            _ctrl.NotifyStatus(summary);
        }));
        Grid.SetColumn(hdrBtns, 1);
        hdr.Children.Add(hdrBtns);
        root.Children.Add(hdr);

        // Toolbar
        Grid bar = new() { ColumnSpacing = 12 };
        bar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        bar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        bar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        _groupByBox = new ComboBox { Width = 180 };
        _groupByBox.Items.Add("Group by: Severity");
        _groupByBox.Items.Add("Group by: File");
        _groupByBox.Items.Add("Group by: Checker");
        _groupByBox.SelectedIndex = 0;
        _groupByBox.SelectionChanged += (_, _) =>
        {
            _groupBy = _groupByBox.SelectedIndex switch
            {
                1 => DiagnosticsGroupBy.File,
                2 => DiagnosticsGroupBy.Checker,
                _ => DiagnosticsGroupBy.Severity
            };
            RenderAll();
        };
        bar.Children.Add(_groupByBox);

        _deltaToggle = new ToggleSwitch
        {
            OffContent = "All Diagnostics",
            OnContent = "New-Diagnostic Delta Only",
            IsOn = false
        };
        _deltaToggle.Toggled += (_, _) =>
        {
            _onlyNewDelta = _deltaToggle.IsOn;
            RenderAll();
        };
        Grid.SetColumn(_deltaToggle, 1);
        bar.Children.Add(_deltaToggle);

        _kpiSummaryText = new TextBlock
        {
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center,
            HorizontalAlignment = HorizontalAlignment.Right
        };
        Grid.SetColumn(_kpiSummaryText, 2);
        bar.Children.Add(_kpiSummaryText);

        Grid.SetRow(bar, 1);
        root.Children.Add(bar);

        // Split: Left Diagnostics + Fix-All Preview, Right 18 LSPs + 32 Checkers
        Grid split = new() { ColumnSpacing = 12 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.25, GridUnitType.Star) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        Grid leftCol = new() { RowSpacing = 10 };
        leftCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        leftCol.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        _groupsPanel = new StackPanel { Spacing = 10, Padding = new Thickness(0, 0, 6, 8) };
        leftCol.Children.Add(UiHelpers.MakeCard(_theme, new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = _groupsPanel }, elevated: false, padding: 10));

        StackPanel previewStack = new() { Spacing = 6 };
        previewStack.Children.Add(new TextBlock
        {
            Text = "FIX-ALL PREVIEW",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicAccentBrush")
        });
        _fixAllPreviewText = new TextBlock
        {
            FontFamily = UiHelpers.MonoFont,
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        };
        previewStack.Children.Add(new ScrollViewer { MaxHeight = 140, Content = _fixAllPreviewText });
        Border previewCard = UiHelpers.MakeCard(_theme, previewStack, elevated: true, padding: 10);
        Grid.SetRow(previewCard, 1);
        leftCol.Children.Add(previewCard);
        split.Children.Add(leftCol);

        // Right column: 18 Managed LSP Servers + 32 Checkers
        Grid rightCol = new() { RowSpacing = 10 };
        rightCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        rightCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        StackPanel lspWrap = new() { Spacing = 6 };
        lspWrap.Children.Add(new TextBlock
        {
            Text = "MANAGED LSP SERVERS (18)",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicAccentBrush")
        });
        _lspListPanel = new StackPanel { Spacing = 5 };
        lspWrap.Children.Add(_lspListPanel);
        rightCol.Children.Add(UiHelpers.MakeCard(_theme, new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = lspWrap }, elevated: true, padding: 10));

        StackPanel chkWrap = new() { Spacing = 6 };
        chkWrap.Children.Add(new TextBlock
        {
            Text = $"CODE CHECKERS ({_ctrl.Diagnostics.Checkers.Count})",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicAccentSecondaryBrush")
        });
        _checkersListPanel = new StackPanel { Spacing = 5 };
        chkWrap.Children.Add(_checkersListPanel);
        Border chkCard = UiHelpers.MakeCard(_theme, new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = chkWrap }, elevated: true, padding: 10);
        Grid.SetRow(chkCard, 1);
        rightCol.Children.Add(chkCard);

        Grid.SetColumn(rightCol, 1);
        split.Children.Add(rightCol);

        Grid.SetRow(split, 2);
        root.Children.Add(split);

        Content = root;

        _ctrl.Diagnostics.Changed += () => DispatcherQueue.TryEnqueue(RenderAll);
        RenderAll();
    }

    private void RenderAll()
    {
        IReadOnlyList<DiagnosticGroup> groups = _ctrl.Diagnostics.GroupDiagnostics(_groupBy, _onlyNewDelta);
        int runningLsp = _ctrl.Diagnostics.LspServers.Count(s => s.Status == "Running");
        int enabledCheckers = _ctrl.Diagnostics.Checkers.Count(c => c.Enabled);
        int totalDiag = groups.Sum(g => g.Count);
        int errs = groups.Sum(g => g.ErrorCount);
        int warns = groups.Sum(g => g.WarningCount);

        _kpiSummaryText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"{runningLsp}/{_ctrl.Diagnostics.LspServers.Count} LSPs running · {enabledCheckers}/{_ctrl.Diagnostics.Checkers.Count} checkers on · {errs} errors, {warns} warnings ({totalDiag} shown)");

        // Diagnostics Groups
        _groupsPanel.Children.Clear();
        if (groups.Count == 0)
        {
            _groupsPanel.Children.Add(UiHelpers.MakeCard(_theme, new TextBlock
            {
                Text = "Zero diagnostics in current filter — workspace is clean.",
                FontSize = 13,
                Foreground = _theme.Brush("SonicSuccessBrush")
            }, elevated: true));
        }
        else
        {
            foreach (DiagnosticGroup g in groups)
            {
                StackPanel grpStack = new() { Spacing = 6 };
                StackPanel grpHdr = new() { Orientation = Orientation.Horizontal, Spacing = 8 };
                grpHdr.Children.Add(new TextBlock
                {
                    Text = g.GroupKey,
                    FontSize = 13.5,
                    FontWeight = FontWeights.SemiBold,
                    Foreground = _theme.Brush("SonicTextBrush")
                });
                grpHdr.Children.Add(UiHelpers.MakeBadge(_theme, $"{g.Count} items", g.ErrorCount > 0 ? "danger" : (g.WarningCount > 0 ? "warning" : "accent")));
                grpStack.Children.Add(grpHdr);

                foreach (UnifiedDiagnostic d in g.Items)
                {
                    StackPanel itemStack = new() { Spacing = 3 };
                    StackPanel top = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
                    top.Children.Add(UiHelpers.MakeBadge(_theme, d.Severity.ToString(), SevTone(d.Severity)));
                    top.Children.Add(UiHelpers.MakeBadge(_theme, $"{d.SourceChecker} {d.Code}", "muted"));
                    if (d.IsNewSinceBaseline)
                    {
                        top.Children.Add(UiHelpers.MakeBadge(_theme, "NEW DELTA", "accent"));
                    }
                    if (d.CanAutoFix)
                    {
                        top.Children.Add(UiHelpers.MakeBadge(_theme, "Auto-Fix", "success"));
                    }
                    top.Children.Add(new TextBlock
                    {
                        Text = $"{d.FilePath}:{d.Line}:{d.Column}",
                        FontFamily = UiHelpers.MonoFont,
                        FontSize = 11.5,
                        Foreground = _theme.Brush("SonicTextMutedBrush"),
                        VerticalAlignment = VerticalAlignment.Center
                    });
                    itemStack.Children.Add(top);

                    itemStack.Children.Add(new TextBlock
                    {
                        Text = d.Message,
                        FontSize = 12.5,
                        Foreground = _theme.Brush("SonicTextBrush"),
                        TextWrapping = TextWrapping.Wrap
                    });
                    grpStack.Children.Add(UiHelpers.MakeCard(_theme, itemStack, elevated: true, padding: 8));
                }

                _groupsPanel.Children.Add(grpStack);
            }
        }

        _fixAllPreviewText.Text = _ctrl.Diagnostics.BuildFixAllPreview(_onlyNewDelta);

        // 18 LSP Servers
        _lspListPanel.Children.Clear();
        foreach (LspServerInfo lsp in _ctrl.Diagnostics.LspServers)
        {
            Grid row = new() { ColumnSpacing = 8 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel info = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
            info.Children.Add(new TextBlock
            {
                Text = lsp.Name,
                FontSize = 12.5,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicTextBrush")
            });
            info.Children.Add(new TextBlock
            {
                Text = $"({lsp.Language} · {lsp.LatencyMs}ms)",
                FontSize = 11,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                VerticalAlignment = VerticalAlignment.Center
            });
            row.Children.Add(info);

            StackPanel right = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            right.Children.Add(UiHelpers.MakeBadge(_theme, lsp.Status, lsp.Status == "Running" ? "success" : (lsp.Status == "Idle" ? "accent" : "muted")));
            string lspId = lsp.Id;
            right.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Restart", (_, _) =>
            {
                _ctrl.Diagnostics.RestartLspServer(lspId);
                _ctrl.NotifyStatus($"Restarted LSP server '{lsp.Name}'");
            }));
            Grid.SetColumn(right, 1);
            row.Children.Add(right);

            _lspListPanel.Children.Add(UiHelpers.MakeCard(_theme, row, elevated: false, padding: 6));
        }

        // 32 Checkers
        _checkersListPanel.Children.Clear();
        foreach (CodeCheckerInfo chk in _ctrl.Diagnostics.Checkers)
        {
            Grid row = new() { ColumnSpacing = 8 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel info = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
            info.Children.Add(new TextBlock
            {
                Text = chk.Name,
                FontSize = 12,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicTextBrush")
            });
            info.Children.Add(new TextBlock
            {
                Text = $"{chk.Category} · {chk.Languages}",
                FontSize = 11,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                VerticalAlignment = VerticalAlignment.Center
            });
            row.Children.Add(info);

            StackPanel right = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            if (chk.IssuesFound > 0)
            {
                right.Children.Add(UiHelpers.MakeBadge(_theme, $"{chk.IssuesFound} issues", "warning"));
            }
            if (chk.AutoFixCapable)
            {
                right.Children.Add(UiHelpers.MakeBadge(_theme, "Fix", "accent"));
            }
            string chkId = chk.Id;
            bool curEnabled = chk.Enabled;
            right.Children.Add(UiHelpers.MakePillButton(_theme, curEnabled ? "On" : "Off", curEnabled, (_, _) =>
            {
                _ctrl.Diagnostics.ToggleChecker(chkId, !curEnabled);
            }));
            Grid.SetColumn(right, 1);
            row.Children.Add(right);

            _checkersListPanel.Children.Add(UiHelpers.MakeCard(_theme, row, elevated: false, padding: 6));
        }
    }

    private static string SevTone(DiagnosticSeverity sev) => sev switch
    {
        DiagnosticSeverity.Error => "danger",
        DiagnosticSeverity.Warning => "warning",
        DiagnosticSeverity.Info => "accent",
        _ => "muted"
    };
}
