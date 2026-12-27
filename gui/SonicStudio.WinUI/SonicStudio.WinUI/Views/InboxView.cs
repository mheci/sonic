using System.Globalization;
using Microsoft.UI.Input;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;
using Windows.System;
using Windows.UI.Core;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Inbox Sidebar V2 (Primary Landing View — T3 Code-Inspired, Modernized):
/// flat thread list with rich active cards, collapsible compact Settled section,
/// filters, project chips, sort, multi-select bulk actions, right-click &amp; hover actions,
/// and keyboard-first shortcuts (j/k, /, N, S, U, Enter).
/// </summary>
public sealed class InboxView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;

    private readonly StackPanel _filterBar;
    private readonly StackPanel _projectChipsBar;
    private readonly TextBox _searchBox;
    private readonly ComboBox _sortBox;
    private readonly Border _bulkBar;
    private readonly TextBlock _bulkCountText;
    private readonly TextBlock _summaryBadgeText;
    private readonly StackPanel _activeListPanel;
    private readonly Expander _settledExpander;
    private readonly StackPanel _settledListPanel;
    private readonly TextBlock _titleText;
    private readonly TextBlock _subtitleText;
    private readonly TextBlock _activeSectionLabel;

    private readonly HashSet<string> _selectedIds = new(StringComparer.OrdinalIgnoreCase);
    private List<InboxThread> _renderedActive = [];
    private InboxFilterKind _activeFilter = InboxFilterKind.All;
    private string _activeProject = "All";
    private InboxSortKind _activeSort = InboxSortKind.Recent;
    private int _focusedIndex;

    public InboxView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        Grid root = new() { RowSpacing = 10, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Filters + Search + Sort
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Project chips + Bulk bar
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Scrollable Active + Settled

        // Row 0: Header
        Grid hdr = new() { ColumnSpacing = 10 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        StackPanel titleStack = new() { Spacing = 2 };
        _titleText = new TextBlock
        {
            Text = _ctrl.Localization.Get("InboxTitle"),
            FontSize = 22,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        };
        _subtitleText = new TextBlock
        {
            Text = _ctrl.Localization.Get("InboxSubtitle"),
            FontSize = 12.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        };
        titleStack.Children.Add(_titleText);
        titleStack.Children.Add(_subtitleText);
        hdr.Children.Add(titleStack);

        StackPanel hdrActions = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        _summaryBadgeText = new TextBlock
        {
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center
        };
        hdrActions.Children.Add(_summaryBadgeText);
        hdrActions.Children.Add(UiHelpers.MakeSecondaryButton(_theme, _ctrl.Localization.Get("InboxCommandPalette"), (_, _) => _ctrl.RequestCommandPalette()));
        hdrActions.Children.Add(UiHelpers.MakePrimaryButton(_theme, _ctrl.Localization.Get("InboxNewThread"), (_, _) => _ = ShowNewThreadDialogAsync()));
        Grid.SetColumn(hdrActions, 1);
        hdr.Children.Add(hdrActions);
        root.Children.Add(hdr);

        // Row 1: Filter Bar + Search + Sort
        Grid controlsRow = new() { ColumnSpacing = 10 };
        controlsRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        controlsRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(240) });
        controlsRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _filterBar = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        controlsRow.Children.Add(_filterBar);

        _searchBox = new TextBox
        {
            PlaceholderText = "Filter threads... (press /)",
            FontSize = 12.5
        };
        _searchBox.TextChanged += (_, _) => RenderInbox();
        Grid.SetColumn(_searchBox, 1);
        controlsRow.Children.Add(_searchBox);

        _sortBox = new ComboBox { Width = 132 };
        _sortBox.Items.Add("Sort: Recent");
        _sortBox.Items.Add("Sort: Priority");
        _sortBox.Items.Add("Sort: Status");
        _sortBox.SelectedIndex = 0;
        _sortBox.SelectionChanged += (_, _) =>
        {
            _activeSort = _sortBox.SelectedIndex switch
            {
                1 => InboxSortKind.Priority,
                2 => InboxSortKind.Status,
                _ => InboxSortKind.Recent
            };
            RenderInbox();
        };
        Grid.SetColumn(_sortBox, 2);
        controlsRow.Children.Add(_sortBox);
        Grid.SetRow(controlsRow, 1);
        root.Children.Add(controlsRow);

        // Row 2: Project chips + Bulk actions bar
        StackPanel row2 = new() { Spacing = 8 };
        _projectChipsBar = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
        row2.Children.Add(_projectChipsBar);

        Grid bulkGrid = new() { ColumnSpacing = 8 };
        bulkGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        bulkGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        _bulkCountText = new TextBlock
        {
            FontSize = 12,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicAccentBrush"),
            VerticalAlignment = VerticalAlignment.Center
        };
        bulkGrid.Children.Add(_bulkCountText);

        StackPanel bulkBtns = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
        bulkBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Settle", (_, _) => RunBulk(ids => _ctrl.Inbox.BulkSettle(ids), "Settled")));
        bulkBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Mark Read", (_, _) => RunBulk(ids => _ctrl.Inbox.BulkMarkRead(ids), "Marked read")));
        bulkBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Archive", (_, _) => RunBulk(ids => _ctrl.Inbox.BulkArchive(ids), "Archived")));
        bulkBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Delete", (_, _) => RunBulk(ids => _ctrl.Inbox.BulkDelete(ids), "Deleted")));
        bulkBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Clear", (_, _) =>
        {
            _selectedIds.Clear();
            RenderInbox();
        }));
        Grid.SetColumn(bulkBtns, 1);
        bulkGrid.Children.Add(bulkBtns);

        _bulkBar = UiHelpers.MakeCard(_theme, bulkGrid, elevated: true, padding: 8);
        _bulkBar.Visibility = Visibility.Collapsed;
        row2.Children.Add(_bulkBar);

        Grid.SetRow(row2, 2);
        root.Children.Add(row2);

        // Row 3: Scrollable Active Threads + Collapsible Settled Section
        StackPanel bodyStack = new() { Spacing = 12, Padding = new Thickness(0, 2, 6, 12) };

        _activeSectionLabel = new TextBlock
        {
            Text = _ctrl.Localization.Get("InboxActiveSection"),
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        };
        bodyStack.Children.Add(_activeSectionLabel);

        _activeListPanel = new StackPanel { Spacing = 8 };
        bodyStack.Children.Add(_activeListPanel);

        _settledListPanel = new StackPanel { Spacing = 6, Padding = new Thickness(0, 6, 0, 2) };
        _settledExpander = new Expander
        {
            Header = $"{_ctrl.Localization.Get("InboxSettledSection")} (0)",
            IsExpanded = false,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            HorizontalContentAlignment = HorizontalAlignment.Stretch,
            Content = _settledListPanel
        };
        bodyStack.Children.Add(_settledExpander);

        ScrollViewer scroller = new()
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Content = bodyStack
        };
        Grid.SetRow(scroller, 3);
        root.Children.Add(scroller);

        Content = root;

        // Keyboard-first inbox shortcuts (j/k, /, N, S, U, Enter)
        KeyDown += OnInboxKeyDown;

        _ctrl.Inbox.Changed += () => DispatcherQueue.TryEnqueue(RenderInbox);
        _ctrl.Localization.CultureChanged += _ => DispatcherQueue.TryEnqueue(RefreshLocalizedStrings);

        RenderInbox();
    }

    public void FocusSearchBox()
    {
        _searchBox.Focus(FocusState.Programmatic);
    }

    public async Task ShowNewThreadDialogAsync()
    {
        StackPanel form = new() { Spacing = 8 };
        TextBox titleBox = new() { Header = "Thread Title", PlaceholderText = "e.g., Audit CUDA KV eviction guardrails" };
        TextBox projBox = new() { Header = "Project", Text = "sonic-engine" };
        ComboBox sandboxBox = new() { Header = "Sandbox Profile", HorizontalAlignment = HorizontalAlignment.Stretch };
        sandboxBox.Items.Add("Standard");
        sandboxBox.Items.Add("Strict");
        sandboxBox.Items.Add("Relaxed");
        sandboxBox.Items.Add("Custom");
        sandboxBox.SelectedIndex = 0;

        form.Children.Add(titleBox);
        form.Children.Add(projBox);
        form.Children.Add(sandboxBox);

        ContentDialog dlg = new()
        {
            Title = "New Agent Thread",
            PrimaryButtonText = "Create & Open",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
            Content = form,
            XamlRoot = XamlRoot
        };

        if (XamlRoot is null) return;
        ContentDialogResult res = await dlg.ShowAsync();
        if (res != ContentDialogResult.Primary) return;

        SandboxProfileKind profile = sandboxBox.SelectedIndex switch
        {
            1 => SandboxProfileKind.Strict,
            2 => SandboxProfileKind.Relaxed,
            3 => SandboxProfileKind.Custom,
            _ => SandboxProfileKind.Standard
        };

        InboxThread created = _ctrl.Inbox.CreateThread(
            string.IsNullOrWhiteSpace(titleBox.Text) ? "New Harness Session" : titleBox.Text,
            string.IsNullOrWhiteSpace(projBox.Text) ? "sonic" : projBox.Text,
            _ctrl.Telemetry.ActiveModelName,
            profile);
        _ctrl.NotifyStatus($"Created thread '{created.Title}'");
        _ctrl.OpenThread(created.Id);
    }

    private void RefreshLocalizedStrings()
    {
        _titleText.Text = _ctrl.Localization.Get("InboxTitle");
        _subtitleText.Text = _ctrl.Localization.Get("InboxSubtitle");
        _activeSectionLabel.Text = _ctrl.Localization.Get("InboxActiveSection");
        RenderInbox();
    }

    private void OnInboxKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (XamlRoot is not null && FocusManager.GetFocusedElement(XamlRoot) is TextBox) return;
        bool ctrlDown = InputKeyboardSource.GetKeyStateForCurrentThread(VirtualKey.Control).HasFlag(CoreVirtualKeyStates.Down);
        if (ctrlDown) return;

        switch (e.Key)
        {
            case VirtualKey.J:
                if (_renderedActive.Count > 0)
                {
                    _focusedIndex = Math.Min(_renderedActive.Count - 1, _focusedIndex + 1);
                    RenderInbox();
                    e.Handled = true;
                }
                break;
            case VirtualKey.K:
                if (_renderedActive.Count > 0)
                {
                    _focusedIndex = Math.Max(0, _focusedIndex - 1);
                    RenderInbox();
                    e.Handled = true;
                }
                break;
            case VirtualKey.Enter:
                if (_focusedIndex >= 0 && _focusedIndex < _renderedActive.Count)
                {
                    _ctrl.OpenThread(_renderedActive[_focusedIndex].Id);
                    e.Handled = true;
                }
                break;
            case VirtualKey.S:
                if (_focusedIndex >= 0 && _focusedIndex < _renderedActive.Count)
                {
                    InboxThread target = _renderedActive[_focusedIndex];
                    _ctrl.Inbox.Settle(target.Id, "Settled via shortcut (S)");
                    _ctrl.NotifyStatus($"Settled '{target.Title}'");
                    e.Handled = true;
                }
                break;
            case VirtualKey.U:
                if (_focusedIndex >= 0 && _focusedIndex < _renderedActive.Count)
                {
                    InboxThread target = _renderedActive[_focusedIndex];
                    _ctrl.Inbox.ToggleUnread(target.Id);
                    _ctrl.NotifyStatus($"Toggled unread on '{target.Title}'");
                    e.Handled = true;
                }
                break;
            case VirtualKey.N:
                _ = ShowNewThreadDialogAsync();
                e.Handled = true;
                break;
            case (VirtualKey)191: // '/' key
                FocusSearchBox();
                e.Handled = true;
                break;
        }
    }

    private void RenderInbox()
    {
        BuildFilterBar();
        BuildProjectChips();

        InboxQueryResult result = _ctrl.Inbox.Query(_activeFilter, _activeProject, _searchBox.Text, _activeSort);
        _renderedActive = result.Active.ToList();
        if (_focusedIndex >= _renderedActive.Count)
        {
            _focusedIndex = Math.Max(0, _renderedActive.Count - 1);
        }

        _summaryBadgeText.Text = string.Create(
            CultureInfo.InvariantCulture,
            $"{result.Active.Count} active · {result.Settled.Count} settled · {result.SnoozedCount} snoozed · auto-settle {_ctrl.Inbox.AutoSettleInactivityDays}d");

        UpdateBulkBar();

        // Render Active rich cards
        _activeListPanel.Children.Clear();
        if (result.Active.Count == 0)
        {
            _activeListPanel.Children.Add(UiHelpers.MakeCard(_theme, new TextBlock
            {
                Text = "Inbox zero — no active threads match this filter. Press N to start a new thread or expand Settled below.",
                FontSize = 13,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            }));
        }
        else
        {
            DateTimeOffset now = DateTimeOffset.Now;
            for (int i = 0; i < result.Active.Count; i++)
            {
                _activeListPanel.Children.Add(BuildActiveThreadCard(result.Active[i], i == _focusedIndex, now));
            }
        }

        // Render Settled compact rows
        _settledExpander.Header = $"{_ctrl.Localization.Get("InboxSettledSection")} ({result.Settled.Count}) · Auto-settled after {_ctrl.Inbox.AutoSettleInactivityDays}d or PR merge";
        _settledListPanel.Children.Clear();
        if (result.Settled.Count == 0)
        {
            _settledListPanel.Children.Add(new TextBlock
            {
                Text = "No settled threads.",
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                Margin = new Thickness(6, 4, 6, 4)
            });
        }
        else
        {
            DateTimeOffset now = DateTimeOffset.Now;
            foreach (InboxThread settled in result.Settled)
            {
                _settledListPanel.Children.Add(BuildSettledRow(settled, now));
            }
        }
    }

    private void BuildFilterBar()
    {
        _filterBar.Children.Clear();
        (InboxFilterKind Kind, string Key)[] filters =
        [
            (InboxFilterKind.All, "FilterAll"),
            (InboxFilterKind.Active, "FilterActive"),
            (InboxFilterKind.NeedsMe, "FilterNeedsMe"),
            (InboxFilterKind.Failed, "FilterFailed"),
            (InboxFilterKind.Settled, "FilterSettled"),
            (InboxFilterKind.Starred, "FilterStarred")
        ];

        foreach ((InboxFilterKind kind, string key) in filters)
        {
            InboxFilterKind captured = kind;
            _filterBar.Children.Add(UiHelpers.MakePillButton(_theme, _ctrl.Localization.Get(key), _activeFilter == captured, (_, _) =>
            {
                _activeFilter = captured;
                RenderInbox();
            }));
        }
    }

    private void BuildProjectChips()
    {
        _projectChipsBar.Children.Clear();
        _projectChipsBar.Children.Add(new TextBlock
        {
            Text = "Projects:",
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });

        List<string> projects = ["All", .. _ctrl.Inbox.GetProjects()];
        foreach (string proj in projects)
        {
            string captured = proj;
            _projectChipsBar.Children.Add(UiHelpers.MakePillButton(_theme, captured, _activeProject.Equals(captured, StringComparison.OrdinalIgnoreCase), (_, _) =>
            {
                _activeProject = captured;
                RenderInbox();
            }));
        }
    }

    private void UpdateBulkBar()
    {
        // Prune deleted IDs
        _selectedIds.RemoveWhere(id => _ctrl.Inbox.GetById(id) is null);
        if (_selectedIds.Count > 0)
        {
            _bulkCountText.Text = $"{_selectedIds.Count} thread(s) selected";
            _bulkBar.Visibility = Visibility.Visible;
        }
        else
        {
            _bulkBar.Visibility = Visibility.Collapsed;
        }
    }

    private void RunBulk(Func<IEnumerable<string>, int> op, string verb)
    {
        int n = op(_selectedIds.ToList());
        _selectedIds.Clear();
        _ctrl.NotifyStatus($"{verb} {n} thread(s)");
        RenderInbox();
    }

    private Border BuildActiveThreadCard(InboxThread thread, bool isFocused, DateTimeOffset now)
    {
        Grid cardGrid = new() { RowSpacing = 7 };
        cardGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Top meta row
        cardGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Live activity (optional)
        cardGrid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Badges + Token/Cost + Suggested Action

        // Top row: checkbox, unread dot, pin, project chip, title, age, quick buttons
        Grid topRow = new() { ColumnSpacing = 8 };
        topRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        topRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        topRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        StackPanel leftMeta = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        CheckBox chk = new()
        {
            MinWidth = 24,
            IsChecked = _selectedIds.Contains(thread.Id),
            VerticalAlignment = VerticalAlignment.Center
        };
        chk.Checked += (_, _) => { _selectedIds.Add(thread.Id); UpdateBulkBar(); };
        chk.Unchecked += (_, _) => { _selectedIds.Remove(thread.Id); UpdateBulkBar(); };
        leftMeta.Children.Add(chk);

        if (thread.IsUnread)
        {
            leftMeta.Children.Add(new Border
            {
                Width = 8,
                Height = 8,
                CornerRadius = new CornerRadius(4),
                Background = _theme.Brush("SonicAccentBrush"),
                VerticalAlignment = VerticalAlignment.Center
            });
        }

        if (thread.IsPinned)
        {
            leftMeta.Children.Add(UiHelpers.MakeBadge(_theme, "PIN", "warning"));
        }

        leftMeta.Children.Add(UiHelpers.MakeBadge(_theme, thread.Project, "accent_secondary"));
        topRow.Children.Add(leftMeta);

        Button titleBtn = new()
        {
            Background = new Microsoft.UI.Xaml.Media.SolidColorBrush(Microsoft.UI.Colors.Transparent),
            BorderThickness = new Thickness(0),
            Padding = new Thickness(4, 2, 4, 2),
            HorizontalAlignment = HorizontalAlignment.Left,
            Content = new TextBlock
            {
                Text = (thread.IsStarred ? "★ " : string.Empty) + thread.Title,
                FontSize = 14.5,
                FontWeight = thread.IsUnread ? FontWeights.Bold : FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextTrimming = TextTrimming.CharacterEllipsis
            }
        };
        titleBtn.Click += (_, _) => _ctrl.OpenThread(thread.Id);
        Grid.SetColumn(titleBtn, 1);
        topRow.Children.Add(titleBtn);

        StackPanel rightMeta = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        rightMeta.Children.Add(new TextBlock
        {
            Text = InboxService.FormatRelativeAge(thread.LastActivityAt, now),
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        rightMeta.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Settle", (_, _) =>
        {
            _ctrl.Inbox.Settle(thread.Id, "Manually settled");
            _ctrl.NotifyStatus($"Settled '{thread.Title}'");
        }));

        Button moreBtn = UiHelpers.MakeSecondaryButton(_theme, "⋯", (_, _) => { });
        moreBtn.Flyout = BuildThreadContextMenu(thread);
        rightMeta.Children.Add(moreBtn);

        Grid.SetColumn(rightMeta, 2);
        topRow.Children.Add(rightMeta);
        cardGrid.Children.Add(topRow);

        // Middle row: Live activity indicator when Running or Waiting
        if (!string.IsNullOrWhiteSpace(thread.LiveActivityText))
        {
            StackPanel activityRow = new() { Orientation = Orientation.Horizontal, Spacing = 8, Margin = new Thickness(32, 0, 0, 0) };
            if (thread.Status == ThreadStatus.Running)
            {
                activityRow.Children.Add(new ProgressRing
                {
                    IsActive = true,
                    Width = 14,
                    Height = 14,
                    Foreground = _theme.Brush("SonicAccentBrush")
                });
            }
            activityRow.Children.Add(new TextBlock
            {
                Text = thread.LiveActivityText,
                FontSize = 12,
                Foreground = _theme.Brush(thread.Status == ThreadStatus.Running ? "SonicAccentBrush" : "SonicWarningBrush")
            });
            Grid.SetRow(activityRow, 1);
            cardGrid.Children.Add(activityRow);
        }

        // Bottom row: Status badge, Model badge, Sandbox badge, PR badge, Token/Cost meter, AI-Suggested Next Action
        Grid bottomRow = new() { ColumnSpacing = 8, Margin = new Thickness(32, 0, 0, 0) };
        bottomRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        bottomRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        StackPanel badges = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        badges.Children.Add(UiHelpers.MakeBadge(_theme, FormatStatus(thread.Status), StatusTone(thread.Status)));
        badges.Children.Add(UiHelpers.MakeBadge(_theme, thread.ModelName, "muted"));
        badges.Children.Add(UiHelpers.MakeBadge(_theme, $"Sandbox: {thread.SandboxProfile}", SandboxTone(thread.SandboxProfile)));

        if (thread.PrNumber is int pr && thread.PrStatus != PrStatusKind.None)
        {
            badges.Children.Add(UiHelpers.MakeBadge(_theme, $"PR #{pr} · {thread.PrStatus}", PrTone(thread.PrStatus)));
        }

        string costStr = thread.EstimatedCostUsd <= 0.0001
            ? "Local $0.00"
            : string.Create(CultureInfo.InvariantCulture, $"~${thread.EstimatedCostUsd:0.00}");
        badges.Children.Add(new TextBlock
        {
            Text = string.Create(CultureInfo.InvariantCulture, $"{thread.TokensUsed:N0} tok · {costStr}"),
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        bottomRow.Children.Add(badges);

        StackPanel actionRow = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
        Button nextActionBtn = UiHelpers.MakePrimaryButton(_theme, thread.SuggestedAction, (_, _) =>
        {
            _ctrl.Inbox.ExecuteSuggestedAction(thread.Id);
            _ctrl.NotifyStatus($"Executed '{thread.SuggestedAction}' on '{thread.Title}'");
        });
        actionRow.Children.Add(nextActionBtn);
        actionRow.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Open", (_, _) => _ctrl.OpenThread(thread.Id)));
        Grid.SetColumn(actionRow, 1);
        bottomRow.Children.Add(actionRow);

        Grid.SetRow(bottomRow, 2);
        cardGrid.Children.Add(bottomRow);

        Border card = UiHelpers.MakeCard(_theme, cardGrid, elevated: true, padding: 12);
        if (isFocused)
        {
            card.BorderBrush = _theme.Brush("SonicAccentBrush");
            card.BorderThickness = new Thickness(1.5);
        }
        card.ContextFlyout = BuildThreadContextMenu(thread);
        return card;
    }

    private Border BuildSettledRow(InboxThread thread, DateTimeOffset now)
    {
        Grid row = new() { ColumnSpacing = 10 };
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        row.Children.Add(UiHelpers.MakeBadge(_theme, thread.Project, "muted"));

        StackPanel mid = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        mid.Children.Add(new TextBlock
        {
            Text = thread.Title,
            FontSize = 13,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextTrimming = TextTrimming.CharacterEllipsis
        });
        if (!string.IsNullOrWhiteSpace(thread.SettledReason))
        {
            mid.Children.Add(UiHelpers.MakeBadge(_theme, thread.SettledReason, "success"));
        }
        Grid.SetColumn(mid, 1);
        row.Children.Add(mid);

        StackPanel right = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        right.Children.Add(new TextBlock
        {
            Text = InboxService.FormatRelativeAge(thread.LastActivityAt, now),
            FontSize = 11,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        right.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Unsettle", (_, _) =>
        {
            _ctrl.Inbox.Unsettle(thread.Id);
            _ctrl.NotifyStatus($"Unsettled '{thread.Title}' back to active");
        }));
        right.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Open", (_, _) => _ctrl.OpenThread(thread.Id)));
        Grid.SetColumn(right, 2);
        row.Children.Add(right);

        Border border = UiHelpers.MakeCard(_theme, row, elevated: false, padding: 8);
        border.ContextFlyout = BuildThreadContextMenu(thread);
        return border;
    }

    private MenuFlyout BuildThreadContextMenu(InboxThread thread)
    {
        MenuFlyout flyout = new();

        MenuFlyoutItem openItem = new() { Text = "Open Timeline" };
        openItem.Click += (_, _) => _ctrl.OpenThread(thread.Id);
        flyout.Items.Add(openItem);

        MenuFlyoutItem settleItem = new() { Text = thread.IsSettled ? "Unsettle -> Active" : "Settle (S)" };
        settleItem.Click += (_, _) =>
        {
            if (thread.IsSettled) _ctrl.Inbox.Unsettle(thread.Id);
            else _ctrl.Inbox.Settle(thread.Id, "Manually settled");
        };
        flyout.Items.Add(settleItem);

        MenuFlyoutSubItem snoozeSub = new() { Text = "Snooze" };
        MenuFlyoutItem s1h = new() { Text = "1 hour" };
        s1h.Click += (_, _) => { _ctrl.Inbox.Snooze(thread.Id, SnoozePreset.OneHour); _ctrl.NotifyStatus("Snoozed for 1 hour"); };
        MenuFlyoutItem sTom = new() { Text = "Tomorrow 9:00" };
        sTom.Click += (_, _) => { _ctrl.Inbox.Snooze(thread.Id, SnoozePreset.TomorrowNineAm); _ctrl.NotifyStatus("Snoozed until tomorrow 9:00"); };
        MenuFlyoutItem sMon = new() { Text = "Next Monday" };
        sMon.Click += (_, _) => { _ctrl.Inbox.Snooze(thread.Id, SnoozePreset.NextMonday); _ctrl.NotifyStatus("Snoozed until next Monday 9:00"); };
        snoozeSub.Items.Add(s1h);
        snoozeSub.Items.Add(sTom);
        snoozeSub.Items.Add(sMon);
        flyout.Items.Add(snoozeSub);

        MenuFlyoutItem renameItem = new() { Text = "Rename..." };
        renameItem.Click += (_, _) => _ = ShowRenameDialogAsync(thread);
        flyout.Items.Add(renameItem);

        MenuFlyoutItem unreadItem = new() { Text = thread.IsUnread ? "Mark Read (U)" : "Mark Unread (U)" };
        unreadItem.Click += (_, _) => _ctrl.Inbox.ToggleUnread(thread.Id);
        flyout.Items.Add(unreadItem);

        MenuFlyoutItem pinItem = new() { Text = thread.IsPinned ? "Unpin" : "Pin to Top" };
        pinItem.Click += (_, _) => _ctrl.Inbox.TogglePin(thread.Id);
        flyout.Items.Add(pinItem);

        MenuFlyoutItem starItem = new() { Text = thread.IsStarred ? "Unstar" : "Star" };
        starItem.Click += (_, _) => _ctrl.Inbox.ToggleStar(thread.Id);
        flyout.Items.Add(starItem);

        MenuFlyoutItem forkItem = new() { Text = "Fork Thread" };
        forkItem.Click += (_, _) =>
        {
            InboxThread? forked = _ctrl.Inbox.ForkThread(thread.Id);
            if (forked is not null) _ctrl.NotifyStatus($"Forked -> '{forked.Title}'");
        };
        flyout.Items.Add(forkItem);

        flyout.Items.Add(new MenuFlyoutSeparator());

        MenuFlyoutItem archiveItem = new() { Text = "Archive" };
        archiveItem.Click += (_, _) => { _ctrl.Inbox.Archive(thread.Id); _ctrl.NotifyStatus($"Archived '{thread.Title}'"); };
        flyout.Items.Add(archiveItem);

        MenuFlyoutItem deleteItem = new() { Text = "Delete" };
        deleteItem.Click += (_, _) => { _ctrl.Inbox.Delete(thread.Id); _ctrl.NotifyStatus($"Deleted '{thread.Title}'"); };
        flyout.Items.Add(deleteItem);

        return flyout;
    }

    private async Task ShowRenameDialogAsync(InboxThread thread)
    {
        if (XamlRoot is null) return;
        TextBox box = new() { Text = thread.Title, PlaceholderText = "Thread title" };
        ContentDialog dlg = new()
        {
            Title = "Rename Thread",
            PrimaryButtonText = "Save",
            CloseButtonText = "Cancel",
            DefaultButton = ContentDialogButton.Primary,
            Content = box,
            XamlRoot = XamlRoot
        };
        if (await dlg.ShowAsync() == ContentDialogResult.Primary && !string.IsNullOrWhiteSpace(box.Text))
        {
            _ctrl.Inbox.Rename(thread.Id, box.Text);
            _ctrl.NotifyStatus("Thread renamed");
        }
    }

    private static string FormatStatus(ThreadStatus s) => s switch
    {
        ThreadStatus.NeedsApproval => "Needs Approval",
        _ => s.ToString()
    };

    private static string StatusTone(ThreadStatus s) => s switch
    {
        ThreadStatus.Running => "accent",
        ThreadStatus.NeedsApproval => "warning",
        ThreadStatus.Failed => "danger",
        _ => "muted"
    };

    private static string SandboxTone(SandboxProfileKind p) => p switch
    {
        SandboxProfileKind.Strict => "success",
        SandboxProfileKind.Relaxed => "warning",
        SandboxProfileKind.Custom => "accent_secondary",
        _ => "accent"
    };

    private static string PrTone(PrStatusKind pr) => pr switch
    {
        PrStatusKind.ChecksPassing or PrStatusKind.Merged => "success",
        PrStatusKind.ChecksFailing => "danger",
        PrStatusKind.Open => "accent",
        _ => "muted"
    };
}
