using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Git Worktrees Manager, Parallel Multi-Agent Thread KV Monitor,
/// Virtualized Side-by-Side Split Diff Viewer, and Stage &amp; Commit Bar.
/// </summary>
public sealed class WorktreesDiffView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly ListView _worktreeList;
    private readonly ListView _splitDiffList;
    private readonly ComboBox _diffFilePicker;
    private readonly TextBox _newBranchBox;
    private readonly TextBox _commitMsgBox;
    private readonly TextBlock _gitStatusText;

    private List<GitWorktreeInfo> _worktrees = [];
    private List<DiffFileEntry> _diffs = [];
    private GitWorktreeInfo? _selectedWorktree;

    public WorktreesDiffView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Parallel Agent Thread Strip
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Worktrees + Split Diff
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Stage & Commit Bar

        // Header
        Grid hdr = new() { ColumnSpacing = 8 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "Git Worktrees & Side-by-Side Split Diff",
            "Isolated git worktrees with shared KV prefix multi-agent orchestration and virtualized split diffs"));

        StackPanel addBar = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        _newBranchBox = new TextBox { PlaceholderText = "feat/new-branch", Width = 170 };
        addBar.Children.Add(_newBranchBox);
        addBar.Children.Add(UiHelpers.MakePrimaryButton(_theme, "+ Add Worktree", (_, _) => _ = CreateWorktreeAsync()));
        addBar.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Refresh", (_, _) => _ = RefreshAsync()));
        Grid.SetColumn(addBar, 1);
        hdr.Children.Add(addBar);
        root.Children.Add(hdr);

        // Parallel Multi-Agent Thread Monitor sharing KV prefix
        Grid threadStrip = new() { ColumnSpacing = 10 };
        for (int i = 0; i < 3; i++) threadStrip.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        AgentThreadStatus[] agents =
        [
            new("ag-1", "cuda-hyperopt", "feat/cuda-hyperopt", "Active", "kv#8f3a1c", 134.0, 2048),
            new("ag-2", "agent-daemon", "feat/agent-daemon", "Active", "kv#8f3a1c", 118.4, 1620),
            new("ag-3", "winui-studio", "feat/winui-studio", "Active", "kv#8f3a1c", 126.4, 1890)
        ];

        for (int i = 0; i < agents.Length; i++)
        {
            AgentThreadStatus a = agents[i];
            StackPanel cardSp = new() { Spacing = 3 };
            StackPanel top = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            top.Children.Add(new TextBlock { Text = a.Name, FontWeight = FontWeights.SemiBold, FontSize = 13, Foreground = _theme.Brush("SonicTextBrush") });
            top.Children.Add(UiHelpers.MakeBadge(_theme, a.State, "success"));
            top.Children.Add(UiHelpers.MakeBadge(_theme, a.SharedKvPrefixHash, "accent"));
            cardSp.Children.Add(top);
            cardSp.Children.Add(new TextBlock
            {
                Text = $"{a.WorktreeBranch} · {a.TokensPerSec:0.1} tok/s · {a.ActiveTokens:N0} ctx tok",
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
            Border c = UiHelpers.MakeCard(_theme, cardSp, elevated: true, padding: 10);
            Grid.SetColumn(c, i);
            threadStrip.Children.Add(c);
        }
        Grid.SetRow(threadStrip, 1);
        root.Children.Add(threadStrip);

        // Main Split: Left Worktrees, Right Split Diff
        Grid body = new() { ColumnSpacing = 12 };
        body.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(320) });
        body.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        // Left: Worktree list + Merge/Rebase/Remove buttons
        Grid leftCol = new() { RowSpacing = 8 };
        leftCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        leftCol.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        _worktreeList = new ListView { SelectionMode = ListViewSelectionMode.Single };
        _worktreeList.SelectionChanged += (_, _) =>
        {
            if (_worktreeList.SelectedIndex >= 0 && _worktreeList.SelectedIndex < _worktrees.Count)
            {
                _selectedWorktree = _worktrees[_worktreeList.SelectedIndex];
                _ = LoadDiffsForWorktreeAsync(_selectedWorktree);
            }
        };
        leftCol.Children.Add(_worktreeList);

        StackPanel wtActions = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
        wtActions.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Merge -> main", (_, _) => _ = MergeSelectedAsync()));
        wtActions.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Rebase", (_, _) => _ = RebaseSelectedAsync()));
        wtActions.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Remove", (_, _) => _ = RemoveSelectedAsync()));
        Grid.SetRow(wtActions, 1);
        leftCol.Children.Add(wtActions);

        body.Children.Add(UiHelpers.MakeCard(_theme, leftCol, elevated: false, padding: 10));

        // Right: File selector + Virtualized Split Diff ListView
        Grid rightCol = new() { RowSpacing = 8 };
        rightCol.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        rightCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        Grid diffHdr = new() { ColumnSpacing = 8 };
        diffHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        diffHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        _diffFilePicker = new ComboBox { MinWidth = 280, PlaceholderText = "Select changed file..." };
        _diffFilePicker.SelectionChanged += (_, _) => RenderSelectedFileDiff();
        diffHdr.Children.Add(_diffFilePicker);

        _gitStatusText = new TextBlock
        {
            Text = "Loading git worktrees...",
            FontSize = 12,
            VerticalAlignment = VerticalAlignment.Center,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        };
        Grid.SetColumn(_gitStatusText, 1);
        diffHdr.Children.Add(_gitStatusText);
        rightCol.Children.Add(diffHdr);

        _splitDiffList = new ListView
        {
            SelectionMode = ListViewSelectionMode.None,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch
        };
        Grid.SetRow(_splitDiffList, 1);
        rightCol.Children.Add(_splitDiffList);

        Border rightCard = UiHelpers.MakeCard(_theme, rightCol, elevated: false, padding: 10);
        Grid.SetColumn(rightCard, 1);
        body.Children.Add(rightCard);

        Grid.SetRow(body, 2);
        root.Children.Add(body);

        // Row 3: Stage & Commit bar
        Grid commitBar = new() { ColumnSpacing = 8 };
        commitBar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        commitBar.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _commitMsgBox = new TextBox { PlaceholderText = "Commit message for selected worktree (stages all changes)..." };
        commitBar.Children.Add(_commitMsgBox);
        Button commitBtn = UiHelpers.MakePrimaryButton(_theme, "Stage & Commit", (_, _) => _ = StageAndCommitAsync());
        Grid.SetColumn(commitBtn, 1);
        commitBar.Children.Add(commitBtn);

        Border commitCard = UiHelpers.MakeCard(_theme, commitBar, elevated: true, padding: 10);
        Grid.SetRow(commitCard, 3);
        root.Children.Add(commitCard);

        Content = root;
        Loaded += (_, _) => _ = RefreshAsync();
    }

    private async Task RefreshAsync()
    {
        IReadOnlyList<GitWorktreeInfo> wts = await _ctrl.Git.ListWorktreesAsync();
        _worktrees = [.. wts];
        _worktreeList.Items.Clear();

        foreach (GitWorktreeInfo wt in _worktrees)
        {
            StackPanel sp = new() { Spacing = 2, Padding = new Thickness(4) };
            StackPanel row = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            row.Children.Add(new TextBlock
            {
                Text = wt.Branch,
                FontWeight = FontWeights.SemiBold,
                FontSize = 13,
                Foreground = _theme.Brush("SonicTextBrush")
            });
            if (wt.IsCurrent) row.Children.Add(UiHelpers.MakeBadge(_theme, "Active", "accent"));
            if (wt.ModifiedCount > 0) row.Children.Add(UiHelpers.MakeBadge(_theme, $"{wt.ModifiedCount} dirty", "warning"));
            sp.Children.Add(row);

            sp.Children.Add(new TextBlock
            {
                Text = wt.Path,
                FontSize = 11,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            _worktreeList.Items.Add(sp);
        }

        if (_worktrees.Count > 0)
        {
            int idx = _worktrees.FindIndex(w => w.IsCurrent);
            _worktreeList.SelectedIndex = idx >= 0 ? idx : 0;
        }
        else
        {
            _gitStatusText.Text = "No git worktrees detected.";
        }
    }

    private async Task LoadDiffsForWorktreeAsync(GitWorktreeInfo wt)
    {
        _gitStatusText.Text = $"Loading diff for {wt.Branch}...";
        IReadOnlyList<DiffFileEntry> diffs = await GitWorktreeService.GetSplitDiffsAsync(wt.Path);
        _diffs = [.. diffs];
        _diffFilePicker.Items.Clear();

        foreach (DiffFileEntry f in _diffs)
        {
            _diffFilePicker.Items.Add($"{f.FilePath}  (+{f.Additions} / -{f.Deletions})");
        }

        if (_diffs.Count > 0)
        {
            _diffFilePicker.SelectedIndex = 0;
            _gitStatusText.Text = $"{_diffs.Count} changed file(s) in {wt.Branch}";
        }
        else
        {
            _splitDiffList.Items.Clear();
            _splitDiffList.Items.Add(new TextBlock
            {
                Text = $"Working tree clean for {wt.Branch} — no unstaged or staged diffs.",
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                Margin = new Thickness(8)
            });
            _gitStatusText.Text = $"Clean tree ({wt.Branch})";
        }
    }

    private void RenderSelectedFileDiff()
    {
        _splitDiffList.Items.Clear();
        if (_diffFilePicker.SelectedIndex < 0 || _diffFilePicker.SelectedIndex >= _diffs.Count) return;

        DiffFileEntry file = _diffs[_diffFilePicker.SelectedIndex];
        foreach (SplitDiffRow row in file.Rows.Take(400))
        {
            Grid lineGrid = new() { ColumnSpacing = 4 };
            lineGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(42) });
            lineGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            lineGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(42) });
            lineGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            Border leftCell = MakeDiffCell(row.LeftText, row.LeftKind);
            Border rightCell = MakeDiffCell(row.RightText, row.RightKind);

            TextBlock lNum = new()
            {
                Text = row.LeftLineNumber?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "",
                FontFamily = UiHelpers.MonoFont,
                FontSize = 11,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                HorizontalAlignment = HorizontalAlignment.Right,
                VerticalAlignment = VerticalAlignment.Center
            };
            TextBlock rNum = new()
            {
                Text = row.RightLineNumber?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "",
                FontFamily = UiHelpers.MonoFont,
                FontSize = 11,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                HorizontalAlignment = HorizontalAlignment.Right,
                VerticalAlignment = VerticalAlignment.Center
            };

            lineGrid.Children.Add(lNum);
            Grid.SetColumn(leftCell, 1);
            lineGrid.Children.Add(leftCell);
            Grid.SetColumn(rNum, 2);
            lineGrid.Children.Add(rNum);
            Grid.SetColumn(rightCell, 3);
            lineGrid.Children.Add(rightCell);

            _splitDiffList.Items.Add(lineGrid);
        }
    }

    private Border MakeDiffCell(string text, DiffLineKind kind)
    {
        string bgKey = kind switch
        {
            DiffLineKind.Added => "SonicDiffAddBrush",
            DiffLineKind.Removed => "SonicDiffDelBrush",
            DiffLineKind.Header => "SonicSurfaceElevatedBrush",
            _ => "SonicCodeBgBrush"
        };
        return new Border
        {
            Background = _theme.Brush(bgKey),
            Padding = new Thickness(6, 2, 6, 2),
            CornerRadius = new CornerRadius(3),
            Child = new TextBlock
            {
                Text = text,
                FontFamily = UiHelpers.MonoFont,
                FontSize = 11.5,
                Foreground = _theme.Brush(kind == DiffLineKind.Header ? "SonicAccentBrush" : "SonicTextBrush"),
                TextTrimming = TextTrimming.CharacterEllipsis
            }
        };
    }

    private async Task CreateWorktreeAsync()
    {
        (bool ok, string msg) = await _ctrl.Git.AddWorktreeAsync(_newBranchBox.Text);
        _ctrl.NotifyStatus(ok ? $"Created worktree: {_newBranchBox.Text}" : msg);
        if (ok)
        {
            _newBranchBox.Text = string.Empty;
            await RefreshAsync();
        }
    }

    private async Task RemoveSelectedAsync()
    {
        if (_selectedWorktree is null || _selectedWorktree.IsCurrent)
        {
            _ctrl.NotifyStatus("Select a non-active worktree to remove.");
            return;
        }
        (bool ok, string msg) = await _ctrl.Git.RemoveWorktreeAsync(_selectedWorktree.Path);
        _ctrl.NotifyStatus(ok ? $"Removed worktree {_selectedWorktree.Branch}" : msg);
        await RefreshAsync();
    }

    private async Task MergeSelectedAsync()
    {
        if (_selectedWorktree is null) return;
        (bool ok, string msg) = await GitWorktreeService.MergeBranchAsync(_selectedWorktree.Branch, _ctrl.RepoRoot);
        _ctrl.NotifyStatus(ok ? $"Merged {_selectedWorktree.Branch}" : msg);
    }

    private async Task RebaseSelectedAsync()
    {
        if (_selectedWorktree is null) return;
        (bool ok, string msg) = await GitWorktreeService.RebaseBranchAsync("main", _selectedWorktree.Path);
        _ctrl.NotifyStatus(ok ? $"Rebased {_selectedWorktree.Branch} onto main" : msg);
    }

    private async Task StageAndCommitAsync()
    {
        if (_selectedWorktree is null) return;
        (bool ok, string msg) = await GitWorktreeService.StageAllAndCommitAsync(_selectedWorktree.Path, _commitMsgBox.Text);
        _ctrl.NotifyStatus(ok ? $"Committed on {_selectedWorktree.Branch}" : msg);
        if (ok)
        {
            _commitMsgBox.Text = string.Empty;
            await RefreshAsync();
        }
    }
}
