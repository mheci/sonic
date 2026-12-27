using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Visual Context Manager: 8-bucket stacked color-coded token budget bar,
/// message pin/prune toggles, branch DAG tree, and manual/auto compaction preview.
/// </summary>
public sealed class ContextManagerView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly Grid _stackedBar;
    private readonly StackPanel _legendPanel;
    private readonly ListView _messagesList;
    private readonly TextBlock _summaryText;
    private readonly TextBlock _compactionPreview;

    public ContextManagerView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        // Header
        Grid hdr = new() { ColumnSpacing = 10 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "Visual Context Manager",
            "8-bucket live token budget (system, rules, skills, memory, files, tools, history, kv_cached) + message pinning, branching, and compaction"));

        StackPanel actions = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        actions.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Refresh Budget", (_, _) => Rebuild()));
        actions.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Auto-Compact Unpinned", (_, _) => RunCompaction()));
        Grid.SetColumn(actions, 1);
        hdr.Children.Add(actions);
        root.Children.Add(hdr);

        // Stacked 8-Bucket Token Bar Card
        StackPanel barCardSp = new() { Spacing = 8 };
        _summaryText = new TextBlock { FontSize = 13, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") };
        _stackedBar = new Grid { Height = 24, CornerRadius = new CornerRadius(6) };
        _legendPanel = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 10 };

        barCardSp.Children.Add(_summaryText);
        barCardSp.Children.Add(_stackedBar);
        barCardSp.Children.Add(new ScrollViewer
        {
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = _legendPanel
        });
        Border barCard = UiHelpers.MakeCard(_theme, barCardSp, elevated: true, padding: 14);
        Grid.SetRow(barCard, 1);
        root.Children.Add(barCard);

        // Split: Left Message Pin/Prune List, Right Branch DAG & Compaction Preview
        Grid split = new() { ColumnSpacing = 12 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.4, GridUnitType.Star) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        _messagesList = new ListView { SelectionMode = ListViewSelectionMode.None };
        split.Children.Add(UiHelpers.MakeCard(_theme, _messagesList, elevated: false, padding: 10));

        StackPanel rightSp = new() { Spacing = 10 };
        rightSp.Children.Add(new TextBlock
        {
            Text = "Conversation Branch DAG",
            FontSize = 14,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });
        rightSp.Children.Add(new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(10),
            Child = new TextBlock
            {
                Text = "● main (root · KV hash 8f3a1c)\n├── ○ fork-1 (shared 2,048 KV prefix)\n└── ★ active (" + _ctrl.ActiveBranch + ")",
                FontFamily = UiHelpers.MonoFont,
                FontSize = 12,
                Foreground = _theme.Brush("SonicAccentBrush")
            }
        });

        rightSp.Children.Add(new TextBlock
        {
            Text = "Compaction Preview",
            FontSize = 14,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });
        _compactionPreview = new TextBlock
        {
            Text = "Click 'Auto-Compact Unpinned' to summarize older unpinned messages while preserving pinned turns and KV prefix blocks.",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        };
        rightSp.Children.Add(_compactionPreview);

        Border rightCard = UiHelpers.MakeCard(_theme, rightSp, elevated: true, padding: 14);
        Grid.SetColumn(rightCard, 1);
        split.Children.Add(rightCard);

        Grid.SetRow(split, 2);
        root.Children.Add(split);

        Content = root;
        Loaded += (_, _) => Rebuild();
    }

    private void Rebuild()
    {
        IReadOnlyList<ContextBucketSnapshot> buckets = _ctrl.ComputeContextBuckets();
        int total = buckets.Sum(b => b.Tokens);
        const int budgetMax = 8192;

        _summaryText.Text = $"Active Context: {total:N0} / {budgetMax:N0} tokens ({(double)total / budgetMax * 100.0:0.1}%) · 8 Buckets";
        _stackedBar.Children.Clear();
        _stackedBar.ColumnDefinitions.Clear();
        _legendPanel.Children.Clear();

        for (int i = 0; i < buckets.Count; i++)
        {
            ContextBucketSnapshot b = buckets[i];
            _stackedBar.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(Math.Max(1, b.Tokens), GridUnitType.Star) });
            SolidColorBrush brush = new(ThemeManager.ParseHex(b.HexColor));
            Border seg = new()
            {
                Background = brush,
                Margin = new Thickness(i > 0 ? 1 : 0, 0, 0, 0)
            };
            ToolTipService.SetToolTip(seg, $"{b.Label}: {b.Tokens:N0} tok");
            Grid.SetColumn(seg, i);
            _stackedBar.Children.Add(seg);

            StackPanel leg = new() { Orientation = Orientation.Horizontal, Spacing = 4 };
            leg.Children.Add(new Border { Width = 10, Height = 10, CornerRadius = new CornerRadius(5), Background = brush });
            leg.Children.Add(new TextBlock
            {
                Text = $"{b.Label} ({b.Tokens:N0})",
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
            _legendPanel.Children.Add(leg);
        }

        _messagesList.Items.Clear();
        for (int i = 0; i < _ctrl.ChatMessages.Count; i++)
        {
            int idx = i;
            ChatMessageItem msg = _ctrl.ChatMessages[idx];
            Grid row = new() { ColumnSpacing = 8, Padding = new Thickness(4) };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel info = new() { Spacing = 2 };
            string snippet = msg.Content.Replace('\n', ' ');
            if (snippet.Length > 100) snippet = snippet[..100] + "...";
            info.Children.Add(new TextBlock
            {
                Text = $"[{msg.Role}] {snippet}",
                FontSize = 12.5,
                Foreground = _theme.Brush(msg.IsPruned ? "SonicTextMutedBrush" : "SonicTextBrush"),
                TextTrimming = TextTrimming.CharacterEllipsis
            });
            info.Children.Add(new TextBlock
            {
                Text = $"{msg.TokenCount} tokens · branch {msg.BranchId}" + (msg.IsPruned ? " · PRUNED" : ""),
                FontSize = 11,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
            row.Children.Add(info);

            StackPanel toggles = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            toggles.Children.Add(UiHelpers.MakePillButton(_theme, msg.IsPinned ? "Pinned" : "Pin", msg.IsPinned, (_, _) =>
            {
                _ctrl.ChatMessages[idx] = _ctrl.ChatMessages[idx] with { IsPinned = !_ctrl.ChatMessages[idx].IsPinned };
                Rebuild();
            }));
            toggles.Children.Add(UiHelpers.MakePillButton(_theme, msg.IsPruned ? "Restore" : "Prune", msg.IsPruned, (_, _) =>
            {
                _ctrl.ChatMessages[idx] = _ctrl.ChatMessages[idx] with { IsPruned = !_ctrl.ChatMessages[idx].IsPruned };
                Rebuild();
            }));
            Grid.SetColumn(toggles, 1);
            row.Children.Add(toggles);

            _messagesList.Items.Add(row);
        }
    }

    private void RunCompaction()
    {
        int prunedCount = 0;
        int reclaimed = 0;
        for (int i = 0; i < _ctrl.ChatMessages.Count - 1; i++)
        {
            ChatMessageItem m = _ctrl.ChatMessages[i];
            if (!m.IsPinned && !m.IsPruned)
            {
                _ctrl.ChatMessages[i] = m with { IsPruned = true };
                prunedCount++;
                reclaimed += m.TokenCount;
            }
        }
        _compactionPreview.Text = prunedCount > 0
            ? $"Compacted {prunedCount} unpinned turn(s), reclaiming {reclaimed:N0} tokens while preserving pinned context and KV prefix cache."
            : "All older turns are either already pinned or pruned — context budget is already optimal.";
        _ctrl.NotifyStatus(_compactionPreview.Text);
        Rebuild();
    }
}
