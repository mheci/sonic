using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Hermes Layered Memory: live MEMORY.md &amp; USER.md editors + hybrid recall search + add/pin/delete entries.
/// </summary>
public sealed class MemoryView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly TextBox _memoryMdBox;
    private readonly TextBox _userMdBox;
    private readonly TextBox _searchBox;
    private readonly TextBox _newTitleBox;
    private readonly TextBox _newContentBox;
    private readonly ListView _entriesList;

    private MemoryFilesBundle _files;
    private List<MemoryEntry> _entries;

    public MemoryView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;
        _files = _ctrl.Workspace.LoadMemoryFiles();
        _entries = _ctrl.Workspace.LoadMemoryEntries();

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        // Header
        Grid hdr = new() { ColumnSpacing = 8 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "Hermes Layered Memory",
            "Live MEMORY.md & USER.md markdown editors paired with hybrid semantic/FTS recall memory cards"));

        Button saveFilesBtn = UiHelpers.MakePrimaryButton(_theme, "Save MEMORY.md & USER.md", (_, _) => SaveMarkdownFiles());
        Grid.SetColumn(saveFilesBtn, 1);
        hdr.Children.Add(saveFilesBtn);
        root.Children.Add(hdr);

        // Two-column split: Left Markdown editors, Right Hybrid Recall + Entries
        Grid split = new() { ColumnSpacing = 12 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.1, GridUnitType.Star) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        Grid editorsGrid = new() { RowSpacing = 10 };
        editorsGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        editorsGrid.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        _memoryMdBox = new TextBox
        {
            Header = $"MEMORY.md ({_files.MemoryMdPath})",
            Text = _files.MemoryMdContent,
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12
        };
        _userMdBox = new TextBox
        {
            Header = $"USER.md ({_files.UserMdPath})",
            Text = _files.UserMdContent,
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12
        };

        editorsGrid.Children.Add(UiHelpers.MakeCard(_theme, _memoryMdBox, elevated: false, padding: 10));
        Border userCard = UiHelpers.MakeCard(_theme, _userMdBox, elevated: false, padding: 10);
        Grid.SetRow(userCard, 1);
        editorsGrid.Children.Add(userCard);
        split.Children.Add(editorsGrid);

        // Right column: Hybrid Search + Entries List + Add New Entry
        Grid recallCol = new() { RowSpacing = 8 };
        recallCol.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        recallCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        recallCol.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        _searchBox = new TextBox { PlaceholderText = "Hybrid recall search across memory entries..." };
        _searchBox.TextChanged += (_, _) => RebuildEntriesList();
        recallCol.Children.Add(_searchBox);

        _entriesList = new ListView { SelectionMode = ListViewSelectionMode.None };
        Grid.SetRow(_entriesList, 1);
        recallCol.Children.Add(_entriesList);

        StackPanel addEntry = new() { Spacing = 6 };
        _newTitleBox = new TextBox { PlaceholderText = "New memory title..." };
        _newContentBox = new TextBox { PlaceholderText = "Fact, preference, or architectural invariant...", AcceptsReturn = true, TextWrapping = TextWrapping.Wrap, MaxHeight = 72 };
        addEntry.Children.Add(_newTitleBox);
        addEntry.Children.Add(_newContentBox);
        addEntry.Children.Add(UiHelpers.MakePrimaryButton(_theme, "+ Add Pinned Memory", (_, _) => AddEntry()));
        Grid.SetRow(addEntry, 2);
        recallCol.Children.Add(addEntry);

        Border rightCard = UiHelpers.MakeCard(_theme, recallCol, elevated: true, padding: 12);
        Grid.SetColumn(rightCard, 1);
        split.Children.Add(rightCard);

        Grid.SetRow(split, 1);
        root.Children.Add(split);

        Content = root;
        RebuildEntriesList();
    }

    private void RebuildEntriesList()
    {
        _entriesList.Items.Clear();
        IReadOnlyList<MemoryEntry> filtered = WorkspaceDataService.HybridRecallSearch(_entries, _searchBox.Text);

        foreach (MemoryEntry entry in filtered)
        {
            StackPanel sp = new() { Spacing = 4, Padding = new Thickness(4) };
            Grid hdr = new();
            hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            hdr.Children.Add(new TextBlock
            {
                Text = entry.Title,
                FontWeight = FontWeights.SemiBold,
                FontSize = 13,
                Foreground = _theme.Brush("SonicTextBrush")
            });

            StackPanel right = new() { Orientation = Orientation.Horizontal, Spacing = 4 };
            right.Children.Add(UiHelpers.MakeBadge(_theme, $"score {entry.RelevanceScore:0.00}", "accent"));
            right.Children.Add(UiHelpers.MakePillButton(_theme, entry.IsPinned ? "Pinned" : "Pin", entry.IsPinned, (_, _) =>
            {
                int idx = _entries.FindIndex(x => x.Id == entry.Id);
                if (idx >= 0)
                {
                    _entries[idx] = _entries[idx] with { IsPinned = !_entries[idx].IsPinned };
                    _ctrl.Workspace.SaveMemoryEntries(_entries);
                    RebuildEntriesList();
                }
            }));
            right.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Del", (_, _) =>
            {
                _entries.RemoveAll(x => x.Id == entry.Id);
                _ctrl.Workspace.SaveMemoryEntries(_entries);
                RebuildEntriesList();
            }));
            Grid.SetColumn(right, 1);
            hdr.Children.Add(right);
            sp.Children.Add(hdr);

            sp.Children.Add(new TextBlock
            {
                Text = entry.Content,
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                TextWrapping = TextWrapping.Wrap
            });

            _entriesList.Items.Add(UiHelpers.MakeCard(_theme, sp, elevated: false, padding: 8));
        }
    }

    private void SaveMarkdownFiles()
    {
        _files = _files with
        {
            MemoryMdContent = _memoryMdBox.Text,
            UserMdContent = _userMdBox.Text
        };
        WorkspaceDataService.SaveMemoryFiles(_files);
        _ctrl.NotifyStatus("Saved MEMORY.md and USER.md to disk");
    }

    private void AddEntry()
    {
        if (string.IsNullOrWhiteSpace(_newTitleBox.Text) || string.IsNullOrWhiteSpace(_newContentBox.Text)) return;
        _entries.Insert(0, new MemoryEntry(
            "mem-" + Guid.NewGuid().ToString("N")[..6],
            _newTitleBox.Text.Trim(),
            _newContentBox.Text.Trim(),
            "user",
            true,
            1.0,
            DateTimeOffset.Now));
        _ctrl.Workspace.SaveMemoryEntries(_entries);
        _newTitleBox.Text = string.Empty;
        _newContentBox.Text = string.Empty;
        RebuildEntriesList();
        _ctrl.NotifyStatus("Added memory entry");
    }
}
