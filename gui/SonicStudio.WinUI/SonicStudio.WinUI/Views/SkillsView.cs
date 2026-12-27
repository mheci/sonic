using System.Text;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Skills Manager (SKILL.md): auto-discovers presets/skills/ and ~/.sonic/skills/,
/// toggle/pin per session, inline markdown editor, and one-click session distillation.
/// </summary>
public sealed class SkillsView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly ListView _skillsList;
    private readonly TextBox _editorBox;
    private readonly TextBlock _selectedPathText;
    private readonly TextBox _distillNameBox;

    private List<SkillDocument> _skills = [];
    private int _selectedIndex = -1;

    public SkillsView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        // Header + Distill
        Grid hdr = new() { ColumnSpacing = 8 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "Skills Manager (SKILL.md)",
            "Auto-discovers presets/skills/ and ~/.sonic/skills/ · progressive-disclosure token budgets · inline markdown editor"));

        StackPanel distillBar = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        _distillNameBox = new TextBox { PlaceholderText = "new-skill-slug", Width = 160 };
        distillBar.Children.Add(_distillNameBox);
        distillBar.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Distill Current Session", (_, _) => DistillNow()));
        distillBar.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Rescan", (_, _) => ReloadSkills()));
        Grid.SetColumn(distillBar, 1);
        hdr.Children.Add(distillBar);
        root.Children.Add(hdr);

        // Split: Left Skills List, Right Inline SKILL.md Editor
        Grid split = new() { ColumnSpacing = 12 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(360) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        _selectedPathText = new TextBlock { FontSize = 12, Foreground = _theme.Brush("SonicTextMutedBrush"), VerticalAlignment = VerticalAlignment.Center };
        _editorBox = new TextBox
        {
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12.5
        };

        _skillsList = new ListView { SelectionMode = ListViewSelectionMode.Single };
        _skillsList.SelectionChanged += (_, _) =>
        {
            if (_skillsList.SelectedIndex >= 0 && _skillsList.SelectedIndex < _skills.Count)
            {
                _selectedIndex = _skillsList.SelectedIndex;
                SkillDocument s = _skills[_selectedIndex];
                _selectedPathText.Text = $"{s.Name} ({s.SourceScope}) · ~{s.EstimatedTokens} tokens · {s.FilePath}";
                _editorBox.Text = s.MarkdownContent;
            }
        };
        split.Children.Add(UiHelpers.MakeCard(_theme, _skillsList, elevated: false, padding: 8));

        Grid editorCol = new() { RowSpacing = 8 };
        editorCol.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        editorCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        Grid edHdr = new();
        edHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        edHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        edHdr.Children.Add(_selectedPathText);
        Button saveBtn = UiHelpers.MakePrimaryButton(_theme, "Save SKILL.md", (_, _) => SaveSelectedSkill());
        Grid.SetColumn(saveBtn, 1);
        edHdr.Children.Add(saveBtn);
        editorCol.Children.Add(edHdr);

        Grid.SetRow(_editorBox, 1);
        editorCol.Children.Add(_editorBox);

        Border rightCard = UiHelpers.MakeCard(_theme, editorCol, elevated: true, padding: 12);
        Grid.SetColumn(rightCard, 1);
        split.Children.Add(rightCard);

        Grid.SetRow(split, 1);
        root.Children.Add(split);

        Content = root;
        ReloadSkills();
    }

    private void ReloadSkills()
    {
        _skills = _ctrl.Workspace.DiscoverSkills();
        RenderSkillsList();
        if (_skills.Count > 0)
        {
            _skillsList.SelectedIndex = 0;
        }
    }

    private void RenderSkillsList()
    {
        _skillsList.Items.Clear();
        for (int i = 0; i < _skills.Count; i++)
        {
            int idx = i;
            SkillDocument s = _skills[idx];
            StackPanel sp = new() { Spacing = 4, Padding = new Thickness(4) };

            Grid top = new();
            top.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            top.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            top.Children.Add(new TextBlock
            {
                Text = s.Name,
                FontWeight = FontWeights.SemiBold,
                FontSize = 13.5,
                Foreground = _theme.Brush("SonicTextBrush")
            });
            StackPanel badges = new() { Orientation = Orientation.Horizontal, Spacing = 4 };
            badges.Children.Add(UiHelpers.MakeBadge(_theme, $"~{s.EstimatedTokens} tok", "muted"));
            badges.Children.Add(UiHelpers.MakePillButton(_theme, s.IsPinned ? "Pinned" : "Pin", s.IsPinned, (_, _) =>
            {
                _skills[idx] = _skills[idx] with { IsPinned = !_skills[idx].IsPinned };
                RenderSkillsList();
            }));
            badges.Children.Add(UiHelpers.MakePillButton(_theme, s.IsEnabled ? "On" : "Off", s.IsEnabled, (_, _) =>
            {
                _skills[idx] = _skills[idx] with { IsEnabled = !_skills[idx].IsEnabled };
                RenderSkillsList();
            }));
            Grid.SetColumn(badges, 1);
            top.Children.Add(badges);
            sp.Children.Add(top);

            sp.Children.Add(new TextBlock
            {
                Text = s.Description,
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                TextWrapping = TextWrapping.Wrap,
                MaxLines = 2
            });
            _skillsList.Items.Add(sp);
        }
    }

    private void SaveSelectedSkill()
    {
        if (_selectedIndex < 0 || _selectedIndex >= _skills.Count) return;
        SkillDocument s = _skills[_selectedIndex];
        File.WriteAllText(s.FilePath, _editorBox.Text, Encoding.UTF8);
        _skills[_selectedIndex] = s with
        {
            MarkdownContent = _editorBox.Text,
            EstimatedTokens = Math.Max(32, _editorBox.Text.Length / 4)
        };
        _ctrl.NotifyStatus($"Saved {s.FilePath}");
    }

    private void DistillNow()
    {
        SkillDocument created = _ctrl.Workspace.DistillSessionToSkill(_distillNameBox.Text, _ctrl.ChatMessages);
        _distillNameBox.Text = string.Empty;
        ReloadSkills();
        _ctrl.NotifyStatus($"Distilled new SKILL.md: {created.Name}");
    }
}
