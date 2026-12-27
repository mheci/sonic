using System.Globalization;
using System.Text;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Upgraded Skills Manager:
/// - skills.sh search &amp; browse with Pre-install Trust Panel (install count, publisher reputation, stars, audit status)
///   and full SKILL.md + script preview before install
/// - skills-lock.json integrity viewer
/// - Multi-agent interop toggles (.sonic, .agents, .claude, .cursor, .github, .gemini)
/// - Local presets/skills/ and ~/.sonic/skills/ editor + session distillation.
/// </summary>
public sealed class SkillsView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;

    private readonly StackPanel _modeBar;
    private readonly Grid _localPane;
    private readonly Grid _registryPane;
    private readonly Grid _interopPane;

    // Local skills controls
    private readonly ListView _skillsList;
    private readonly TextBox _editorBox;
    private readonly TextBlock _selectedPathText;
    private readonly TextBox _distillNameBox;
    private List<SkillDocument> _skills = [];
    private int _selectedIndex = -1;

    // skills.sh registry controls
    private readonly TextBox _registrySearchBox;
    private readonly StackPanel _registryListPanel;
    private readonly StackPanel _trustPreviewPanel;
    private RegistrySkillItem? _selectedRegistryItem;

    // Interop & lockfile controls
    private readonly StackPanel _interopTogglesPanel;
    private readonly TextBlock _lockfilePreviewText;

    private string _activeTab = "registry";

    public SkillsView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Mode tabs
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Active pane

        // Header + Distill
        Grid hdr = new() { ColumnSpacing = 8 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            _ctrl.Localization.Get("SkillsTitle"),
            "skills.sh registry with Pre-install Trust Panel & script preview · skills-lock.json · 6-agent interop · local SKILL.md editor"));

        StackPanel distillBar = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        _distillNameBox = new TextBox { PlaceholderText = "new-skill-slug", Width = 154 };
        distillBar.Children.Add(_distillNameBox);
        distillBar.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Distill Session", (_, _) => DistillNow()));
        distillBar.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Rescan", (_, _) => ReloadSkills()));
        Grid.SetColumn(distillBar, 1);
        hdr.Children.Add(distillBar);
        root.Children.Add(hdr);

        // Mode switcher tabs
        _modeBar = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        Grid.SetRow(_modeBar, 1);
        root.Children.Add(_modeBar);

        // Pane host
        Grid paneHost = new();
        Grid.SetRow(paneHost, 2);

        // 1. skills.sh Registry Pane
        _registryPane = new Grid { ColumnSpacing = 12 };
        _registryPane.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(390) });
        _registryPane.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        Grid regLeft = new() { RowSpacing = 8 };
        regLeft.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        regLeft.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        _registrySearchBox = new TextBox { PlaceholderText = "Search skills.sh (cuda, winui, sandbox, rust)..." };
        _registrySearchBox.TextChanged += (_, _) => RenderRegistryList();
        regLeft.Children.Add(_registrySearchBox);

        _registryListPanel = new StackPanel { Spacing = 8 };
        ScrollViewer regListScroll = new() { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = _registryListPanel };
        Grid.SetRow(regListScroll, 1);
        regLeft.Children.Add(regListScroll);
        _registryPane.Children.Add(UiHelpers.MakeCard(_theme, regLeft, elevated: false, padding: 10));

        _trustPreviewPanel = new StackPanel { Spacing = 10 };
        Border trustCard = UiHelpers.MakeCard(_theme, new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = _trustPreviewPanel }, elevated: true, padding: 14);
        Grid.SetColumn(trustCard, 1);
        _registryPane.Children.Add(trustCard);
        paneHost.Children.Add(_registryPane);

        // 2. Local SKILL.md Editor Pane
        _localPane = new Grid { ColumnSpacing = 12, Visibility = Visibility.Collapsed };
        _localPane.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(360) });
        _localPane.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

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
        _localPane.Children.Add(UiHelpers.MakeCard(_theme, _skillsList, elevated: false, padding: 8));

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
        Border rightLocalCard = UiHelpers.MakeCard(_theme, editorCol, elevated: true, padding: 12);
        Grid.SetColumn(rightLocalCard, 1);
        _localPane.Children.Add(rightLocalCard);
        paneHost.Children.Add(_localPane);

        // 3. Multi-Agent Interop & skills-lock.json Pane
        _interopPane = new Grid { ColumnSpacing = 12, Visibility = Visibility.Collapsed };
        _interopPane.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(380) });
        _interopPane.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        StackPanel interopLeft = new() { Spacing = 10 };
        interopLeft.Children.Add(new TextBlock
        {
            Text = "MULTI-AGENT INTEROP ROOTS",
            FontSize = 12,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicAccentBrush")
        });
        interopLeft.Children.Add(new TextBlock
        {
            Text = "Toggle which agent directories stay synchronized with installed skills and skills-lock.json.",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        });
        _interopTogglesPanel = new StackPanel { Spacing = 8 };
        interopLeft.Children.Add(_interopTogglesPanel);
        _interopPane.Children.Add(UiHelpers.MakeCard(_theme, interopLeft, elevated: true, padding: 14));

        StackPanel lockRight = new() { Spacing = 8 };
        lockRight.Children.Add(new TextBlock
        {
            Text = "skills-lock.json STATUS & DIGESTS",
            FontSize = 12,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicSuccessBrush")
        });
        _lockfilePreviewText = new TextBlock
        {
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        };
        lockRight.Children.Add(new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = _lockfilePreviewText });
        Border lockCard = UiHelpers.MakeCard(_theme, lockRight, elevated: true, padding: 14);
        Grid.SetColumn(lockCard, 1);
        _interopPane.Children.Add(lockCard);
        paneHost.Children.Add(_interopPane);

        root.Children.Add(paneHost);
        Content = root;

        _selectedRegistryItem = _ctrl.SkillsRegistry.Catalog.FirstOrDefault();
        SwitchTab("registry");
        ReloadSkills();
        RenderRegistryList();
        RenderInteropPane();
    }

    private void SwitchTab(string tab)
    {
        _activeTab = tab;
        _registryPane.Visibility = tab == "registry" ? Visibility.Visible : Visibility.Collapsed;
        _localPane.Visibility = tab == "local" ? Visibility.Visible : Visibility.Collapsed;
        _interopPane.Visibility = tab == "interop" ? Visibility.Visible : Visibility.Collapsed;

        _modeBar.Children.Clear();
        _modeBar.Children.Add(UiHelpers.MakePillButton(_theme, "skills.sh Registry & Trust Preview", _activeTab == "registry", (_, _) => SwitchTab("registry")));
        _modeBar.Children.Add(UiHelpers.MakePillButton(_theme, $"Local SKILL.md ({_skills.Count})", _activeTab == "local", (_, _) => SwitchTab("local")));
        _modeBar.Children.Add(UiHelpers.MakePillButton(_theme, "skills-lock.json & Interop (.sonic/.agents/.claude/.cursor/.github/.gemini)", _activeTab == "interop", (_, _) =>
        {
            RenderInteropPane();
            SwitchTab("interop");
        }));
    }

    private void RenderRegistryList()
    {
        _registryListPanel.Children.Clear();
        IReadOnlyList<RegistrySkillItem> items = _ctrl.SkillsRegistry.SearchRegistry(_registrySearchBox.Text);
        foreach (RegistrySkillItem item in items)
        {
            RegistrySkillItem captured = item;
            StackPanel cardStack = new() { Spacing = 5 };
            StackPanel top = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            top.Children.Add(new TextBlock
            {
                Text = item.Name,
                FontSize = 13.5,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicTextBrush")
            });
            top.Children.Add(UiHelpers.MakeBadge(_theme, item.AuditStatus, item.AuditStatus == "Passed" ? "success" : "accent"));
            if (item.IsInstalled)
            {
                top.Children.Add(UiHelpers.MakeBadge(_theme, "Installed", "accent_secondary"));
            }
            cardStack.Children.Add(top);

            cardStack.Children.Add(new TextBlock
            {
                Text = string.Create(CultureInfo.InvariantCulture, $"{item.Slug} · ★ {item.Stars:N0} · {item.InstallCount:N0} installs · {item.PublisherReputation}"),
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
            cardStack.Children.Add(new TextBlock
            {
                Text = item.Description,
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextWrapping = TextWrapping.Wrap,
                MaxLines = 2
            });

            Button selectBtn = UiHelpers.MakeSecondaryButton(_theme, "Inspect Trust & Preview", (_, _) =>
            {
                _selectedRegistryItem = captured;
                RenderTrustPreview();
            });
            cardStack.Children.Add(selectBtn);

            _registryListPanel.Children.Add(UiHelpers.MakeCard(_theme, cardStack, elevated: true, padding: 10));
        }

        if (_selectedRegistryItem is null && items.Count > 0)
        {
            _selectedRegistryItem = items[0];
        }
        RenderTrustPreview();
    }

    private void RenderTrustPreview()
    {
        _trustPreviewPanel.Children.Clear();
        if (_selectedRegistryItem is null) return;
        RegistrySkillItem s = _selectedRegistryItem;

        Grid hdr = new();
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        StackPanel titleStack = new() { Spacing = 2 };
        titleStack.Children.Add(new TextBlock
        {
            Text = $"{s.Name} (v{s.Version})",
            FontSize = 17,
            FontWeight = FontWeights.Bold,
            Foreground = _theme.Brush("SonicTextBrush")
        });
        titleStack.Children.Add(new TextBlock
        {
            Text = $"skills.sh/{s.Slug} · Publisher: {s.Publisher} · License: {s.License}",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        });
        hdr.Children.Add(titleStack);

        Button installBtn = UiHelpers.MakePrimaryButton(_theme, s.IsInstalled ? "Reinstall Verified" : "Install Skill", (_, _) =>
        {
            SkillDocument? doc = _ctrl.SkillsRegistry.InstallFromRegistry(s.Slug, _ctrl.Workspace.SonicHome);
            if (doc is not null)
            {
                _selectedRegistryItem = _ctrl.SkillsRegistry.Catalog.FirstOrDefault(x => x.Slug == s.Slug);
                ReloadSkills();
                RenderRegistryList();
                RenderInteropPane();
                _ctrl.NotifyStatus($"Installed '{doc.Name}' and updated skills-lock.json");
            }
        });
        Grid.SetColumn(installBtn, 1);
        hdr.Children.Add(installBtn);
        _trustPreviewPanel.Children.Add(hdr);

        // Pre-install Trust Panel
        StackPanel trustRow = new() { Orientation = Orientation.Horizontal, Spacing = 8 };
        trustRow.Children.Add(UiHelpers.MakeBadge(_theme, $"Publisher: {s.PublisherReputation}", "success"));
        trustRow.Children.Add(UiHelpers.MakeBadge(_theme, $"Audit: {s.AuditStatus}", s.AuditStatus == "Passed" ? "success" : "warning"));
        trustRow.Children.Add(UiHelpers.MakeBadge(_theme, string.Create(CultureInfo.InvariantCulture, $"Installs: {s.InstallCount:N0}"), "accent"));
        trustRow.Children.Add(UiHelpers.MakeBadge(_theme, string.Create(CultureInfo.InvariantCulture, $"Stars: {s.Stars:N0}"), "warning"));
        _trustPreviewPanel.Children.Add(trustRow);

        _trustPreviewPanel.Children.Add(new TextBlock
        {
            Text = $"SHA-256: {s.Sha256}",
            FontFamily = UiHelpers.MonoFont,
            FontSize = 11,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            IsTextSelectionEnabled = true
        });

        _trustPreviewPanel.Children.Add(new TextBlock
        {
            Text = "PRE-INSTALL SKILL.MD PREVIEW",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicAccentBrush")
        });
        _trustPreviewPanel.Children.Add(new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(10),
            Child = new TextBlock
            {
                Text = s.SkillMarkdownPreview,
                FontFamily = UiHelpers.MonoFont,
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextWrapping = TextWrapping.Wrap,
                IsTextSelectionEnabled = true
            }
        });

        _trustPreviewPanel.Children.Add(new TextBlock
        {
            Text = "PRE-INSTALL SCRIPT AUDIT PREVIEW",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicWarningBrush")
        });
        _trustPreviewPanel.Children.Add(new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(10),
            Child = new TextBlock
            {
                Text = s.ScriptPreview,
                FontFamily = UiHelpers.MonoFont,
                FontSize = 12,
                Foreground = _theme.Brush("SonicAccentBrush"),
                TextWrapping = TextWrapping.Wrap,
                IsTextSelectionEnabled = true
            }
        });
    }

    private void RenderInteropPane()
    {
        _interopTogglesPanel.Children.Clear();
        foreach (AgentInteropTarget target in _ctrl.SkillsRegistry.InteropTargets)
        {
            string key = target.Key;
            ToggleSwitch ts = new()
            {
                Header = target.DisplayName,
                OnContent = $"Syncing {target.FolderName}",
                OffContent = "Disabled",
                IsOn = target.Enabled
            };
            ts.Toggled += (_, _) =>
            {
                _ctrl.SkillsRegistry.ToggleInteropTarget(key, ts.IsOn);
                _lockfilePreviewText.Text = _ctrl.SkillsRegistry.FormatLockfileJson();
                _ctrl.NotifyStatus($"Interop target {target.FolderName} -> {(ts.IsOn ? "ON" : "OFF")}");
            };
            _interopTogglesPanel.Children.Add(ts);
        }
        _lockfilePreviewText.Text = _ctrl.SkillsRegistry.FormatLockfileJson();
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
        SwitchTab("local");
        _ctrl.NotifyStatus($"Distilled new SKILL.md: {created.Name}");
    }
}
