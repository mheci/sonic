using System.Globalization;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Settings Hub: searchable preferences, Inbox auto-settle days, Theme switcher
/// (Sonic Dark Charcoal+Cyan, Sonic Light, High Contrast, Colorblind-safe),
/// Language &amp; Arabic RTL switcher (en-US / ar-SA with live FlowDirection.RightToLeft),
/// Keyboard Shortcut Map, and Cold-Start timing readout.
/// </summary>
public sealed class SettingsView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly Action<ThemeSheet> _applyTheme;

    private readonly TextBox _searchBox;
    private readonly StackPanel _sectionsPanel;
    private readonly List<(string SearchTags, UIElement Card)> _searchableCards = [];
    private readonly TextBlock _coldStartText;
    private readonly TextBlock _directionStatusText;

    public SettingsView(StudioController ctrl, ThemeManager theme, Action<ThemeSheet> applyTheme)
    {
        _ctrl = ctrl;
        _theme = theme;
        _applyTheme = applyTheme;

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header + Search
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Scrollable settings

        Grid hdr = new() { ColumnSpacing = 12 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(280) });

        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            _ctrl.Localization.Get("SettingsTitle"),
            "Searchable preferences · Sonic brand themes · English & Arabic RTL · Inbox auto-settle · shortcuts & cold-start telemetry"));

        _searchBox = new TextBox
        {
            PlaceholderText = "Search settings (theme, rtl, arabic, inbox, shortcuts...)",
            VerticalAlignment = VerticalAlignment.Center
        };
        _searchBox.TextChanged += (_, _) => ApplySearchFilter();
        Grid.SetColumn(_searchBox, 1);
        hdr.Children.Add(_searchBox);
        root.Children.Add(hdr);

        _sectionsPanel = new StackPanel { Spacing = 12, Padding = new Thickness(0, 0, 6, 16) };

        // 1. Language & RTL Switcher
        _directionStatusText = new TextBlock
        {
            FontSize = 12,
            Foreground = _theme.Brush("SonicAccentBrush")
        };
        AddSearchableCard("language arabic english rtl flowdirection locale ar-sa en-us", BuildLanguageCard());

        // 2. Theme & Accessibility Switcher
        AddSearchableCard("theme dark light high contrast colorblind okabe ito cyan charcoal palette", BuildThemeCard());

        // 3. Inbox Auto-Settle & Harness Preferences
        AddSearchableCard("inbox auto settle days inactivity speed mode snooze", BuildInboxPreferencesCard());

        // 4. Cold-Start Timing & URI Protocol
        _coldStartText = new TextBlock
        {
            FontSize = 20,
            FontWeight = FontWeights.Bold,
            Foreground = _theme.Brush("SonicSuccessBrush")
        };
        AddSearchableCard("cold start performance startup ms uri protocol sonic:// timing", BuildColdStartCard());

        // 5. Keyboard Shortcut Map
        AddSearchableCard("keyboard shortcuts hotkeys ctrl+k j k n s u palette", BuildShortcutMapCard());

        ScrollViewer scroller = new()
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Content = _sectionsPanel
        };
        Grid.SetRow(scroller, 1);
        root.Children.Add(scroller);

        Content = root;
        RefreshDynamicReadouts();
    }

    public void RefreshDynamicReadouts()
    {
        long ms = _ctrl.ColdStartMs;
        string targetBadge = ms < 1000 ? "PASS (< 1000ms target)" : "OVER 1000ms";
        _coldStartText.Text = string.Create(CultureInfo.InvariantCulture, $"{ms} ms · {targetBadge}");
        _coldStartText.Foreground = _theme.Brush(ms < 1000 ? "SonicSuccessBrush" : "SonicWarningBrush");

        _directionStatusText.Text = _ctrl.Localization.IsRtl
            ? "Active: العربية (ar-SA) · FlowDirection.RightToLeft"
            : "Active: English (en-US) · FlowDirection.LeftToRight";
    }

    private void AddSearchableCard(string tags, UIElement card)
    {
        _searchableCards.Add((tags, card));
        _sectionsPanel.Children.Add(card);
    }

    private void ApplySearchFilter()
    {
        string q = _searchBox.Text.Trim();
        foreach ((string tags, UIElement card) in _searchableCards)
        {
            bool match = string.IsNullOrEmpty(q) || tags.Contains(q, StringComparison.OrdinalIgnoreCase);
            card.Visibility = match ? Visibility.Visible : Visibility.Collapsed;
        }
    }

    private Border BuildLanguageCard()
    {
        StackPanel sp = new() { Spacing = 8 };
        sp.Children.Add(new TextBlock
        {
            Text = _ctrl.Localization.Get("SettingsLanguage"),
            FontSize = 15,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });
        sp.Children.Add(new TextBlock
        {
            Text = "Switches localized labels (Strings/en-US & Strings/ar-SA) and flips MainWindow FlowDirection live.",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        });

        StackPanel btns = new() { Orientation = Orientation.Horizontal, Spacing = 8 };
        btns.Children.Add(UiHelpers.MakePrimaryButton(_theme, "English (en-US · LTR)", (_, _) =>
        {
            _ctrl.Localization.SetCulture(LocalizationService.EnglishCulture);
            RefreshDynamicReadouts();
            _ctrl.NotifyStatus("Switched language -> English (en-US · LTR)");
        }));
        btns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "العربية (ar-SA · RTL)", (_, _) =>
        {
            _ctrl.Localization.SetCulture(LocalizationService.ArabicCulture);
            RefreshDynamicReadouts();
            _ctrl.NotifyStatus("Switched language -> العربية (ar-SA · RTL)");
        }));
        sp.Children.Add(btns);
        sp.Children.Add(_directionStatusText);

        return UiHelpers.MakeCard(_theme, sp, elevated: true, padding: 14);
    }

    private Border BuildThemeCard()
    {
        StackPanel sp = new() { Spacing = 8 };
        sp.Children.Add(new TextBlock
        {
            Text = _ctrl.Localization.Get("SettingsTheme"),
            FontSize = 15,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });
        sp.Children.Add(new TextBlock
        {
            Text = "Live hot-swappable Sonic palettes: Charcoal + Electric Cyan (#0B0F17 / #0A1628 / #00D4FF), Light, High Contrast, and Colorblind-Safe (Okabe-Ito).",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        });

        StackPanel row = new() { Orientation = Orientation.Horizontal, Spacing = 8 };
        string[] featured = ["sonic-dark", "sonic-light", "sonic-high-contrast", "sonic-colorblind"];
        foreach (string id in featured)
        {
            ThemeSheet? sheet = _ctrl.Extensions.Themes.FirstOrDefault(t => t.Id.Equals(id, StringComparison.OrdinalIgnoreCase));
            if (sheet is null) continue;
            ThemeSheet captured = sheet;
            row.Children.Add(UiHelpers.MakeSecondaryButton(_theme, captured.Name, (_, _) =>
            {
                if (_ctrl.Extensions.SwitchTheme(captured.Id))
                {
                    _applyTheme(captured);
                    _ctrl.NotifyExtensionsChanged();
                    _ctrl.NotifyStatus($"Theme switched -> {captured.Name}");
                }
            }));
        }
        sp.Children.Add(row);

        return UiHelpers.MakeCard(_theme, sp, elevated: true, padding: 14);
    }

    private Border BuildInboxPreferencesCard()
    {
        StackPanel sp = new() { Spacing = 8 };
        sp.Children.Add(new TextBlock
        {
            Text = _ctrl.Localization.Get("SettingsAutoSettle"),
            FontSize = 15,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });
        sp.Children.Add(new TextBlock
        {
            Text = "Idle threads automatically settle after this many inactive days (and immediately when their linked PR merges/closes). Any new activity instantly unsettles them.",
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        });

        StackPanel row = new() { Orientation = Orientation.Horizontal, Spacing = 12, VerticalAlignment = VerticalAlignment.Center };
        NumberBox daysBox = new()
        {
            Value = _ctrl.Inbox.AutoSettleInactivityDays,
            Minimum = 1,
            Maximum = 90,
            SpinButtonPlacementMode = NumberBoxSpinButtonPlacementMode.Inline,
            Width = 140
        };
        daysBox.ValueChanged += (_, args) =>
        {
            if (!double.IsNaN(args.NewValue))
            {
                _ctrl.Inbox.AutoSettleInactivityDays = (int)Math.Round(args.NewValue);
                _ctrl.NotifyStatus($"Inbox auto-settle threshold -> {_ctrl.Inbox.AutoSettleInactivityDays} days");
            }
        };
        row.Children.Add(daysBox);

        ToggleSwitch speedToggle = new()
        {
            OffContent = "Standard Inference Mode",
            OnContent = "Sonic Speed Mode (MTP + CUDA Graphs)",
            IsOn = _ctrl.SonicSpeedMode
        };
        speedToggle.Toggled += (_, _) =>
        {
            _ctrl.SonicSpeedMode = speedToggle.IsOn;
            _ctrl.NotifyStatus($"Sonic Speed Mode -> {(speedToggle.IsOn ? "ON" : "OFF")}");
        };
        row.Children.Add(speedToggle);
        sp.Children.Add(row);

        return UiHelpers.MakeCard(_theme, sp, elevated: true, padding: 14);
    }

    private Border BuildColdStartCard()
    {
        StackPanel sp = new() { Spacing = 6 };
        sp.Children.Add(new TextBlock
        {
            Text = _ctrl.Localization.Get("SettingsColdStart"),
            FontSize = 15,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });
        sp.Children.Add(_coldStartText);
        sp.Children.Add(new TextBlock
        {
            Text = "Supported URI protocol activation: sonic://inbox · sonic://thread/<id> · sonic://swarm · sonic://diagnostics · sonic://skills · sonic://sandbox · sonic://terminal · sonic://settings?lang=ar-SA",
            FontFamily = UiHelpers.MonoFont,
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        });
        return UiHelpers.MakeCard(_theme, sp, elevated: true, padding: 14);
    }

    private Border BuildShortcutMapCard()
    {
        StackPanel sp = new() { Spacing = 8 };
        sp.Children.Add(new TextBlock
        {
            Text = "Keyboard Shortcut Map",
            FontSize = 15,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });

        (string Key, string Desc)[] shortcuts =
        [
            ("Ctrl+K", "Open unified fuzzy Command Palette & Thread Search"),
            ("J / K", "Move down / up through Inbox active threads"),
            ("Enter", "Open highlighted thread in Thread Detail Timeline"),
            ("/", "Focus Inbox filter search box"),
            ("N", "Create a new harness thread"),
            ("S", "Settle highlighted Inbox thread"),
            ("U", "Toggle Unread / Read on highlighted thread")
        ];

        Grid tbl = new() { RowSpacing = 6, ColumnSpacing = 16 };
        tbl.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(110) });
        tbl.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        for (int i = 0; i < shortcuts.Length; i++)
        {
            tbl.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            Border badge = UiHelpers.MakeBadge(_theme, shortcuts[i].Key, "accent");
            badge.HorizontalAlignment = HorizontalAlignment.Left;
            Grid.SetRow(badge, i);
            tbl.Children.Add(badge);

            TextBlock desc = new()
            {
                Text = shortcuts[i].Desc,
                FontSize = 12.5,
                Foreground = _theme.Brush("SonicTextBrush"),
                VerticalAlignment = VerticalAlignment.Center
            };
            Grid.SetRow(desc, i);
            Grid.SetColumn(desc, 1);
            tbl.Children.Add(desc);
        }

        sp.Children.Add(tbl);
        return UiHelpers.MakeCard(_theme, sp, elevated: true, padding: 14);
    }
}
