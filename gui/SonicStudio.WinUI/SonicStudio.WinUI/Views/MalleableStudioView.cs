using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Rendering;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Malleable UI Studio, Themes &amp; Plugins:
/// live TOML theme hot-switcher, native WinUI 3 DslVisualBuilder panel gallery,
/// Rhai live scratchpad, WASM plugin capability cards, and live ui.* agent command console.
/// </summary>
public sealed class MalleableStudioView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly Action<ThemeSheet> _applyThemeToWindow;
    private readonly DslVisualBuilder _dslBuilder;

    private readonly StackPanel _themePills;
    private readonly StackPanel _pluginsPanel;
    private readonly StackPanel _renderedPanelsHost;
    private readonly TextBox _rhaiScratchpad;
    private readonly ComboBox _uiToolPicker;
    private readonly TextBox _uiArgsBox;
    private readonly TextBlock _consoleOutput;

    public MalleableStudioView(
        StudioController ctrl,
        ThemeManager theme,
        Action<ThemeSheet> applyThemeToWindow)
    {
        _ctrl = ctrl;
        _theme = theme;
        _applyThemeToWindow = applyThemeToWindow;
        _dslBuilder = new DslVisualBuilder(_theme, OnDslAction);

        ScrollViewer scroll = new();
        StackPanel root = new() { Spacing = 14, Padding = new Thickness(20, 14, 20, 20) };

        root.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "Malleable UI Studio, Themes & Plugins",
            "Live TOML ThemeSheet hot-switching · Native WinUI 3 DslVisualBuilder (all 16 UiNodeSpec kinds) · Rhai Scratchpad · WASM Plugins · ui.* Agent Console"));

        // 1. Live TOML Theme Hot-Switcher
        StackPanel themeCardSp = new() { Spacing = 8 };
        themeCardSp.Children.Add(new TextBlock { Text = "Live TOML ThemeSheet Hot-Switcher (Zero-Flicker In-Place Brush Mutation)", FontSize = 14, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") });
        _themePills = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        themeCardSp.Children.Add(_themePills);
        root.Children.Add(UiHelpers.MakeCard(_theme, themeCardSp, elevated: true, padding: 12));

        // 2. Two-Column Split: Left Plugins + Rhai Scratchpad + ui.* Console, Right Live Rendered WinUI 3 DSL Panels
        Grid split = new() { ColumnSpacing = 14 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.15, GridUnitType.Star) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        StackPanel leftCol = new() { Spacing = 12 };

        // Plugin Cards (Declarative JSON, Rhai, WASM with capability badges)
        _pluginsPanel = new StackPanel { Spacing = 8 };
        leftCol.Children.Add(UiHelpers.MakeCard(_theme, _pluginsPanel, elevated: false, padding: 12));

        // Live Rhai / JSON DSL Scratchpad
        StackPanel rhaiCard = new() { Spacing = 8 };
        rhaiCard.Children.Add(new TextBlock { Text = "Rhai / Declarative DSL Live Scratchpad", FontSize = 14, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") });
        _rhaiScratchpad = new TextBox
        {
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            FontFamily = UiHelpers.MonoFont,
            FontSize = 11.5,
            MinHeight = 110,
            Text = """
            {
              "kind": "card",
              "title": "Agent Live Spotlight ({{theme.name}})",
              "subtitle": "Native WinUI 3 DslVisualBuilder · {{telemetry.tier_mode}}",
              "elevated": true,
              "children": [
                { "kind": "row", "gap": "xs", "children": [
                  { "kind": "metric", "label": "Decode", "value": "{{telemetry.decode_tok_per_sec}}", "unit": "tok/s", "tone": "success" },
                  { "kind": "metric", "label": "VRAM", "value": "{{telemetry.vram_used_gb}}", "unit": "GiB", "tone": "accent" }
                ]},
                { "kind": "sparkline", "label": "RTX 4060 Throughput", "points": [56.8, 59.5, 118.1, 134.0, 141.6], "tone": "success" },
                { "kind": "button", "label": "Trigger Action", "action_id": "spotlight_ping", "variant": "primary" }
              ]
            }
            """
        };
        rhaiCard.Children.Add(_rhaiScratchpad);
        rhaiCard.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Evaluate & Mount Native WinUI Panel", (_, _) => RunScratchpad()));
        leftCol.Children.Add(UiHelpers.MakeCard(_theme, rhaiCard, elevated: false, padding: 12));

        // Live ui.* Agent Control Console
        StackPanel consoleCard = new() { Spacing = 8 };
        consoleCard.Children.Add(new TextBlock { Text = "Live ui.* Agent Control Console (All 11 First-Class Tools)", FontSize = 14, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") });

        Grid cmdRow = new() { ColumnSpacing = 8 };
        cmdRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(190) });
        cmdRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        cmdRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _uiToolPicker = new ComboBox { HorizontalAlignment = HorizontalAlignment.Stretch };
        string[] tools =
        [
            "ui.set_theme", "ui.create_theme", "ui.set_layout", "ui.navigate",
            "ui.register_panel", "ui.update_panel", "ui.remove_panel",
            "ui.inspect_tree", "ui.install_plugin", "ui.toggle_plugin", "ui.run_script"
        ];
        foreach (string t in tools) _uiToolPicker.Items.Add(t);
        _uiToolPicker.SelectedIndex = 0;

        _uiArgsBox = new TextBox
        {
            Text = "{\"theme_id\":\"phosphor-amber\"}",
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12
        };

        _uiToolPicker.SelectionChanged += (_, _) =>
        {
            string tool = _uiToolPicker.SelectedItem as string ?? "ui.set_theme";
            _uiArgsBox.Text = tool switch
            {
                "ui.set_theme" => "{\"theme_id\":\"phosphor-amber\"}",
                "ui.create_theme" => "{\"id\":\"emerald-studio\",\"name\":\"Emerald Studio\",\"palette\":{\"accent\":\"#10B981\"},\"activate\":true}",
                "ui.navigate" => "{\"route\":\"benchmarks\"}",
                "ui.set_layout" => "{\"inspector_visible\":true,\"density\":\"compact\"}",
                "ui.inspect_tree" => "{}",
                "ui.remove_panel" => "{\"panel_id\":\"rhai-scratchpad\"}",
                _ => "{}"
            };
        };

        Button execBtn = UiHelpers.MakePrimaryButton(_theme, "Execute", (_, _) => ExecuteUiTool());
        cmdRow.Children.Add(_uiToolPicker);
        Grid.SetColumn(_uiArgsBox, 1);
        cmdRow.Children.Add(_uiArgsBox);
        Grid.SetColumn(execBtn, 2);
        cmdRow.Children.Add(execBtn);
        consoleCard.Children.Add(cmdRow);

        _consoleOutput = new TextBlock
        {
            Text = "Ready to execute ui.* commands locally (and forward to sonic-agentd if online).",
            FontFamily = UiHelpers.MonoFont,
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        };
        consoleCard.Children.Add(new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(8),
            MaxHeight = 140,
            Child = new ScrollViewer { Content = _consoleOutput }
        });
        leftCol.Children.Add(UiHelpers.MakeCard(_theme, consoleCard, elevated: true, padding: 12));

        split.Children.Add(leftCol);

        // Right Column: Live Rendered WinUI 3 DSL Panels
        _renderedPanelsHost = new StackPanel { Spacing = 10 };
        Border rightCard = UiHelpers.MakeCard(_theme, _renderedPanelsHost, elevated: false, padding: 12);
        Grid.SetColumn(rightCard, 1);
        split.Children.Add(rightCard);

        root.Children.Add(split);
        scroll.Content = root;
        Content = scroll;

        RebuildAll();
        _ctrl.ExtensionsChanged += () => DispatcherQueue.TryEnqueue(RebuildAll);
    }

    private void RebuildAll()
    {
        // Theme Pills
        _themePills.Children.Clear();
        foreach (ThemeSheet sheet in _ctrl.Extensions.Themes)
        {
            bool active = sheet.Id.Equals(_ctrl.Extensions.ActiveTheme.Id, StringComparison.OrdinalIgnoreCase);
            _themePills.Children.Add(UiHelpers.MakePillButton(_theme, sheet.Name, active, (_, _) =>
            {
                if (_ctrl.Extensions.SwitchTheme(sheet.Id))
                {
                    _applyThemeToWindow(_ctrl.Extensions.ActiveTheme);
                    _ctrl.NotifyExtensionsChanged();
                    _ctrl.NotifyStatus($"Hot-switched theme -> {sheet.Name}");
                }
            }));
        }

        // Plugins List
        _pluginsPanel.Children.Clear();
        _pluginsPanel.Children.Add(new TextBlock
        {
            Text = $"Loaded Plugins & Capability Sandbox ({_ctrl.Extensions.Plugins.Count})",
            FontSize = 14,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });

        foreach (PluginSummary p in _ctrl.Extensions.Plugins)
        {
            Grid row = new() { ColumnSpacing = 8 };
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel info = new() { Spacing = 3 };
            StackPanel nameRow = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            nameRow.Children.Add(new TextBlock { Text = p.Name, FontWeight = FontWeights.SemiBold, FontSize = 13, Foreground = _theme.Brush("SonicTextBrush") });
            nameRow.Children.Add(UiHelpers.MakeBadge(_theme, p.Kind, p.Kind == "WASM" ? "warning" : "accent"));
            info.Children.Add(nameRow);

            StackPanel caps = new() { Orientation = Orientation.Horizontal, Spacing = 4 };
            foreach (string cap in p.Capabilities) caps.Children.Add(UiHelpers.MakeBadge(_theme, cap, "muted"));
            info.Children.Add(caps);
            row.Children.Add(info);

            Button toggle = UiHelpers.MakePillButton(_theme, p.Enabled ? "Enabled" : "Disabled", p.Enabled, (_, _) =>
            {
                _ctrl.Extensions.TogglePlugin(p.Id, !p.Enabled);
                _ctrl.NotifyExtensionsChanged();
            });
            Grid.SetColumn(toggle, 1);
            row.Children.Add(toggle);

            _pluginsPanel.Children.Add(new Border
            {
                Background = _theme.Brush("SonicCodeBgBrush"),
                BorderBrush = _theme.Brush("SonicBorderBrush"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(6),
                Padding = new Thickness(8),
                Child = row
            });
        }

        // Native WinUI 3 DSL Rendered Panels
        _renderedPanelsHost.Children.Clear();
        _renderedPanelsHost.Children.Add(new TextBlock
        {
            Text = "Live Native WinUI 3 DSL Panels (DslVisualBuilder.cs)",
            FontSize = 14,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });

        foreach (CustomPanelView panel in _ctrl.Extensions.GetResolvedPanels(_ctrl.Telemetry))
        {
            _renderedPanelsHost.Children.Add(_dslBuilder.BuildPanel(panel));
        }
    }

    private void OnDslAction(string panelId, string actionId, string? payload)
    {
        string msg = _ctrl.Extensions.DispatchPanelAction(panelId, actionId, payload);
        _consoleOutput.Text = msg;
        _ctrl.NotifyStatus(msg);
        _ctrl.NotifyExtensionsChanged();
    }

    private void RunScratchpad()
    {
        string jsonArgs = System.Text.Json.JsonSerializer.Serialize(new
        {
            script = _rhaiScratchpad.Text,
            panel_id = "rhai-scratchpad",
            panel_title = "Live Scratchpad Widget"
        });
        UiCommandResult res = _ctrl.Extensions.ExecuteUiCommand("ui.run_script", jsonArgs, _ctrl.Telemetry);
        _consoleOutput.Text = $"{res.Summary}\n{res.DataJson}";
        _ctrl.NotifyExtensionsChanged();
        _ctrl.NotifyStatus(res.Summary);
    }

    private void ExecuteUiTool()
    {
        string tool = _uiToolPicker.SelectedItem as string ?? "ui.inspect_tree";
        UiCommandResult res = _ctrl.Extensions.ExecuteUiCommand(tool, _uiArgsBox.Text, _ctrl.Telemetry);
        _consoleOutput.Text = $"[{tool}] {(res.Success ? "OK" : "ERR")}: {res.Summary}\n{res.DataJson}";

        if (res.ActivatedThemeId is not null)
        {
            _applyThemeToWindow(_ctrl.Extensions.ActiveTheme);
        }
        if (res.NavigateToRoute is not null)
        {
            _ctrl.RequestNavigate(res.NavigateToRoute);
        }
        _ctrl.NotifyExtensionsChanged();
        _ctrl.NotifyStatus(res.Summary);
    }
}
