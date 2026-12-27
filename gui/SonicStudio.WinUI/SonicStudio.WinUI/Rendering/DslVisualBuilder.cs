using System.Globalization;
using System.Text.Json;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Controls;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Rendering;

/// <summary>
/// Native WinUI 3 Declarative DSL Renderer converting all 16 Sonic UiNodeSpec kinds
/// into GPU-accelerated WinUI FrameworkElements styled by ThemeManager.
/// </summary>
public sealed class DslVisualBuilder
{
    private readonly ThemeManager _theme;
    private readonly Action<string, string, string?> _onAction;

    public DslVisualBuilder(ThemeManager theme, Action<string, string, string?> onAction)
    {
        _theme = theme;
        _onAction = onAction;
    }

    public FrameworkElement BuildPanel(CustomPanelView panel)
    {
        return BuildNode(panel.PanelId, panel.Root);
    }

    public FrameworkElement BuildNode(string panelId, UiNodeSpec node)
    {
        string kind = (node.Kind ?? "text").ToLowerInvariant();
        return kind switch
        {
            "row" => BuildStack(panelId, node, Orientation.Horizontal),
            "col" => BuildStack(panelId, node, Orientation.Vertical),
            "card" => BuildCard(panelId, node),
            "text" => BuildText(node),
            "metric" => BuildMetric(node),
            "progress_bar" or "progress" => BuildProgressBar(node),
            "sparkline" => BuildSparkline(node),
            "button" => BuildButton(panelId, node),
            "toggle" => BuildToggle(panelId, node),
            "input" => BuildInput(panelId, node),
            "badge" => BuildBadge(node),
            "code_block" or "code" => BuildCodeBlock(node),
            "table" => BuildTable(node),
            "divider" => BuildDivider(node),
            "scroll" => BuildScroll(panelId, node),
            "spacer" => BuildSpacer(node),
            _ => BuildText(node with { Text = node.Text ?? $"[{kind}]" })
        };
    }

    private FrameworkElement BuildStack(string panelId, UiNodeSpec node, Orientation orientation)
    {
        StackPanel sp = new()
        {
            Orientation = orientation,
            Spacing = SpacingPx(node.Gap)
        };
        if (node.Children is not null)
        {
            foreach (UiNodeSpec child in node.Children)
            {
                sp.Children.Add(BuildNode(panelId, child));
            }
        }
        return sp;
    }

    private FrameworkElement BuildCard(string panelId, UiNodeSpec node)
    {
        StackPanel body = new() { Spacing = 8 };
        if (!string.IsNullOrWhiteSpace(node.Title))
        {
            body.Children.Add(new TextBlock
            {
                Text = node.Title,
                FontSize = 14,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextWrapping = TextWrapping.Wrap
            });
        }
        if (!string.IsNullOrWhiteSpace(node.Subtitle))
        {
            body.Children.Add(new TextBlock
            {
                Text = node.Subtitle,
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                TextWrapping = TextWrapping.Wrap
            });
        }
        if (node.Children is not null)
        {
            foreach (UiNodeSpec child in node.Children)
            {
                body.Children.Add(BuildNode(panelId, child));
            }
        }

        return new Border
        {
            Background = _theme.Brush(node.Elevated ? "SonicSurfaceElevatedBrush" : "SonicSurfaceBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(12),
            Child = body
        };
    }

    private FrameworkElement BuildText(UiNodeSpec node)
    {
        return new TextBlock
        {
            Text = node.Text ?? string.Empty,
            FontSize = TextSizePx(node.Size),
            Foreground = _theme.ToneBrush(node.Tone),
            FontWeight = (node.Weight ?? "regular").ToLowerInvariant() switch
            {
                "bold" => FontWeights.Bold,
                "semibold" => FontWeights.SemiBold,
                "medium" => FontWeights.Medium,
                _ => FontWeights.Normal
            },
            FontFamily = node.Monospace ? new FontFamily("Cascadia Code, Consolas") : new FontFamily("Segoe UI Variable"),
            TextWrapping = TextWrapping.Wrap
        };
    }

    private FrameworkElement BuildMetric(UiNodeSpec node)
    {
        string valueText = ExtractElementString(node.Value);
        StackPanel sp = new() { Spacing = 2, MinWidth = 72 };
        sp.Children.Add(new TextBlock
        {
            Text = node.Label ?? "Metric",
            FontSize = 11,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        });

        StackPanel valRow = new() { Orientation = Orientation.Horizontal, Spacing = 4 };
        valRow.Children.Add(new TextBlock
        {
            Text = valueText,
            FontSize = 16,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.ToneBrush(node.Tone)
        });
        if (!string.IsNullOrWhiteSpace(node.Unit))
        {
            valRow.Children.Add(new TextBlock
            {
                Text = node.Unit,
                FontSize = 11.5,
                VerticalAlignment = VerticalAlignment.Bottom,
                Margin = new Thickness(0, 0, 0, 2),
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
        }
        sp.Children.Add(valRow);

        if (!string.IsNullOrWhiteSpace(node.Delta))
        {
            sp.Children.Add(new TextBlock
            {
                Text = node.Delta,
                FontSize = 10.5,
                Foreground = _theme.Brush("SonicSuccessBrush")
            });
        }

        return new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8),
            Padding = new Thickness(8, 6, 8, 6),
            Child = sp
        };
    }

    private FrameworkElement BuildProgressBar(UiNodeSpec node)
    {
        double val = ExtractElementDouble(node.Value, 0.0);
        double max = node.Max is > 0 ? node.Max.Value : 100.0;
        double pct = Math.Clamp(val / max * 100.0, 0.0, 100.0);

        StackPanel sp = new() { Spacing = 4 };
        if (!string.IsNullOrWhiteSpace(node.Label))
        {
            Grid hdr = new();
            hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            TextBlock lbl = new()
            {
                Text = node.Label,
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            };
            hdr.Children.Add(lbl);

            if (node.ShowPercentage != false)
            {
                TextBlock pctTxt = new()
                {
                    Text = $"{pct:0.0}%",
                    FontSize = 11.5,
                    Foreground = _theme.ToneBrush(node.Tone)
                };
                Grid.SetColumn(pctTxt, 1);
                hdr.Children.Add(pctTxt);
            }
            sp.Children.Add(hdr);
        }

        sp.Children.Add(new ProgressBar
        {
            Minimum = 0,
            Maximum = max,
            Value = Math.Clamp(val, 0, max),
            Foreground = _theme.ToneBrush(node.Tone ?? "accent"),
            Height = 6
        });

        return sp;
    }

    private FrameworkElement BuildSparkline(UiNodeSpec node)
    {
        StackPanel sp = new() { Spacing = 4 };
        if (!string.IsNullOrWhiteSpace(node.Label))
        {
            sp.Children.Add(new TextBlock
            {
                Text = node.Label,
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
        }
        SparklineControl spark = new() { Height = 44 };
        SolidColorBrush accent = _theme.ToneBrush(node.Tone ?? "accent");
        spark.SetAccentColor(accent.Color);
        spark.SetPoints(node.Points ?? [], node.Min, node.Max);
        sp.Children.Add(new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(4),
            Child = spark
        });
        return sp;
    }

    private FrameworkElement BuildButton(string panelId, UiNodeSpec node)
    {
        string actionId = node.ActionId ?? "action";
        string? payload = node.Payload?.GetRawText();
        Button btn = new()
        {
            Content = node.Label ?? "Run",
            IsEnabled = !node.Disabled,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            CornerRadius = new CornerRadius(6)
        };
        if (string.Equals(node.Variant, "primary", StringComparison.OrdinalIgnoreCase))
        {
            btn.Background = _theme.Brush("SonicAccentBrush");
            btn.Foreground = _theme.Brush("SonicBgBrush");
        }
        else if (string.Equals(node.Variant, "danger", StringComparison.OrdinalIgnoreCase))
        {
            btn.Background = _theme.Brush("SonicDangerBrush");
            btn.Foreground = _theme.Brush("SonicBgBrush");
        }
        btn.Click += (_, _) => _onAction(panelId, actionId, payload);
        return btn;
    }

    private FrameworkElement BuildToggle(string panelId, UiNodeSpec node)
    {
        string actionId = node.ActionId ?? "toggle";
        ToggleSwitch ts = new()
        {
            Header = node.Label,
            IsOn = node.Checked,
            IsEnabled = !node.Disabled
        };
        ts.Toggled += (_, _) => _onAction(panelId, actionId, ts.IsOn ? "true" : "false");
        return ts;
    }

    private FrameworkElement BuildInput(string panelId, UiNodeSpec node)
    {
        string actionId = node.ActionId ?? "input";
        TextBox tb = new()
        {
            Header = node.Label,
            PlaceholderText = node.Placeholder ?? string.Empty,
            Text = ExtractElementString(node.Value),
            AcceptsReturn = node.Multiline,
            TextWrapping = node.Multiline ? TextWrapping.Wrap : TextWrapping.NoWrap
        };
        tb.LostFocus += (_, _) => _onAction(panelId, actionId, tb.Text);
        return tb;
    }

    private FrameworkElement BuildBadge(UiNodeSpec node)
    {
        SolidColorBrush fg = _theme.ToneBrush(node.Tone);
        return new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = fg,
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(8, 2, 8, 2),
            Child = new TextBlock
            {
                Text = node.Label ?? string.Empty,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                Foreground = fg
            }
        };
    }

    private FrameworkElement BuildCodeBlock(UiNodeSpec node)
    {
        return new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(8),
            Child = new TextBlock
            {
                Text = node.Code ?? string.Empty,
                FontFamily = new FontFamily("Cascadia Code, Consolas"),
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextWrapping = TextWrapping.Wrap,
                IsTextSelectionEnabled = true
            }
        };
    }

    private FrameworkElement BuildTable(UiNodeSpec node)
    {
        Grid grid = new() { RowSpacing = 4, ColumnSpacing = 8 };
        int cols = node.Headers?.Count ?? node.Rows?.FirstOrDefault()?.Count ?? 1;
        for (int c = 0; c < cols; c++)
        {
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        }

        int rowIdx = 0;
        if (node.Headers is { Count: > 0 })
        {
            grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            for (int c = 0; c < node.Headers.Count; c++)
            {
                TextBlock hdr = new()
                {
                    Text = node.Headers[c],
                    FontSize = 11,
                    FontWeight = FontWeights.SemiBold,
                    Foreground = _theme.Brush("SonicTextMutedBrush")
                };
                Grid.SetRow(hdr, rowIdx);
                Grid.SetColumn(hdr, c);
                grid.Children.Add(hdr);
            }
            rowIdx++;
        }

        if (node.Rows is not null)
        {
            foreach (List<string> row in node.Rows)
            {
                grid.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
                for (int c = 0; c < Math.Min(cols, row.Count); c++)
                {
                    TextBlock cell = new()
                    {
                        Text = row[c],
                        FontSize = 11.5,
                        Foreground = _theme.Brush("SonicTextBrush")
                    };
                    Grid.SetRow(cell, rowIdx);
                    Grid.SetColumn(cell, c);
                    grid.Children.Add(cell);
                }
                rowIdx++;
            }
        }

        return new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(8),
            Child = grid
        };
    }

    private FrameworkElement BuildDivider(UiNodeSpec node)
    {
        bool vertical = string.Equals(node.Orientation, "vertical", StringComparison.OrdinalIgnoreCase);
        return new Border
        {
            Background = _theme.Brush("SonicBorderBrush"),
            Height = vertical ? double.NaN : 1,
            Width = vertical ? 1 : double.NaN,
            Margin = new Thickness(0, 2, 0, 2)
        };
    }

    private FrameworkElement BuildScroll(string panelId, UiNodeSpec node)
    {
        StackPanel content = new() { Spacing = 6 };
        if (node.Children is not null)
        {
            foreach (UiNodeSpec child in node.Children)
            {
                content.Children.Add(BuildNode(panelId, child));
            }
        }
        return new ScrollViewer
        {
            MaxHeight = node.MaxHeight ?? 260,
            Content = content
        };
    }

    private static FrameworkElement BuildSpacer(UiNodeSpec node)
    {
        double sz = ExtractElementDouble(node.Size, 8.0);
        return new Border { Height = sz, Width = sz };
    }

    private static double SpacingPx(string? token) => (token ?? "sm").ToLowerInvariant() switch
    {
        "none" => 0,
        "xxs" => 2,
        "xs" => 4,
        "sm" => 8,
        "md" => 12,
        "lg" => 16,
        "xl" => 24,
        _ => 8
    };

    private static double TextSizePx(JsonElement? el)
    {
        if (el is null) return 13.0;
        if (el.Value.ValueKind == JsonValueKind.Number && el.Value.TryGetDouble(out double d)) return d;
        string s = el.Value.GetString() ?? "base";
        return s.ToLowerInvariant() switch
        {
            "xs" => 11,
            "sm" => 12,
            "base" => 13.5,
            "md" => 15,
            "lg" => 18,
            "xl" => 22,
            "xxl" => 28,
            "display" => 34,
            _ => 13.5
        };
    }

    private static string ExtractElementString(JsonElement? el)
    {
        if (el is null) return string.Empty;
        return el.Value.ValueKind switch
        {
            JsonValueKind.String => el.Value.GetString() ?? string.Empty,
            JsonValueKind.Number => el.Value.GetRawText(),
            JsonValueKind.True => "true",
            JsonValueKind.False => "false",
            _ => string.Empty
        };
    }

    private static double ExtractElementDouble(JsonElement? el, double fallback)
    {
        if (el is null) return fallback;
        if (el.Value.ValueKind == JsonValueKind.Number && el.Value.TryGetDouble(out double d)) return d;
        if (el.Value.ValueKind == JsonValueKind.String
            && double.TryParse(el.Value.GetString(), NumberStyles.Float, CultureInfo.InvariantCulture, out double parsed))
        {
            return parsed;
        }
        return fallback;
    }
}
