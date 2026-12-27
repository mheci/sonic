using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

internal static class UiHelpers
{
    public static readonly FontFamily MonoFont = new("Cascadia Code, Consolas, Courier New");
    public static readonly FontFamily SansFont = new("Segoe UI Variable, Segoe UI");

    public static Border MakeCard(ThemeManager theme, UIElement child, bool elevated = false, double padding = 14)
    {
        return new Border
        {
            Background = theme.Brush(elevated ? "SonicSurfaceElevatedBrush" : "SonicSurfaceBrush"),
            BorderBrush = theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(padding),
            Child = child
        };
    }

    public static Border MakeBadge(ThemeManager theme, string text, string tone = "accent")
    {
        SolidColorBrush fg = theme.ToneBrush(tone);
        return new Border
        {
            Background = theme.Brush("SonicCodeBgBrush"),
            BorderBrush = fg,
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(8, 2, 8, 2),
            VerticalAlignment = VerticalAlignment.Center,
            Child = new TextBlock
            {
                Text = text,
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                Foreground = fg
            }
        };
    }

    public static StackPanel MakeHeader(ThemeManager theme, string title, string subtitle)
    {
        StackPanel sp = new() { Spacing = 2 };
        sp.Children.Add(new TextBlock
        {
            Text = title,
            FontSize = 22,
            FontWeight = FontWeights.SemiBold,
            Foreground = theme.Brush("SonicTextBrush")
        });
        sp.Children.Add(new TextBlock
        {
            Text = subtitle,
            FontSize = 12.5,
            Foreground = theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        });
        return sp;
    }

    public static Button MakePrimaryButton(ThemeManager theme, string label, RoutedEventHandler onClick)
    {
        Button btn = new()
        {
            Content = label,
            Background = theme.Brush("SonicAccentBrush"),
            Foreground = theme.Brush("SonicBgBrush"),
            FontWeight = FontWeights.SemiBold,
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(12, 6, 12, 6)
        };
        btn.Click += onClick;
        return btn;
    }

    public static Button MakeSecondaryButton(ThemeManager theme, string label, RoutedEventHandler onClick)
    {
        Button btn = new()
        {
            Content = label,
            Background = theme.Brush("SonicSurfaceElevatedBrush"),
            Foreground = theme.Brush("SonicTextBrush"),
            BorderBrush = theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(10, 6, 10, 6)
        };
        btn.Click += onClick;
        return btn;
    }

    public static Button MakePillButton(ThemeManager theme, string label, bool active, RoutedEventHandler onClick)
    {
        Button btn = new()
        {
            Content = label,
            Background = theme.Brush(active ? "SonicAccentBrush" : "SonicSurfaceBrush"),
            Foreground = theme.Brush(active ? "SonicBgBrush" : "SonicTextBrush"),
            BorderBrush = theme.Brush(active ? "SonicAccentBrush" : "SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(14),
            Padding = new Thickness(12, 4, 12, 4),
            FontSize = 12,
            FontWeight = active ? FontWeights.SemiBold : FontWeights.Normal
        };
        btn.Click += onClick;
        return btn;
    }

    public static Border MakeMetricTile(ThemeManager theme, string label, TextBlock valueBlock, string? subtext = null)
    {
        StackPanel sp = new() { Spacing = 3 };
        sp.Children.Add(new TextBlock
        {
            Text = label,
            FontSize = 11.5,
            Foreground = theme.Brush("SonicTextMutedBrush")
        });
        sp.Children.Add(valueBlock);
        if (!string.IsNullOrWhiteSpace(subtext))
        {
            sp.Children.Add(new TextBlock
            {
                Text = subtext,
                FontSize = 11,
                Foreground = theme.Brush("SonicTextMutedBrush")
            });
        }
        return MakeCard(theme, sp, elevated: true, padding: 12);
    }
}
