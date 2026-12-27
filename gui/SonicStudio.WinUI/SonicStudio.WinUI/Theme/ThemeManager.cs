using System.Globalization;
using Microsoft.UI;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Media;
using SonicStudio.Core.Models;
using Windows.UI;

namespace SonicStudio.WinUI.Theme;

public sealed class ThemeManager
{
    private readonly ResourceDictionary _resources;

    public ThemeSheet CurrentTheme { get; private set; }

    public event Action<ThemeSheet>? ThemeApplied;

    public ThemeManager(ResourceDictionary resources, ThemeSheet initialTheme)
    {
        _resources = resources;
        CurrentTheme = initialTheme;
        Apply(initialTheme, rootElement: null);
    }

    public void Apply(ThemeSheet theme, FrameworkElement? rootElement)
    {
        CurrentTheme = theme;
        ThemePalette p = theme.Palette;

        SetBrush("SonicBgBrush", ParseHex(p.Bg));
        SetBrush("SonicSurfaceBrush", ParseHex(p.Surface));
        SetBrush("SonicSurfaceElevatedBrush", ParseHex(p.SurfaceElevated));
        SetBrush("SonicBorderBrush", ParseHex(p.Border));
        SetBrush("SonicTextBrush", ParseHex(p.Text));
        SetBrush("SonicTextMutedBrush", ParseHex(p.TextMuted));
        SetBrush("SonicAccentBrush", ParseHex(p.Accent));
        SetBrush("SonicAccentSecondaryBrush", ParseHex(p.AccentSecondary));
        SetBrush("SonicSuccessBrush", ParseHex(p.Success));
        SetBrush("SonicWarningBrush", ParseHex(p.Warning));
        SetBrush("SonicDangerBrush", ParseHex(p.Danger));
        SetBrush("SonicCodeBgBrush", ParseHex(p.CodeBg));
        SetBrush("SonicDiffAddBrush", ParseHex(p.DiffAdd));
        SetBrush("SonicDiffDelBrush", ParseHex(p.DiffDel));

        if (rootElement is not null)
        {
            rootElement.RequestedTheme = theme.Variant.Equals("light", StringComparison.OrdinalIgnoreCase)
                ? ElementTheme.Light
                : ElementTheme.Dark;
        }

        ThemeApplied?.Invoke(theme);
    }

    public SolidColorBrush Brush(string key)
    {
        if (_resources.TryGetValue(key, out object? val) && val is SolidColorBrush b)
        {
            return b;
        }
        return new SolidColorBrush(Colors.White);
    }

    public SolidColorBrush ToneBrush(string? tone) => (tone ?? "default").ToLowerInvariant() switch
    {
        "muted" => Brush("SonicTextMutedBrush"),
        "accent" => Brush("SonicAccentBrush"),
        "accent_secondary" => Brush("SonicAccentSecondaryBrush"),
        "success" => Brush("SonicSuccessBrush"),
        "warning" => Brush("SonicWarningBrush"),
        "danger" => Brush("SonicDangerBrush"),
        _ => Brush("SonicTextBrush")
    };

    public static Color ParseHex(string hex)
    {
        string clean = hex.Trim().TrimStart('#');
        if (clean.Length == 6 && uint.TryParse(clean, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out uint rgb))
        {
            return Color.FromArgb(
                255,
                (byte)((rgb >> 16) & 0xFF),
                (byte)((rgb >> 8) & 0xFF),
                (byte)(rgb & 0xFF));
        }
        if (clean.Length == 8 && uint.TryParse(clean, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out uint argb))
        {
            return Color.FromArgb(
                (byte)((argb >> 24) & 0xFF),
                (byte)((argb >> 16) & 0xFF),
                (byte)((argb >> 8) & 0xFF),
                (byte)(argb & 0xFF));
        }
        // Electric cyan Sonic brand fallback (#00D4FF)
        return Color.FromArgb(255, 0, 212, 255);
    }

    private void SetBrush(string key, Color color)
    {
        if (_resources.TryGetValue(key, out object? existing) && existing is SolidColorBrush brush)
        {
            brush.Color = color;
        }
        else
        {
            _resources[key] = new SolidColorBrush(color);
        }
    }
}
