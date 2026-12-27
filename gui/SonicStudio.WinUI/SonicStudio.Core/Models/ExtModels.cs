using System.Text.Json;
using System.Text.Json.Serialization;

namespace SonicStudio.Core.Models;

public sealed record ThemePalette(
    string Bg,
    string Surface,
    string SurfaceElevated,
    string Border,
    string Text,
    string TextMuted,
    string Accent,
    string AccentSecondary,
    string Success,
    string Warning,
    string Danger,
    string CodeBg,
    string DiffAdd,
    string DiffDel);

public sealed record ThemeSheet(
    string Id,
    string Name,
    string Author,
    string Variant, // "dark" | "light" | "high_contrast"
    string Version,
    ThemePalette Palette,
    string FontSans,
    string FontMono,
    double GlassOpacity,
    string? SourcePath = null);

public sealed record UiStyleSpec
{
    [JsonPropertyName("id")]
    public string? Id { get; init; }

    [JsonPropertyName("padding")]
    public string? Padding { get; init; }

    [JsonPropertyName("radius")]
    public string? Radius { get; init; }

    [JsonPropertyName("bg")]
    public string? Bg { get; init; }

    [JsonPropertyName("border")]
    public string? Border { get; init; }

    [JsonPropertyName("width")]
    public double? Width { get; init; }

    [JsonPropertyName("height")]
    public double? Height { get; init; }

    [JsonPropertyName("flex")]
    public double? Flex { get; init; }

    [JsonPropertyName("visible_bind")]
    public string? VisibleBind { get; init; }
}

/// <summary>
/// Declarative UI tree node matching Sonic's 16 UiNodeSpec kinds in crates/sonic-ext/src/dsl.rs.
/// </summary>
public sealed record UiNodeSpec
{
    [JsonPropertyName("kind")]
    public string Kind { get; init; } = "text";

    [JsonPropertyName("children")]
    public List<UiNodeSpec>? Children { get; init; }

    [JsonPropertyName("gap")]
    public string? Gap { get; init; }

    [JsonPropertyName("align")]
    public string? Align { get; init; }

    [JsonPropertyName("justify")]
    public string? Justify { get; init; }

    [JsonPropertyName("wrap")]
    public bool Wrap { get; init; }

    [JsonPropertyName("title")]
    public string? Title { get; init; }

    [JsonPropertyName("subtitle")]
    public string? Subtitle { get; init; }

    [JsonPropertyName("elevated")]
    public bool Elevated { get; init; }

    [JsonPropertyName("text")]
    public string? Text { get; init; }

    [JsonPropertyName("size")]
    public JsonElement? Size { get; init; }

    [JsonPropertyName("tone")]
    public string? Tone { get; init; }

    [JsonPropertyName("weight")]
    public string? Weight { get; init; }

    [JsonPropertyName("monospace")]
    public bool Monospace { get; init; }

    [JsonPropertyName("label")]
    public string? Label { get; init; }

    [JsonPropertyName("value")]
    public JsonElement? Value { get; init; }

    [JsonPropertyName("unit")]
    public string? Unit { get; init; }

    [JsonPropertyName("delta")]
    public string? Delta { get; init; }

    [JsonPropertyName("max")]
    public double? Max { get; init; }

    [JsonPropertyName("min")]
    public double? Min { get; init; }

    [JsonPropertyName("show_percentage")]
    public bool? ShowPercentage { get; init; }

    [JsonPropertyName("points")]
    public List<double>? Points { get; init; }

    [JsonPropertyName("action_id")]
    public string? ActionId { get; init; }

    [JsonPropertyName("payload")]
    public JsonElement? Payload { get; init; }

    [JsonPropertyName("variant")]
    public string? Variant { get; init; }

    [JsonPropertyName("disabled")]
    public bool Disabled { get; init; }

    [JsonPropertyName("checked")]
    public bool Checked { get; init; }

    [JsonPropertyName("placeholder")]
    public string? Placeholder { get; init; }

    [JsonPropertyName("multiline")]
    public bool Multiline { get; init; }

    [JsonPropertyName("code")]
    public string? Code { get; init; }

    [JsonPropertyName("language")]
    public string? Language { get; init; }

    [JsonPropertyName("show_line_numbers")]
    public bool ShowLineNumbers { get; init; }

    [JsonPropertyName("headers")]
    public List<string>? Headers { get; init; }

    [JsonPropertyName("rows")]
    public List<List<string>>? Rows { get; init; }

    [JsonPropertyName("orientation")]
    public string? Orientation { get; init; }

    [JsonPropertyName("max_height")]
    public double? MaxHeight { get; init; }

    [JsonPropertyName("flex")]
    public double? Flex { get; init; }

    [JsonPropertyName("bind")]
    public string? Bind { get; init; }

    [JsonPropertyName("style")]
    public UiStyleSpec? Style { get; init; }
}

public sealed record CustomPanelView(
    string PanelId,
    string? PluginId,
    string Title,
    string Slot, // "inspector" | "sidebar" | "bottom_dock" | "main" | "modal"
    int Order,
    string SourceKind, // "declarative_plugin" | "rhai_plugin" | "wasm_plugin" | "agent_control"
    UiNodeSpec Root);

public sealed record PluginSummary(
    string Id,
    string Name,
    string Kind, // "Declarative JSON" | "Rhai Script" | "WASM"
    string Version,
    string Slot,
    bool Enabled,
    IReadOnlyList<string> Capabilities,
    string SourcePath);

public sealed record LayoutState(
    bool SidebarVisible,
    bool InspectorVisible,
    string ActiveRoute,
    string Density,
    double FontScale);

public sealed record UiCommandResult(
    bool Success,
    string Tool,
    string Summary,
    string DataJson,
    string? NavigateToRoute = null,
    string? ActivatedThemeId = null);
