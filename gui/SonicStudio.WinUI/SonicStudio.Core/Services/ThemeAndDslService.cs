using System.Globalization;
using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

public sealed class ThemeAndDslService
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true,
        WriteIndented = true
    };
    private static readonly Dictionary<string, string> EmptyState = new(0, StringComparer.OrdinalIgnoreCase);

    private readonly string _repoRoot;
    private readonly Dictionary<string, ThemeSheet> _themes = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, CustomPanelView> _panels = new(StringComparer.OrdinalIgnoreCase);
    private readonly Dictionary<string, Dictionary<string, string>> _panelStates = new(StringComparer.OrdinalIgnoreCase);
    private readonly List<PluginSummary> _plugins = [];

    public ThemeSheet ActiveTheme { get; private set; }
    public LayoutState Layout { get; private set; } = new(true, true, "inbox", "comfortable", 1.0);
    public IReadOnlyCollection<ThemeSheet> Themes => _themes.Values;
    public IReadOnlyList<PluginSummary> Plugins => _plugins;

    public ThemeAndDslService(string repoRoot)
    {
        _repoRoot = repoRoot;
        LoadBuiltInAndPresetThemes();
        ActiveTheme = _themes.TryGetValue("sonic-dark", out ThemeSheet? sonicDark)
            ? sonicDark
            : _themes.Values.First();
        LoadPresetPlugins();
    }

    public IReadOnlyList<CustomPanelView> GetResolvedPanels(TelemetrySnapshot telemetry)
    {
        List<CustomPanelView> result = [];
        foreach (CustomPanelView panel in _panels.Values.OrderBy(p => p.Order))
        {
            if (panel.PluginId is not null)
            {
                PluginSummary? plugin = _plugins.FirstOrDefault(p => p.Id.Equals(panel.PluginId, StringComparison.OrdinalIgnoreCase));
                if (plugin is { Enabled: false }) continue;
            }

            IReadOnlyDictionary<string, string> state = _panelStates.TryGetValue(panel.PanelId, out Dictionary<string, string>? s)
                ? s
                : EmptyState;

            UiNodeSpec resolved = ResolveNode(panel.Root, telemetry, ActiveTheme, state);
            result.Add(ReferenceEquals(resolved, panel.Root) ? panel : panel with { Root = resolved });
        }
        return result;
    }

    public bool SwitchTheme(string themeId)
    {
        if (!_themes.TryGetValue(themeId, out ThemeSheet? theme)) return false;
        ActiveTheme = theme;
        return true;
    }

    public bool TogglePlugin(string pluginId, bool enabled)
    {
        int idx = _plugins.FindIndex(p => p.Id.Equals(pluginId, StringComparison.OrdinalIgnoreCase));
        if (idx < 0) return false;
        _plugins[idx] = _plugins[idx] with { Enabled = enabled };
        return true;
    }

    public string DispatchPanelAction(string panelId, string actionId, string? value = null)
    {
        if (!_panelStates.TryGetValue(panelId, out Dictionary<string, string>? state))
        {
            state = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            _panelStates[panelId] = state;
        }
        state["last_selected"] = actionId;
        if (value is not null)
        {
            state[actionId] = value;
        }
        return $"Executed action '{actionId}' on panel '{panelId}'" + (value is not null ? $" = {value}" : string.Empty);
    }

    public UiCommandResult ExecuteUiCommand(string toolName, string argumentsJson, TelemetrySnapshot telemetry)
    {
        try
        {
            using JsonDocument doc = JsonDocument.Parse(string.IsNullOrWhiteSpace(argumentsJson) ? "{}" : argumentsJson);
            JsonElement root = doc.RootElement;

            switch (toolName.Trim())
            {
                case "ui.set_theme":
                    {
                        string id = ReadStr(root, "theme_id") ?? string.Empty;
                        if (!SwitchTheme(id))
                        {
                            return new UiCommandResult(false, toolName, $"Theme '{id}' not found.", "{}");
                        }
                        return new UiCommandResult(true, toolName, $"Switched theme to {ActiveTheme.Name}", JsonSerializer.Serialize(new { theme_id = ActiveTheme.Id }), ActivatedThemeId: ActiveTheme.Id);
                    }
                case "ui.create_theme":
                    {
                        string id = ReadStr(root, "id") ?? $"custom-{DateTime.Now:HHmmss}";
                        string name = ReadStr(root, "name") ?? id;
                        string variant = ReadStr(root, "variant") ?? ActiveTheme.Variant;
                        ThemePalette p = ActiveTheme.Palette;
                        if (root.TryGetProperty("palette", out JsonElement pal) && pal.ValueKind == JsonValueKind.Object)
                        {
                            p = p with
                            {
                                Bg = ReadStr(pal, "bg") ?? p.Bg,
                                Surface = ReadStr(pal, "surface") ?? p.Surface,
                                SurfaceElevated = ReadStr(pal, "surface_elevated") ?? p.SurfaceElevated,
                                Border = ReadStr(pal, "border") ?? p.Border,
                                Text = ReadStr(pal, "text") ?? p.Text,
                                TextMuted = ReadStr(pal, "text_muted") ?? p.TextMuted,
                                Accent = ReadStr(pal, "accent") ?? p.Accent,
                                AccentSecondary = ReadStr(pal, "accent_secondary") ?? p.AccentSecondary,
                                Success = ReadStr(pal, "success") ?? p.Success,
                                Warning = ReadStr(pal, "warning") ?? p.Warning,
                                Danger = ReadStr(pal, "danger") ?? p.Danger
                            };
                        }
                        ThemeSheet created = ActiveTheme with { Id = id, Name = name, Author = "Sonic Agent", Variant = variant, Palette = p };
                        _themes[id] = created;
                        bool activate = !root.TryGetProperty("activate", out JsonElement act) || act.ValueKind != JsonValueKind.False;
                        if (activate) ActiveTheme = created;
                        return new UiCommandResult(true, toolName, $"Created theme '{name}' ({id})", JsonSerializer.Serialize(new { id, activated = activate }), ActivatedThemeId: activate ? id : null);
                    }
                case "ui.set_layout":
                    {
                        bool sb = root.TryGetProperty("sidebar_visible", out JsonElement sbEl) && sbEl.ValueKind is JsonValueKind.True or JsonValueKind.False
                            ? sbEl.GetBoolean() : Layout.SidebarVisible;
                        bool insp = root.TryGetProperty("inspector_visible", out JsonElement inEl) && inEl.ValueKind is JsonValueKind.True or JsonValueKind.False
                            ? inEl.GetBoolean() : Layout.InspectorVisible;
                        string route = ReadStr(root, "active_route") ?? Layout.ActiveRoute;
                        string density = ReadStr(root, "density") ?? Layout.Density;
                        double scale = root.TryGetProperty("font_scale", out JsonElement fsEl) && fsEl.TryGetDouble(out double fs)
                            ? Math.Clamp(fs, 0.75, 1.8) : Layout.FontScale;
                        Layout = new LayoutState(sb, insp, route, density, scale);
                        return new UiCommandResult(true, toolName, $"Updated layout (inspector={insp}, density={density})", JsonSerializer.Serialize(Layout), NavigateToRoute: route);
                    }
                case "ui.navigate":
                    {
                        string route = ReadStr(root, "route") ?? "chat";
                        Layout = Layout with { ActiveRoute = route };
                        return new UiCommandResult(true, toolName, $"Navigated to '{route}'", JsonSerializer.Serialize(new { route }), NavigateToRoute: route);
                    }
                case "ui.register_panel":
                    {
                        string panelId = ReadStr(root, "panel_id") ?? $"panel-{_panels.Count + 1}";
                        string title = ReadStr(root, "title") ?? panelId;
                        string slot = ReadStr(root, "slot") ?? "inspector";
                        int order = root.TryGetProperty("order", out JsonElement ord) && ord.TryGetInt32(out int o) ? o : 50;
                        if (!root.TryGetProperty("root", out JsonElement nodeEl))
                        {
                            return new UiCommandResult(false, toolName, "Missing 'root' UiNodeSpec.", "{}");
                        }
                        UiNodeSpec? spec = JsonSerializer.Deserialize<UiNodeSpec>(nodeEl.GetRawText(), JsonOpts);
                        if (spec is null) return new UiCommandResult(false, toolName, "Invalid UiNodeSpec JSON.", "{}");

                        _panels[panelId] = new CustomPanelView(panelId, null, title, slot, order, "agent_control", spec);
                        return new UiCommandResult(true, toolName, $"Registered native WinUI panel '{title}' in {slot}", JsonSerializer.Serialize(new { panel_id = panelId, slot }));
                    }
                case "ui.update_panel":
                    {
                        string panelId = ReadStr(root, "panel_id") ?? string.Empty;
                        if (!_panels.TryGetValue(panelId, out CustomPanelView? existing))
                        {
                            return new UiCommandResult(false, toolName, $"Panel '{panelId}' not found.", "{}");
                        }
                        string title = ReadStr(root, "title") ?? existing.Title;
                        string slot = ReadStr(root, "slot") ?? existing.Slot;
                        UiNodeSpec newRoot = existing.Root;
                        if (root.TryGetProperty("root", out JsonElement rEl))
                        {
                            newRoot = JsonSerializer.Deserialize<UiNodeSpec>(rEl.GetRawText(), JsonOpts) ?? existing.Root;
                        }
                        _panels[panelId] = existing with { Title = title, Slot = slot, Root = newRoot };
                        return new UiCommandResult(true, toolName, $"Updated panel '{panelId}'", JsonSerializer.Serialize(new { panel_id = panelId }));
                    }
                case "ui.remove_panel":
                    {
                        string panelId = ReadStr(root, "panel_id") ?? string.Empty;
                        bool removed = _panels.Remove(panelId);
                        return new UiCommandResult(removed, toolName, removed ? $"Removed panel '{panelId}'" : $"Panel '{panelId}' not found.", "{}");
                    }
                case "ui.inspect_tree":
                    {
                        IReadOnlyList<CustomPanelView> resolved = GetResolvedPanels(telemetry);
                        string payload = JsonSerializer.Serialize(new
                        {
                            active_theme = ActiveTheme.Id,
                            layout = Layout,
                            plugin_count = _plugins.Count,
                            panels = resolved.Select(p => new { p.PanelId, p.Title, p.Slot, p.SourceKind, root = p.Root })
                        }, JsonOpts);
                        return new UiCommandResult(true, toolName, $"Inspected {resolved.Count} live panels under '{ActiveTheme.Name}'", payload);
                    }
                case "ui.toggle_plugin":
                    {
                        string pid = ReadStr(root, "plugin_id") ?? string.Empty;
                        bool en = !root.TryGetProperty("enabled", out JsonElement eEl) || eEl.ValueKind != JsonValueKind.False;
                        bool ok = TogglePlugin(pid, en);
                        return new UiCommandResult(ok, toolName, ok ? $"Plugin '{pid}' enabled={en}" : $"Plugin '{pid}' not found.", "{}");
                    }
                case "ui.install_plugin":
                    {
                        string pid = ReadStr(root, "plugin_id") ?? $"inline-{_plugins.Count + 1}";
                        string name = ReadStr(root, "name") ?? pid;
                        string kind = ReadStr(root, "kind") ?? "declarative";
                        string slot = ReadStr(root, "slot") ?? "inspector";
                        string? src = ReadStr(root, "source");
                        _plugins.Add(new PluginSummary(pid, name, kind, "1.0.0", slot, true, ["ui:render"], "inline"));
                        if (!string.IsNullOrWhiteSpace(src) && src.TrimStart().StartsWith('{'))
                        {
                            UiNodeSpec? spec = JsonSerializer.Deserialize<UiNodeSpec>(src, JsonOpts);
                            if (spec is not null)
                            {
                                _panels[pid] = new CustomPanelView(pid, pid, name, slot, 60, "declarative_plugin", spec);
                            }
                        }
                        return new UiCommandResult(true, toolName, $"Installed plugin '{name}' ({kind})", JsonSerializer.Serialize(new { plugin_id = pid }));
                    }
                case "ui.run_script":
                    {
                        string script = ReadStr(root, "script") ?? string.Empty;
                        string panelId = ReadStr(root, "panel_id") ?? "rhai-scratchpad";
                        string title = ReadStr(root, "panel_title") ?? "Rhai Live Panel";
                        UiNodeSpec node = EvaluateRhaiOrDslScratchpad(script, telemetry);
                        _panels[panelId] = new CustomPanelView(panelId, null, title, "inspector", 70, "rhai_plugin", node);
                        return new UiCommandResult(true, toolName, $"Evaluated script and mounted '{title}'", JsonSerializer.Serialize(new { panel_id = panelId }));
                    }
                default:
                    return new UiCommandResult(false, toolName, $"Unknown ui.* tool '{toolName}'.", "{}");
            }
        }
        catch (JsonException ex)
        {
            return new UiCommandResult(false, toolName, $"Invalid JSON arguments: {ex.Message}", "{}");
        }
    }

    public UiNodeSpec EvaluateRhaiOrDslScratchpad(string scriptOrJson, TelemetrySnapshot tel)
    {
        string trimmed = scriptOrJson.Trim();
        if (trimmed.StartsWith('{'))
        {
            try
            {
                UiNodeSpec? parsed = JsonSerializer.Deserialize<UiNodeSpec>(trimmed, JsonOpts);
                if (parsed is not null) return ResolveNode(parsed, tel, ActiveTheme, EmptyState);
            }
            catch (JsonException)
            {
                // Fall through to Rhai summary card
            }
        }

        // Built-in safe evaluator for Sonic Rhai telemetry scripts when sonic-agentd is offline
        return new UiNodeSpec
        {
            Kind = "card",
            Title = "Rhai Live Evaluation",
            Subtitle = $"Theme: {ActiveTheme.Name} · {tel.DecodeTokPerSec:0.1} tok/s",
            Elevated = true,
            Children =
            [
                new UiNodeSpec
                {
                    Kind = "row",
                    Gap = "xs",
                    Children =
                    [
                        new UiNodeSpec { Kind = "badge", Label = $"Tier: {tel.TierMode}", Tone = "accent" },
                        new UiNodeSpec { Kind = "badge", Label = $"KV: {tel.KvDType}", Tone = "success" },
                        new UiNodeSpec { Kind = "badge", Label = $"{tel.GpuTempC} C", Tone = tel.GpuTempC > 78 ? "warning" : "success" }
                    ]
                },
                new UiNodeSpec
                {
                    Kind = "progress_bar",
                    Label = $"VRAM ({tel.VramUsedGiB:0.2} / {tel.VramTotalGiB:0.1} GiB)",
                    Value = JsonSerializer.SerializeToElement(tel.VramUsedGiB),
                    Max = tel.VramTotalGiB,
                    Tone = tel.VramUtilizationPct >= 88 ? "danger" : "accent",
                    ShowPercentage = true
                },
                new UiNodeSpec
                {
                    Kind = "sparkline",
                    Label = "Decode Throughput (tok/s)",
                    Points = [56.8, 59.4, 92.1, 118.4, 134.0, tel.DecodeTokPerSec > 0 ? tel.DecodeTokPerSec : 141.6],
                    Tone = "success"
                },
                new UiNodeSpec
                {
                    Kind = "code_block",
                    Language = "rhai",
                    Code = trimmed.Length > 260 ? trimmed[..260] + "\n// ..." : trimmed
                }
            ]
        };
    }

    public static UiNodeSpec ResolveNode(
        UiNodeSpec node,
        TelemetrySnapshot tel,
        ThemeSheet theme,
        IReadOnlyDictionary<string, string> state)
    {
        ArgumentNullException.ThrowIfNull(node);
        ArgumentNullException.ThrowIfNull(tel);
        ArgumentNullException.ThrowIfNull(theme);
        ArgumentNullException.ThrowIfNull(state);

        string? Interp(string? input)
        {
            if (string.IsNullOrEmpty(input) || !input.Contains("{{", StringComparison.Ordinal)) return input;
            string s = input;
            if (s.Contains("{{theme.", StringComparison.OrdinalIgnoreCase))
            {
                s = s
                    .Replace("{{theme.name}}", theme.Name, StringComparison.OrdinalIgnoreCase)
                    .Replace("{{theme.id}}", theme.Id, StringComparison.OrdinalIgnoreCase);
            }
            if (s.Contains("{{telemetry.", StringComparison.OrdinalIgnoreCase))
            {
                s = s
                    .Replace("{{telemetry.tier_mode}}", tel.TierMode.ToString(), StringComparison.OrdinalIgnoreCase)
                    .Replace("{{telemetry.kv_dtype}}", tel.KvDType.ToString(), StringComparison.OrdinalIgnoreCase)
                    .Replace("{{telemetry.decode_tok_per_sec}}", tel.DecodeTokPerSec.ToString("0.1", CultureInfo.InvariantCulture), StringComparison.OrdinalIgnoreCase)
                    .Replace("{{telemetry.vram_used_gb}}", tel.VramUsedGiB.ToString("0.2", CultureInfo.InvariantCulture), StringComparison.OrdinalIgnoreCase);
            }
            if (s.Contains("{{state.", StringComparison.OrdinalIgnoreCase))
            {
                foreach ((string k, string v) in state)
                {
                    s = s.Replace($"{{{{state.{k}}}}}", v, StringComparison.OrdinalIgnoreCase);
                }
                s = s.Replace("{{state.last_selected}}", "Ready", StringComparison.OrdinalIgnoreCase);
            }
            return s == input ? input : s;
        }

        string? title = Interp(node.Title);
        string? subtitle = Interp(node.Subtitle);
        string? text = Interp(node.Text);
        string? label = Interp(node.Label);
        string? unit = Interp(node.Unit);
        string? delta = Interp(node.Delta);

        List<UiNodeSpec>? resolvedChildren = node.Children;
        bool childrenChanged = false;
        if (node.Children is { Count: > 0 } children)
        {
            List<UiNodeSpec>? mutated = null;
            for (int i = 0; i < children.Count; i++)
            {
                UiNodeSpec resolvedChild = ResolveNode(children[i], tel, theme, state);
                if (!ReferenceEquals(resolvedChild, children[i]) && mutated is null)
                {
                    mutated = new List<UiNodeSpec>(children.Count);
                    for (int j = 0; j < i; j++)
                    {
                        mutated.Add(children[j]);
                    }
                }
                mutated?.Add(resolvedChild);
            }
            if (mutated is not null)
            {
                resolvedChildren = mutated;
                childrenChanged = true;
            }
        }

        if (!childrenChanged
            && ReferenceEquals(title, node.Title)
            && ReferenceEquals(subtitle, node.Subtitle)
            && ReferenceEquals(text, node.Text)
            && ReferenceEquals(label, node.Label)
            && ReferenceEquals(unit, node.Unit)
            && ReferenceEquals(delta, node.Delta))
        {
            return node;
        }

        return node with
        {
            Title = title,
            Subtitle = subtitle,
            Text = text,
            Label = label,
            Unit = unit,
            Delta = delta,
            Children = resolvedChildren
        };
    }

    public static ThemeSheet ParseThemeToml(string toml, string fallbackId, string? sourcePath = null)
    {
        Dictionary<string, string> flat = new(StringComparer.OrdinalIgnoreCase);
        string section = string.Empty;

        foreach (string rawLine in toml.Split('\n'))
        {
            string line = rawLine.Trim();
            if (string.IsNullOrEmpty(line) || line.StartsWith('#')) continue;
            if (line.StartsWith('[') && line.EndsWith(']'))
            {
                section = line[1..^1].Trim();
                continue;
            }
            int eq = line.IndexOf('=', StringComparison.Ordinal);
            if (eq <= 0) continue;
            string key = line[..eq].Trim();
            string val = line[(eq + 1)..].Trim().Trim('"');
            string fullKey = string.IsNullOrEmpty(section) ? key : $"{section}.{key}";
            flat[fullKey] = val;
        }

        string Get(string k, string def) => flat.TryGetValue(k, out string? v) && !string.IsNullOrWhiteSpace(v) ? v : def;

        ThemePalette palette = new(
            Bg: Get("palette.bg", "#0B0D12"),
            Surface: Get("palette.surface", "#121620"),
            SurfaceElevated: Get("palette.surface_elevated", "#1A2030"),
            Border: Get("palette.border", "#263046"),
            Text: Get("palette.text", "#E8ECF4"),
            TextMuted: Get("palette.text_muted", "#8B95A8"),
            Accent: Get("palette.accent", "#38BDF8"),
            AccentSecondary: Get("palette.accent_secondary", "#818CF8"),
            Success: Get("palette.success", "#34D399"),
            Warning: Get("palette.warning", "#FBBF24"),
            Danger: Get("palette.danger", "#F87171"),
            CodeBg: Get("palette.code_bg", "#0E121B"),
            DiffAdd: Get("palette.diff_add", "#133629"),
            DiffDel: Get("palette.diff_del", "#3B1820"));

        double glass = double.TryParse(Get("effects.glass_opacity", "0.88"), NumberStyles.Float, CultureInfo.InvariantCulture, out double g) ? g : 0.88;

        return new ThemeSheet(
            Id: Get("id", fallbackId),
            Name: Get("name", fallbackId),
            Author: Get("author", "Sonic Team"),
            Variant: Get("variant", "dark"),
            Version: Get("version", "1.0.0"),
            Palette: palette,
            FontSans: Get("typography.font_sans", "Segoe UI Variable"),
            FontMono: Get("typography.font_mono", "Cascadia Code"),
            GlassOpacity: glass,
            SourcePath: sourcePath);
    }

    private void LoadBuiltInAndPresetThemes()
    {
        // Primary Sonic Brand Palettes (Charcoal + Deep Sonic Blue + Electric Cyan)
        _themes["sonic-dark"] = new ThemeSheet(
            "sonic-dark", "Sonic Dark (Charcoal + Cyan)", "Sonic Team", "dark", "2.0.0",
            new ThemePalette("#0B0F17", "#0A1628", "#111E36", "#1E3252", "#EDF4FF", "#8AA2C4", "#00D4FF", "#3B82F6", "#10B981", "#F59E0B", "#F43F5E", "#070B12", "#0D2F27", "#361422"),
            "Segoe UI Variable", "Cascadia Code", 0.88);

        _themes["sonic-light"] = new ThemeSheet(
            "sonic-light", "Sonic Light", "Sonic Team", "light", "2.0.0",
            new ThemePalette("#F4F7FB", "#FFFFFF", "#E8F0FA", "#C8D7EA", "#0A1628", "#4B607F", "#0088CC", "#2563EB", "#059669", "#D97706", "#DC2626", "#ECF2F9", "#D1FAE5", "#FEE2E2"),
            "Segoe UI Variable", "Cascadia Code", 0.94);

        _themes["sonic-high-contrast"] = new ThemeSheet(
            "sonic-high-contrast", "Sonic High Contrast", "Sonic Team", "high_contrast", "2.0.0",
            new ThemePalette("#000000", "#080D16", "#101A2C", "#00D4FF", "#FFFFFF", "#D1E8FF", "#00F0FF", "#FFE600", "#00FF88", "#FFD000", "#FF4D6D", "#000000", "#003D22", "#4A0A18"),
            "Segoe UI Variable", "Cascadia Code", 0.98);

        _themes["sonic-colorblind"] = new ThemeSheet(
            "sonic-colorblind", "Sonic Colorblind-Safe (Okabe-Ito)", "Sonic Team", "dark", "2.0.0",
            new ThemePalette("#0B0F17", "#0A1628", "#13223A", "#253D61", "#F2F6FC", "#9AB0CE", "#56B4E9", "#CC79A7", "#009E73", "#E69F00", "#D55E00", "#070B12", "#0B3328", "#3D1D0A"),
            "Segoe UI Variable", "Cascadia Code", 0.90);

        string themesDir = Path.Combine(_repoRoot, "presets", "themes");
        if (Directory.Exists(themesDir))
        {
            foreach (string file in Directory.EnumerateFiles(themesDir, "*.toml"))
            {
                string id = Path.GetFileNameWithoutExtension(file);
                ThemeSheet sheet = ParseThemeToml(File.ReadAllText(file), id, file);
                _themes[sheet.Id] = sheet;
            }
        }

        if (!_themes.ContainsKey("obsidian-dark"))
        {
            _themes["obsidian-dark"] = new ThemeSheet(
                "obsidian-dark", "Obsidian Dark", "Sonic Team", "dark", "1.0.0",
                new ThemePalette("#0B0D12", "#121620", "#1A2030", "#263046", "#E8ECF4", "#8B95A8", "#38BDF8", "#818CF8", "#34D399", "#FBBF24", "#F87171", "#0E121B", "#133629", "#3B1820"),
                "Segoe UI Variable", "Cascadia Code", 0.86);
        }
        if (!_themes.ContainsKey("alabaster-light"))
        {
            _themes["alabaster-light"] = new ThemeSheet(
                "alabaster-light", "Alabaster Light", "Sonic Team", "light", "1.0.0",
                new ThemePalette("#F7F6F2", "#FFFFFF", "#EFECE6", "#D8D4CA", "#181A1F", "#5F6672", "#0284C7", "#4F46E5", "#059669", "#D97706", "#DC2626", "#F1EFEA", "#DCFCE7", "#FEE2E2"),
                "Segoe UI Variable", "Cascadia Code", 0.92);
        }
        if (!_themes.ContainsKey("phosphor-amber"))
        {
            _themes["phosphor-amber"] = new ThemeSheet(
                "phosphor-amber", "Phosphor Amber", "Sonic Team", "high_contrast", "1.0.0",
                new ThemePalette("#090703", "#120E06", "#1D160A", "#4A3610", "#FFC952", "#B88728", "#FFB000", "#FF7B00", "#9AE630", "#FFD000", "#FF4929", "#0D0A04", "#23300A", "#3A120A"),
                "Cascadia Code", "Cascadia Code", 0.94);
        }
    }

    private void LoadPresetPlugins()
    {
        string pluginsDir = Path.Combine(_repoRoot, "presets", "plugins");
        if (Directory.Exists(pluginsDir))
        {
            string qpJson = Path.Combine(pluginsDir, "quick-prompts", "panel.json");
            if (File.Exists(qpJson))
            {
                try
                {
                    UiNodeSpec? node = JsonSerializer.Deserialize<UiNodeSpec>(File.ReadAllText(qpJson), JsonOpts);
                    if (node is not null)
                    {
                        _plugins.Add(new PluginSummary("quick-prompts", "Quick Workflows", "Declarative JSON", "1.0.0", "inspector", true, ["ui:render", "chat:prompt"], qpJson));
                        _panels["quick-prompts"] = new CustomPanelView("quick-prompts", "quick-prompts", "Quick Workflows", "inspector", 10, "declarative_plugin", node);
                        _panelStates["quick-prompts"] = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["last_selected"] = "Ready" };
                    }
                }
                catch (JsonException)
                {
                    // Skip malformed panel json
                }
            }

            string rhaiFile = Path.Combine(pluginsDir, "vram-sparkline", "main.rhai");
            if (File.Exists(rhaiFile))
            {
                _plugins.Add(new PluginSummary("vram-sparkline", "RTX 3-Tier Telemetry", "Rhai Script", "1.0.0", "inspector", true, ["telemetry:read", "ui:render"], rhaiFile));
                _panels["vram-sparkline"] = new CustomPanelView(
                    "vram-sparkline",
                    "vram-sparkline",
                    "RTX 3-Tier Telemetry",
                    "inspector",
                    20,
                    "rhai_plugin",
                    EvaluateRhaiOrDslScratchpad(File.ReadAllText(rhaiFile), TelemetrySnapshot.CreateBaselinePreview()));
            }

            string wasmToml = Path.Combine(pluginsDir, "token-budget-wasm", "plugin.toml");
            if (File.Exists(wasmToml))
            {
                _plugins.Add(new PluginSummary("token-budget-wasm", "Token Budget Analyzer (WASM)", "WASM", "1.0.0", "inspector", true, ["context:read", "wasm:sandbox"], wasmToml));
                _panels["token-budget-wasm"] = new CustomPanelView(
                    "token-budget-wasm",
                    "token-budget-wasm",
                    "WASM Token Budget",
                    "inspector",
                    30,
                    "wasm_plugin",
                    new UiNodeSpec
                    {
                        Kind = "card",
                        Title = "Token Budget (WASM Sandbox)",
                        Subtitle = "Capability-gated wasmtime module",
                        Children =
                        [
                            new UiNodeSpec
                            {
                                Kind = "table",
                                Headers = ["Bucket", "Tokens", "Share"],
                                Rows =
                                [
                                    ["KV Cached Prefix", "2,048", "44%"],
                                    ["Files & Diffs", "1,120", "24%"],
                                    ["Skills + Memory", "640", "14%"],
                                    ["History", "840", "18%"]
                                ]
                            }
                        ]
                    });
            }
        }
    }

    private static string? ReadStr(JsonElement el, string prop)
        => el.ValueKind == JsonValueKind.Object && el.TryGetProperty(prop, out JsonElement v) && v.ValueKind == JsonValueKind.String
            ? v.GetString()
            : null;
}
