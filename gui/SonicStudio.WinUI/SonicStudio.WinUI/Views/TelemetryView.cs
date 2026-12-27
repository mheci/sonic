using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Controls;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Engine Telemetry &amp; 3-Tier Memory Dashboard:
/// hardware-accelerated sparklines, 5 memory tiers, KV dtype selector, MTP/Tree/Hybrid K=4..16 controls,
/// PureLRU page breakdown, and KV Prefix NVMe Save/Restore.
/// </summary>
public sealed class TelemetryView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;

    private readonly TextBlock _tokVal;
    private readonly TextBlock _vramVal;
    private readonly TextBlock _nvmeVal;
    private readonly TextBlock _tempVal;
    private readonly SparklineControl _tokSpark;
    private readonly SparklineControl _vramSpark;
    private readonly SparklineControl _nvmeSpark;
    private readonly SparklineControl _tempSpark;
    private readonly ProgressBar _vramBar;
    private readonly TextBlock _kvBreakdownText;
    private readonly TextBox _kvPathBox;
    private readonly Slider _draftKSlider;
    private readonly TextBlock _draftKLabel;
    private readonly StackPanel _tierPills;
    private readonly StackPanel _kvPills;
    private readonly StackPanel _specPills;

    private MemoryTierMode _selectedTier;
    private KvCacheDType _selectedKv;
    private SpeculationMode _selectedSpec;

    public TelemetryView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;
        _selectedTier = _ctrl.Telemetry.TierMode;
        _selectedKv = _ctrl.Telemetry.KvDType;
        _selectedSpec = _ctrl.Telemetry.Speculation;

        ScrollViewer scroll = new();
        StackPanel root = new() { Spacing = 14, Padding = new Thickness(20, 14, 20, 20) };

        // Header + Connect/Spawn Server button
        Grid hdr = new() { ColumnSpacing = 8 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "Engine Telemetry & 3-Tier Memory Control",
            "Hardware-accelerated DirectComposition sparklines · VRAM/RAM/NVMe tier switcher · FP8_E4M3 KV · MTP/Tree/Hybrid Speculation"));

        StackPanel srvBtns = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        srvBtns.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Start / Connect sonic-server", (_, _) => _ = EnsureServerAsync()));
        srvBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Ping Named Pipe IPC", (_, _) => _ = PingPipeAsync()));
        Grid.SetColumn(srvBtns, 1);
        hdr.Children.Add(srvBtns);
        root.Children.Add(hdr);

        // 4 Live Sparkline Telemetry Tiles
        Grid metrics = new() { ColumnSpacing = 12 };
        for (int i = 0; i < 4; i++) metrics.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        _tokVal = new TextBlock { FontSize = 22, FontWeight = FontWeights.Bold, Foreground = _theme.Brush("SonicSuccessBrush") };
        _vramVal = new TextBlock { FontSize = 22, FontWeight = FontWeights.Bold, Foreground = _theme.Brush("SonicAccentBrush") };
        _nvmeVal = new TextBlock { FontSize = 22, FontWeight = FontWeights.Bold, Foreground = _theme.Brush("SonicAccentSecondaryBrush") };
        _tempVal = new TextBlock { FontSize = 22, FontWeight = FontWeights.Bold, Foreground = _theme.Brush("SonicWarningBrush") };

        _tokSpark = new SparklineControl();
        _vramSpark = new SparklineControl();
        _nvmeSpark = new SparklineControl();
        _tempSpark = new SparklineControl();

        metrics.Children.Add(BuildSparkTile("Decode Throughput", _tokVal, _tokSpark, "SonicSuccessBrush"));
        Border t2 = BuildSparkTile("RTX 4060 VRAM", _vramVal, _vramSpark, "SonicAccentBrush");
        Grid.SetColumn(t2, 1);
        metrics.Children.Add(t2);
        Border t3 = BuildSparkTile("Direct NVMe Streaming", _nvmeVal, _nvmeSpark, "SonicAccentSecondaryBrush");
        Grid.SetColumn(t3, 2);
        metrics.Children.Add(t3);
        Border t4 = BuildSparkTile("GPU Thermal & Util", _tempVal, _tempSpark, "SonicWarningBrush");
        Grid.SetColumn(t4, 3);
        metrics.Children.Add(t4);
        root.Children.Add(metrics);

        // 3-Tier Execution Policy + KV DType + Speculation Controls
        StackPanel ctrlStack = new() { Spacing = 12 };

        ctrlStack.Children.Add(new TextBlock { Text = "3-Tier Memory Execution Mode", FontSize = 13, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") });
        _tierPills = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        ctrlStack.Children.Add(_tierPills);

        ctrlStack.Children.Add(new TextBlock { Text = "Paged KV Cache Precision (4 KiB PureLRU)", FontSize = 13, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") });
        _kvPills = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        ctrlStack.Children.Add(_kvPills);

        ctrlStack.Children.Add(new TextBlock { Text = "Speculative Decoding Mode & Draft Depth (K=4..16)", FontSize = 13, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") });
        Grid specRow = new() { ColumnSpacing = 14 };
        specRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        specRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(240) });
        specRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _specPills = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        specRow.Children.Add(_specPills);

        _draftKSlider = new Slider { Minimum = 4, Maximum = 16, StepFrequency = 1, Value = _ctrl.Telemetry.DraftDepthK };
        _draftKLabel = new TextBlock { Text = $"Draft Depth K = {_ctrl.Telemetry.DraftDepthK}", VerticalAlignment = VerticalAlignment.Center, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicAccentBrush") };
        _draftKSlider.ValueChanged += (_, e) =>
        {
            int k = (int)Math.Round(e.NewValue);
            _draftKLabel.Text = $"Draft Depth K = {k}";
            _ctrl.UpdateLocalEngineConfig(_selectedTier, _selectedKv, _selectedSpec, k);
        };
        Grid.SetColumn(_draftKSlider, 1);
        specRow.Children.Add(_draftKSlider);
        Grid.SetColumn(_draftKLabel, 2);
        specRow.Children.Add(_draftKLabel);
        ctrlStack.Children.Add(specRow);

        root.Children.Add(UiHelpers.MakeCard(_theme, ctrlStack, elevated: true, padding: 14));

        // PureLRU Page Breakdown & NVMe KV Prefix Save/Restore
        StackPanel kvPanel = new() { Spacing = 10 };
        kvPanel.Children.Add(new TextBlock { Text = "PureLRU Paged KV Breakdown & NVMe Prefix Persistence", FontSize = 14, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") });
        _vramBar = new ProgressBar { Minimum = 0, Maximum = 100, Height = 8, Foreground = _theme.Brush("SonicAccentBrush") };
        _kvBreakdownText = new TextBlock { FontFamily = UiHelpers.MonoFont, FontSize = 12, Foreground = _theme.Brush("SonicTextMutedBrush"), TextWrapping = TextWrapping.Wrap };
        kvPanel.Children.Add(_vramBar);
        kvPanel.Children.Add(_kvBreakdownText);

        Grid kvIoRow = new() { ColumnSpacing = 8 };
        kvIoRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        kvIoRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        kvIoRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _kvPathBox = new TextBox
        {
            Text = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".sonic", "kv_prefix_gemma4.bin"),
            FontFamily = UiHelpers.MonoFont
        };
        Button saveKvBtn = UiHelpers.MakePrimaryButton(_theme, "Save KV Prefix -> NVMe", (_, _) => _ = PersistKvAsync(true));
        Button loadKvBtn = UiHelpers.MakeSecondaryButton(_theme, "Restore KV Prefix <- NVMe", (_, _) => _ = PersistKvAsync(false));
        kvIoRow.Children.Add(_kvPathBox);
        Grid.SetColumn(saveKvBtn, 1);
        kvIoRow.Children.Add(saveKvBtn);
        Grid.SetColumn(loadKvBtn, 2);
        kvIoRow.Children.Add(loadKvBtn);
        kvPanel.Children.Add(kvIoRow);

        root.Children.Add(UiHelpers.MakeCard(_theme, kvPanel, elevated: false, padding: 14));

        scroll.Content = root;
        Content = scroll;

        RebuildOptionPills();
        ApplySnapshot(_ctrl.Telemetry);
        _ctrl.TelemetryUpdated += snap => DispatcherQueue.TryEnqueue(() => ApplySnapshot(snap));
    }

    private Border BuildSparkTile(string label, TextBlock valueBlock, SparklineControl spark, string brushKey)
    {
        spark.SetAccentColor(_theme.Brush(brushKey).Color);
        StackPanel sp = new() { Spacing = 6 };
        sp.Children.Add(new TextBlock { Text = label, FontSize = 12, Foreground = _theme.Brush("SonicTextMutedBrush") });
        sp.Children.Add(valueBlock);
        sp.Children.Add(spark);
        return UiHelpers.MakeCard(_theme, sp, elevated: true, padding: 12);
    }

    private void RebuildOptionPills()
    {
        _tierPills.Children.Clear();
        foreach (MemoryTierMode mode in Enum.GetValues<MemoryTierMode>())
        {
            string label = mode switch
            {
                MemoryTierMode.Auto => "AUTO",
                MemoryTierMode.GpuOnly => "GPU_ONLY",
                MemoryTierMode.GpuRam => "GPU_RAM",
                MemoryTierMode.GpuNvme => "GPU_NVME",
                MemoryTierMode.GpuRamNvme => "GPU_RAM_NVME",
                _ => mode.ToString()
            };
            _tierPills.Children.Add(UiHelpers.MakePillButton(_theme, label, _selectedTier == mode, (_, _) =>
            {
                _selectedTier = mode;
                _ctrl.UpdateLocalEngineConfig(_selectedTier, _selectedKv, _selectedSpec, (int)_draftKSlider.Value);
                RebuildOptionPills();
                _ctrl.NotifyStatus($"Memory tier policy set to {label}");
            }));
        }

        _kvPills.Children.Clear();
        (KvCacheDType Kv, string Label)[] kvOpts =
        [
            (KvCacheDType.F16, "F16"),
            (KvCacheDType.Fp8E4M3, "FP8_E4M3 (Ada Native)"),
            (KvCacheDType.Q80, "Q8_0")
        ];
        foreach ((KvCacheDType kv, string lbl) in kvOpts)
        {
            _kvPills.Children.Add(UiHelpers.MakePillButton(_theme, lbl, _selectedKv == kv, (_, _) =>
            {
                _selectedKv = kv;
                _ctrl.UpdateLocalEngineConfig(_selectedTier, _selectedKv, _selectedSpec, (int)_draftKSlider.Value);
                RebuildOptionPills();
                _ctrl.NotifyStatus($"KV cache dtype set to {lbl}");
            }));
        }

        _specPills.Children.Clear();
        foreach (SpeculationMode sp in Enum.GetValues<SpeculationMode>())
        {
            _specPills.Children.Add(UiHelpers.MakePillButton(_theme, sp.ToString(), _selectedSpec == sp, (_, _) =>
            {
                _selectedSpec = sp;
                _ctrl.UpdateLocalEngineConfig(_selectedTier, _selectedKv, _selectedSpec, (int)_draftKSlider.Value);
                RebuildOptionPills();
                _ctrl.NotifyStatus($"Speculation mode -> {sp}");
            }));
        }
    }

    private void ApplySnapshot(TelemetrySnapshot snap)
    {
        _tokVal.Text = $"{snap.DecodeTokPerSec:0.1} tok/s";
        _vramVal.Text = $"{snap.VramUsedGiB:0.2} / {snap.VramTotalGiB:0.1} GiB";
        _nvmeVal.Text = $"{snap.NvmeBandwidthGbps:0.2} GB/s";
        _tempVal.Text = $"{snap.GpuTempC}°C · {snap.GpuUtilPct}%";

        _tokSpark.SetAccentColor(_theme.Brush("SonicSuccessBrush").Color);
        _vramSpark.SetAccentColor(_theme.Brush("SonicAccentBrush").Color);
        _nvmeSpark.SetAccentColor(_theme.Brush("SonicAccentSecondaryBrush").Color);
        _tempSpark.SetAccentColor(_theme.Brush("SonicWarningBrush").Color);

        _tokSpark.SetPoints(_ctrl.GetTokHistory(), min: 0);
        _vramSpark.SetPoints(_ctrl.GetVramHistory(), min: 0, max: Math.Max(8.0, snap.VramTotalGiB));
        _nvmeSpark.SetPoints(_ctrl.GetNvmeHistory(), min: 0);
        _tempSpark.SetPoints(_ctrl.GetTempHistory(), min: 30, max: 95);

        _vramBar.Value = snap.VramUtilizationPct;
        _kvBreakdownText.Text =
            $"L1 VRAM Pages: {snap.KvPagesVram:N0} | L2 Pinned RAM Pages: {snap.KvPagesRam:N0} ({snap.RamCacheGiB:0.2} GiB) | " +
            $"L3 NVMe Pages: {snap.KvPagesNvme:N0} | CUDA Graph Hits: {snap.CudaGraphHits:N0} | " +
            $"MTP Acceptance: {snap.MtpAcceptanceRate * 100.0:0.1}% ({snap.MtpSpeedup:0.2}x) | " +
            $"Engine: {(snap.EngineConnected ? "Live (127.0.0.1:11435)" : "Standby Preview")}";
    }

    private async Task EnsureServerAsync()
    {
        (_, string msg) = await _ctrl.Engine.EnsureServerRunningAsync(_ctrl.RepoRoot);
        _ctrl.NotifyStatus(msg);
        await _ctrl.PollBackendAsync();
    }

    private async Task PingPipeAsync()
    {
        bool ok = await SonicStudio.Core.Services.SonicEngineClient.PingNamedPipeAsync();
        _ctrl.NotifyStatus(ok ? "Named Pipe \\\\.\\pipe\\sonic-ipc -> PONG (24-byte SONC frame OK)" : "Named Pipe \\\\.\\pipe\\sonic-ipc not listening (start sonic-server.exe)");
    }

    private async Task PersistKvAsync(bool save)
    {
        (_, string msg) = await _ctrl.Engine.PersistKvPrefixAsync(save, _kvPathBox.Text);
        _ctrl.NotifyStatus(msg);
    }
}
