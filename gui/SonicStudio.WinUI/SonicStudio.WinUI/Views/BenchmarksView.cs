using System.Diagnostics;
using System.Text;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// A/B Benchmark Arena (Sonic CUDA vs llama-cpp-cuda):
/// dynamically parses docs/BENCHMARKS.md and docs/OPTIMIZATION_LOG.md,
/// renders proportional horizontal speedup bars + 3-tier table + live scripts/run-benchmarks.ps1 runner.
/// </summary>
public sealed class BenchmarksView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly StackPanel _rowsPanel;
    private readonly StackPanel _tiersPanel;
    private readonly StackPanel _iterationsPanel;
    private readonly TextBlock _liveOutputBox;
    private readonly Button _runBenchBtn;

    private bool _running;

    public BenchmarksView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        ScrollViewer scroll = new();
        StackPanel root = new() { Spacing = 14, Padding = new Thickness(20, 14, 20, 20) };

        // Header + Run Live Benchmarks button
        Grid hdr = new() { ColumnSpacing = 8 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "A/B Benchmark Arena (Sonic CUDA vs llama-cpp-cuda)",
            "Live parsed directly from docs/BENCHMARKS.md + docs/OPTIMIZATION_LOG.md on disk — zero hardcoded stale numbers"));

        StackPanel btns = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        btns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Reload Docs", (_, _) =>
        {
            _ctrl.RefreshBenchmarks();
            RenderReport();
            _ctrl.NotifyStatus("Reloaded docs/BENCHMARKS.md + docs/OPTIMIZATION_LOG.md");
        }));
        _runBenchBtn = UiHelpers.MakePrimaryButton(_theme, "Run scripts/run-benchmarks.ps1", (_, _) => _ = RunLiveBenchmarksAsync());
        btns.Children.Add(_runBenchBtn);
        Grid.SetColumn(btns, 1);
        hdr.Children.Add(btns);
        root.Children.Add(hdr);

        // Head-to-Head Comparison Table + Visual Speedup Bars
        _rowsPanel = new StackPanel { Spacing = 8 };
        root.Children.Add(UiHelpers.MakeCard(_theme, _rowsPanel, elevated: true, padding: 14));

        // 3-Tier Memory Table
        _tiersPanel = new StackPanel { Spacing = 6 };
        root.Children.Add(UiHelpers.MakeCard(_theme, _tiersPanel, elevated: false, padding: 14));

        // Live Benchmark Runner Console
        StackPanel runPanel = new() { Spacing = 6 };
        runPanel.Children.Add(new TextBlock { Text = "Live Benchmark Runner Output", FontSize = 13.5, FontWeight = FontWeights.SemiBold, Foreground = _theme.Brush("SonicTextBrush") });
        _liveOutputBox = new TextBlock
        {
            Text = "Ready. Click 'Run scripts/run-benchmarks.ps1' to execute Sonic CUDA benchmarks against cached llama-cpp-cuda baseline.",
            FontFamily = UiHelpers.MonoFont,
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        };
        runPanel.Children.Add(new Border
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(6),
            Padding = new Thickness(10),
            MaxHeight = 200,
            Child = new ScrollViewer { Content = _liveOutputBox }
        });
        root.Children.Add(UiHelpers.MakeCard(_theme, runPanel, elevated: false, padding: 12));

        // Optimization Log Highlights
        _iterationsPanel = new StackPanel { Spacing = 6 };
        root.Children.Add(UiHelpers.MakeCard(_theme, _iterationsPanel, elevated: false, padding: 12));

        scroll.Content = root;
        Content = scroll;

        RenderReport();
    }

    private void RenderReport()
    {
        BenchmarkReport rep = _ctrl.Benchmarks;

        _rowsPanel.Children.Clear();
        _rowsPanel.Children.Add(new TextBlock
        {
            Text = $"Executive Head-to-Head ({rep.HeadToHead.Count} measured benchmarks · source: {Path.GetFileName(rep.SourcePath)})",
            FontSize = 15,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });

        foreach (BenchmarkRow r in rep.HeadToHead)
        {
            StackPanel card = new() { Spacing = 4 };
            Grid line = new() { ColumnSpacing = 10 };
            line.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(2.0, GridUnitType.Star) });
            line.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.2, GridUnitType.Star) });
            line.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.2, GridUnitType.Star) });
            line.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            line.Children.Add(new TextBlock
            {
                Text = r.Benchmark,
                FontSize = 13,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextWrapping = TextWrapping.Wrap
            });

            TextBlock llamaTxt = new()
            {
                Text = $"llama-cpp: {r.LlamaDefault}",
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            };
            Grid.SetColumn(llamaTxt, 1);
            line.Children.Add(llamaTxt);

            TextBlock sonicTxt = new()
            {
                Text = $"Sonic: {r.SonicCuda}",
                FontSize = 12.5,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicSuccessBrush")
            };
            Grid.SetColumn(sonicTxt, 2);
            line.Children.Add(sonicTxt);

            Border badge = UiHelpers.MakeBadge(_theme, string.IsNullOrWhiteSpace(r.SpeedupText) ? "Measured" : r.SpeedupText, r.SpeedupRatio >= 1.0 ? "success" : "accent");
            Grid.SetColumn(badge, 3);
            line.Children.Add(badge);

            card.Children.Add(line);

            if (r.SpeedupRatio > 0)
            {
                double pct = Math.Clamp(r.SpeedupRatio / Math.Max(2.5, r.SpeedupRatio) * 100.0, 12.0, 100.0);
                card.Children.Add(new ProgressBar
                {
                    Minimum = 0,
                    Maximum = 100,
                    Value = pct,
                    Height = 5,
                    Foreground = _theme.Brush("SonicSuccessBrush")
                });
            }

            if (!string.IsNullOrWhiteSpace(r.Notes))
            {
                card.Children.Add(new TextBlock
                {
                    Text = r.Notes,
                    FontSize = 11,
                    Foreground = _theme.Brush("SonicTextMutedBrush"),
                    TextWrapping = TextWrapping.Wrap
                });
            }

            _rowsPanel.Children.Add(new Border
            {
                Background = _theme.Brush("SonicCodeBgBrush"),
                BorderBrush = _theme.Brush("SonicBorderBrush"),
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(6),
                Padding = new Thickness(10, 8, 10, 8),
                Child = card
            });
        }

        // 3-Tier Memory Rows
        _tiersPanel.Children.Clear();
        _tiersPanel.Children.Add(new TextBlock
        {
            Text = "Sonic 3-Tier Memory Architecture Verification (RTX 4060 8 GB)",
            FontSize = 14.5,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });

        foreach (TierBenchmarkRow t in rep.TierRows)
        {
            Grid g = new() { ColumnSpacing = 10 };
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(160) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(110) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(110) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(120) });
            g.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            g.Children.Add(UiHelpers.MakeBadge(_theme, t.TierMode, "accent"));
            TextBlock pp = new() { Text = $"pp128: {t.Pp128}", FontSize = 12, VerticalAlignment = VerticalAlignment.Center, Foreground = _theme.Brush("SonicTextBrush") };
            TextBlock tg = new() { Text = $"tg32: {t.Tg32}", FontSize = 12, FontWeight = FontWeights.SemiBold, VerticalAlignment = VerticalAlignment.Center, Foreground = _theme.Brush("SonicSuccessBrush") };
            TextBlock vr = new() { Text = $"VRAM: {t.WeightVramMiB} MiB", FontSize = 12, VerticalAlignment = VerticalAlignment.Center, Foreground = _theme.Brush("SonicTextMutedBrush") };
            TextBlock pol = new() { Text = t.Policy, FontSize = 11.5, VerticalAlignment = VerticalAlignment.Center, Foreground = _theme.Brush("SonicTextMutedBrush"), TextWrapping = TextWrapping.Wrap };

            Grid.SetColumn(pp, 1); g.Children.Add(pp);
            Grid.SetColumn(tg, 2); g.Children.Add(tg);
            Grid.SetColumn(vr, 3); g.Children.Add(vr);
            Grid.SetColumn(pol, 4); g.Children.Add(pol);
            _tiersPanel.Children.Add(g);
        }

        // Optimization Log
        _iterationsPanel.Children.Clear();
        _iterationsPanel.Children.Add(new TextBlock
        {
            Text = $"Optimization Log Highlights ({rep.Iterations.Count} recorded iterations)",
            FontSize = 14,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });

        foreach (OptimizationIteration it in rep.Iterations.TakeLast(6).Reverse())
        {
            _iterationsPanel.Children.Add(new TextBlock
            {
                Text = $"• {it.Title} — {it.Summary}",
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                TextWrapping = TextWrapping.Wrap
            });
        }
    }

    private async Task RunLiveBenchmarksAsync()
    {
        if (_running) return;
        string script = Path.Combine(_ctrl.RepoRoot, "scripts", "run-benchmarks.ps1");
        if (!File.Exists(script))
        {
            _liveOutputBox.Text = $"Benchmark script not found at {script}";
            return;
        }

        _running = true;
        _runBenchBtn.IsEnabled = false;
        StringBuilder sb = new();
        sb.AppendLine($"$ powershell -NoProfile -ExecutionPolicy Bypass -File \"{script}\" -Target sonic -ReuseLlamaBaseline");
        _liveOutputBox.Text = sb.ToString();

        await Task.Run(() =>
        {
            ProcessStartInfo psi = new()
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -ExecutionPolicy Bypass -File \"{script}\" -Target sonic -ReuseLlamaBaseline",
                WorkingDirectory = _ctrl.RepoRoot,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using Process? p = Process.Start(psi);
            if (p is null) return;

            p.OutputDataReceived += (_, e) =>
            {
                if (e.Data is null) return;
                lock (sb) { sb.AppendLine(e.Data); }
                DispatcherQueue.TryEnqueue(() => _liveOutputBox.Text = sb.ToString());
            };
            p.ErrorDataReceived += (_, e) =>
            {
                if (e.Data is null) return;
                lock (sb) { sb.AppendLine("[stderr] " + e.Data); }
                DispatcherQueue.TryEnqueue(() => _liveOutputBox.Text = sb.ToString());
            };

            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            p.WaitForExit();
            lock (sb) { sb.AppendLine($"\n[Exited with code {p.ExitCode}]"); }
        });

        _liveOutputBox.Text = sb.ToString();
        _ctrl.RefreshBenchmarks();
        RenderReport();
        _running = false;
        _runBenchBtn.IsEnabled = true;
        _ctrl.NotifyStatus("Benchmark run completed and docs reloaded");
    }
}
