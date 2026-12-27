using System.Buffers.Binary;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using Xunit;

namespace SonicStudio.Tests;

public sealed class DslBenchAndCoreTests
{
    [Fact]
    public void BenchmarkMarkdownParserParsesExecutiveTableAnd3TierRows()
    {
        const string sampleMd = """
        ## 0. Executive Head-to-Head Summary (Sonic CUDA vs `llama-cpp-cuda` `b13723`)

        | Benchmark | `llama-cpp-cuda` (Default) | `llama-cpp-cuda` (PLE-CPU) | **Sonic CUDA (`sm_89`)** | Speedup vs `llama-cpp-cuda` | Notes |
        |---|---:|---:|---:|---:|---|
        | **Decode `tg128` (`FP8` vs `q8_0` KV)** (`tok/s`) | 48.59 (`q8_0` KV) | — | **59.46** (`FP8_E4M3` KV) | **1.22x (+22.4%)** | Native FP8 |
        | **MTP Aggregate Mean (`K=4`)** (`tok/s`) | 116.03 | 116.03 | **133.98** | **1.15x (+15.5%)** | Peak 4,944 MiB |

        ### 0.1 Sonic 3-Tier Memory Architecture Comparison (`sonic-bench`, Gemma 4 E4B `Q4_K`)

        | Tier Mode | `pp128` (tok/s) | `tg32` (tok/s) | Weight VRAM (MiB) | Pinned RAM (MiB) | NVMe Read (MiB) | Placement Policy |
        |---|---:|---:|---:|---:|---:|---|
        | `GPU_RAM_NVME` | 1,534.8 | **56.08** | **2,837** | **0** | 3.48 | QD=16 Direct NVMe |
        """;

        BenchmarkReport report = BenchmarkMarkdownParser.Parse(sampleMd, "## Iteration 1\n- Added CUDA Graphs\n");
        Assert.Equal(2, report.HeadToHead.Count);
        Assert.Equal(59.46, report.HeadToHead[0].SonicValue, precision: 2);
        Assert.Equal(1.22, report.HeadToHead[0].SpeedupRatio, precision: 2);
        Assert.Single(report.TierRows);
        Assert.Equal("GPU_RAM_NVME", report.TierRows[0].TierMode);
        Assert.Single(report.Iterations);
    }

    [Fact]
    public void ThemeAndDslServiceExecutesAllUiAgentCommandsAndResolvesBindings()
    {
        string repoRoot = RepoLocator.FindRepoRoot();
        ThemeAndDslService svc = new(repoRoot);
        TelemetrySnapshot tel = TelemetrySnapshot.CreateBaselinePreview();

        // 1. ui.set_theme
        UiCommandResult setTheme = svc.ExecuteUiCommand("ui.set_theme", "{\"theme_id\":\"alabaster-light\"}", tel);
        Assert.True(setTheme.Success);
        Assert.Equal("alabaster-light", svc.ActiveTheme.Id);

        // 2. ui.create_theme
        UiCommandResult createTheme = svc.ExecuteUiCommand(
            "ui.create_theme",
            "{\"id\":\"cyber-cyan\",\"name\":\"Cyber Cyan\",\"palette\":{\"accent\":\"#00F0FF\"},\"activate\":true}",
            tel);
        Assert.True(createTheme.Success);
        Assert.Equal("#00F0FF", svc.ActiveTheme.Palette.Accent);

        // 3. ui.set_layout & ui.navigate
        UiCommandResult layoutRes = svc.ExecuteUiCommand("ui.set_layout", "{\"inspector_visible\":false,\"density\":\"compact\"}", tel);
        Assert.True(layoutRes.Success);
        Assert.False(svc.Layout.InspectorVisible);

        UiCommandResult navRes = svc.ExecuteUiCommand("ui.navigate", "{\"route\":\"telemetry\"}", tel);
        Assert.True(navRes.Success);
        Assert.Equal("telemetry", navRes.NavigateToRoute);

        // 4. ui.register_panel with template bindings -> ui.inspect_tree -> ui.remove_panel
        const string panelArgs = """
        {
          "panel_id": "agent-bench-card",
          "title": "Live MTP Spotlight",
          "slot": "inspector",
          "root": {
            "kind": "card",
            "title": "Theme: {{theme.name}}",
            "children": [
              { "kind": "metric", "label": "Decode", "value": "{{telemetry.decode_tok_per_sec}}", "unit": "tok/s" },
              { "kind": "button", "label": "Run Bench", "action_id": "run_bench", "variant": "primary" }
            ]
          }
        }
        """;
        UiCommandResult reg = svc.ExecuteUiCommand("ui.register_panel", panelArgs, tel);
        Assert.True(reg.Success);

        IReadOnlyList<CustomPanelView> resolved = svc.GetResolvedPanels(tel);
        CustomPanelView? mounted = resolved.FirstOrDefault(p => p.PanelId == "agent-bench-card");
        Assert.NotNull(mounted);
        Assert.Equal("Theme: Cyber Cyan", mounted.Root.Title);

        UiCommandResult inspect = svc.ExecuteUiCommand("ui.inspect_tree", "{}", tel);
        Assert.True(inspect.Success);
        Assert.Contains("agent-bench-card", inspect.DataJson, StringComparison.Ordinal);

        UiCommandResult remove = svc.ExecuteUiCommand("ui.remove_panel", "{\"panel_id\":\"agent-bench-card\"}", tel);
        Assert.True(remove.Success);
    }

    [Fact]
    public void TokenCoalescerBatchesRapidTokenBursts()
    {
        TokenStreamCoalescer coalescer = new();
        for (int i = 0; i < 300; i++)
        {
            coalescer.Enqueue("tok");
        }
        string? batch = coalescer.DrainBatch();
        Assert.NotNull(batch);
        Assert.Equal(900, batch.Length);
        Assert.Null(coalescer.DrainBatch());
    }

    [Fact]
    public void SplitDiffParserAlignsAddedAndRemovedLines()
    {
        const string diff = """
        diff --git a/engine/src/model.cpp b/engine/src/model.cpp
        --- a/engine/src/model.cpp
        +++ b/engine/src/model.cpp
        @@ -10,3 +10,3 @@
         int a = 1;
        -int b = 2;
        +int b = 42;
         return a + b;
        """;

        IReadOnlyList<DiffFileEntry> parsed = GitWorktreeService.ParseUnifiedDiffToSplit(diff);
        Assert.Single(parsed);
        Assert.Equal(1, parsed[0].Additions);
        Assert.Equal(1, parsed[0].Deletions);
        Assert.Contains(parsed[0].Rows, r => r.LeftKind == DiffLineKind.Removed && r.RightKind == DiffLineKind.Added);
    }

    [Fact]
    public void IpcHeaderMatches24ByteSonicProtocolSpec()
    {
        byte[] hdr = SonicEngineClient.BuildIpcHeader(frameType: 20, requestId: 99, payloadLen: 512);
        Assert.Equal(24, hdr.Length);
        Assert.Equal(0x534F4E43u, BinaryPrimitives.ReadUInt32LittleEndian(hdr.AsSpan(0, 4)));
        Assert.Equal((ushort)1, BinaryPrimitives.ReadUInt16LittleEndian(hdr.AsSpan(4, 2)));
        Assert.Equal((ushort)20, BinaryPrimitives.ReadUInt16LittleEndian(hdr.AsSpan(6, 2)));
        Assert.Equal(99UL, BinaryPrimitives.ReadUInt64LittleEndian(hdr.AsSpan(8, 8)));
        Assert.Equal(512u, BinaryPrimitives.ReadUInt32LittleEndian(hdr.AsSpan(16, 4)));
    }
}
