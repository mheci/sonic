using System.Globalization;
using System.Text.RegularExpressions;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

public static partial class BenchmarkMarkdownParser
{
    [GeneratedRegex(@"\d[\d,]*\.?\d*", RegexOptions.Compiled)]
    private static partial Regex NumberRegex();

    [GeneratedRegex(@"(\d+\.?\d*)x", RegexOptions.Compiled | RegexOptions.IgnoreCase)]
    private static partial Regex SpeedupRegex();

    public static BenchmarkReport LoadFromRepoRoot(string repoRoot)
    {
        string benchPath = Path.Combine(repoRoot, "docs", "BENCHMARKS.md");
        string optPath = Path.Combine(repoRoot, "docs", "OPTIMIZATION_LOG.md");
        string benchMd = File.Exists(benchPath) ? File.ReadAllText(benchPath) : string.Empty;
        string optMd = File.Exists(optPath) ? File.ReadAllText(optPath) : string.Empty;
        return Parse(benchMd, optMd, benchPath);
    }

    public static BenchmarkReport Parse(string benchmarksMarkdown, string optimizationLogMarkdown, string sourcePath = "docs/BENCHMARKS.md")
    {
        List<BenchmarkRow> headToHead = [];
        List<TierBenchmarkRow> tiers = [];
        List<OptimizationIteration> iterations = [];

        string[] lines = benchmarksMarkdown.Split('\n');
        int section = 0; // 1 = executive summary, 2 = 3-tier
        foreach (string rawLine in lines)
        {
            string line = rawLine.Trim();
            if (line.StartsWith("## 0.", StringComparison.Ordinal) || line.Contains("Executive Head-to-Head", StringComparison.OrdinalIgnoreCase))
            {
                section = 1;
                continue;
            }
            if (line.StartsWith("### 0.1", StringComparison.Ordinal) || line.Contains("3-Tier Memory Architecture Comparison", StringComparison.OrdinalIgnoreCase))
            {
                section = 2;
                continue;
            }
            if (line.StartsWith("## 1.", StringComparison.Ordinal))
            {
                section = 0;
                continue;
            }

            if (!line.StartsWith('|') || line.StartsWith("|---", StringComparison.Ordinal) || line.StartsWith("| Benchmark", StringComparison.OrdinalIgnoreCase) || line.StartsWith("| Tier Mode", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string[] cols = line.Split('|', StringSplitOptions.TrimEntries);
            // Leading and trailing pipes produce empty strings at index 0 and ^1
            List<string> cells = cols.Skip(1).Take(Math.Max(0, cols.Length - 2)).Select(CleanMarkdown).ToList();

            if (section == 1 && cells.Count >= 6)
            {
                double llamaVal = ExtractFirstNumber(cells[1]);
                double sonicVal = ExtractFirstNumber(cells[3]);
                double speedup = ExtractSpeedup(cells[4]);
                if (speedup <= 0 && llamaVal > 0 && sonicVal > 0)
                {
                    bool isLatencyMs = cells[0].Contains("Encode", StringComparison.OrdinalIgnoreCase)
                        || cells[3].Contains("ms", StringComparison.OrdinalIgnoreCase);
                    speedup = isLatencyMs ? llamaVal / sonicVal : sonicVal / llamaVal;
                }

                headToHead.Add(new BenchmarkRow(
                    Benchmark: cells[0],
                    LlamaDefault: cells[1],
                    LlamaPleCpu: cells[2],
                    SonicCuda: cells[3],
                    SpeedupText: cells[4],
                    SonicValue: sonicVal,
                    LlamaValue: llamaVal,
                    SpeedupRatio: speedup,
                    Notes: cells[5]));
            }
            else if (section == 2 && cells.Count >= 7)
            {
                tiers.Add(new TierBenchmarkRow(
                    TierMode: cells[0],
                    Pp128: cells[1],
                    Tg32: cells[2],
                    WeightVramMiB: cells[3],
                    PinnedRamMiB: cells[4],
                    NvmeReadMiB: cells[5],
                    Policy: cells[6]));
            }
        }

        if (!string.IsNullOrWhiteSpace(optimizationLogMarkdown))
        {
            string? currentTitle = null;
            List<string> summaryLines = [];
            foreach (string raw in optimizationLogMarkdown.Split('\n'))
            {
                string trimmed = raw.Trim();
                if (trimmed.StartsWith("## ", StringComparison.Ordinal) || trimmed.StartsWith("### Iteration", StringComparison.OrdinalIgnoreCase))
                {
                    if (currentTitle is not null)
                    {
                        iterations.Add(new OptimizationIteration(currentTitle, string.Join(" ", summaryLines.Take(3))));
                    }
                    currentTitle = CleanMarkdown(trimmed.TrimStart('#', ' '));
                    summaryLines.Clear();
                }
                else if (currentTitle is not null && trimmed.StartsWith("- ", StringComparison.Ordinal))
                {
                    summaryLines.Add(CleanMarkdown(trimmed[2..]));
                }
            }
            if (currentTitle is not null)
            {
                iterations.Add(new OptimizationIteration(currentTitle, string.Join(" ", summaryLines.Take(3))));
            }
        }

        return new BenchmarkReport(sourcePath, DateTimeOffset.Now, headToHead, tiers, iterations);
    }

    private static string CleanMarkdown(string s)
    {
        return s.Replace("**", string.Empty, StringComparison.Ordinal)
            .Replace("`", string.Empty, StringComparison.Ordinal)
            .Replace("*", string.Empty, StringComparison.Ordinal)
            .Trim();
    }

    private static double ExtractFirstNumber(string text)
    {
        Match m = NumberRegex().Match(text);
        if (!m.Success) return 0.0;
        string cleaned = m.Value.Replace(",", string.Empty, StringComparison.Ordinal);
        return double.TryParse(cleaned, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) ? v : 0.0;
    }

    private static double ExtractSpeedup(string text)
    {
        Match m = SpeedupRegex().Match(text);
        if (!m.Success) return 0.0;
        return double.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double v) ? v : 0.0;
    }
}
