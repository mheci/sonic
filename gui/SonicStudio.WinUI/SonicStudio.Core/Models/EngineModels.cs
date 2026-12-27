using System.Text.Json.Serialization;

namespace SonicStudio.Core.Models;

public enum MemoryTierMode
{
    Auto = 0,
    GpuOnly = 1,
    GpuRam = 2,
    GpuNvme = 3,
    GpuRamNvme = 4
}

public enum KvCacheDType
{
    F16 = 0,
    Fp8E4M3 = 1,
    Q80 = 2,
    Bf16 = 3
}

public enum SpeculationMode
{
    Off = 0,
    Mtp = 1,
    Tree = 2,
    Hybrid = 3
}

public sealed record TelemetrySnapshot
{
    [JsonPropertyName("timestamp_us")]
    public ulong TimestampUs { get; init; }

    [JsonPropertyName("vram_used_bytes")]
    public ulong VramUsedBytes { get; init; }

    [JsonPropertyName("vram_total_bytes")]
    public ulong VramTotalBytes { get; init; }

    [JsonPropertyName("ram_cache_bytes")]
    public ulong RamCacheBytes { get; init; }

    [JsonPropertyName("nvme_bytes_read")]
    public ulong NvmeBytesRead { get; init; }

    [JsonPropertyName("nvme_read_ops")]
    public ulong NvmeReadOps { get; init; }

    [JsonPropertyName("nvme_bandwidth_gbps")]
    public double NvmeBandwidthGbps { get; init; }

    [JsonPropertyName("prefill_tok_per_sec")]
    public double PrefillTokPerSec { get; init; }

    [JsonPropertyName("decode_tok_per_sec")]
    public double DecodeTokPerSec { get; init; }

    [JsonPropertyName("mtp_acceptance_rate")]
    public double MtpAcceptanceRate { get; init; }

    [JsonPropertyName("mtp_speedup")]
    public double MtpSpeedup { get; init; } = 1.0;

    [JsonPropertyName("kv_pages_vram")]
    public uint KvPagesVram { get; init; }

    [JsonPropertyName("kv_pages_ram")]
    public uint KvPagesRam { get; init; }

    [JsonPropertyName("kv_pages_nvme")]
    public uint KvPagesNvme { get; init; }

    [JsonPropertyName("kv_pages_total")]
    public uint KvPagesTotal { get; init; }

    [JsonPropertyName("active_sequences")]
    public uint ActiveSequences { get; init; }

    [JsonPropertyName("cuda_graph_hits")]
    public uint CudaGraphHits { get; init; }

    [JsonPropertyName("gpu_temp_c")]
    public uint GpuTempC { get; init; }

    [JsonPropertyName("gpu_util_pct")]
    public uint GpuUtilPct { get; init; }

    [JsonPropertyName("model_loaded")]
    public bool ModelLoaded { get; init; }

    [JsonPropertyName("mmproj_loaded")]
    public bool MmprojLoaded { get; init; }

    [JsonPropertyName("mtp_loaded")]
    public bool MtpLoaded { get; init; }

    public MemoryTierMode TierMode { get; init; } = MemoryTierMode.Auto;
    public KvCacheDType KvDType { get; init; } = KvCacheDType.Fp8E4M3;
    public SpeculationMode Speculation { get; init; } = SpeculationMode.Mtp;
    public int DraftDepthK { get; init; } = 4;
    public string ActiveModelName { get; init; } = "Huihui-gemma-4-E4B-it-qat (Q4_K)";
    public bool EngineConnected { get; init; }
    public bool DaemonConnected { get; init; }

    public double VramUsedGiB => VramUsedBytes / (1024.0 * 1024.0 * 1024.0);
    public double VramTotalGiB => VramTotalBytes == 0 ? 8.0 : VramTotalBytes / (1024.0 * 1024.0 * 1024.0);
    public double VramUtilizationPct => VramTotalBytes == 0 ? 0.0 : Math.Clamp((double)VramUsedBytes / VramTotalBytes * 100.0, 0.0, 100.0);
    public double RamCacheGiB => RamCacheBytes / (1024.0 * 1024.0 * 1024.0);

    public static TelemetrySnapshot CreateBaselinePreview() => new()
    {
        VramUsedBytes = 4_944UL * 1024UL * 1024UL,
        VramTotalBytes = 8_188UL * 1024UL * 1024UL,
        RamCacheBytes = 2_205UL * 1024UL * 1024UL,
        NvmeBytesRead = 128UL * 1024UL * 1024UL,
        NvmeReadOps = 32_768,
        NvmeBandwidthGbps = 2.88,
        PrefillTokPerSec = 5_848.3,
        DecodeTokPerSec = 133.98,
        MtpAcceptanceRate = 0.703,
        MtpSpeedup = 2.29,
        KvPagesVram = 1_536,
        KvPagesRam = 256,
        KvPagesNvme = 128,
        KvPagesTotal = 1_920,
        ActiveSequences = 1,
        CudaGraphHits = 12_480,
        GpuTempC = 64,
        GpuUtilPct = 88,
        ModelLoaded = true,
        MmprojLoaded = true,
        MtpLoaded = true,
        TierMode = MemoryTierMode.GpuRam,
        KvDType = KvCacheDType.Fp8E4M3,
        Speculation = SpeculationMode.Mtp,
        DraftDepthK = 4,
        ActiveModelName = "Huihui-gemma-4-E4B-it-qat-Q4_K",
        EngineConnected = false,
        DaemonConnected = false
    };
}

public sealed record LoadModelRequest(
    string ModelPath,
    string? MmprojPath,
    string? MtpPath,
    int MaxContext = 8192,
    MemoryTierMode TierMode = MemoryTierMode.Auto,
    KvCacheDType KvDType = KvCacheDType.Fp8E4M3);

public sealed record ChatAttachment(
    string Kind, // "image" | "audio"
    string FilePath,
    string DisplayName,
    long SizeBytes);

public sealed record ToolApprovalRequest(
    string Id,
    string ToolName,
    string CommandOrArgs,
    string RiskLevel,
    string Status); // "Pending" | "Approved" | "AlwaysAllowed" | "Denied"

public sealed record ChatMessageItem(
    string Id,
    string Role, // "user" | "assistant" | "system" | "tool"
    string Content,
    DateTimeOffset Timestamp,
    int TokenCount,
    bool IsPinned,
    bool IsPruned,
    string BranchId,
    IReadOnlyList<ChatAttachment>? Attachments = null,
    ToolApprovalRequest? PendingTool = null);

public sealed record ContextBucketSnapshot(
    string Key,
    string Label,
    int Tokens,
    string HexColor);

public sealed record BenchmarkRow(
    string Benchmark,
    string LlamaDefault,
    string LlamaPleCpu,
    string SonicCuda,
    string SpeedupText,
    double SonicValue,
    double LlamaValue,
    double SpeedupRatio,
    string Notes);

public sealed record TierBenchmarkRow(
    string TierMode,
    string Pp128,
    string Tg32,
    string WeightVramMiB,
    string PinnedRamMiB,
    string NvmeReadMiB,
    string Policy);

public sealed record OptimizationIteration(
    string Title,
    string Summary);

public sealed record BenchmarkReport(
    string SourcePath,
    DateTimeOffset ParsedAt,
    IReadOnlyList<BenchmarkRow> HeadToHead,
    IReadOnlyList<TierBenchmarkRow> TierRows,
    IReadOnlyList<OptimizationIteration> Iterations);
