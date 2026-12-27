using System.Globalization;

namespace SonicStudio.Core.Models;

public enum CatalogSource
{
    All,
    HuggingFace,
    OpenFace,
    PirateFace,
    HuggingBay,
    LocalDisk
}

public enum ModelFormatFilter
{
    All,
    Gguf,
    Safetensors,
    Q4K,
    Q6K,
    Q80,
    Bf16,
    VisionMmproj,
    Mtp
}

public enum VramFitTier
{
    GpuOnly,
    GpuPlusRam,
    GpuPlusNvme,
    ExceedsBudget
}

public enum OpenFaceMirror
{
    Primary,
    Us,
    Nl,
    Se
}

public sealed record HardwareFitEstimate(
    VramFitTier Tier,
    string BadgeText,
    string DetailText,
    double EstimatedWeightGiB,
    double EstimatedKvGiB,
    double TargetVramGiB);

public sealed record CatalogFile(
    string Path,
    string FileName,
    long SizeBytes,
    string Format,
    string Quantization,
    string? Sha256,
    string? DownloadUrl,
    string? MirrorUrl,
    string? MagnetUri,
    bool IsMmproj,
    bool IsMtp)
{
    public string SizeDisplay => FormatBytes(SizeBytes);

    public static string FormatBytes(long bytes)
    {
        if (bytes <= 0) return "—";
        const double k = 1024.0;
        if (bytes >= k * k * k) return $"{bytes / (k * k * k):0.00} GiB";
        if (bytes >= k * k) return $"{bytes / (k * k):0.0} MiB";
        if (bytes >= k) return $"{bytes / k:0.0} KiB";
        return $"{bytes} B";
    }
}

public sealed record CatalogModel(
    string Id,
    CatalogSource Source,
    string RepoId,
    string Owner,
    string Name,
    string Summary,
    string License,
    long TotalSizeBytes,
    long Downloads,
    long Likes,
    IReadOnlyList<string> Tags,
    IReadOnlyList<string> Formats,
    IReadOnlyList<CatalogFile> Files,
    HardwareFitEstimate Fit,
    string? LocalDirectoryPath = null,
    string? PrimaryModelFilePath = null,
    string? MmprojFilePath = null,
    string? MtpFilePath = null,
    int? SeederCount = null,
    string? SwarmHealth = null,
    int? VerifiedWitnesses = null,
    bool VerifiedOrg = false,
    string? MagnetUri = null,
    string? WebSeedBaseUrl = null,
    string? VerificationStatus = null,
    string? ScanStatus = null,
    string? ArtifactId = null,
    string? WebUrl = null)
{
    public string SourceBadge => Source switch
    {
        CatalogSource.HuggingFace => "Hugging Face",
        CatalogSource.OpenFace => "OpenFace",
        CatalogSource.PirateFace => "PirateFace",
        CatalogSource.HuggingBay => "HuggingBay",
        CatalogSource.LocalDisk => "Local Disk",
        _ => "Catalog"
    };

    public string SizeDisplay => CatalogFile.FormatBytes(TotalSizeBytes);
    public bool HasMmproj => !string.IsNullOrWhiteSpace(MmprojFilePath) || Files.Any(f => f.IsMmproj);
    public bool HasMtp => !string.IsNullOrWhiteSpace(MtpFilePath) || Files.Any(f => f.IsMtp);
}

public enum DownloadState
{
    Queued,
    Downloading,
    Paused,
    VerifyingSha256,
    Completed,
    Failed,
    Canceled
}

public sealed record DownloadTaskSnapshot(
    string Id,
    string RepoId,
    string FileName,
    string SourceUrl,
    string DestinationPath,
    string? ExpectedSha256,
    long BytesDownloaded,
    long TotalBytes,
    double SpeedMBps,
    double EtaSeconds,
    int Connections,
    DownloadState State,
    bool? Sha256Verified,
    string? ErrorMessage)
{
    public double ProgressPct => TotalBytes > 0
        ? Math.Clamp((double)BytesDownloaded / TotalBytes * 100.0, 0.0, 100.0)
        : 0.0;

    public string ProgressDisplay =>
        $"{CatalogFile.FormatBytes(BytesDownloaded)} / {CatalogFile.FormatBytes(TotalBytes)} ({ProgressPct:0.0}%)";

    public string SpeedDisplay => SpeedMBps > 0.01 ? $"{SpeedMBps:0.0} MB/s" : "—";

    public string EtaDisplay => EtaSeconds > 0 && EtaSeconds < 86400 * 7
        ? TimeSpan.FromSeconds(EtaSeconds).ToString(@"mm\:ss", CultureInfo.InvariantCulture)
        : "—";
}
