using SonicStudio.Core.Models;

namespace SonicStudio.Core.Catalog;

public sealed class LocalModelScanner
{
    public static IReadOnlyList<string> GetDefaultDirectories()
    {
        List<string> dirs =
        [
            @"C:\Users\mah\GUFFs",
            @"D:\Huihui-gemma-4-E4B-it-qat",
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".sonic", "models")
        ];
        return dirs;
    }

    public static IReadOnlyList<CatalogModel> ScanDirectories(
        IEnumerable<string> directories,
        double targetVramGiB = VramFitCalculator.DefaultRtx4060VramGiB)
    {
        Dictionary<string, List<FileInfo>> byDirectory = new(StringComparer.OrdinalIgnoreCase);

        foreach (string rawDir in directories.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            if (string.IsNullOrWhiteSpace(rawDir) || !Directory.Exists(rawDir))
            {
                continue;
            }

            try
            {
                EnumerationOptions opts = new()
                {
                    RecurseSubdirectories = true,
                    IgnoreInaccessible = true,
                    MaxRecursionDepth = 4
                };

                foreach (string file in Directory.EnumerateFiles(rawDir, "*.*", opts))
                {
                    if (!file.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)
                        && !file.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }

                    string? dir = Path.GetDirectoryName(file);
                    if (string.IsNullOrWhiteSpace(dir)) continue;

                    if (!byDirectory.TryGetValue(dir, out List<FileInfo>? list))
                    {
                        list = [];
                        byDirectory[dir] = list;
                    }
                    list.Add(new FileInfo(file));
                }
            }
            catch (IOException)
            {
                // Skip unreadable directories gracefully
            }
            catch (UnauthorizedAccessException)
            {
                // Skip restricted directories gracefully
            }
        }

        List<CatalogModel> models = [];
        foreach ((string dir, List<FileInfo> files) in byDirectory)
        {
            FileInfo? mmproj = files.FirstOrDefault(f =>
                f.Name.Contains("mmproj", StringComparison.OrdinalIgnoreCase));
            FileInfo? mtp = files.FirstOrDefault(f =>
                f.Name.Contains("mtp", StringComparison.OrdinalIgnoreCase)
                || f.Name.Contains("assistant", StringComparison.OrdinalIgnoreCase));

            List<FileInfo> mainCandidates = files
                .Where(f => f != mmproj && f != mtp)
                .OrderByDescending(f => f.Length)
                .ToList();

            if (mainCandidates.Count == 0 && files.Count > 0)
            {
                mainCandidates = [files[0]];
            }

            if (mainCandidates.Count == 0) continue;

            // Group sharded safetensors together, or list each main GGUF
            bool hasSafetensors = mainCandidates.Any(f =>
                f.Extension.Equals(".safetensors", StringComparison.OrdinalIgnoreCase));
            bool hasGguf = mainCandidates.Any(f =>
                f.Extension.Equals(".gguf", StringComparison.OrdinalIgnoreCase));

            string folderName = new DirectoryInfo(dir).Name;
            FileInfo primary = mainCandidates[0];
            long mainBytes = hasSafetensors && !hasGguf
                ? mainCandidates.Sum(f => f.Length)
                : primary.Length;

            List<CatalogFile> catalogFiles = files
                .OrderBy(f => f == mmproj || f == mtp ? 1 : 0)
                .ThenByDescending(f => f.Length)
                .Select(f => new CatalogFile(
                    Path: f.FullName,
                    FileName: f.Name,
                    SizeBytes: f.Length,
                    Format: f.Extension.Equals(".gguf", StringComparison.OrdinalIgnoreCase) ? "GGUF" : "Safetensors",
                    Quantization: VramFitCalculator.DetectQuantization(f.Name),
                    Sha256: null,
                    DownloadUrl: f.FullName,
                    MirrorUrl: null,
                    MagnetUri: null,
                    IsMmproj: f == mmproj,
                    IsMtp: f == mtp))
                .ToList();

            List<string> formats = [];
            if (hasGguf) formats.Add("GGUF");
            if (hasSafetensors) formats.Add("Safetensors");

            List<string> tags = ["local", VramFitCalculator.DetectQuantization(primary.Name)];
            if (mmproj is not null) tags.Add("vision+audio");
            if (mtp is not null) tags.Add("mtp-drafter");

            bool isGemma4 = VramFitCalculator.IsGemma4Repo(folderName, tags)
                || VramFitCalculator.IsGemma4Repo(primary.Name, tags);
            HardwareFitEstimate fit = VramFitCalculator.Estimate(
                mainBytes,
                targetVramGiB,
                isGemma4PleModel: isGemma4,
                mmprojBytes: mmproj?.Length ?? 0,
                mtpBytes: mtp?.Length ?? 0);

            string companions = string.Join(" + ", new[]
            {
                VramFitCalculator.DetectQuantization(primary.Name),
                mmproj is not null ? $"mmproj ({CatalogFile.FormatBytes(mmproj.Length)})" : null,
                mtp is not null ? $"MTP ({CatalogFile.FormatBytes(mtp.Length)})" : null
            }.Where(s => !string.IsNullOrWhiteSpace(s)));

            models.Add(new CatalogModel(
                Id: $"local:{dir}",
                Source: CatalogSource.LocalDisk,
                RepoId: folderName,
                Owner: Path.GetPathRoot(dir)?.TrimEnd('\\') ?? "Local",
                Name: folderName,
                Summary: $"{companions} · {dir}",
                License: "Local",
                TotalSizeBytes: mainBytes + (mmproj?.Length ?? 0) + (mtp?.Length ?? 0),
                Downloads: 0,
                Likes: 0,
                Tags: tags,
                Formats: formats,
                Files: catalogFiles,
                Fit: fit,
                LocalDirectoryPath: dir,
                PrimaryModelFilePath: primary.FullName,
                MmprojFilePath: mmproj?.FullName,
                MtpFilePath: mtp?.FullName,
                VerificationStatus: "local-disk"));
        }

        return models.OrderBy(m => m.LocalDirectoryPath, StringComparer.OrdinalIgnoreCase).ToList();
    }
}
