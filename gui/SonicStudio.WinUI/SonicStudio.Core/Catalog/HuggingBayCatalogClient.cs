using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Catalog;

public sealed class HuggingBayCatalogClient
{
    private readonly HttpClient _http;

    public HuggingBayCatalogClient(HttpClient http)
    {
        _http = http;
    }

    public async Task<IReadOnlyList<CatalogModel>> SearchAsync(
        string query,
        int limit = 24,
        CancellationToken ct = default)
    {
        string q = Uri.EscapeDataString(string.IsNullOrWhiteSpace(query) ? "gguf" : query.Trim());
        string url = $"https://huggingbay.xyz/api/v1/search?q={q}&limit={Math.Clamp(limit, 1, 60)}";
        string json = await _http.GetStringAsync(url, ct).ConfigureAwait(false);
        return ParseSearchJson(json);
    }

    public async Task<IReadOnlyList<CatalogFile>> GetDownloadPlanFilesAsync(
        string artifactId,
        string repoId,
        CancellationToken ct = default)
    {
        string url = $"https://huggingbay.xyz/api/v1/artifacts/{Uri.EscapeDataString(artifactId)}/download-plan";
        string json = await _http.GetStringAsync(url, ct).ConfigureAwait(false);
        return ParseDownloadPlanJson(repoId, json);
    }

    public static IReadOnlyList<CatalogModel> ParseSearchJson(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        if (!doc.RootElement.TryGetProperty("rows", out JsonElement rows) || rows.ValueKind != JsonValueKind.Array)
        {
            return [];
        }

        List<CatalogModel> models = [];
        foreach (JsonElement row in rows.EnumerateArray())
        {
            string artifactId = HuggingFaceCatalogClient.ReadString(row, "id") ?? string.Empty;
            string repoId = HuggingFaceCatalogClient.ReadString(row, "repo") ?? string.Empty;
            if (string.IsNullOrWhiteSpace(repoId)) continue;

            (string owner, string name) = HuggingFaceCatalogClient.SplitRepoId(repoId);
            owner = HuggingFaceCatalogClient.ReadString(row, "owner") ?? owner;
            name = HuggingFaceCatalogClient.ReadString(row, "name") ?? name;

            string summary = HuggingFaceCatalogClient.ReadString(row, "summary")
                ?? HuggingFaceCatalogClient.ReadString(row, "modelSummary")
                ?? "HuggingBay verified mirror";
            string license = HuggingFaceCatalogClient.ReadString(row, "licenseLabel")
                ?? HuggingFaceCatalogClient.ReadString(row, "license")
                ?? "unknown";
            string verification = HuggingFaceCatalogClient.ReadString(row, "verificationStatus") ?? "unverified";
            string scan = HuggingFaceCatalogClient.ReadString(row, "scanStatus") ?? "pending";
            string? webUrl = HuggingFaceCatalogClient.ReadString(row, "webUrl");

            long sizeBytes = HuggingFaceCatalogClient.ReadLong(row, "defaultDownloadBytes");
            if (sizeBytes == 0) sizeBytes = HuggingFaceCatalogClient.ReadLong(row, "sizeBytes");
            long downloads = HuggingFaceCatalogClient.ReadLong(row, "downloadCount");
            long stars = HuggingFaceCatalogClient.ReadLong(row, "stars");

            List<string> tags = HuggingFaceCatalogClient.ReadStringArray(row, "tags");
            List<string> formats = HuggingFaceCatalogClient.ReadStringArray(row, "formats");
            if (formats.Count == 0) formats.Add("GGUF");

            bool isGemma4 = VramFitCalculator.IsGemma4Repo(repoId, tags);
            HardwareFitEstimate fit = VramFitCalculator.Estimate(sizeBytes, isGemma4PleModel: isGemma4);

            models.Add(new CatalogModel(
                Id: $"huggingbay:{artifactId}",
                Source: CatalogSource.HuggingBay,
                RepoId: repoId,
                Owner: owner,
                Name: name,
                Summary: summary,
                License: license,
                TotalSizeBytes: sizeBytes,
                Downloads: downloads,
                Likes: stars,
                Tags: tags,
                Formats: formats,
                Files: [],
                Fit: fit,
                WebSeedBaseUrl: $"https://hf.huggingbay.xyz/{repoId}/resolve/main/",
                VerificationStatus: verification,
                ScanStatus: scan,
                ArtifactId: artifactId,
                WebUrl: webUrl ?? $"https://huggingbay.xyz/models/{repoId}"));
        }

        return models;
    }

    public static IReadOnlyList<CatalogFile> ParseDownloadPlanJson(string repoId, string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object) return [];

        Dictionary<string, CatalogFile> files = new(StringComparer.OrdinalIgnoreCase);

        if (root.TryGetProperty("recommendedFile", out JsonElement rec) && rec.ValueKind == JsonValueKind.Object)
        {
            CatalogFile? f = ParseFileNode(repoId, rec);
            if (f is not null) files[f.Path] = f;
        }

        foreach (string listKey in new[] { "files", "downloadFiles", "artifacts", "candidates" })
        {
            if (root.TryGetProperty(listKey, out JsonElement arr) && arr.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement el in arr.EnumerateArray())
                {
                    CatalogFile? f = ParseFileNode(repoId, el);
                    if (f is not null && !files.ContainsKey(f.Path))
                    {
                        files[f.Path] = f;
                    }
                }
            }
        }

        return files.Values.ToList();
    }

    private static CatalogFile? ParseFileNode(string repoId, JsonElement el)
    {
        string path = HuggingFaceCatalogClient.ReadString(el, "path")
            ?? HuggingFaceCatalogClient.ReadString(el, "file")
            ?? string.Empty;
        if (string.IsNullOrWhiteSpace(path)) return null;

        string fileName = Path.GetFileName(path);
        long size = HuggingFaceCatalogClient.ReadLong(el, "sizeBytes");
        if (size == 0) size = HuggingFaceCatalogClient.ReadLong(el, "declaredSizeBytes");
        string? sha256 = HuggingFaceCatalogClient.ReadString(el, "sha256");
        string fmt = HuggingFaceCatalogClient.ReadString(el, "format")
            ?? (path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? "GGUF" : "Safetensors");
        string? signedUrl = HuggingFaceCatalogClient.ReadString(el, "downloadUrl")
            ?? HuggingFaceCatalogClient.ReadString(el, "url")
            ?? HuggingFaceCatalogClient.ReadString(el, "signedUrl");

        string encodedPath = string.Join("/", path.Split('/').Select(Uri.EscapeDataString));
        string mirrorUrl = $"https://hf.huggingbay.xyz/{repoId}/resolve/main/{encodedPath}";
        string primaryUrl = !string.IsNullOrWhiteSpace(signedUrl) ? signedUrl : mirrorUrl;

        return new CatalogFile(
            Path: path,
            FileName: fileName,
            SizeBytes: size,
            Format: fmt.ToUpperInvariant(),
            Quantization: VramFitCalculator.DetectQuantization(fileName),
            Sha256: sha256,
            DownloadUrl: primaryUrl,
            MirrorUrl: mirrorUrl,
            MagnetUri: null,
            IsMmproj: fileName.Contains("mmproj", StringComparison.OrdinalIgnoreCase),
            IsMtp: fileName.Contains("mtp", StringComparison.OrdinalIgnoreCase));
    }
}
