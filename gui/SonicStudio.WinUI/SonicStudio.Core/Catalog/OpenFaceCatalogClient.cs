using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Catalog;

public sealed class OpenFaceCatalogClient
{
    private readonly HttpClient _http;

    public OpenFaceCatalogClient(HttpClient http)
    {
        _http = http;
    }

    public async Task<IReadOnlyList<CatalogModel>> SearchAsync(
        string query,
        OpenFaceMirror mirror = OpenFaceMirror.Primary,
        int limit = 24,
        CancellationToken ct = default)
    {
        string q = Uri.EscapeDataString(query?.Trim() ?? string.Empty);
        string url = $"https://openface.co/api/v1/repos?q={q}&limit={Math.Clamp(limit, 1, 60)}";
        string json = await _http.GetStringAsync(url, ct).ConfigureAwait(false);
        return ParseReposJson(json, mirror);
    }

    public async Task<string> GetStatsSummaryAsync(CancellationToken ct = default)
    {
        string json = await _http.GetStringAsync("https://openface.co/api/v1/stats", ct).ConfigureAwait(false);
        using JsonDocument doc = JsonDocument.Parse(json);
        long repos = HuggingFaceCatalogClient.ReadLong(doc.RootElement, "total_repos");
        long seeders = HuggingFaceCatalogClient.ReadLong(doc.RootElement, "total_seeders");
        return repos > 0 ? $"OpenFace Swarm: {repos:N0} repos · {seeders:N0} seeders" : "OpenFace Swarm Online";
    }

    public static string RewriteMirrorUrl(string webSeedBase, OpenFaceMirror mirror)
    {
        if (mirror == OpenFaceMirror.Primary || string.IsNullOrWhiteSpace(webSeedBase))
        {
            return webSeedBase;
        }

        string host = mirror switch
        {
            OpenFaceMirror.Us => "us.mirror.openface.co",
            OpenFaceMirror.Nl => "nl.mirror.openface.co",
            OpenFaceMirror.Se => "se.mirror.openface.co",
            _ => "openface.co"
        };

        return webSeedBase.Replace("https://openface.co/", $"https://{host}/", StringComparison.OrdinalIgnoreCase);
    }

    public static IReadOnlyList<CatalogModel> ParseReposJson(string json, OpenFaceMirror mirror = OpenFaceMirror.Primary)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        if (!doc.RootElement.TryGetProperty("items", out JsonElement items) || items.ValueKind != JsonValueKind.Array)
        {
            return [];
        }

        List<CatalogModel> models = [];
        foreach (JsonElement item in items.EnumerateArray())
        {
            if (!item.TryGetProperty("manifest", out JsonElement manifest) || manifest.ValueKind != JsonValueKind.Object)
            {
                continue;
            }

            string repoId = HuggingFaceCatalogClient.ReadString(manifest, "repo_id") ?? string.Empty;
            if (string.IsNullOrWhiteSpace(repoId)) continue;

            (string owner, string name) = HuggingFaceCatalogClient.SplitRepoId(repoId);
            string license = HuggingFaceCatalogClient.ReadString(manifest, "license") ?? "unknown";
            long totalBytes = HuggingFaceCatalogClient.ReadLong(manifest, "total_size_bytes");
            long minQuantBytes = HuggingFaceCatalogClient.ReadLong(item, "min_quant_bytes");
            string? magnetUri = HuggingFaceCatalogClient.ReadString(manifest, "magnet_uri");
            List<string> tags = HuggingFaceCatalogClient.ReadStringArray(manifest, "tags");
            List<string> webseeds = HuggingFaceCatalogClient.ReadStringArray(manifest, "webseeds");
            string? primarySeed = webseeds.FirstOrDefault();
            string? rewrittenSeed = primarySeed is not null ? RewriteMirrorUrl(primarySeed, mirror) : null;
            string? fallbackSeed = webseeds.Skip(1).FirstOrDefault();

            int seederCount = (int)HuggingFaceCatalogClient.ReadLong(item, "seeder_count");
            if (seederCount == 0
                && item.TryGetProperty("slice_health", out JsonElement sh)
                && sh.ValueKind == JsonValueKind.Object)
            {
                seederCount = (int)HuggingFaceCatalogClient.ReadLong(sh, "full_seeders")
                    + (int)HuggingFaceCatalogClient.ReadLong(sh, "partial_seeders");
            }
            string health = HuggingFaceCatalogClient.ReadString(item, "health") ?? "unknown";
            int witnesses = (int)HuggingFaceCatalogClient.ReadLong(item, "verified_witnesses");
            bool verifiedOrg = HuggingFaceCatalogClient.ReadBool(item, "verified_org");

            List<CatalogFile> files = [];
            HashSet<string> formats = new(StringComparer.OrdinalIgnoreCase);

            if (manifest.TryGetProperty("files", out JsonElement filesEl) && filesEl.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement f in filesEl.EnumerateArray())
                {
                    string fpath = HuggingFaceCatalogClient.ReadString(f, "path") ?? string.Empty;
                    if (string.IsNullOrWhiteSpace(fpath)) continue;

                    bool isGguf = fpath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);
                    bool isSafe = fpath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);
                    if (!isGguf && !isSafe) continue;

                    string fmt = isGguf ? "GGUF" : "Safetensors";
                    formats.Add(fmt);

                    long fsize = HuggingFaceCatalogClient.ReadLong(f, "size_bytes");
                    string? sha256 = HuggingFaceCatalogClient.ReadString(f, "sha256");
                    string fileName = Path.GetFileName(fpath);
                    string? directUrl = rewrittenSeed is not null
                        ? $"{rewrittenSeed.TrimEnd('/')}/{fpath.TrimStart('/')}"
                        : null;
                    string? mirrorUrl = fallbackSeed is not null
                        ? $"{fallbackSeed.TrimEnd('/')}/{fpath.TrimStart('/')}"
                        : null;

                    files.Add(new CatalogFile(
                        Path: fpath,
                        FileName: fileName,
                        SizeBytes: fsize,
                        Format: fmt,
                        Quantization: VramFitCalculator.DetectQuantization(fileName),
                        Sha256: sha256,
                        DownloadUrl: directUrl,
                        MirrorUrl: mirrorUrl,
                        MagnetUri: magnetUri,
                        IsMmproj: fileName.Contains("mmproj", StringComparison.OrdinalIgnoreCase),
                        IsMtp: fileName.Contains("mtp", StringComparison.OrdinalIgnoreCase)));
                }
            }

            if (formats.Count == 0)
            {
                formats.Add(tags.Any(t => t.Equals("gguf", StringComparison.OrdinalIgnoreCase)) ? "GGUF" : "Safetensors");
            }

            long fitBasisBytes = minQuantBytes > 0
                ? minQuantBytes
                : (files.FirstOrDefault(f => !f.IsMmproj && !f.IsMtp)?.SizeBytes ?? totalBytes);
            bool isGemma4 = VramFitCalculator.IsGemma4Repo(repoId, tags);
            HardwareFitEstimate fit = VramFitCalculator.Estimate(fitBasisBytes, isGemma4PleModel: isGemma4);

            models.Add(new CatalogModel(
                Id: $"openface:{repoId}",
                Source: CatalogSource.OpenFace,
                RepoId: repoId,
                Owner: owner,
                Name: name,
                Summary: $"Swarm: {health} · {seederCount} seeders · {witnesses} witness(es) · BEP-19 WebSeed",
                License: license,
                TotalSizeBytes: totalBytes > 0 ? totalBytes : fitBasisBytes,
                Downloads: seederCount,
                Likes: witnesses,
                Tags: tags,
                Formats: formats.ToList(),
                Files: files,
                Fit: fit,
                SeederCount: seederCount,
                SwarmHealth: health,
                VerifiedWitnesses: witnesses,
                VerifiedOrg: verifiedOrg,
                MagnetUri: magnetUri,
                WebSeedBaseUrl: rewrittenSeed,
                VerificationStatus: witnesses > 0 ? "witness-verified" : "unverified",
                WebUrl: $"https://openface.co/models/{repoId}"));
        }

        return models;
    }
}
