using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Catalog;

public sealed class PirateFaceCatalogClient
{
    private readonly HttpClient _http;

    public PirateFaceCatalogClient(HttpClient http)
    {
        _http = http;
    }

    public async Task<IReadOnlyList<CatalogModel>> SearchAsync(
        string query,
        int limit = 24,
        CancellationToken ct = default)
    {
        List<CatalogModel> all = [];
        string homeJson = await _http.GetStringAsync("https://pirateface.co/api/home", ct).ConfigureAwait(false);
        all.AddRange(ParseHomeJson(homeJson));

        string trimmed = query?.Trim() ?? string.Empty;
        if (!string.IsNullOrWhiteSpace(trimmed))
        {
            if (trimmed.Contains('/', StringComparison.Ordinal))
            {
                string[] parts = trimmed.Split('/', 2, StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length == 2)
                {
                    try
                    {
                        string detailUrl = $"https://pirateface.co/api/models/{Uri.EscapeDataString(parts[0])}/{Uri.EscapeDataString(parts[1])}/detail";
                        string detailJson = await _http.GetStringAsync(detailUrl, ct).ConfigureAwait(false);
                        CatalogModel? direct = ParseDetailJson(trimmed, detailJson);
                        if (direct is not null && !all.Any(m => m.RepoId.Equals(direct.RepoId, StringComparison.OrdinalIgnoreCase)))
                        {
                            all.Insert(0, direct);
                        }
                    }
                    catch (HttpRequestException)
                    {
                        // Direct repo lookup is optional; home catalog filter still applies
                    }
                }
            }

            List<CatalogModel> filtered = all
                .Where(m => m.RepoId.Contains(trimmed, StringComparison.OrdinalIgnoreCase)
                    || m.Summary.Contains(trimmed, StringComparison.OrdinalIgnoreCase)
                    || m.Tags.Any(t => t.Contains(trimmed, StringComparison.OrdinalIgnoreCase)))
                .Take(Math.Clamp(limit, 1, 60))
                .ToList();

            if (filtered.Count > 0)
            {
                return filtered;
            }
        }

        return all.Take(Math.Clamp(limit, 1, 60)).ToList();
    }

    public async Task<IReadOnlyList<CatalogFile>> ListFilesAndSwarmsAsync(string repoId, CancellationToken ct = default)
    {
        (string owner, string name) = HuggingFaceCatalogClient.SplitRepoId(repoId);
        List<CatalogFile> files = [];

        try
        {
            string swarmsUrl = $"https://pirateface.co/api/models/{Uri.EscapeDataString(owner)}/{Uri.EscapeDataString(name)}/swarms";
            string swarmsJson = await _http.GetStringAsync(swarmsUrl, ct).ConfigureAwait(false);
            files.AddRange(ParseSwarmsJson(repoId, swarmsJson));
        }
        catch (HttpRequestException)
        {
            // Fall through to torrents query
        }

        if (files.Count == 0)
        {
            try
            {
                string torUrl = $"https://pirateface.co/api/torrents?repo={Uri.EscapeDataString(repoId)}";
                string torJson = await _http.GetStringAsync(torUrl, ct).ConfigureAwait(false);
                files.AddRange(ParseSwarmsJson(repoId, torJson));
            }
            catch (HttpRequestException)
            {
                // Return whatever was parsed
            }
        }

        return files;
    }

    public static IReadOnlyList<CatalogModel> ParseHomeJson(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        if (doc.RootElement.ValueKind != JsonValueKind.Object)
        {
            return [];
        }

        Dictionary<string, CatalogModel> dedup = new(StringComparer.OrdinalIgnoreCase);
        string[] sections = ["makers", "creator", "spotlights", "needsSeeders"];
        foreach (string sec in sections)
        {
            if (!doc.RootElement.TryGetProperty(sec, out JsonElement arr) || arr.ValueKind != JsonValueKind.Array)
            {
                continue;
            }

            foreach (JsonElement item in arr.EnumerateArray())
            {
                CatalogModel? model = ParseCardElement(item);
                if (model is not null && !dedup.ContainsKey(model.RepoId))
                {
                    dedup[model.RepoId] = model;
                }
            }
        }

        return dedup.Values.ToList();
    }

    public static CatalogModel? ParseDetailJson(string fallbackRepoId, string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement root = doc.RootElement;
        if (root.ValueKind != JsonValueKind.Object) return null;
        if (root.TryGetProperty("model", out JsonElement inner) && inner.ValueKind == JsonValueKind.Object)
        {
            root = inner;
        }
        CatalogModel? parsed = ParseCardElement(root, fallbackRepoId);
        return parsed;
    }

    public static IReadOnlyList<CatalogFile> ParseSwarmsJson(string repoId, string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement arr = doc.RootElement;
        if (arr.ValueKind == JsonValueKind.Object && arr.TryGetProperty("torrents", out JsonElement inner))
        {
            arr = inner;
        }
        if (arr.ValueKind != JsonValueKind.Array) return [];

        List<CatalogFile> files = [];
        int idx = 0;
        foreach (JsonElement swarm in arr.EnumerateArray())
        {
            idx++;
            string? magnet = HuggingFaceCatalogClient.ReadString(swarm, "magnet")
                ?? HuggingFaceCatalogClient.ReadString(swarm, "magnetUri");
            string? infohash = HuggingFaceCatalogClient.ReadString(swarm, "infohashV2")
                ?? HuggingFaceCatalogClient.ReadString(swarm, "infohash");
            string? revision = HuggingFaceCatalogClient.ReadString(swarm, "revision") ?? $"swarm-{idx}";
            long size = HuggingFaceCatalogClient.ReadLong(swarm, "sizeBytes");
            string? webSeed = ExtractWebSeedFromMagnet(magnet);

            if (swarm.TryGetProperty("files", out JsonElement swarmFiles) && swarmFiles.ValueKind == JsonValueKind.Array)
            {
                foreach (JsonElement sf in swarmFiles.EnumerateArray())
                {
                    string path = HuggingFaceCatalogClient.ReadString(sf, "path")
                        ?? HuggingFaceCatalogClient.ReadString(sf, "name")
                        ?? string.Empty;
                    if (string.IsNullOrWhiteSpace(path)) continue;
                    string fileName = Path.GetFileName(path);
                    long fsize = HuggingFaceCatalogClient.ReadLong(sf, "sizeBytes");
                    if (fsize == 0) fsize = HuggingFaceCatalogClient.ReadLong(sf, "size");
                    string? sha = HuggingFaceCatalogClient.ReadString(sf, "sha256");
                    string? url = webSeed is not null ? $"{webSeed.TrimEnd('/')}/{path.TrimStart('/')}" : null;

                    files.Add(new CatalogFile(
                        Path: path,
                        FileName: fileName,
                        SizeBytes: fsize,
                        Format: path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) ? "GGUF" : "Safetensors",
                        Quantization: VramFitCalculator.DetectQuantization(fileName),
                        Sha256: sha ?? infohash,
                        DownloadUrl: url,
                        MirrorUrl: $"https://huggingface.co/{repoId}/resolve/main/{Uri.EscapeDataString(path)}",
                        MagnetUri: magnet,
                        IsMmproj: fileName.Contains("mmproj", StringComparison.OrdinalIgnoreCase),
                        IsMtp: fileName.Contains("mtp", StringComparison.OrdinalIgnoreCase)));
                }
            }
            else if (!string.IsNullOrWhiteSpace(magnet))
            {
                string shortRev = revision.Length > 10 ? revision[..10] : revision;
                files.Add(new CatalogFile(
                    Path: $"{repoId}@{shortRev}",
                    FileName: $"Swarm {shortRev} (BitTorrent v2 + WebSeed)",
                    SizeBytes: size,
                    Format: "GGUF",
                    Quantization: "SWARM",
                    Sha256: infohash,
                    DownloadUrl: webSeed,
                    MirrorUrl: $"https://huggingface.co/{repoId}",
                    MagnetUri: magnet,
                    IsMmproj: false,
                    IsMtp: false));
            }
        }
        return files;
    }

    private static CatalogModel? ParseCardElement(JsonElement item, string? fallbackRepoId = null)
    {
        string repoId = HuggingFaceCatalogClient.ReadString(item, "id")
            ?? HuggingFaceCatalogClient.ReadString(item, "repo")
            ?? fallbackRepoId
            ?? string.Empty;
        if (string.IsNullOrWhiteSpace(repoId)) return null;

        (string owner, string name) = HuggingFaceCatalogClient.SplitRepoId(repoId);
        owner = HuggingFaceCatalogClient.ReadString(item, "author") ?? owner;
        name = HuggingFaceCatalogClient.ReadString(item, "name") ?? name;

        string task = HuggingFaceCatalogClient.ReadString(item, "task") ?? "text-generation";
        string license = HuggingFaceCatalogClient.ReadString(item, "license") ?? "unknown";
        string format = HuggingFaceCatalogClient.ReadString(item, "format") ?? "GGUF";
        long sizeBytes = HuggingFaceCatalogClient.ReadLong(item, "sizeBytes");
        if (sizeBytes == 0) sizeBytes = HuggingFaceCatalogClient.ReadLong(item, "repoBytes");
        long downloads = HuggingFaceCatalogClient.ReadLong(item, "downloads");
        long likes = HuggingFaceCatalogClient.ReadLong(item, "likes");
        int seeders = (int)HuggingFaceCatalogClient.ReadLong(item, "seed");
        int leechers = (int)HuggingFaceCatalogClient.ReadLong(item, "leech");
        string? revision = HuggingFaceCatalogClient.ReadString(item, "revision");
        bool hfBacked = HuggingFaceCatalogClient.ReadBool(item, "hfBacked");

        string health = seeders >= 10 ? "immortal" : (seeders >= 2 ? "healthy" : "endangered");
        string? webSeedBase = !string.IsNullOrWhiteSpace(revision)
            ? $"https://pirateface.co/api/ws/{repoId}/{revision}/"
            : null;

        List<string> tags = [task, format.ToLowerInvariant()];
        if (hfBacked) tags.Add("hf-backed");

        bool isGemma4 = VramFitCalculator.IsGemma4Repo(repoId, tags);
        HardwareFitEstimate fit = VramFitCalculator.Estimate(sizeBytes, isGemma4PleModel: isGemma4);

        return new CatalogModel(
            Id: $"pirateface:{repoId}",
            Source: CatalogSource.PirateFace,
            RepoId: repoId,
            Owner: owner,
            Name: name,
            Summary: $"{task} · {seeders} seeders / {leechers} leechers · {(hfBacked ? "HF+Swarm" : "Direct Swarm")}",
            License: license,
            TotalSizeBytes: sizeBytes,
            Downloads: downloads,
            Likes: likes,
            Tags: tags,
            Formats: [format],
            Files: [],
            Fit: fit,
            SeederCount: seeders,
            SwarmHealth: health,
            WebSeedBaseUrl: webSeedBase,
            VerificationStatus: hfBacked ? "hf-provenance" : "swarm-hash",
            WebUrl: $"https://pirateface.co/models/{repoId}");
    }

    private static string? ExtractWebSeedFromMagnet(string? magnet)
    {
        if (string.IsNullOrWhiteSpace(magnet)) return null;
        int idx = magnet.IndexOf("&ws=", StringComparison.OrdinalIgnoreCase);
        if (idx < 0) return null;
        string tail = magnet[(idx + 4)..];
        int amp = tail.IndexOf('&', StringComparison.Ordinal);
        string raw = amp >= 0 ? tail[..amp] : tail;
        return Uri.UnescapeDataString(raw);
    }
}
