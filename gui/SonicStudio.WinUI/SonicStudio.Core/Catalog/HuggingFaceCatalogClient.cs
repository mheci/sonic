using System.Net.Http.Headers;
using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Catalog;

public sealed class HuggingFaceCatalogClient
{
    private readonly HttpClient _http;

    public HuggingFaceCatalogClient(HttpClient http)
    {
        _http = http;
    }

    public async Task<IReadOnlyList<CatalogModel>> SearchAsync(
        string query,
        int limit = 24,
        CancellationToken ct = default)
    {
        string encoded = Uri.EscapeDataString(string.IsNullOrWhiteSpace(query) ? "gguf" : query.Trim());
        string url = $"https://huggingface.co/api/models?search={encoded}&limit={Math.Clamp(limit, 1, 60)}&sort=downloads&direction=-1";
        using HttpRequestMessage req = new(HttpMethod.Get, url);
        ApplyAuth(req);
        using HttpResponseMessage resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();
        string json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        return ParseSearchJson(json);
    }

    public async Task<IReadOnlyList<CatalogFile>> ListFilesAsync(string repoId, CancellationToken ct = default)
    {
        string url = $"https://huggingface.co/api/models/{repoId}/tree/main?recursive=true";
        using HttpRequestMessage req = new(HttpMethod.Get, url);
        ApplyAuth(req);
        using HttpResponseMessage resp = await _http.SendAsync(req, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();
        string json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        return ParseTreeJson(repoId, json);
    }

    private static void ApplyAuth(HttpRequestMessage req)
    {
        string? token = Environment.GetEnvironmentVariable("HF_TOKEN");
        if (!string.IsNullOrWhiteSpace(token))
        {
            req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token.Trim());
        }
    }

    public static IReadOnlyList<CatalogModel> ParseSearchJson(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        if (doc.RootElement.ValueKind != JsonValueKind.Array)
        {
            return [];
        }

        List<CatalogModel> models = [];
        foreach (JsonElement item in doc.RootElement.EnumerateArray())
        {
            string repoId = ReadString(item, "id") ?? ReadString(item, "modelId") ?? string.Empty;
            if (string.IsNullOrWhiteSpace(repoId)) continue;

            (string owner, string name) = SplitRepoId(repoId);
            long downloads = ReadLong(item, "downloads");
            long likes = ReadLong(item, "likes");
            string pipeline = ReadString(item, "pipeline_tag") ?? "text-generation";
            List<string> tags = ReadStringArray(item, "tags");
            string license = tags.FirstOrDefault(t => t.StartsWith("license:", StringComparison.OrdinalIgnoreCase))
                ?.Substring("license:".Length) ?? "unknown";

            List<string> formats = [];
            if (tags.Any(t => t.Equals("gguf", StringComparison.OrdinalIgnoreCase)) || repoId.Contains("gguf", StringComparison.OrdinalIgnoreCase))
            {
                formats.Add("GGUF");
            }
            if (tags.Any(t => t.Equals("safetensors", StringComparison.OrdinalIgnoreCase)) || formats.Count == 0)
            {
                formats.Add("Safetensors");
            }

            bool isGemma4 = VramFitCalculator.IsGemma4Repo(repoId, tags);
            long estimatedBytes = EstimateSizeFromName(repoId);
            HardwareFitEstimate fit = VramFitCalculator.Estimate(estimatedBytes, isGemma4PleModel: isGemma4);

            models.Add(new CatalogModel(
                Id: $"hf:{repoId}",
                Source: CatalogSource.HuggingFace,
                RepoId: repoId,
                Owner: owner,
                Name: name,
                Summary: $"{pipeline} · {string.Join(", ", tags.Take(5))}",
                License: license,
                TotalSizeBytes: estimatedBytes,
                Downloads: downloads,
                Likes: likes,
                Tags: tags,
                Formats: formats,
                Files: [],
                Fit: fit,
                WebUrl: $"https://huggingface.co/{repoId}"));
        }
        return models;
    }

    public static IReadOnlyList<CatalogFile> ParseTreeJson(string repoId, string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        if (doc.RootElement.ValueKind != JsonValueKind.Array)
        {
            return [];
        }

        List<CatalogFile> files = [];
        foreach (JsonElement entry in doc.RootElement.EnumerateArray())
        {
            string type = ReadString(entry, "type") ?? "file";
            if (!type.Equals("file", StringComparison.OrdinalIgnoreCase)) continue;

            string path = ReadString(entry, "path") ?? string.Empty;
            if (string.IsNullOrWhiteSpace(path)) continue;

            bool isGguf = path.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase);
            bool isSafe = path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase);
            if (!isGguf && !isSafe) continue;

            long size = ReadLong(entry, "size");
            string? sha256 = null;
            if (entry.TryGetProperty("lfs", out JsonElement lfs) && lfs.ValueKind == JsonValueKind.Object)
            {
                long lfsSize = ReadLong(lfs, "size");
                if (lfsSize > 0) size = lfsSize;
                sha256 = ReadString(lfs, "oid");
            }

            string fileName = Path.GetFileName(path);
            bool isMmproj = fileName.Contains("mmproj", StringComparison.OrdinalIgnoreCase);
            bool isMtp = fileName.Contains("mtp", StringComparison.OrdinalIgnoreCase)
                || fileName.Contains("assistant", StringComparison.OrdinalIgnoreCase);

            string encodedPath = string.Join("/", path.Split('/').Select(Uri.EscapeDataString));
            string resolveUrl = $"https://huggingface.co/{repoId}/resolve/main/{encodedPath}?download=true";
            string mirrorUrl = $"https://hf.huggingbay.xyz/{repoId}/resolve/main/{encodedPath}";

            files.Add(new CatalogFile(
                Path: path,
                FileName: fileName,
                SizeBytes: size,
                Format: isGguf ? "GGUF" : "Safetensors",
                Quantization: VramFitCalculator.DetectQuantization(fileName),
                Sha256: sha256,
                DownloadUrl: resolveUrl,
                MirrorUrl: mirrorUrl,
                MagnetUri: null,
                IsMmproj: isMmproj,
                IsMtp: isMtp));
        }

        return files.OrderBy(f => f.IsMmproj || f.IsMtp ? 1 : 0).ThenBy(f => f.SizeBytes).ToList();
    }

    internal static (string Owner, string Name) SplitRepoId(string repoId)
    {
        int slash = repoId.IndexOf('/', StringComparison.Ordinal);
        return slash > 0
            ? (repoId[..slash], repoId[(slash + 1)..])
            : ("community", repoId);
    }

    internal static string? ReadString(JsonElement el, string prop)
    {
        if (el.ValueKind == JsonValueKind.Object
            && el.TryGetProperty(prop, out JsonElement val)
            && val.ValueKind == JsonValueKind.String)
        {
            return val.GetString();
        }
        return null;
    }

    internal static long ReadLong(JsonElement el, string prop)
    {
        if (el.ValueKind == JsonValueKind.Object && el.TryGetProperty(prop, out JsonElement val))
        {
            if (val.ValueKind == JsonValueKind.Number && val.TryGetInt64(out long n)) return n;
        }
        return 0;
    }

    internal static bool ReadBool(JsonElement el, string prop)
    {
        if (el.ValueKind == JsonValueKind.Object && el.TryGetProperty(prop, out JsonElement val))
        {
            if (val.ValueKind == JsonValueKind.True) return true;
            if (val.ValueKind == JsonValueKind.False) return false;
        }
        return false;
    }

    internal static List<string> ReadStringArray(JsonElement el, string prop)
    {
        List<string> list = [];
        if (el.ValueKind == JsonValueKind.Object
            && el.TryGetProperty(prop, out JsonElement arr)
            && arr.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement s in arr.EnumerateArray())
            {
                if (s.ValueKind == JsonValueKind.String)
                {
                    string? v = s.GetString();
                    if (!string.IsNullOrWhiteSpace(v)) list.Add(v);
                }
            }
        }
        return list;
    }

    internal static long EstimateSizeFromName(string repoId)
    {
        string upper = repoId.ToUpperInvariant();
        if (upper.Contains("E4B", StringComparison.Ordinal) || upper.Contains("4B", StringComparison.Ordinal)) return 4_800_000_000L;
        if (upper.Contains("26B", StringComparison.Ordinal) || upper.Contains("27B", StringComparison.Ordinal)) return 16_000_000_000L;
        if (upper.Contains("32B", StringComparison.Ordinal) || upper.Contains("35B", StringComparison.Ordinal)) return 21_000_000_000L;
        if (upper.Contains("70B", StringComparison.Ordinal)) return 42_000_000_000L;
        if (upper.Contains("14B", StringComparison.Ordinal)) return 9_000_000_000L;
        if (upper.Contains("8B", StringComparison.Ordinal) || upper.Contains("7B", StringComparison.Ordinal)) return 5_200_000_000L;
        if (upper.Contains("3B", StringComparison.Ordinal)) return 2_400_000_000L;
        if (upper.Contains("1B", StringComparison.Ordinal) || upper.Contains("270M", StringComparison.Ordinal)) return 900_000_000L;
        return 0;
    }
}
