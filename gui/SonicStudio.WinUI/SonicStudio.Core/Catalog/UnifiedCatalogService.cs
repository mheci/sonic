using SonicStudio.Core.Models;

namespace SonicStudio.Core.Catalog;

public sealed class UnifiedCatalogService
{
    private readonly HuggingFaceCatalogClient _hf;
    private readonly OpenFaceCatalogClient _openFace;
    private readonly PirateFaceCatalogClient _pirateFace;
    private readonly HuggingBayCatalogClient _huggingBay;
    private readonly List<string> _localDirs;

    public UnifiedCatalogService(HttpClient httpClient)
    {
        _hf = new HuggingFaceCatalogClient(httpClient);
        _openFace = new OpenFaceCatalogClient(httpClient);
        _pirateFace = new PirateFaceCatalogClient(httpClient);
        _huggingBay = new HuggingBayCatalogClient(httpClient);
        _localDirs = [.. LocalModelScanner.GetDefaultDirectories()];
    }

    public IReadOnlyList<string> LocalDirectories => _localDirs;

    public void AddLocalDirectory(string path)
    {
        if (!string.IsNullOrWhiteSpace(path)
            && !_localDirs.Contains(path, StringComparer.OrdinalIgnoreCase))
        {
            _localDirs.Add(path.Trim());
        }
    }

    public async Task<(IReadOnlyList<CatalogModel> Models, IReadOnlyList<string> Warnings)> SearchAsync(
        CatalogSource source,
        string query,
        ModelFormatFilter formatFilter = ModelFormatFilter.All,
        OpenFaceMirror openFaceMirror = OpenFaceMirror.Primary,
        int limit = 24,
        CancellationToken ct = default)
    {
        List<CatalogModel> combined = [];
        List<string> warnings = [];

        if (source == CatalogSource.LocalDisk)
        {
            IReadOnlyList<CatalogModel> local = await Task.Run(
                () => LocalModelScanner.ScanDirectories(_localDirs), ct).ConfigureAwait(false);
            if (!string.IsNullOrWhiteSpace(query))
            {
                string q = query.Trim();
                local = local.Where(m =>
                    m.Name.Contains(q, StringComparison.OrdinalIgnoreCase)
                    || m.Summary.Contains(q, StringComparison.OrdinalIgnoreCase)
                    || m.Tags.Any(t => t.Contains(q, StringComparison.OrdinalIgnoreCase))).ToList();
            }
            return (ApplyFormatFilter(local, formatFilter), warnings);
        }

        List<Task<(string Name, IReadOnlyList<CatalogModel> Items, string? Error)>> tasks = [];

        if (source is CatalogSource.All or CatalogSource.LocalDisk)
        {
            tasks.Add(RunSafeAsync("Local Disk", () =>
                Task.Run(() =>
                {
                    IReadOnlyList<CatalogModel> scanned = LocalModelScanner.ScanDirectories(_localDirs);
                    if (string.IsNullOrWhiteSpace(query)) return scanned;
                    string q = query.Trim();
                    return (IReadOnlyList<CatalogModel>)scanned.Where(m =>
                        m.Name.Contains(q, StringComparison.OrdinalIgnoreCase)
                        || m.Summary.Contains(q, StringComparison.OrdinalIgnoreCase)).ToList();
                }, ct)));
        }

        if (source is CatalogSource.All or CatalogSource.HuggingFace)
        {
            tasks.Add(RunSafeAsync("Hugging Face", () => _hf.SearchAsync(query, limit, ct)));
        }

        if (source is CatalogSource.All or CatalogSource.OpenFace)
        {
            tasks.Add(RunSafeAsync("OpenFace", () => _openFace.SearchAsync(query, openFaceMirror, limit, ct)));
        }

        if (source is CatalogSource.All or CatalogSource.PirateFace)
        {
            tasks.Add(RunSafeAsync("PirateFace", () => _pirateFace.SearchAsync(query, limit, ct)));
        }

        if (source is CatalogSource.All or CatalogSource.HuggingBay)
        {
            tasks.Add(RunSafeAsync("HuggingBay", () => _huggingBay.SearchAsync(query, limit, ct)));
        }

        (string Name, IReadOnlyList<CatalogModel> Items, string? Error)[] results =
            await Task.WhenAll(tasks).ConfigureAwait(false);

        foreach ((string name, IReadOnlyList<CatalogModel> items, string? err) in results)
        {
            if (err is not null)
            {
                warnings.Add($"{name}: {err}");
            }
            else
            {
                combined.AddRange(items);
            }
        }

        return (ApplyFormatFilter(combined, formatFilter), warnings);
    }

    public async Task<IReadOnlyList<CatalogFile>> LoadModelFilesAsync(
        CatalogModel model,
        OpenFaceMirror mirror = OpenFaceMirror.Primary,
        CancellationToken ct = default)
    {
        if (model.Files.Count > 0)
        {
            if (model.Source == CatalogSource.OpenFace && mirror != OpenFaceMirror.Primary)
            {
                return model.Files.Select(f => f with
                {
                    DownloadUrl = f.DownloadUrl is not null
                        ? OpenFaceCatalogClient.RewriteMirrorUrl(f.DownloadUrl, mirror)
                        : null
                }).ToList();
            }
            return model.Files;
        }

        return model.Source switch
        {
            CatalogSource.HuggingFace => await _hf.ListFilesAsync(model.RepoId, ct).ConfigureAwait(false),
            CatalogSource.PirateFace => await _pirateFace.ListFilesAndSwarmsAsync(model.RepoId, ct).ConfigureAwait(false),
            CatalogSource.HuggingBay when !string.IsNullOrWhiteSpace(model.ArtifactId) =>
                await _huggingBay.GetDownloadPlanFilesAsync(model.ArtifactId, model.RepoId, ct).ConfigureAwait(false),
            _ => model.Files
        };
    }

    public static IReadOnlyList<CatalogModel> ApplyFormatFilter(
        IReadOnlyList<CatalogModel> models,
        ModelFormatFilter filter)
    {
        if (filter == ModelFormatFilter.All) return models;

        return models.Where(m => filter switch
        {
            ModelFormatFilter.Gguf => m.Formats.Any(f => f.Equals("GGUF", StringComparison.OrdinalIgnoreCase))
                || m.RepoId.Contains("gguf", StringComparison.OrdinalIgnoreCase)
                || m.Files.Any(f => f.Format.Equals("GGUF", StringComparison.OrdinalIgnoreCase)),
            ModelFormatFilter.Safetensors => m.Formats.Any(f => f.Contains("safetensor", StringComparison.OrdinalIgnoreCase))
                || m.Files.Any(f => f.Format.Contains("safetensor", StringComparison.OrdinalIgnoreCase)),
            ModelFormatFilter.Q4K => MatchesQuant(m, "Q4_K"),
            ModelFormatFilter.Q6K => MatchesQuant(m, "Q6_K"),
            ModelFormatFilter.Q80 => MatchesQuant(m, "Q8_0"),
            ModelFormatFilter.Bf16 => MatchesQuant(m, "BF16"),
            ModelFormatFilter.VisionMmproj => m.HasMmproj
                || m.Tags.Any(t => t.Contains("vision", StringComparison.OrdinalIgnoreCase)
                    || t.Contains("image-text", StringComparison.OrdinalIgnoreCase)),
            ModelFormatFilter.Mtp => m.HasMtp
                || m.RepoId.Contains("gemma-4", StringComparison.OrdinalIgnoreCase)
                || m.Tags.Any(t => t.Contains("mtp", StringComparison.OrdinalIgnoreCase)),
            _ => true
        }).ToList();
    }

    private static bool MatchesQuant(CatalogModel m, string quant)
    {
        return m.Files.Any(f => f.Quantization.Contains(quant, StringComparison.OrdinalIgnoreCase))
            || m.Tags.Any(t => t.Contains(quant, StringComparison.OrdinalIgnoreCase))
            || m.RepoId.Contains(quant, StringComparison.OrdinalIgnoreCase)
            || m.Summary.Contains(quant, StringComparison.OrdinalIgnoreCase);
    }

    private static async Task<(string Name, IReadOnlyList<CatalogModel> Items, string? Error)> RunSafeAsync(
        string sourceName,
        Func<Task<IReadOnlyList<CatalogModel>>> action)
    {
        try
        {
            IReadOnlyList<CatalogModel> items = await action().ConfigureAwait(false);
            return (sourceName, items, null);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or InvalidOperationException)
        {
            return (sourceName, [], ex.Message);
        }
    }
}
