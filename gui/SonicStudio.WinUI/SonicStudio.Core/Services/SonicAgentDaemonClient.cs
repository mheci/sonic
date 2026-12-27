using System.Net.Http.Json;
using System.Text.Json;

namespace SonicStudio.Core.Services;

public static class RepoLocator
{
    public static string FindRepoRoot(string? startDirectory = null)
    {
        string? cur = startDirectory ?? AppContext.BaseDirectory;
        for (int i = 0; i < 10 && !string.IsNullOrWhiteSpace(cur); i++)
        {
            if (Directory.Exists(Path.Combine(cur, "presets"))
                && Directory.Exists(Path.Combine(cur, "docs")))
            {
                return cur;
            }
            cur = Directory.GetParent(cur)?.FullName;
        }

        string fallback = @"c:\Users\mah\Projects\sonic";
        if (Directory.Exists(fallback)) return fallback;
        return Environment.CurrentDirectory;
    }
}

public sealed class SonicAgentDaemonClient
{
    private readonly HttpClient _http;
    private readonly Uri _baseUri;

    public SonicAgentDaemonClient(HttpClient http, string baseUrl = "http://127.0.0.1:11436")
    {
        _http = http;
        _baseUri = new Uri(baseUrl.TrimEnd('/') + "/");
    }

    public async Task<bool> IsHealthyAsync(CancellationToken ct = default)
    {
        try
        {
            using CancellationTokenSource timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeout.CancelAfter(600);
            using HttpResponseMessage resp = await _http.GetAsync(new Uri(_baseUri, "api/health"), timeout.Token).ConfigureAwait(false);
            return resp.IsSuccessStatusCode;
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException)
        {
            return false;
        }
    }

    public async Task<string?> ForwardUiToolAsync(string toolName, string argumentsJson, CancellationToken ct = default)
    {
        try
        {
            using JsonDocument argsDoc = JsonDocument.Parse(string.IsNullOrWhiteSpace(argumentsJson) ? "{}" : argumentsJson);
            var payload = new { tool = toolName, arguments = argsDoc.RootElement };
            using HttpResponseMessage resp = await _http.PostAsJsonAsync(new Uri(_baseUri, "api/ext/ui-tool"), payload, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return null;
            return await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or JsonException)
        {
            return null;
        }
    }
}
