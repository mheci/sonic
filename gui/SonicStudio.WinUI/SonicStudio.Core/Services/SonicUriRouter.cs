using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

/// <summary>
/// Parses sonic:// URI activation arguments into structured navigation routes.
/// Supported examples: sonic://inbox, sonic://thread/thr-fp8-kv, sonic://swarm, sonic://diagnostics,
/// sonic://skills, sonic://sandbox, sonic://terminal, sonic://settings?lang=ar-SA
/// </summary>
public static class SonicUriRouter
{
    private static readonly HashSet<string> ValidRoutes = new(StringComparer.OrdinalIgnoreCase)
    {
        "inbox", "chat", "swarm", "diagnostics", "skills", "mcp", "terminal",
        "models", "worktrees", "context", "memory", "cron", "telemetry", "benchmarks", "studio", "settings"
    };

    public static SonicUriRoute? TryParse(string? rawArg)
    {
        if (string.IsNullOrWhiteSpace(rawArg)) return null;
        string trimmed = rawArg.Trim().Trim('"');
        if (!trimmed.StartsWith("sonic://", StringComparison.OrdinalIgnoreCase)) return null;

        if (!Uri.TryCreate(trimmed, UriKind.Absolute, out Uri? uri)) return null;

        string host = uri.Host.Trim().ToLowerInvariant();
        string pathSegment = uri.AbsolutePath.Trim('/');
        Dictionary<string, string> query = ParseQuery(uri.Query);

        if (host.Equals("thread", StringComparison.OrdinalIgnoreCase))
        {
            string? threadId = string.IsNullOrWhiteSpace(pathSegment)
                ? (query.TryGetValue("id", out string? qid) ? qid : null)
                : pathSegment;
            return new SonicUriRoute("chat", threadId, query, trimmed);
        }

        if (host.Equals("sandbox", StringComparison.OrdinalIgnoreCase))
        {
            return new SonicUriRoute("mcp", null, query, trimmed);
        }

        string route = ValidRoutes.Contains(host) ? host : "inbox";
        return new SonicUriRoute(route, null, query, trimmed);
    }

    public static SonicUriRoute? TryParseCommandLine(IEnumerable<string> args)
    {
        foreach (string arg in args)
        {
            SonicUriRoute? parsed = TryParse(arg);
            if (parsed is not null) return parsed;
        }
        return null;
    }

    private static Dictionary<string, string> ParseQuery(string queryString)
    {
        Dictionary<string, string> dict = new(StringComparer.OrdinalIgnoreCase);
        if (string.IsNullOrWhiteSpace(queryString)) return dict;

        string clean = queryString.TrimStart('?');
        foreach (string part in clean.Split('&', StringSplitOptions.RemoveEmptyEntries))
        {
            int eq = part.IndexOf('=', StringComparison.Ordinal);
            if (eq <= 0) continue;
            string k = Uri.UnescapeDataString(part[..eq]);
            string v = Uri.UnescapeDataString(part[(eq + 1)..]);
            dict[k] = v;
        }
        return dict;
    }
}
