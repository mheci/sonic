using System.Buffers.Binary;
using System.Diagnostics;
using System.IO.Pipes;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

public sealed class SonicEngineClient
{
    private const uint IpcMagic = 0x534F4E43u; // "SONC"
    private const ushort IpcVersion = 1;
    private const ushort FramePing = 1;
    private const ushort FramePong = 2;

    private readonly HttpClient _http;
    private readonly Uri _baseUri;
    private Process? _spawnedServer;

    public SonicEngineClient(HttpClient http, string baseUrl = "http://127.0.0.1:11435")
    {
        _http = http;
        _baseUri = new Uri(baseUrl.TrimEnd('/') + "/");
    }

    public Uri BaseUri => _baseUri;

    public static async Task<bool> PingNamedPipeAsync(CancellationToken ct = default)
    {
        try
        {
            using NamedPipeClientStream pipe = new(".", "sonic-ipc", PipeDirection.InOut, PipeOptions.Asynchronous);
            await pipe.ConnectAsync(250, ct).ConfigureAwait(false);
            byte[] header = BuildIpcHeader(FramePing, requestId: 1, payloadLen: 0);
            await pipe.WriteAsync(header, ct).ConfigureAwait(false);
            await pipe.FlushAsync(ct).ConfigureAwait(false);

            byte[] resp = new byte[24];
            int read = await pipe.ReadAsync(resp, ct).ConfigureAwait(false);
            if (read == 24)
            {
                uint magic = BinaryPrimitives.ReadUInt32LittleEndian(resp.AsSpan(0, 4));
                ushort type = BinaryPrimitives.ReadUInt16LittleEndian(resp.AsSpan(6, 2));
                return magic == IpcMagic && type == FramePong;
            }
        }
        catch (Exception ex) when (ex is IOException or TimeoutException or UnauthorizedAccessException)
        {
            return false;
        }
        return false;
    }

    public static byte[] BuildIpcHeader(ushort frameType, ulong requestId, uint payloadLen, uint flags = 0)
    {
        byte[] buf = new byte[24];
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(0, 4), IpcMagic);
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(4, 2), IpcVersion);
        BinaryPrimitives.WriteUInt16LittleEndian(buf.AsSpan(6, 2), frameType);
        BinaryPrimitives.WriteUInt64LittleEndian(buf.AsSpan(8, 8), requestId);
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(16, 4), payloadLen);
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(20, 4), flags);
        return buf;
    }

    public async Task<TelemetrySnapshot?> GetTelemetryAsync(CancellationToken ct = default)
    {
        try
        {
            using HttpResponseMessage resp = await _http.GetAsync(new Uri(_baseUri, "sonic/v1/telemetry"), ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return null;
            string json = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            TelemetrySnapshot? snap = JsonSerializer.Deserialize<TelemetrySnapshot>(json);
            return snap is null ? null : snap with { EngineConnected = true };
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException or JsonException)
        {
            return null;
        }
    }

    public async Task<(bool Ok, string Message)> EnsureServerRunningAsync(string repoRoot, CancellationToken ct = default)
    {
        TelemetrySnapshot? existing = await GetTelemetryAsync(ct).ConfigureAwait(false);
        if (existing is not null)
        {
            return (true, "Connected to running sonic-server on 127.0.0.1:11435");
        }

        string[] candidates =
        [
            Path.Combine(repoRoot, "build", "sonic-server.exe"),
            Path.Combine(repoRoot, "build", "Release", "sonic-server.exe"),
            Path.Combine(Directory.GetParent(repoRoot)?.FullName ?? repoRoot, "build", "sonic-server.exe")
        ];

        string? exe = candidates.FirstOrDefault(File.Exists);
        if (exe is null)
        {
            return (false, "sonic-server.exe not built yet (expected build\\sonic-server.exe). Studio running in standalone mode.");
        }

        try
        {
            ProcessStartInfo psi = new()
            {
                FileName = exe,
                Arguments = "--host 127.0.0.1 --port 11435",
                WorkingDirectory = Path.GetDirectoryName(exe) ?? repoRoot,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            _spawnedServer = Process.Start(psi);

            for (int i = 0; i < 15; i++)
            {
                await Task.Delay(250, ct).ConfigureAwait(false);
                if (await GetTelemetryAsync(ct).ConfigureAwait(false) is not null)
                {
                    return (true, $"Spawned {Path.GetFileName(exe)} and connected on 127.0.0.1:11435");
                }
            }
            return (false, "Spawned sonic-server.exe, waiting for HTTP readiness...");
        }
        catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            return (false, $"Failed to spawn sonic-server.exe: {ex.Message}");
        }
    }

    public async Task<(bool Ok, string Message)> LoadModelAsync(LoadModelRequest req, CancellationToken ct = default)
    {
        try
        {
            var payload = new
            {
                model_path = req.ModelPath,
                mmproj_path = req.MmprojPath ?? string.Empty,
                mtp_path = req.MtpPath ?? string.Empty,
                max_context = req.MaxContext,
                tier_mode = (int)req.TierMode,
                kv_dtype = (int)req.KvDType
            };
            using HttpResponseMessage resp = await _http.PostAsJsonAsync(new Uri(_baseUri, "sonic/v1/model/load"), payload, ct).ConfigureAwait(false);
            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return resp.IsSuccessStatusCode
                ? (true, $"Loaded {Path.GetFileName(req.ModelPath)} ({req.TierMode}, {req.KvDType})")
                : (false, $"Engine error ({(int)resp.StatusCode}): {body}");
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException)
        {
            return (false, $"sonic-server offline: {ex.Message}");
        }
    }

    public async Task<(bool Ok, string Message)> UnloadModelAsync(CancellationToken ct = default)
    {
        try
        {
            using HttpResponseMessage resp = await _http.PostAsync(new Uri(_baseUri, "sonic/v1/model/unload"), content: null, ct).ConfigureAwait(false);
            return resp.IsSuccessStatusCode ? (true, "Model unloaded") : (false, $"Unload failed: {(int)resp.StatusCode}");
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException)
        {
            return (false, $"sonic-server offline: {ex.Message}");
        }
    }

    public async Task<(bool Ok, string Message)> PersistKvPrefixAsync(bool save, string filePath, CancellationToken ct = default)
    {
        try
        {
            string route = save ? "sonic/v1/kv/save" : "sonic/v1/kv/load";
            using HttpResponseMessage resp = await _http.PostAsJsonAsync(
                new Uri(_baseUri, route),
                new { path = filePath },
                ct).ConfigureAwait(false);
            string body = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
            return resp.IsSuccessStatusCode
                ? (true, save ? $"Saved KV prefix to {filePath}" : $"Restored KV prefix from {filePath}")
                : (false, body);
        }
        catch (Exception ex) when (ex is HttpRequestException or TaskCanceledException)
        {
            return (false, $"sonic-server offline: {ex.Message}");
        }
    }

    public async Task<(bool Connected, string? Error)> StreamChatCompletionAsync(
        IReadOnlyList<ChatMessageItem> messages,
        bool useMtp,
        double temperature,
        int maxTokens,
        Action<string> onTokenDelta,
        CancellationToken ct = default)
    {
        List<object> apiMessages = [];
        foreach (ChatMessageItem m in messages.Where(x => !x.IsPruned))
        {
            if (m.Attachments is { Count: > 0 })
            {
                List<object> parts = [new { type = "text", text = m.Content }];
                foreach (ChatAttachment att in m.Attachments)
                {
                    if (att.Kind.Equals("image", StringComparison.OrdinalIgnoreCase))
                    {
                        parts.Add(new { type = "image_url", image_url = new { url = att.FilePath } });
                    }
                    else if (att.Kind.Equals("audio", StringComparison.OrdinalIgnoreCase))
                    {
                        parts.Add(new { type = "input_audio", input_audio = new { path = att.FilePath } });
                    }
                }
                apiMessages.Add(new { role = m.Role, content = parts });
            }
            else
            {
                apiMessages.Add(new { role = m.Role, content = m.Content });
            }
        }

        var body = new
        {
            model = "sonic",
            messages = apiMessages,
            stream = true,
            temperature,
            max_tokens = maxTokens,
            use_mtp = useMtp
        };

        try
        {
            using HttpRequestMessage req = new(HttpMethod.Post, new Uri(_baseUri, "v1/chat/completions"))
            {
                Content = new StringContent(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json")
            };

            using HttpResponseMessage resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                string err = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                return (true, $"HTTP {(int)resp.StatusCode}: {err}");
            }

            await using Stream stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
            using StreamReader reader = new(stream, Encoding.UTF8);

            while (!ct.IsCancellationRequested)
            {
                string? line = await reader.ReadLineAsync(ct).ConfigureAwait(false);
                if (line is null) break;
                if (!line.StartsWith("data:", StringComparison.Ordinal)) continue;
                string data = line[5..].Trim();
                if (data == "[DONE]") break;
                if (string.IsNullOrEmpty(data)) continue;

                try
                {
                    using JsonDocument doc = JsonDocument.Parse(data);
                    if (doc.RootElement.TryGetProperty("choices", out JsonElement choices)
                        && choices.ValueKind == JsonValueKind.Array
                        && choices.GetArrayLength() > 0)
                    {
                        JsonElement first = choices[0];
                        if (first.TryGetProperty("delta", out JsonElement delta)
                            && delta.TryGetProperty("content", out JsonElement content)
                            && content.ValueKind == JsonValueKind.String)
                        {
                            string? text = content.GetString();
                            if (!string.IsNullOrEmpty(text))
                            {
                                onTokenDelta(text);
                            }
                        }
                    }
                }
                catch (JsonException)
                {
                    // Skip malformed partial SSE lines
                }
            }

            return (true, null);
        }
        catch (HttpRequestException)
        {
            return (false, "sonic-server offline");
        }
    }

    public void StopSpawnedServer()
    {
        try
        {
            if (_spawnedServer is { HasExited: false })
            {
                _spawnedServer.Kill(entireProcessTree: true);
            }
        }
        catch (InvalidOperationException)
        {
            // Process already exited
        }
    }
}
