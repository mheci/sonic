using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net;
using System.Net.Http.Headers;
using System.Security.Cryptography;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Downloads;

public sealed class ResumableDownloadManager : IDisposable
{
    private sealed class DownloadEntry
    {
        public required string Id { get; init; }
        public required string RepoId { get; init; }
        public required string FileName { get; init; }
        public required string SourceUrl { get; init; }
        public required string DestinationPath { get; init; }
        public string? ExpectedSha256 { get; init; }
        public int Connections { get; init; }
        public long BytesDownloaded;
        public long TotalBytes;
        public double SpeedMBps;
        public double EtaSeconds;
        public DownloadState State = DownloadState.Queued;
        public bool? Sha256Verified;
        public string? ErrorMessage;
        public CancellationTokenSource? Cts;

        public DownloadTaskSnapshot ToSnapshot() => new(
            Id,
            RepoId,
            FileName,
            SourceUrl,
            DestinationPath,
            ExpectedSha256,
            Interlocked.Read(ref BytesDownloaded),
            Interlocked.Read(ref TotalBytes),
            SpeedMBps,
            EtaSeconds,
            Connections,
            State,
            Sha256Verified,
            ErrorMessage);
    }

    private readonly HttpClient _http;
    private readonly ConcurrentDictionary<string, DownloadEntry> _entries = new(StringComparer.Ordinal);
    private bool _disposed;

    public event Action<DownloadTaskSnapshot>? ProgressChanged;

    public ResumableDownloadManager(HttpClient http)
    {
        _http = http;
    }

    public IReadOnlyList<DownloadTaskSnapshot> GetAllSnapshots()
        => _entries.Values.Select(e => e.ToSnapshot()).ToList();

    public DownloadTaskSnapshot Enqueue(
        string repoId,
        string fileName,
        string sourceUrl,
        string destinationDirectory,
        string? expectedSha256 = null,
        long knownSizeBytes = 0,
        int connections = 4)
    {
        Directory.CreateDirectory(destinationDirectory);
        string destPath = Path.Combine(destinationDirectory, fileName);
        string id = Guid.NewGuid().ToString("N")[..12];
        DownloadEntry entry = new()
        {
            Id = id,
            RepoId = repoId,
            FileName = fileName,
            SourceUrl = sourceUrl,
            DestinationPath = destPath,
            ExpectedSha256 = NormalizeSha256(expectedSha256),
            TotalBytes = Math.Max(0, knownSizeBytes),
            Connections = Math.Clamp(connections, 1, 8),
            State = DownloadState.Queued
        };
        _entries[id] = entry;
        StartEntry(entry);
        return entry.ToSnapshot();
    }

    public bool Pause(string id)
    {
        if (!_entries.TryGetValue(id, out DownloadEntry? entry)) return false;
        if (entry.State is not (DownloadState.Downloading or DownloadState.Queued)) return false;
        entry.State = DownloadState.Paused;
        entry.Cts?.Cancel();
        Notify(entry);
        return true;
    }

    public bool Resume(string id)
    {
        if (!_entries.TryGetValue(id, out DownloadEntry? entry)) return false;
        if (entry.State is not (DownloadState.Paused or DownloadState.Failed)) return false;
        entry.ErrorMessage = null;
        StartEntry(entry);
        return true;
    }

    public bool Cancel(string id)
    {
        if (!_entries.TryGetValue(id, out DownloadEntry? entry)) return false;
        entry.State = DownloadState.Canceled;
        entry.Cts?.Cancel();
        TryDeleteFile(entry.DestinationPath + ".part");
        Notify(entry);
        return true;
    }

    public async Task<DownloadTaskSnapshot> WaitForCompletionAsync(string id, CancellationToken ct = default)
    {
        while (!ct.IsCancellationRequested)
        {
            if (!_entries.TryGetValue(id, out DownloadEntry? entry))
            {
                throw new KeyNotFoundException($"Download '{id}' not found.");
            }
            if (entry.State is DownloadState.Completed or DownloadState.Failed or DownloadState.Canceled)
            {
                return entry.ToSnapshot();
            }
            await Task.Delay(25, ct).ConfigureAwait(false);
        }
        ct.ThrowIfCancellationRequested();
        throw new OperationCanceledException(ct);
    }

    private void StartEntry(DownloadEntry entry)
    {
        entry.Cts?.Dispose();
        entry.Cts = new CancellationTokenSource();
        CancellationToken ct = entry.Cts.Token;
        _ = Task.Run(() => RunDownloadAsync(entry, ct), CancellationToken.None);
    }

    private async Task RunDownloadAsync(DownloadEntry entry, CancellationToken ct)
    {
        try
        {
            entry.State = DownloadState.Downloading;
            Notify(entry);

            (long contentLength, bool supportsRanges) = await ProbeRemoteAsync(entry.SourceUrl, ct).ConfigureAwait(false);
            if (contentLength > 0)
            {
                Interlocked.Exchange(ref entry.TotalBytes, contentLength);
            }

            string partPath = entry.DestinationPath + ".part";
            long existingLength = File.Exists(partPath) ? new FileInfo(partPath).Length : 0;

            if (supportsRanges && contentLength >= 4 * 1024 * 1024 && entry.Connections > 1 && existingLength == 0)
            {
                await DownloadMultiConnectionAsync(entry, partPath, contentLength, ct).ConfigureAwait(false);
            }
            else
            {
                await DownloadSingleStreamAsync(entry, partPath, existingLength, supportsRanges, ct).ConfigureAwait(false);
            }

            ct.ThrowIfCancellationRequested();

            if (!string.IsNullOrWhiteSpace(entry.ExpectedSha256))
            {
                entry.State = DownloadState.VerifyingSha256;
                Notify(entry);
                string actualSha = await ComputeSha256HexAsync(partPath, ct).ConfigureAwait(false);
                bool matches = actualSha.Equals(entry.ExpectedSha256, StringComparison.OrdinalIgnoreCase);
                entry.Sha256Verified = matches;
                if (!matches)
                {
                    entry.State = DownloadState.Failed;
                    entry.ErrorMessage = $"SHA-256 mismatch (expected {entry.ExpectedSha256[..12]}..., got {actualSha[..12]}...)";
                    Notify(entry);
                    return;
                }
            }

            File.Move(partPath, entry.DestinationPath, overwrite: true);
            entry.SpeedMBps = 0;
            entry.EtaSeconds = 0;
            entry.State = DownloadState.Completed;
            Notify(entry);
        }
        catch (OperationCanceledException)
        {
            if (entry.State == DownloadState.Downloading)
            {
                entry.State = DownloadState.Paused;
            }
            entry.SpeedMBps = 0;
            Notify(entry);
        }
        catch (Exception ex) when (ex is HttpRequestException or IOException or InvalidOperationException)
        {
            entry.State = DownloadState.Failed;
            entry.ErrorMessage = ex.Message;
            entry.SpeedMBps = 0;
            Notify(entry);
        }
    }

    private async Task<(long ContentLength, bool SupportsRanges)> ProbeRemoteAsync(string url, CancellationToken ct)
    {
        using HttpRequestMessage head = new(HttpMethod.Head, url);
        try
        {
            using HttpResponseMessage resp = await _http.SendAsync(head, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if (resp.IsSuccessStatusCode)
            {
                long len = resp.Content.Headers.ContentLength ?? 0;
                bool ranges = resp.Headers.AcceptRanges.Any(r => r.Equals("bytes", StringComparison.OrdinalIgnoreCase));
                return (len, ranges);
            }
        }
        catch (HttpRequestException)
        {
            // Fallback to GET
        }
        return (0, false);
    }

    private async Task DownloadSingleStreamAsync(
        DownloadEntry entry,
        string partPath,
        long resumeOffset,
        bool supportsRanges,
        CancellationToken ct)
    {
        using HttpRequestMessage req = new(HttpMethod.Get, entry.SourceUrl);
        bool resuming = supportsRanges && resumeOffset > 0;
        if (resuming)
        {
            req.Headers.Range = new RangeHeaderValue(resumeOffset, null);
        }

        using HttpResponseMessage resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        resp.EnsureSuccessStatusCode();

        bool appendMode = resuming && resp.StatusCode == HttpStatusCode.PartialContent;
        long initialBytes = appendMode ? resumeOffset : 0;
        Interlocked.Exchange(ref entry.BytesDownloaded, initialBytes);

        if (resp.Content.Headers.ContentLength is long cl)
        {
            Interlocked.Exchange(ref entry.TotalBytes, appendMode ? resumeOffset + cl : cl);
        }

        await using Stream netStream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        await using FileStream fs = new(
            partPath,
            appendMode ? FileMode.Append : FileMode.Create,
            FileAccess.Write,
            FileShare.None,
            bufferSize: 131_072,
            useAsync: true);

        byte[] buffer = new byte[131_072];
        Stopwatch sw = Stopwatch.StartNew();
        long lastReportMs = 0;
        long bytesSinceStart = 0;

        while (true)
        {
            int read = await netStream.ReadAsync(buffer, ct).ConfigureAwait(false);
            if (read == 0) break;
            await fs.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
            bytesSinceStart += read;
            long totalNow = Interlocked.Add(ref entry.BytesDownloaded, read);

            long elapsedMs = sw.ElapsedMilliseconds;
            if (elapsedMs - lastReportMs >= 150)
            {
                lastReportMs = elapsedMs;
                UpdateSpeedAndEta(entry, bytesSinceStart, totalNow, sw.Elapsed.TotalSeconds);
                Notify(entry);
            }
        }

        await fs.FlushAsync(ct).ConfigureAwait(false);
        UpdateSpeedAndEta(entry, bytesSinceStart, Interlocked.Read(ref entry.BytesDownloaded), sw.Elapsed.TotalSeconds);
        Notify(entry);
    }

    private async Task DownloadMultiConnectionAsync(
        DownloadEntry entry,
        string partPath,
        long totalLength,
        CancellationToken ct)
    {
        // Pre-allocate destination file so parallel range tasks write disjoint byte windows safely
        await using (FileStream init = new(partPath, FileMode.Create, FileAccess.Write, FileShare.ReadWrite))
        {
            init.SetLength(totalLength);
        }

        int workers = entry.Connections;
        long chunkSize = totalLength / workers;
        Stopwatch sw = Stopwatch.StartNew();
        long lastReportTicks = 0;

        List<Task> tasks = [];
        for (int i = 0; i < workers; i++)
        {
            long start = i * chunkSize;
            long end = (i == workers - 1) ? totalLength - 1 : ((i + 1) * chunkSize) - 1;

            tasks.Add(Task.Run(async () =>
            {
                using HttpRequestMessage req = new(HttpMethod.Get, entry.SourceUrl);
                req.Headers.Range = new RangeHeaderValue(start, end);
                using HttpResponseMessage resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                resp.EnsureSuccessStatusCode();

                await using Stream netStream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                await using FileStream fs = new(
                    partPath,
                    FileMode.Open,
                    FileAccess.Write,
                    FileShare.ReadWrite,
                    bufferSize: 131_072,
                    useAsync: true);
                fs.Position = start;

                byte[] buffer = new byte[131_072];
                while (true)
                {
                    int read = await netStream.ReadAsync(buffer, ct).ConfigureAwait(false);
                    if (read == 0) break;
                    await fs.WriteAsync(buffer.AsMemory(0, read), ct).ConfigureAwait(false);
                    long nowDownloaded = Interlocked.Add(ref entry.BytesDownloaded, read);

                    long nowMs = sw.ElapsedMilliseconds;
                    long prev = Interlocked.Read(ref lastReportTicks);
                    if (nowMs - prev >= 150 && Interlocked.CompareExchange(ref lastReportTicks, nowMs, prev) == prev)
                    {
                        UpdateSpeedAndEta(entry, nowDownloaded, nowDownloaded, sw.Elapsed.TotalSeconds);
                        Notify(entry);
                    }
                }
                await fs.FlushAsync(ct).ConfigureAwait(false);
            }, ct));
        }

        await Task.WhenAll(tasks).ConfigureAwait(false);
        UpdateSpeedAndEta(entry, totalLength, totalLength, sw.Elapsed.TotalSeconds);
        Notify(entry);
    }

    public static async Task<string> ComputeSha256HexAsync(string filePath, CancellationToken ct = default)
    {
        await using FileStream fs = new(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 131_072, useAsync: true);
        byte[] hash = await SHA256.HashDataAsync(fs, ct).ConfigureAwait(false);
        return Convert.ToHexStringLower(hash);
    }

    private static void UpdateSpeedAndEta(DownloadEntry entry, long sessionBytes, long totalDownloaded, double elapsedSec)
    {
        if (elapsedSec <= 0.01) return;
        double bytesPerSec = sessionBytes / elapsedSec;
        entry.SpeedMBps = bytesPerSec / (1024.0 * 1024.0);
        long remaining = Math.Max(0, Interlocked.Read(ref entry.TotalBytes) - totalDownloaded);
        entry.EtaSeconds = bytesPerSec > 1.0 ? remaining / bytesPerSec : 0.0;
    }

    private static string? NormalizeSha256(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return null;
        string trimmed = raw.Trim();
        if (trimmed.StartsWith("sha256:", StringComparison.OrdinalIgnoreCase))
        {
            trimmed = trimmed["sha256:".Length..];
        }
        return trimmed.Length == 64 ? trimmed.ToLowerInvariant() : null;
    }

    private static void TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path)) File.Delete(path);
        }
        catch (IOException)
        {
            // Ignore locked temp file on cancel
        }
    }

    private void Notify(DownloadEntry entry)
    {
        ProgressChanged?.Invoke(entry.ToSnapshot());
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (DownloadEntry entry in _entries.Values)
        {
            entry.Cts?.Cancel();
            entry.Cts?.Dispose();
        }
    }
}
