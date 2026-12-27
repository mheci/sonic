using System.Net;
using System.Security.Cryptography;
using System.Text;
using SonicStudio.Core.Catalog;
using SonicStudio.Core.Downloads;
using SonicStudio.Core.Models;
using Xunit;

namespace SonicStudio.Tests;

public sealed class CatalogAndDownloadTests
{
    [Fact]
    public void HuggingFaceParserExtractsModelsAndFilesWithResolveUrls()
    {
        const string searchJson = """
        [
          {
            "id": "unsloth/gemma-4-26B-A4B-it-GGUF",
            "likes": 1439,
            "downloads": 4825950,
            "tags": ["gguf", "gemma4", "license:apache-2.0", "image-text-to-text"],
            "pipeline_tag": "image-text-to-text"
          }
        ]
        """;

        IReadOnlyList<CatalogModel> models = HuggingFaceCatalogClient.ParseSearchJson(searchJson);
        Assert.Single(models);
        CatalogModel m = models[0];
        Assert.Equal(CatalogSource.HuggingFace, m.Source);
        Assert.Equal("unsloth/gemma-4-26B-A4B-it-GGUF", m.RepoId);
        Assert.Equal("apache-2.0", m.License);
        Assert.Contains("GGUF", m.Formats);

        const string treeJson = """
        [
          {
            "type": "file",
            "path": "gemma-4-E4B-Q4_K_M.gguf",
            "size": 5302272352,
            "lfs": { "oid": "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789", "size": 5302272352 }
          },
          {
            "type": "file",
            "path": "mmproj-model-bf16.gguf",
            "size": 991552000
          }
        ]
        """;

        IReadOnlyList<CatalogFile> files = HuggingFaceCatalogClient.ParseTreeJson("unsloth/gemma-4-E4B-GGUF", treeJson);
        Assert.Equal(2, files.Count);
        Assert.Equal("Q4_K_M", files[0].Quantization);
        Assert.Contains("resolve/main/gemma-4-E4B-Q4_K_M.gguf", files[0].DownloadUrl, StringComparison.Ordinal);
        Assert.True(files[1].IsMmproj);
    }

    [Fact]
    public void OpenFaceParserExtractsSwarmHealthWebSeedsMirrorAndSha256()
    {
        const string openFaceJson = """
        {
          "items": [
            {
              "manifest": {
                "repo_id": "ggml-org/gemma-3-1b-it-GGUF",
                "license": "gemma",
                "tags": ["gguf", "gemma3"],
                "total_size_bytes": 3881961699,
                "magnet_uri": "magnet:?xt=urn:btmh:1220deadbeef",
                "webseeds": [
                  "https://openface.co/ws/model/ggml-org/gemma-3-1b-it-GGUF/rev1/",
                  "https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/rev1/"
                ],
                "files": [
                  {
                    "path": "gemma-3-1b-it-Q4_K_M.gguf",
                    "size_bytes": 806058240,
                    "sha256": "1111111111111111111111111111111111111111111111111111111111111111"
                  }
                ]
              },
              "seeder_count": 14,
              "health": "immortal",
              "verified_witnesses": 3,
              "verified_org": true,
              "min_quant_bytes": 806058240
            }
          ]
        }
        """;

        IReadOnlyList<CatalogModel> models = OpenFaceCatalogClient.ParseReposJson(openFaceJson, OpenFaceMirror.Us);
        Assert.Single(models);
        CatalogModel m = models[0];
        Assert.Equal(CatalogSource.OpenFace, m.Source);
        Assert.Equal("immortal", m.SwarmHealth);
        Assert.Equal(14, m.SeederCount);
        Assert.Equal(3, m.VerifiedWitnesses);
        Assert.True(m.VerifiedOrg);
        Assert.Equal("magnet:?xt=urn:btmh:1220deadbeef", m.MagnetUri);
        Assert.Single(m.Files);
        Assert.Equal("https://us.mirror.openface.co/ws/model/ggml-org/gemma-3-1b-it-GGUF/rev1/gemma-3-1b-it-Q4_K_M.gguf", m.Files[0].DownloadUrl);
        Assert.Equal("1111111111111111111111111111111111111111111111111111111111111111", m.Files[0].Sha256);
    }

    [Fact]
    public void PirateFaceParserExtractsHomeCardsAndSwarmWebSeeds()
    {
        const string homeJson = """
        {
          "makers": [
            {
              "id": "benthecarman/Qwen4-35B-A3B-uncensored-GGUF",
              "author": "benthecarman",
              "name": "Qwen4-35B-A3B-uncensored-GGUF",
              "task": "image-text-to-text",
              "license": "apache-2.0",
              "sizeBytes": 21000000000,
              "format": "GGUF",
              "downloads": 1855523,
              "likes": 78,
              "revision": "78ee6509",
              "hfBacked": true,
              "seed": 15,
              "leech": 4
            }
          ]
        }
        """;

        IReadOnlyList<CatalogModel> models = PirateFaceCatalogClient.ParseHomeJson(homeJson);
        Assert.Single(models);
        Assert.Equal(CatalogSource.PirateFace, models[0].Source);
        Assert.Equal(15, models[0].SeederCount);
        Assert.Equal("immortal", models[0].SwarmHealth);

        const string swarmsJson = """
        [
          {
            "id": "swarm-1",
            "revision": "1ed97fb6",
            "magnet": "magnet:?xt=urn:btih:abc123&ws=https%3A%2F%2Fpirateface.co%2Fapi%2Fws%2Fbenthecarman%2FQwen4%2F1ed97fb6%2F",
            "infohashV2": "9b6de97ebc4e042c7c130da712d43fae3c421fe61b98eae468a059e5da9f273f",
            "sizeBytes": 21000000000
          }
        ]
        """;

        IReadOnlyList<CatalogFile> files = PirateFaceCatalogClient.ParseSwarmsJson("benthecarman/Qwen4-35B-A3B-uncensored-GGUF", swarmsJson);
        Assert.Single(files);
        Assert.StartsWith("https://pirateface.co/api/ws/", files[0].DownloadUrl, StringComparison.Ordinal);
        Assert.StartsWith("magnet:?", files[0].MagnetUri, StringComparison.Ordinal);
    }

    [Fact]
    public void HuggingBayParserExtractsSearchRowsAndDownloadPlan()
    {
        const string searchJson = """
        {
          "rows": [
            {
              "id": "hf-model-unsloth-gemma-3-270m-it-gguf",
              "repo": "unsloth/gemma-3-270m-it-GGUF",
              "owner": "unsloth",
              "name": "gemma-3-270m-it-GGUF",
              "summary": "Verified GGUF mirror",
              "licenseLabel": "gemma",
              "tags": ["gguf", "gemma3"],
              "formats": ["GGUF"],
              "downloadCount": 42000,
              "stars": 190,
              "defaultDownloadBytes": 253115424,
              "verificationStatus": "byte-verified",
              "scanStatus": "clean",
              "webUrl": "https://huggingbay.xyz/models/unsloth/gemma-3-270m-it-GGUF"
            }
          ]
        }
        """;

        IReadOnlyList<CatalogModel> models = HuggingBayCatalogClient.ParseSearchJson(searchJson);
        Assert.Single(models);
        Assert.Equal("byte-verified", models[0].VerificationStatus);
        Assert.Equal("clean", models[0].ScanStatus);

        const string planJson = """
        {
          "recommendedFile": {
            "path": "gemma-3-270m-it-Q4_K_M.gguf",
            "sizeBytes": 253115424,
            "sha256": "b1baabd6b729e4041822220d3e648e00d99cac5df86b10dffb77bcccf0688e39",
            "format": "gguf"
          }
        }
        """;

        IReadOnlyList<CatalogFile> files = HuggingBayCatalogClient.ParseDownloadPlanJson("unsloth/gemma-3-270m-it-GGUF", planJson);
        Assert.Single(files);
        Assert.Equal("b1baabd6b729e4041822220d3e648e00d99cac5df86b10dffb77bcccf0688e39", files[0].Sha256);
        Assert.Equal("https://hf.huggingbay.xyz/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q4_K_M.gguf", files[0].DownloadUrl);
    }

    [Fact]
    public void VramFitCalculatorHandlesGemma4PleAndTierThresholds()
    {
        HardwareFitEstimate small = VramFitCalculator.Estimate(3_000_000_000L, 8.0);
        Assert.Equal(VramFitTier.GpuOnly, small.Tier);

        HardwareFitEstimate gemma4 = VramFitCalculator.Estimate(
            5_302_272_352L,
            8.0,
            isGemma4PleModel: true,
            mmprojBytes: 991_552_000L,
            mtpBytes: 171_784_672L);
        Assert.Equal(VramFitTier.GpuPlusRam, gemma4.Tier);

        HardwareFitEstimate nvme = VramFitCalculator.Estimate(24_000_000_000L, 8.0);
        Assert.Equal(VramFitTier.GpuPlusNvme, nvme.Tier);
    }

    [Fact]
    public void LocalScannerAutoDetectsMmprojAndMtpCompanions()
    {
        string tmp = Path.Combine(Path.GetTempPath(), "sonic-scan-test-" + Guid.NewGuid().ToString("N")[..8]);
        string modelDir = Path.Combine(tmp, "Huihui-gemma-4-E4B-it-qat");
        Directory.CreateDirectory(modelDir);
        try
        {
            File.WriteAllBytes(Path.Combine(modelDir, "gemma-4-E4B-Q4_K.gguf"), new byte[4096]);
            File.WriteAllBytes(Path.Combine(modelDir, "mmproj-model-bf16.gguf"), new byte[1024]);
            File.WriteAllBytes(Path.Combine(modelDir, "mtp-ggml-model-bf16.gguf"), new byte[512]);

            IReadOnlyList<CatalogModel> scanned = LocalModelScanner.ScanDirectories([tmp]);
            Assert.Single(scanned);
            Assert.True(scanned[0].HasMmproj);
            Assert.True(scanned[0].HasMtp);
            Assert.EndsWith("gemma-4-E4B-Q4_K.gguf", scanned[0].PrimaryModelFilePath, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(tmp, recursive: true);
        }
    }

    [Fact]
    public async Task ResumableDownloadManagerDownloadsAndVerifiesSha256()
    {
        byte[] payload = new byte[256 * 1024];
        Random.Shared.NextBytes(payload);
        string expectedSha = Convert.ToHexStringLower(SHA256.HashData(payload));

        int port = GetFreeTcpPort();
        using HttpListener listener = new();
        listener.Prefixes.Add($"http://127.0.0.1:{port}/");
        listener.Start();

        using CancellationTokenSource serverCts = new();
        Task serverTask = Task.Run(async () =>
        {
            while (!serverCts.IsCancellationRequested)
            {
                HttpListenerContext ctx;
                try
                {
                    ctx = await listener.GetContextAsync().ConfigureAwait(false);
                }
                catch (HttpListenerException)
                {
                    break;
                }
                catch (ObjectDisposedException)
                {
                    break;
                }

                ctx.Response.AddHeader("Accept-Ranges", "bytes");
                if (ctx.Request.HttpMethod == "HEAD")
                {
                    ctx.Response.ContentLength64 = payload.Length;
                    ctx.Response.StatusCode = 200;
                    ctx.Response.Close();
                    continue;
                }

                string? range = ctx.Request.Headers["Range"];
                if (!string.IsNullOrEmpty(range) && range.StartsWith("bytes=", StringComparison.Ordinal))
                {
                    string[] parts = range["bytes=".Length..].Split('-');
                    int start = int.Parse(parts[0], System.Globalization.CultureInfo.InvariantCulture);
                    int end = string.IsNullOrEmpty(parts[1]) ? payload.Length - 1 : int.Parse(parts[1], System.Globalization.CultureInfo.InvariantCulture);
                    int len = end - start + 1;
                    ctx.Response.StatusCode = 206;
                    ctx.Response.ContentLength64 = len;
                    await ctx.Response.OutputStream.WriteAsync(payload.AsMemory(start, len)).ConfigureAwait(false);
                    ctx.Response.Close();
                }
                else
                {
                    ctx.Response.StatusCode = 200;
                    ctx.Response.ContentLength64 = payload.Length;
                    await ctx.Response.OutputStream.WriteAsync(payload).ConfigureAwait(false);
                    ctx.Response.Close();
                }
            }
        });

        string tmpDir = Path.Combine(Path.GetTempPath(), "sonic-dl-test-" + Guid.NewGuid().ToString("N")[..8]);
        Directory.CreateDirectory(tmpDir);
        try
        {
            using HttpClient http = new();
            using ResumableDownloadManager mgr = new(http);

            DownloadTaskSnapshot queued = mgr.Enqueue(
                "test/model",
                "weights.gguf",
                $"http://127.0.0.1:{port}/weights.gguf",
                tmpDir,
                expectedSha,
                payload.Length,
                connections: 4);

            DownloadTaskSnapshot done = await mgr.WaitForCompletionAsync(queued.Id);
            Assert.Equal(DownloadState.Completed, done.State);
            Assert.True(done.Sha256Verified);
            Assert.Equal(payload.Length, new FileInfo(done.DestinationPath).Length);

            // Verify SHA-256 mismatch rejection
            string badSha = new('0', 64);
            DownloadTaskSnapshot badQueued = mgr.Enqueue(
                "test/model",
                "bad.gguf",
                $"http://127.0.0.1:{port}/weights.gguf",
                tmpDir,
                badSha,
                payload.Length,
                connections: 2);
            DownloadTaskSnapshot failed = await mgr.WaitForCompletionAsync(badQueued.Id);
            Assert.Equal(DownloadState.Failed, failed.State);
            Assert.False(failed.Sha256Verified);
        }
        finally
        {
            await serverCts.CancelAsync();
            listener.Stop();
            await serverTask;
            Directory.Delete(tmpDir, recursive: true);
        }
    }

    private static int GetFreeTcpPort()
    {
        using System.Net.Sockets.TcpListener l = new(IPAddress.Loopback, 0);
        l.Start();
        return ((IPEndPoint)l.LocalEndpoint).Port;
    }
}
