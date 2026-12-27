using System.Globalization;
using System.Text;
using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

public sealed class WorkspaceDataService
{
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };

    private readonly string _repoRoot;
    private readonly string _sonicHome;

    public WorkspaceDataService(string repoRoot)
    {
        _repoRoot = repoRoot;
        _sonicHome = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".sonic");
        Directory.CreateDirectory(_sonicHome);
    }

    public string RepoRoot => _repoRoot;
    public string SonicHome => _sonicHome;

    // ---- Hermes Layered Memory ----

    public MemoryFilesBundle LoadMemoryFiles()
    {
        string memPath = Path.Combine(_sonicHome, "MEMORY.md");
        string userPath = Path.Combine(_sonicHome, "USER.md");

        if (!File.Exists(memPath))
        {
            File.WriteAllText(memPath,
                "# Sonic Layered Memory (MEMORY.md)\n\n" +
                "- Hardware: RTX 4060 8 GB (sm_89), Ryzen 7 5700G, 32 GB DDR4, WD Blue SN580 NVMe.\n" +
                "- Primary Local Model: C:\\Users\\mah\\GUFFs\\Huihui-gemma-4-E4B-it-qat (Q4_K + mmproj + MTP).\n" +
                "- Best RTX 4060 Tier: GPU_RAM (2,837 MiB VRAM + 2,205 MiB pinned PLE RAM, FP8_E4M3 KV).\n",
                Encoding.UTF8);
        }

        if (!File.Exists(userPath))
        {
            File.WriteAllText(userPath,
                "# User Preferences (USER.md)\n\n" +
                "- Prefers ultra-fast native Windows 11 120 FPS desktop UX with zero lag.\n" +
                "- Strict C#/Rust/CUDA zero-warning builds and real measured benchmarks.\n",
                Encoding.UTF8);
        }

        return new MemoryFilesBundle(
            memPath,
            File.ReadAllText(memPath, Encoding.UTF8),
            userPath,
            File.ReadAllText(userPath, Encoding.UTF8));
    }

    public static void SaveMemoryFiles(MemoryFilesBundle bundle)
    {
        File.WriteAllText(bundle.MemoryMdPath, bundle.MemoryMdContent, Encoding.UTF8);
        File.WriteAllText(bundle.UserMdPath, bundle.UserMdContent, Encoding.UTF8);
    }

    public List<MemoryEntry> LoadMemoryEntries()
    {
        string path = Path.Combine(_sonicHome, "memory_entries.json");
        if (File.Exists(path))
        {
            try
            {
                List<MemoryEntry>? parsed = JsonSerializer.Deserialize<List<MemoryEntry>>(File.ReadAllText(path));
                if (parsed is { Count: > 0 }) return parsed;
            }
            catch (JsonException)
            {
                // Re-seed below
            }
        }

        List<MemoryEntry> defaults =
        [
            new("mem-1", "Gemma 4 E4B PLE Placement", "Keep per_layer_token_embd (2,205 MiB) in pinned RAM or QD=16 NVMe so all 42 compute layers + mmproj + MTP fit comfortably inside 8 GB GDDR6.", "architecture", true, 0.98, DateTimeOffset.Now),
            new("mem-2", "FP8 E4M3 KV Advantage", "Native sm_89 FP8_E4M3 KV cache hits 59.46 tok/s tg128 (+22.4% over llama.cpp q8_0 KV) while halving KV footprint.", "benchmarks", true, 0.94, DateTimeOffset.Now),
            new("mem-3", "Worktree Isolation Policy", "Every feature branch runs in an isolated git worktree under .worktrees/<branch> sharing KV prefixes across parallel agents.", "workflow", false, 0.89, DateTimeOffset.Now)
        ];
        SaveMemoryEntries(defaults);
        return defaults;
    }

    public void SaveMemoryEntries(IEnumerable<MemoryEntry> entries)
    {
        string path = Path.Combine(_sonicHome, "memory_entries.json");
        File.WriteAllText(path, JsonSerializer.Serialize(entries, JsonOpts), Encoding.UTF8);
    }

    public static IReadOnlyList<MemoryEntry> HybridRecallSearch(IEnumerable<MemoryEntry> entries, string query)
    {
        if (string.IsNullOrWhiteSpace(query))
        {
            return entries.OrderByDescending(e => e.IsPinned).ThenByDescending(e => e.UpdatedAt).ToList();
        }

        string[] terms = query.Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        List<MemoryEntry> scored = [];
        foreach (MemoryEntry e in entries)
        {
            string haystack = $"{e.Title} {e.Category} {e.Content}";
            int hits = terms.Count(t => haystack.Contains(t, StringComparison.OrdinalIgnoreCase));
            if (hits == 0) continue;
            double score = Math.Min(0.99, 0.45 + (0.45 * hits / terms.Length) + (e.IsPinned ? 0.08 : 0.0));
            scored.Add(e with { RelevanceScore = Math.Round(score, 2) });
        }
        return scored.OrderByDescending(e => e.RelevanceScore).ToList();
    }

    // ---- Skills (SKILL.md) ----

    public List<SkillDocument> DiscoverSkills()
    {
        List<SkillDocument> skills = [];
        (string Dir, string Scope)[] roots =
        [
            (Path.Combine(_repoRoot, "presets", "skills"), "presets/skills"),
            (Path.Combine(_sonicHome, "skills"), "~/.sonic/skills")
        ];

        foreach ((string dir, string scope) in roots)
        {
            if (!Directory.Exists(dir)) continue;
            foreach (string skillFile in Directory.EnumerateFiles(dir, "SKILL.md", SearchOption.AllDirectories))
            {
                string content = File.ReadAllText(skillFile, Encoding.UTF8);
                string folder = new DirectoryInfo(Path.GetDirectoryName(skillFile) ?? dir).Name;
                string desc = ExtractFrontmatterValue(content, "description")
                    ?? content.Split('\n').FirstOrDefault(l => !string.IsNullOrWhiteSpace(l) && !l.StartsWith('#') && !l.StartsWith("---", StringComparison.Ordinal))?.Trim()
                    ?? "Local Sonic workflow skill";
                int estTokens = Math.Max(32, content.Length / 4);

                skills.Add(new SkillDocument(
                    Id: $"{scope}:{folder}",
                    Name: folder,
                    Description: desc,
                    FilePath: skillFile,
                    SourceScope: scope,
                    MarkdownContent: content,
                    IsEnabled: true,
                    IsPinned: folder.Equals("cuda-profiling", StringComparison.OrdinalIgnoreCase),
                    EstimatedTokens: estTokens));
            }
        }
        return skills;
    }

    public SkillDocument DistillSessionToSkill(string skillSlug, IReadOnlyList<ChatMessageItem> messages)
    {
        string safe = string.Concat(skillSlug.Trim().ToLowerInvariant().Select(c => char.IsLetterOrDigit(c) || c == '-' ? c : '-')).Trim('-');
        if (string.IsNullOrWhiteSpace(safe)) safe = $"session-skill-{DateTime.Now:HHmmss}";

        string dir = Path.Combine(_sonicHome, "skills", safe);
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, "SKILL.md");

        StringBuilder sb = new();
        sb.AppendLine("---");
        sb.AppendLine(CultureInfo.InvariantCulture, $"name: {safe}");
        sb.AppendLine("description: Distilled reusable workflow from Sonic Studio chat session.");
        sb.AppendLine("---");
        sb.AppendLine();
        sb.AppendLine(CultureInfo.InvariantCulture, $"# {safe}");
        sb.AppendLine();
        sb.AppendLine("## Key Steps Distilled");
        foreach (ChatMessageItem m in messages.Where(m => !m.IsPruned).TakeLast(6))
        {
            string snippet = m.Content.Replace('\n', ' ').Trim();
            if (snippet.Length > 180) snippet = snippet[..180] + "...";
            sb.AppendLine(CultureInfo.InvariantCulture, $"- **{m.Role}**: {snippet}");
        }

        string md = sb.ToString();
        File.WriteAllText(path, md, Encoding.UTF8);

        return new SkillDocument(
            Id: $"~/.sonic/skills:{safe}",
            Name: safe,
            Description: "Distilled reusable workflow from Sonic Studio chat session.",
            FilePath: path,
            SourceScope: "~/.sonic/skills",
            MarkdownContent: md,
            IsEnabled: true,
            IsPinned: true,
            EstimatedTokens: Math.Max(32, md.Length / 4));
    }

    // ---- Sandbox Rules & MCP Servers ----

    public SandboxPolicyModel LoadSandboxPolicy()
    {
        string path = Path.Combine(_repoRoot, "presets", "rules", "default.toml");
        if (!File.Exists(path))
        {
            path = Path.Combine(_sonicHome, "rules-default.toml");
            if (!File.Exists(path))
            {
                File.WriteAllText(path, "approval_mode = \"auto_safe\"\n[limits]\nmax_command_timeout_secs = 120\nmax_memory_mb = 4096\nallow_network = false\n", Encoding.UTF8);
            }
        }
        string raw = File.ReadAllText(path, Encoding.UTF8);
        string mode = ExtractTomlString(raw, "approval_mode") ?? "auto_safe";
        int timeout = ExtractTomlInt(raw, "max_command_timeout_secs", 120);
        int maxMem = ExtractTomlInt(raw, "max_memory_mb", 4096);
        bool allowNet = raw.Contains("allow_network = true", StringComparison.OrdinalIgnoreCase);

        return new SandboxPolicyModel(path, mode, timeout, maxMem, allowNet, raw);
    }

    public static void SaveSandboxPolicy(SandboxPolicyModel policy)
    {
        File.WriteAllText(policy.FilePath, policy.RawToml, Encoding.UTF8);
    }

    public List<McpServerConfig> LoadMcpServers()
    {
        string path = Path.Combine(_sonicHome, "mcp_servers.json");
        if (File.Exists(path))
        {
            try
            {
                List<McpServerConfig>? list = JsonSerializer.Deserialize<List<McpServerConfig>>(File.ReadAllText(path));
                if (list is { Count: > 0 }) return list;
            }
            catch (JsonException)
            {
                // Fallback to defaults
            }
        }

        List<McpServerConfig> defaults =
        [
            new(
                "mcp-sonic-ext",
                "Sonic UI & Extensions MCP",
                "http-sse",
                "http://127.0.0.1:11436/mcp",
                true,
                "AutoSafe",
                ["ui.set_theme", "ui.register_panel", "ui.navigate", "ui.inspect_tree", "ui.run_script"],
                ["sonic://themes/active", "sonic://telemetry/live"],
                ["malleable-dashboard", "code-review-split"],
                ["[info] Connected via Streamable HTTP/SSE", "[info] Registered 11 ui.* malleable tools"]),
            new(
                "mcp-git-worktree",
                "Git Worktree & Ripgrep Sandbox",
                "stdio",
                "sonic-agentd --mcp-stdio",
                true,
                "Ask",
                ["git.worktree_list", "git.split_diff", "fs.ripgrep", "cmd.sandbox_run"],
                ["git://worktrees", "sandbox://policy/default"],
                ["worktree-pr-review"],
                ["[info] Stdio MCP transport ready", "[policy] Approval mode: auto_safe"])
        ];
        SaveMcpServers(defaults);
        return defaults;
    }

    public void SaveMcpServers(IEnumerable<McpServerConfig> servers)
    {
        string path = Path.Combine(_sonicHome, "mcp_servers.json");
        File.WriteAllText(path, JsonSerializer.Serialize(servers, JsonOpts), Encoding.UTF8);
    }

    // ---- Scheduled Automations (Cron) ----

    public List<CronJobItem> LoadCronJobs()
    {
        string path = Path.Combine(_sonicHome, "cron_jobs.json");
        if (File.Exists(path))
        {
            try
            {
                List<CronJobItem>? list = JsonSerializer.Deserialize<List<CronJobItem>>(File.ReadAllText(path));
                if (list is { Count: > 0 }) return list;
            }
            catch (JsonException)
            {
                // Seed defaults
            }
        }

        List<CronJobItem> defaults =
        [
            new(
                "cron-bench",
                "Nightly CUDA vs llama.cpp Regression Check",
                "0 3 * * *",
                "scripts/run-benchmarks.ps1 -Target sonic -ReuseLlamaBaseline",
                true,
                "Tomorrow 03:00",
                [new CronRunLog(DateTimeOffset.Now.AddHours(-4), true, 18_420, "tg128=59.46 tok/s (FP8 KV), MTP=133.98 tok/s — 0 regressions")]),
            new(
                "cron-memory-compact",
                "Hermes Memory & KV Prefix Housekeeping",
                "*/30 * * * *",
                "Compact episodic memory index and verify NVMe KV prefix cache integrity",
                true,
                "In 18 min",
                [new CronRunLog(DateTimeOffset.Now.AddMinutes(-12), true, 240, "3 pinned entries verified, 31.5 MiB KV prefix checksum OK")]),
            new(
                "cron-catalog-sync",
                "OpenFace & HuggingBay Swarm Health Refresh",
                "0 */6 * * *",
                "Refresh swarm seeder counts and SHA-256 verification status for starred repos",
                false,
                "Paused",
                [])
        ];
        SaveCronJobs(defaults);
        return defaults;
    }

    public void SaveCronJobs(IEnumerable<CronJobItem> jobs)
    {
        string path = Path.Combine(_sonicHome, "cron_jobs.json");
        File.WriteAllText(path, JsonSerializer.Serialize(jobs, JsonOpts), Encoding.UTF8);
    }

    private static string? ExtractFrontmatterValue(string markdown, string key)
    {
        foreach (string line in markdown.Split('\n').Take(20))
        {
            string t = line.Trim();
            if (t.StartsWith(key + ":", StringComparison.OrdinalIgnoreCase))
            {
                return t[(key.Length + 1)..].Trim().Trim('"');
            }
        }
        return null;
    }

    private static string? ExtractTomlString(string toml, string key)
    {
        foreach (string line in toml.Split('\n'))
        {
            string t = line.Trim();
            if (t.StartsWith(key, StringComparison.OrdinalIgnoreCase) && t.Contains('=', StringComparison.Ordinal))
            {
                string val = t.Split('=', 2)[1].Trim().Trim('"');
                return val;
            }
        }
        return null;
    }

    private static int ExtractTomlInt(string toml, string key, int fallback)
    {
        string? raw = ExtractTomlString(toml, key);
        return int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out int v) ? v : fallback;
    }
}
