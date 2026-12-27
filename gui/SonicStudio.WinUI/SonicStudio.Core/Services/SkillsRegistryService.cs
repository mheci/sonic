using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

/// <summary>
/// skills.sh searchable catalog with Pre-install Trust Panel metadata, full SKILL.md &amp; script preview,
/// skills-lock.json integrity tracking, and 6-target multi-agent interop toggles.
/// </summary>
public sealed class SkillsRegistryService
{
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };

    private readonly List<RegistrySkillItem> _catalog = [];
    private readonly List<SkillLockEntry> _lockEntries = [];
    private readonly List<AgentInteropTarget> _interopTargets = [];

    public IReadOnlyList<RegistrySkillItem> Catalog => _catalog;
    public IReadOnlyList<SkillLockEntry> LockEntries => _lockEntries;
    public IReadOnlyList<AgentInteropTarget> InteropTargets => _interopTargets;

    public SkillsRegistryService()
    {
        SeedCatalog();
        SeedInteropTargets();
        SeedInitialLockEntries();
    }

    public IReadOnlyList<RegistrySkillItem> SearchRegistry(string? query)
    {
        if (string.IsNullOrWhiteSpace(query))
        {
            return _catalog.OrderByDescending(c => c.InstallCount).ToList();
        }
        string q = query.Trim();
        return _catalog
            .Where(c => c.Name.Contains(q, StringComparison.OrdinalIgnoreCase)
                || c.Slug.Contains(q, StringComparison.OrdinalIgnoreCase)
                || c.Publisher.Contains(q, StringComparison.OrdinalIgnoreCase)
                || c.Description.Contains(q, StringComparison.OrdinalIgnoreCase))
            .OrderByDescending(c => c.InstallCount)
            .ToList();
    }

    public SkillDocument? InstallFromRegistry(string slug, string sonicHome)
    {
        int idx = _catalog.FindIndex(c => c.Slug.Equals(slug, StringComparison.OrdinalIgnoreCase));
        if (idx < 0) return null;

        RegistrySkillItem item = _catalog[idx];
        string safeFolder = item.Slug.Replace('/', '-');
        string targetDir = Path.Combine(sonicHome, "skills", safeFolder);
        Directory.CreateDirectory(targetDir);

        string skillPath = Path.Combine(targetDir, "SKILL.md");
        File.WriteAllText(skillPath, item.SkillMarkdownPreview, Encoding.UTF8);

        _catalog[idx] = item with { IsInstalled = true };

        _lockEntries.RemoveAll(l => l.Slug.Equals(item.Slug, StringComparison.OrdinalIgnoreCase));
        _lockEntries.Add(new SkillLockEntry(
            item.Slug,
            item.Version,
            item.Sha256,
            "https://skills.sh/" + item.Slug,
            DateTimeOffset.UtcNow));

        SaveLockfile(sonicHome);

        return new SkillDocument(
            Id: $"~/.sonic/skills:{safeFolder}",
            Name: item.Name,
            Description: item.Description,
            FilePath: skillPath,
            SourceScope: "~/.sonic/skills",
            MarkdownContent: item.SkillMarkdownPreview,
            IsEnabled: true,
            IsPinned: false,
            EstimatedTokens: Math.Max(32, item.SkillMarkdownPreview.Length / 4));
    }

    public bool ToggleInteropTarget(string key, bool enabled)
    {
        int idx = _interopTargets.FindIndex(t => t.Key.Equals(key, StringComparison.OrdinalIgnoreCase));
        if (idx < 0) return false;
        _interopTargets[idx] = _interopTargets[idx] with { Enabled = enabled };
        return true;
    }

    public string FormatLockfileJson()
    {
        var doc = new
        {
            schema_version = 1,
            interop_roots = _interopTargets.Where(t => t.Enabled).Select(t => t.FolderName).ToArray(),
            skills = _lockEntries
        };
        return JsonSerializer.Serialize(doc, JsonOpts);
    }

    private void SaveLockfile(string sonicHome)
    {
        string path = Path.Combine(sonicHome, "skills-lock.json");
        File.WriteAllText(path, FormatLockfileJson(), Encoding.UTF8);
    }

    private static string Sha(string text)
        => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

    private void SeedInteropTargets()
    {
        _interopTargets.AddRange(
        [
            new("sonic", ".sonic", "Sonic Native (.sonic/skills)", true),
            new("agents", ".agents", "Open Agents (.agents/skills)", true),
            new("claude", ".claude", "Claude Code (.claude/skills)", true),
            new("cursor", ".cursor", "Cursor (.cursor/skills)", true),
            new("github", ".github", "GitHub Copilot (.github/skills)", false),
            new("gemini", ".gemini", "Gemini CLI (.gemini/skills)", true)
        ]);
    }

    private void SeedInitialLockEntries()
    {
        _lockEntries.Add(new SkillLockEntry(
            "sonic-labs/cuda-sm89-profiler",
            "1.4.2",
            Sha("sonic-labs/cuda-sm89-profiler@1.4.2"),
            "https://skills.sh/sonic-labs/cuda-sm89-profiler",
            DateTimeOffset.UtcNow.AddDays(-2)));
    }

    private void SeedCatalog()
    {
        const string cudaMd = """
        ---
        name: cuda-sm89-profiler
        version: 1.4.2
        description: Automated Nsight Compute & FP8_E4M3 kernel occupancy profiling for Ada Lovelace GPUs.
        ---

        # CUDA sm_89 Kernel Profiler

        1. Run `ncu --set full` on decode & paged-attention kernels.
        2. Verify shared-memory bank conflicts < 1% and register spill = 0 bytes.
        3. Compare FP8_E4M3 KV throughput against q8_0 baseline.
        """;

        const string winuiMd = """
        ---
        name: winui3-120fps-audit
        version: 2.1.0
        description: Audits WinUI 3 apps for UI-thread stalls, virtualization misses, Mica backdrop, and RTL FlowDirection.
        ---

        # WinUI 3 120 FPS Audit

        - Ensure zero synchronous I/O on DispatcherQueue thread.
        - Verify ListView virtualization & 60 Hz token coalescing.
        - Validate both en-US LTR and ar-SA RTL layouts.
        """;

        const string secMd = """
        ---
        name: sandbox-acl-hardener
        version: 1.2.0
        description: Verifies Windows AppContainer & Linux Landlock rules, CoW overlays, and secret-free diffs.
        ---

        # Sandbox ACL Hardener

        - Inspect effective capabilities before executing shell tools.
        - Deny credential paths (~/.ssh, ~/.aws, .env).
        - Verify SHA-256 hash chain on every audit log write.
        """;

        const string rustMd = """
        ---
        name: rust-clippy-zero-warn
        version: 1.8.0
        description: Enforces cargo fmt, clippy -D warnings, and strict workspace tests without #[allow] escapes.
        ---

        # Rust Zero-Warning Discipline

        - Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test`.
        - Never introduce `#[allow(warnings)]` or unjustified `.unwrap()`.
        """;

        _catalog.AddRange(
        [
            new("sonic-labs/cuda-sm89-profiler", "CUDA sm_89 Profiler", "sonic-labs", "Automated Nsight Compute & FP8_E4M3 kernel profiling for RTX 40-series GPUs.", 48_200, 1_420, "Verified", "Passed", "Apache-2.0", "1.4.2", cudaMd, "#!/usr/bin/env bash\nset -euo pipefail\nncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed \"$1\"", Sha(cudaMd), true),
            new("microsoft-community/winui3-120fps-audit", "WinUI 3 120 FPS Audit", "microsoft-community", "Audits WinUI 3 desktop apps for UI-thread stalls, Mica backdrop, and RTL FlowDirection.", 31_650, 980, "Verified", "Passed", "MIT", "2.1.0", winuiMd, "pwsh -NoProfile -Command \"dotnet build -c Release -p:TreatWarningsAsErrors=true\"", Sha(winuiMd), false),
            new("sonic-labs/sandbox-acl-hardener", "Sandbox ACL Hardener", "sonic-labs", "Verifies Windows AppContainer & Landlock rules, CoW overlay safety, and audit chains.", 22_910, 815, "Verified", "Passed", "Apache-2.0", "1.2.0", secMd, "# Read-only verification script (no network, no writes)\nrg --hidden 'AKIA|BEGIN PRIVATE KEY' .", Sha(secMd), false),
            new("rust-lang-tools/rust-clippy-zero-warn", "Rust Clippy Zero-Warn", "rust-lang-tools", "Enforces zero-warning Rust builds, clippy pedantic checks, and workspace test gates.", 64_100, 2_190, "Trusted", "Reviewed", "MIT", "1.8.0", rustMd, "cargo clippy --all-targets -- -D warnings && cargo test", Sha(rustMd), false)
        ]);
    }
}
