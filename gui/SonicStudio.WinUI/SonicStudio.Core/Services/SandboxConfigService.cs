using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

/// <summary>
/// Per-session sandbox configurator, effective-capabilities inspector,
/// Copy-on-Write (CoW) overlay controller, and SHA-256 hash-chained audit log.
/// </summary>
public sealed class SandboxConfigService
{
    private const string GenesisHash = "0000000000000000000000000000000000000000000000000000000000000000";

    private readonly string _workspaceRoot;
    private readonly List<CowOverlayEntry> _overlayEntries = [];
    private readonly List<AuditLogEntry> _auditLog = [];

    public SandboxProfileKind ActiveProfile { get; private set; } = SandboxProfileKind.Standard;
    public IReadOnlyList<CowOverlayEntry> OverlayEntries => _overlayEntries;
    public IReadOnlyList<AuditLogEntry> AuditLog => _auditLog;

    public event Action? Changed;

    public SandboxConfigService(string workspaceRoot)
    {
        _workspaceRoot = workspaceRoot;
        SeedInitialOverlayAndAudit();
    }

    public CapabilitiesReport SetProfile(SandboxProfileKind profile, SandboxPolicyModel? customPolicy = null)
    {
        ActiveProfile = profile;
        AppendAudit("user", "sandbox.profile_change", profile.ToString(), "Allowed");
        Changed?.Invoke();
        return BuildCapabilitiesReport(profile, _workspaceRoot, customPolicy);
    }

    public CapabilitiesReport GetEffectiveCapabilities(SandboxPolicyModel? customPolicy = null)
        => BuildCapabilitiesReport(ActiveProfile, _workspaceRoot, customPolicy);

    public static CapabilitiesReport BuildCapabilitiesReport(
        SandboxProfileKind profile,
        string workspaceRoot,
        SandboxPolicyModel? customPolicy = null)
    {
        string worktree = string.IsNullOrWhiteSpace(workspaceRoot) ? "." : workspaceRoot;
        return profile switch
        {
            SandboxProfileKind.Strict => new CapabilitiesReport(
                Profile: SandboxProfileKind.Strict,
                Summary: "Zero network, read-only workspace with CoW overlay writes only, strict allowlisted tools.",
                FileSystemReadRoots: [worktree],
                FileSystemWriteRoots: [Path.Combine(worktree, ".sonic", "cow-overlay")],
                BlockedPaths: ["~/.ssh", "~/.aws", "~/.gnupg", "%APPDATA%\\Credentials", ".env"],
                NetworkPolicy: "Denied (Air-gapped loopback only)",
                AllowedHosts: ["127.0.0.1:11435", "127.0.0.1:11436"],
                ShellExecAllowed: false,
                AllowedCommands: ["git status", "git diff", "rg", "fd"],
                DeniedCommands: ["rm -rf", "git push", "curl", "powershell -EncodedCommand", "cmd /c del"],
                MaxTimeoutSeconds: 30,
                MaxMemoryMb: 2048,
                CanAccessGitWrite: false,
                CanAccessGpu: true,
                CanModifyEnv: false,
                CowOverlayEnabled: true),

            SandboxProfileKind.Relaxed => new CapabilitiesReport(
                Profile: SandboxProfileKind.Relaxed,
                Summary: "Full workspace read/write, package registry HTTPS access, build/test shell tools permitted.",
                FileSystemReadRoots: [worktree, "~/.sonic", "~/.cargo", "~/.nuget"],
                FileSystemWriteRoots: [worktree, Path.GetTempPath()],
                BlockedPaths: ["~/.ssh/id_*", "~/.aws/credentials"],
                NetworkPolicy: "Allowlisted Registries + Localhost",
                AllowedHosts: ["127.0.0.1", "huggingface.co", "api.nuget.org", "crates.io", "skills.sh", "github.com"],
                ShellExecAllowed: true,
                AllowedCommands: ["dotnet", "cargo", "cmake", "git", "rg", "fd", "pwsh", "python", "uv", "bun"],
                DeniedCommands: ["git push --force", "format", "diskpart", "reg delete"],
                MaxTimeoutSeconds: 300,
                MaxMemoryMb: 8192,
                CanAccessGitWrite: true,
                CanAccessGpu: true,
                CanModifyEnv: true,
                CowOverlayEnabled: false),

            SandboxProfileKind.Custom => new CapabilitiesReport(
                Profile: SandboxProfileKind.Custom,
                Summary: $"Custom TOML policy ({customPolicy?.ApprovalMode ?? "auto_safe"}), {customPolicy?.MaxCommandTimeoutSecs ?? 120}s timeout, {customPolicy?.MaxMemoryMb ?? 4096} MiB cap.",
                FileSystemReadRoots: [worktree, "~/.sonic"],
                FileSystemWriteRoots: [worktree, Path.Combine(worktree, ".sonic", "cow-overlay")],
                BlockedPaths: ["~/.ssh", "~/.aws", ".env"],
                NetworkPolicy: (customPolicy?.AllowNetwork ?? false) ? "Custom Allowlist Enabled" : "Localhost Only (TOML allow_network=false)",
                AllowedHosts: (customPolicy?.AllowNetwork ?? false)
                    ? ["127.0.0.1", "huggingface.co", "skills.sh"]
                    : ["127.0.0.1:11435", "127.0.0.1:11436"],
                ShellExecAllowed: true,
                AllowedCommands: ["dotnet", "cargo", "git", "rg", "fd"],
                DeniedCommands: ["git push", "rm -rf", "shutdown"],
                MaxTimeoutSeconds: customPolicy?.MaxCommandTimeoutSecs ?? 120,
                MaxMemoryMb: customPolicy?.MaxMemoryMb ?? 4096,
                CanAccessGitWrite: true,
                CanAccessGpu: true,
                CanModifyEnv: false,
                CowOverlayEnabled: true),

            _ => new CapabilitiesReport(
                Profile: SandboxProfileKind.Standard,
                Summary: "Workspace-jailed CoW overlay writes, safe build/test shell commands, no outbound internet except local engine.",
                FileSystemReadRoots: [worktree, "~/.sonic/skills"],
                FileSystemWriteRoots: [Path.Combine(worktree, ".sonic", "cow-overlay"), Path.Combine(worktree, ".worktrees")],
                BlockedPaths: ["~/.ssh", "~/.aws", "~/.gnupg", ".env", "C:\\Windows\\System32"],
                NetworkPolicy: "Loopback + Verified Model/Skill Mirrors",
                AllowedHosts: ["127.0.0.1:11435", "127.0.0.1:11436", "skills.sh"],
                ShellExecAllowed: true,
                AllowedCommands: ["dotnet build", "dotnet test", "cargo check", "cargo test", "git status", "git diff", "rg"],
                DeniedCommands: ["git push", "git reset --hard", "rm -rf /", "curl | sh"],
                MaxTimeoutSeconds: 120,
                MaxMemoryMb: 4096,
                CanAccessGitWrite: true,
                CanAccessGpu: true,
                CanModifyEnv: false,
                CowOverlayEnabled: true)
        };
    }

    public int DiscardOverlay()
    {
        int count = _overlayEntries.Count;
        _overlayEntries.Clear();
        AppendAudit("user", "cow.discard", $"{count} staged overlay file(s)", "Discarded");
        Changed?.Invoke();
        return count;
    }

    public int PromoteOverlay()
    {
        int count = _overlayEntries.Count;
        _overlayEntries.Clear();
        AppendAudit("user", "cow.promote", $"{count} staged overlay file(s) -> worktree", "Promoted");
        Changed?.Invoke();
        return count;
    }

    public AuditLogEntry AppendAudit(string actor, string action, string target, string outcome)
    {
        int seq = _auditLog.Count + 1;
        DateTimeOffset ts = DateTimeOffset.UtcNow;
        string prevHash = _auditLog.Count == 0 ? GenesisHash : _auditLog[^1].EntryHash;
        string hash = ComputeEntryHash(seq, ts, actor, action, target, outcome, prevHash);

        AuditLogEntry entry = new(seq, ts, actor, action, target, outcome, prevHash, hash);
        _auditLog.Add(entry);
        return entry;
    }

    public static (bool IsValid, int VerifiedCount, string? FailureReason) VerifyAuditChain(IReadOnlyList<AuditLogEntry> entries)
    {
        string expectedPrev = GenesisHash;
        for (int i = 0; i < entries.Count; i++)
        {
            AuditLogEntry e = entries[i];
            if (e.Sequence != i + 1)
            {
                return (false, i, $"Sequence mismatch at index {i}: expected {i + 1}, got {e.Sequence}.");
            }
            if (!e.PreviousHash.Equals(expectedPrev, StringComparison.OrdinalIgnoreCase))
            {
                return (false, i, $"Broken hash link at sequence #{e.Sequence}.");
            }
            string recomputed = ComputeEntryHash(e.Sequence, e.Timestamp, e.Actor, e.Action, e.Target, e.Outcome, e.PreviousHash);
            if (!e.EntryHash.Equals(recomputed, StringComparison.OrdinalIgnoreCase))
            {
                return (false, i, $"Tampered entry hash at sequence #{e.Sequence}.");
            }
            expectedPrev = e.EntryHash;
        }
        return (true, entries.Count, null);
    }

    public static string ComputeEntryHash(
        int sequence,
        DateTimeOffset timestamp,
        string actor,
        string action,
        string target,
        string outcome,
        string previousHash)
    {
        string canonical = string.Create(
            CultureInfo.InvariantCulture,
            $"{sequence}|{timestamp.ToUnixTimeMilliseconds()}|{actor}|{action}|{target}|{outcome}|{previousHash}");
        byte[] digest = SHA256.HashData(Encoding.UTF8.GetBytes(canonical));
        return Convert.ToHexStringLower(digest);
    }

    private void SeedInitialOverlayAndAudit()
    {
        _overlayEntries.AddRange(
        [
            new CowOverlayEntry(
                "engine/src/kv_pool.cu",
                "Modified",
                24,
                9,
                "@@ -112,4 +112,6 @@\n-  float4 load = ptr[tid];\n+  __nv_fp8x4_e4m3 load = reinterpret_cast<const __nv_fp8x4_e4m3*>(ptr)[tid];\n+  __syncwarp();"),
            new CowOverlayEntry(
                "crates/sonic-sandbox/src/win_appcontainer.rs",
                "Modified",
                18,
                3,
                "@@ -64,2 +64,6 @@\n+  acl.deny_path(\"~/.ssh\")?;\n+  acl.allow_cow_overlay(overlay_dir)?;"),
            new CowOverlayEntry(
                "presets/rules/session-strict.toml",
                "Added",
                14,
                0,
                "+profile = \"strict\"\n+cow_overlay = true\n+allow_network = false")
        ]);

        AppendAudit("sonic-harness", "sandbox.init", "AppContainer + CoW overlay", "Active");
        AppendAudit("implementer", "fs.write_overlay", "engine/src/kv_pool.cu", "Allowed (CoW)");
        AppendAudit("security-auditor", "policy.deny", "read ~/.ssh/id_ed25519", "Blocked");
        AppendAudit("tester", "shell.exec", "dotnet test SonicStudio.Tests.csproj", "Allowed (0.3s)");
    }
}
