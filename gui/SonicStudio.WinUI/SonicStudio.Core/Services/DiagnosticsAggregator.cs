using System.Globalization;
using System.Text;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

/// <summary>
/// Manages status for Sonic's 18 managed LSP servers and 32 code checkers,
/// aggregating unified diagnostics with Severity/File/Checker grouping,
/// new-since-baseline delta filtering, Fix-All preview, and Build Fixer handoff.
/// </summary>
public sealed class DiagnosticsAggregator
{
    private readonly List<LspServerInfo> _lspServers = [];
    private readonly List<CodeCheckerInfo> _checkers = [];
    private readonly List<UnifiedDiagnostic> _diagnostics = [];

    public IReadOnlyList<LspServerInfo> LspServers => _lspServers;
    public IReadOnlyList<CodeCheckerInfo> Checkers => _checkers;
    public IReadOnlyList<UnifiedDiagnostic> Diagnostics => _diagnostics;

    public event Action? Changed;

    public DiagnosticsAggregator()
    {
        Seed18LspServers();
        Seed32Checkers();
        SeedSampleDiagnostics();
    }

    public IReadOnlyList<DiagnosticGroup> GroupDiagnostics(
        DiagnosticsGroupBy groupBy,
        bool onlyNewDelta = false,
        DiagnosticSeverity? maxSeverity = null)
    {
        IEnumerable<UnifiedDiagnostic> filtered = _diagnostics;
        if (onlyNewDelta)
        {
            filtered = filtered.Where(d => d.IsNewSinceBaseline);
        }
        if (maxSeverity is DiagnosticSeverity sev)
        {
            filtered = filtered.Where(d => d.Severity <= sev);
        }

        Func<UnifiedDiagnostic, string> selector = groupBy switch
        {
            DiagnosticsGroupBy.File => d => d.FilePath,
            DiagnosticsGroupBy.Checker => d => d.SourceChecker,
            _ => d => d.Severity.ToString()
        };

        return filtered
            .GroupBy(selector, StringComparer.OrdinalIgnoreCase)
            .Select(g =>
            {
                List<UnifiedDiagnostic> items = g.OrderBy(x => x.Severity).ThenBy(x => x.FilePath, StringComparer.OrdinalIgnoreCase).ThenBy(x => x.Line).ToList();
                return new DiagnosticGroup(
                    GroupKey: g.Key,
                    Count: items.Count,
                    ErrorCount: items.Count(x => x.Severity == DiagnosticSeverity.Error),
                    WarningCount: items.Count(x => x.Severity == DiagnosticSeverity.Warning),
                    Items: items);
            })
            .OrderByDescending(g => g.ErrorCount)
            .ThenByDescending(g => g.WarningCount)
            .ThenBy(g => g.GroupKey, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    public string BuildFixAllPreview(bool onlyNewDelta = false)
    {
        List<UnifiedDiagnostic> fixable = _diagnostics
            .Where(d => d.CanAutoFix && (!onlyNewDelta || d.IsNewSinceBaseline))
            .ToList();

        if (fixable.Count == 0)
        {
            return "No auto-fixable diagnostics in the current filter.";
        }

        StringBuilder sb = new();
        sb.AppendLine(CultureInfo.InvariantCulture, $"Fix-All Preview ({fixable.Count} safe auto-fixes):");
        foreach (UnifiedDiagnostic d in fixable)
        {
            sb.AppendLine(CultureInfo.InvariantCulture, $"  [{d.SourceChecker} {d.Code}] {d.FilePath}:{d.Line}:{d.Column}");
            sb.AppendLine(CultureInfo.InvariantCulture, $"    -> {d.ProposedFix ?? "Apply checker autofix"}");
        }
        return sb.ToString();
    }

    public int ApplyAutoFixes(bool onlyNewDelta = false)
    {
        int removed = _diagnostics.RemoveAll(d => d.CanAutoFix && (!onlyNewDelta || d.IsNewSinceBaseline));
        if (removed > 0)
        {
            RecountCheckerIssues();
            Changed?.Invoke();
        }
        return removed;
    }

    public bool ToggleChecker(string checkerId, bool enabled)
    {
        int idx = _checkers.FindIndex(c => c.Id.Equals(checkerId, StringComparison.OrdinalIgnoreCase));
        if (idx < 0) return false;
        _checkers[idx] = _checkers[idx] with { Enabled = enabled };
        Changed?.Invoke();
        return true;
    }

    public bool RestartLspServer(string lspId)
    {
        int idx = _lspServers.FindIndex(s => s.Id.Equals(lspId, StringComparison.OrdinalIgnoreCase));
        if (idx < 0) return false;
        _lspServers[idx] = _lspServers[idx] with { Status = "Running", LatencyMs = 14 };
        Changed?.Invoke();
        return true;
    }

    public string TriggerBuildFixerSummary(bool onlyNewDelta = false)
    {
        List<UnifiedDiagnostic> blockers = _diagnostics
            .Where(d => d.Severity <= DiagnosticSeverity.Warning && (!onlyNewDelta || d.IsNewSinceBaseline))
            .ToList();
        return blockers.Count == 0
            ? "Build Fixer: 0 errors/warnings detected — build gate is green."
            : $"Build Fixer dispatched for {blockers.Count} issue(s) ({blockers.Count(b => b.Severity == DiagnosticSeverity.Error)} errors, {blockers.Count(b => b.Severity == DiagnosticSeverity.Warning)} warnings).";
    }

    public void AddDiagnostic(UnifiedDiagnostic diagnostic)
    {
        _diagnostics.Add(diagnostic);
        RecountCheckerIssues();
        Changed?.Invoke();
    }

    private void RecountCheckerIssues()
    {
        for (int i = 0; i < _checkers.Count; i++)
        {
            CodeCheckerInfo c = _checkers[i];
            int count = _diagnostics.Count(d => d.SourceChecker.Equals(c.Name, StringComparison.OrdinalIgnoreCase)
                || d.SourceChecker.Equals(c.Id, StringComparison.OrdinalIgnoreCase));
            _checkers[i] = c with { IssuesFound = count };
        }
    }

    private void Seed18LspServers()
    {
        _lspServers.AddRange(
        [
            new("lsp-rust", "rust-analyzer", "Rust", "rust-analyzer", "Running", true, 1, 18),
            new("lsp-cpp", "clangd", "C / C++ / CUDA", "clangd", "Running", true, 1, 12),
            new("lsp-csharp", "csharp-ls", "C# / WinUI 3", "csharp-ls", "Running", true, 0, 22),
            new("lsp-ts", "typescript-language-server", "TypeScript / JS", "typescript-language-server", "Running", true, 1, 15),
            new("lsp-py", "basedpyright", "Python", "basedpyright-langserver", "Running", true, 1, 19),
            new("lsp-go", "gopls", "Go", "gopls", "Idle", true, 0, 11),
            new("lsp-zig", "zls", "Zig", "zls", "Idle", true, 0, 9),
            new("lsp-java", "jdtls", "Java", "jdtls", "Stopped", true, 0, 0),
            new("lsp-lua", "lua-language-server", "Lua", "lua-language-server", "Idle", true, 0, 10),
            new("lsp-bash", "bash-language-server", "Bash / Shell", "bash-language-server", "Running", true, 1, 14),
            new("lsp-yaml", "yaml-language-server", "YAML", "yaml-language-server", "Running", true, 0, 8),
            new("lsp-toml", "taplo", "TOML", "taplo", "Running", true, 0, 6),
            new("lsp-json", "vscode-json-languageserver", "JSON", "vscode-json-language-server", "Running", true, 0, 7),
            new("lsp-html", "html-languageserver", "HTML", "vscode-html-language-server", "Idle", true, 0, 9),
            new("lsp-css", "css-languageserver", "CSS", "vscode-css-language-server", "Idle", true, 0, 9),
            new("lsp-md", "marksman", "Markdown", "marksman", "Running", true, 1, 8),
            new("lsp-docker", "docker-langserver", "Dockerfile", "docker-langserver", "Idle", true, 0, 11),
            new("lsp-sql", "sqls", "SQL", "sqls", "Idle", true, 0, 13)
        ]);
    }

    private void Seed32Checkers()
    {
        _checkers.AddRange(
        [
            new("clippy", "cargo clippy", "Linter", "Rust", true, true, 0),
            new("rustfmt", "rustfmt", "Formatter", "Rust", true, true, 0),
            new("clang-tidy", "clang-tidy", "Static Analysis", "C/C++/CUDA", true, true, 0),
            new("cppcheck", "cppcheck", "Static Analysis", "C/C++", true, false, 0),
            new("roslyn", "roslyn-analyzers", "Compiler/Analyzer", "C#", true, true, 0),
            new("dotnet-format", "dotnet-format", "Formatter", "C#", true, true, 0),
            new("ruff", "ruff", "Linter/Formatter", "Python", true, true, 0),
            new("ty", "ty", "Type Checker", "Python", true, false, 0),
            new("mypy", "mypy", "Type Checker", "Python", false, false, 0),
            new("bandit", "bandit", "Security", "Python", true, false, 0),
            new("tsc", "tsc --noEmit", "Type Checker", "TypeScript", true, false, 0),
            new("biome", "biome", "Linter/Formatter", "JS/TS/JSON", true, true, 0),
            new("oxlint", "oxlint", "Linter", "JS/TS", true, true, 0),
            new("eslint", "eslint", "Linter", "JS/TS", false, true, 0),
            new("golangci-lint", "golangci-lint", "Meta-Linter", "Go", true, true, 0),
            new("go-vet", "go vet", "Static Analysis", "Go", true, false, 0),
            new("zig-check", "zig ast-check", "Compiler", "Zig", true, false, 0),
            new("shellcheck", "shellcheck", "Linter", "Bash/sh", true, false, 0),
            new("shfmt", "shfmt", "Formatter", "Bash/sh", true, true, 0),
            new("psscriptanalyzer", "PSScriptAnalyzer", "Linter", "PowerShell", true, true, 0),
            new("hadolint", "hadolint", "Linter", "Dockerfile", true, false, 0),
            new("yamllint", "yamllint", "Linter", "YAML", true, false, 0),
            new("taplo-check", "taplo check", "Schema/Lint", "TOML", true, true, 0),
            new("markdownlint", "markdownlint", "Linter", "Markdown", true, true, 0),
            new("actionlint", "actionlint", "CI/Workflow", "GitHub Actions", true, false, 0),
            new("semgrep", "semgrep", "SAST Security", "Polyglot", true, false, 0),
            new("gitleaks", "gitleaks", "Secret Scanner", "All", true, false, 0),
            new("trivy", "trivy", "Vuln/SBOM", "Containers/Lockfiles", true, false, 0),
            new("stylelint", "stylelint", "Linter", "CSS", true, true, 0),
            new("sqlfluff", "sqlfluff", "Linter", "SQL", true, true, 0),
            new("buf-lint", "buf lint", "Schema", "Protobuf", true, false, 0),
            new("ktlint", "ktlint", "Linter", "Kotlin", false, true, 0)
        ]);
    }

    private void SeedSampleDiagnostics()
    {
        _diagnostics.AddRange(
        [
            new("diag-1", "crates/sonic-agentd/src/ipc.rs", 142, 18, DiagnosticSeverity.Error, "cargo clippy", "E0308", "mismatched types: expected `u64`, found `usize`", IsNewSinceBaseline: true, CanAutoFix: true, ProposedFix: "Cast frame_len with `u64::try_from(frame_len)?`"),
            new("diag-2", "engine/src/kv_pool.cu", 209, 9, DiagnosticSeverity.Warning, "clang-tidy", "bugprone-narrowing-conversions", "narrowing conversion from `size_t` to `int` in page offset calculation", IsNewSinceBaseline: true, CanAutoFix: true, ProposedFix: "Use `uint32_t` index with explicit bounds check"),
            new("diag-3", "scripts/launch-sonic.ps1", 48, 5, DiagnosticSeverity.Warning, "PSScriptAnalyzer", "PSAvoidUsingWriteHost", "Consider using Write-Information or structured log output", IsNewSinceBaseline: false, CanAutoFix: true, ProposedFix: "Replace Write-Host with Write-Output"),
            new("diag-4", "tools/eval_runner.py", 87, 12, DiagnosticSeverity.Warning, "ruff", "F401", "`os` imported but unused", IsNewSinceBaseline: true, CanAutoFix: true, ProposedFix: "Remove unused import `os`"),
            new("diag-5", "docs/ARCHITECTURE.md", 61, 1, DiagnosticSeverity.Info, "markdownlint", "MD013", "Line length exceeds 120 characters", IsNewSinceBaseline: false, CanAutoFix: false, ProposedFix: null),
            new("diag-6", "scripts/ci-check.sh", 22, 14, DiagnosticSeverity.Warning, "shellcheck", "SC2086", "Double quote to prevent globbing and word splitting", IsNewSinceBaseline: false, CanAutoFix: true, ProposedFix: "Quote \"$BUILD_DIR\"")
        ]);
        RecountCheckerIssues();
    }
}
