using System.Diagnostics;
using System.Text;
using SonicStudio.Core.Models;

namespace SonicStudio.Core.Services;

public sealed class GitWorktreeService
{
    private readonly string _repoRoot;

    public GitWorktreeService(string repoRoot)
    {
        _repoRoot = repoRoot;
    }

    public async Task<IReadOnlyList<GitWorktreeInfo>> ListWorktreesAsync(CancellationToken ct = default)
    {
        (int exit, string stdout, _) = await RunGitAsync("worktree list --porcelain", _repoRoot, ct).ConfigureAwait(false);
        if (exit != 0 || string.IsNullOrWhiteSpace(stdout))
        {
            return [];
        }

        List<GitWorktreeInfo> list = [];
        string? path = null;
        string? head = null;
        string? branch = null;
        bool bare = false;

        foreach (string rawLine in stdout.Split('\n'))
        {
            string line = rawLine.Trim();
            if (string.IsNullOrEmpty(line))
            {
                if (path is not null)
                {
                    int modCount = await CountModifiedAsync(path, ct).ConfigureAwait(false);
                    bool isCur = Path.GetFullPath(path).Equals(Path.GetFullPath(_repoRoot), StringComparison.OrdinalIgnoreCase);
                    list.Add(new GitWorktreeInfo(path, branch ?? "(detached)", head ?? "", bare, isCur, modCount));
                }
                path = null;
                head = null;
                branch = null;
                bare = false;
                continue;
            }

            if (line.StartsWith("worktree ", StringComparison.Ordinal)) path = line["worktree ".Length..].Trim();
            else if (line.StartsWith("HEAD ", StringComparison.Ordinal)) head = line["HEAD ".Length..].Trim();
            else if (line.StartsWith("branch ", StringComparison.Ordinal)) branch = line["branch ".Length..].Replace("refs/heads/", string.Empty, StringComparison.Ordinal).Trim();
            else if (line == "bare") bare = true;
        }

        if (path is not null)
        {
            int modCount = await CountModifiedAsync(path, ct).ConfigureAwait(false);
            bool isCur = Path.GetFullPath(path).Equals(Path.GetFullPath(_repoRoot), StringComparison.OrdinalIgnoreCase);
            list.Add(new GitWorktreeInfo(path, branch ?? "(detached)", head ?? "", bare, isCur, modCount));
        }

        return list;
    }

    public async Task<(bool Ok, string Output)> AddWorktreeAsync(string branchName, CancellationToken ct = default)
    {
        string safeSlug = string.Concat(branchName.Trim().Select(c => char.IsLetterOrDigit(c) || c is '-' or '_' ? c : '-'));
        if (string.IsNullOrWhiteSpace(safeSlug)) return (false, "Branch name cannot be empty.");
        string wtPath = Path.Combine(_repoRoot, ".worktrees", safeSlug);
        (int exit, string stdout, string stderr) = await RunGitAsync($"worktree add -b \"{branchName.Trim()}\" \"{wtPath}\"", _repoRoot, ct).ConfigureAwait(false);
        return (exit == 0, string.IsNullOrWhiteSpace(stderr) ? stdout : $"{stdout}\n{stderr}".Trim());
    }

    public async Task<(bool Ok, string Output)> RemoveWorktreeAsync(string worktreePath, CancellationToken ct = default)
    {
        (int exit, string stdout, string stderr) = await RunGitAsync($"worktree remove \"{worktreePath}\"", _repoRoot, ct).ConfigureAwait(false);
        return (exit == 0, string.IsNullOrWhiteSpace(stderr) ? stdout : $"{stdout}\n{stderr}".Trim());
    }

    public static async Task<(bool Ok, string Output)> MergeBranchAsync(string branchName, string targetWorktreePath, CancellationToken ct = default)
    {
        (int exit, string stdout, string stderr) = await RunGitAsync($"merge --no-ff \"{branchName}\"", targetWorktreePath, ct).ConfigureAwait(false);
        return (exit == 0, string.IsNullOrWhiteSpace(stderr) ? stdout : $"{stdout}\n{stderr}".Trim());
    }

    public static async Task<(bool Ok, string Output)> RebaseBranchAsync(string ontoBranch, string targetWorktreePath, CancellationToken ct = default)
    {
        (int exit, string stdout, string stderr) = await RunGitAsync($"rebase \"{ontoBranch}\"", targetWorktreePath, ct).ConfigureAwait(false);
        return (exit == 0, string.IsNullOrWhiteSpace(stderr) ? stdout : $"{stdout}\n{stderr}".Trim());
    }

    public static async Task<(bool Ok, string Output)> StageAllAndCommitAsync(string worktreePath, string commitMessage, CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(commitMessage)) return (false, "Commit message cannot be empty.");
        (int addExit, _, string addErr) = await RunGitAsync("add -A", worktreePath, ct).ConfigureAwait(false);
        if (addExit != 0) return (false, addErr);
        string escaped = commitMessage.Replace("\"", "\\\"", StringComparison.Ordinal);
        (int exit, string stdout, string stderr) = await RunGitAsync($"commit -m \"{escaped}\"", worktreePath, ct).ConfigureAwait(false);
        return (exit == 0, string.IsNullOrWhiteSpace(stderr) ? stdout : $"{stdout}\n{stderr}".Trim());
    }

    public static async Task<IReadOnlyList<DiffFileEntry>> GetSplitDiffsAsync(string worktreePath, CancellationToken ct = default)
    {
        (_, string diffText, _) = await RunGitAsync("diff --unified=3", worktreePath, ct).ConfigureAwait(false);
        if (string.IsNullOrWhiteSpace(diffText))
        {
            (_, diffText, _) = await RunGitAsync("diff --cached --unified=3", worktreePath, ct).ConfigureAwait(false);
        }
        return ParseUnifiedDiffToSplit(diffText);
    }

    public static IReadOnlyList<DiffFileEntry> ParseUnifiedDiffToSplit(string unifiedDiff)
    {
        if (string.IsNullOrWhiteSpace(unifiedDiff)) return [];

        List<DiffFileEntry> files = [];
        string? currentFile = null;
        List<SplitDiffRow> rows = [];
        int adds = 0;
        int dels = 0;
        int leftLine = 0;
        int rightLine = 0;

        Queue<(int Line, string Text)> pendingRemoved = new();

        void FlushRemoved()
        {
            while (pendingRemoved.Count > 0)
            {
                (int lNum, string lText) = pendingRemoved.Dequeue();
                rows.Add(new SplitDiffRow(lNum, lText, DiffLineKind.Removed, null, string.Empty, DiffLineKind.Context));
            }
        }

        void FlushFile()
        {
            FlushRemoved();
            if (currentFile is not null)
            {
                files.Add(new DiffFileEntry(currentFile, "M", adds, dels, rows.ToList()));
            }
            rows.Clear();
            adds = 0;
            dels = 0;
        }

        foreach (string raw in unifiedDiff.Split('\n'))
        {
            string line = raw.TrimEnd('\r');
            if (line.StartsWith("diff --git ", StringComparison.Ordinal))
            {
                FlushFile();
                string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                currentFile = parts.Length >= 4 ? parts[3].TrimStart('b', '/') : "file";
                continue;
            }
            if (line.StartsWith("+++ ", StringComparison.Ordinal) || line.StartsWith("--- ", StringComparison.Ordinal) || line.StartsWith("index ", StringComparison.Ordinal))
            {
                continue;
            }
            if (line.StartsWith("@@", StringComparison.Ordinal))
            {
                FlushRemoved();
                (leftLine, rightLine) = ParseHunkStart(line);
                rows.Add(new SplitDiffRow(null, line, DiffLineKind.Header, null, line, DiffLineKind.Header));
                continue;
            }
            if (line.StartsWith('-'))
            {
                dels++;
                pendingRemoved.Enqueue((leftLine++, line[1..]));
            }
            else if (line.StartsWith('+'))
            {
                adds++;
                string addedText = line[1..];
                if (pendingRemoved.Count > 0)
                {
                    (int lNum, string lText) = pendingRemoved.Dequeue();
                    rows.Add(new SplitDiffRow(lNum, lText, DiffLineKind.Removed, rightLine++, addedText, DiffLineKind.Added));
                }
                else
                {
                    rows.Add(new SplitDiffRow(null, string.Empty, DiffLineKind.Context, rightLine++, addedText, DiffLineKind.Added));
                }
            }
            else if (line.StartsWith(' ') || line.Length == 0)
            {
                FlushRemoved();
                string ctx = line.Length > 0 ? line[1..] : string.Empty;
                rows.Add(new SplitDiffRow(leftLine++, ctx, DiffLineKind.Context, rightLine++, ctx, DiffLineKind.Context));
            }
        }

        FlushFile();
        return files;
    }

    private static (int Left, int Right) ParseHunkStart(string header)
    {
        int l = 1;
        int r = 1;
        string[] tokens = header.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        foreach (string t in tokens)
        {
            if (t.StartsWith('-') && t.Length > 1)
            {
                string n = t[1..].Split(',')[0];
                _ = int.TryParse(n, out l);
            }
            else if (t.StartsWith('+') && t.Length > 1)
            {
                string n = t[1..].Split(',')[0];
                _ = int.TryParse(n, out r);
            }
        }
        return (Math.Max(1, l), Math.Max(1, r));
    }

    private static async Task<int> CountModifiedAsync(string worktreePath, CancellationToken ct)
    {
        (int exit, string stdout, _) = await RunGitAsync("status --porcelain", worktreePath, ct).ConfigureAwait(false);
        if (exit != 0 || string.IsNullOrWhiteSpace(stdout)) return 0;
        return stdout.Split('\n', StringSplitOptions.RemoveEmptyEntries).Length;
    }

    private static async Task<(int ExitCode, string StdOut, string StdErr)> RunGitAsync(
        string args,
        string workingDir,
        CancellationToken ct)
    {
        try
        {
            ProcessStartInfo psi = new()
            {
                FileName = "git",
                Arguments = args,
                WorkingDirectory = Directory.Exists(workingDir) ? workingDir : Environment.CurrentDirectory,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
                UseShellExecute = false,
                CreateNoWindow = true
            };
            using Process proc = Process.Start(psi) ?? throw new InvalidOperationException("Could not start git.");
            Task<string> outTask = proc.StandardOutput.ReadToEndAsync(ct);
            Task<string> errTask = proc.StandardError.ReadToEndAsync(ct);
            await proc.WaitForExitAsync(ct).ConfigureAwait(false);
            return (proc.ExitCode, await outTask.ConfigureAwait(false), await errTask.ConfigureAwait(false));
        }
        catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            return (-1, string.Empty, ex.Message);
        }
    }
}
