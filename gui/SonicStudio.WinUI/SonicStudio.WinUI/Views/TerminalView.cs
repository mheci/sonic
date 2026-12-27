using System.Diagnostics;
using System.Text;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Input;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;
using Windows.System;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Embedded Terminal View:
/// profile selector (PowerShell 7 / cmd / bash / WSL 2), command history,
/// streaming output via async Process runner off the UI thread, and Process Kill button.
/// </summary>
public sealed class TerminalView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly List<TerminalProfile> _profiles =
    [
        new("pwsh", "PowerShell 7 (pwsh)", "pwsh.exe", "-NoProfile -Command"),
        new("powershell", "Windows PowerShell", "powershell.exe", "-NoProfile -Command"),
        new("cmd", "Command Prompt (cmd)", "cmd.exe", "/c"),
        new("bash", "Git Bash (bash)", "bash.exe", "-lc"),
        new("wsl", "WSL 2 (wsl)", "wsl.exe", "-e bash -lc")
    ];

    private readonly ComboBox _profileBox;
    private readonly TextBox _commandBox;
    private readonly TextBlock _outputBlock;
    private readonly ScrollViewer _outputScroll;
    private readonly StackPanel _historyPanel;
    private readonly TextBlock _stateBadgeText;
    private readonly Button _killBtn;
    private readonly Button _runBtn;

    private readonly List<string> _history = ["git status --short", "dotnet --version", "git log -n 5 --oneline"];
    private readonly StringBuilder _outputBuffer = new();
    private Process? _activeProcess;
    private int _historyCursor = -1;

    public TerminalView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        Grid root = new() { RowSpacing = 10, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header + Profile
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Output + History
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Input bar

        // Header
        Grid hdr = new() { ColumnSpacing = 10 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            _ctrl.Localization.Get("TerminalTitle"),
            $"Working directory: {_ctrl.RepoRoot} · Non-blocking async process streaming"));

        StackPanel controls = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        _profileBox = new ComboBox { Width = 196 };
        foreach (TerminalProfile p in _profiles)
        {
            _profileBox.Items.Add(p.DisplayName);
        }
        _profileBox.SelectedIndex = 1; // Windows PowerShell default on Win11

        _stateBadgeText = new TextBlock
        {
            Text = "● Idle",
            FontSize = 12,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicSuccessBrush"),
            VerticalAlignment = VerticalAlignment.Center
        };

        _killBtn = UiHelpers.MakeSecondaryButton(_theme, "Kill Process", (_, _) => KillActiveProcess());
        _killBtn.IsEnabled = false;

        controls.Children.Add(_stateBadgeText);
        controls.Children.Add(_profileBox);
        controls.Children.Add(_killBtn);
        controls.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Clear", (_, _) => ClearOutput()));
        Grid.SetColumn(controls, 1);
        hdr.Children.Add(controls);
        root.Children.Add(hdr);

        // Middle Split: Streaming Output + Command History
        Grid split = new() { ColumnSpacing = 12 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.6, GridUnitType.Star) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(280) });

        _outputBlock = new TextBlock
        {
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12.5,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        };
        _outputScroll = new ScrollViewer
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Content = _outputBlock
        };
        Border termFrame = new()
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(12),
            Child = _outputScroll
        };
        split.Children.Add(termFrame);

        StackPanel histWrap = new() { Spacing = 8 };
        histWrap.Children.Add(new TextBlock
        {
            Text = "COMMAND HISTORY",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        });
        _historyPanel = new StackPanel { Spacing = 6 };
        histWrap.Children.Add(_historyPanel);

        Border histCard = UiHelpers.MakeCard(_theme, new ScrollViewer { VerticalScrollBarVisibility = ScrollBarVisibility.Auto, Content = histWrap }, elevated: true, padding: 10);
        Grid.SetColumn(histCard, 1);
        split.Children.Add(histCard);

        Grid.SetRow(split, 1);
        root.Children.Add(split);

        // Input Row
        Grid inputRow = new() { ColumnSpacing = 8 };
        inputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        inputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _commandBox = new TextBox
        {
            PlaceholderText = "Enter command (Enter to run, Up/Down for history)...",
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12.5
        };
        _commandBox.KeyDown += OnCommandKeyDown;
        inputRow.Children.Add(_commandBox);

        _runBtn = UiHelpers.MakePrimaryButton(_theme, "Run", (_, _) => _ = RunCurrentCommandAsync());
        Grid.SetColumn(_runBtn, 1);
        inputRow.Children.Add(_runBtn);

        Border inputCard = UiHelpers.MakeCard(_theme, inputRow, elevated: true, padding: 8);
        Grid.SetRow(inputCard, 2);
        root.Children.Add(inputCard);

        Content = root;

        AppendLine($"Sonic Embedded Terminal ready in {_ctrl.RepoRoot}");
        AppendLine("Select PowerShell 7 / Windows PowerShell / cmd / bash / WSL 2 and run commands.");
        RenderHistory();

        Unloaded += (_, _) => KillActiveProcess();
    }

    private void OnCommandKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key == VirtualKey.Enter)
        {
            e.Handled = true;
            _ = RunCurrentCommandAsync();
        }
        else if (e.Key == VirtualKey.Up && _history.Count > 0)
        {
            _historyCursor = _historyCursor < 0 ? _history.Count - 1 : Math.Max(0, _historyCursor - 1);
            _commandBox.Text = _history[_historyCursor];
            _commandBox.SelectionStart = _commandBox.Text.Length;
            e.Handled = true;
        }
        else if (e.Key == VirtualKey.Down && _history.Count > 0)
        {
            _historyCursor = _historyCursor < 0 ? -1 : Math.Min(_history.Count - 1, _historyCursor + 1);
            _commandBox.Text = _historyCursor >= 0 ? _history[_historyCursor] : string.Empty;
            _commandBox.SelectionStart = _commandBox.Text.Length;
            e.Handled = true;
        }
    }

    private async Task RunCurrentCommandAsync()
    {
        string cmd = _commandBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(cmd)) return;

        KillActiveProcess();

        if (_history.Count == 0 || !_history[^1].Equals(cmd, StringComparison.Ordinal))
        {
            _history.Add(cmd);
        }
        _historyCursor = -1;
        _commandBox.Text = string.Empty;
        RenderHistory();

        TerminalProfile profile = _profiles[Math.Clamp(_profileBox.SelectedIndex, 0, _profiles.Count - 1)];
        AppendLine($"\n[{profile.Id}] $ {cmd}");
        SetRunningState(true, $"● Running ({profile.Id})");

        _ctrl.Sandbox.AppendAudit("user", "terminal.exec", $"{profile.Id}: {cmd}", "Started");

        try
        {
            ProcessStartInfo psi = new()
            {
                FileName = profile.Executable,
                Arguments = $"{profile.ArgumentsPrefix} \"{cmd.Replace("\"", "\\\"", StringComparison.Ordinal)}\"",
                WorkingDirectory = _ctrl.RepoRoot,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            Process proc = new() { StartInfo = psi, EnableRaisingEvents = true };
            proc.OutputDataReceived += (_, args) =>
            {
                if (args.Data is not null)
                {
                    DispatcherQueue.TryEnqueue(() => AppendLine(args.Data));
                }
            };
            proc.ErrorDataReceived += (_, args) =>
            {
                if (args.Data is not null)
                {
                    DispatcherQueue.TryEnqueue(() => AppendLine("[stderr] " + args.Data));
                }
            };

            _activeProcess = proc;
            proc.Start();
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();

            await proc.WaitForExitAsync();
            int code = proc.ExitCode;
            AppendLine($"[exit code {code}]");
            _ctrl.NotifyStatus($"Terminal command exited with code {code}");
        }
        catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception)
        {
            AppendLine($"[error] Failed to launch {profile.Executable}: {ex.Message}");
        }
        finally
        {
            _activeProcess?.Dispose();
            _activeProcess = null;
            SetRunningState(false, "● Idle");
        }
    }

    private void KillActiveProcess()
    {
        Process? proc = _activeProcess;
        if (proc is null) return;
        try
        {
            if (!proc.HasExited)
            {
                proc.Kill(entireProcessTree: true);
                AppendLine("[process killed by user]");
                _ctrl.NotifyStatus("Killed running terminal process");
            }
        }
        catch (InvalidOperationException)
        {
            // Already exited
        }
        catch (System.ComponentModel.Win32Exception)
        {
            // Access denied or exited
        }
    }

    private void SetRunningState(bool running, string label)
    {
        _stateBadgeText.Text = label;
        _stateBadgeText.Foreground = _theme.Brush(running ? "SonicAccentBrush" : "SonicSuccessBrush");
        _killBtn.IsEnabled = running;
        _runBtn.IsEnabled = !running;
    }

    private void ClearOutput()
    {
        _outputBuffer.Clear();
        _outputBlock.Text = string.Empty;
    }

    private void AppendLine(string line)
    {
        _outputBuffer.AppendLine(line);
        if (_outputBuffer.Length > 120_000)
        {
            _outputBuffer.Remove(0, 40_000);
        }
        _outputBlock.Text = _outputBuffer.ToString();
        _outputScroll.ChangeView(null, _outputScroll.ScrollableHeight, null, disableAnimation: true);
    }

    private void RenderHistory()
    {
        _historyPanel.Children.Clear();
        for (int i = _history.Count - 1; i >= 0; i--)
        {
            string entry = _history[i];
            Button btn = UiHelpers.MakeSecondaryButton(_theme, entry, (_, _) =>
            {
                _commandBox.Text = entry;
                _commandBox.Focus(FocusState.Programmatic);
            });
            btn.HorizontalAlignment = HorizontalAlignment.Stretch;
            btn.HorizontalContentAlignment = HorizontalAlignment.Left;
            btn.FontFamily = UiHelpers.MonoFont;
            btn.FontSize = 11.5;
            _historyPanel.Children.Add(btn);
        }
    }
}
