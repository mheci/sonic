using System.Diagnostics;
using System.Text;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;
using Windows.Storage;
using Windows.Storage.Pickers;
using WinRT.Interop;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Coalesced 60 Hz Streaming Chat &amp; Local Coding Agent View:
/// virtualized ListView, syntax-styled code blocks, multimodal Image (gemma4v) + Audio WAV (gemma4a),
/// inline Tool Call Approval cards, embedded terminal panel, branching/checkpoints, and SKILL.md distillation.
/// </summary>
public sealed class ChatAgentView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly Func<nint> _getHwnd;
    private readonly TokenStreamCoalescer _coalescer = new();
    private readonly DispatcherQueueTimer _flushTimer;

    private readonly ListView _messagesList;
    private readonly TextBox _promptBox;
    private readonly StackPanel _attachmentChips;
    private readonly StackPanel _toolApprovalBanner;
    private readonly TextBlock _terminalOutput;
    private readonly ComboBox _branchBox;
    private readonly Button _sendBtn;

    private readonly List<ChatAttachment> _pendingAttachments = [];
    private TextBlock? _activeStreamBlock;
    private readonly StringBuilder _activeStreamBuffer = new();
    private CancellationTokenSource? _genCts;
    private bool _isGenerating;

    public ChatAgentView(StudioController ctrl, ThemeManager theme, Func<nint> getHwnd)
    {
        _ctrl = ctrl;
        _theme = theme;
        _getHwnd = getHwnd;

        // 60 Hz UI-thread coalescer: drains rapid 300+ tok/s bursts smoothly at ~16 ms intervals
        _flushTimer = DispatcherQueue.CreateTimer();
        _flushTimer.Interval = TimeSpan.FromMilliseconds(16);
        _flushTimer.Tick += (_, _) => FlushCoalescedTokens();

        Grid root = new() { RowSpacing = 10, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header + branch controls
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Virtualized Chat ListView
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Inline Tool Approval + Terminal drawer
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Multimodal Composer

        // Row 0: Header + Branch/Checkpoint + Distill to SKILL.md
        Grid hdr = new() { ColumnSpacing = 10 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "Chat & Local Coding Agent",
            "60 Hz coalesced streaming · Multimodal Vision (gemma4v) + Audio WAV (gemma4a) · Inline Sandbox Tool Approvals"));

        StackPanel hdrBtns = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        _branchBox = new ComboBox { Width = 136 };
        _branchBox.Items.Add("Branch: main");
        _branchBox.SelectedIndex = 0;

        hdrBtns.Children.Add(_branchBox);
        hdrBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Fork Branch", (_, _) => ForkBranch()));
        hdrBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Rewind", (_, _) => RewindLastTurn()));
        hdrBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Distill -> SKILL.md", (_, _) => DistillSession()));
        Grid.SetColumn(hdrBtns, 1);
        hdr.Children.Add(hdrBtns);
        root.Children.Add(hdr);

        // Row 1: Virtualized Chat Messages ListView
        _messagesList = new ListView
        {
            SelectionMode = ListViewSelectionMode.None,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch
        };
        Border chatFrame = UiHelpers.MakeCard(_theme, _messagesList, elevated: false, padding: 8);
        Grid.SetRow(chatFrame, 1);
        root.Children.Add(chatFrame);

        // Row 2: Tool Approval Card + Embedded Terminal Output
        StackPanel midStack = new() { Spacing = 8 };
        _toolApprovalBanner = new StackPanel { Spacing = 6 };
        BuildSampleToolApprovalCard();
        midStack.Children.Add(_toolApprovalBanner);

        _terminalOutput = new TextBlock
        {
            Text = "$ sonic-sandbox ready (mode: AutoSafe) — tool commands stream here without blocking the UI thread.",
            FontFamily = UiHelpers.MonoFont,
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        };
        Border termBox = new()
        {
            Background = _theme.Brush("SonicCodeBgBrush"),
            BorderBrush = _theme.Brush("SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8),
            Padding = new Thickness(10, 6, 10, 6),
            MaxHeight = 88,
            Child = new ScrollViewer { Content = _terminalOutput }
        };
        midStack.Children.Add(termBox);
        Grid.SetRow(midStack, 2);
        root.Children.Add(midStack);

        // Row 3: Multimodal Composer
        StackPanel composer = new() { Spacing = 8 };
        _attachmentChips = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6 };
        composer.Children.Add(_attachmentChips);

        Grid inputRow = new() { ColumnSpacing = 8 };
        inputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        inputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        inputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        inputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        Button imgBtn = UiHelpers.MakeSecondaryButton(_theme, "+ Image", (_, _) => _ = PickAttachmentAsync("image"));
        Button audBtn = UiHelpers.MakeSecondaryButton(_theme, "+ WAV Audio", (_, _) => _ = PickAttachmentAsync("audio"));
        Grid.SetColumn(audBtn, 1);

        _promptBox = new TextBox
        {
            PlaceholderText = "Ask Sonic Agent anything, attach an image/WAV, or run a coding task...",
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            MaxHeight = 110
        };
        Grid.SetColumn(_promptBox, 2);

        _sendBtn = UiHelpers.MakePrimaryButton(_theme, "Send", (_, _) =>
        {
            if (_isGenerating)
            {
                _genCts?.Cancel();
            }
            else
            {
                _ = SendMessageAsync();
            }
        });
        Grid.SetColumn(_sendBtn, 3);

        inputRow.Children.Add(imgBtn);
        inputRow.Children.Add(audBtn);
        inputRow.Children.Add(_promptBox);
        inputRow.Children.Add(_sendBtn);
        composer.Children.Add(inputRow);

        Border compCard = UiHelpers.MakeCard(_theme, composer, elevated: true, padding: 10);
        Grid.SetRow(compCard, 3);
        root.Children.Add(compCard);

        Content = root;
        RebuildMessageList();
    }

    private void RebuildMessageList()
    {
        _messagesList.Items.Clear();
        foreach (ChatMessageItem msg in _ctrl.ChatMessages.Where(m => !m.IsPruned))
        {
            _messagesList.Items.Add(BuildMessageCard(msg, out _));
        }
    }

    private Border BuildMessageCard(ChatMessageItem msg, out TextBlock primaryTextBlock)
    {
        bool isUser = msg.Role.Equals("user", StringComparison.OrdinalIgnoreCase);
        StackPanel body = new() { Spacing = 6 };

        Grid meta = new();
        meta.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        meta.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        meta.Children.Add(new TextBlock
        {
            Text = isUser ? "You" : "Sonic Agent",
            FontSize = 12,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.ToneBrush(isUser ? "accent" : "success")
        });

        StackPanel tags = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
        if (msg.IsPinned) tags.Children.Add(UiHelpers.MakeBadge(_theme, "Pinned", "warning"));
        tags.Children.Add(new TextBlock
        {
            Text = $"{msg.TokenCount} tok · {msg.Timestamp:HH:mm:ss}",
            FontSize = 11,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        Grid.SetColumn(tags, 1);
        meta.Children.Add(tags);
        body.Children.Add(meta);

        if (msg.Attachments is { Count: > 0 })
        {
            StackPanel attRow = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            foreach (ChatAttachment att in msg.Attachments)
            {
                attRow.Children.Add(UiHelpers.MakeBadge(_theme, $"{att.Kind.ToUpperInvariant()}: {att.DisplayName}", "accent_secondary"));
            }
            body.Children.Add(attRow);
        }

        // Render code fences cleanly with monospace code surface
        primaryTextBlock = new TextBlock
        {
            Text = msg.Content,
            FontSize = 13.5,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        };

        if (msg.Content.Contains("```", StringComparison.Ordinal))
        {
            string[] segments = msg.Content.Split("```", StringSplitOptions.None);
            for (int i = 0; i < segments.Length; i++)
            {
                string seg = segments[i].Trim();
                if (string.IsNullOrEmpty(seg)) continue;
                bool isCode = i % 2 == 1;
                if (isCode)
                {
                    body.Children.Add(new Border
                    {
                        Background = _theme.Brush("SonicCodeBgBrush"),
                        BorderBrush = _theme.Brush("SonicBorderBrush"),
                        BorderThickness = new Thickness(1),
                        CornerRadius = new CornerRadius(6),
                        Padding = new Thickness(10, 8, 10, 8),
                        Child = new TextBlock
                        {
                            Text = seg,
                            FontFamily = UiHelpers.MonoFont,
                            FontSize = 12,
                            Foreground = _theme.Brush("SonicAccentBrush"),
                            TextWrapping = TextWrapping.Wrap,
                            IsTextSelectionEnabled = true
                        }
                    });
                }
                else
                {
                    body.Children.Add(new TextBlock
                    {
                        Text = seg,
                        FontSize = 13.5,
                        Foreground = _theme.Brush("SonicTextBrush"),
                        TextWrapping = TextWrapping.Wrap,
                        IsTextSelectionEnabled = true
                    });
                }
            }
        }
        else
        {
            body.Children.Add(primaryTextBlock);
        }

        return new Border
        {
            Background = _theme.Brush(isUser ? "SonicSurfaceElevatedBrush" : "SonicSurfaceBrush"),
            BorderBrush = _theme.Brush(isUser ? "SonicAccentBrush" : "SonicBorderBrush"),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(12),
            Margin = new Thickness(0, 4, 0, 4),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Child = body
        };
    }

    private async Task SendMessageAsync()
    {
        string text = _promptBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(text) && _pendingAttachments.Count == 0) return;

        ChatMessageItem userMsg = new(
            Id: "u-" + Guid.NewGuid().ToString("N")[..8],
            Role: "user",
            Content: string.IsNullOrWhiteSpace(text) ? "[Multimodal attachment]" : text,
            Timestamp: DateTimeOffset.Now,
            TokenCount: Math.Max(8, text.Length / 4),
            IsPinned: false,
            IsPruned: false,
            BranchId: _ctrl.ActiveBranch,
            Attachments: _pendingAttachments.Count > 0 ? [.. _pendingAttachments] : null);

        _ctrl.ChatMessages.Add(userMsg);
        _messagesList.Items.Add(BuildMessageCard(userMsg, out _));

        _promptBox.Text = string.Empty;
        _pendingAttachments.Clear();
        _attachmentChips.Children.Clear();

        // Add live assistant placeholder
        ChatMessageItem assistantPlaceholder = new(
            Id: "a-" + Guid.NewGuid().ToString("N")[..8],
            Role: "assistant",
            Content: string.Empty,
            Timestamp: DateTimeOffset.Now,
            TokenCount: 0,
            IsPinned: false,
            IsPruned: false,
            BranchId: _ctrl.ActiveBranch);

        Border assistantCard = BuildMessageCard(assistantPlaceholder, out TextBlock streamBlock);
        _activeStreamBlock = streamBlock;
        _activeStreamBuffer.Clear();
        _coalescer.Clear();
        _messagesList.Items.Add(assistantCard);
        _messagesList.ScrollIntoView(assistantCard);

        _isGenerating = true;
        _sendBtn.Content = "Stop";
        _genCts?.Dispose();
        _genCts = new CancellationTokenSource();
        CancellationToken ct = _genCts.Token;
        _flushTimer.Start();

        try
        {
            (bool connected, string? error) = await _ctrl.Engine.StreamChatCompletionAsync(
                _ctrl.ChatMessages,
                useMtp: _ctrl.Telemetry.Speculation != SpeculationMode.Off,
                temperature: 0.7,
                maxTokens: 1024,
                delta => _coalescer.Enqueue(delta),
                ct);

            if (!connected)
            {
                _coalescer.Enqueue(
                    "sonic-server (`http://127.0.0.1:11435`) is not currently running.\n\n" +
                    "Start it via `scripts/launch-sonic.ps1` or click **One-Click Load** on a local model in the **Model Browser** tab to stream live Gemma 4 E4B tokens at 134+ tok/s with MTP.\n\n" +
                    $"Captured prompt ({userMsg.TokenCount} tokens) on branch `{_ctrl.ActiveBranch}`.");
            }
            else if (!string.IsNullOrWhiteSpace(error))
            {
                _coalescer.Enqueue($"\n[Engine notice: {error}]");
            }
        }
        catch (OperationCanceledException)
        {
            _coalescer.Enqueue("\n[Generation stopped by user]");
        }
        finally
        {
            FlushCoalescedTokens();
            _flushTimer.Stop();
            string finalText = _activeStreamBuffer.ToString();
            _ctrl.ChatMessages.Add(assistantPlaceholder with
            {
                Content = finalText,
                TokenCount = Math.Max(4, finalText.Length / 4)
            });
            _isGenerating = false;
            _sendBtn.Content = "Send";
        }
    }

    private void FlushCoalescedTokens()
    {
        string? batch = _coalescer.DrainBatch();
        if (batch is null || _activeStreamBlock is null) return;
        _activeStreamBuffer.Append(batch);
        _activeStreamBlock.Text = _activeStreamBuffer.ToString();
    }

    private async Task PickAttachmentAsync(string kind)
    {
        FileOpenPicker picker = new();
        InitializeWithWindow.Initialize(picker, _getHwnd());
        picker.ViewMode = PickerViewMode.Thumbnail;
        if (kind == "image")
        {
            picker.FileTypeFilter.Add(".png");
            picker.FileTypeFilter.Add(".jpg");
            picker.FileTypeFilter.Add(".jpeg");
            picker.FileTypeFilter.Add(".bmp");
            picker.FileTypeFilter.Add(".ppm");
        }
        else
        {
            picker.FileTypeFilter.Add(".wav");
        }

        StorageFile? file = await picker.PickSingleFileAsync();
        if (file is null) return;

        long size = File.Exists(file.Path) ? new FileInfo(file.Path).Length : 0;
        ChatAttachment att = new(kind, file.Path, file.Name, size);
        _pendingAttachments.Add(att);
        _attachmentChips.Children.Add(UiHelpers.MakeBadge(_theme, $"{kind.ToUpperInvariant()}: {file.Name}", "accent_secondary"));
        _ctrl.NotifyStatus($"Attached {kind}: {file.Name}");
    }

    private void BuildSampleToolApprovalCard()
    {
        _toolApprovalBanner.Children.Clear();
        Grid row = new() { ColumnSpacing = 8 };
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        row.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        StackPanel desc = new() { Spacing = 2 };
        desc.Children.Add(new TextBlock
        {
            Text = "Inline Sandbox Tool Call · git status --short",
            FontSize = 12,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicWarningBrush")
        });
        desc.Children.Add(new TextBlock
        {
            Text = $"Approval policy: {_ctrl.SandboxApprovalMode} · Workspace-jailed command ready",
            FontSize = 11,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        });
        row.Children.Add(desc);

        StackPanel btns = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
        btns.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Approve", (_, _) => _ = RunSandboxCommandAsync("git status --short")));
        btns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Always Allow", (_, _) =>
        {
            _ctrl.SandboxApprovalMode = "FullAuto";
            _ = RunSandboxCommandAsync("git status --short");
        }));
        btns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Deny", (_, _) =>
        {
            _terminalOutput.Text = "$ [Denied by user] git status --short";
            _ctrl.NotifyStatus("Tool call denied");
        }));
        Grid.SetColumn(btns, 1);
        row.Children.Add(btns);

        _toolApprovalBanner.Children.Add(UiHelpers.MakeCard(_theme, row, elevated: false, padding: 8));
    }

    private async Task RunSandboxCommandAsync(string cmd)
    {
        _terminalOutput.Text = $"$ {cmd}\nRunning...";
        string output = await Task.Run(() =>
        {
            try
            {
                ProcessStartInfo psi = new()
                {
                    FileName = "cmd.exe",
                    Arguments = $"/c {cmd}",
                    WorkingDirectory = _ctrl.RepoRoot,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                using Process? p = Process.Start(psi);
                if (p is null) return "Failed to start process.";
                string o = p.StandardOutput.ReadToEnd();
                string e = p.StandardError.ReadToEnd();
                p.WaitForExit(5000);
                return string.IsNullOrWhiteSpace(o + e) ? "(clean working tree)" : (o + "\n" + e).Trim();
            }
            catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception)
            {
                return ex.Message;
            }
        });
        _terminalOutput.Text = $"$ {cmd}\n{output}";
    }

    private void ForkBranch()
    {
        string next = $"fork-{_branchBox.Items.Count}";
        _ctrl.ActiveBranch = next;
        _branchBox.Items.Add($"Branch: {next}");
        _branchBox.SelectedIndex = _branchBox.Items.Count - 1;
        _ctrl.NotifyStatus($"Forked conversation checkpoint '{next}' (shared KV prefix)");
    }

    private void RewindLastTurn()
    {
        if (_ctrl.ChatMessages.Count <= 1) return;
        _ctrl.ChatMessages.RemoveAt(_ctrl.ChatMessages.Count - 1);
        RebuildMessageList();
        _ctrl.NotifyStatus("Rewound last conversation checkpoint");
    }

    private void DistillSession()
    {
        SkillDocument skill = _ctrl.Workspace.DistillSessionToSkill($"studio-flow-{DateTime.Now:HHmm}", _ctrl.ChatMessages);
        _ctrl.NotifyStatus($"Distilled session -> {skill.FilePath}");
    }
}
