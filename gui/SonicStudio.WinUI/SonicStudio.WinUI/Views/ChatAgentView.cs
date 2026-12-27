using System.Diagnostics;
using System.Globalization;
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
/// Thread Detail Timeline &amp; Rich Composer:
/// chronological timeline interleaving user messages, collapsible reasoning blocks, tool calls,
/// color-coded diffs, approval cards, LSP/checker diagnostics, and errors;
/// branch-from-any-message + export to Markdown/JSON;
/// composer with @ mentions picker, / slash commands, attachments, model picker,
/// 15-role sub-agent picker, sandbox profile picker + "What can this session do?" capabilities popover,
/// autonomy mode picker, reasoning-effort selector, and Sonic Speed Mode toggle.
/// </summary>
public sealed class ChatAgentView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
    private readonly Func<nint> _getHwnd;
    private readonly TokenStreamCoalescer _coalescer = new();
    private readonly DispatcherQueueTimer _flushTimer;

    private readonly TextBlock _threadTitleText;
    private readonly TextBlock _threadMetaText;
    private readonly ComboBox _branchBox;
    private readonly ListView _timelineList;
    private readonly TextBox _promptBox;
    private readonly StackPanel _attachmentChips;
    private readonly ComboBox _modelBox;
    private readonly ComboBox _subAgentBox;
    private readonly ComboBox _sandboxBox;
    private readonly ComboBox _autonomyBox;
    private readonly ComboBox _reasoningBox;
    private readonly ToggleSwitch _speedToggle;
    private readonly Button _sendBtn;
    private readonly TextBlock _terminalOutput;

    private readonly List<ChatAttachment> _pendingAttachments = [];
    private TextBlock? _activeStreamBlock;
    private readonly StringBuilder _activeStreamBuffer = new();
    private CancellationTokenSource? _genCts;
    private bool _isGenerating;
    private bool _suppressConfigEvents;

    public ChatAgentView(StudioController ctrl, ThemeManager theme, Func<nint> getHwnd)
    {
        _ctrl = ctrl;
        _theme = theme;
        _getHwnd = getHwnd;

        // 60 Hz UI-thread coalescer: drains 300+ tok/s bursts smoothly at ~16 ms
        _flushTimer = DispatcherQueue.CreateTimer();
        _flushTimer.Interval = TimeSpan.FromMilliseconds(16);
        _flushTimer.Tick += (_, _) => FlushCoalescedTokens();

        Grid root = new() { RowSpacing = 10, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header + Export/Fork
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Timeline
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Sandbox command output strip
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Rich Composer

        // Row 0: Thread Header
        Grid hdr = new() { ColumnSpacing = 10 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        StackPanel titleStack = new() { Spacing = 2 };
        _threadTitleText = new TextBlock
        {
            FontSize = 20,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextTrimming = TextTrimming.CharacterEllipsis
        };
        _threadMetaText = new TextBlock
        {
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        };
        titleStack.Children.Add(_threadTitleText);
        titleStack.Children.Add(_threadMetaText);
        hdr.Children.Add(titleStack);

        StackPanel hdrBtns = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        _branchBox = new ComboBox { Width = 148 };
        _branchBox.Items.Add("Branch: main");
        _branchBox.SelectedIndex = 0;

        hdrBtns.Children.Add(_branchBox);
        hdrBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Fork Thread", (_, _) => ForkActiveThread(null)));
        hdrBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Export MD", (_, _) => ExportThread("md")));
        hdrBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Export JSON", (_, _) => ExportThread("json")));
        hdrBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Distill -> SKILL.md", (_, _) => DistillSession()));
        Grid.SetColumn(hdrBtns, 1);
        hdr.Children.Add(hdrBtns);
        root.Children.Add(hdr);

        // Row 1: Chronological Interleaved Timeline
        _timelineList = new ListView
        {
            SelectionMode = ListViewSelectionMode.None,
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch
        };
        Border timelineFrame = UiHelpers.MakeCard(_theme, _timelineList, elevated: false, padding: 8);
        Grid.SetRow(timelineFrame, 1);
        root.Children.Add(timelineFrame);

        // Row 2: Compact Live Sandbox Strip
        _terminalOutput = new TextBlock
        {
            Text = "$ sonic-sandbox ready — approved tool actions stream here without blocking the UI thread.",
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
            MaxHeight = 76,
            Child = new ScrollViewer { Content = _terminalOutput }
        };
        Grid.SetRow(termBox, 2);
        root.Children.Add(termBox);

        // Row 3: Rich Harness Composer
        StackPanel composer = new() { Spacing = 8 };

        // Composer Controls Row 1: Model, 15-Role Sub-Agent, Sandbox + Capabilities Popover, Autonomy, Reasoning, Speed Mode
        StackPanel controlRow1 = new() { Orientation = Orientation.Horizontal, Spacing = 8 };

        _modelBox = new ComboBox { Width = 205 };
        _modelBox.Items.Add("Huihui-gemma-4-E4B-it-qat");
        _modelBox.Items.Add("claude-sonnet-4.6");
        _modelBox.Items.Add("gpt-5.4");
        _modelBox.Items.Add("qwen3-32b-local");
        _modelBox.SelectedIndex = 0;
        _modelBox.SelectionChanged += (_, _) => PersistThreadComposerSettings();

        _subAgentBox = new ComboBox { Width = 158 };
        _subAgentBox.Items.Add("Role: Coordinator");
        foreach (SubAgentRole r in _ctrl.Swarm.Roles)
        {
            _subAgentBox.Items.Add($"Role: {r.Name}");
        }
        _subAgentBox.SelectedIndex = 0;

        _sandboxBox = new ComboBox { Width = 122 };
        _sandboxBox.Items.Add("Strict");
        _sandboxBox.Items.Add("Standard");
        _sandboxBox.Items.Add("Relaxed");
        _sandboxBox.Items.Add("Custom");
        _sandboxBox.SelectedIndex = 1;
        _sandboxBox.SelectionChanged += (_, _) =>
        {
            if (_suppressConfigEvents) return;
            SandboxProfileKind prof = ParseSandboxSelection();
            _ctrl.Sandbox.SetProfile(prof, _ctrl.Workspace.LoadSandboxPolicy());
            PersistThreadComposerSettings();
            _ctrl.NotifyStatus($"Session sandbox profile -> {prof}");
        };

        Button capabilitiesBtn = UiHelpers.MakeSecondaryButton(_theme, _ctrl.Localization.Get("CapabilitiesPopoverTitle"), (_, _) => { });
        capabilitiesBtn.Flyout = BuildCapabilitiesPopover();
        capabilitiesBtn.Click += (_, _) => capabilitiesBtn.Flyout = BuildCapabilitiesPopover();

        _autonomyBox = new ComboBox { Width = 118 };
        _autonomyBox.Items.Add("Auto");
        _autonomyBox.Items.Add("Supervised");
        _autonomyBox.Items.Add("Manual");
        _autonomyBox.SelectedIndex = 1;
        _autonomyBox.SelectionChanged += (_, _) => PersistThreadComposerSettings();

        _reasoningBox = new ComboBox { Width = 112 };
        _reasoningBox.Items.Add("Low");
        _reasoningBox.Items.Add("Medium");
        _reasoningBox.Items.Add("High");
        _reasoningBox.Items.Add("Max");
        _reasoningBox.SelectedIndex = 2;
        _reasoningBox.SelectionChanged += (_, _) => PersistThreadComposerSettings();

        _speedToggle = new ToggleSwitch
        {
            OffContent = "Standard",
            OnContent = "Speed Mode",
            IsOn = _ctrl.SonicSpeedMode,
            MinWidth = 115
        };
        _speedToggle.Toggled += (_, _) =>
        {
            _ctrl.SonicSpeedMode = _speedToggle.IsOn;
            PersistThreadComposerSettings();
        };

        controlRow1.Children.Add(_modelBox);
        controlRow1.Children.Add(_subAgentBox);
        controlRow1.Children.Add(_sandboxBox);
        controlRow1.Children.Add(capabilitiesBtn);
        controlRow1.Children.Add(_autonomyBox);
        controlRow1.Children.Add(_reasoningBox);
        controlRow1.Children.Add(_speedToggle);

        composer.Children.Add(new ScrollViewer
        {
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = controlRow1
        });

        // Composer Controls Row 2: @ Mentions picker, / Slash commands, Attachments
        StackPanel toolsRow = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
        Button mentionsBtn = UiHelpers.MakeSecondaryButton(_theme, "@ Mention", (_, _) => { });
        mentionsBtn.Flyout = BuildMentionsMenu();
        Button slashBtn = UiHelpers.MakeSecondaryButton(_theme, "/ Command", (_, _) => { });
        slashBtn.Flyout = BuildSlashCommandsMenu();
        Button imgBtn = UiHelpers.MakeSecondaryButton(_theme, "+ Image", (_, _) => _ = PickAttachmentAsync("image"));
        Button audBtn = UiHelpers.MakeSecondaryButton(_theme, "+ WAV Audio", (_, _) => _ = PickAttachmentAsync("audio"));

        toolsRow.Children.Add(mentionsBtn);
        toolsRow.Children.Add(slashBtn);
        toolsRow.Children.Add(imgBtn);
        toolsRow.Children.Add(audBtn);
        _attachmentChips = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        toolsRow.Children.Add(_attachmentChips);
        composer.Children.Add(toolsRow);

        // Input Row
        Grid inputRow = new() { ColumnSpacing = 8 };
        inputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        inputRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _promptBox = new TextBox
        {
            PlaceholderText = _ctrl.Localization.Get("ComposerPlaceholder"),
            AcceptsReturn = true,
            TextWrapping = TextWrapping.Wrap,
            MaxHeight = 104
        };
        inputRow.Children.Add(_promptBox);

        _sendBtn = UiHelpers.MakePrimaryButton(_theme, _ctrl.Localization.Get("ComposerSend"), (_, _) =>
        {
            if (_isGenerating) _genCts?.Cancel();
            else _ = SendMessageAsync();
        });
        Grid.SetColumn(_sendBtn, 1);
        inputRow.Children.Add(_sendBtn);
        composer.Children.Add(inputRow);

        Border compCard = UiHelpers.MakeCard(_theme, composer, elevated: true, padding: 10);
        Grid.SetRow(compCard, 3);
        root.Children.Add(compCard);

        Content = root;

        _ctrl.ThreadSelected += _ => DispatcherQueue.TryEnqueue(LoadActiveThread);
        _ctrl.Inbox.Changed += () => DispatcherQueue.TryEnqueue(LoadActiveThread);
        LoadActiveThread();
    }

    private void LoadActiveThread()
    {
        InboxThread? thread = _ctrl.GetActiveThread();
        if (thread is null) return;

        _suppressConfigEvents = true;
        _threadTitleText.Text = thread.Title;
        string costStr = thread.EstimatedCostUsd <= 0.0001
            ? "Local $0.00"
            : string.Create(CultureInfo.InvariantCulture, $"~${thread.EstimatedCostUsd:0.00}");
        _threadMetaText.Text = $"{thread.Project} · {thread.Status} · {thread.TokensUsed:N0} tok · {costStr} · Branch: {thread.BranchId}";

        _branchBox.Items.Clear();
        _branchBox.Items.Add($"Branch: {thread.BranchId}");
        _branchBox.SelectedIndex = 0;

        _sandboxBox.SelectedIndex = thread.SandboxProfile switch
        {
            SandboxProfileKind.Strict => 0,
            SandboxProfileKind.Relaxed => 2,
            SandboxProfileKind.Custom => 3,
            _ => 1
        };
        _autonomyBox.SelectedIndex = thread.Autonomy switch
        {
            AutonomyMode.Auto => 0,
            AutonomyMode.Manual => 2,
            _ => 1
        };
        _reasoningBox.SelectedIndex = (int)thread.Reasoning;
        _speedToggle.IsOn = thread.SpeedMode;
        _suppressConfigEvents = false;

        RebuildTimeline(thread);
    }

    private void RebuildTimeline(InboxThread thread)
    {
        _timelineList.Items.Clear();
        foreach (ThreadTimelineEntry entry in thread.Timeline)
        {
            _timelineList.Items.Add(BuildTimelineCard(thread, entry, out _));
        }
    }

    private Border BuildTimelineCard(InboxThread thread, ThreadTimelineEntry entry, out TextBlock primaryText)
    {
        StackPanel body = new() { Spacing = 6 };

        // Header row: Kind badge, Author, Title, Timestamp, Branch-from-here button
        Grid meta = new() { ColumnSpacing = 8 };
        meta.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        meta.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        StackPanel left = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        left.Children.Add(UiHelpers.MakeBadge(_theme, entry.Kind.ToString(), EntryTone(entry.Kind)));
        left.Children.Add(new TextBlock
        {
            Text = entry.Author,
            FontSize = 12,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        if (!string.IsNullOrWhiteSpace(entry.Title) && entry.Title != "Prompt")
        {
            left.Children.Add(new TextBlock
            {
                Text = "· " + entry.Title,
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                VerticalAlignment = VerticalAlignment.Center
            });
        }
        if (entry.Kind == TimelineEntryKind.Diff)
        {
            left.Children.Add(UiHelpers.MakeBadge(_theme, $"+{entry.DiffAdded} / -{entry.DiffRemoved}", "success"));
        }
        meta.Children.Add(left);

        StackPanel right = new() { Orientation = Orientation.Horizontal, Spacing = 6, VerticalAlignment = VerticalAlignment.Center };
        right.Children.Add(new TextBlock
        {
            Text = $"{entry.TokenCount} tok · {entry.Timestamp:HH:mm:ss}",
            FontSize = 11,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        string entryId = entry.Id;
        right.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Branch from here", (_, _) => ForkActiveThread(entryId)));
        Grid.SetColumn(right, 1);
        meta.Children.Add(right);
        body.Children.Add(meta);

        primaryText = new TextBlock
        {
            Text = entry.Content,
            FontSize = 13,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap,
            IsTextSelectionEnabled = true
        };

        switch (entry.Kind)
        {
            case TimelineEntryKind.Reasoning:
                body.Children.Add(new Expander
                {
                    Header = $"Collapsible Reasoning · {entry.Title}",
                    IsExpanded = !entry.IsCollapsed,
                    HorizontalAlignment = HorizontalAlignment.Stretch,
                    HorizontalContentAlignment = HorizontalAlignment.Stretch,
                    Content = new TextBlock
                    {
                        Text = entry.Content,
                        FontSize = 12.5,
                        Foreground = _theme.Brush("SonicTextMutedBrush"),
                        TextWrapping = TextWrapping.Wrap,
                        IsTextSelectionEnabled = true
                    }
                });
                break;

            case TimelineEntryKind.Diff:
                StackPanel diffLines = new() { Spacing = 2 };
                foreach (string line in entry.Content.Split('\n'))
                {
                    string bgKey = line.StartsWith('+') ? "SonicDiffAddBrush"
                        : (line.StartsWith('-') ? "SonicDiffDelBrush" : "SonicCodeBgBrush");
                    diffLines.Children.Add(new Border
                    {
                        Background = _theme.Brush(bgKey),
                        Padding = new Thickness(6, 1, 6, 1),
                        Child = new TextBlock
                        {
                            Text = line,
                            FontFamily = UiHelpers.MonoFont,
                            FontSize = 11.5,
                            Foreground = _theme.Brush("SonicTextBrush"),
                            TextWrapping = TextWrapping.Wrap,
                            IsTextSelectionEnabled = true
                        }
                    });
                }
                body.Children.Add(diffLines);
                break;

            case TimelineEntryKind.ToolCall:
                body.Children.Add(new Border
                {
                    Background = _theme.Brush("SonicCodeBgBrush"),
                    BorderBrush = _theme.Brush("SonicBorderBrush"),
                    BorderThickness = new Thickness(1),
                    CornerRadius = new CornerRadius(6),
                    Padding = new Thickness(8),
                    Child = new TextBlock
                    {
                        Text = entry.Content,
                        FontFamily = UiHelpers.MonoFont,
                        FontSize = 12,
                        Foreground = _theme.Brush("SonicAccentBrush"),
                        TextWrapping = TextWrapping.Wrap,
                        IsTextSelectionEnabled = true
                    }
                });
                break;

            case TimelineEntryKind.Approval:
                body.Children.Add(primaryText);
                StackPanel appBtns = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
                appBtns.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Approve", (_, _) => _ = RunSandboxCommandAsync("git status --short")));
                appBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Always Allow", (_, _) =>
                {
                    _ctrl.SandboxApprovalMode = "FullAuto";
                    _ = RunSandboxCommandAsync("git status --short");
                }));
                appBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Deny", (_, _) =>
                {
                    _terminalOutput.Text = "$ [Denied by user]";
                    _ctrl.NotifyStatus("Action denied");
                }));
                body.Children.Add(appBtns);
                break;

            case TimelineEntryKind.Error:
                body.Children.Add(new TextBlock
                {
                    Text = entry.Content,
                    FontFamily = UiHelpers.MonoFont,
                    FontSize = 12,
                    Foreground = _theme.Brush("SonicDangerBrush"),
                    TextWrapping = TextWrapping.Wrap,
                    IsTextSelectionEnabled = true
                });
                body.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Send to Build Fixer", (_, _) =>
                {
                    _ctrl.Swarm.UpdateRoleState("build-fixer", SubAgentRoleState.Working, entry.Title);
                    _ctrl.RequestNavigate("diagnostics");
                    _ctrl.NotifyStatus("Dispatched error to Build Fixer");
                }));
                break;

            default:
                body.Children.Add(primaryText);
                break;
        }

        string borderKey = entry.Kind switch
        {
            TimelineEntryKind.UserMessage => "SonicAccentBrush",
            TimelineEntryKind.Error => "SonicDangerBrush",
            TimelineEntryKind.Approval => "SonicWarningBrush",
            _ => "SonicBorderBrush"
        };

        return new Border
        {
            Background = _theme.Brush(entry.Kind == TimelineEntryKind.UserMessage ? "SonicSurfaceElevatedBrush" : "SonicSurfaceBrush"),
            BorderBrush = _theme.Brush(borderKey),
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(10),
            Padding = new Thickness(12),
            Margin = new Thickness(0, 4, 0, 4),
            HorizontalAlignment = HorizontalAlignment.Stretch,
            Child = body
        };
    }

    private Flyout BuildCapabilitiesPopover()
    {
        CapabilitiesReport cap = _ctrl.Sandbox.GetEffectiveCapabilities(_ctrl.Workspace.LoadSandboxPolicy());
        StackPanel sp = new() { Spacing = 6, MaxWidth = 420 };
        sp.Children.Add(new TextBlock
        {
            Text = $"What can this session do? ({cap.Profile})",
            FontSize = 14,
            FontWeight = FontWeights.Bold,
            Foreground = _theme.Brush("SonicAccentBrush")
        });
        sp.Children.Add(new TextBlock
        {
            Text = cap.Summary,
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap
        });
        sp.Children.Add(MakeCapLine("Read Roots", string.Join(", ", cap.FileSystemReadRoots)));
        sp.Children.Add(MakeCapLine("Write Roots", string.Join(", ", cap.FileSystemWriteRoots)));
        sp.Children.Add(MakeCapLine("Blocked Paths", string.Join(", ", cap.BlockedPaths)));
        sp.Children.Add(MakeCapLine("Network", $"{cap.NetworkPolicy} ({string.Join(", ", cap.AllowedHosts)})"));
        sp.Children.Add(MakeCapLine("Shell Exec", cap.ShellExecAllowed ? $"Allowed: {string.Join(", ", cap.AllowedCommands)}" : "Disabled (read-only allowlist)"));
        sp.Children.Add(MakeCapLine("Limits", $"Timeout {cap.MaxTimeoutSeconds}s · RAM {cap.MaxMemoryMb} MiB · CoW {(cap.CowOverlayEnabled ? "ON" : "OFF")} · GPU {(cap.CanAccessGpu ? "ON" : "OFF")}"));

        return new Flyout { Content = sp };
    }

    private TextBlock MakeCapLine(string label, string value) => new()
    {
        Text = $"{label}: {value}",
        FontSize = 11.5,
        Foreground = _theme.Brush("SonicTextMutedBrush"),
        TextWrapping = TextWrapping.Wrap
    };

    private MenuFlyout BuildMentionsMenu()
    {
        MenuFlyout menu = new();
        AddMentionGroup(menu, "Files", ["@file:engine/src/kv_pool.cu", "@file:gui/SonicStudio.WinUI/MainWindow.xaml.cs", "@file:presets/rules/default.toml"]);
        AddMentionGroup(menu, "Symbols", ["@symbol:InboxService", "@symbol:CapabilitiesReport", "@symbol:DiagnosticsAggregator"]);
        AddMentionGroup(menu, "Skills", ["@skill:cuda-sm89-profiler", "@skill:winui3-120fps-audit", "@skill:sandbox-acl-hardener"]);
        AddMentionGroup(menu, "Checkers", ["@checker:cargo-clippy", "@checker:roslyn-analyzers", "@checker:ruff", "@checker:clang-tidy"]);
        AddMentionGroup(menu, "Threads", _ctrl.Inbox.Threads.Take(4).Select(t => $"@thread:{t.Id}").ToArray());
        return menu;
    }

    private void AddMentionGroup(MenuFlyout parent, string title, string[] items)
    {
        MenuFlyoutSubItem sub = new() { Text = title };
        foreach (string token in items)
        {
            string captured = token;
            MenuFlyoutItem mi = new() { Text = captured };
            mi.Click += (_, _) => InsertIntoComposer(captured + " ");
            sub.Items.Add(mi);
        }
        parent.Items.Add(sub);
    }

    private MenuFlyout BuildSlashCommandsMenu()
    {
        MenuFlyout menu = new();
        (string Cmd, string Desc)[] cmds =
        [
            ("/review", "Run Reviewer + Security Auditor diff review"),
            ("/test", "Execute project test suite"),
            ("/fix", "Trigger Build Fixer on diagnostics"),
            ("/diff", "Inspect split worktree diff"),
            ("/skill", "Invoke or distill SKILL.md"),
            ("/swarm", "Dispatch task to 15-role swarm"),
            ("/sandbox", "Inspect effective sandbox capabilities"),
            ("/export", "Export current thread to Markdown")
        ];
        foreach ((string cmd, string desc) in cmds)
        {
            string captured = cmd;
            MenuFlyoutItem mi = new() { Text = $"{cmd} — {desc}" };
            mi.Click += (_, _) => InsertIntoComposer(captured + " ");
            menu.Items.Add(mi);
        }
        return menu;
    }

    private void InsertIntoComposer(string snippet)
    {
        _promptBox.Text = string.IsNullOrEmpty(_promptBox.Text) ? snippet : _promptBox.Text.TrimEnd() + " " + snippet;
        _promptBox.SelectionStart = _promptBox.Text.Length;
        _promptBox.Focus(FocusState.Programmatic);
    }

    private void PersistThreadComposerSettings()
    {
        if (_suppressConfigEvents) return;
        InboxThread? active = _ctrl.GetActiveThread();
        if (active is null) return;

        string? model = _modelBox.SelectedItem as string;
        SandboxProfileKind sandbox = ParseSandboxSelection();
        AutonomyMode autonomy = _autonomyBox.SelectedIndex switch
        {
            0 => AutonomyMode.Auto,
            2 => AutonomyMode.Manual,
            _ => AutonomyMode.Supervised
        };
        ReasoningEffort reasoning = (ReasoningEffort)Math.Clamp(_reasoningBox.SelectedIndex, 0, 3);
        _ctrl.Inbox.UpdateThreadSettings(active.Id, model, sandbox, autonomy, reasoning, _speedToggle.IsOn);
    }

    private SandboxProfileKind ParseSandboxSelection() => _sandboxBox.SelectedIndex switch
    {
        0 => SandboxProfileKind.Strict,
        2 => SandboxProfileKind.Relaxed,
        3 => SandboxProfileKind.Custom,
        _ => SandboxProfileKind.Standard
    };

    private async Task SendMessageAsync()
    {
        string text = _promptBox.Text.Trim();
        if (string.IsNullOrWhiteSpace(text) && _pendingAttachments.Count == 0) return;

        InboxThread active = _ctrl.GetActiveThread() ?? _ctrl.Inbox.CreateThread("Quick Harness Thread");
        string chosenRole = (_subAgentBox.SelectedItem as string ?? "Role: Coordinator").Replace("Role: ", string.Empty, StringComparison.Ordinal);

        ChatMessageItem userMsg = new(
            Id: "u-" + Guid.NewGuid().ToString("N")[..8],
            Role: "user",
            Content: string.IsNullOrWhiteSpace(text) ? "[Multimodal attachment]" : text,
            Timestamp: DateTimeOffset.Now,
            TokenCount: Math.Max(8, text.Length / 4),
            IsPinned: false,
            IsPruned: false,
            BranchId: active.BranchId,
            Attachments: _pendingAttachments.Count > 0 ? _pendingAttachments.ToArray() : null);
        _ctrl.ChatMessages.Add(userMsg);

        ThreadTimelineEntry userEntry = new(
            Id: userMsg.Id,
            Kind: TimelineEntryKind.UserMessage,
            Author: "You",
            Title: $"To {chosenRole}",
            Content: userMsg.Content,
            Timestamp: userMsg.Timestamp,
            TokenCount: userMsg.TokenCount,
            BranchId: active.BranchId);

        _ctrl.Inbox.RecordActivity(active.Id, userEntry, ThreadStatus.Running, $"{chosenRole} processing prompt...");

        _promptBox.Text = string.Empty;
        _pendingAttachments.Clear();
        _attachmentChips.Children.Clear();

        ThreadTimelineEntry streamPlaceholder = new(
            Id: "a-" + Guid.NewGuid().ToString("N")[..8],
            Kind: TimelineEntryKind.AssistantMessage,
            Author: $"Sonic ({chosenRole})",
            Title: _speedToggle.IsOn ? "Speed Mode · MTP" : "Standard Response",
            Content: string.Empty,
            Timestamp: DateTimeOffset.Now,
            TokenCount: 0,
            BranchId: active.BranchId);

        Border assistantCard = BuildTimelineCard(active, streamPlaceholder, out TextBlock streamBlock);
        _activeStreamBlock = streamBlock;
        _activeStreamBuffer.Clear();
        _coalescer.Clear();
        _timelineList.Items.Add(assistantCard);
        _timelineList.ScrollIntoView(assistantCard);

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
                useMtp: _speedToggle.IsOn || _ctrl.Telemetry.Speculation != SpeculationMode.Off,
                temperature: 0.7,
                maxTokens: 1024,
                delta => _coalescer.Enqueue(delta),
                ct);

            if (!connected)
            {
                _coalescer.Enqueue(
                    $"[{chosenRole} · Sandbox: {ParseSandboxSelection()} · Speed Mode: {(_speedToggle.IsOn ? "ON" : "OFF")}]\n\n" +
                    "sonic-server (`http://127.0.0.1:11435`) is in standby. Start it via `scripts/launch-sonic.ps1` or load a model in **Model Browser** for live 134+ tok/s streaming.\n\n" +
                    $"Recorded prompt ({userMsg.TokenCount} tokens) on thread `{active.Id}`.");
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
            int tok = Math.Max(4, finalText.Length / 4);
            _ctrl.ChatMessages.Add(new ChatMessageItem(streamPlaceholder.Id, "assistant", finalText, DateTimeOffset.Now, tok, false, false, active.BranchId));
            _ctrl.Inbox.RecordActivity(active.Id, streamPlaceholder with { Content = finalText, TokenCount = tok }, ThreadStatus.Idle);
            _isGenerating = false;
            _sendBtn.Content = _ctrl.Localization.Get("ComposerSend");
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
        }
        else
        {
            picker.FileTypeFilter.Add(".wav");
        }

        StorageFile? file = await picker.PickSingleFileAsync();
        if (file is null) return;

        long size = File.Exists(file.Path) ? new FileInfo(file.Path).Length : 0;
        _pendingAttachments.Add(new ChatAttachment(kind, file.Path, file.Name, size));
        _attachmentChips.Children.Add(UiHelpers.MakeBadge(_theme, $"{kind.ToUpperInvariant()}: {file.Name}", "accent_secondary"));
        _ctrl.NotifyStatus($"Attached {kind}: {file.Name}");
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

    private void ForkActiveThread(string? fromEntryId)
    {
        InboxThread? active = _ctrl.GetActiveThread();
        if (active is null) return;
        InboxThread? forked = _ctrl.Inbox.ForkThread(active.Id, fromEntryId);
        if (forked is not null)
        {
            _ctrl.OpenThread(forked.Id, navigateToTimeline: false);
            _ctrl.NotifyStatus($"Branched new thread '{forked.Title}' ({forked.Timeline.Count} entries)");
        }
    }

    private void ExportThread(string format)
    {
        InboxThread? active = _ctrl.GetActiveThread();
        if (active is null) return;
        string exportsDir = Path.Combine(_ctrl.Workspace.SonicHome, "exports");
        Directory.CreateDirectory(exportsDir);
        string ext = format == "json" ? "json" : "md";
        string path = Path.Combine(exportsDir, $"{active.Id}.{ext}");
        string content = format == "json"
            ? _ctrl.Inbox.ExportThreadJson(active.Id)
            : _ctrl.Inbox.ExportThreadMarkdown(active.Id);
        File.WriteAllText(path, content, Encoding.UTF8);
        _ctrl.NotifyStatus($"Exported thread -> {path}");
    }

    private void DistillSession()
    {
        SkillDocument skill = _ctrl.Workspace.DistillSessionToSkill($"harness-flow-{DateTime.Now:HHmm}", _ctrl.ChatMessages);
        _ctrl.NotifyStatus($"Distilled session -> {skill.FilePath}");
    }

    private static string EntryTone(TimelineEntryKind kind) => kind switch
    {
        TimelineEntryKind.UserMessage => "accent",
        TimelineEntryKind.AssistantMessage => "success",
        TimelineEntryKind.Reasoning => "accent_secondary",
        TimelineEntryKind.ToolCall => "accent",
        TimelineEntryKind.Diff => "success",
        TimelineEntryKind.Approval => "warning",
        TimelineEntryKind.Diagnostic => "warning",
        TimelineEntryKind.Error => "danger",
        _ => "muted"
    };
}
