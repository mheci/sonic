using System.Globalization;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Upgraded Per-Session Sandbox Configurator &amp; MCP View:
/// - Strict / Standard / Relaxed / Custom profile selector
/// - Effective-capabilities inspector (CapabilitiesReport)
/// - CoW overlay diff / discard / promote controls
/// - SHA-256 hash-chained audit log viewer with live integrity verification
/// - MCP servers (stdio + HTTP/SSE) and presets/rules/default.toml editor.
/// </summary>
public sealed class McpSandboxView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;

    private readonly StackPanel _profileBar;
    private readonly StackPanel _capabilitiesPanel;
    private readonly StackPanel _overlayPanel;
    private readonly StackPanel _auditPanel;
    private readonly TextBlock _auditVerifyBadge;
    private readonly ListView _serverList;
    private readonly TextBox _newNameBox;
    private readonly TextBox _newEndpointBox;
    private readonly ComboBox _newTransportBox;
    private readonly ComboBox _approvalModeBox;
    private readonly TextBox _policyTomlBox;

    private List<McpServerConfig> _servers;
    private SandboxPolicyModel _policy;

    public McpSandboxView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;
        _servers = _ctrl.Workspace.LoadMcpServers();
        _policy = _ctrl.Workspace.LoadSandboxPolicy();

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Profile pills
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Scrollable dashboard

        // Header
        Grid hdr = new() { ColumnSpacing = 8 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            _ctrl.Localization.Get("SandboxTitle"),
            "Strict/Standard/Relaxed/Custom sandbox profiles · Effective Capabilities · CoW Overlay · SHA-256 Audit Log · MCP Servers"));

        StackPanel modeRow = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        _approvalModeBox = new ComboBox { Width = 134 };
        _approvalModeBox.Items.Add("Ask");
        _approvalModeBox.Items.Add("AutoSafe");
        _approvalModeBox.Items.Add("FullAuto");
        _approvalModeBox.SelectedIndex = 1;
        _approvalModeBox.SelectionChanged += (_, _) =>
        {
            if (_approvalModeBox.SelectedItem is string mode)
            {
                _ctrl.SandboxApprovalMode = mode;
                _ctrl.NotifyStatus($"Sandbox approval mode -> {mode}");
            }
        };
        modeRow.Children.Add(new TextBlock { Text = "Approval:", VerticalAlignment = VerticalAlignment.Center, Foreground = _theme.Brush("SonicTextMutedBrush") });
        modeRow.Children.Add(_approvalModeBox);
        modeRow.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Save Rules TOML", (_, _) => SavePolicy()));
        Grid.SetColumn(modeRow, 1);
        hdr.Children.Add(modeRow);
        root.Children.Add(hdr);

        // Profile selector bar
        _profileBar = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        Grid.SetRow(_profileBar, 1);
        root.Children.Add(_profileBar);

        // Main scrollable workspace
        StackPanel body = new() { Spacing = 12, Padding = new Thickness(0, 0, 6, 16) };

        // Row A: Capabilities Inspector + CoW Overlay Controls
        Grid topSplit = new() { ColumnSpacing = 12 };
        topSplit.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.1, GridUnitType.Star) });
        topSplit.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        _capabilitiesPanel = new StackPanel { Spacing = 6 };
        topSplit.Children.Add(UiHelpers.MakeCard(_theme, _capabilitiesPanel, elevated: true, padding: 12));

        StackPanel overlayWrap = new() { Spacing = 8 };
        Grid ovHdr = new();
        ovHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        ovHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        ovHdr.Children.Add(new TextBlock
        {
            Text = "COPY-ON-WRITE (CoW) OVERLAY",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicAccentBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        StackPanel ovBtns = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
        ovBtns.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Promote to Worktree", (_, _) =>
        {
            int n = _ctrl.Sandbox.PromoteOverlay();
            _ctrl.NotifyStatus($"Promoted {n} CoW overlay file(s) to worktree");
        }));
        ovBtns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Discard Overlay", (_, _) =>
        {
            int n = _ctrl.Sandbox.DiscardOverlay();
            _ctrl.NotifyStatus($"Discarded {n} CoW overlay file(s)");
        }));
        Grid.SetColumn(ovBtns, 1);
        ovHdr.Children.Add(ovBtns);
        overlayWrap.Children.Add(ovHdr);

        _overlayPanel = new StackPanel { Spacing = 6 };
        overlayWrap.Children.Add(_overlayPanel);
        Border ovCard = UiHelpers.MakeCard(_theme, overlayWrap, elevated: true, padding: 12);
        Grid.SetColumn(ovCard, 1);
        topSplit.Children.Add(ovCard);
        body.Children.Add(topSplit);

        // Row B: Hash-Chained Audit Log Viewer
        StackPanel auditWrap = new() { Spacing = 8 };
        Grid audHdr = new();
        audHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        audHdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        audHdr.Children.Add(new TextBlock
        {
            Text = "HASH-CHAINED SHA-256 AUDIT LOG",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicSuccessBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        _auditVerifyBadge = new TextBlock
        {
            FontSize = 12,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicSuccessBrush"),
            VerticalAlignment = VerticalAlignment.Center
        };
        Grid.SetColumn(_auditVerifyBadge, 1);
        audHdr.Children.Add(_auditVerifyBadge);
        auditWrap.Children.Add(audHdr);

        _auditPanel = new StackPanel { Spacing = 4 };
        auditWrap.Children.Add(_auditPanel);
        body.Children.Add(UiHelpers.MakeCard(_theme, auditWrap, elevated: true, padding: 12));

        // Row C: MCP Servers + Sandbox Policy TOML
        Grid bottomSplit = new() { ColumnSpacing = 12 };
        bottomSplit.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.15, GridUnitType.Star) });
        bottomSplit.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        StackPanel mcpCol = new() { Spacing = 8 };
        mcpCol.Children.Add(new TextBlock
        {
            Text = "MCP SERVERS (STDIO & STREAMABLE HTTP/SSE)",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        });

        _serverList = new ListView { SelectionMode = ListViewSelectionMode.None, MaxHeight = 320 };
        mcpCol.Children.Add(_serverList);

        Grid addRow = new() { ColumnSpacing = 6 };
        addRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        addRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        addRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.3, GridUnitType.Star) });
        addRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

        _newNameBox = new TextBox { PlaceholderText = "Server name" };
        _newTransportBox = new ComboBox { Width = 108 };
        _newTransportBox.Items.Add("stdio");
        _newTransportBox.Items.Add("http-sse");
        _newTransportBox.SelectedIndex = 0;
        _newEndpointBox = new TextBox { PlaceholderText = "Command or https://..." };
        Button addBtn = UiHelpers.MakePrimaryButton(_theme, "+ Add", (_, _) => AddServer());

        addRow.Children.Add(_newNameBox);
        Grid.SetColumn(_newTransportBox, 1);
        addRow.Children.Add(_newTransportBox);
        Grid.SetColumn(_newEndpointBox, 2);
        addRow.Children.Add(_newEndpointBox);
        Grid.SetColumn(addBtn, 3);
        addRow.Children.Add(addBtn);
        mcpCol.Children.Add(addRow);
        bottomSplit.Children.Add(UiHelpers.MakeCard(_theme, mcpCol, elevated: false, padding: 10));

        StackPanel rulesCol = new() { Spacing = 6 };
        rulesCol.Children.Add(new TextBlock
        {
            Text = $"SANDBOX POLICY ({_policy.FilePath})",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        });

        _policyTomlBox = new TextBox
        {
            Text = _policy.RawToml,
            AcceptsReturn = true,
            TextWrapping = TextWrapping.NoWrap,
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12,
            MinHeight = 260
        };
        rulesCol.Children.Add(_policyTomlBox);

        Border rulesCard = UiHelpers.MakeCard(_theme, rulesCol, elevated: true, padding: 12);
        Grid.SetColumn(rulesCard, 1);
        bottomSplit.Children.Add(rulesCard);
        body.Children.Add(bottomSplit);

        ScrollViewer scroller = new()
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Content = body
        };
        Grid.SetRow(scroller, 2);
        root.Children.Add(scroller);

        Content = root;

        _ctrl.Sandbox.Changed += () => DispatcherQueue.TryEnqueue(RenderSandboxPanels);
        RenderSandboxPanels();
        RenderServers();
    }

    private void RenderSandboxPanels()
    {
        // Profile pills
        _profileBar.Children.Clear();
        _profileBar.Children.Add(new TextBlock
        {
            Text = "Session Sandbox Profile:",
            FontSize = 12.5,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush"),
            VerticalAlignment = VerticalAlignment.Center
        });
        foreach (SandboxProfileKind p in Enum.GetValues<SandboxProfileKind>())
        {
            SandboxProfileKind captured = p;
            _profileBar.Children.Add(UiHelpers.MakePillButton(_theme, p.ToString(), _ctrl.Sandbox.ActiveProfile == captured, (_, _) =>
            {
                _ctrl.Sandbox.SetProfile(captured, _policy);
                _ctrl.NotifyStatus($"Sandbox profile -> {captured}");
            }));
        }

        // Effective Capabilities Inspector
        CapabilitiesReport cap = _ctrl.Sandbox.GetEffectiveCapabilities(_policy);
        _capabilitiesPanel.Children.Clear();
        _capabilitiesPanel.Children.Add(new TextBlock
        {
            Text = $"EFFECTIVE CAPABILITIES · {cap.Profile.ToString().ToUpperInvariant()}",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicAccentBrush")
        });
        _capabilitiesPanel.Children.Add(new TextBlock
        {
            Text = cap.Summary,
            FontSize = 12.5,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap
        });
        AddCapRow("FS Read Roots", string.Join(", ", cap.FileSystemReadRoots));
        AddCapRow("FS Write Roots", string.Join(", ", cap.FileSystemWriteRoots));
        AddCapRow("Blocked Paths", string.Join(", ", cap.BlockedPaths));
        AddCapRow("Network Policy", $"{cap.NetworkPolicy} · Hosts: {string.Join(", ", cap.AllowedHosts)}");
        AddCapRow("Shell Exec", cap.ShellExecAllowed ? $"Allowed ({string.Join(", ", cap.AllowedCommands)})" : "Blocked");
        AddCapRow("Denied Commands", string.Join(", ", cap.DeniedCommands));
        AddCapRow("Limits & Flags", $"Timeout {cap.MaxTimeoutSeconds}s · RAM {cap.MaxMemoryMb} MiB · GitWrite={cap.CanAccessGitWrite} · GPU={cap.CanAccessGpu} · CoW={cap.CowOverlayEnabled}");

        // CoW Overlay list
        _overlayPanel.Children.Clear();
        if (_ctrl.Sandbox.OverlayEntries.Count == 0)
        {
            _overlayPanel.Children.Add(new TextBlock
            {
                Text = "CoW overlay is clean (0 pending staged files).",
                FontSize = 12,
                Foreground = _theme.Brush("SonicSuccessBrush")
            });
        }
        else
        {
            foreach (CowOverlayEntry entry in _ctrl.Sandbox.OverlayEntries)
            {
                StackPanel ovItem = new() { Spacing = 4 };
                StackPanel top = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
                top.Children.Add(UiHelpers.MakeBadge(_theme, entry.ChangeKind, entry.ChangeKind == "Added" ? "success" : "accent"));
                top.Children.Add(new TextBlock
                {
                    Text = entry.RelativePath,
                    FontFamily = UiHelpers.MonoFont,
                    FontSize = 12,
                    Foreground = _theme.Brush("SonicTextBrush")
                });
                top.Children.Add(UiHelpers.MakeBadge(_theme, $"+{entry.LinesAdded} / -{entry.LinesRemoved}", "muted"));
                ovItem.Children.Add(top);
                ovItem.Children.Add(new Border
                {
                    Background = _theme.Brush("SonicCodeBgBrush"),
                    CornerRadius = new CornerRadius(5),
                    Padding = new Thickness(6),
                    Child = new TextBlock
                    {
                        Text = entry.DiffPreview,
                        FontFamily = UiHelpers.MonoFont,
                        FontSize = 11,
                        Foreground = _theme.Brush("SonicTextMutedBrush"),
                        TextWrapping = TextWrapping.Wrap
                    }
                });
                _overlayPanel.Children.Add(UiHelpers.MakeCard(_theme, ovItem, elevated: false, padding: 8));
            }
        }

        // Hash-Chained Audit Log
        (bool isValid, int verifiedCount, string? reason) = SandboxConfigService.VerifyAuditChain(_ctrl.Sandbox.AuditLog);
        _auditVerifyBadge.Text = isValid
            ? $"✓ Chain Verified ({verifiedCount}/{_ctrl.Sandbox.AuditLog.Count} SHA-256 entries intact)"
            : $"✗ Integrity Failure: {reason}";
        _auditVerifyBadge.Foreground = _theme.Brush(isValid ? "SonicSuccessBrush" : "SonicDangerBrush");

        _auditPanel.Children.Clear();
        foreach (AuditLogEntry log in _ctrl.Sandbox.AuditLog.TakeLast(10).Reverse())
        {
            _auditPanel.Children.Add(new Border
            {
                Background = _theme.Brush("SonicCodeBgBrush"),
                CornerRadius = new CornerRadius(5),
                Padding = new Thickness(8, 4, 8, 4),
                Child = new TextBlock
                {
                    Text = string.Create(
                        CultureInfo.InvariantCulture,
                        $"#{log.Sequence} [{log.Timestamp:HH:mm:ss}] {log.Actor} · {log.Action} -> {log.Target} ({log.Outcome}) · sha256:{log.EntryHash[..12]}..."),
                    FontFamily = UiHelpers.MonoFont,
                    FontSize = 11.5,
                    Foreground = _theme.Brush("SonicTextBrush"),
                    TextWrapping = TextWrapping.Wrap,
                    IsTextSelectionEnabled = true
                }
            });
        }
    }

    private void AddCapRow(string label, string value)
    {
        _capabilitiesPanel.Children.Add(new TextBlock
        {
            Text = $"{label}: {value}",
            FontSize = 11.5,
            Foreground = _theme.Brush("SonicTextMutedBrush"),
            TextWrapping = TextWrapping.Wrap
        });
    }

    private void RenderServers()
    {
        _serverList.Items.Clear();
        for (int i = 0; i < _servers.Count; i++)
        {
            int idx = i;
            McpServerConfig srv = _servers[idx];
            StackPanel sp = new() { Spacing = 5 };

            Grid top = new();
            top.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            top.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel titleRow = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            titleRow.Children.Add(new TextBlock { Text = srv.Name, FontWeight = FontWeights.SemiBold, FontSize = 13.5, Foreground = _theme.Brush("SonicTextBrush") });
            titleRow.Children.Add(UiHelpers.MakeBadge(_theme, srv.Transport, "accent_secondary"));
            titleRow.Children.Add(UiHelpers.MakeBadge(_theme, srv.IsConnected ? "Connected" : "Stopped", srv.IsConnected ? "success" : "muted"));
            top.Children.Add(titleRow);

            Button toggleBtn = UiHelpers.MakeSecondaryButton(_theme, srv.IsConnected ? "Disconnect" : "Connect", (_, _) =>
            {
                _servers[idx] = _servers[idx] with { IsConnected = !_servers[idx].IsConnected };
                _ctrl.Workspace.SaveMcpServers(_servers);
                RenderServers();
            });
            Grid.SetColumn(toggleBtn, 1);
            top.Children.Add(toggleBtn);
            sp.Children.Add(top);

            sp.Children.Add(new TextBlock
            {
                Text = $"Endpoint: {srv.EndpointOrCommand} · Policy: {srv.ApprovalMode} · Tools ({srv.Tools.Count}): {string.Join(", ", srv.Tools)}",
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                TextWrapping = TextWrapping.Wrap
            });

            _serverList.Items.Add(UiHelpers.MakeCard(_theme, sp, elevated: true, padding: 10));
        }
    }

    private void AddServer()
    {
        if (string.IsNullOrWhiteSpace(_newNameBox.Text) || string.IsNullOrWhiteSpace(_newEndpointBox.Text)) return;
        string transport = _newTransportBox.SelectedItem as string ?? "stdio";
        _servers.Add(new McpServerConfig(
            "mcp-" + Guid.NewGuid().ToString("N")[..6],
            _newNameBox.Text.Trim(),
            transport,
            _newEndpointBox.Text.Trim(),
            true,
            _ctrl.SandboxApprovalMode,
            new[] { "tools.discover" },
            Array.Empty<string>(),
            Array.Empty<string>(),
            new[] { $"[info] Added {transport} server at {DateTime.Now:HH:mm:ss}" }));
        _ctrl.Workspace.SaveMcpServers(_servers);
        _newNameBox.Text = string.Empty;
        _newEndpointBox.Text = string.Empty;
        RenderServers();
        _ctrl.NotifyStatus("Added MCP server");
    }

    private void SavePolicy()
    {
        _policy = _policy with { RawToml = _policyTomlBox.Text };
        WorkspaceDataService.SaveSandboxPolicy(_policy);
        _ctrl.Sandbox.AppendAudit("user", "sandbox.save_toml", _policy.FilePath, "Saved");
        RenderSandboxPanels();
        _ctrl.NotifyStatus($"Saved sandbox policy -> {_policy.FilePath}");
    }
}
