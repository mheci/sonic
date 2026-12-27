using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.Core.Services;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// MCP Servers (stdio + Streamable HTTP/SSE) and Win11/Linux Sandbox Rules Editor (presets/rules/default.toml).
/// </summary>
public sealed class McpSandboxView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;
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
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        // Header
        Grid hdr = new() { ColumnSpacing = 8 };
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        hdr.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
        hdr.Children.Add(UiHelpers.MakeHeader(
            _theme,
            "MCP Servers & OS Sandbox Rules",
            "Manage stdio & Streamable HTTP/SSE MCP servers, inspect tools/resources/logs, and edit presets/rules/default.toml"));

        StackPanel modeRow = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
        _approvalModeBox = new ComboBox { Width = 140 };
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

        // Two columns: Left MCP Servers + Add Server, Right Sandbox TOML Policy
        Grid split = new() { ColumnSpacing = 12 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.15, GridUnitType.Star) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        Grid mcpCol = new() { RowSpacing = 8 };
        mcpCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });
        mcpCol.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

        _serverList = new ListView { SelectionMode = ListViewSelectionMode.None };
        mcpCol.Children.Add(_serverList);

        StackPanel addServer = new() { Spacing = 6 };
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
        addServer.Children.Add(addRow);
        Grid.SetRow(addServer, 1);
        mcpCol.Children.Add(addServer);

        split.Children.Add(UiHelpers.MakeCard(_theme, mcpCol, elevated: false, padding: 10));

        // Right: presets/rules/default.toml editor
        Grid rulesCol = new() { RowSpacing = 6 };
        rulesCol.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
        rulesCol.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) });

        rulesCol.Children.Add(new TextBlock
        {
            Text = $"Sandbox Policy ({_policy.FilePath})",
            FontSize = 13,
            FontWeight = FontWeights.SemiBold,
            Foreground = _theme.Brush("SonicTextBrush")
        });

        _policyTomlBox = new TextBox
        {
            Text = _policy.RawToml,
            AcceptsReturn = true,
            TextWrapping = TextWrapping.NoWrap,
            FontFamily = UiHelpers.MonoFont,
            FontSize = 12
        };
        Grid.SetRow(_policyTomlBox, 1);
        rulesCol.Children.Add(_policyTomlBox);

        Border rulesCard = UiHelpers.MakeCard(_theme, rulesCol, elevated: true, padding: 12);
        Grid.SetColumn(rulesCard, 1);
        split.Children.Add(rulesCard);

        Grid.SetRow(split, 1);
        root.Children.Add(split);

        Content = root;
        RenderServers();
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
                Text = $"Endpoint: {srv.EndpointOrCommand} · Policy: {srv.ApprovalMode}",
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            });
            sp.Children.Add(new TextBlock
            {
                Text = $"Tools ({srv.Tools.Count}): {string.Join(", ", srv.Tools)}\n" +
                       $"Resources: {string.Join(", ", srv.Resources)} · Prompts: {string.Join(", ", srv.Prompts)}",
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextWrapping = TextWrapping.Wrap
            });
            sp.Children.Add(new Border
            {
                Background = _theme.Brush("SonicCodeBgBrush"),
                CornerRadius = new CornerRadius(5),
                Padding = new Thickness(6),
                Child = new TextBlock
                {
                    Text = string.Join("\n", srv.RecentLogs),
                    FontFamily = UiHelpers.MonoFont,
                    FontSize = 11,
                    Foreground = _theme.Brush("SonicTextMutedBrush")
                }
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
            ["tools.discover"],
            [],
            [],
            [$"[info] Added {transport} server at {DateTime.Now:HH:mm:ss}"]));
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
        _ctrl.NotifyStatus($"Saved sandbox policy -> {_policy.FilePath}");
    }
}
