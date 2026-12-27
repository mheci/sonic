using System.Globalization;
using Microsoft.UI.Text;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using SonicStudio.Core.Models;
using SonicStudio.WinUI.Services;
using SonicStudio.WinUI.Theme;

namespace SonicStudio.WinUI.Views;

/// <summary>
/// Sub-Agent Swarm View: visual roster of all 15 built-in named sub-agents,
/// live swarm topology cards, per-role &amp; aggregate token/cost budgets,
/// and structured multi-agent debate/consensus controls.
/// </summary>
public sealed class SwarmView : UserControl
{
    private readonly StudioController _ctrl;
    private readonly ThemeManager _theme;

    private readonly TextBlock _activeCountVal;
    private readonly TextBlock _tokenBudgetVal;
    private readonly TextBlock _costVal;
    private readonly StackPanel _topologyRow;
    private readonly StackPanel _rosterPanel;
    private readonly TextBox _debateTopicBox;
    private readonly ComboBox _consensusModeBox;
    private readonly TextBlock _debateStatusText;
    private readonly StackPanel _debateVotesPanel;

    public SwarmView(StudioController ctrl, ThemeManager theme)
    {
        _ctrl = ctrl;
        _theme = theme;

        Grid root = new() { RowSpacing = 12, Padding = new Thickness(20, 14, 20, 14) };
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // Header
        root.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto }); // KPI Tiles
        root.RowDefinitions.Add(new RowDefinition { Height = new GridLength(1, GridUnitType.Star) }); // Split: Roster + Debate/Topology

        root.Children.Add(UiHelpers.MakeHeader(
            _theme,
            _ctrl.Localization.Get("SwarmTitle"),
            "15 built-in named sub-agents · live DAG topology · token/cost budgets · multi-agent debate & consensus"));

        // Row 1: Summary Metrics
        Grid kpis = new() { ColumnSpacing = 10 };
        kpis.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        kpis.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        kpis.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
        kpis.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

        TextBlock totalRolesVal = new() { Text = "15 Roles", FontSize = 20, FontWeight = FontWeights.Bold, Foreground = _theme.Brush("SonicAccentBrush") };
        _activeCountVal = new TextBlock { FontSize = 20, FontWeight = FontWeights.Bold, Foreground = _theme.Brush("SonicSuccessBrush") };
        _tokenBudgetVal = new TextBlock { FontSize = 18, FontWeight = FontWeights.Bold, Foreground = _theme.Brush("SonicTextBrush") };
        _costVal = new TextBlock { FontSize = 20, FontWeight = FontWeights.Bold, Foreground = _theme.Brush("SonicWarningBrush") };

        kpis.Children.Add(UiHelpers.MakeMetricTile(_theme, "Built-in Roster", totalRolesVal, "Scout -> Packager"));
        Border t2 = UiHelpers.MakeMetricTile(_theme, "Active Workers", _activeCountVal, "Working / Debating");
        Grid.SetColumn(t2, 1);
        kpis.Children.Add(t2);
        Border t3 = UiHelpers.MakeMetricTile(_theme, "Swarm Token Budget", _tokenBudgetVal, "Used / Allocated");
        Grid.SetColumn(t3, 2);
        kpis.Children.Add(t3);
        Border t4 = UiHelpers.MakeMetricTile(_theme, "Estimated Cost", _costVal, "Local GPU = $0.00");
        Grid.SetColumn(t4, 3);
        kpis.Children.Add(t4);

        Grid.SetRow(kpis, 1);
        root.Children.Add(kpis);

        // Row 2: Main Split (Left 15-Role Roster, Right Topology + Debate/Consensus)
        Grid split = new() { ColumnSpacing = 12 };
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.4, GridUnitType.Star) });
        split.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.0, GridUnitType.Star) });

        _rosterPanel = new StackPanel { Spacing = 8, Padding = new Thickness(0, 0, 6, 8) };
        ScrollViewer rosterScroll = new()
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Content = _rosterPanel
        };
        split.Children.Add(UiHelpers.MakeCard(_theme, rosterScroll, elevated: false, padding: 10));

        // Right column: Topology + Debate/Consensus
        StackPanel rightCol = new() { Spacing = 12 };

        StackPanel topoStack = new() { Spacing = 8 };
        topoStack.Children.Add(new TextBlock
        {
            Text = "LIVE SWARM TOPOLOGY",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicTextMutedBrush")
        });
        _topologyRow = new StackPanel { Spacing = 6 };
        topoStack.Children.Add(_topologyRow);
        rightCol.Children.Add(UiHelpers.MakeCard(_theme, topoStack, elevated: true, padding: 12));

        StackPanel debateStack = new() { Spacing = 8 };
        debateStack.Children.Add(new TextBlock
        {
            Text = "DEBATE & CONSENSUS ENGINE",
            FontSize = 11.5,
            FontWeight = FontWeights.Bold,
            CharacterSpacing = 70,
            Foreground = _theme.Brush("SonicAccentBrush")
        });

        _debateTopicBox = new TextBox
        {
            Header = "Debate Topic",
            Text = _ctrl.Swarm.Debate.Topic,
            TextWrapping = TextWrapping.Wrap
        };
        debateStack.Children.Add(_debateTopicBox);

        StackPanel debateControls = new() { Orientation = Orientation.Horizontal, Spacing = 8 };
        _consensusModeBox = new ComboBox { Width = 140 };
        _consensusModeBox.Items.Add("Majority");
        _consensusModeBox.Items.Add("Unanimous");
        _consensusModeBox.Items.Add("Judge");
        _consensusModeBox.SelectedIndex = 0;
        debateControls.Children.Add(_consensusModeBox);

        debateControls.Children.Add(UiHelpers.MakePrimaryButton(_theme, "Start Debate", (_, _) =>
        {
            ConsensusMode mode = _consensusModeBox.SelectedIndex switch
            {
                1 => ConsensusMode.Unanimous,
                2 => ConsensusMode.Judge,
                _ => ConsensusMode.Majority
            };
            _ctrl.Swarm.StartDebate(_debateTopicBox.Text, mode, 3);
            _ctrl.NotifyStatus($"Started multi-agent debate ({mode})");
        }));
        debateControls.Children.Add(UiHelpers.MakeSecondaryButton(_theme, "Advance Round", (_, _) =>
        {
            SwarmDebateState s = _ctrl.Swarm.AdvanceDebateRound();
            _ctrl.NotifyStatus(s.Summary);
        }));
        debateStack.Children.Add(debateControls);

        _debateStatusText = new TextBlock
        {
            FontSize = 12,
            Foreground = _theme.Brush("SonicTextBrush"),
            TextWrapping = TextWrapping.Wrap
        };
        debateStack.Children.Add(_debateStatusText);

        _debateVotesPanel = new StackPanel { Spacing = 6 };
        debateStack.Children.Add(_debateVotesPanel);

        rightCol.Children.Add(UiHelpers.MakeCard(_theme, debateStack, elevated: true, padding: 12));

        ScrollViewer rightScroll = new()
        {
            VerticalScrollBarVisibility = ScrollBarVisibility.Auto,
            Content = rightCol
        };
        Grid.SetColumn(rightScroll, 1);
        split.Children.Add(rightScroll);

        Grid.SetRow(split, 2);
        root.Children.Add(split);

        Content = root;

        _ctrl.Swarm.Changed += () => DispatcherQueue.TryEnqueue(RenderSwarm);
        RenderSwarm();
    }

    private void RenderSwarm()
    {
        IReadOnlyList<SubAgentRole> roles = _ctrl.Swarm.Roles;
        int working = roles.Count(r => r.State is SubAgentRoleState.Working or SubAgentRoleState.Debating);
        _activeCountVal.Text = $"{working} / {roles.Count}";
        _tokenBudgetVal.Text = string.Create(CultureInfo.InvariantCulture, $"{_ctrl.Swarm.TotalTokensUsed / 1000.0:0.1}k / {_ctrl.Swarm.TotalTokenBudget / 1000.0:0.0}k");
        _costVal.Text = string.Create(CultureInfo.InvariantCulture, $"${_ctrl.Swarm.TotalCostUsedUsd:0.00} / ${_ctrl.Swarm.TotalCostBudgetUsd:0.00}");

        // Render 15-Role Roster Cards
        _rosterPanel.Children.Clear();
        foreach (SubAgentRole role in roles)
        {
            Grid row = new() { RowSpacing = 5 };
            row.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            row.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });
            row.RowDefinitions.Add(new RowDefinition { Height = GridLength.Auto });

            Grid top = new() { ColumnSpacing = 8 };
            top.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            top.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            StackPanel nameRow = new() { Orientation = Orientation.Horizontal, Spacing = 8, VerticalAlignment = VerticalAlignment.Center };
            nameRow.Children.Add(new TextBlock
            {
                Text = role.Name,
                FontSize = 14,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicTextBrush")
            });
            nameRow.Children.Add(UiHelpers.MakeBadge(_theme, role.State.ToString(), RoleTone(role.State)));
            nameRow.Children.Add(UiHelpers.MakeBadge(_theme, role.DefaultModel, "muted"));
            top.Children.Add(nameRow);

            StackPanel btns = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            string roleId = role.Id;
            bool isRunning = role.State is SubAgentRoleState.Working or SubAgentRoleState.Debating;
            btns.Children.Add(UiHelpers.MakeSecondaryButton(_theme, isRunning ? "Pause" : "Activate", (_, _) =>
            {
                _ctrl.Swarm.UpdateRoleState(roleId, isRunning ? SubAgentRoleState.Paused : SubAgentRoleState.Working);
            }));
            Grid.SetColumn(btns, 1);
            top.Children.Add(btns);
            row.Children.Add(top);

            TextBlock desc = new()
            {
                Text = $"{role.Specialty} · Task: {role.CurrentTask}",
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextMutedBrush"),
                TextWrapping = TextWrapping.Wrap
            };
            Grid.SetRow(desc, 1);
            row.Children.Add(desc);

            Grid budgetRow = new() { ColumnSpacing = 10 };
            budgetRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            budgetRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            double pct = role.TokenBudget > 0 ? Math.Clamp((double)role.TokensUsed / role.TokenBudget * 100.0, 0, 100) : 0;
            budgetRow.Children.Add(new ProgressBar
            {
                Minimum = 0,
                Maximum = 100,
                Value = pct,
                Height = 5,
                VerticalAlignment = VerticalAlignment.Center,
                Foreground = _theme.Brush(pct > 85 ? "SonicWarningBrush" : "SonicAccentBrush")
            });

            TextBlock budgetText = new()
            {
                Text = string.Create(CultureInfo.InvariantCulture, $"{role.TokensUsed:N0}/{role.TokenBudget:N0} tok · ${role.CostUsedUsd:0.00}/${role.CostBudgetUsd:0.00}"),
                FontSize = 11,
                Foreground = _theme.Brush("SonicTextMutedBrush")
            };
            Grid.SetColumn(budgetText, 1);
            budgetRow.Children.Add(budgetText);

            Grid.SetRow(budgetRow, 2);
            row.Children.Add(budgetRow);

            _rosterPanel.Children.Add(UiHelpers.MakeCard(_theme, row, elevated: true, padding: 10));
        }

        // Render Live Topology Tree
        _topologyRow.Children.Clear();
        IEnumerable<IGrouping<string, SubAgentRole>> groups = roles.GroupBy(r => r.ParentRoleId, StringComparer.OrdinalIgnoreCase);
        foreach (IGrouping<string, SubAgentRole> g in groups)
        {
            StackPanel edge = new() { Orientation = Orientation.Horizontal, Spacing = 6 };
            edge.Children.Add(UiHelpers.MakeBadge(_theme, g.Key, "accent"));
            edge.Children.Add(new TextBlock { Text = "->", Foreground = _theme.Brush("SonicTextMutedBrush"), VerticalAlignment = VerticalAlignment.Center });
            edge.Children.Add(new TextBlock
            {
                Text = string.Join(", ", g.Select(r => $"{r.Name} ({r.State})")),
                FontSize = 12,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextWrapping = TextWrapping.Wrap,
                VerticalAlignment = VerticalAlignment.Center
            });
            _topologyRow.Children.Add(edge);
        }

        // Render Debate Status + Votes
        SwarmDebateState d = _ctrl.Swarm.Debate;
        _debateStatusText.Text = $"Round {d.CurrentRound}/{d.MaxRounds} · Mode: {d.Mode} · {(d.ConsensusReached ? "Consensus Reached" : (d.IsActive ? "Debating" : "Ready"))}\n{d.Summary}";
        _debateVotesPanel.Children.Clear();
        foreach (SwarmDebateVote vote in d.Votes)
        {
            StackPanel vStack = new() { Spacing = 2 };
            vStack.Children.Add(new TextBlock
            {
                Text = string.Create(CultureInfo.InvariantCulture, $"{vote.RoleName} · Confidence {vote.Confidence * 100:0}%"),
                FontSize = 12,
                FontWeight = FontWeights.SemiBold,
                Foreground = _theme.Brush("SonicAccentBrush")
            });
            vStack.Children.Add(new TextBlock
            {
                Text = vote.Position,
                FontSize = 11.5,
                Foreground = _theme.Brush("SonicTextBrush"),
                TextWrapping = TextWrapping.Wrap
            });
            _debateVotesPanel.Children.Add(UiHelpers.MakeCard(_theme, vStack, elevated: false, padding: 8));
        }
    }

    private static string RoleTone(SubAgentRoleState state) => state switch
    {
        SubAgentRoleState.Working => "accent",
        SubAgentRoleState.Debating => "warning",
        SubAgentRoleState.Completed => "success",
        SubAgentRoleState.Paused => "danger",
        _ => "muted"
    };
}
