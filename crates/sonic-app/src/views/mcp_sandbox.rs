//! View 6: MCP Servers & OS Sandbox/Rules — stdio + Streamable HTTP/SSE server cards,
//! discovered tools/resources/prompts, rolling JSON-RPC log, per-tool approval policies,
//! plus Win11/Linux `sonic-sandbox` rule set editor (`presets/rules/default.toml`).

use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};
use sonic_agent::{McpServerHealth, McpToolApprovalPolicy, McpTransportConfig};
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};
use sonic_sandbox::ApprovalMode;

use crate::state::SonicApp;
use crate::theme_tokens::{
    ResolvedTheme, badge, button_el, card, code_block, divider, kv_row, section_header,
};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(section_header(
            t,
            "MCP Servers & OS Sandbox Rules",
            Some("Live stdio / Streamable HTTP+SSE MCP clients + Win11 Job Object & Linux cgroup guardrails".to_owned()),
        ))
        .child(badge(t, "presets/rules/default.toml", ToneToken::Warning));

    // Left column: MCP Servers
    let mut mcp_col = col().w_full().gap(10.0);
    for (idx, srv) in s.mcp_servers.iter().enumerate() {
        let healthy = matches!(srv.health, McpServerHealth::Healthy);
        let transport_label = match &srv.config.transport {
            McpTransportConfig::Stdio { command, .. } => format!("stdio: {command}"),
            McpTransportConfig::StreamableHttp { url, .. } => format!("Streamable HTTP/SSE: {url}"),
        };

        let mut tools_list = col().w_full().gap(5.0);
        for (t_idx, (t_name, t_desc, policy)) in srv.tools.iter().enumerate() {
            let (p_str, p_tone) = match policy {
                McpToolApprovalPolicy::AlwaysAllow => ("ALWAYS ALLOW", ToneToken::Success),
                McpToolApprovalPolicy::Ask => ("ASK", ToneToken::Warning),
                McpToolApprovalPolicy::Deny => ("DENY", ToneToken::Danger),
                McpToolApprovalPolicy::Inherit => ("INHERIT", ToneToken::Muted),
            };
            tools_list = tools_list.child(
                row()
                    .w_full()
                    .px(8.0)
                    .py(5.0)
                    .justify_between()
                    .center_y()
                    .radius(t.radius(RadiusToken::Sm))
                    .fill(t.code_bg)
                    .border(1.0, t.border)
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .child(text(t_name.clone()).font(t.mono_xs()).color(t.text))
                            .child(
                                text(t_desc.clone())
                                    .font(t.xs())
                                    .color(t.text_muted)
                                    .truncate(),
                            ),
                    )
                    .child(button_el(
                        t,
                        format!("mcp-pol-{idx}-{t_idx}"),
                        p_str,
                        ButtonVariant::Ghost,
                        false,
                        move |app: &mut SonicApp| app.cycle_mcp_tool_policy(idx, t_idx),
                    ))
                    .child(badge(t, p_str, p_tone)),
            );
        }

        let log_text = srv.jsonrpc_logs.join("\n");
        mcp_col = mcp_col.child(
            card(t, true)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            col()
                                .gap(2.0)
                                .child(
                                    text(srv.config.name.clone())
                                        .font(t.body_bold())
                                        .color(t.text),
                                )
                                .child(text(transport_label).font(t.mono_xs()).color(t.text_muted)),
                        )
                        .child(
                            row()
                                .gap(6.0)
                                .center_y()
                                .child(badge(
                                    t,
                                    if healthy { "CONNECTED" } else { "DISCONNECTED" },
                                    if healthy {
                                        ToneToken::Success
                                    } else {
                                        ToneToken::Danger
                                    },
                                ))
                                .child(button_el(
                                    t,
                                    format!("mcp-conn-{idx}"),
                                    if healthy { "Disconnect" } else { "Connect" },
                                    ButtonVariant::Secondary,
                                    false,
                                    move |app: &mut SonicApp| app.toggle_mcp_connection(idx),
                                )),
                        ),
                )
                .child(
                    row()
                        .gap(6.0)
                        .flex_wrap()
                        .child(badge(
                            t,
                            format!("{} tools", srv.tools.len()),
                            ToneToken::Accent,
                        ))
                        .child(badge(
                            t,
                            format!("{} resources", srv.resources.len()),
                            ToneToken::AccentSecondary,
                        ))
                        .child(badge(
                            t,
                            format!("{} prompts", srv.prompts.len()),
                            ToneToken::Default,
                        )),
                )
                .child(tools_list)
                .child(
                    text("ROLLING JSON-RPC LOG")
                        .font(t.xs_bold())
                        .color(t.text_muted),
                )
                .child(code_block(t, &log_text, Some("jsonrpc"), false)),
        );
    }

    // Right column: OS Sandbox & RuleSet Editor
    let rs = &s.sandbox_ruleset;
    let mut mode_row = row().w_full().gap(6.0);
    for (mode, label) in [
        (ApprovalMode::Ask, "Ask"),
        (ApprovalMode::AutoSafe, "AutoSafe"),
        (ApprovalMode::FullAuto, "FullAuto"),
    ] {
        mode_row = mode_row.child(button_el(
            t,
            format!("sb-mode-{label}"),
            label,
            if s.approval_mode == mode {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            },
            false,
            move |app: &mut SonicApp| app.approval_mode = mode,
        ));
    }

    let mut path_deny_chips = row().w_full().gap(5.0).flex_wrap();
    for g in &rs.path_deny {
        path_deny_chips = path_deny_chips.child(badge(t, g.clone(), ToneToken::Danger));
    }

    let mut cmd_deny_chips = row().w_full().gap(5.0).flex_wrap();
    for c in &rs.command_deny {
        cmd_deny_chips = cmd_deny_chips.child(badge(t, c.clone(), ToneToken::Warning));
    }

    let sandbox_card = card(t, false)
        .child(
            text("SONIC-SANDBOX POLICY")
                .font(t.xs_bold())
                .color(t.text_muted),
        )
        .child(
            text(rs.description.clone())
                .font(t.sm())
                .color(t.text_muted)
                .wrap(),
        )
        .child(mode_row)
        .child(divider(t))
        .child(kv_row(
            t,
            "Max Memory Limit",
            &format!("{} MiB", rs.limits.max_memory_bytes / (1024 * 1024)),
            ToneToken::Accent,
        ))
        .child(kv_row(
            t,
            "Command Timeout",
            &format!("{} s", rs.limits.max_execution_ms / 1000),
            ToneToken::Accent,
        ))
        .child(kv_row(
            t,
            "Max Output Cap",
            &format!("{} KiB", rs.limits.max_output_bytes / 1024),
            ToneToken::Default,
        ))
        .child(kv_row(
            t,
            "Network Isolation",
            &format!("{:?}", rs.network),
            ToneToken::Success,
        ))
        .child(divider(t))
        .child(
            text("PATH DENY GLOBS")
                .font(t.xs_bold())
                .color(t.text_muted),
        )
        .child(path_deny_chips)
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(
                    text_input(&s.rule_path_deny_edit, t.xs())
                        .key("sb-path-deny-input")
                        .label("Sandbox path deny glob")
                        .single_line()
                        .grow(1.0)
                        .h(28.0)
                        .px(8.0)
                        .radius(t.radius(RadiusToken::Sm))
                        .fill(t.code_bg)
                        .border(1.0, t.border)
                        .color(t.text)
                        .on_edit(edit_access(|app: &mut SonicApp| {
                            &mut app.rule_path_deny_edit
                        })),
                )
                .child(button_el(
                    t,
                    "sb-add-path-deny",
                    "+ Deny Glob",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.add_sandbox_path_deny(),
                )),
        )
        .child(
            text("COMMAND DENY POLICY")
                .font(t.xs_bold())
                .color(t.text_muted),
        )
        .child(cmd_deny_chips)
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(
                    text_input(&s.rule_cmd_deny_edit, t.xs())
                        .key("sb-cmd-deny-input")
                        .label("Sandbox command deny pattern")
                        .single_line()
                        .grow(1.0)
                        .h(28.0)
                        .px(8.0)
                        .radius(t.radius(RadiusToken::Sm))
                        .fill(t.code_bg)
                        .border(1.0, t.border)
                        .color(t.text)
                        .on_edit(edit_access(|app: &mut SonicApp| {
                            &mut app.rule_cmd_deny_edit
                        })),
                )
                .child(button_el(
                    t,
                    "sb-add-cmd-deny",
                    "+ Deny Cmd",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.add_sandbox_cmd_deny(),
                )),
        );

    let grid = row()
        .w_full()
        .gap(12.0)
        .items_start()
        .child(col().grow(1.0).min_w(0.0).child(mcp_col))
        .child(col().w(360.0).child(sandbox_card));

    col()
        .key("view-mcp-sandbox")
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(16.0)
        .gap(12.0)
        .child(header)
        .child(divider(t))
        .child(
            col()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .child(grid),
        )
}
