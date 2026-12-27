//! View 7: Scheduled Automations (Cron) — create/pause/resume/run-now local cron jobs
//! backed by `sonic_agent::CronScheduler`, next-run countdown, and run history log.

use chrono::Utc;
use rune::{El, ScrollSpec, col, edit_access, row, text, text_input};
use sonic_agent::JobRunStatus;
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};

use crate::state::SonicApp;
use crate::theme_tokens::{ResolvedTheme, badge, button_el, card, divider, section_header};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let now = Utc::now();
    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(section_header(
            t,
            "Scheduled Automations (Cron)",
            Some(
                "Persistent SQLite local cron jobs executing agent prompts & skills autonomously"
                    .to_owned(),
            ),
        ))
        .child(badge(
            t,
            format!("{} jobs configured", s.cron_jobs.len()),
            ToneToken::Accent,
        ));

    // Create new cron job bar
    let create_card = card(t, false)
        .child(
            text("NEW CRON AUTOMATION")
                .font(t.xs_bold())
                .color(t.text_muted),
        )
        .child(
            row()
                .w_full()
                .gap(8.0)
                .child(
                    text_input(&s.new_job_name, t.sm())
                        .key("cron-name-input")
                        .label("Cron job name")
                        .single_line()
                        .w(190.0)
                        .h(30.0)
                        .px(8.0)
                        .radius(t.radius(RadiusToken::Md))
                        .fill(t.code_bg)
                        .border(1.0, t.border)
                        .color(t.text)
                        .placeholder("Job name...", t.text_muted)
                        .on_edit(edit_access(|app: &mut SonicApp| &mut app.new_job_name)),
                )
                .child(
                    text_input(&s.new_job_expr, t.mono_sm())
                        .key("cron-expr-input")
                        .label("Cron schedule expression")
                        .single_line()
                        .w(120.0)
                        .h(30.0)
                        .px(8.0)
                        .radius(t.radius(RadiusToken::Md))
                        .fill(t.code_bg)
                        .border(1.0, t.border)
                        .color(t.text)
                        .placeholder("0 9 * * *", t.text_muted)
                        .on_edit(edit_access(|app: &mut SonicApp| &mut app.new_job_expr)),
                )
                .child(
                    text_input(&s.new_job_prompt, t.sm())
                        .key("cron-prompt-input")
                        .label("Cron job prompt")
                        .single_line()
                        .grow(1.0)
                        .h(30.0)
                        .px(8.0)
                        .radius(t.radius(RadiusToken::Md))
                        .fill(t.code_bg)
                        .border(1.0, t.border)
                        .color(t.text)
                        .placeholder("Prompt to run on schedule...", t.text_muted)
                        .on_edit(edit_access(|app: &mut SonicApp| &mut app.new_job_prompt)),
                )
                .child(button_el(
                    t,
                    "cron-add-btn",
                    "+ Schedule",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.create_cron_job(),
                )),
        );

    let mut jobs_col = col().w_full().gap(8.0);
    for job in &s.cron_jobs {
        let countdown = match job.next_run_at {
            Some(next) if !job.paused => {
                let mins = (next - now).num_minutes().max(0);
                if mins >= 60 {
                    format!("in {}h {}m", mins / 60, mins % 60)
                } else {
                    format!("in {mins}m")
                }
            }
            _ => "Paused".to_owned(),
        };
        let jid_pause = job.id.clone();
        let jid_run = job.id.clone();
        jobs_col = jobs_col.child(
            card(t, true)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            row()
                                .gap(8.0)
                                .center_y()
                                .child(text(job.name.clone()).font(t.body_bold()).color(t.text))
                                .child(badge(t, job.cron_expr.clone(), ToneToken::Accent))
                                .child(badge(
                                    t,
                                    countdown,
                                    if job.paused {
                                        ToneToken::Warning
                                    } else {
                                        ToneToken::Success
                                    },
                                )),
                        )
                        .child(
                            row()
                                .gap(6.0)
                                .child(button_el(
                                    t,
                                    format!("cron-toggle-{}", job.id),
                                    if job.paused { "Resume" } else { "Pause" },
                                    ButtonVariant::Secondary,
                                    false,
                                    move |app: &mut SonicApp| app.toggle_cron_pause(&jid_pause),
                                ))
                                .child(button_el(
                                    t,
                                    format!("cron-run-{}", job.id),
                                    "Run Now",
                                    ButtonVariant::Primary,
                                    false,
                                    move |app: &mut SonicApp| app.run_cron_job_now(&jid_run),
                                )),
                        ),
                )
                .child(
                    text(job.prompt.clone())
                        .font(t.sm())
                        .color(t.text_muted)
                        .wrap(),
                ),
        );
    }

    let mut runs_col = col().w_full().gap(6.0);
    for run in &s.cron_runs {
        let tone = match run.status {
            JobRunStatus::Success => ToneToken::Success,
            JobRunStatus::Failed => ToneToken::Danger,
        };
        runs_col = runs_col.child(
            row()
                .w_full()
                .padding(8.0)
                .gap(8.0)
                .center_y()
                .radius(t.radius(RadiusToken::Sm))
                .fill(t.code_bg)
                .border(1.0, t.border)
                .child(badge(
                    t,
                    if run.status == JobRunStatus::Success {
                        "OK"
                    } else {
                        "FAIL"
                    },
                    tone,
                ))
                .child(
                    text(run.started_at.format("%H:%M:%S UTC").to_string())
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .nowrap(),
                )
                .child(
                    text(run.output.clone())
                        .font(t.sm())
                        .color(t.text)
                        .grow(1.0)
                        .wrap(),
                ),
        );
    }

    col()
        .key("view-automations")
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
                .gap(12.0)
                .child(create_card)
                .child(jobs_col)
                .child(
                    card(t, false)
                        .child(
                            text("EXECUTION HISTORY")
                                .font(t.xs_bold())
                                .color(t.text_muted),
                        )
                        .child(runs_col),
                ),
        )
}
