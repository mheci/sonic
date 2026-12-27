//! View 9: A/B Benchmark Arena (`Sonic` vs `llama-cpp-cuda`) — side-by-side comparison table
//! and visual bar charts loaded from `docs/BENCHMARKS.md` + live `scripts/run-benchmarks.ps1` trigger.

use rune::{El, ScrollSpec, col, el, row, text};
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};

use crate::state::SonicApp;
use crate::theme_tokens::{
    ResolvedTheme, badge, button_el, card, divider, metric_tile, section_header,
};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .gap(10.0)
        .child(
            section_header(
                t,
                "A/B Benchmark Arena — Sonic vs llama-cpp-cuda",
                Some(s.bench_status.clone()),
            )
            .grow(1.0)
            .min_w(0.0),
        )
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(badge(t, "RTX 4060 sm_89", ToneToken::Accent))
                .child(button_el(
                    t,
                    "bench-run-live",
                    if s.bench_running {
                        "Running Suite..."
                    } else {
                        "Run Live A/B Suite"
                    },
                    ButtonVariant::Primary,
                    s.bench_running,
                    |app: &mut SonicApp| app.trigger_live_benchmark(),
                )),
        );

    let summary_row = row()
        .w_full()
        .gap(10.0)
        .child(metric_tile(
            t,
            "MTP K=4 Peak / Mean",
            "141.6",
            Some("tok/s"),
            Some("134.0 mean (+15.5% vs b13723)"),
            ToneToken::Success,
        ))
        .child(metric_tile(
            t,
            "FP8_E4M3 KV (tg128)",
            "59.46",
            Some("tok/s"),
            Some("+22.4% vs q8_0 (70.3 MiB KV)"),
            ToneToken::Accent,
        ))
        .child(metric_tile(
            t,
            "Vision / Audio",
            "7.7x / 22.5x",
            None,
            Some("38.6 ms / 20.1 ms"),
            ToneToken::AccentSecondary,
        ))
        .child(metric_tile(
            t,
            "3-Tier NVMe (0 MiB RAM)",
            "56.08",
            Some("tok/s"),
            Some("2.96 GB/s • 100% greedy match"),
            ToneToken::Warning,
        ));

    // Side-by-side comparison table & visual dual horizontal bar charts
    let mut rows_col = col().w_full().gap(6.0);
    for b in &s.bench_rows {
        let max_v = b.llama_cpp_value.max(b.sonic_value).max(1.0);
        let llama_frac = (b.llama_cpp_value / max_v).clamp(0.05, 1.0) as f32;
        let sonic_frac = (b.sonic_value / max_v).clamp(0.05, 1.0) as f32;
        let gain = b.speedup();
        let baseline_label = if b.category == "3-Tier" {
            "Sonic GPU_ONLY"
        } else {
            "llama-cpp b13723"
        };

        rows_col = rows_col.child(
            col()
                .w_full()
                .padding(8.0)
                .gap(5.0)
                .radius(t.radius(RadiusToken::Md))
                .fill(t.surface_elevated)
                .border(1.0, t.border)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .center_y()
                        .child(
                            row()
                                .gap(8.0)
                                .center_y()
                                .child(badge(t, b.category.clone(), ToneToken::Default))
                                .child(text(b.test_name.clone()).font(t.sm_bold()).color(t.text)),
                        )
                        .child(
                            row()
                                .gap(8.0)
                                .center_y()
                                .child(
                                    text(format!("VRAM {:.0} MiB", b.vram_delta_mib))
                                        .font(t.mono_xs())
                                        .color(t.text_muted),
                                )
                                .child(badge(
                                    t,
                                    format!("{gain:.2}x faster"),
                                    if gain >= 1.15 {
                                        ToneToken::Success
                                    } else {
                                        ToneToken::Accent
                                    },
                                )),
                        ),
                )
                .child(
                    row()
                        .w_full()
                        .gap(10.0)
                        .center_y()
                        .child(
                            text("Sonic CUDA")
                                .font(t.mono_xs())
                                .color(t.accent)
                                .w(108.0)
                                .nowrap(),
                        )
                        .child(
                            row()
                                .grow(1.0)
                                .h(9.0)
                                .radius(5.0)
                                .fill(t.code_bg)
                                .child(el().w_frac(sonic_frac).h_full().radius(5.0).fill(t.accent)),
                        )
                        .child(
                            text(format!("{:.2} {}", b.sonic_value, b.unit))
                                .font(t.mono_xs())
                                .color(t.text)
                                .w(96.0)
                                .nowrap(),
                        ),
                )
                .child(
                    row()
                        .w_full()
                        .gap(10.0)
                        .center_y()
                        .child(
                            text(baseline_label)
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .w(108.0)
                                .nowrap(),
                        )
                        .child(
                            row().grow(1.0).h(9.0).radius(5.0).fill(t.code_bg).child(
                                el().w_frac(llama_frac)
                                    .h_full()
                                    .radius(5.0)
                                    .fill(t.text_muted.alpha(0.65)),
                            ),
                        )
                        .child(
                            text(format!("{:.2} {}", b.llama_cpp_value, b.unit))
                                .font(t.mono_xs())
                                .color(t.text_muted)
                                .w(96.0)
                                .nowrap(),
                        ),
                )
                .child(text(b.note.clone()).font(t.xs()).color(t.text_muted)),
        );
    }

    col()
        .key("view-benchmarks")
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
                .child(summary_row)
                .child(
                    card(t, false)
                        .child(
                            text("VERIFIED HEAD-TO-HEAD WORKLOAD COMPARISON (docs/BENCHMARKS.md)")
                                .font(t.xs_bold())
                                .color(t.text_muted),
                        )
                        .child(rows_col),
                ),
        )
}
