//! View 8: Engine Telemetry & 3-Tier Memory Dashboard — live VRAM / Pinned RAM / NVMe breakdown,
//! tok/s & VRAM sparklines, PureLRU KV page map, CUDA Graph hits, MTP acceptance & speedup,
//! NVMe GB/s, tier & KV dtype live controls, and one-click KV prefix Save/Restore to NVMe.

use rune::{El, ScrollSpec, col, el, row, text};
use sonic_ext::{ButtonVariant, RadiusToken, ToneToken};
use sonic_protocol::{KVCacheDType, MemoryTierMode};

use crate::state::SonicApp;
use crate::theme_tokens::{
    ResolvedTheme, button_el, card, divider, kv_row, metric_tile, progress_bar, section_header,
    sparkline, toggle_el,
};

#[must_use]
pub fn render(s: &SonicApp, t: &ResolvedTheme) -> El {
    let tel = &s.telemetry;
    let vram_gb = tel.vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let vram_tot = (tel.vram_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)).max(0.1);
    let ram_gb = tel.ram_cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    let header = row()
        .w_full()
        .justify_between()
        .center_y()
        .child(section_header(
            t,
            "Engine Telemetry & 3-Tier Memory Dashboard",
            Some(format!("{} • {}", s.active_model_name, s.engine_status)),
        ))
        .child(
            row()
                .gap(6.0)
                .center_y()
                .child(button_el(
                    t,
                    "tel-spawn-server",
                    "Spawn sonic-server",
                    ButtonVariant::Secondary,
                    false,
                    |app: &mut SonicApp| app.trigger_spawn_server(),
                ))
                .child(button_el(
                    t,
                    "tel-load-model",
                    "Load Gemma 4 E4B",
                    ButtonVariant::Primary,
                    false,
                    |app: &mut SonicApp| app.trigger_load_model(),
                ))
                .child(button_el(
                    t,
                    "tel-unload-model",
                    "Unload",
                    ButtonVariant::Ghost,
                    false,
                    |app: &mut SonicApp| app.trigger_unload_model(),
                )),
        );

    // KPI metric strip
    let kpis = row()
        .w_full()
        .gap(10.0)
        .child(metric_tile(
            t,
            "Decode Throughput",
            format!("{:.1}", tel.decode_tok_per_sec),
            Some("tok/s"),
            Some("vs 56.9 llama-cpp"),
            ToneToken::Success,
        ))
        .child(metric_tile(
            t,
            "Prefill Throughput",
            format!("{:.0}", tel.prefill_tok_per_sec),
            Some("tok/s"),
            Some("pp512 sm_89"),
            ToneToken::Accent,
        ))
        .child(metric_tile(
            t,
            "MTP Speculative",
            format!("{:.2}", tel.mtp_speedup),
            Some("x"),
            Some(&format!("{:.1}% accept", tel.mtp_acceptance_rate * 100.0)),
            ToneToken::AccentSecondary,
        ))
        .child(metric_tile(
            t,
            "Direct NVMe",
            format!("{:.2}", tel.nvme_bandwidth_gbps),
            Some("GB/s"),
            Some(&format!("{} reads", tel.nvme_read_ops)),
            ToneToken::Warning,
        ))
        .child(metric_tile(
            t,
            "CUDA Graphs",
            format!("{}", tel.cuda_graph_hits),
            Some("hits"),
            Some(&format!("{}°C • {}% GPU", tel.gpu_temp_c, tel.gpu_util_pct)),
            ToneToken::Default,
        ));

    // Tier mode + KV dtype + mmproj / mtp controls
    let mut tier_btns = row().gap(5.0).flex_wrap();
    for (mode, lbl) in [
        (MemoryTierMode::Auto, "AUTO"),
        (MemoryTierMode::GpuOnly, "GPU_ONLY"),
        (MemoryTierMode::GpuRam, "GPU_RAM"),
        (MemoryTierMode::GpuNvme, "GPU_NVME"),
        (MemoryTierMode::GpuRamNvme, "GPU_RAM_NVME"),
    ] {
        tier_btns = tier_btns.child(button_el(
            t,
            format!("tel-tier-{lbl}"),
            lbl,
            if s.selected_tier == mode {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            },
            false,
            move |app: &mut SonicApp| app.set_tier_mode(mode),
        ));
    }

    let mut kv_btns = row().gap(5.0);
    for (dt, lbl) in [
        (KVCacheDType::F16, "F16"),
        (KVCacheDType::Fp8E4m3, "FP8_E4M3"),
        (KVCacheDType::Q8_0, "Q8_0"),
    ] {
        kv_btns = kv_btns.child(button_el(
            t,
            format!("tel-kv-{lbl}"),
            lbl,
            if s.selected_kv_dtype == dt {
                ButtonVariant::Primary
            } else {
                ButtonVariant::Secondary
            },
            false,
            move |app: &mut SonicApp| app.set_kv_dtype(dt),
        ));
    }

    let controls_card = card(t, false).child(
        row()
            .w_full()
            .justify_between()
            .center_y()
            .flex_wrap()
            .gap(10.0)
            .child(
                col()
                    .gap(5.0)
                    .child(
                        text("3-TIER MEMORY POLICY")
                            .font(t.xs_bold())
                            .color(t.text_muted),
                    )
                    .child(tier_btns),
            )
            .child(
                col()
                    .gap(5.0)
                    .child(text("KV CACHE DTYPE").font(t.xs_bold()).color(t.text_muted))
                    .child(kv_btns),
            )
            .child(
                row()
                    .gap(14.0)
                    .center_y()
                    .child(toggle_el(
                        t,
                        "tel-toggle-mmproj",
                        "mmproj Vision+Audio",
                        s.mmproj_enabled,
                        false,
                        |app: &mut SonicApp| app.toggle_mmproj(),
                    ))
                    .child(toggle_el(
                        t,
                        "tel-toggle-mtp",
                        "MTP Assistant (K=4)",
                        s.mtp_enabled,
                        false,
                        |app: &mut SonicApp| app.toggle_mtp(),
                    )),
            ),
    );

    // 3-Tier Memory Breakdown + PureLRU KV Page Map
    let total_pages = tel.kv_pages_total.max(1) as f32;
    let p_vram = (tel.kv_pages_vram as f32 / total_pages).max(0.02);
    let p_ram = (tel.kv_pages_ram as f32 / total_pages).max(0.02);
    let p_nvme = (tel.kv_pages_nvme as f32 / total_pages).max(0.02);

    let kv_map_bar = row()
        .w_full()
        .h(16.0)
        .gap(2.0)
        .radius(t.radius(RadiusToken::Sm))
        .fill(t.code_bg)
        .border(1.0, t.border)
        .child(el().w_frac(p_vram).h_full().fill(t.accent))
        .child(el().w_frac(p_ram).h_full().fill(t.accent_secondary))
        .child(el().w_frac(p_nvme).h_full().fill(t.warning));

    let tiers_card = card(t, false)
        .grow(1.0)
        .min_w(0.0)
        .child(
            text("3-TIER MEMORY FOOTPRINT & PURELRU KV MAP")
                .font(t.xs_bold())
                .color(t.text_muted),
        )
        .child(progress_bar(
            t,
            Some(&format!("L1 GDDR6 VRAM ({vram_gb:.2} / {vram_tot:.1} GiB)")),
            vram_gb,
            vram_tot,
            ToneToken::Accent,
            true,
        ))
        .child(progress_bar(
            t,
            Some(&format!("L2 Pinned Host RAM ({ram_gb:.2} / 16.0 GiB pool)")),
            ram_gb,
            16.0,
            ToneToken::AccentSecondary,
            true,
        ))
        .child(progress_bar(
            t,
            Some(&format!(
                "L3 DirectStorage NVMe ({:.2} GB/s • {} KV pages)",
                tel.nvme_bandwidth_gbps, tel.kv_pages_nvme
            )),
            tel.nvme_bandwidth_gbps,
            5.0,
            ToneToken::Warning,
            true,
        ))
        .child(divider(t))
        .child(
            row()
                .w_full()
                .justify_between()
                .child(
                    text("PureLRU KV Page Residency")
                        .font(t.xs_bold())
                        .color(t.text),
                )
                .child(
                    text(format!(
                        "VRAM {} • RAM {} • NVMe {} (Total {})",
                        tel.kv_pages_vram, tel.kv_pages_ram, tel.kv_pages_nvme, tel.kv_pages_total
                    ))
                    .font(t.mono_xs())
                    .color(t.text_muted),
                ),
        )
        .child(kv_map_bar)
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    text(s.kv_persist_status.clone())
                        .font(t.mono_xs())
                        .color(t.success)
                        .grow(1.0)
                        .truncate(),
                )
                .child(
                    row()
                        .gap(6.0)
                        .child(button_el(
                            t,
                            "tel-kv-save",
                            "Save KV Prefix -> NVMe",
                            ButtonVariant::Secondary,
                            false,
                            |app: &mut SonicApp| app.trigger_kv_save(),
                        ))
                        .child(button_el(
                            t,
                            "tel-kv-load",
                            "Restore KV <- NVMe",
                            ButtonVariant::Primary,
                            false,
                            |app: &mut SonicApp| app.trigger_kv_load(),
                        )),
                ),
        );

    let spark_card = card(t, false)
        .grow(1.0)
        .min_w(0.0)
        .child(
            text("REAL-TIME SPARKLINES (60 HZ)")
                .font(t.xs_bold())
                .color(t.text_muted),
        )
        .child(sparkline(
            t,
            Some("Decode Throughput (tok/s)"),
            &s.decode_history,
            Some(40.0),
            None,
            ToneToken::Success,
            64.0,
        ))
        .child(sparkline(
            t,
            Some("VRAM Residency (GiB)"),
            &s.vram_history,
            Some(0.0),
            Some(8.0),
            ToneToken::Accent,
            56.0,
        ))
        .child(sparkline(
            t,
            Some("Direct NVMe Streaming (GB/s)"),
            &s.nvme_history,
            Some(0.0),
            Some(5.0),
            ToneToken::Warning,
            48.0,
        ))
        .child(kv_row(
            t,
            "Active Sequences",
            &format!("{}", tel.active_sequences),
            ToneToken::Accent,
        ));

    col()
        .key("view-telemetry")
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
                .child(kpis)
                .child(controls_card)
                .child(
                    row()
                        .w_full()
                        .gap(12.0)
                        .items_start()
                        .child(tiers_card)
                        .child(spark_card),
                ),
        )
}
