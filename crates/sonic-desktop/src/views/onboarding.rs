//! First-Run Onboarding & Model Setup Modal:
//! - Tab 1 ("Download a model"): browse & search all 4 supported platforms
//!   (Hugging Face, OpenFace, PirateFace, HuggingBay), inspect auto-detected Vision/MTP/LoRA
//!   companion files, and run resumable multi-connection downloads with live progress.
//! - Tab 2 ("Use a local model"): pick an existing `.gguf`/`.safetensors` file or folder via
//!   native OS dialogs (or paste a path) with smart auto-detection for Vision (`mmproj`),
//!   MTP fast-decode draft weights, and LoRA adapters.

use rune::{
    Color, Cursor, El, FileDialogOptions, ScrollSpec, Tx, col, edit_access, el, row, text,
    text_input,
};
use sonic_agentd::{
    CatalogSource, CompanionKind, DetectedLocalModel, DetectedModule, DownloadStatus,
    DownloadTaskInfo, VramFitTier, format_bytes_human,
};

use crate::state::{OnboardingTab, SonicLinuxApp};
use crate::theme::{
    SonicTokens, Tone, apply_floating_elevation, hairline_h, icons, micro_badge, pill_button,
    progress_meter, svg_icon,
};

const REMOTE_PLATFORMS: [(CatalogSource, &str); 4] = [
    (CatalogSource::HuggingFace, "Hugging Face"),
    (CatalogSource::OpenFace, "OpenFace"),
    (CatalogSource::PirateFace, "PirateFace"),
    (CatalogSource::HuggingBay, "HuggingBay"),
];

fn plain_fit_badge(tier: VramFitTier) -> (&'static str, Tone) {
    match tier {
        VramFitTier::FitsGpuOnly => ("Fits all on GPU", Tone::Success),
        VramFitTier::FitsGpuRam => ("Share GPU + RAM", Tone::Info),
        VramFitTier::NeedsGpuNvme => ("Large (GPU + Disk)", Tone::Warning),
        VramFitTier::ExceedsTier => ("Too large for GPU", Tone::Danger),
    }
}

#[must_use]
pub fn render_onboarding_modal(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let vram_gb = s.hardware.vram_bytes as f64 / 1_073_741_824.0;
    let hw_label = if s.hardware.gpu_name.contains("GB") {
        s.hardware.gpu_name.clone()
    } else {
        format!("{} · {:.0} GB VRAM", s.hardware.gpu_name, vram_gb)
    };
    let has_models = !s.config.local_models.is_empty();

    let header = row()
        .key("onboarding-header")
        .w_full()
        .px(22.0)
        .py(18.0)
        .justify_between()
        .center_y()
        .gap(12.0)
        .child(
            row()
                .gap(12.0)
                .center_y()
                .grow(1.0)
                .min_w(0.0)
                .child(
                    row()
                        .size(36.0, 36.0)
                        .radius(10.0)
                        .continuous_corners()
                        .fill(if t.is_dark {
                            t.deep_blue
                        } else {
                            t.accent.alpha(0.12)
                        })
                        .border(1.0, t.accent.alpha(0.35))
                        .center()
                        .child(svg_icon(&icons::SONIC_MARK_ICON, 20.0, t.accent)),
                )
                .child(
                    col()
                        .gap(2.0)
                        .grow(1.0)
                        .min_w(0.0)
                        .child(
                            text("Set up your local AI model")
                                .font(t.text_heading())
                                .color(t.text),
                        )
                        .child(
                            text("100% private on your computer. Download from supported platforms or point Sonic at a model you already have.")
                                .font(t.text_xs())
                                .color(t.text_muted)
                                .wrap(),
                        ),
                ),
        )
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(micro_badge(t, hw_label, Tone::Neutral))
                .child(pill_button(
                    t,
                    "onboarding-skip-btn",
                    if has_models { "Close" } else { "Skip for now" },
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.skip_onboarding(),
                )),
        );

    let tab_bar = row()
        .key("onboarding-tab-bar")
        .w_full()
        .px(22.0)
        .py(10.0)
        .gap(8.0)
        .center_y()
        .child(onboarding_tab_btn(
            t,
            "onboarding-tab-download",
            OnboardingTab::Download,
            "Download a model",
            "Hugging Face, OpenFace, PirateFace, HuggingBay",
            &icons::DOWNLOAD,
            s.onboarding.tab == OnboardingTab::Download,
        ))
        .child(onboarding_tab_btn(
            t,
            "onboarding-tab-local",
            OnboardingTab::LocalPath,
            "Use a local model",
            "Pick a file or folder · auto-detects Vision, MTP & LoRA",
            &icons::FOLDER,
            s.onboarding.tab == OnboardingTab::LocalPath,
        ));

    let body = match s.onboarding.tab {
        OnboardingTab::Download => render_download_tab(s, t),
        OnboardingTab::LocalPath => render_local_tab(s, t),
    };

    let dialog = apply_floating_elevation(
        t,
        col()
            .key("onboarding-modal")
            .w(840.0)
            .h(720.0)
            .radius(14.0)
            .continuous_corners()
            .fill(t.panel)
            .border(1.0, t.border_strong)
            .clip_rounded(14.0)
            .on_press(|_app: &mut SonicLinuxApp| {})
            .child(header)
            .child(hairline_h(t).key("onboarding-div-1"))
            .child(tab_bar)
            .child(hairline_h(t).key("onboarding-div-2"))
            .child(body),
    );

    col()
        .key("onboarding-modal-scrim")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .fill(t.scrim)
        .center()
        .on_press(|app: &mut SonicLinuxApp| {
            if !app.config.local_models.is_empty() {
                app.onboarding.open = false;
            }
        })
        .child(dialog)
}

fn onboarding_tab_btn(
    t: &SonicTokens,
    key: &'static str,
    tab: OnboardingTab,
    title: &'static str,
    subtitle: &'static str,
    ic: &'static rune::Icon,
    active: bool,
) -> El {
    row()
        .key(key)
        .role("button")
        .label(title)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .grow(1.0)
        .min_w(0.0)
        .px(14.0)
        .py(10.0)
        .gap(10.0)
        .radius(10.0)
        .continuous_corners()
        .fill(if active {
            t.surface_active
        } else {
            t.panel_subtle
        })
        .border(
            if active { 1.25 } else { t.hairline_width },
            if active { t.accent } else { t.border_subtle },
        )
        .hover(t.hover)
        .center_y()
        .on_press(move |app: &mut SonicLinuxApp| app.open_onboarding(tab))
        .child(svg_icon(
            ic,
            16.0,
            if active { t.accent } else { t.text_muted },
        ))
        .child(
            col()
                .gap(1.0)
                .grow(1.0)
                .min_w(0.0)
                .child(text(title).font(t.text_sm_bold()).color(t.text).truncate())
                .child(
                    text(subtitle)
                        .font(t.text_2xs())
                        .color(t.text_faint)
                        .truncate(),
                ),
        )
}

fn render_download_tab(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let ob = &s.onboarding;

    let mut platform_row = row()
        .key("ob-dl-platform-row")
        .w_full()
        .gap(6.0)
        .center_y()
        .flex_wrap();
    for (src, label) in REMOTE_PLATFORMS {
        let active = ob.platform == src;
        platform_row = platform_row.child(pill_button(
            t,
            format!("onboarding-platform-{}", src.as_str()),
            label,
            active,
            false,
            move |app: &mut SonicLinuxApp| app.set_onboarding_platform(src),
        ));
    }

    let search_bar = row()
        .key("ob-dl-search-bar")
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .child(svg_icon(&icons::MAGNIFYING_GLASS, 14.0, t.text_muted))
        .child(
            text_input(&ob.search_input, t.text_sm())
                .key("onboarding-search-input")
                .label("Search downloadable models")
                .grow(1.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(
                    "Search models (e.g. gemma 4, qwen3 coder, llama 3.3, deepseek)...",
                    t.text_faint,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.onboarding.search_input
                }))
                .on_submit(|app: &mut SonicLinuxApp, _tx| app.trigger_catalog_search(None)),
        )
        .child(pill_button(
            t,
            "onboarding-search-btn",
            if ob.searching {
                "Searching..."
            } else {
                "Search"
            },
            false,
            true,
            |app: &mut SonicLinuxApp| app.trigger_catalog_search(None),
        ));

    let quick_chips = row()
        .key("ob-dl-quick-chips")
        .w_full()
        .gap(6.0)
        .center_y()
        .flex_wrap()
        .child(
            text("Popular:")
                .key("ob-dl-popular-lbl")
                .font(t.text_xs())
                .color(t.text_faint)
                .nowrap(),
        )
        .child(quick_search_chip(t, "Gemma 4", "gemma-4 gguf"))
        .child(quick_search_chip(t, "Qwen3 Coder", "qwen3 coder gguf"))
        .child(quick_search_chip(t, "Llama 3.3", "llama 3.3 gguf"))
        .child(quick_search_chip(t, "DeepSeek R1", "deepseek r1 gguf"));

    let mut content = col()
        .key("ob-download-tab-body")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .px(22.0)
        .py(16.0)
        .gap(12.0)
        .child(platform_row)
        .child(search_bar)
        .child(quick_chips);

    if let Some(ref dl) = ob.active_download {
        content = content.child(render_download_progress_card(t, dl));
    }

    if let Some(ref err) = ob.search_error {
        content = content.child(
            row()
                .key("ob-search-error")
                .w_full()
                .px(12.0)
                .py(8.0)
                .gap(8.0)
                .radius(8.0)
                .fill(t.danger_subtle)
                .border(1.0, t.danger.alpha(0.35))
                .center_y()
                .child(svg_icon(&icons::WARNING, 14.0, t.danger))
                .child(
                    text(err.clone())
                        .font(t.text_xs())
                        .color(t.text)
                        .grow(1.0)
                        .wrap(),
                ),
        );
    }

    let list_body = if let Some((src, ref repo)) = ob.selected_repo {
        render_repo_files_panel(s, t, src, repo)
    } else if ob.searching {
        col()
            .key("ob-searching-state")
            .w_full()
            .py(32.0)
            .center()
            .child(
                text(format!(
                    "Searching {}...",
                    platform_display_name(ob.platform)
                ))
                .font(t.text_sm())
                .color(t.text_muted),
            )
    } else if ob.search_results.is_empty() {
        col()
            .key("ob-empty-state")
            .w_full()
            .py(28.0)
            .gap(6.0)
            .center()
            .child(
                text(format!(
                    "Search {} to browse downloadable GGUF & Safetensors models",
                    platform_display_name(ob.platform)
                ))
                .font(t.text_sm())
                .color(t.text_muted),
            )
            .child(
                text("Tip: Click a popular chip above or type any model name and press Enter.")
                    .font(t.text_xs())
                    .color(t.text_faint),
            )
    } else {
        let mut list = col()
            .key("ob-results-list")
            .w_full()
            .radius(10.0)
            .continuous_corners()
            .fill(t.panel_subtle)
            .border(t.hairline_width, t.border_subtle);

        for (idx, model) in ob.search_results.iter().enumerate() {
            let is_last = idx + 1 == ob.search_results.len();
            let (fit_label, fit_tone) = plain_fit_badge(model.fit.tier);
            let meta = if model.seeder_count.is_some() {
                format!(
                    "{} · {} seeders",
                    model.owner,
                    model.seeder_count.unwrap_or(0)
                )
            } else if model.downloads > 0 {
                format!("{} · {} downloads", model.owner, model.downloads)
            } else {
                model.owner.clone()
            };
            let fmt_badge = if model.formats.is_empty() {
                "MODEL".to_owned()
            } else {
                model.formats.join(" / ").to_uppercase()
            };

            list = list.child(
                row()
                    .key(format!("ob-result-{idx}"))
                    .w_full()
                    .px(14.0)
                    .py(10.0)
                    .gap(10.0)
                    .justify_between()
                    .center_y()
                    .border_sides(
                        [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                        t.border_subtle,
                    )
                    .child(
                        col()
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(2.0)
                            .child(
                                row()
                                    .gap(6.0)
                                    .center_y()
                                    .child(
                                        text(model.repo.clone())
                                            .font(t.text_sm_bold())
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(micro_badge(t, fmt_badge, Tone::Neutral)),
                            )
                            .child(text(meta).font(t.text_xs()).color(t.text_faint).truncate()),
                    )
                    .child(
                        row()
                            .gap(8.0)
                            .center_y()
                            .child(if model.size_bytes > 0 {
                                micro_badge(t, fit_label, fit_tone)
                                    .key(format!("ob-result-fit-{idx}"))
                            } else {
                                el().key(format!("ob-result-fit-empty-{idx}"))
                            })
                            .child(pill_button(
                                t,
                                format!("ob-pick-repo-{idx}"),
                                "Choose files",
                                false,
                                false,
                                move |app: &mut SonicLinuxApp| app.select_catalog_model(idx),
                            )),
                    ),
            );
        }
        list
    };

    content.child(
        col()
            .key("ob-dl-results-scroll")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .scroll(ScrollSpec::default())
            .child(list_body),
    )
}

fn render_repo_files_panel(
    s: &SonicLinuxApp,
    t: &SonicTokens,
    source: CatalogSource,
    repo: &str,
) -> El {
    let ob = &s.onboarding;

    let top_bar = row()
        .key("ob-repo-files-top-bar")
        .w_full()
        .justify_between()
        .center_y()
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(pill_button(
                    t,
                    "ob-files-back",
                    "Back to results",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| {
                        app.onboarding.selected_repo = None;
                        app.onboarding.repo_files.clear();
                        app.onboarding.repo_companions.clear();
                    },
                ))
                .child(text(repo.to_owned()).font(t.text_sm_bold()).color(t.text))
                .child(micro_badge(t, platform_display_name(source), Tone::Accent)),
        );

    let mut out = col()
        .key("ob-repo-files-panel")
        .w_full()
        .gap(10.0)
        .child(top_bar);

    if ob.loading_files {
        return out.child(
            col()
                .key("ob-files-loading")
                .w_full()
                .py(28.0)
                .center()
                .child(
                    text("Fetching model files and checking for Vision, MTP & LoRA modules...")
                        .font(t.text_sm())
                        .color(t.text_muted),
                ),
        );
    }

    let vision_count = ob
        .repo_companions
        .iter()
        .filter(|c| c.role == "mmproj")
        .count();
    let mtp_count = ob
        .repo_companions
        .iter()
        .filter(|c| c.role == "mtp")
        .count();
    let lora_count = ob
        .repo_companions
        .iter()
        .filter(|c| c.role == "lora")
        .count();

    if vision_count + mtp_count + lora_count > 0 {
        let mut comp_row = row()
            .key("ob-remote-comp-row")
            .w_full()
            .gap(6.0)
            .center_y()
            .flex_wrap()
            .child(
                text("Auto-detected add-ons:")
                    .key("ob-comp-addons-lbl")
                    .font(t.text_xs_bold())
                    .color(t.text_muted),
            );
        if vision_count > 0 {
            comp_row = comp_row.child(pill_button(
                t,
                "ob-toggle-remote-vision",
                format!(
                    "Vision ({vision_count}) · {}",
                    if ob.include_remote_vision {
                        "Included"
                    } else {
                        "Skip"
                    }
                ),
                ob.include_remote_vision,
                false,
                |app: &mut SonicLinuxApp| {
                    app.onboarding.include_remote_vision = !app.onboarding.include_remote_vision;
                },
            ));
        }
        if mtp_count > 0 {
            comp_row = comp_row.child(pill_button(
                t,
                "ob-toggle-remote-mtp",
                format!(
                    "MTP Fast Decode ({mtp_count}) · {}",
                    if ob.include_remote_mtp {
                        "Included"
                    } else {
                        "Skip"
                    }
                ),
                ob.include_remote_mtp,
                false,
                |app: &mut SonicLinuxApp| {
                    app.onboarding.include_remote_mtp = !app.onboarding.include_remote_mtp;
                },
            ));
        }
        if lora_count > 0 {
            comp_row = comp_row.child(pill_button(
                t,
                "ob-toggle-remote-lora",
                format!(
                    "LoRA ({lora_count}) · {}",
                    if ob.include_remote_lora {
                        "Included"
                    } else {
                        "Skip"
                    }
                ),
                ob.include_remote_lora,
                false,
                |app: &mut SonicLinuxApp| {
                    app.onboarding.include_remote_lora = !app.onboarding.include_remote_lora;
                },
            ));
        }
        out = out.child(
            row()
                .key("ob-remote-companions-bar")
                .w_full()
                .px(12.0)
                .py(9.0)
                .radius(9.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.accent.alpha(0.3))
                .child(comp_row),
        );
    }

    let weights: Vec<(usize, &sonic_agentd::CatalogFile)> = ob
        .repo_files
        .iter()
        .enumerate()
        .filter(|(_, f)| f.role == "weight")
        .collect();

    if weights.is_empty() {
        return out.child(
            col()
                .key("ob-files-empty")
                .w_full()
                .py(24.0)
                .center()
                .child(
                text(
                    "No downloadable .gguf or .safetensors weight files were listed for this repo.",
                )
                .font(t.text_xs())
                .color(t.text_muted),
            ),
        );
    }

    let mut file_list = col()
        .key("ob-files-list")
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle);

    for (row_idx, (orig_idx, file)) in weights.iter().enumerate() {
        let is_last = row_idx + 1 == weights.len();
        let (fit_label, fit_tone) = plain_fit_badge(file.fit.tier);
        let quant = file.quant.as_deref().unwrap_or(file.format.as_str());
        let size_str = if file.size_bytes > 0 {
            format_bytes_human(file.size_bytes)
        } else {
            "size unknown".to_owned()
        };
        let dl_idx = *orig_idx;

        file_list = file_list.child(
            row()
                .key(format!("ob-file-{dl_idx}"))
                .w_full()
                .px(14.0)
                .py(10.0)
                .gap(10.0)
                .justify_between()
                .center_y()
                .border_sides(
                    [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
                    t.border_subtle,
                )
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(2.0)
                        .child(
                            text(file.filename.clone())
                                .font(t.mono_xs_bold())
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(format!("{quant} · {size_str}"))
                                .font(t.text_xs())
                                .color(t.text_faint),
                        ),
                )
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(micro_badge(t, fit_label, fit_tone))
                        .child(pill_button(
                            t,
                            format!("ob-dl-file-{dl_idx}"),
                            "Download",
                            false,
                            true,
                            move |app: &mut SonicLinuxApp| app.start_remote_file_download(dl_idx),
                        )),
                ),
        );
    }

    out.child(file_list)
}

fn render_download_progress_card(t: &SonicTokens, dl: &DownloadTaskInfo) -> El {
    let fname = dl
        .dest_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("model")
        .to_owned();
    let ratio = (dl.progress_pct / 100.0).clamp(0.0, 1.0);
    let bytes_str = match dl.total_bytes {
        Some(total) if total > 0 => format!(
            "{} / {}",
            format_bytes_human(dl.bytes_downloaded),
            format_bytes_human(total)
        ),
        _ => format_bytes_human(dl.bytes_downloaded),
    };
    let status_label = match dl.status {
        DownloadStatus::Queued => "Starting download...",
        DownloadStatus::Downloading => "Downloading",
        DownloadStatus::Verifying => "Verifying SHA-256...",
        DownloadStatus::Completed => "Download complete",
        DownloadStatus::Paused => "Paused",
        DownloadStatus::Failed => "Download failed",
        DownloadStatus::Cancelled => "Cancelled",
    };
    let tone = match dl.status {
        DownloadStatus::Completed => Tone::Success,
        DownloadStatus::Failed => Tone::Danger,
        _ => Tone::Accent,
    };

    row()
        .key("ob-download-progress")
        .w_full()
        .px(14.0)
        .py(10.0)
        .gap(12.0)
        .radius(10.0)
        .fill(t.panel_subtle)
        .border(1.0, t.accent.alpha(0.4))
        .justify_between()
        .center_y()
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(3.0)
                .child(
                    row()
                        .gap(8.0)
                        .center_y()
                        .child(text(fname).font(t.mono_xs_bold()).color(t.text).truncate())
                        .child(micro_badge(t, status_label, tone)),
                )
                .child(
                    text(format!("{bytes_str} · {:.1} MB/s", dl.speed_mbps))
                        .font(t.text_xs())
                        .color(t.text_faint),
                ),
        )
        .child(
            row()
                .gap(8.0)
                .center_y()
                .child(progress_meter(t, ratio, tone))
                .child(
                    if matches!(
                        dl.status,
                        DownloadStatus::Queued
                            | DownloadStatus::Downloading
                            | DownloadStatus::Paused
                    ) {
                        pill_button(
                            t,
                            "ob-dl-cancel",
                            "Cancel",
                            false,
                            false,
                            |app: &mut SonicLinuxApp| app.cancel_active_download(),
                        )
                    } else {
                        el().key("ob-dl-cancel-empty")
                    },
                ),
        )
}

fn render_local_tab(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let ob = &s.onboarding;

    let path_bar = row()
        .key("ob-local-path-bar")
        .w_full()
        .px(12.0)
        .py(8.0)
        .gap(8.0)
        .radius(10.0)
        .continuous_corners()
        .fill(t.composer_bg)
        .border(t.hairline_width, t.border_strong)
        .center_y()
        .child(svg_icon(&icons::FOLDER, 14.0, t.accent))
        .child(
            text_input(&ob.local_path_input, t.mono_sm())
                .key("onboarding-local-path-input")
                .label("Local model file or folder path")
                .grow(1.0)
                .fill(Color::TRANSPARENT)
                .color(t.text)
                .placeholder(
                    "Paste path to a .sonic / .gguf / .safetensors file or model folder...",
                    t.text_faint,
                )
                .on_edit(edit_access(|app: &mut SonicLinuxApp| {
                    &mut app.onboarding.local_path_input
                }))
                .on_submit(|app: &mut SonicLinuxApp, _tx| app.inspect_local_path_from_input()),
        )
        .child(pill_button(
            t,
            "onboarding-local-scan-btn",
            "Scan",
            false,
            false,
            |app: &mut SonicLinuxApp| app.inspect_local_path_from_input(),
        ));

    let picker_row = row()
        .key("ob-local-picker-row")
        .w_full()
        .gap(8.0)
        .center_y()
        .child(
            row()
                .key("onboarding-pick-file")
                .role("button")
                .label("Pick model file")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(12.0)
                .py(7.0)
                .gap(6.0)
                .radius(8.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Choose Local Model File".into(),
                        ..Default::default()
                    }
                    .filter("AI Models", &["sonic", "gguf", "safetensors"]);
                    tx.open_file(opts, |app: &mut SonicLinuxApp, res, _| match res {
                        Ok(Some(path)) => app.inspect_local_path(&path),
                        Ok(None) => {}
                        Err(err) => {
                            app.onboarding.local_scan_error =
                                Some(format!("Could not open file picker: {err}"));
                        }
                    });
                })
                .child(svg_icon(&icons::CUBE, 13.5, t.accent))
                .child(
                    text("Browse model file...")
                        .font(t.text_xs_bold())
                        .color(t.text),
                ),
        )
        .child(
            row()
                .key("onboarding-pick-folder")
                .role("button")
                .label("Pick model folder")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(12.0)
                .py(7.0)
                .gap(6.0)
                .radius(8.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(|_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: "Choose Local Model Folder".into(),
                        ..Default::default()
                    };
                    tx.open_folder(opts, |app: &mut SonicLinuxApp, res, _| match res {
                        Ok(Some(path)) => app.inspect_local_path(&path),
                        Ok(None) => {}
                        Err(err) => {
                            app.onboarding.local_scan_error =
                                Some(format!("Could not open folder picker: {err}"));
                        }
                    });
                })
                .child(svg_icon(&icons::FOLDER_ADD_LEFT, 13.5, t.accent))
                .child(
                    text("Browse model folder...")
                        .font(t.text_xs_bold())
                        .color(t.text),
                ),
        )
        .child(
            text("Sonic automatically scans sibling files & subfolders for Vision (mmproj), MTP, and LoRA modules.")
                .font(t.text_xs())
                .color(t.text_faint)
                .grow(1.0)
                .wrap(),
        );

    let mut content = col()
        .key("ob-local-tab-body")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .px(22.0)
        .py(16.0)
        .gap(12.0)
        .child(path_bar)
        .child(picker_row);

    if let Some(ref err) = ob.local_scan_error {
        content = content.child(
            row()
                .key("ob-local-scan-error")
                .w_full()
                .px(12.0)
                .py(8.0)
                .gap(8.0)
                .radius(8.0)
                .fill(t.danger_subtle)
                .border(1.0, t.danger.alpha(0.35))
                .center_y()
                .child(svg_icon(&icons::WARNING, 14.0, t.danger))
                .child(text(err.clone()).font(t.text_xs()).color(t.text).wrap()),
        );
    }

    if let Some(ref det) = ob.detected_local {
        let footer = row()
            .key("ob-local-footer")
            .w_full()
            .pt(10.0)
            .border_sides([t.hairline_width, 0.0, 0.0, 0.0], t.border_subtle)
            .justify_between()
            .center_y()
            .child(
                text("Saved to ~/.sonic/config.toml · your files stay right where they are")
                    .font(t.text_xs())
                    .color(t.text_faint),
            )
            .child(pill_button(
                t,
                "onboarding-confirm-local",
                "Load model & start",
                false,
                true,
                |app: &mut SonicLinuxApp| app.confirm_detected_local_model(),
            ));

        content = content
            .child(
                col()
                    .key("ob-local-detected-scroll")
                    .w_full()
                    .grow(1.0)
                    .min_h(0.0)
                    .scroll(ScrollSpec::default())
                    .child(render_detected_local_card(t, det)),
            )
            .child(footer);
    } else {
        content = content.child(
            col()
                .key("ob-local-empty-state")
                .w_full()
                .grow(1.0)
                .py(34.0)
                .gap(8.0)
                .center()
                .radius(10.0)
                .fill(t.panel_subtle)
                .border(t.hairline_width, t.border_subtle)
                .child(svg_icon(&icons::MODELS, 24.0, t.text_faint))
                .child(
                    text("Point Sonic at any downloaded GGUF or Safetensors model")
                        .font(t.text_sm_bold())
                        .color(t.text),
                )
                .child(
                    text("Works with Ollama, LM Studio, Hugging Face cache, or custom model folders. Vision projectors, MTP heads, and LoRA adapters are matched automatically.")
                        .font(t.text_xs())
                        .color(t.text_faint)
                        .max_w(520.0)
                        .wrap(),
                ),
        );
    }

    content
}

fn render_detected_local_card(t: &SonicTokens, det: &DetectedLocalModel) -> El {
    let (fit_label, fit_tone) = plain_fit_badge(det.fit.tier);
    let quant = det.quant.as_deref().unwrap_or(det.format.as_str());

    let mut card = col()
        .key("onboarding-detected-card")
        .w_full()
        .gap(12.0)
        .child(
            row()
                .key("ob-detected-summary")
                .w_full()
                .px(14.0)
                .py(12.0)
                .radius(10.0)
                .continuous_corners()
                .fill(t.panel_subtle)
                .border(1.0, t.accent.alpha(0.4))
                .justify_between()
                .center_y()
                .gap(10.0)
                .child(
                    col()
                        .grow(1.0)
                        .min_w(0.0)
                        .gap(3.0)
                        .child(
                            row()
                                .gap(7.0)
                                .center_y()
                                .child(svg_icon(&icons::CIRCLE_CHECK, 15.0, t.success))
                                .child(
                                    text(det.display_name.clone())
                                        .font(t.text_sm_bold())
                                        .color(t.text)
                                        .truncate(),
                                )
                                .child(micro_badge(t, quant.to_uppercase(), Tone::Accent))
                                .child(micro_badge(
                                    t,
                                    format_bytes_human(det.size_bytes),
                                    Tone::Neutral,
                                )),
                        )
                        .child(
                            text(det.base_path.display().to_string())
                                .font(t.mono_xs())
                                .color(t.text_faint)
                                .truncate(),
                        ),
                )
                .child(micro_badge(t, fit_label, fit_tone)),
        );

    if !det.alternative_weights.is_empty() {
        let mut alt_row = row()
            .key("ob-alt-weights-row")
            .w_full()
            .gap(6.0)
            .flex_wrap()
            .center_y()
            .child(
                text("Other weights in folder:")
                    .font(t.text_xs())
                    .color(t.text_faint),
            );
        for (idx, alt) in det.alternative_weights.iter().take(4).enumerate() {
            let label = alt
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("weight")
                .to_owned();
            let alt_path = alt.clone();
            alt_row = alt_row.child(pill_button(
                t,
                format!("ob-alt-weight-{idx}"),
                label,
                false,
                false,
                move |app: &mut SonicLinuxApp| app.inspect_local_path(&alt_path),
            ));
        }
        card = card.child(alt_row);
    }

    let modules_panel = col()
        .w_full()
        .radius(10.0)
        .continuous_corners()
        .fill(t.panel_subtle)
        .border(t.hairline_width, t.border_subtle)
        .child(render_companion_row(
            t,
            CompanionKind::Vision,
            "Vision module (images & screenshots)",
            &det.vision_modules,
            if det.builtin_vision_config {
                Some("Built-in vision config detected (preprocessor_config.json)")
            } else {
                None
            },
            false,
        ))
        .child(render_companion_row(
            t,
            CompanionKind::Mtp,
            "MTP module (faster token prediction)",
            &det.mtp_modules,
            None,
            false,
        ))
        .child(render_companion_row(
            t,
            CompanionKind::Lora,
            "LoRA adapters (custom fine-tunes)",
            &det.lora_modules,
            None,
            true,
        ));

    card.child(
        col()
            .key("ob-detected-companions-section")
            .w_full()
            .gap(6.0)
            .pb(6.0)
            .child(
                text("Smart-detected companion modules")
                    .font(t.text_xs_bold())
                    .color(t.text_muted),
            )
            .child(modules_panel),
    )
}

fn render_companion_row(
    t: &SonicTokens,
    kind: CompanionKind,
    subtitle: &'static str,
    modules: &[DetectedModule],
    builtin_hint: Option<&'static str>,
    is_last: bool,
) -> El {
    let pick_label = match kind {
        CompanionKind::Vision => "Attach Vision...",
        CompanionKind::Mtp => "Attach MTP...",
        CompanionKind::Lora => "Add LoRA...",
    };

    let mut chips = row()
        .key(format!(
            "ob-comp-chips-{}",
            kind.short_badge().to_lowercase()
        ))
        .w_full()
        .gap(6.0)
        .flex_wrap()
        .center_y();
    if modules.is_empty() {
        chips = chips.child(
            text(builtin_hint.unwrap_or("Not found in folder"))
                .key(format!(
                    "ob-comp-empty-{}",
                    kind.short_badge().to_lowercase()
                ))
                .font(t.text_xs())
                .color(if builtin_hint.is_some() {
                    t.success
                } else {
                    t.text_faint
                }),
        );
    } else {
        for (idx, m) in modules.iter().enumerate() {
            let label = format!(
                "{} ({}) · {}",
                m.filename,
                format_bytes_human(m.size_bytes),
                if m.enabled { "Included" } else { "Off" }
            );
            chips = chips.child(pill_button(
                t,
                format!("ob-mod-{}-{idx}", kind.short_badge().to_lowercase()),
                label,
                m.enabled,
                false,
                move |app: &mut SonicLinuxApp| app.toggle_detected_module(kind, idx),
            ));
        }
    }

    let badge_tone = if !modules.is_empty() || builtin_hint.is_some() {
        Tone::Success
    } else {
        Tone::Neutral
    };
    let badge_text = if !modules.is_empty() {
        format!("{} detected", modules.len())
    } else if builtin_hint.is_some() {
        "Built-in".to_owned()
    } else {
        "Optional".to_owned()
    };

    col()
        .key(format!(
            "ob-companion-row-{}",
            kind.short_badge().to_lowercase()
        ))
        .w_full()
        .px(14.0)
        .py(10.0)
        .gap(6.0)
        .border_sides(
            [0.0, 0.0, if is_last { 0.0 } else { t.hairline_width }, 0.0],
            t.border_subtle,
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .center_y()
                .child(
                    row()
                        .gap(7.0)
                        .center_y()
                        .child(text(kind.label()).font(t.text_xs_bold()).color(t.text))
                        .child(micro_badge(t, badge_text, badge_tone))
                        .child(text(subtitle).font(t.text_2xs()).color(t.text_faint)),
                )
                .child(
                    row()
                        .key(format!("ob-attach-{}", kind.short_badge().to_lowercase()))
                        .role("button")
                        .label(pick_label)
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(4.0)
                        .radius(6.0)
                        .fill(t.composer_bg)
                        .border(t.hairline_width, t.border_strong)
                        .hover(t.hover)
                        .on_press(move |_app: &mut SonicLinuxApp, tx: &mut Tx| {
                            let opts = FileDialogOptions {
                                title: format!("Select {} file", kind.label()),
                                ..Default::default()
                            }
                            .filter("Model Modules", &["gguf", "safetensors", "bin"]);
                            tx.open_file(opts, move |app: &mut SonicLinuxApp, res, _| match res {
                                Ok(Some(path)) => app.attach_manual_companion(kind, path),
                                Ok(None) => {}
                                Err(err) => {
                                    app.onboarding.local_scan_error =
                                        Some(format!("Could not open file picker: {err}"));
                                }
                            });
                        })
                        .child(
                            text(pick_label)
                                .font(t.text_2xs())
                                .color(t.text_muted)
                                .nowrap(),
                        ),
                ),
        )
        .child(chips)
}

fn quick_search_chip(t: &SonicTokens, label: &'static str, query: &'static str) -> El {
    pill_button(
        t,
        format!("ob-quick-{label}"),
        label,
        false,
        false,
        move |app: &mut SonicLinuxApp| app.trigger_catalog_search(Some(query)),
    )
}

fn platform_display_name(src: CatalogSource) -> &'static str {
    match src {
        CatalogSource::HuggingFace => "Hugging Face",
        CatalogSource::OpenFace => "OpenFace",
        CatalogSource::PirateFace => "PirateFace",
        CatalogSource::HuggingBay => "HuggingBay",
        CatalogSource::Local => "Local Disk",
    }
}
