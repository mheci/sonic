//! Complete, full-fledged native GPU Image Viewer & Gallery Inspector for Sonic Desktop.
//!
//! Opens as a hardware-accelerated full-window lightbox over the workspace when clicking any
//! image in the chat timeline (user attachments, reverse-search copies, similar-image galleries,
//! or extracted video frames). Supports:
//! - Gallery navigation (Prev/Next buttons, clickable thumbnail filmstrip, Left/Right keys)
//! - GPU-accelerated Zoom (`25%`–`400%`, Fit, `100%`, `+`/`-`/`0`/`1`), Click-and-Drag Pan,
//!   90° Rotation (CW/CCW, `r`/`R`), Horizontal & Vertical Flip (`h`/`v`), and Reset
//! - Toggleable Image Inspector side drawer (filename, format, resolution, aspect ratio, file
//!   size, SHA-256 fingerprint, local path, and clickable original source URL button)
//! - Direct harness actions: Open Source in browser, Find Similar (re-attaches to composer),
//!   Save As (native OS file dialog), Copy Path, and Open in OS viewer

use std::f32::consts::FRAC_PI_2;

use rune::{Color, Cursor, El, FileDialogOptions, ScrollSpec, SurfaceFit, Tx, col, el, row, text};

use crate::state::SonicLinuxApp;
use crate::theme::{
    SonicTokens, Tone, apply_floating_elevation, hairline_h, hairline_v, icon_btn,
    icon_pill_button, icons, keycap, kv_pair, micro_badge, open_path_in_os,
    open_url_in_default_browser, pill_button, svg_icon,
};

/// Renders the full-window native GPU Image Viewer overlay when `s.image_viewer.open` is true.
#[must_use]
pub fn render_image_viewer_overlay(s: &SonicLinuxApp, t: &SonicTokens) -> El {
    let viewer = &s.image_viewer;
    let Some(current) = viewer.current() else {
        return el().key("sonic-image-viewer-empty");
    };

    let total = viewer.items.len();
    let idx = viewer.index;
    let zoom_pct = (viewer.zoom * 100.0).round() as u32;
    let rot_deg = u32::from(viewer.rotation_quarters) * 90;
    let info = viewer.cached_info.as_ref();

    let dim_badge = info
        .and_then(|i| i.width.zip(i.height))
        .map(|(w, h)| format!("{w}×{h}"))
        .unwrap_or_default();
    let fmt_badge = info
        .map(|i| i.format.clone())
        .unwrap_or_else(|| "Image".to_owned());
    let size_badge = info
        .map(|i| format_bytes_human(i.size_bytes))
        .unwrap_or_default();

    let source_url = current
        .source_url
        .clone()
        .or_else(|| info.and_then(|i| i.source_url.clone()));

    // ---- Top Toolbar ----
    let mut meta_pills = row().gap(6.0).center_y().shrink_by(0.0);
    if total > 1 {
        meta_pills = meta_pills.child(micro_badge(
            t,
            format!("{} / {total}", idx + 1),
            Tone::Accent,
        ));
    }
    meta_pills = meta_pills.child(micro_badge(t, fmt_badge.clone(), Tone::Neutral));
    if !dim_badge.is_empty() {
        meta_pills = meta_pills.child(micro_badge(t, dim_badge.clone(), Tone::Info));
    }
    if !size_badge.is_empty() {
        meta_pills = meta_pills.child(micro_badge(t, size_badge.clone(), Tone::Neutral));
    }
    if rot_deg != 0 || viewer.flip_h || viewer.flip_v {
        let mut xf = Vec::new();
        if rot_deg != 0 {
            xf.push(format!("{rot_deg}°"));
        }
        if viewer.flip_h {
            xf.push("FlipH".to_owned());
        }
        if viewer.flip_v {
            xf.push("FlipV".to_owned());
        }
        meta_pills = meta_pills.child(micro_badge(t, xf.join(" · "), Tone::Warning));
    }

    let top_bar = row()
        .key("imgv-top-bar")
        .w_full()
        .px(16.0)
        .py(10.0)
        .gap(12.0)
        .fill(t.panel_subtle)
        .justify_between()
        .center_y()
        .child(
            row()
                .gap(10.0)
                .grow(1.0)
                .min_w(0.0)
                .center_y()
                .child(svg_icon(&icons::SONIC_MARK_ICON, 15.0, t.accent))
                .child(
                    text(current.title.clone())
                        .font(t.text_sm_bold())
                        .color(t.text)
                        .min_w(0.0)
                        .truncate(),
                )
                .child(meta_pills),
        )
        .child(
            row()
                .gap(5.0)
                .shrink_by(0.0)
                .center_y()
                // Zoom controls
                .child(pill_button(
                    t,
                    "imgv-zoom-out",
                    "−",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_zoom_out(),
                ))
                .child(pill_button(
                    t,
                    "imgv-zoom-100",
                    format!("{zoom_pct}%"),
                    (viewer.zoom - 1.0).abs() > 0.02,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_set_zoom(1.0),
                ))
                .child(pill_button(
                    t,
                    "imgv-zoom-in",
                    "+",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_zoom_in(),
                ))
                .child(pill_button(
                    t,
                    "imgv-zoom-200",
                    "200%",
                    (viewer.zoom - 2.0).abs() < 0.05,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_set_zoom(2.0),
                ))
                .child(el().w(6.0))
                // Rotate & Flip controls
                .child(pill_button(
                    t,
                    "imgv-rot-ccw",
                    "↺ 90°",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_rotate_ccw(),
                ))
                .child(pill_button(
                    t,
                    "imgv-rot-cw",
                    "↻ 90°",
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_rotate_cw(),
                ))
                .child(pill_button(
                    t,
                    "imgv-flip-h",
                    "Flip H",
                    viewer.flip_h,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_toggle_flip_h(),
                ))
                .child(pill_button(
                    t,
                    "imgv-flip-v",
                    "Flip V",
                    viewer.flip_v,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_toggle_flip_v(),
                ))
                .child(icon_pill_button(
                    t,
                    "imgv-reset",
                    "Reset",
                    &icons::RESET,
                    false,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_reset_transform(),
                ))
                .child(el().w(6.0))
                .child(icon_pill_button(
                    t,
                    "imgv-info-toggle",
                    "Inspector",
                    &icons::INFO,
                    viewer.inspector_open,
                    false,
                    |app: &mut SonicLinuxApp| app.viewer_toggle_inspector(),
                ))
                .child(icon_btn(
                    t,
                    "imgv-close",
                    "Close Image Viewer (Esc)",
                    &icons::CLOSE,
                    false,
                    |app: &mut SonicLinuxApp| app.close_image_viewer(),
                )),
        );

    // ---- Center GPU Stage (Zoom / Pan / Rotate / Flip + Prev/Next arrows) ----
    let high_res_img = s.load_viewer_image(&current.path);
    let sx = if viewer.flip_h {
        -viewer.zoom
    } else {
        viewer.zoom
    };
    let sy = if viewer.flip_v {
        -viewer.zoom
    } else {
        viewer.zoom
    };
    let rad = f32::from(viewer.rotation_quarters) * FRAC_PI_2;

    let transformed_img = el()
        .key(format!("imgv-canvas-pic-{}", current.path.display()))
        .w_full()
        .h_full()
        .pixels_fit(high_res_img.pixels(), SurfaceFit::Fit)
        .scale_xy(sx, sy)
        .rotate(rad)
        .transform_matrix([1.0, 0.0, 0.0, 1.0, viewer.pan_x, viewer.pan_y]);

    let mut stage = col()
        .key("imgv-stage-viewport")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .padding(24.0)
        .fill(Color::srgba_u8(7, 9, 13, 255))
        .clip_soft(0.0)
        .cursor(if viewer.zoom > 1.01 {
            Cursor::Grab
        } else {
            Cursor::Default
        })
        .on_drag(|app: &mut SonicLinuxApp, drag, _tx| {
            app.viewer_handle_drag(drag);
        })
        .center()
        .child(transformed_img);

    if total > 1 {
        stage = stage
            .child(
                row()
                    .key("imgv-nav-prev")
                    .pin(Some(16.0), None, None, None)
                    .role("button")
                    .label("Previous image (Left arrow)")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .size(40.0, 40.0)
                    .radius(20.0)
                    .fill(t.panel_subtle.alpha(0.92))
                    .border(1.0, t.border_strong)
                    .hover(t.hover)
                    .center()
                    .on_press(|app: &mut SonicLinuxApp| app.viewer_step(-1))
                    .child(text("‹").font(t.text_heading()).color(t.text).nowrap()),
            )
            .child(
                row()
                    .key("imgv-nav-next")
                    .pin(None, None, Some(16.0), None)
                    .role("button")
                    .label("Next image (Right arrow)")
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .size(40.0, 40.0)
                    .radius(20.0)
                    .fill(t.panel_subtle.alpha(0.92))
                    .border(1.0, t.border_strong)
                    .hover(t.hover)
                    .center()
                    .on_press(|app: &mut SonicLinuxApp| app.viewer_step(1))
                    .child(text("›").font(t.text_heading()).color(t.text).nowrap()),
            );
    }

    // ---- Optional Right Inspector Drawer ----
    let mut center_row = row()
        .key("imgv-center-row")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(stage);

    if viewer.inspector_open {
        let mut inspector = col()
            .key("imgv-inspector-pane")
            .w(320.0)
            .shrink_by(0.0)
            .h_full()
            .min_h(0.0)
            .padding(14.0)
            .gap(10.0)
            .fill(t.panel_subtle)
            .scroll(ScrollSpec::default())
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .center_y()
                    .child(text("Image Inspector").font(t.text_sm_bold()).color(t.text))
                    .child(micro_badge(t, fmt_badge, Tone::Accent)),
            )
            .child(hairline_h(t))
            .child(kv_pair(
                t,
                "File",
                info.map(|i| i.filename.as_str()).unwrap_or("image"),
                Tone::Neutral,
            ))
            .child(kv_pair(
                t,
                "Dimensions",
                if dim_badge.is_empty() {
                    "Unknown"
                } else {
                    &dim_badge
                },
                Tone::Info,
            ));

        if let Some((w, h)) = info.and_then(|i| i.width.zip(i.height))
            && h > 0
        {
            let ratio = w as f64 / h as f64;
            inspector = inspector.child(kv_pair(
                t,
                "Aspect ratio",
                &format!("{ratio:.2}:1"),
                Tone::Neutral,
            ));
        }

        inspector = inspector
            .child(kv_pair(
                t,
                "File size",
                if size_badge.is_empty() {
                    "n/a"
                } else {
                    &size_badge
                },
                Tone::Neutral,
            ))
            .child(kv_pair(
                t,
                "Zoom / Rotation",
                &format!("{zoom_pct}% · {rot_deg}°"),
                Tone::Neutral,
            ));

        if let Some(sha) = info.and_then(|i| i.sha256_short.as_deref()) {
            inspector = inspector.child(kv_pair(t, "SHA-256", sha, Tone::Neutral));
        }

        let path_str = current.path.display().to_string();
        let path_copy = path_str.clone();
        inspector = inspector.child(hairline_h(t)).child(
            col()
                .w_full()
                .gap(4.0)
                .child(text("Local path").font(t.text_2xs()).color(t.text_faint))
                .child(
                    text(path_str)
                        .font(t.mono_xs())
                        .color(t.text_muted)
                        .selectable(true)
                        .wrap(),
                )
                .child(
                    row()
                        .key("imgv-insp-copy-path")
                        .role("button")
                        .label("Copy local path")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .w_fit()
                        .px(8.0)
                        .py(4.0)
                        .gap(5.0)
                        .radius(6.0)
                        .fill(t.panel)
                        .border(t.hairline_width, t.border_strong)
                        .hover(t.hover)
                        .center_y()
                        .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                            tx.copy(path_copy.clone());
                            app.last_notice = Some("Copied local image path.".to_owned());
                        })
                        .child(svg_icon(&icons::COPY, 11.5, t.text_muted))
                        .child(text("Copy path").font(t.text_xs_bold()).color(t.text_muted)),
                ),
        );

        if let Some(ref src_url) = source_url {
            let open_u = src_url.clone();
            let copy_u = src_url.clone();
            inspector = inspector.child(hairline_h(t)).child(
                col()
                    .w_full()
                    .gap(5.0)
                    .child(
                        text("Original Source URL")
                            .font(t.text_2xs())
                            .color(t.text_faint),
                    )
                    .child(
                        text(src_url.clone())
                            .font(t.mono_xs())
                            .color(t.accent)
                            .selectable(true)
                            .wrap(),
                    )
                    .child(
                        row()
                            .gap(6.0)
                            .center_y()
                            .child(
                                row()
                                    .key("imgv-insp-open-src")
                                    .role("button")
                                    .label("Open source in browser")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(9.0)
                                    .py(4.5)
                                    .gap(5.0)
                                    .radius(7.0)
                                    .fill(t.accent)
                                    .hover(t.accent.brightness(1.08))
                                    .center_y()
                                    .on_press(move |app: &mut SonicLinuxApp| {
                                        open_url_in_default_browser(&open_u);
                                        app.last_notice = Some(format!("Opened source: {open_u}"));
                                    })
                                    .child(svg_icon(&icons::GLOBE, 12.0, t.on_accent))
                                    .child(
                                        text("Open source")
                                            .font(t.text_xs_bold())
                                            .color(t.on_accent)
                                            .nowrap(),
                                    ),
                            )
                            .child(
                                row()
                                    .key("imgv-insp-copy-src")
                                    .role("button")
                                    .label("Copy source URL")
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(8.0)
                                    .py(4.5)
                                    .gap(4.0)
                                    .radius(7.0)
                                    .fill(t.panel)
                                    .border(t.hairline_width, t.border_strong)
                                    .hover(t.hover)
                                    .center_y()
                                    .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                                        tx.copy(copy_u.clone());
                                        app.last_notice =
                                            Some("Copied source URL to clipboard.".to_owned());
                                    })
                                    .child(svg_icon(&icons::COPY, 11.5, t.text_muted))
                                    .child(
                                        text("Copy URL")
                                            .font(t.text_xs_bold())
                                            .color(t.text_muted)
                                            .nowrap(),
                                    ),
                            ),
                    ),
            );
        }

        // Keyboard shortcuts cheat sheet
        inspector = inspector.child(hairline_h(t)).child(
            col()
                .w_full()
                .gap(5.0)
                .child(
                    text("Viewer Shortcuts")
                        .font(t.text_2xs())
                        .color(t.text_faint),
                )
                .child(
                    row()
                        .gap(6.0)
                        .flex_wrap()
                        .center_y()
                        .child(shortcut_hint(t, "←/→", "Prev/Next"))
                        .child(shortcut_hint(t, "+/−", "Zoom"))
                        .child(shortcut_hint(t, "0", "Reset"))
                        .child(shortcut_hint(t, "R", "Rotate"))
                        .child(shortcut_hint(t, "H/V", "Flip"))
                        .child(shortcut_hint(t, "I", "Info"))
                        .child(shortcut_hint(t, "Esc", "Close")),
                ),
        );

        center_row = center_row.child(hairline_v(t)).child(inspector);
    }

    // ---- Bottom Bar (Filmstrip + Action Buttons) ----
    let mut bottom_col = col()
        .key("imgv-bottom-bar")
        .w_full()
        .px(16.0)
        .py(10.0)
        .gap(10.0)
        .fill(t.panel_subtle);

    if total > 1 {
        let mut strip = row()
            .key("imgv-filmstrip")
            .w_full()
            .gap(8.0)
            .flex_wrap()
            .center_y();
        for (i, item) in viewer.items.iter().enumerate() {
            let active = i == idx;
            let thumb = s.load_timeline_image(&item.path, 96.0);
            strip = strip.child(
                col()
                    .key(format!("imgv-thumb-{i}"))
                    .role("button")
                    .label(format!("View image {} ({})", i + 1, item.title))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w(78.0)
                    .h(56.0)
                    .padding(2.0)
                    .radius(7.0)
                    .continuous_corners()
                    .fill(if active { t.accent_subtle } else { t.code_bg })
                    .border(
                        if active { 2.0 } else { t.hairline_width },
                        if active { t.accent } else { t.border_strong },
                    )
                    .hover(t.hover)
                    .on_press(move |app: &mut SonicLinuxApp| app.viewer_select(i))
                    .child(
                        el().w_full()
                            .h_full()
                            .radius(5.0)
                            .pixels_fit(thumb.pixels(), SurfaceFit::Fit),
                    ),
            );
        }
        bottom_col = bottom_col.child(strip);
    }

    let path_for_open = current.path.clone();
    let path_for_copy = current.path.display().to_string();
    let default_save_name = current
        .path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("sonic-image.jpg")
        .to_owned();

    let mut actions = row().gap(8.0).flex_wrap().center_y();
    if let Some(ref src_url) = source_url {
        let open_u = src_url.clone();
        actions = actions.child(icon_pill_button(
            t,
            "imgv-act-open-source",
            "Open Source",
            &icons::GLOBE,
            false,
            true,
            move |app: &mut SonicLinuxApp| {
                open_url_in_default_browser(&open_u);
                app.last_notice = Some(format!("Opened source in browser: {open_u}"));
            },
        ));
    }

    actions = actions
        .child(icon_pill_button(
            t,
            "imgv-act-find-similar",
            "Find Similar Images",
            &icons::MAGNIFYING_GLASS,
            false,
            source_url.is_none(),
            |app: &mut SonicLinuxApp| app.viewer_find_similar_current(),
        ))
        .child(
            row()
                .key("imgv-act-save-as")
                .role("button")
                .label("Save image copy as...")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(9.0)
                .py(4.5)
                .gap(5.5)
                .radius(7.0)
                .continuous_corners()
                .fill(t.panel)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(move |_app: &mut SonicLinuxApp, tx: &mut Tx| {
                    let opts = FileDialogOptions {
                        title: format!("Save Image Copy ({default_save_name})"),
                        ..Default::default()
                    };
                    tx.save_file(opts, |app: &mut SonicLinuxApp, res, _| {
                        if let Ok(Some(dest)) = res {
                            app.viewer_save_current_to(&dest);
                        }
                    });
                })
                .child(svg_icon(&icons::DOWNLOAD, 13.0, t.text_muted))
                .child(
                    text("Save As...")
                        .font(t.text_xs_bold())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
        .child(
            row()
                .key("imgv-act-copy-path")
                .role("button")
                .label("Copy file path")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(9.0)
                .py(4.5)
                .gap(5.5)
                .radius(7.0)
                .continuous_corners()
                .fill(t.panel)
                .border(t.hairline_width, t.border_strong)
                .hover(t.hover)
                .center_y()
                .on_press(move |app: &mut SonicLinuxApp, tx: &mut Tx| {
                    tx.copy(path_for_copy.clone());
                    app.last_notice = Some("Copied image file path to clipboard.".to_owned());
                })
                .child(svg_icon(&icons::COPY, 12.5, t.text_muted))
                .child(
                    text("Copy Path")
                        .font(t.text_xs_bold())
                        .color(t.text_muted)
                        .nowrap(),
                ),
        )
        .child(icon_pill_button(
            t,
            "imgv-act-open-os",
            "Open External",
            &icons::FOLDER,
            false,
            false,
            move |app: &mut SonicLinuxApp| {
                open_path_in_os(&path_for_open);
                app.last_notice = Some(format!("Opened {} externally.", path_for_open.display()));
            },
        ));

    bottom_col = bottom_col.child(
        row()
            .w_full()
            .justify_between()
            .center_y()
            .gap(12.0)
            .child(actions)
            .child(
                text("Drag canvas to pan · ←/→ switch · +/− zoom · R rotate · Esc close")
                    .font(t.mono_xs())
                    .color(t.text_faint)
                    .nowrap(),
            ),
    );

    let modal_shell = apply_floating_elevation(
        t,
        col()
            .key("sonic-image-viewer-shell")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .radius(12.0)
            .continuous_corners()
            .fill(t.panel)
            .border(1.0, t.border_strong)
            .child(top_bar)
            .child(hairline_h(t))
            .child(center_row)
            .child(hairline_h(t))
            .child(bottom_col),
    );

    col()
        .key("sonic-image-viewer-scrim")
        .pin(Some(0.0), Some(0.0), Some(0.0), Some(0.0))
        .padding(18.0)
        .fill(Color::srgba_u8(3, 5, 8, 232))
        .child(modal_shell)
}

fn shortcut_hint(t: &SonicTokens, key_lbl: &str, desc: &str) -> El {
    row().gap(4.0).center_y().child(keycap(t, key_lbl)).child(
        text(desc.to_owned())
            .font(t.text_2xs())
            .color(t.text_muted)
            .nowrap(),
    )
}

fn format_bytes_human(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{} KiB", (bytes / 1024).max(1))
    } else {
        format!("{bytes} B")
    }
}
