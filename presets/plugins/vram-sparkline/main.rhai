// Sonic Layer 2 Preset Rhai Plugin — Live VRAM & Decode Throughput Monitor

fn on_session_start(session_id) {
    this.last_session_id = session_id;
    this.session_tokens = 0;
}

fn on_token(token_text, total_tokens) {
    this.session_tokens = total_tokens;
}

fn on_telemetry(tel) {
    let history = this.vram_history;
    history.push(tel.vram_used_gb);
    if history.len() > 32 {
        history.remove(0);
    }
    this.vram_history = history;

    let speeds = this.tok_history;
    speeds.push(tel.decode_tok_per_sec);
    if speeds.len() > 32 {
        speeds.remove(0);
    }
    this.tok_history = speeds;

    if tel.decode_tok_per_sec > this.peak_tok_s {
        this.peak_tok_s = tel.decode_tok_per_sec;
    }
}

fn on_action(action_id, payload) {
    if action_id == "reset_peaks" {
        this.peak_tok_s = 0.0;
        this.vram_history = [];
        this.tok_history = [];
    } else if action_id == "toggle_kv_details" {
        this.show_kv_details = !this.show_kv_details;
    }
}

fn render(tel, theme) {
    let vram_tone = if tel.vram_pct >= 90.0 {
        "danger"
    } else if tel.vram_pct >= 75.0 {
        "warning"
    } else {
        "accent"
    };

    let temp_tone = if tel.gpu_temp_c >= 82 {
        "danger"
    } else if tel.gpu_temp_c >= 72 {
        "warning"
    } else {
        "success"
    };

    let items = [
        row([
            badge("Tier: " + tel.tier_mode, "accent"),
            badge("KV: " + tel.kv_dtype, "default"),
            badge(tel.gpu_temp_c.to_string() + " C", temp_tone)
        ]),
        row([
            metric_unit("Decode", fmt_fixed(tel.decode_tok_per_sec, 1), "tok/s", "accent"),
            metric_unit("Peak", fmt_fixed(this.peak_tok_s, 1), "tok/s", "success"),
            metric_unit("MTP", fmt_fixed(tel.mtp_speedup, 2), "x", "accent_secondary")
        ]),
        progress_toned(
            "VRAM (" + fmt_fixed(tel.vram_used_gb, 2) + " / " + fmt_fixed(tel.vram_total_gb, 1) + " GiB)",
            tel.vram_used_gb,
            tel.vram_total_gb,
            vram_tone
        ),
        sparkline_toned("VRAM History (GiB)", this.vram_history, vram_tone),
        sparkline_toned("Decode Throughput (tok/s)", this.tok_history, "success")
    ];

    if this.show_kv_details {
        items.push(divider());
        items.push(table(
            ["KV Tier", "4K Pages"],
            [
                ["L1 VRAM", tel.kv_pages_vram.to_string()],
                ["L2 Pinned RAM", tel.kv_pages_ram.to_string()],
                ["L3 Direct NVMe", tel.kv_pages_nvme.to_string()]
            ]
        ));
    }

    items.push(row([
        button("Reset History", "reset_peaks"),
        toggle("KV Breakdown", this.show_kv_details, "toggle_kv_details")
    ]));

    card_sub(
        "RTX 3-Tier Telemetry",
        "Theme: " + theme.name + " | Tokens: " + this.session_tokens.to_string(),
        [col(items)]
    )
}
