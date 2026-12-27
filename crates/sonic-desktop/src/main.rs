//! `sonic-desktop` unified native GPU-rendered desktop harness powered by `anomalyco/rune`.
//!
//! Runs natively on Windows 11, Debian, Fedora, and NixOS. Replicates `opencode-desktop`'s
//! minimalist obsidian aesthetic fused with T3 Code's Inbox Sidebar V2 integration, strictly local-only.

use std::path::PathBuf;

#[cfg(windows)]
unsafe extern "system" {
    fn FreeConsole() -> i32;
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--version" | "-V" => {
                println!("sonic-desktop {} (rune)", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--help" | "-h" => {
                println!(
                    "sonic-desktop {} — Unified native GPU-rendered desktop harness for Sonic (Rune, Local-Only)\n\n\
                     USAGE:\n  sonic-desktop [OPTIONS]\n\n\
                     OPTIONS:\n  --version, -V            Print version and exit\n  --headless-check         Validate themes, T3 Inbox V2, swarm/LSP/sandbox, and Rune layout without a display\n  --screenshot <PNG_PATH>  Render a 1440x900 headless PNG snapshot via rune-headless and exit\n  --help, -h               Show this help message",
                    env!("CARGO_PKG_VERSION")
                );
                return;
            }
            "--headless-check" => match sonic_desktop::run_headless_check() {
                Ok(report) => {
                    match serde_json::to_string_pretty(&report) {
                        Ok(json) => println!("{json}"),
                        Err(_) => println!("sonic-desktop headless check: ok"),
                    }
                    return;
                }
                Err(err) => {
                    eprintln!("sonic-desktop headless check failed: {err}");
                    std::process::exit(1);
                }
            },
            "--screenshot" => {
                let path = args
                    .get(i + 1)
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("sonic-desktop.png"));
                let scene = args
                    .windows(2)
                    .find(|w| w[0] == "--scene")
                    .map(|w| w[1].as_str());
                match sonic_desktop::render_headless_screenshot_scene(&path, scene) {
                    Ok(()) => {
                        println!("wrote screenshot: {}", path.display());
                        return;
                    }
                    Err(err) => {
                        eprintln!("{err}");
                        std::process::exit(1);
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("sonic_desktop=info,info")),
        )
        .init();

    // Detach inherited console window when launching the interactive GUI on Windows
    // so double-clicking or Start-Process shows only the clean native GPU window.
    #[cfg(windows)]
    if std::env::var_os("SONIC_KEEP_CONSOLE").is_none() {
        // SAFETY: FreeConsole is a standard Win32 no-arg FFI call that safely detaches
        // the calling process from its console (no-op returning 0 if not attached).
        unsafe {
            let _ = FreeConsole();
        }
    }

    rune::run(sonic_desktop::build_app_spec());
}
