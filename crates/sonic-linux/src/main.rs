//! `sonic-linux` desktop binary entrypoint powered by `anomalyco/rune`.
//!
//! Supports `--version` and `--headless-check` (display-free CI container smoke verification)
//! as well as native GPU-accelerated interactive execution.

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    for arg in &args {
        match arg.as_str() {
            "--version" | "-V" => {
                println!("sonic-linux {} (rune)", env!("CARGO_PKG_VERSION"));
                return;
            }
            "--help" | "-h" => {
                println!(
                    "sonic-linux {} — Native GPU-rendered Linux desktop shell for Sonic (Local-Only)\n\n\
                     USAGE:\n  sonic-linux [OPTIONS]\n\n\
                     OPTIONS:\n  --version, -V       Print version and exit\n  --headless-check    Validate themes, inbox state, swarm/LSP/sandbox models, and Rune layout without a display\n  --help, -h          Show this help message",
                    env!("CARGO_PKG_VERSION")
                );
                return;
            }
            "--headless-check" => match sonic_linux::run_headless_check() {
                Ok(report) => {
                    match serde_json::to_string_pretty(&report) {
                        Ok(json) => println!("{json}"),
                        Err(_) => println!("sonic-linux headless check: ok"),
                    }
                    return;
                }
                Err(err) => {
                    eprintln!("sonic-linux headless check failed: {err}");
                    std::process::exit(1);
                }
            },
            _ => {}
        }
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("sonic_linux=info,info")),
        )
        .init();

    rune::run(sonic_linux::build_app_spec());
}
