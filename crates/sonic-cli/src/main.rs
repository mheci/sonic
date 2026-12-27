use std::process::ExitCode;

use clap::Parser;
use sonic_cli::{Cli, Command, run_cli, run_desktop_sync};

fn main() -> ExitCode {
    let cli = Cli::parse();

    // Run desktop GUI synchronously on the main OS thread without nesting inside a Tokio runtime.
    if let Some(Command::Desktop {
        check,
        screenshot,
        scene,
    }) = cli.command
    {
        return match run_desktop_sync(check, screenshot, scene) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("error: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("error: failed to start runtime: {err}");
            return ExitCode::FAILURE;
        }
    };

    match rt.block_on(run_cli(cli)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
