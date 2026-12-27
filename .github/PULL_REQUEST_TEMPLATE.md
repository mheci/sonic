## Summary

<!-- Briefly describe what this PR changes and why. -->

- Related issue / roadmap ID(s): <!-- e.g. Closes #123, Roadmap #042, #158 -->
- Related ADR(s): <!-- e.g. ADR-0003 -->

## Changes

-
-

## Verification

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace`
- [ ] `scripts/build-gui.ps1 -Configuration Release` & `dotnet test` (if Windows UI changed)
- [ ] `cargo run -p sonic-linux -- --headless-check` (if Linux Rune UI changed)
- [ ] Zero diagnostic suppressions (`#[allow]`, `#pragma warning disable`, skipped tests) added

## Security & Accessibility Checklist

- [ ] No secrets, tokens, or `.env` values committed
- [ ] Sandbox boundaries / audit logging preserved (if touching tools, IPC, or filesystem)
- [ ] WCAG AA contrast & EN/AR RTL layout preserved (if touching UI or tokens)
