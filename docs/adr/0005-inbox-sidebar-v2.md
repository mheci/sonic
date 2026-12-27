# ADR-0005: Inbox Sidebar V2 (T3 Code Pattern) & Bilingual EN/AR RTL Experience

- **Status**: Accepted
- **Date**: 2026-12-27
- **Deciders**: Sonic Core Team

## Context

Traditional coding-agent desktop UIs bury concurrent threads inside nested project trees or chronological chat history sidebars. When a developer runs 4–8 parallel agent sessions across multiple repositories and worktrees, a flat chronological list quickly fills with stale conversations while urgent items ("Needs Approval", "Checks Failed", "PR Ready") get buried.

Furthermore, Sonic targets global developers including Arabic-speaking engineers who expect authentic right-to-left (RTL) layout mirroring rather than broken string translation.

## Decision

Make **Inbox Sidebar V2** (inspired by T3 Code's flat inbox workflow and modernized for multi-agent coding) the primary landing navigation in both `SonicStudio.WinUI` and `sonic-linux`, backed by a persistent SQLite WAL store (`inbox.db`) in `crates/sonic-agent`:

1. **Flat Active-First Triage**:
   - Active threads appear at the top as rich scannable cards showing project chip, age, title, live activity pulse, status badge (`Running`, `Needs Approval`, `Idle`, `Failed`, unread dot), model badge, sandbox profile badge (`Strict`/`Standard`/`Relaxed`/`Custom`), tabular token + estimated USD cost meter, linked PR status badge (`Open`, `ChecksRunning`, `ChecksPassed`, `ReviewRequired`, `Merged`, `Closed`), and a single AI-suggested next action (`Approve`, `Retry`, `Open PR`, `Settle`).

2. **Automatic & Reversible Settling**:
   - Completed or quiet threads move into a collapsible compact **Settled** section at the bottom.
   - An automatic background sweep settles threads inactive for a configurable duration (default **3 days**) and immediately when a linked PR transitions to `Merged` or `Closed`.
   - Settling is **100% reversible**: appending any new user message, agent activity, or tool event automatically unsettles the thread back into the Active section.

3. **Snooze, Filtering, Bulk Ops & Keyboard Speed**:
   - Snooze presets (`1 hour`, `Tomorrow 9:00`, `Next Monday 9:00`) temporarily hide threads until their wake timestamp.
   - Filter bar (`All`, `Active`, `Needs me`, `Failed`, `Settled`, `Starred`), project chips, sort modes (`Recent`, `Priority`, `Status`), multi-select bulk actions, `Ctrl+K` fuzzy command palette, and single-key navigation (`j`/`k`, `/`, `N`, `S`, `U`).

4. **First-Class English & Arabic RTL Localization**:
   - Ship complete `en-US` and `ar-SA` `.resw` string tables in WinUI 3 (and matching locale bundles in `sonic-linux`) with live `FlowDirection.RightToLeft` mirroring of shell chrome, sidebar alignment, and directional icons, while keeping code diffs, file paths, and terminal panes strictly `LTR`.

## Consequences

- **Positive**:
  - Turns multi-agent supervision into a calm inbox-zero workflow: urgent approvals float to the top and finished PRs disappear automatically.
  - Native SQLite WAL backing ensures instant startup, offline FTS5 search, and zero lost state across crashes.
- **Negative / Trade-offs**:
  - Auto-settle heuristics must be transparent and easily reversible so users never feel a thread was "deleted"; mitigated by the collapsible Settled drawer, instant unsettle on activity, and configurable inactivity threshold in Settings.
