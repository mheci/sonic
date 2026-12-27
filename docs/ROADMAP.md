# Sonic Desktop Harness — 600-Feature Master Roadmap

Complete specification of all **600 desktop harness features (`001`–`600`)** organized across 20 subsystems.

- **Tiers**: `P0` (foundational release gate), `P1` (core productivity & polish), `P2` (advanced ecosystem & differentiation)
- **Swarm Owners**: `brand-docs`, `core-agent`, `core-lsp-check`, `core-sandbox`, `winui-harness`, `linux-rune`, `packaging-ci`
- **Statuses**: `Implemented`, `In Progress`, `Planned`
- **Milestones**: `v0.1.0` (initial desktop harness release), `v0.2.0` (expanded workflows & ecosystem), `v1.0.0` (full workstation parity)

---

## 1. Skills & `skills.sh` Interop (`001`–`030`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 001 | Full `agentskills.io` `SKILL.md` YAML frontmatter parser (`name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools`) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 002 | `skills-ref`-compatible validator enforcing kebab-case `name` matching parent directory | P0 | `core-agent` | In Progress | `v0.1.0` |
| 003 | Progressive disclosure: index compact metadata at startup and load full body/scripts on demand | P0 | `core-agent` | In Progress | `v0.1.0` |
| 004 | Canonical project skill root at `.sonic/skills/` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 005 | Canonical user-global skill root at `~/.sonic/skills/` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 006 | Interop discovery for project roots (`.agents/skills`, `.claude/skills`, `.cursor/skills`, `.github/skills`, `.gemini/skills`) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 007 | Interop discovery for global roots (`~/.agents`, `~/.claude`, `~/.cursor`, `~/.copilot`, `~/.gemini`, `~/.config/opencode`) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 008 | `skills-lock.json` reader/writer with SHA-256 `computedHash` pinning | P0 | `core-agent` | In Progress | `v0.1.0` |
| 009 | `--frozen-lockfile` integrity verification failing closed on hash mismatch | P0 | `core-agent` | In Progress | `v0.1.0` |
| 010 | Native `skills find` search against `skills.sh` index with `--owner` filter | P0 | `core-agent` | In Progress | `v0.1.0` |
| 011 | Offline curated skill index cache for air-gapped `skills find` | P1 | `core-agent` | In Progress | `v0.1.0` |
| 012 | Native `skills add` supporting `owner/repo[@skill]`, full URLs, `/tree/...` paths, and local directories | P0 | `core-agent` | In Progress | `v0.1.0` |
| 013 | Multi-agent symlink linking with automatic `--copy` fallback on Windows without symlink privileges | P0 | `core-agent` | In Progress | `v0.1.0` |
| 014 | Native `skills list` across project and global scopes with `--json` output | P0 | `core-agent` | In Progress | `v0.1.0` |
| 015 | Ephemeral `skills use` executing a skill once without installing to disk | P1 | `core-agent` | In Progress | `v0.1.0` |
| 016 | Native `skills check` detecting upstream commits and local modification drift | P1 | `core-agent` | In Progress | `v0.1.0` |
| 017 | Native `skills update` refreshing locked hashes with diff summary | P1 | `core-agent` | In Progress | `v0.1.0` |
| 018 | Native `skills remove` uninstalling skill files and cleaning interop symlinks | P0 | `core-agent` | In Progress | `v0.1.0` |
| 019 | Native `skills init [name]` scaffolding a valid `SKILL.md` directory with starter folders | P1 | `core-agent` | In Progress | `v0.1.0` |
| 020 | Native `skills config` managing enabled interop targets and consent policies | P1 | `core-agent` | In Progress | `v0.1.0` |
| 021 | Native `skills sync` scanning `package.json` and `node_modules` for bundled package skills | P1 | `core-agent` | In Progress | `v0.1.0` |
| 022 | Pre-install `SkillTrustReport` displaying install count, publisher reputation, stars, and audit status | P0 | `core-agent` | In Progress | `v0.1.0` |
| 023 | Full `SKILL.md` and bundled `scripts/` source preview before confirming remote install | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 024 | Manual-only skill consent policy blocking unapproved auto-installations | P0 | `core-agent` | In Progress | `v0.1.0` |
| 025 | On-demand discovery of `scripts/`, `references/`, and `assets/` sub-directories per skill | P1 | `core-agent` | In Progress | `v0.1.0` |
| 026 | Skill size guidance warnings flagging oversized `SKILL.md` prompts hurting context efficiency | P1 | `core-agent` | In Progress | `v0.1.0` |
| 027 | Built-in skill trigger evaluation harness (`evaluate_skill_triggers`) for testing match precision | P1 | `core-agent` | In Progress | `v0.1.0` |
| 028 | Automatic skill distillation converting successful multi-step sessions into reusable `SKILL.md` drafts | P1 | `core-agent` | Implemented | `v0.1.0` |
| 029 | Desktop Skills Manager view with one-click interop toggles across WinUI 3 and Linux Rune | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 030 | Team private git-repo skill registry configuration with SSH/token auth | P2 | `core-agent` | Planned | `v0.2.0` |

---

## 2. Sub-Agents & Swarm Orchestration (`031`–`060`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 031 | Built-in `Scout` sub-agent (read-only fast repo exploration and call-graph mapping) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 032 | Built-in `Planner` sub-agent (architectural decomposition and milestone specs) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 033 | Built-in `Implementer` sub-agent (focused surgical feature implementation) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 034 | Built-in `Refactorer` sub-agent (behavior-preserving structural cleanup) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 035 | Built-in `Debugger` sub-agent (root-cause triage, log bisection, and repro tests) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 036 | Built-in `Tester` sub-agent (unit, integration, and property test authoring) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 037 | Built-in `Reviewer` sub-agent (diff standards, edge-case, and spec audit) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 038 | Built-in `SecurityAuditor` sub-agent (STRIDE review, secret hygiene, sandbox audit) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 039 | Built-in `BuildFixer` sub-agent (compiler/LSP/checker repair loop) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 040 | Built-in `DocsWriter` sub-agent (ADRs, API references, changelogs, guides) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 041 | Built-in `GitHand` sub-agent (worktrees, rebases, clean commits, PR summaries) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 042 | Built-in `Profiler` sub-agent (latency, allocation, and CUDA/CPU flamegraph tuning) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 043 | Built-in `Upgrader` sub-agent (dependency bumps, SDK migrations, deprecation cleanup) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 044 | Built-in `UiAgent` sub-agent (WinUI 3 XAML / Rune layout, WCAG contrast, RTL polish) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 045 | Built-in `Packager` sub-agent (MSIX, WiX MSI, `.deb`, `.rpm`, Nix flake maintenance) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 046 | Per-sub-agent tuned system prompts, model-tier routing, and explicit tool allowlists | P0 | `core-agent` | In Progress | `v0.1.0` |
| 047 | Sandbox profile inheritance guaranteeing child sub-agents never exceed parent privileges | P0 | `core-agent` | In Progress | `v0.1.0` |
| 048 | Per-sub-agent token, wall-clock duration, and max-step execution budgets | P0 | `core-agent` | In Progress | `v0.1.0` |
| 049 | Clone, rename, re-prompt, and create custom user-defined sub-agents | P1 | `core-agent` | In Progress | `v0.1.0` |
| 050 | Curated sub-agent gallery presets exportable and shareable as TOML files | P1 | `core-agent` | In Progress | `v0.1.0` |
| 051 | Leader/worker and peer-to-peer swarm topologies with configurable max delegation depth | P0 | `core-agent` | In Progress | `v0.1.0` |
| 052 | Debate mode pitting `Implementer` against `Reviewer` with automated judge synthesis | P1 | `core-agent` | In Progress | `v0.1.0` |
| 053 | Voting and consensus aggregator across parallel sub-agent proposals | P1 | `core-agent` | In Progress | `v0.1.0` |
| 054 | Work-stealing scheduler queue balancing multi-task fan-outs across worker slots | P1 | `core-agent` | In Progress | `v0.1.0` |
| 055 | Typed agent-to-agent message bus with sequence IDs and `@mention` routing | P0 | `core-agent` | In Progress | `v0.1.0` |
| 056 | Shared swarm blackboard serialization synced to `docs/SWARM_STATE.md` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 057 | Per-agent heartbeat monitoring, stall detection, and isolated failure containment | P0 | `core-agent` | In Progress | `v0.1.0` |
| 058 | JSON swarm checkpointing and crash-safe resume from last committed milestone | P1 | `core-agent` | In Progress | `v0.1.0` |
| 059 | Visual Sub-Agent Swarm View displaying live topology cards, budgets, and debate controls | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 060 | Cross-repo multi-worktree swarm orchestration coordinating backend and frontend PRs | P2 | `core-agent` | Planned | `v0.2.0` |

---

## 3. Built-in Managed LSP Engine (`061`–`090`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 061 | Real LSP JSON-RPC 2.0 `Content-Length` framed stdio transport (`LspClient`) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 062 | Managed `LspManager` registry for `clangd` (C/C++/CUDA) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 063 | Managed `LspManager` registry for `rust-analyzer` (Rust) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 064 | Managed `LspManager` registry for `gopls` (Go) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 065 | Managed `LspManager` registry for `pyright` (Python) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 066 | Managed `LspManager` registry for `typescript-language-server` + `tsserver` (JS/TS) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 067 | Managed `LspManager` registry for `csharp-ls` with `OmniSharp` fallback (C#/.NET) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 068 | Managed `LspManager` registry for `jdtls` (Java) and `kotlin-language-server` (Kotlin) | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 069 | Managed `LspManager` registry for `lua-language-server` and `bash-language-server` | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 070 | Managed `LspManager` registry for `yaml-language-server`, `vscode-json-languageserver`, `html-languageserver`, and `css-languageserver` | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 071 | Managed `LspManager` registry for `texlab`, `nixd`, `terraform-ls`, and `dockerfile-language-server` | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 072 | Managed `LspManager` registry for `svelte-language-server` and `astro-language-server` | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 073 | System binary auto-detection (`PATH` scan + version probe) with install/pin hints | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 074 | Per-project `.sonic/lsp.toml` override loader for custom args, env vars, and server pins | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 075 | Automatic workspace root detection (`compile_commands.json`, `Cargo.toml`, `go.mod`, `pyproject.toml`, `tsconfig.json`, `.sln`) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 076 | Full `initialize` / `initialized` capability negotiation and `didOpen` / `didChange` document sync | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 077 | `textDocument/definition` and `textDocument/references` agent tools | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 078 | `textDocument/documentSymbol` and `workspace/symbol` semantic code navigation | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 079 | Workspace-wide semantic `textDocument/rename` with multi-file diff preview | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 080 | `textDocument/codeAction` quick-fix discovery and application | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 081 | `textDocument/hover` type signature inspection and `textDocument/inlayHint` support | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 082 | Real-time `textDocument/publishDiagnostics` ingestion into unified diagnostics stream | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 083 | Lazy language server startup triggered only when a language's files are touched | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 084 | Crash detection and exponential-backoff auto-restart supervisor | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 085 | Per-server `LspTelemetry` tracking request p50/p95 latency, memory footprint, and restart count | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 086 | Zero-dependency fallback symbol and outline extractor covering 50+ file extensions when no LSP is installed | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 087 | LSP call hierarchy (`prepareCallHierarchy` / incoming & outgoing calls) for impact analysis | P2 | `core-lsp-check` | Planned | `v0.2.0` |
| 088 | One-click managed LSP binary bootstrapper inside isolated Sonic tool directory | P2 | `core-lsp-check` | Planned | `v0.2.0` |
| 089 | Multi-root monorepo workspace isolation running distinct LSP instances per sub-project | P2 | `core-lsp-check` | Planned | `v0.2.0` |
| 090 | Semantic token syntax highlighting fed directly from active LSP into WinUI 3 and Rune diff views | P2 | `winui-harness` | Planned | `v1.0.0` |

---

## 4. Code Checkers, Linters & Formatters (`091`–`120`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 091 | Unified parallel checker runner (`crates/sonic-checkers`) with `tokio::sync::Semaphore` concurrency cap | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 092 | C/C++ checker integrations: `clang-format`, `clang-tidy`, `cppcheck`, `cpplint` | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 093 | JS/TS checker integrations: `eslint`, `biome`, `prettier` | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 094 | Python checker integrations: `ruff`, `pylint`, `mypy`, `pyright-strict`, `black`, `isort` | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 095 | Rust checker integrations: `rustfmt`, `clippy` | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 096 | Go checker integrations: `gofmt`, `go-vet`, `staticcheck` | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 097 | Shell checker integrations: `shellcheck`, `shfmt` | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 098 | Docker, Markdown, YAML, and CI integrations: `hadolint`, `markdownlint`, `yamllint`, `actionlint` | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 099 | Kotlin, Ruby, and PHP integrations: `ktlint`, `detekt`, `rubocop`, `phpstan` | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 100 | Security & quality scanner integrations: `semgrep`, `trivy`, `gitleaks`, `sonarlint-local` | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 101 | Native project config auto-discovery (`ruff.toml`, `biome.json`, `.clang-tidy`, `clippy.toml`, `.eslintrc*`) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 102 | First-class SARIF 2.1.0 diagnostic output parser | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 103 | Structured JSON, GNU-line (`file:line:col`), and regex plain-text parsers | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 104 | Custom user checker registration via `.sonic/checkers.toml` for any local executable | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 105 | Content-hash result cache keyed on SHA-256(file contents + checker version + config hash) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 106 | Delta mode scanning only git-modified files for sub-second feedback | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 107 | New-diagnostics-only diff comparing current run against stored baseline snapshot | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 108 | Baseline suppression file with mandatory expiry dates to prevent silent tech-debt rot | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 109 | Fix-All dry-run diff preview before applying auto-formatter or auto-fix mutations | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 110 | CI-parity mode running the exact lint/check profile enforced by `.github/workflows/ci.yml` | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 111 | Automated `BuildFixerLoop` contract feeding structured `Diagnostic` items back to `BuildFixer` sub-agent | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 112 | Unified `Diagnostic` schema (`file`, `line`, `col`, `severity`, `code`, `checker`, `message`, `fix_hint`) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 113 | Desktop Diagnostics View grouping LSP + checker issues by severity, file, or tool | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 114 | Pre-commit hook generator wiring `sonic check --delta` into git hooks | P2 | `core-lsp-check` | Planned | `v0.2.0` |
| 115 | Per-checker CPU/timeout guard preventing runaway static analysis on generated files | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 116 | `.gitignore` and `.sonicignore` aware file walker skipping `target/`, `node_modules/`, and build outputs | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 117 | Inline diagnostic squiggles and hover explanations inside split diff hunks | P1 | `winui-harness` | Planned | `v0.2.0` |
| 118 | Exportable SARIF 2.1.0 report bundle for GitHub Code Scanning upload | P2 | `core-lsp-check` | Planned | `v0.2.0` |
| 119 | Checker trend sparklines tracking error/warning debt across commits | P2 | `winui-harness` | Planned | `v1.0.0` |
| 120 | License & dependency compliance checker (`cargo-deny` / SPDX audit) integration | P2 | `core-lsp-check` | Planned | `v0.2.0` |

---

## 5. Core Agent Runtime & Autonomy (`121`–`150`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 121 | Streaming ReAct + structured tool-calling execution loop in `crates/sonic-agent` | P0 | `core-agent` | Implemented | `v0.1.0` |
| 122 | Three explicit autonomy modes: `Auto`, `Supervised`, and `Manual` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 123 | Per-tool granular approval policies (always allow, ask once per session, always ask, deny) | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 124 | Reasoning-effort selector (`Low`, `Medium`, `High`, `Max`) forwarded to reasoning-capable models | P0 | `core-agent` | In Progress | `v0.1.0` |
| 125 | Sonic Speed Mode toggling fast-tier routing + speculative local decoding + terse tool batching | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 126 | Parallel read-only tool call batching within a single agent turn | P0 | `core-agent` | Implemented | `v0.1.0` |
| 127 | Interruptible mid-stream cancellation and graceful tool abort without corrupting thread state | P0 | `core-agent` | Implemented | `v0.1.0` |
| 128 | Mid-run user steering queue injecting clarifying notes into an active turn | P1 | `core-agent` | Planned | `v0.2.0` |
| 129 | Automatic post-edit verification step triggering relevant LSP + delta checkers before concluding | P1 | `core-agent` | In Progress | `v0.1.0` |
| 130 | Deterministic plan-then-execute mode producing a reviewable checklist artifact before writing code | P1 | `core-agent` | Planned | `v0.2.0` |
| 131 | Structured retry with exponential backoff on transient HTTP 429/5xx provider errors | P0 | `core-agent` | In Progress | `v0.1.0` |
| 132 | Automatic doom-loop detector pausing execution when identical failing tool calls repeat | P1 | `core-agent` | In Progress | `v0.1.0` |
| 133 | Built-in ripgrep-backed regex text search tool respecting `.gitignore` | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 134 | Built-in fast glob file discovery tool with depth and size bounds | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 135 | Built-in line-ranged file reader with binary detection and truncation safety | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 136 | Built-in atomic search-and-replace file editor with line-hash conflict protection | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 137 | Built-in multimodal vision input tool supporting PNG/JPEG/WebP screenshots | P1 | `core-agent` | Implemented | `v0.1.0` |
| 138 | Built-in multimodal WAV audio input for voice prompts via local `gemma4a` or cloud models | P1 | `core-agent` | Implemented | `v0.1.0` |
| 139 | Local cron scheduler executing recurring autonomous maintenance jobs (`crates/sonic-agent/src/scheduler.rs`) | P1 | `core-agent` | Implemented | `v0.1.0` |
| 140 | Structured JSON output enforcement mode for headless CLI automation (`sonic run --json`) | P1 | `core-agent` | Planned | `v0.2.0` |
| 141 | Per-thread USD spend cap (`budget_limit_usd`) pausing execution before budget overrun | P0 | `core-agent` | In Progress | `v0.1.0` |
| 142 | Offline prompt queue buffering prompts when disconnected and dispatching upon reconnect | P1 | `core-agent` | In Progress | `v0.1.0` |
| 143 | Session replay log allowing deterministic inspection of every prompt, tool input, and output | P1 | `core-agent` | Planned | `v0.2.0` |
| 144 | Project instructions auto-loader reading `AGENTS.md`, `CLAUDE.md`, and `.sonic/instructions.md` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 145 | File-watcher background triggers auto-reindexing modified project specs and skills | P1 | `core-agent` | Implemented | `v0.1.0` |
| 146 | Built-in web documentation fetcher with safe domain policy and HTML-to-Markdown cleanup | P1 | `core-agent` | Planned | `v0.2.0` |
| 147 | Multi-step approval bundling allowing one-click approval of related safe commands | P2 | `winui-harness` | Planned | `v0.2.0` |
| 148 | Background daemon (`sonic-agentd`) sustaining running threads even when desktop GUI closes | P0 | `core-agent` | Implemented | `v0.1.0` |
| 149 | Native OS toast notifications when a background agent finishes or requests approval | P1 | `winui-harness` | Planned | `v0.2.0` |
| 150 | Headless CI agent runner executing scoped PR review tasks in GitHub Actions | P2 | `packaging-ci` | Planned | `v1.0.0` |

---

## 6. Inbox Sidebar V2 & Navigation (`151`–`180`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 151 | Flat Inbox Sidebar V2 as primary landing experience (T3 Code pattern modernized) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 152 | SQLite WAL persistent Inbox Thread Store (`inbox.db`) with crash-safe transactions | P0 | `core-agent` | In Progress | `v0.1.0` |
| 153 | Rich active thread cards with project chip, relative age, title, and live activity pulse | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 154 | Status badges (`Running`, `Needs Approval`, `Idle`, `Failed`, `Settled`) plus unread dot indicator | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 155 | Inline model badge and sandbox profile badge (`Strict`/`Standard`/`Relaxed`/`Custom`) per card | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 156 | Tabular token usage and estimated USD cost meter on every active card | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 157 | Linked PR status badge (`Open`, `ChecksRunning`, `ChecksPassed`, `ReviewRequired`, `Merged`, `Closed`) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 158 | One-click AI-suggested next-action button (`Approve`, `Retry`, `Open PR`, `Settle`) directly on card | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 159 | Collapsible compact **Settled** drawer at bottom of sidebar | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 160 | Background auto-settle sweep for threads inactive past configurable threshold (default 3 days) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 161 | Automatic auto-settle trigger when linked PR transitions to `Merged` or `Closed` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 162 | Instant reversible unsettle moving any settled thread back to Active on new activity | P0 | `core-agent` | In Progress | `v0.1.0` |
| 163 | Snooze presets (`1 hour`, `Tomorrow 9:00`, `Next Monday 9:00`) waking threads automatically | P0 | `core-agent` | In Progress | `v0.1.0` |
| 164 | Hover and right-click context actions (Settle/Unsettle, Snooze, Rename, Unread, Pin, Archive, Fork, Delete) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 165 | Quick filter bar (`All`, `Active`, `Needs me`, `Failed`, `Settled`, `Starred`) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 166 | Dynamic project filter chips derived from active workspaces | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 167 | Sort selector (`Recent`, `Priority`, `Status`) prioritizing `Needs Approval` and `Failed` threads | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 168 | Multi-select bulk actions (Settle, Archive, Delete, Export) with Shift/Ctrl selection | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 169 | Unified `Ctrl+K` fuzzy command palette and instant thread/action search dialog | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 170 | SQLite FTS5 full-text search across thread titles, summaries, tags, and timeline messages | P0 | `core-agent` | In Progress | `v0.1.0` |
| 171 | Keyboard-first inbox navigation (`j`/`k` move, `/` search, `N` new thread, `S` settle, `U` toggle unread) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 172 | Branch-from-any-message (`fork_from_message`) creating an independent sibling thread | P0 | `core-agent` | In Progress | `v0.1.0` |
| 173 | One-click thread export to clean Markdown or structured JSON | P1 | `core-agent` | In Progress | `v0.1.0` |
| 174 | Pin and star indicators keeping high-priority threads anchored at the top | P1 | `core-agent` | In Progress | `v0.1.0` |
| 175 | Custom user tags and optional folder labels for organizing large workspaces | P1 | `core-agent` | In Progress | `v0.1.0` |
| 176 | Full Inbox Sidebar V2 parity in native Linux Rune desktop shell (`crates/sonic-linux`) | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 177 | Chronological thread timeline interleaving messages, collapsible reasoning, tool calls, diffs, diagnostics, and approvals | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 178 | Jump-to-next-approval shortcut cycling rapidly across all waiting threads | P1 | `winui-harness` | Planned | `v0.2.0` |
| 179 | Drag-and-drop thread pinning and custom workspace tab grouping | P2 | `winui-harness` | Planned | `v0.2.0` |
| 180 | Inbox archive retention policy with automatic compaction of old settled threads | P2 | `core-agent` | Planned | `v1.0.0` |

---

## 7. Rich Composer & Context Ingestion (`181`–`210`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 181 | Multi-line adaptive composer with Markdown preview and `Enter`/`Shift+Enter` send toggle | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 182 | `@` mention picker for workspace files with fuzzy path matching | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 183 | `@` mention picker for LSP workspace symbols and functions | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 184 | `@` mention picker for installed `SKILL.md` skills | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 185 | `@` mention picker for code checkers and diagnostic groups | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 186 | `@` mention picker referencing prior inbox threads for cross-thread context | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 187 | `/` slash command menu (`/plan`, `/review`, `/fix`, `/test`, `/settle`, `/compact`, `/fork`, `/sandbox`) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 188 | Inline model switcher with capability badges (tools, vision, reasoning, local/cloud) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 189 | Inline 15-role sub-agent selector routing a prompt directly to a specialist | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 190 | Inline sandbox profile selector (`Strict`/`Standard`/`Relaxed`/`Custom`) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 191 | One-click **"What can this session do?"** effective-capabilities popover anchored to composer | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 192 | Inline autonomy mode selector (`Auto`/`Supervised`/`Manual`) and reasoning-effort picker | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 193 | Drag-and-drop and clipboard paste for PNG/JPEG screenshots and code files | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 194 | WAV voice recording / audio attachment ingestion for multimodal prompts | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 195 | Live pre-send token count and estimated USD cost preview | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 196 | Context window pressure bar warning when approaching model context limit | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 197 | Prompt draft auto-save per thread surviving app restarts | P1 | `winui-harness` | Planned | `v0.2.0` |
| 198 | Reusable prompt template library with parameterized placeholders | P2 | `core-agent` | Planned | `v0.2.0` |
| 199 | `@git:diff` and `@git:staged` dynamic context attachments | P1 | `core-agent` | Planned | `v0.2.0` |
| 200 | `@terminal:last` attaching the most recent terminal command output and exit code | P1 | `winui-harness` | Planned | `v0.2.0` |
| 201 | `@diagnostics:errors` attaching all current LSP and checker errors | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 202 | Smart large-paste folding collapsing pasted logs > 30 lines into inspectable attachment chips | P1 | `winui-harness` | Planned | `v0.2.0` |
| 203 | Up-arrow prompt history navigation inside the composer | P1 | `winui-harness` | Planned | `v0.2.0` |
| 204 | Composer full parity in Linux Rune desktop shell (`crates/sonic-linux`) | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 205 | Live URL attachment fetcher converting docs pages to compact Markdown context | P2 | `core-agent` | Planned | `v0.2.0` |
| 206 | Selection line-range syntax (`@src/lib.rs:42-95`) for surgical context pinning | P1 | `core-agent` | Planned | `v0.2.0` |
| 207 | Prompt injection risk indicator when attaching untrusted external files | P1 | `core-sandbox` | In Progress | `v0.1.0` |
| 208 | Quick-clear attachments and reset composer shortcut (`Ctrl+Shift+Backspace`) | P1 | `winui-harness` | Planned | `v0.2.0` |
| 209 | Arabic RTL bidirectional text editing inside composer while preserving LTR `@file` chips | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 210 | Voice-to-text push-to-talk dictation powered by local `gemma4a` audio encoder | P2 | `winui-harness` | Planned | `v1.0.0` |

---

## 8. Diff Viewer, Patching & Inline Editing (`211`–`240`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 211 | Virtualized side-by-side split diff viewer sustaining 120 FPS on 10k-line diffs | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 212 | Unified inline diff toggle alongside split view | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 213 | Word-level intraline character diff highlighting for surgical reviews | P1 | `winui-harness` | Planned | `v0.2.0` |
| 214 | Per-hunk accept, reject, and revert controls | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 215 | Per-file accept/reject batch bar with changed-file tree summary | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 216 | CoW overlay diff review comparing isolated overlay mutations against real workspace | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 217 | Atomic overlay promotion (`promote_overlay`) and instant zero-residue discard (`discard_overlay`) | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 218 | Turn-level checkpoint snapshots enabling one-click rollback to any prior message | P0 | `core-agent` | Implemented | `v0.1.0` |
| 219 | Syntax highlighting across Rust, C/C++/CUDA, C#, TypeScript, Python, Go, Nix, YAML, JSON, and SQL | P1 | `winui-harness` | Planned | `v0.2.0` |
| 220 | Whitespace-ignore toggle and context-line expansion (`+20 lines`) in diff viewer | P1 | `winui-harness` | Planned | `v0.2.0` |
| 221 | Inline review comment composer sending line-anchored feedback straight back to the agent | P1 | `winui-harness` | Planned | `v0.2.0` |
| 222 | Direct manual quick-edit inside diff pane for minor human tweaks before commit | P2 | `winui-harness` | Planned | `v0.2.0` |
| 223 | Conflict detection refusing stale patches if a file changed externally on disk | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 224 | Binary and image file diff preview (side-by-side PNG/SVG comparison) | P2 | `winui-harness` | Planned | `v0.2.0` |
| 225 | Patch export as standard unified `.patch` file or clipboard copy | P1 | `core-agent` | Planned | `v0.2.0` |
| 226 | Colorblind-safe diff theme tokens (`#56B4E9` additions / `#F0B429` deletions + `+`/`-` gutter glyphs) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 227 | High-contrast diff theme tokens with 100% WCAG AAA legibility | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 228 | Semantic AST-aware diff outline listing added/modified functions and structs | P2 | `core-lsp-check` | Planned | `v1.0.0` |
| 229 | Native split diff view parity in Linux Rune desktop shell (`crates/sonic-linux`) | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 230 | Multi-file search-and-replace refactor preview powered by LSP `rename` | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 231 | File-creation and file-deletion summary cards with safety confirmation on deletes | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 232 | Line-ending (`LF`/`CRLF`) and UTF-8 BOM preservation honoring `.editorconfig` | P1 | `core-sandbox` | Planned | `v0.2.0` |
| 233 | Large generated-file collapse (`Cargo.lock`, `package-lock.json`) with click-to-expand | P1 | `winui-harness` | Planned | `v0.2.0` |
| 234 | Keyboard diff stepping (`]`/`[` next/prev hunk, `a` accept, `x` reject) | P1 | `winui-harness` | Planned | `v0.2.0` |
| 235 | "Open in external editor" action (`code`, `nvim`, `zed`, `rider`) jumping to exact file and line | P1 | `winui-harness` | Planned | `v0.2.0` |
| 236 | Diff statistics pill (`+142 / -38` across `6 files`) rendered in thread header and inbox card | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 237 | Strict LTR rendering for code diffs even when application shell is in Arabic RTL mode | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 238 | Side-by-side comparison of two parallel sub-agent implementations before picking winner | P2 | `winui-harness` | Planned | `v0.2.0` |
| 239 | Auto-format changed hunks only via `sonic-checkers` before presenting diff | P2 | `core-lsp-check` | Planned | `v0.2.0` |
| 240 | Scrollbar minimap markers highlighting added, removed, and diagnostic lines | P2 | `winui-harness` | Planned | `v1.0.0` |

---

## 9. Embedded Terminal & PTY Execution (`241`–`270`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 241 | Embedded interactive Terminal view inside `SonicStudio.WinUI` | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 242 | Embedded PTY Terminal view inside `sonic-linux` Rune shell | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 243 | Shell profile selector supporting PowerShell 7 (`pwsh`), Windows PowerShell, `cmd.exe`, Git Bash, and WSL 2 | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 244 | Linux shell profile selector supporting `bash`, `zsh`, `fish`, and `nix develop` / `devenv shell` | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 245 | Async streaming stdout/stderr output with zero UI-thread blocking | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 246 | One-click process-tree kill button terminating entire Win32 Job Object / Linux process group | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 247 | Persistent per-workspace command history with fuzzy reverse search | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 248 | Safe ANSI SGR color rendering paired with dangerous OSC/escape sanitization | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 249 | Automatic exit-code badges and elapsed wall-clock timer on every command block | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 250 | One-click "Ask Sonic to fix this failure" button on non-zero exit command blocks | P1 | `winui-harness` | Planned | `v0.2.0` |
| 251 | Clickable file:line:col hyperlinks jumping straight to the diff/editor pane | P1 | `winui-harness` | Planned | `v0.2.0` |
| 252 | Windows↔WSL 2 path translation bridge (`C:\...` ↔ `/mnt/c/...`) for seamless cross-env commands | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 253 | Automatic WSL 2 installed-distro detection (`Ubuntu`, `NixOS`, `Fedora`, `Debian`) | P1 | `core-sandbox` | In Progress | `v0.1.0` |
| 254 | Multi-tab and split-pane terminal sessions bound to active git worktree | P1 | `winui-harness` | Planned | `v0.2.0` |
| 255 | Real-time secret redaction masking leaked API keys in terminal logs before display/save | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 256 | Background long-running dev-server process manager with port detection and restart | P1 | `core-sandbox` | Planned | `v0.2.0` |
| 257 | Command output search (`Ctrl+F`) with regex and match counter | P1 | `winui-harness` | Planned | `v0.2.0` |
| 258 | Configurable scrollback buffer cap with virtualized rendering for huge build logs | P1 | `winui-harness` | Planned | `v0.2.0` |
| 259 | Explicit working-directory chip showing active repo or worktree path | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 260 | Interactive stdin forwarding for prompts and CLI wizards when permitted by sandbox | P1 | `core-sandbox` | Implemented | `v0.1.0` |
| 261 | Sandboxed command dry-run preview showing exact argv, env allowlist, and confinement backend | P1 | `core-sandbox` | In Progress | `v0.1.0` |
| 262 | Copy command output as clean plain text or fenced Markdown block | P1 | `winui-harness` | Planned | `v0.2.0` |
| 263 | Live CPU and peak RAM readout per running command from Win32 Job Object / cgroup telemetry | P1 | `core-sandbox` | In Progress | `v0.1.0` |
| 264 | Automatic `devenv shell --` / `nix develop -c` wrapping when `devenv.nix` or `flake.nix` is detected | P2 | `core-sandbox` | Planned | `v0.2.0` |
| 265 | Clear-scrollback and reset terminal shortcut (`Ctrl+L`) | P1 | `winui-harness` | Planned | `v0.2.0` |
| 266 | Cascadia Code monospace rendering with configurable font size and ligature toggle | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 267 | Strict LTR orientation for terminal output when app UI is set to Arabic RTL | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 268 | Export full terminal session transcript to `.log` or attach to bug report | P2 | `winui-harness` | Planned | `v0.2.0` |
| 269 | Bell / long-command completion badge notifying user when builds > 15s finish | P2 | `winui-harness` | Planned | `v0.2.0` |
| 270 | Replayable terminal command macros pinned to project workspace | P2 | `core-agent` | Planned | `v1.0.0` |

---

## 10. Per-Session Native Sandbox & Security (`271`–`300`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 271 | Four first-class per-session sandbox profiles: `Strict`, `Standard`, `Relaxed`, and `Custom` | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 272 | Project-level `.sonic/sandbox.toml` and `.sonic/policy.toml` configuration loader/writer | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 273 | Mid-session sandbox profile switching with explicit session re-creation epoch token | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 274 | Structured `CapabilitiesReport` powering one-click "What can this session do?" inspection | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 275 | Local-only / air-gapped enforcement mode guaranteeing zero outbound network traffic | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 276 | Windows Win32 Job Object confinement (CPU quota, memory commit cap, kill-on-close, peak RAM telemetry) | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 277 | Windows AppContainer profile/capability descriptor & SID helper with truthful unprivileged fallback reporting | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 278 | Per-container Windows Firewall outbound rule spec generator | P1 | `core-sandbox` | In Progress | `v0.1.0` |
| 279 | Optional Windows Sandbox (`.wsb`) manifest generator and Hyper-V lightweight VM isolation config | P1 | `core-sandbox` | In Progress | `v0.1.0` |
| 280 | Windows Credential Manager / DPAPI encrypted secret vault (`crates/sonic-sandbox/src/vault.rs`) | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 281 | Linux namespace + cgroups v2 + seccomp-bpf confinement via `bubblewrap` (`bwrap`) builder | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 282 | Linux seccomp-bpf JSON profile generator blocking hazardous syscalls | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 283 | Linux Secret Service (`libsecret` / KWallet) encrypted secret vault interface | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 284 | Copy-on-Write / Overlay per-session workspace (`src/overlay.rs`) isolating untrusted edits | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 285 | Prompt-injection screener scoring external files, web snippets, and tool outputs with risk indicators | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 286 | Tool-output sanitizer stripping dangerous HTML/script tags and unsafe ANSI/OSC sequences | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 287 | Automatic secret redactor scrubbing OpenAI, Anthropic, GitHub PAT, AWS, Google, Bearer/JWT, and PEM keys | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 288 | Immutable JSONL hash-chained audit log (`SHA-256(prev_hash \|\| canonical_payload)`) | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 289 | Cryptographic `AuditLog::verify_chain()` detector catching tampering, truncation, or insertion | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 290 | Sandbox escape detector catching symlink/junction escapes, path traversal, env leaks, and disallowed hosts | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 291 | Desktop Sandbox Configurator view exposing profile picker, overlay controls, and audit log viewer | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 292 | Linux Rune Sandbox view parity showing `bwrap`/seccomp capabilities and live audit chain verification | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 293 | Domain-level outbound network allowlist per sandbox profile (e.g., `crates.io`, `registry.npmjs.org`) | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 294 | Environment variable allowlist preventing unintended leakage of host tokens into child shells | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 295 | Loopback-only daemon binding with per-launch IPC bearer token and strict `Origin`/`Host` validation | P0 | `core-agent` | Planned | `v0.2.0` |
| 296 | Read-only filesystem mounts for workspace config files (`.git/hooks`, `.sonic/policy.toml`) under `Strict` | P1 | `core-sandbox` | Planned | `v0.2.0` |
| 297 | Comprehensive STRIDE Threat Model documentation (`docs/THREAT_MODEL.md`) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 298 | Tamper-evident audit log export to SIEM-ready JSONL / CSV with chain root hash | P2 | `core-sandbox` | Planned | `v0.2.0` |
| 299 | Organization policy lockfile allowing enterprises to set minimum sandbox floor (`Standard` or `Strict`) | P2 | `core-sandbox` | Planned | `v1.0.0` |
| 300 | Automated sandbox escape regression test suite running on Windows and Linux CI | P0 | `core-sandbox` | In Progress | `v0.1.0` |

---

## 11. Multi-Provider Router & Local Inference (`301`–`330`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 301 | Unified `ProviderRegistry` in `crates/sonic-agent/src/providers.rs` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 302 | Built-in Sonic Local CUDA Engine provider (`http://127.0.0.1:11435` + binary IPC) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 303 | First-class Anthropic Messages API provider (streaming SSE, tool use, extended thinking, prompt caching) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 304 | First-class OpenAI Responses & Chat Completions provider (reasoning effort, vision, structured outputs) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 305 | First-class Google Gemini API provider (multimodal text/image/audio, long context) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 306 | First-class xAI Grok, Mistral, and DeepSeek API providers | P1 | `core-agent` | In Progress | `v0.1.0` |
| 307 | OpenRouter and GitHub Models aggregator providers | P1 | `core-agent` | In Progress | `v0.1.0` |
| 308 | Local runtime connectors for Ollama, LM Studio, `llama.cpp` server, and vLLM | P0 | `core-agent` | In Progress | `v0.1.0` |
| 309 | Custom OpenAI-compatible endpoint registration (self-hosted gateways, Azure OpenAI, Bedrock proxies) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 310 | Model capability matrix tracking tool calling, vision, audio, reasoning, and exact context windows | P0 | `core-agent` | In Progress | `v0.1.0` |
| 311 | Per-model input/output/cached token pricing table with real-time USD cost estimation | P0 | `core-agent` | In Progress | `v0.1.0` |
| 312 | Dynamic routing policies: `Cheapest`, `Fastest`, `BestQuality`, and `Pinned` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 313 | Automatic fallback chain failing over cleanly on HTTP 429 rate limits, 5xx errors, or timeouts | P0 | `core-agent` | In Progress | `v0.1.0` |
| 314 | Live provider health snapshot (latency ping, availability status, last error) | P0 | `core-agent` | In Progress | `v0.1.0` |
| 315 | 4-Source Local Model Browser across Hugging Face, OpenFace, PirateFace, and HuggingBay | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 316 | Resumable multi-connection GGUF/Safetensors downloader with SHA-256 verification and BitTorrent v2 magnets | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 317 | Automatic `mmproj` (vision/audio) and `mtp` (speculative draft) sidecar model discovery on disk | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 318 | Real-time GPU VRAM fit estimator predicting `GPU_ONLY` / `GPU_RAM` / `GPU_NVME` / `GPU_RAM_NVME` tier | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 319 | One-click model hot-swap loading and unloading on `sonic-server` without restarting UI | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 320 | Per-sub-agent provider tier binding (e.g. local fast model for `Scout`, frontier reasoning model for `Planner`) | P1 | `core-agent` | In Progress | `v0.1.0` |
| 321 | Air-gapped local-only toggle restricting `ProviderRegistry` strictly to loopback endpoints | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 322 | Prompt-cache hit rate tracking and savings telemetry across Anthropic/OpenAI/Sonic prefix KV | P1 | `core-agent` | Planned | `v0.2.0` |
| 323 | Per-provider rate-limit token bucket preventing burst 429 errors across parallel swarm workers | P1 | `core-agent` | Planned | `v0.2.0` |
| 324 | OS-vault-backed API key storage (`DPAPI` / `libsecret`) with zero plaintext key persistence | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 325 | Live A/B Benchmark Arena comparing two local or cloud models side-by-side on identical prompts | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 326 | Request/response wire inspector (with secrets redacted) for debugging provider tool schemas | P2 | `winui-harness` | Planned | `v0.2.0` |
| 327 | Custom HTTP proxy and enterprise CA root bundle support (`rustls-tls`) for corporate networks | P1 | `core-agent` | Planned | `v0.2.0` |
| 328 | Model quantization & context-length preset profiles saved per hardware tier | P2 | `winui-harness` | Planned | `v0.2.0` |
| 329 | Monthly spend dashboard breaking down token usage and cost by project, model, and sub-agent | P2 | `winui-harness` | Planned | `v0.2.0` |
| 330 | Zero-config mDNS / LAN peer discovery connecting to a remote Sonic GPU host on the local network | P2 | `core-agent` | Planned | `v1.0.0` |

---

## 12. Model Context Protocol (MCP) & Extensibility (`331`–`360`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 331 | Full MCP client supporting `stdio` subprocess servers (`crates/sonic-agent/src/mcp.rs`) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 332 | Full MCP client supporting Streamable HTTP and SSE remote servers | P0 | `core-agent` | Implemented | `v0.1.0` |
| 333 | Dynamic MCP `tools/list`, `resources/list`, and `prompts/list` capability discovery | P0 | `core-agent` | Implemented | `v0.1.0` |
| 334 | Per-MCP-server sandbox confinement binding `stdio` servers to session Job Object / `bwrap` profile | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 335 | Per-MCP-tool approval policies and risk tagging (read-only vs destructive external mutation) | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 336 | MCP tool-output prompt-injection screening and secret redaction pipeline | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 337 | Project `.sonic/mcp.json` and global `~/.sonic/mcp.json` configuration with interop import | P0 | `core-agent` | Implemented | `v0.1.0` |
| 338 | MCP OAuth 2.1 / PKCE browser sign-in flow with tokens stored in OS secret vault | P1 | `core-agent` | Planned | `v0.2.0` |
| 339 | MCP server health monitor with auto-restart and stderr log drawer in desktop UI | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 340 | Hot-reload TOML theme, skin, and layout engine (`crates/sonic-ext/src/theme.rs`) | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 341 | 16-node declarative WinUI/Rune UI DSL renderer (`crates/sonic-ext/src/dsl.rs`) | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 342 | Embedded Rhai scripting host (`crates/sonic-ext/src/rhai_host.rs`) with execution step limits | P0 | `core-agent` | Implemented | `v0.1.0` |
| 343 | Capability-gated `wasmtime` WASM plugin runtime (`crates/sonic-ext/src/wasm_host.rs`) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 344 | 11 first-class `ui.*` agent control tools letting agents inspect and update malleable panels | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 345 | Live file watcher hot-reloading user TOML themes, Rhai widgets, and WASM plugins (`watcher.rs`) | P1 | `core-agent` | Implemented | `v0.1.0` |
| 346 | Sonic-as-MCP-server mode exposing Sonic LSP, checkers, and local CUDA inference to external IDEs | P2 | `core-agent` | Planned | `v0.2.0` |
| 347 | Curated MCP server directory with one-click sandboxed installation templates | P2 | `winui-harness` | Planned | `v0.2.0` |
| 348 | Per-thread MCP server enable/disable overrides keeping irrelevant tool schemas out of context | P1 | `core-agent` | Planned | `v0.2.0` |
| 349 | Lazy MCP tool schema deferral loading full JSON schemas only when relevant | P1 | `core-agent` | Planned | `v0.2.0` |
| 350 | MCP resource `@` mention integration attaching remote docs/issues directly in composer | P1 | `winui-harness` | Planned | `v0.2.0` |
| 351 | Lifecycle hooks (`pre_tool`, `post_tool`, `pre_commit`, `on_settle`) configurable in `.sonic/hooks.toml` | P1 | `core-agent` | Planned | `v0.2.0` |
| 352 | Extension permission inspector showing exact capabilities requested by each WASM plugin | P1 | `winui-harness` | Planned | `v0.2.0` |
| 353 | Custom slash-command registration via Rhai scripts or `SKILL.md` bindings | P1 | `core-agent` | Planned | `v0.2.0` |
| 354 | Webhook trigger receiver (loopback/tunnel opt-in) launching scoped review threads on CI failures | P2 | `core-agent` | Planned | `v1.0.0` |
| 355 | Extension crash circuit-breaker isolating misbehaving Rhai/WASM panels from core shell | P1 | `core-agent` | Implemented | `v0.1.0` |
| 356 | Declarative JSON schema validation for `.sonic/*.toml` and `.sonic/*.json` config files | P1 | `brand-docs` | Planned | `v0.2.0` |
| 357 | Starter Rhai widget and sample WASM plugin templates shipped in `presets/` | P1 | `core-agent` | Implemented | `v0.1.0` |
| 358 | Plugin signing & SHA-256 lockfile verification for community WASM extensions | P2 | `core-sandbox` | Planned | `v1.0.0` |
| 359 | Headless MCP smoke test harness verifying server handshake and tool schemas in CI | P2 | `core-agent` | Planned | `v0.2.0` |
| 360 | Bidirectional MCP sampling support letting MCP servers request local Sonic completions safely | P2 | `core-agent` | Planned | `v1.0.0` |

---

## 13. Layered Memory, Context DAG & Recall (`361`–`390`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 361 | Hermes-style layered memory architecture (`MEMORY.md` project memory + `USER.md` user preferences) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 362 | Hybrid SQLite FTS5 keyword + semantic vector recall (`crates/sonic-agent/src/memory.rs`) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 363 | 8-Bucket Visual Context Manager breaking down system, memory, skills, files, diffs, tools, history, and reasoning tokens | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 364 | Context DAG supporting non-destructive branching, pinning, and pruning of context nodes | P0 | `core-agent` | Implemented | `v0.1.0` |
| 365 | One-click smart context compaction summarizing stale tool traces while preserving pinned decisions | P0 | `core-agent` | Implemented | `v0.1.0` |
| 366 | Automatic compaction trigger when context fill crosses configurable threshold (default 80%) | P1 | `core-agent` | Implemented | `v0.1.0` |
| 367 | Turn-level memory checkpointing and diffable `MEMORY.md` editor inside desktop Memory View | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 368 | Explicit memory provenance tagging every recalled fact with source thread ID and timestamp | P1 | `core-agent` | Planned | `v0.2.0` |
| 369 | Forget / redact memory command purging specific facts from both Markdown and SQLite FTS5/vector tables | P0 | `core-agent` | Implemented | `v0.1.0` |
| 370 | Cross-session NVMe prefix KV cache persistence on Sonic CUDA engine (`POST /sonic/v1/kv/save`) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 371 | Per-project isolated memory databases preventing cross-client confidentiality bleed | P0 | `core-agent` | Implemented | `v0.1.0` |
| 372 | Automatic architecture & convention distillation from merged PRs into `MEMORY.md` | P2 | `core-agent` | Planned | `v0.2.0` |
| 373 | Memory staleness detector flagging outdated facts when referenced files are deleted or refactored | P2 | `core-agent` | Planned | `v0.2.0` |
| 374 | Visual token budget slider reallocating context cap between code files and chat history | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 375 | Pin-to-context toggle keeping critical specs/ADRs immune to compaction | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 376 | Local embedding generation via `sonic-server` `/v1/embeddings` for 100% offline semantic recall | P1 | `core-agent` | Implemented | `v0.1.0` |
| 377 | Export and import memory snapshots as portable Markdown + JSON bundles | P1 | `core-agent` | Planned | `v0.2.0` |
| 378 | Memory inspection drawer showing exact memories injected into each turn | P1 | `winui-harness` | Planned | `v0.2.0` |
| 379 | Ephemeral "Incognito Thread" mode disabling memory reads and writes for sensitive sessions | P1 | `core-agent` | Planned | `v0.2.0` |
| 380 | Duplicate-memory consolidation pass deduplicating overlapping facts nightly | P2 | `core-agent` | Planned | `v0.2.0` |
| 381 | Codebase symbol index cache accelerating `Scout` sub-agent context retrieval | P1 | `core-lsp-check` | Planned | `v0.2.0` |
| 382 | Context diff visualizer showing exactly which tokens were added or dropped after compaction | P2 | `winui-harness` | Planned | `v0.2.0` |
| 383 | Team-shared read-only repo memory (`docs/MEMORY_TEAM.md`) layered cleanly beneath personal memory | P2 | `core-agent` | Planned | `v0.2.0` |
| 384 | Automatic redaction check blocking secrets from ever being persisted into `MEMORY.md` or SQLite | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 385 | Per-bucket token ceiling warnings highlighting runaway MCP or terminal tool outputs | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 386 | Context replay export creating standalone reproducible eval fixtures from any thread turn | P2 | `core-agent` | Planned | `v1.0.0` |
| 387 | Fast local BM25 + reciprocal rank fusion tuning for code-identifier queries | P1 | `core-agent` | Implemented | `v0.1.0` |
| 388 | Memory view parity in Linux Rune desktop shell (`crates/sonic-linux`) | P1 | `linux-rune` | Planned | `v0.2.0` |
| 389 | Multi-modal attachment thumbnail caching in SQLite blob store with LRU disk cap | P2 | `core-agent` | Planned | `v0.2.0` |
| 390 | Context DAG minimap visualizing forked branches and checkpoint ancestors | P2 | `winui-harness` | Planned | `v1.0.0` |

---

## 14. Git, Worktrees & Pull Request Workflows (`391`–`420`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 391 | First-class isolated Git Worktree manager (`crates/sonic-agent/src/worktree.rs`) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 392 | One-click worktree creation per parallel agent thread under `.worktrees/<branch>` | P0 | `core-agent` | Implemented | `v0.1.0` |
| 393 | Automatic `.git/info/exclude` protection keeping `.worktrees/` out of tracked diffs | P0 | `core-agent` | Implemented | `v0.1.0` |
| 394 | Live Git status badge (branch, dirty count, ahead/behind, staged/unstaged) per workspace | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 395 | One-click worktree merge, cherry-pick, or clean worktree teardown after review | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 396 | Linked GitHub PR tracking syncing `pr_number` and `pr_state` directly onto Inbox cards | P0 | `core-agent` | In Progress | `v0.1.0` |
| 397 | Automatic thread settle the moment a linked PR is merged or closed | P0 | `core-agent` | In Progress | `v0.1.0` |
| 398 | AI-drafted conventional commit messages and structured PR descriptions (`GitHand` sub-agent) | P1 | `core-agent` | In Progress | `v0.1.0` |
| 399 | GitHub CLI (`gh`) integration for opening PRs, inspecting CI checks, and reading review comments | P1 | `core-agent` | Planned | `v0.2.0` |
| 400 | Interactive hunk-level staging (`git add -p` equivalent) directly inside split diff view | P1 | `winui-harness` | Planned | `v0.2.0` |
| 401 | Guardrail preventing destructive git commands (`push --force`, `reset --hard`, `clean -fd`) without explicit confirmation | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 402 | Zero unprompted `git push`: pushes require explicit user trigger or approval | P0 | `core-sandbox` | Implemented | `v0.1.0` |
| 403 | Preserve unrelated dirty working-tree edits by isolating agent mutations inside worktrees or CoW overlay | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 404 | Visual merge-conflict resolver with 3-way base/ours/theirs preview and AI assist | P2 | `winui-harness` | Planned | `v0.2.0` |
| 405 | Branch switcher and recent commits log drawer inside Worktrees view | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 406 | One-click "Review PR / Diff since merge-base" launching `Reviewer` + `SecurityAuditor` in parallel | P1 | `core-agent` | Planned | `v0.2.0` |
| 407 | Automated PR CI failure triage pulling failed GitHub Actions logs into a `BuildFixer` thread | P2 | `core-agent` | Planned | `v0.2.0` |
| 408 | Git stash manager (save, inspect diff, pop, drop) integrated into workspace bar | P2 | `winui-harness` | Planned | `v0.2.0` |
| 409 | Worktree disk-usage monitor warning about stale or orphaned worktrees | P1 | `core-agent` | Planned | `v0.2.0` |
| 410 | Signed commit support (`git commit -S` via GPG or SSH signing key) | P1 | `core-agent` | Planned | `v0.2.0` |
| 411 | Git blame annotations on diff lines revealing author, commit SHA, and PR context | P2 | `winui-harness` | Planned | `v0.2.0` |
| 412 | Submodule and monorepo sparse-checkout awareness in worktree provisioning | P2 | `core-agent` | Planned | `v1.0.0` |
| 413 | Pre-push checklist verifying local tests, `clippy`/`ruff`, and `gitleaks` before push | P1 | `core-lsp-check` | Planned | `v0.2.0` |
| 414 | Worktree & Split Diff view parity in Linux Rune shell (`crates/sonic-linux`) | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 415 | Automated changelog entry drafting from merged PR titles and roadmap IDs | P2 | `core-agent` | Planned | `v0.2.0` |
| 416 | Git bisect assistant automating regression discovery with a user-supplied test command | P2 | `core-agent` | Planned | `v1.0.0` |
| 417 | Stacked-PR branch dependency tracker visualizing child worktree rebase order | P2 | `winui-harness` | Planned | `v1.0.0` |
| 418 | One-click "Open PR in Browser" action on Inbox card and thread header | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 419 | Post-merge branch cleanup prompt offering to delete merged local branch and worktree | P1 | `winui-harness` | Planned | `v0.2.0` |
| 420 | GitLab and Forgejo/Gitea PR status provider adapters alongside GitHub | P2 | `core-agent` | Planned | `v1.0.0` |

---

## 15. Testing, Telemetry & Diagnostics (`421`–`450`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 421 | `sonic doctor --json` system health check probing OS, GPU/CUDA, sandbox backend, LSPs, checkers, and daemon ports | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 422 | `sonic bench --json --check-budgets` automated performance & regression gate used in CI | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 423 | 60 Hz real-time Engine Telemetry view (prefill/decode tok/s, VRAM/RAM/NVMe tiering, KV occupancy, MTP accept rate) | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 424 | DirectComposition hardware-accelerated sparklines in `SonicStudio.WinUI` | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 425 | Cold-start timing instrumentation displayed in Settings Hub (`< 1000 ms` budget) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 426 | Structured `tracing` logs with JSONL rotation and automatic secret redaction | P0 | `core-agent` | Implemented | `v0.1.0` |
| 427 | Rust workspace unit & integration test suite (`cargo test --workspace`) across all crates | P0 | `core-agent` | In Progress | `v0.1.0` |
| 428 | `.NET 10` xUnit test suite (`SonicStudio.Tests`) covering Inbox, Localization, Swarm, Diagnostics, Catalog, and DSL | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 429 | Linux Rune `--headless-check` self-test validating themes, inbox model, tokens, and UI state without a display | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 430 | CUDA GPU kernel unit test suite (`sonic_tests.exe`) verifying exact greedy token parity | P0 | `core-agent` | Implemented | `v0.1.0` |
| 431 | `BuildFixer` automated test-and-repair loop running project test runners (`cargo test`, `dotnet test`, `pytest`, `bun test`) | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 432 | Structured test-failure parser extracting failing test names, assertions, and stack traces into timeline cards | P1 | `core-lsp-check` | Planned | `v0.2.0` |
| 433 | Flaky-test detector re-running failing tests in isolation to separate regressions from flakes | P2 | `core-agent` | Planned | `v0.2.0` |
| 434 | Built-in skill trigger eval suite (`evaluate_skill_triggers`) measuring false-positive and recall scores | P1 | `core-agent` | In Progress | `v0.1.0` |
| 435 | LSP latency and memory diagnostics inspector inside Diagnostics View | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 436 | Content-hash checker cache hit-rate telemetry proving sub-second re-check speed | P1 | `core-lsp-check` | In Progress | `v0.1.0` |
| 437 | One-click sanitized diagnostic bundle exporter (redacted logs + `sonic doctor` + versions) for bug reports | P1 | `winui-harness` | Planned | `v0.2.0` |
| 438 | Crash dump minidump capture with opt-in local inspection (zero unsolicited telemetry upload) | P1 | `winui-harness` | Planned | `v0.2.0` |
| 439 | Zero-telemetry-by-default privacy guarantee: Sonic never phones home analytics | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 440 | OpenTelemetry (OTLP) opt-in local exporter for teams monitoring self-hosted agent fleets | P2 | `core-agent` | Planned | `v1.0.0` |
| 441 | Automated UI visual regression screenshot harness for WinUI 3 and Linux Rune headless frames | P2 | `linux-rune` | Planned | `v0.2.0` |
| 442 | Memory-leak soak test runner validating flat RSS across 1,000 streamed agent turns | P1 | `core-agent` | Planned | `v0.2.0` |
| 443 | Containerized Debian Stable & Fedora Stable post-install smoke test suite in CI | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 444 | Live daemon connection health indicator (`sonic-agentd :11436`, `sonic-server :11435`) in status bar | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 445 | Interactive IPC binary protocol latency histogram (`\\.\pipe\sonic-ipc` / `/tmp/sonic-ipc.sock`) | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 446 | Automated coverage-diff reporter flagging newly added lines lacking test coverage | P2 | `core-lsp-check` | Planned | `v0.2.0` |
| 447 | End-to-end mocked-provider agent eval suite running deterministically in offline CI | P1 | `core-agent` | Planned | `v0.2.0` |
| 448 | Per-thread execution timeline waterfall (LLM TTFT, decode duration, tool latency, checker latency) | P2 | `winui-harness` | Planned | `v0.2.0` |
| 449 | Hardware thermal & GPU power throttling warning banner during sustained local CUDA inference | P2 | `winui-harness` | Planned | `v0.2.0` |
| 450 | Interactive "Copy System Info" button for GitHub bug reports | P1 | `winui-harness` | Planned | `v0.2.0` |

---

## 16. Native Windows 11 WinUI 3 & Linux Rune UI (`451`–`480`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 451 | Native Windows 11 `.NET 10` + `Microsoft.WindowsAppSDK 1.8` WinUI 3 shell (`SonicStudio.WinUI`) | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 452 | Authentic Windows 11 `MicaBackdrop` with custom dark charcoal + cyan title bar and Sonic geometric mark | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 453 | Native Linux GPU-rendered desktop shell (`crates/sonic-linux`) built on `anomalyco/rune` | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 454 | Zero-warning `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` C# build discipline | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 455 | 60 Hz `TokenStreamCoalescer` preventing UI layout thrashing during 400+ tok/s speculative bursts | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 456 | `sonic://` URI protocol activation opening specific threads, skills, or repos directly in desktop shell | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 457 | `.sonic` workspace file association launching Sonic directly into the linked project | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 458 | Windows Explorer "Open in Sonic" folder context menu registered by WiX v4 MSI installer | P1 | `packaging-ci` | In Progress | `v0.1.0` |
| 459 | System tray presence with live status icons (`tray-idle`, `tray-running`, `tray-attention`) | P1 | `brand-docs` | Implemented | `v0.1.0` |
| 460 | Multi-resolution Windows `sonic.ico` (16–256 px) and desktop icon set (`sonic-16..512.png`) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 461 | Linux FreeDesktop `.desktop` launcher entry with Wayland/Vulkan GPU auto-selection | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 462 | Resizable 3-pane desktop layout (Inbox Sidebar V2, Active Thread/Workspace, Collapsible Inspector) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 463 | Multi-window support opening a secondary repository or diff viewer on a second monitor | P2 | `winui-harness` | Planned | `v0.2.0` |
| 464 | Native Windows Snap Layouts and Snap Groups compatibility on custom title bar | P1 | `winui-harness` | Planned | `v0.2.0` |
| 465 | Windows Taskbar Jump List exposing pinned threads and recent repositories | P2 | `winui-harness` | Planned | `v0.2.0` |
| 466 | Windows Taskbar progress overlay showing live model downloads or swarm progress | P2 | `winui-harness` | Planned | `v0.2.0` |
| 467 | Full keyboard-only accessibility across every view with visible high-contrast focus rings | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 468 | Windows UI Automation (`AutomationProperties.Name` / `LiveSetting`) for screen reader support | P1 | `winui-harness` | Planned | `v0.2.0` |
| 469 | HiDPI per-monitor DPI scaling (100%–250%) with razor-sharp vector SVG/icon rendering | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 470 | Linux Wayland fractional scaling and X11 fallback via Rune windowing layer | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 471 | Zero-chrome Focus / Zen mode hiding sidebar and inspector with a single shortcut (`Ctrl+\`) | P1 | `winui-harness` | Planned | `v0.2.0` |
| 472 | Global summon hotkey (`Alt+Space` configurable) bringing Sonic command palette to front | P2 | `winui-harness` | Planned | `v0.2.0` |
| 473 | Smooth 120 Hz scroll physics and virtualized list recycling for 5,000+ thread inboxes | P1 | `winui-harness` | Planned | `v0.2.0` |
| 474 | Native OS file and folder picker dialogs (`StorageFolder` / XDG Desktop Portal) | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 475 | Automatic window position, size, and pane-width persistence across launches | P1 | `winui-harness` | Planned | `v0.2.0` |
| 476 | Empty-state onboarding cards guiding first repo open, model load, or `skills.sh` browse | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 477 | Inline Markdown renderer with syntax-highlighted fenced code blocks and one-click copy | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 478 | Collapsible tool-call and thinking/reasoning blocks keeping timelines calm and scannable | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 479 | Drag-and-drop workspace folder onto Sonic window to spin up a new project thread immediately | P1 | `winui-harness` | Planned | `v0.2.0` |
| 480 | Unified command palette (`Ctrl+K`) parity in Linux Rune desktop shell | P0 | `linux-rune` | In Progress | `v0.1.0` |

---

## 17. Settings, Theming, Accessibility & RTL Localization (`481`–`510`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 481 | Searchable Settings Hub consolidating preferences across Inbox, Sandbox, Providers, LSP, Checkers, UI, and Shortcuts | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 482 | Machine-readable design token catalog (`design/tokens.json`) as single source of truth | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 483 | Sonic Dark theme (`#0B0F17` charcoal, `#0A1628` deep sonic blue, `#00D4FF` electric cyan) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 484 | Sonic Light theme (`#F6F9FC` canvas, `#0A1628` ink, `#006B8F` WCAG AA cyan) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 485 | Windows High Contrast theme (`#000000` / `#FFFFFF` / `#00E5FF` / `#FFFF00` focus) exceeding WCAG AAA | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 486 | Colorblind-safe theme (Okabe-Ito derived palette safe for deuteranopia, protanopia, and tritanopia) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 487 | Verified WCAG 2.1 AA/AAA contrast compliance across every foreground/background token pair | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 488 | Complete English (`Strings/en-US/Resources.resw`) WinUI 3 localization catalog | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 489 | Complete Arabic (`Strings/ar-SA/Resources.resw`) WinUI 3 localization catalog | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 490 | Live runtime `FlowDirection.RightToLeft` mirroring in `SonicStudio.WinUI` with zero app restart | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 491 | Bilingual EN / Arabic RTL locale switcher parity in Linux Rune shell (`crates/sonic-linux`) | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 492 | Strict LTR isolation for code blocks, diffs, file paths, and terminal panes under RTL UI | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 493 | Automatic OS theme sync (`Follow System`) reacting immediately to Windows/Linux dark-mode toggles | P1 | `winui-harness` | Planned | `v0.2.0` |
| 494 | Respect OS `prefers-reduced-motion` / `UISettings.AnimationsEnabled` clamping animations `<= 80 ms` | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 495 | Non-color-only status invariant pairing every badge with a distinct glyph and label | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 496 | Configurable Inbox auto-settle inactivity threshold (1–30 days, default 3 days) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 497 | Interactive Keyboard Shortcut Map viewer inside Settings Hub | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 498 | Custom keybinding remapping with conflict detection (`keybindings.toml`) | P2 | `winui-harness` | Planned | `v0.2.0` |
| 499 | Configurable UI density mode (`Compact`, `Comfortable`, `Spacious`) | P1 | `winui-harness` | Planned | `v0.2.0` |
| 500 | Configurable UI and monospace font family + zoom scaling (`80%`–`160%`) | P1 | `winui-harness` | Planned | `v0.2.0` |
| 501 | Hot-reload custom user TOML themes stored in `~/.sonic/themes/` | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 502 | Settings export/import as a clean declarative TOML file (secrets excluded) | P1 | `core-agent` | Planned | `v0.2.0` |
| 503 | Per-workspace settings overrides (`.sonic/settings.toml`) layered cleanly over user defaults | P1 | `core-agent` | Planned | `v0.2.0` |
| 504 | Brand identity guide (`BRANDING.md`) documenting voice, logo usage, type ramp, and contrast ratios | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 505 | Directional icon mirroring (chevrons, send arrow, sidebar collapse) in RTL layouts | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 506 | Additional community locales (French, German, Spanish, Japanese, Chinese) via `.resw` / Fluent files | P2 | `winui-harness` | Planned | `v1.0.0` |
| 507 | High-legibility dyslexia-friendly font preset option | P2 | `brand-docs` | Planned | `v1.0.0` |
| 508 | Sound-cue toggle (off by default) with subtle chime on approval request or build completion | P2 | `winui-harness` | Planned | `v0.2.0` |
| 509 | Notification quiet-hours schedule muting desktop toasts outside work hours | P2 | `winui-harness` | Planned | `v0.2.0` |
| 510 | Reset-to-defaults safeguard per settings section with confirmation prompt | P1 | `winui-harness` | Planned | `v0.2.0` |

---

## 18. Cross-Platform Packaging, Signing & CI/CD (`511`–`540`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 511 | GitHub Actions CI pipeline (`.github/workflows/ci.yml`) running parallel Rust, WinUI 3, security, benchmark, and packaging jobs | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 512 | Automated Release pipeline (`.github/workflows/release.yml`) triggered on `v*` tags publishing all desktop artifacts | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 513 | Dedicated self-hosted / manual CUDA GPU benchmark workflow (`.github/workflows/cuda-bench.yml`) | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 514 | Windows MSIX packaging (`packaging/windows/Package.appxmanifest` + `makeappx`) with `sonic://` & `.sonic` hooks | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 515 | Windows MSIX auto-update manifest (`AppInstaller.appinstaller`) pointing to GitHub Releases | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 516 | Windows WiX v4 MSI installer (`packaging/windows/Sonic.wxs`) with per-user install, shortcuts, Explorer context menu, and clean uninstall | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 517 | Unified Windows packaging script (`packaging/windows/build-windows-packages.ps1`) producing MSIX, MSI, and SHA-256 sums | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 518 | Windows Winget manifest suite (`Sonic.Sonic.yaml`, `.installer.yaml`, `.locale.en-US.yaml`) | P1 | `packaging-ci` | In Progress | `v0.1.0` |
| 519 | Windows Chocolatey package (`sonic.nuspec` + `chocolateyinstall.ps1`) | P1 | `packaging-ci` | In Progress | `v0.1.0` |
| 520 | Debian Stable `.deb` packaging (`packaging/debian/nfpm-deb.yaml`, `control`, `rules`, `changelog`, `copyright`, `sonic.1`, `postinst`) | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 521 | Clean `debian:stable` Docker container post-install CI smoke test (`apt-get install`, `sonic --version`, `doctor`, `sonic-linux --headless-check`) | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 522 | Fedora Stable `.rpm` packaging (`packaging/fedora/nfpm-rpm.yaml`, `sonic.spec`, `sonic.desktop`, `SELINUX.md`) | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 523 | Clean `fedora:latest` Docker container post-install CI smoke test (`dnf install`, `sonic --version`, `doctor`, `sonic-linux --headless-check`) | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 524 | Self-contained root NixOS flake (`flake.nix`) exposing `packages.sonic`, `packages.sonic-desktop`, `apps.sonic`, and `devShells.default` | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 525 | Declarative NixOS module (`packaging/nix/nixos-module.nix`) exposing `programs.sonic` and `services.sonic` | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 526 | Declarative Home Manager module (`packaging/nix/home-manager-module.nix`) | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 527 | Nix CI verification job (`nix flake check` + `nix build .#sonic`) with Magic Nix Cache | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 528 | Windows Authenticode signing guide & hooks for Azure Trusted Signing, EV PFX, and local self-signed dev flow (`docs/SIGNING.md`) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 529 | Linux GPG signing and SHA-256 verification workflow documented and wired for releases | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 530 | CycloneDX SBOM generation (`anchore/sbom-action`) attached to every release | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 531 | GitHub Artifact Attestation / SLSA build provenance (`actions/attest-build-provenance`) on releases | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 532 | Automated `gitleaks` secrets scanning in CI preventing accidental credential commits | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 533 | Repository MIT `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, and `.editorconfig` | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 534 | GitHub governance templates (`CODEOWNERS`, `PULL_REQUEST_TEMPLATE.md`, `bug_report.yml`, `feature_request.yml`) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 535 | Six foundational Architecture Decision Records (`docs/adr/0001`–`0006`) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 536 | Complete NixOS user & contributor guide (`docs/NIXOS.md`) | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 537 | Portable Windows `.zip` release bundle for air-gapped or non-admin environments | P1 | `packaging-ci` | In Progress | `v0.1.0` |
| 538 | Automated APT and DNF repository metadata publishing on GitHub Pages / release CDN | P2 | `packaging-ci` | Planned | `v0.2.0` |
| 539 | `arm64` native Windows 11 and Linux `aarch64` release binary matrix | P2 | `packaging-ci` | Planned | `v0.2.0` |
| 540 | In-app update notifier verifying SHA-256 + signature before launching MSIX/package update | P2 | `winui-harness` | Planned | `v0.2.0` |

---

## 19. Performance, CUDA Engine & Resource Budgets (`541`–`570`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 541 | Zero-dependency CUDA C++20/23 local inference engine (`engine/`) targeting NVIDIA `sm_89` (CUDA 13.5+) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 542 | Full Gemma 4 E4B math parity (`gemma4` PLE, 18 shared KV layers, proportional NeoX RoPE, softcapping) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 543 | Native multimodal `gemma4v` vision (34.1 ms / 224 px) and `gemma4a` audio Conformer (15.0 ms / 2.0 s WAV) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 544 | Load-time repacked `SuperTileQ4K` / `SuperTileQ6K` single-stream 64B-aligned MMA kernels | P0 | `core-agent` | Implemented | `v0.1.0` |
| 545 | `cublasLtMatmul` `sm_89` FP8 E4M3 prefill sustaining `7,311+ tok/s` (`pp2048`) on RTX 4060 8 GB | P0 | `core-agent` | Implemented | `v0.1.0` |
| 546 | Fused zero-logits-write greedy argmax LM head reducing decode memory traffic | P0 | `core-agent` | Implemented | `v0.1.0` |
| 547 | Deep EAGLE-2 `16k10` confidence-allocated MTP tree (`M=16`) hitting `283.9 tok/s` (100% exact) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 548 | Lossless Hybrid Suffix+Tree speculation reaching `433–521 tok/s` on code-edit & summarization | P0 | `core-agent` | Implemented | `v0.1.0` |
| 549 | Continuous batched multi-agent local decode (`B=1..16`) scaling to `930.2 agg tok/s` | P0 | `core-agent` | Implemented | `v0.1.0` |
| 550 | Unified 3-tier memory planner (`AUTO`, `GPU_ONLY`, `GPU_RAM`, `GPU_NVME`, `GPU_RAM_NVME`) | P0 | `core-agent` | Implemented | `v0.1.0` |
| 551 | 4 KiB-aligned direct NVMe streaming (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`) at `2.96 GB/s` with 0 MiB permanent RAM | P0 | `core-agent` | Implemented | `v0.1.0` |
| 552 | GPU-side PureLRU paged KV cache supporting `F16`, `FP8_E4M3`, and `Q8_0` quantization | P0 | `core-agent` | Implemented | `v0.1.0` |
| 553 | Generic GGUF v2/v3 + sharded Safetensors loader for Llama 2/3, Qwen 2/3, Mistral, and DeepSeek/MoE | P0 | `core-agent` | Implemented | `v0.1.0` |
| 554 | Isolated `sonic-server` process + binary named-pipe/Unix-socket IPC preventing GPU spikes from dropping UI frames | P0 | `core-agent` | Implemented | `v0.1.0` |
| 555 | Desktop cold-start performance budget enforced at `< 1000 ms` on Windows 11 and Linux | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 556 | Idle desktop UI memory budget `< 120 MiB` RSS (zero Electron/Chromium bloat) | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 557 | 120 FPS sustained frame pacing across Inbox scrolling, token streaming, and split diffs | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 558 | Sub-10 ms local fuzzy command palette search across 5,000+ inbox threads and workspace files | P1 | `core-agent` | In Progress | `v0.1.0` |
| 559 | Parallel checker cache hits resolving in `< 25 ms` on unchanged files | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 560 | Zero-allocation per-frame UI hot paths in `SonicStudio.WinUI` and `sonic-linux` | P1 | `winui-harness` | In Progress | `v0.1.0` |
| 561 | Background SQLite WAL incremental checkpointing preventing main-thread write stalls | P0 | `core-agent` | In Progress | `v0.1.0` |
| 562 | Adaptive power-saver mode pausing non-essential background indexing on laptop battery | P2 | `winui-harness` | Planned | `v0.2.0` |
| 563 | CUDA Graph capture across dynamic paged KV decode lengths | P1 | `core-agent` | Implemented | `v0.1.0` |
| 564 | Multi-GPU tensor-parallel local inference across 2+ NVIDIA GPUs | P2 | `core-agent` | Planned | `v1.0.0` |
| 565 | Blackwell (`sm_100` / `sm_120`) FP4/FP8 kernel specialization alongside Ada `sm_89` | P2 | `core-agent` | Planned | `v1.0.0` |
| 566 | Vulkan / ROCm compute backend option for non-NVIDIA local GPU acceleration | P2 | `core-agent` | Planned | `v1.0.0` |
| 567 | Prefill row pruning across shared-KV layers cutting prompt-eval FLOPs by ~40% | P0 | `core-agent` | Implemented | `v0.1.0` |
| 568 | `docs/BENCHMARKS.md` and `docs/OPTIMIZATION_LOG.md` reproducible methodology & negative-experiment log | P0 | `brand-docs` | Implemented | `v0.1.0` |
| 569 | CPU thread-pool affinity tuning keeping UI compositor cores isolated from parallel checkers | P2 | `core-lsp-check` | Planned | `v0.2.0` |
| 570 | Instant daemon warm-reconnect restoring active SSE streams in `< 100 ms` on GUI relaunch | P1 | `winui-harness` | Planned | `v0.2.0` |

---

## 20. Differentiators & Malleable Studio (`571`–`600`)

| ID | Feature | Tier | Swarm Owner | Status | Target Milestone |
|---|---|---|---|---|---|
| 571 | Malleable UI Studio allowing users and agents to live-author custom WinUI/Rune panels via declarative DSL | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 572 | Agent-controllable workspace (`ui.*` tools) opening diffs, switching views, and spawning telemetry widgets programmatically | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 573 | Dual-native desktop craft: authentic Windows 11 WinUI 3 + authentic Linux `anomalyco/rune` GPU shell sharing one Rust core | P0 | `linux-rune` | In Progress | `v0.1.0` |
| 574 | Built-in sub-second local CUDA engine running 400+ tok/s speculative code edits offline with zero API bills | P0 | `core-agent` | Implemented | `v0.1.0` |
| 575 | True zero-Docker per-session native OS sandbox + CoW overlay + cryptographic SHA-256 audit chain | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 576 | One-click "What can this session do?" live effective-capabilities truth popover | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 577 | Native Rust `skills.sh` / `agentskills.io` parity with pre-install Trust Report and SHA-256 `skills-lock.json` | P0 | `core-agent` | In Progress | `v0.1.0` |
| 578 | 15 built-in specialist sub-agents with Debate Mode (`Implementer` vs `Reviewer` + Judge) and Consensus voting | P0 | `core-agent` | In Progress | `v0.1.0` |
| 579 | Flat Inbox Sidebar V2 with reversible 3-day / PR-merge auto-settle and AI-suggested next actions | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 580 | First-class English + Arabic RTL (`ar-SA`) native desktop coding harness with strict LTR code isolation | P0 | `winui-harness` | In Progress | `v0.1.0` |
| 581 | All-in-one managed 18-LSP + 30-checker engine feeding unified diagnostics directly into `BuildFixerLoop` | P0 | `core-lsp-check` | In Progress | `v0.1.0` |
| 582 | Live side-by-side Model A/B Benchmark Arena measuring latency, throughput, and output quality locally | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 583 | Continuous batched multi-agent decode running 4–16 local sub-agents concurrently on a single 8 GB GPU | P0 | `core-agent` | Implemented | `v0.1.0` |
| 584 | Automatic Skill Distillation turning solved debugging sessions into portable `SKILL.md` assets | P1 | `core-agent` | Implemented | `v0.1.0` |
| 585 | 4-Source local model hub with BitTorrent v2 magnet downloads and automatic `mmproj`/`mtp` pairing | P1 | `winui-harness` | Implemented | `v0.1.0` |
| 586 | Local cron automations running scheduled repo audits, dependency checks, and nightly memory distillation | P1 | `core-agent` | Implemented | `v0.1.0` |
| 587 | Zero-RAM-bloat direct NVMe weight & KV streaming enabling oversized models on 8 GB laptops | P1 | `core-agent` | Implemented | `v0.1.0` |
| 588 | Air-gapped enterprise mode (local CUDA + local embeddings + local LSP/checkers + `Strict` sandbox) with zero cloud calls | P0 | `core-sandbox` | In Progress | `v0.1.0` |
| 589 | Cross-agent skill interop bridging `.sonic`, `.agents`, `.claude`, `.cursor`, `.github`, `.gemini`, and `opencode` seamlessly | P0 | `core-agent` | In Progress | `v0.1.0` |
| 590 | Native NixOS flake + `programs.sonic`/`services.sonic` + Home Manager declarative workstation deployment | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 591 | Instant CoW overlay "Try Safely" button letting developers test risky refactors with zero git/disk risk | P1 | `core-sandbox` | In Progress | `v0.1.0` |
| 592 | Visual 8-Bucket Context Manager exposing exact token allocation instead of opaque black-box prompts | P0 | `winui-harness` | Implemented | `v0.1.0` |
| 593 | Interactive session time-travel stepping backward/forward across checkpoints, diffs, and memory snapshots | P2 | `winui-harness` | Planned | `v0.2.0` |
| 594 | Multi-repo workspace dashboard tracking active agent threads across microservices simultaneously | P2 | `winui-harness` | Planned | `v0.2.0` |
| 595 | Custom Rhai + WASM community studio preset gallery (specialized dashboards for Rust, CUDA, Unity, Nix) | P2 | `winui-harness` | Planned | `v0.2.0` |
| 596 | Hardware-verified supply-chain trust badges on every release (Authenticode + GPG + CycloneDX + SLSA) | P0 | `packaging-ci` | In Progress | `v0.1.0` |
| 597 | Voice-driven hands-free code review powered by local 15 ms `gemma4a` audio encoding | P2 | `winui-harness` | Planned | `v1.0.0` |
| 598 | Collaborative read-only live session viewer sharing a local worktree review over encrypted LAN peer link | P2 | `core-agent` | Planned | `v1.0.0` |
| 599 | Built-in architecture drift detector comparing codebase changes against `docs/adr/` decisions | P2 | `core-agent` | Planned | `v1.0.0` |
| 600 | Self-hosting "Sonic builds Sonic" workflow where Sonic's 7-role swarm verifies, benchmarks, and packages Sonic releases end-to-end | P0 | `brand-docs` | In Progress | `v0.1.0` |
