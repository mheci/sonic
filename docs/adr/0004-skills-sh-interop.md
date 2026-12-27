# ADR-0004: `agentskills.io` `SKILL.md` Standard & `skills.sh` CLI Interoperability

- **Status**: Accepted
- **Date**: 2026-12-27
- **Deciders**: Sonic Core Team

## Context

Developers increasingly maintain reusable procedural instructions, scripts, and domain checklists across multiple coding agents (Claude Code, Cursor, GitHub Copilot, Gemini CLI, OpenCode, and Codex). Inventing a proprietary Sonic-only prompt plugin format would force teams to duplicate skills and lock them out of the open `skills.sh` ecosystem.

## Decision

Adopt the open **`agentskills.io` `SKILL.md` specification** and full **`skills.sh` / `npx skills` CLI parity** natively inside `crates/sonic-agent` (with zero Node.js runtime dependency):

1. **Canonical Roots & Multi-Agent Interop**:
   - Canonical Sonic locations: `.sonic/skills/` (project) and `~/.sonic/skills/` (global).
   - Built-in interop discovery and sync across project roots (`.agents/skills`, `.claude/skills`, `.cursor/skills`, `.github/skills`, `.gemini/skills`) and global roots (`~/.agents/skills`, `~/.claude/skills`, `~/.cursor/skills`, `~/.copilot/skills`, `~/.gemini/skills`, `~/.config/opencode/skills`).
   - Supports symlink linking with automatic `--copy` fallback when Windows developer mode / symlink privileges are unavailable.

2. **Strict Frontmatter Validation & Progressive Disclosure**:
   - Parse and validate YAML frontmatter (`name` matching parent folder in lowercase kebab-case, `description`, optional `license`, `compatibility`, `metadata`, `allowed-tools`).
   - Load only compact metadata (`name` + `description`) at session startup; read full `SKILL.md`, `scripts/`, `references/`, and `assets/` strictly on demand to preserve context window budget.

3. **Deterministic Lockfile & Supply-Chain Trust**:
   - Read and write `skills-lock.json` recording pinned sources and SHA-256 `computedHash` digests, supporting `--frozen-lockfile` verification in CI and team repos.
   - Surface a **Pre-Install Trust Report** before installing remote skills (install count, publisher reputation such as `vercel-labs`/`anthropics`/`microsoft`, GitHub stars, security audit status, plus full `SKILL.md` and bundled script preview) and support manual-only consent mode.

4. **Command Parity**:
   - Native Rust implementation of `find`, `add`, `list`, `use` (ephemeral run without install), `check`, `update`, `remove`, `init`, `config`, and `sync` (discovering skills bundled inside `package.json` / `node_modules`).

## Consequences

- **Positive**:
  - Immediate compatibility with existing team skill repositories and the broader `skills.sh` catalog.
  - Supply-chain integrity via SHA-256 lockfiles and pre-install script inspection reduces prompt/script injection risk.
- **Negative / Trade-offs**:
  - Must track upstream `agentskills.io` schema revisions and maintain an offline curated index cache so `skills find` degrades gracefully in air-gapped environments.
