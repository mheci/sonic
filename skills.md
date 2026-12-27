# Sonic Skills Manifest (`skills.md`)

Sonic natively implements the open **[`agentskills.io`](https://agentskills.io) `SKILL.md`** specification and full **`skills.sh` / `npx skills`** CLI workflows directly in Rust (`crates/sonic-agent`), with zero Node.js requirement.

---

## 1. Canonical Skill Locations

| Scope | Canonical Path | Purpose |
|---|---|---|
| Project (checked into repo) | `.sonic/skills/<skill-name>/SKILL.md` | Repo-specific workflows, build checklists, review playbooks, and domain conventions |
| Global (user-wide) | `~/.sonic/skills/<skill-name>/SKILL.md` | Personal developer workflows shared across all repositories |
| Lockfile | `skills-lock.json` | Pinned remote sources + SHA-256 `computedHash` digests for deterministic `--frozen-lockfile` restores |

---

## 2. Multi-Agent Ecosystem Interop Roots

Sonic automatically discovers, reads, and optionally links/syncs skills across the wider agent ecosystem (using symlinks where supported, falling back cleanly to `--copy` on Windows systems without symlink privileges):

### Project Interop Roots
- `.sonic/skills/` *(canonical)*
- `.agents/skills/`
- `.claude/skills/`
- `.cursor/skills/`
- `.github/skills/`
- `.gemini/skills/`

### Global Interop Roots
- `~/.sonic/skills/` *(canonical)*
- `~/.agents/skills/`
- `~/.claude/skills/`
- `~/.cursor/skills/`
- `~/.copilot/skills/`
- `~/.gemini/skills/`
- `~/.config/opencode/skills/`

---

## 3. `SKILL.md` Structure & Validation Rules

Each skill lives in its own directory whose name matches its frontmatter `name` (lowercase alphanumeric + hyphens):

```text
.sonic/skills/rust-release-check/
├── SKILL.md          # Required: YAML frontmatter + concise instructions
├── scripts/          # Optional: executable helpers (previewed before install)
├── references/       # Optional: deep reference docs loaded on demand
└── assets/           # Optional: templates, schemas, or fixtures
```

### Frontmatter Schema

```yaml
---
name: rust-release-check
description: Verify Rust workspace formatting, Clippy warnings, and tests before cutting a release.
license: MIT
compatibility: Requires cargo and rustfmt in PATH.
allowed-tools:
  - read_file
  - run_command
metadata:
  owner: sonic-core
  tier: verified
---
```

- **Progressive Disclosure**: Only `name` and `description` are indexed at startup; full instructions, `scripts/`, `references/`, and `assets/` load strictly when triggered.
- **Pre-Install Trust Gate**: Installing remote skills from `skills.sh` or GitHub displays a `SkillTrustReport` (install count, publisher reputation, GitHub stars, audit status, and full `SKILL.md` + script preview) before writing to disk.

---

## 4. Built-in CLI Parity (`sonic skills`)

Sonic mirrors the full `npx skills` command set natively:

```bash
sonic skills find <query> [--owner <org>]       # Search skills.sh index (with offline cache fallback)
sonic skills add <owner/repo[@skill]|url|path> [--global] [--agent <name>] [--skill <name>] [--copy]
sonic skills list [--global] [--json]           # List canonical + interop skills
sonic skills use <source>                       # Ephemeral run without installing
sonic skills check                              # Detect upstream or local SHA-256 drift
sonic skills update [--frozen-lockfile]         # Update or verify pinned skills-lock.json
sonic skills remove <skill-name>                # Remove skill and clean interop links
sonic skills init [name]                        # Scaffold a valid SKILL.md directory
sonic skills config                             # Inspect/edit interop roots and consent mode
sonic skills sync                               # Discover bundled skills in package.json / node_modules
```

---

## 5. Starter & Repository Skills

Starter skills bundled in [`presets/`](presets/) can be imported into `.sonic/skills/` via `sonic skills add ./presets/<skill>` or toggled directly from the **Skills Manager** view in `SonicStudio.WinUI` and `sonic-linux`.
