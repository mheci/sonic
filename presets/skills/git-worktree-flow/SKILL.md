---
name: git-worktree-flow
description: Isolate parallel coding tasks inside linked git worktrees with clean branches, split-diff inspection, and conflict-free integration.
version: 1.0.0
tags:
  - git
  - worktree
  - workflow
---

# Git Worktree Isolation Flow

Run every feature, bugfix, or parallel agent session in an isolated git worktree so concurrent edits and builds never collide.

## Workflow

1. Verify whether the current directory is already a linked worktree by comparing `git rev-parse --git-dir` with `git rev-parse --git-common-dir`.
2. When starting a new task from the main checkout:
   - Ensure `.worktrees/` is listed in `.git/info/exclude` if not already ignored.
   - Create a dedicated worktree via `git worktree add .worktrees/<task-slug> -b feat/<task-slug>`.
3. Perform all edits, builds, lints, and test runs exclusively inside `.worktrees/<task-slug>`, preserving any unrelated changes in other worktrees.
4. Commit atomic, verified changes on `feat/<task-slug>` only after formatters, linters, and targeted tests pass.
5. Inspect `git diff main...feat/<task-slug>`, rebase or merge cleanly into the target branch when requested, and remove finished temporary worktrees with `git worktree remove`.
